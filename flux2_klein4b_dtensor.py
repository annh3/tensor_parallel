"""
Run the gradient check only on small params.
"""


from dataclasses import dataclass, field

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.parallel import (
    parallelize_module, ColwiseParallel, RowwiseParallel
)

from flux2.model import Flux2, Klein4BParams

"""
Structure

1. initialize distributed computing setup
2. initialize FLUX model
3. shard FLUX model
4. run one forward and backward pass
5. check model weights and gradients for rank=0
"""

"""
inv_perm = torch.empty_like(perm)
inv_perm[perm] = torch.arange(perm.numel())
"""
def full_perm(world, c, k, hidden, mlp_hidden):
    def rank_idx(rank):
        return torch.cat([
            torch.arange(rank*c,                          (rank+1)*c),
            torch.arange(rank*c + hidden,                 (rank+1)*c + hidden),
            torch.arange(rank*c + 2*hidden,               (rank+1)*c + 2*hidden),
            torch.arange(rank*k + 3*hidden,               (rank+1)*k + 3*hidden),
            torch.arange(rank*k + 3*hidden + mlp_hidden,  (rank+1)*k + 3*hidden + mlp_hidden),
        ])
    return torch.cat([rank_idx(r) for r in range(world)])


def convert_to_tp_single_stream(block, mesh, world):
    hidden, mlp_hidden = block.hidden_size, block.mlp_hidden_dim
    c, k = hidden // world, mlp_hidden // world
    perm = full_perm(world, c, k, hidden, mlp_hidden)
    perm = perm.to(block.linear1.weight.device)

    # 1. permute the (already-loaded, original-order) weight — PLAIN tensor
    with torch.no_grad():
        block.linear1.weight.copy_(block.linear1.weight[perm])
    
    # 2. build inv_perm and attach it where the hook can reach it
    inv_perm = torch.empty_like(perm)
    inv_perm = inv_perm.to(block.linear1.weight.device)
    inv_perm[perm] = torch.arange(perm.numel())

    # 3. parallelize FIRST (so the hook fires on the DTensor output)
    parallelize_module(block, mesh, {
        "linear1": ColwiseParallel(use_local_output=False),
        "linear2": RowwiseParallel(),
    })

    # 4. register the un-permute hook on linear1's OUTPUT
    block.register_buffer("_inv_perm", inv_perm, persistent=False)
    def _unpermute(module, inputs, output):
        return output[..., block._inv_perm]
    block.linear1.register_forward_hook(_unpermute)

    # 5. local head count for the rearrange
    block.num_heads = block.num_heads // world

    return block

def swiglu_perm_indices(world, mlp_hidden):
    k = mlp_hidden // world
    def rank_idx(r):
        return torch.cat([
            torch.arange(r*k,               (r+1)*k),               # this rank's gate slice
            torch.arange(r*k + mlp_hidden,  (r+1)*k + mlp_hidden),  # this rank's value slice
        ])
    return torch.cat([rank_idx(r) for r in range(world)])

def qkv_perm_indices(world, hidden):
    c = hidden // world
    def rank_idx(r):
        return torch.cat([
            torch.arange(r*c,            (r+1)*c),            # Q heads
            torch.arange(r*c + hidden,   (r+1)*c + hidden),   # K heads
            torch.arange(r*c + 2*hidden, (r+1)*c + 2*hidden), # V heads
        ])
    return torch.cat([rank_idx(r) for r in range(world)])


def convert_to_tp_double_stream(block, mesh, world):
    hidden = block.hidden_size
    mlp_hidden = block.img_mlp[0].out_features // 2  

    # --- permute the fused/paired COLUMN weights so Shard(0) splits them right ---
    qkv_perm = qkv_perm_indices(world, hidden)          # head-aware: Q_lo,K_lo,V_lo | Q_hi,K_hi,V_hi
    mlp_perm = swiglu_perm_indices(world, mlp_hidden)   # paired: gate_lo,val_lo | gate_hi,val_hi
    qkv_perm = qkv_perm.to(block.linear1.weight.device)
    mlp_perm = mlp_perm.to(block.linear1.weight.device)

    for attn in (block.img_attn, block.txt_attn):
        with torch.no_grad():
            attn.qkv.weight.copy_(attn.qkv.weight[qkv_perm])
    for mlp in (block.img_mlp, block.txt_mlp):
        with torch.no_grad():
            mlp[0].weight.copy_(mlp[0].weight[mlp_perm])


    parallelize_module(block, mesh, {
        "img_attn.qkv": ColwiseParallel(use_local_output=False),
        "img_attn.proj": RowwiseParallel(),
        "txt_attn.qkv": ColwiseParallel(use_local_output=False),
        "txt_attn.proj": RowwiseParallel(),
        "img_mlp.0": ColwiseParallel(use_local_output=False),
        "img_mlp.2": RowwiseParallel(),
        "txt_mlp.0": ColwiseParallel(use_local_output=False),
        "txt_mlp.2": RowwiseParallel(),
    })

    qkv_inv_perm = torch.empty_like(qkv_perm)
    qkv_inv_perm = mlp_perm.to(block.linear1.weight.device)
    qkv_inv_perm[qkv_perm] = torch.arange(qkv_perm.numel())

    mlp_inv_perm = torch.empty_like(mlp_perm)
    mlp_inv_perm = mlp_perm.to(block.linear1.weight.device)
    mlp_inv_perm[mlp_perm] = torch.arange(mlp_perm.numel())

    block.register_buffer("_qkv_inv_perm", qkv_inv_perm, persistent=False)
    def _unpermute_qkv(module, inputs, output):
        return output[..., block._qkv_inv_perm]
    block.img_attn.qkv.register_forward_hook(_unpermute_qkv)
    block.txt_attn.qkv.register_forward_hook(_unpermute_qkv)

    block.register_buffer("_mlp_inv_perm", mlp_inv_perm, persistent=False)
    def _unpermute_mlp(module, inputs, output):
        return output[..., block._mlp_inv_perm]
    block.img_mlp[0].register_forward_hook(_unpermute_mlp)
    block.txt_mlp[0].register_forward_hook(_unpermute_mlp)

    block.num_heads = block.num_heads // world

    return block
    
    
    

def main():
    rank       = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world      = int(os.environ["WORLD_SIZE"])

    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")

    mesh = init_device_mesh("cuda", (world,))

    # ---- build + load reference weights (original order) ----
    model = Flux2(Klein4BParams())
    model.load_state_dict(torch.load("flux_checkpoint.pt"))   # original order
    model = model.cuda()

    # ---- KEEP a single-process reference copy on rank 0 BEFORE sharding ----
    # (build it from the same checkpoint so weights are identical; only rank 0
    #  needs it, to save memory)
    ref = None
    if rank == 0:
        ref = Flux2(Klein4BParams())
        ref.load_state_dict(torch.load("flux_checkpoint.pt"))  # same weights
        ref = ref.cuda()

    # convert singlestream blocks
    for i, block in enumerate(model.single_blocks):
        model.single_blocks[i] = convert_to_tp_single_stream(block, mesh, world)
    
    # convert doublestream blocks
    for i, block in enumerate(model.double_blocks):
        model.double_blocks[i] = convert_to_tp_double_stream(block, mesh, world)

    # test rank 0
    # ---- inputs: identical on every rank (same seed) ----
    torch.manual_seed(0)
    B, L_img, L_txt = 1, 64, 16
    P = Klein4BParams()
    x         = torch.randn(B, L_img, P.in_channels,  device="cuda", requires_grad=True)
    ctx       = torch.randn(B, L_txt, P.context_in_dim, device="cuda", requires_grad=True)
    timesteps = torch.rand(B, device="cuda")
    guidance  = None   # Klein-4b: use_guidance_embed = False
    # position ids: [B, L, num_axes(=4)] integer positions
    x_ids   = torch.zeros(B, L_img, 4, dtype=torch.long, device="cuda")
    x_ids[..., 1]   = torch.arange(L_img, device="cuda")[None]   # one axis varies
    ctx_ids = torch.zeros(B, L_txt, 4, dtype=torch.long, device="cuda")
    ctx_ids[..., 1] = torch.arange(L_txt, device="cuda")[None]

    # ---- sharded forward + backward: ALL ranks (collectives need everyone) ----
    torch.cuda.reset_peak_memory_stats()
    y_tp = model(x, x_ids, timesteps, ctx, ctx_ids, guidance)
    y_tp.sum().backward()
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"rank {rank}: peak {peak:.2f} GB")

    # ---- reference + comparison: rank 0 only ----
    if rank == 0:
        x_ref   = x.detach().clone().requires_grad_()
        ctx_ref = ctx.detach().clone().requires_grad_()
        y_ref = ref(x_ref, x_ids, timesteps, ctx_ref, ctx_ids, guidance)
        y_ref.sum().backward()

        eq   = lambda a, b: torch.allclose(a, b, atol=1e-3, rtol=1e-3)
        full = lambda t: t.full_tensor() if hasattr(t, "full_tensor") else t

        print("forward   ", eq(full(y_tp), y_ref))
        print("grad x    ", eq(full(x.grad),   x_ref.grad))
        print("grad ctx  ", eq(full(ctx.grad), ctx_ref.grad))

        # --- sample weight grads ---
        # single-stream linear1 is PERMUTED → apply same perm to ref grad to compare
        hidden, mlp_hidden = P.hidden_size, int(P.hidden_size * P.mlp_ratio)
        c, k = hidden // world, mlp_hidden // world
        perm = full_perm(world, c, k, hidden, mlp_hidden).cpu()
        g_tp  = full(model.single_blocks[0].linear1.weight.grad).cpu()
        g_ref = ref.single_blocks[0].linear1.weight.grad.cpu()
        print("ss l1 grad", eq(g_tp, g_ref[perm]))

        # single-stream linear2 NOT permuted → direct
        print("ss l2 grad", eq(full(model.single_blocks[0].linear2.weight.grad),
                               ref.single_blocks[0].linear2.weight.grad))

        # double-stream qkv PERMUTED → apply qkv perm to ref grad
        qkv_perm = qkv_perm_indices(world, hidden).cpu()
        g_tp  = full(model.double_blocks[0].img_attn.qkv.weight.grad).cpu()
        g_ref = ref.double_blocks[0].img_attn.qkv.weight.grad.cpu()
        print("ds qkv grd", eq(g_tp, g_ref[qkv_perm]))

        # double-stream proj NOT permuted → direct
        print("ds proj gr", eq(full(model.double_blocks[0].img_attn.proj.weight.grad),
                               ref.double_blocks[0].img_attn.proj.weight.grad))

        # replicated param (modulation) → direct, no shard/perm
        print("mod grad  ", eq(model.single_stream_modulation.lin.weight.grad,
                               ref.single_stream_modulation.lin.weight.grad))

    dist.barrier()              # keep non-zero ranks alive while rank 0 compares
    dist.destroy_process_group()

if __name__ == "__main__":
    main()