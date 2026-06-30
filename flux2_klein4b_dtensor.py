"""
Run the gradient check only on small params.

    modal run app.py --tiny --check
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
from torch.distributed.tensor import Replicate

from flux2.model import Flux2, Klein4BParams


@dataclass
class TinyParams:
    """Tiny FLUX config for verifying sharding logic — fits two full models trivially.
    Constraint: hidden_size % num_heads == 0 AND hidden_size // num_heads == sum(axes_dim).
    """
    in_channels: int = 128
    context_in_dim: int = 128
    hidden_size: int = 128          # num_heads(4) * head_dim(32) = 128
    num_heads: int = 4
    depth: int = 1                  # 1 double block
    depth_single_blocks: int = 1    # 1 single block
    axes_dim: list = field(default_factory=lambda: [8, 8, 8, 8])  # sum = 32 = head_dim
    theta: int = 2000
    mlp_ratio: float = 3.0
    use_guidance_embed: bool = False


# ---- permutation helpers ----------------------------------------------------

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


def swiglu_perm_indices(world, mlp_hidden):
    k = mlp_hidden // world
    def rank_idx(r):
        return torch.cat([
            torch.arange(r*k,               (r+1)*k),               # gate slice
            torch.arange(r*k + mlp_hidden,  (r+1)*k + mlp_hidden),  # value slice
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


def inverse_perm(perm, dev):
    """Build the inverse of a permutation index tensor, on device `dev`."""
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(perm.numel(), device=dev)
    return inv


# ---- conversion: single-stream block ---------------------------------------

def convert_to_tp_single_stream(block, mesh, world):
    hidden, mlp_hidden = block.hidden_size, block.mlp_hidden_dim
    c, k = hidden // world, mlp_hidden // world
    dev = block.linear1.weight.device

    # build the permutation directly on the weight's device
    perm = full_perm(world, c, k, hidden, mlp_hidden).to(dev)

    # 1. permute the (already-loaded, original-order) weight — PLAIN tensor
    with torch.no_grad():
        block.linear1.weight.copy_(block.linear1.weight[perm])

    # 2. inverse permutation (all on dev)
    inv_perm = inverse_perm(perm, dev)

    # 3. parallelize FIRST (so the hook fires on the DTensor output)
    #    linear1 column output is gathered to full in the hook, so linear2's
    #    input arrives Replicate(), not sharded.
    parallelize_module(block, mesh, {
        "linear1": ColwiseParallel(use_local_output=False),
        "linear2": RowwiseParallel(input_layouts=Replicate()),
    })

    # 4. register the un-permute hook on linear1's OUTPUT
    #    output is a sharded DTensor: gather to full, then index with the plain perm
    block.register_buffer("_inv_perm", inv_perm, persistent=False)
    def _unpermute(module, inputs, output):
        out = output.redistribute(placements=[Replicate()]).to_local()
        return out[..., block._inv_perm]
    block.linear1.register_forward_hook(_unpermute)

    # NOTE: the hook gathers qkv output back to FULL feature width, so the
    # downstream rearrange must use the ORIGINAL (full) head count. Do NOT divide.

    return block


# ---- conversion: double-stream block ---------------------------------------

def convert_to_tp_double_stream(block, mesh, world):
    hidden = block.hidden_size
    mlp_hidden = block.img_mlp[0].out_features // 2
    dev = block.img_attn.qkv.weight.device          # double-stream has no `linear1`

    # build permutations on the weight's device
    qkv_perm = qkv_perm_indices(world, hidden).to(dev)
    mlp_perm = swiglu_perm_indices(world, mlp_hidden).to(dev)

    # permute the fused/paired COLUMN weights so Shard(0) splits them right
    for attn in (block.img_attn, block.txt_attn):
        with torch.no_grad():
            attn.qkv.weight.copy_(attn.qkv.weight[qkv_perm])
    for mlp in (block.img_mlp, block.txt_mlp):
        with torch.no_grad():
            mlp[0].weight.copy_(mlp[0].weight[mlp_perm])

    # column outputs (qkv, mlp.0) are gathered to full in their hooks, so the
    # following row layers (proj, mlp.2) receive Replicate() input.
    parallelize_module(block, mesh, {
        "img_attn.qkv":  ColwiseParallel(use_local_output=False),
        "img_attn.proj": RowwiseParallel(input_layouts=Replicate()),
        "txt_attn.qkv":  ColwiseParallel(use_local_output=False),
        "txt_attn.proj": RowwiseParallel(input_layouts=Replicate()),
        "img_mlp.0":     ColwiseParallel(use_local_output=False),
        "img_mlp.2":     RowwiseParallel(input_layouts=Replicate()),
        "txt_mlp.0":     ColwiseParallel(use_local_output=False),
        "txt_mlp.2":     RowwiseParallel(input_layouts=Replicate()),
    })

    # inverse permutations (correctly built from their OWN perms, on dev)
    qkv_inv_perm = inverse_perm(qkv_perm, dev)
    mlp_inv_perm = inverse_perm(mlp_perm, dev)

    block.register_buffer("_qkv_inv_perm", qkv_inv_perm, persistent=False)
    block.register_buffer("_mlp_inv_perm", mlp_inv_perm, persistent=False)

    # hooks gather the sharded DTensor output to full, then index with the plain perm
    def _unpermute_qkv(module, inputs, output):
        out = output.redistribute(placements=[Replicate()]).to_local()
        return out[..., block._qkv_inv_perm]
    def _unpermute_mlp(module, inputs, output):
        out = output.redistribute(placements=[Replicate()]).to_local()
        return out[..., block._mlp_inv_perm]

    block.img_attn.qkv.register_forward_hook(_unpermute_qkv)
    block.txt_attn.qkv.register_forward_hook(_unpermute_qkv)
    block.img_mlp[0].register_forward_hook(_unpermute_mlp)
    block.txt_mlp[0].register_forward_hook(_unpermute_mlp)

    # NOTE: hooks gather qkv/mlp output back to FULL width, so _prepare_qkv's
    # rearrange must use the ORIGINAL (full) head count. Do NOT divide.

    return block


# ---- main -------------------------------------------------------------------

def main():
    rank       = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world      = int(os.environ["WORLD_SIZE"])

    use_tiny  = os.environ.get("TINY", "0") == "1"
    run_check = os.environ.get("CHECK", "0") == "1"

    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    mesh = init_device_mesh("cuda", (world,))

    # ---- pick params ----
    if use_tiny:
        P = TinyParams()
        load_ckpt = False
    else:
        P = Klein4BParams()
        load_ckpt = True

    # ---- build the model (all ranks) ----
    torch.manual_seed(1234)      # SAME seed on every rank → identical init
    model = Flux2(P)
    if load_ckpt:
        model.load_state_dict(torch.load("flux_checkpoint.pt"))
    model = model.cuda()

    # ---- reference on rank 0 (only if checking) ----
    ref = None
    if run_check and rank == 0:
        torch.manual_seed(1234)  # SAME seed → identical weights to `model` pre-shard
        ref = Flux2(P)
        if load_ckpt:
            ref.load_state_dict(torch.load("flux_checkpoint.pt"))
        ref = ref.cuda()

    # ---- shard (all ranks) ----
    for i, block in enumerate(model.single_blocks):
        model.single_blocks[i] = convert_to_tp_single_stream(block, mesh, world)
    for i, block in enumerate(model.double_blocks):
        model.double_blocks[i] = convert_to_tp_double_stream(block, mesh, world)

    # ---- inputs (identical on every rank) ----
    torch.manual_seed(0)
    B, L_img, L_txt = 1, 64, 16
    x         = torch.randn(B, L_img, P.in_channels,    device="cuda", requires_grad=True)
    ctx       = torch.randn(B, L_txt, P.context_in_dim, device="cuda", requires_grad=True)
    timesteps = torch.rand(B, device="cuda")
    guidance  = None
    x_ids   = torch.zeros(B, L_img, 4, dtype=torch.long, device="cuda")
    x_ids[..., 1]   = torch.arange(L_img, device="cuda")[None]
    ctx_ids = torch.zeros(B, L_txt, 4, dtype=torch.long, device="cuda")
    ctx_ids[..., 1] = torch.arange(L_txt, device="cuda")[None]

    # ---- sharded forward + backward (all ranks) ----
    torch.cuda.reset_peak_memory_stats()
    y_tp = model(x, x_ids, timesteps, ctx, ctx_ids, guidance)
    y_tp.sum().backward()
    print(f"rank {rank}: peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB")

    # ---- gather sharded grads to full: ALL ranks must call full_tensor()
    #      (it is a collective — calling it only on rank 0 deadlocks) ----
    full = lambda t: t.full_tensor() if hasattr(t, "full_tensor") else t

    y_tp_full     = full(y_tp)
    x_grad_full   = full(x.grad)
    ctx_grad_full = full(ctx.grad)
    ss_l1_full    = full(model.single_blocks[0].linear1.weight.grad)
    ss_l2_full    = full(model.single_blocks[0].linear2.weight.grad)
    ds_qkv_full   = full(model.double_blocks[0].img_attn.qkv.weight.grad)
    ds_proj_full  = full(model.double_blocks[0].img_attn.proj.weight.grad)
    # modulation grad is a replicated plain tensor — no gather/collective needed
    mod_grad      = model.single_stream_modulation.lin.weight.grad

    # ---- comparison: rank 0 only (pure local compute, NO collectives here) ----
    if run_check and rank == 0:
        x_ref   = x.detach().clone().requires_grad_()
        ctx_ref = ctx.detach().clone().requires_grad_()
        y_ref = ref(x_ref, x_ids, timesteps, ctx_ref, ctx_ids, guidance)
        y_ref.sum().backward()

        eq = lambda a, b: torch.allclose(a, b, atol=1e-3, rtol=1e-3)

        print("forward   ", eq(y_tp_full, y_ref))
        print("grad x    ", eq(x_grad_full, x_ref.grad))
        print("grad ctx  ", eq(ctx_grad_full, ctx_ref.grad))

        hidden = P.hidden_size
        mlp_hidden = int(P.hidden_size * P.mlp_ratio)
        c, k = hidden // world, mlp_hidden // world

        # single-stream linear1 is PERMUTED → apply same perm to ref grad
        perm = full_perm(world, c, k, hidden, mlp_hidden)
        print("ss l1 grad", eq(ss_l1_full.cpu(),
                               ref.single_blocks[0].linear1.weight.grad.cpu()[perm]))

        # single-stream linear2 NOT permuted → direct
        print("ss l2 grad", eq(ss_l2_full,
                               ref.single_blocks[0].linear2.weight.grad))

        # double-stream qkv PERMUTED → apply qkv perm to ref grad
        qkv_perm = qkv_perm_indices(world, hidden)
        print("ds qkv grd", eq(ds_qkv_full.cpu(),
                               ref.double_blocks[0].img_attn.qkv.weight.grad.cpu()[qkv_perm]))

        # double-stream proj NOT permuted → direct
        print("ds proj gr", eq(ds_proj_full,
                               ref.double_blocks[0].img_attn.proj.weight.grad))

        # replicated param (modulation) → direct, no shard/perm
        print("mod grad  ", eq(mod_grad,
                               ref.single_stream_modulation.lin.weight.grad))

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()