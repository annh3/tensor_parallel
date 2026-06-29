#annhe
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


def convert_to_tp_single_stream(block, rank, world):
    hidden, mlp_hidden = block.hidden_size, block.mlp_hidden_dim
    c, k = hidden // world, mlp_hidden // world
    perm = full_perm(world, c, k, hidden, mlp_hidden)

    # 1. permute the (already-loaded, original-order) weight — PLAIN tensor
    with torch.no_grad():
        block.linear1.weight.copy_(block.linear1.weight[perm])
    
    # 2. build inv_perm and attach it where the hook can reach it
    inv_perm = torch.empty_like(perm)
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
    qkv_inv_perm[qkv_perm] = torch.arange(qkv_perm.numel())

    mlp_inv_perm = torch.empty_like(mlp_perm)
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

    model = Flux2(Klein4BParams())
    model.load_state_dict(torch.load("flux_checkpoint.pt"))   # original order

    # convert singlestream blocks
    for i, block in enumerate(model.single_blocks):
        model.single_blocks[i] = convert_to_tp_single_stream(block, rank, world)
    
    # convert doublestream blocks

    




if __name__ == "__main__":
    main()