"""Hand-rolled tensor parallelism on CPU with gloo.

    python tp_singlestream.py
"""

import os
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp

from flux2.model import SingleStreamBlock, rope


# ---- config -----------------------------------------------------------------

@dataclass
class TestConfig:
    # axes_dim sums to head_dim; hidden_size must equal num_heads * head_dim
    axes_dim: list = field(default_factory=lambda: [2, 2, 2, 2])  # head_dim = 8
    num_heads: int = 4
    mlp_ratio: float = 3.0
    theta: int = 2000
    seq_len: int = 16
    num_txt_tokens: int = 4
    num_ref_tokens: int = 0
    batch: int = 2
    seed: int = 42
    world: int = 2

    @property
    def head_dim(self):
        return sum(self.axes_dim)

    @property
    def hidden_size(self):
        return self.num_heads * self.head_dim   # 32

    @property
    def mlp_hidden_dim(self):
        return int(self.hidden_size * self.mlp_ratio)  # 96


# ---- conjugate collective operators -----------------------------------------

class F_op(torch.autograd.Function):
    """Column-parallel input: identity forward, all-reduce backward."""
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, g):
        g = g.clone()
        dist.all_reduce(g)
        return g


class G_op(torch.autograd.Function):
    """Row-parallel output: all-reduce forward, identity backward."""
    @staticmethod
    def forward(ctx, x):
        x = x.clone()
        dist.all_reduce(x)
        return x

    @staticmethod
    def backward(ctx, g):
        return g


f = F_op.apply
g = G_op.apply


# ---- shard functions --------------------------------------------------------

def structured_shard_l1(weight, rank, world, hidden, mlp_hidden):
    # weight: [3*hidden + 2*mlp_hidden, in]  -> slice dim 0 (output rows)
    c = hidden // world
    k = mlp_hidden // world
    idx = torch.cat([
        torch.arange(rank*c,                          (rank+1)*c),
        torch.arange(rank*c + hidden,                 (rank+1)*c + hidden),
        torch.arange(rank*c + 2*hidden,               (rank+1)*c + 2*hidden),
        torch.arange(rank*k + 3*hidden,               (rank+1)*k + 3*hidden),
        torch.arange(rank*k + 3*hidden + mlp_hidden,  (rank+1)*k + 3*hidden + mlp_hidden),
    ])
    return weight[idx].clone()


def row_shard_l2(weight, rank, world, hidden, mlp_hidden):
    # weight: [hidden, hidden + mlp_hidden]  -> slice dim 1 (input cols)
    c = hidden // world
    k = mlp_hidden // world
    attn_cols = slice(rank*c, (rank+1)*c)
    mlp_cols  = slice(hidden + rank*k, hidden + (rank+1)*k)
    return torch.cat([weight[:, attn_cols], weight[:, mlp_cols]], dim=1).clone()


# ---- parallel linear wrappers -----------------------------------------------

class ColParallelLinear(nn.Module):
    def __init__(self, full_linear, rank, world, hidden, mlp_hidden):
        super().__init__()
        self.weight = nn.Parameter(
            structured_shard_l1(full_linear.weight.data, rank, world, hidden, mlp_hidden)
        )

    def forward(self, x):
        x = f(x)
        return x @ self.weight.T


class RowParallelLinear(nn.Module):
    def __init__(self, full_linear, rank, world, hidden, mlp_hidden):
        super().__init__()
        self.weight = nn.Parameter(
            row_shard_l2(full_linear.weight.data, rank, world, hidden, mlp_hidden)
        )

    def forward(self, x):
        out = x @ self.weight.T          # sharded input -> partial sums
        return g(out)                    # all-reduce -> full output


# ---- TP block ---------------------------------------------------------------

class TPSingleStreamBlock(SingleStreamBlock):
    def __init__(self, *args, rank, world, **kwargs):
        super().__init__(*args, **kwargs)
        hidden = self.hidden_size            # capture full dims BEFORE dividing
        mlp_hidden = self.mlp_hidden_dim
        self.linear1 = ColParallelLinear(self.linear1, rank, world, hidden, mlp_hidden)
        self.linear2 = RowParallelLinear(self.linear2, rank, world, hidden, mlp_hidden)
        self.num_heads      = self.num_heads      // world
        self.hidden_size    = hidden              // world
        self.mlp_hidden_dim = mlp_hidden          // world


# ---- pe builder (mirrors EmbedND.forward) -----------------------------------

def build_pe(cfg):
    num_axes = len(cfg.axes_dim)
    pos = torch.arange(cfg.seq_len, dtype=torch.float32)
    ids = pos[None, :, None].expand(cfg.batch, cfg.seq_len, num_axes).contiguous()
    emb = torch.cat(
        [rope(ids[..., i], cfg.axes_dim[i], cfg.theta) for i in range(num_axes)],
        dim=-3,
    )
    return emb.unsqueeze(1)   # [B, 1, L, head_dim//2, 2, 2]


# ---- worker -----------------------------------------------------------------

def worker(rank, cfg):
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "12355")
    dist.init_process_group("gloo", rank=rank, world_size=cfg.world)

    # identical inputs on every rank (same seed)
    torch.manual_seed(cfg.seed)
    x  = torch.randn(cfg.batch, cfg.seq_len, cfg.hidden_size, requires_grad=True)
    mod = (
        torch.randn(cfg.batch, 1, cfg.hidden_size),
        torch.randn(cfg.batch, 1, cfg.hidden_size),
        torch.randn(cfg.batch, 1, cfg.hidden_size),
    )
    pe = build_pe(cfg)

    # build TP block; its weights are sharded from a freshly-seeded reference
    torch.manual_seed(cfg.seed + 100)   # weight seed, same on every rank
    tp = TPSingleStreamBlock(
        cfg.hidden_size, cfg.num_heads,
        mlp_ratio=cfg.mlp_ratio, gradient_checkpointing=False,
        rank=rank, world=cfg.world,
    )

    y_tp, _ = tp.forward_kv_extract(x, pe, mod, cfg.num_txt_tokens, cfg.num_ref_tokens)
    y_tp.sum().backward()

    if rank == 0:
        check(x, mod, pe, y_tp, tp, rank, cfg)

    dist.destroy_process_group()


# ---- check ------------------------------------------------------------------

def check(x, mod, pe, y_tp, tp, rank, cfg):
    # rebuild the SAME full reference block (same weight seed as the TP block)
    torch.manual_seed(cfg.seed + 100)
    ref = SingleStreamBlock(
        cfg.hidden_size, cfg.num_heads,
        mlp_ratio=cfg.mlp_ratio, gradient_checkpointing=False,
    )

    x_ref = x.detach().clone().requires_grad_()
    y_ref, _ = ref.forward_kv_extract(x_ref, pe, mod, cfg.num_txt_tokens, cfg.num_ref_tokens)
    y_ref.sum().backward()

    hidden, mlp_hidden = cfg.hidden_size, cfg.mlp_hidden_dim
    eq = lambda a, b: torch.allclose(a, b, atol=1e-4)

    print("forward ", eq(y_tp, y_ref))
    print("grad x  ", eq(x.grad, x_ref.grad))
    print("grad l1 ", eq(tp.linear1.weight.grad,
                         structured_shard_l1(ref.linear1.weight.grad, rank, cfg.world, hidden, mlp_hidden)))
    print("grad l2 ", eq(tp.linear2.weight.grad,
                         row_shard_l2(ref.linear2.weight.grad, rank, cfg.world, hidden, mlp_hidden)))


if __name__ == "__main__":
    cfg = TestConfig()
    mp.spawn(worker, args=(cfg,), nprocs=cfg.world, join=True)