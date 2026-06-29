"""Hand-rolled tensor parallelism on CPU with gloo.

    python tp_doublestream.py
"""

import os
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp

from flux2.model import DoubleStreamBlock, SelfAttention, rope

# ---- config -----------------------------------------------------------------

@dataclass
class TestConfig:
    axes_dim: list = field(default_factory=lambda: [2, 2, 2, 2])  # head_dim = 8
    num_heads: int = 4
    mlp_ratio: float = 3.0
    theta: int = 2000
    L_txt: int = 6          # text token count
    L_img: int = 10         # image token count
    num_ref_tokens: int = 0
    batch: int = 2
    seed: int = 42
    world: int = 2

    @property
    def head_dim(self):
        return sum(self.axes_dim)          # 8

    @property
    def hidden_size(self):
        return self.num_heads * self.head_dim   # 32

    @property
    def mlp_hidden_dim(self):
        return int(self.hidden_size * self.mlp_ratio)   # 96


# ---- pe builder (mirrors EmbedND.forward) -----------------------------------

def build_pe(cfg, seq_len):
    num_axes = len(cfg.axes_dim)
    pos = torch.arange(seq_len, dtype=torch.float32)
    ids = pos[None, :, None].expand(cfg.batch, seq_len, num_axes).contiguous()
    emb = torch.cat(
        [rope(ids[..., i], cfg.axes_dim[i], cfg.theta) for i in range(num_axes)],
        dim=-3,
    )
    return emb.unsqueeze(1)   # [B, 1, L, head_dim//2, 2, 2]


def make_inputs(cfg):
    """Build identical inputs on every rank (caller must seed first)."""
    H = cfg.hidden_size
    img = torch.randn(cfg.batch, cfg.L_img, H, requires_grad=True)
    txt = torch.randn(cfg.batch, cfg.L_txt, H, requires_grad=True)
    pe     = build_pe(cfg, cfg.L_img)     # positions for img tokens
    pe_ctx = build_pe(cfg, cfg.L_txt)     # positions for txt tokens

    # mod_img, mod_txt are each (mod1, mod2); each mod is (shift, scale, gate); each [B,1,H]
    def triple():
        return tuple(torch.randn(cfg.batch, 1, H) for _ in range(3))
    mod_img = (triple(), triple())
    mod_txt = (triple(), triple())
    return img, txt, pe, pe_ctx, mod_img, mod_txt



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

def col_shard_qkv(weight, rank, world, hidden):   # weight [3*hidden, in]
    c = hidden // world
    idx = torch.cat([
        torch.arange(rank*c,            (rank+1)*c),
        torch.arange(rank*c + hidden,   (rank+1)*c + hidden),
        torch.arange(rank*c + 2*hidden, (rank+1)*c + 2*hidden),
    ])
    return weight[idx].clone()


def col_shard_mlp(weight, rank, world, mlp_hidden):   # weight [2*mlp_hidden, in]
    k = mlp_hidden // world
    idx = torch.cat([
        torch.arange(rank*k,               (rank+1)*k),               # gate half
        torch.arange(rank*k + mlp_hidden,  (rank+1)*k + mlp_hidden),  # value half
    ])
    return weight[idx].clone()


def row_shard_proj(weight, rank, world, hidden):   # weight [hidden, hidden]
    c = hidden // world
    return weight[:, rank*c:(rank+1)*c].clone()

def row_shard_mlp(weight, rank, world, mlp_hidden):   # weight [hidden, mlp_hidden]
    k = mlp_hidden // world
    return weight[:, rank*k:(rank+1)*k].clone()


# ---- parallel linear wrappers -----------------------------------------------

class ColParallelQKV(nn.Module):
    def __init__(self, full_linear, rank, world, hidden):
        super().__init__()
        self.weight = nn.Parameter(
            col_shard_qkv(full_linear.weight.data, rank, world, hidden)
        )

    def forward(self, x):
        x = f(x)
        return x @ self.weight.T


class RowParallelQKV(nn.Module):
    def __init__(self, full_linear, rank, world, hidden):
        super().__init__()
        self.weight = nn.Parameter(
            row_shard_proj(full_linear.weight.data, rank, world, hidden)
        )

    def forward(self, x):
        out = x @ self.weight.T          # sharded input -> partial sums
        return g(out)                    # all-reduce -> full output


class ColParallelMLPUp(nn.Module):
    def __init__(self, full_linear, rank, world, mlp_hidden):
        super().__init__()
        self.weight = nn.Parameter(
            col_shard_mlp(full_linear.weight.data, rank, world, mlp_hidden))
    def forward(self, x):
        x = f(x)                  # full input -> (sharded output)
        return x @ self.weight.T


class RowParallelMLPDown(nn.Module):
    def __init__(self, full_linear, rank, world, mlp_hidden):
        super().__init__()
        self.weight = nn.Parameter(
            row_shard_mlp(full_linear.weight.data, rank, world, mlp_hidden))
    def forward(self, x):
        out = x @ self.weight.T   # sharded input -> partial sums
        return g(out)             # all-reduce -> full

# tp block

class TPDoubleStreamBlock(DoubleStreamBlock):
    def __init__(self, *args, rank, world, **kwargs):
        super().__init__(*args, **kwargs)
        hidden = self.hidden_size
        mlp_hidden = self.img_mlp[0].out_features // self.mlp_mult_factor  # recover mlp_hidden

        # wrap img attention linears in place
        self.img_attn.qkv  = ColParallelQKV(self.img_attn.qkv,  rank, world, hidden)
        self.img_attn.proj = RowParallelQKV(self.img_attn.proj, rank, world, hidden)
        self.img_attn.num_heads = self.img_attn.num_heads // world

        # wrap txt attention linears in place
        self.txt_attn.qkv  = ColParallelQKV(self.txt_attn.qkv,  rank, world, hidden)
        self.txt_attn.proj = RowParallelQKV(self.txt_attn.proj, rank, world, hidden)
        self.txt_attn.num_heads = self.txt_attn.num_heads // world

        # wrap MLPs
        self.img_mlp[0] = ColParallelMLPUp(self.img_mlp[0], rank, world, mlp_hidden)
        self.img_mlp[2] = RowParallelMLPDown(self.img_mlp[2], rank, world, mlp_hidden)
        self.txt_mlp[0] = ColParallelMLPUp(self.txt_mlp[0], rank, world, mlp_hidden)
        self.txt_mlp[2] = RowParallelMLPDown(self.txt_mlp[2], rank, world, mlp_hidden)

        # divide the BLOCK's head count (the rearrange in _prepare_qkv reads self.num_heads)
        self.num_heads = self.num_heads // world



# ---- worker -----------------------------------------------------------------

def worker(rank, cfg):
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "12355")
    dist.init_process_group("gloo", rank=rank, world_size=cfg.world)

    # identical inputs on every rank
    torch.manual_seed(cfg.seed)
    img, txt, pe, pe_ctx, mod_img, mod_txt = make_inputs(cfg)

    # build TP block; weights sharded from a freshly-seeded reference
    torch.manual_seed(cfg.seed + 100)
    tp = TPDoubleStreamBlock(
        cfg.hidden_size, cfg.num_heads,
        mlp_ratio=cfg.mlp_ratio, gradient_checkpointing=False,
        rank=rank, world=cfg.world,
    )

    img_tp, txt_tp, _ = tp.forward_kv_extract(
        img, txt, pe, pe_ctx, mod_img, mod_txt, cfg.num_ref_tokens,
    )
    (img_tp.sum() + txt_tp.sum()).backward()

    if rank == 0:
        check(img, txt, pe, pe_ctx, mod_img, mod_txt, img_tp, txt_tp, tp, rank, cfg)

    dist.destroy_process_group()


# ---- check ------------------------------------------------------------------

def check(img, txt, pe, pe_ctx, mod_img, mod_txt, img_tp, txt_tp, tp, rank, cfg):
    # rebuild the SAME full reference (same weight seed)
    torch.manual_seed(cfg.seed + 100)
    ref = DoubleStreamBlock(
        cfg.hidden_size, cfg.num_heads,
        mlp_ratio=cfg.mlp_ratio, gradient_checkpointing=False,
    )

    img_ref = img.detach().clone().requires_grad_()
    txt_ref = txt.detach().clone().requires_grad_()
    img_r, txt_r, _ = ref.forward_kv_extract(
        img_ref, txt_ref, pe, pe_ctx, mod_img, mod_txt, cfg.num_ref_tokens,
    )
    (img_r.sum() + txt_r.sum()).backward()

    world = cfg.world
    hidden = cfg.hidden_size
    mlp_hidden = cfg.mlp_hidden_dim
    eq = lambda a, b: torch.allclose(a, b, atol=1e-4)

    # --- forward outputs (both streams, full) ---
    print("forward img ", eq(img_tp, img_r))
    print("forward txt ", eq(txt_tp, txt_r))

    # --- input gradients (full, via f backward all-reduce) ---
    print("grad img_in ", eq(img.grad, img_ref.grad))
    print("grad txt_in ", eq(txt.grad, txt_ref.grad))

    # --- weight gradients: each sharded, compared against the matching slice ---
    # img attention
    print("grad img qkv ", eq(tp.img_attn.qkv.weight.grad,
                              col_shard_qkv(ref.img_attn.qkv.weight.grad, rank, world, hidden)))
    print("grad img proj", eq(tp.img_attn.proj.weight.grad,
                              row_shard_proj(ref.img_attn.proj.weight.grad, rank, world, hidden)))
    # img mlp
    print("grad img mlp0", eq(tp.img_mlp[0].weight.grad,
                              col_shard_mlp(ref.img_mlp[0].weight.grad, rank, world, mlp_hidden)))
    print("grad img mlp2", eq(tp.img_mlp[2].weight.grad,
                              row_shard_mlp(ref.img_mlp[2].weight.grad, rank, world, mlp_hidden)))
    # txt attention
    print("grad txt qkv ", eq(tp.txt_attn.qkv.weight.grad,
                              col_shard_qkv(ref.txt_attn.qkv.weight.grad, rank, world, hidden)))
    print("grad txt proj", eq(tp.txt_attn.proj.weight.grad,
                              row_shard_proj(ref.txt_attn.proj.weight.grad, rank, world, hidden)))
    # txt mlp
    print("grad txt mlp0", eq(tp.txt_mlp[0].weight.grad,
                              col_shard_mlp(ref.txt_mlp[0].weight.grad, rank, world, mlp_hidden)))
    print("grad txt mlp2", eq(tp.txt_mlp[2].weight.grad,
                              row_shard_mlp(ref.txt_mlp[2].weight.grad, rank, world, mlp_hidden)))


if __name__ == "__main__":
    cfg = TestConfig()
    mp.spawn(worker, args=(cfg,), nprocs=cfg.world, join=True)