"""Hand-rolled tensor parallelism: a column->row MLP on CPU with gloo.

    python mlp.py
"""

import os
import torch
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp


# Two conjugate collective operators. Each does a collective one way, identity the other.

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


# The sharded MLP. Each rank holds one slice of W1 (by column) and W2 (by row).

class TPMLP(torch.nn.Module):
    def __init__(self, w1, w2):
        super().__init__()
        self.w1 = torch.nn.Parameter(w1)   # [hidden, hidden/world]
        self.w2 = torch.nn.Parameter(w2)   # [hidden/world, hidden]

    def forward(self, x):
        x = f(x)                    # full input, replicated
        h = F.relu(x @ self.w1)     # -> sharded hidden
        y = h @ self.w2             # -> partial output
        return g(y)                 # -> full output (summed)


def shard(w1, w2, rank, world):
    c = w1.shape[1] // world # this only works because we're sharding square matrices
    s = slice(rank * c, (rank + 1) * c)
    return w1[:, s].clone(), w2[s, :].clone()


def worker(rank, world, hidden, batch, seed):
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "12355")
    dist.init_process_group("gloo", rank=rank, world_size=world)

    torch.manual_seed(seed)
    W1 = torch.randn(hidden, hidden) * 0.02
    W2 = torch.randn(hidden, hidden) * 0.02
    x = torch.randn(batch, hidden, requires_grad=True)

    model = TPMLP(*shard(W1, W2, rank, world))
    y = model(x)
    y.sum().backward()

    if rank == 0:
        check(x, W1, W2, y, model, rank, world)

    dist.destroy_process_group()


def check(x, W1, W2, y_tp, model, rank, world):
    xr = x.detach().clone().requires_grad_()
    W1r = W1.clone().requires_grad_()
    W2r = W2.clone().requires_grad_()
    (F.relu(xr @ W1r) @ W2r).sum().backward()

    c = W1.shape[1] // world
    s = slice(rank * c, (rank + 1) * c)
    eq = lambda a, b: torch.allclose(a, b, atol=1e-5)

    print("forward   ", eq(y_tp, F.relu(xr @ W1r) @ W2r))
    print("grad x    ", eq(x.grad, xr.grad))
    print("grad w1   ", eq(model.w1.grad, W1r.grad[:, s]))
    print("grad w2   ", eq(model.w2.grad, W2r.grad[s, :]))


def main():
    world, hidden, batch, seed = 2, 64, 16, 42
    if "RANK" in os.environ:                     # launched by torchrun
        worker(int(os.environ["RANK"]),
               int(os.environ["WORLD_SIZE"]), hidden, batch, seed)
    else:                                        # plain `python tp_clean.py`
        mp.spawn(worker, args=(world, hidden, batch, seed),
                 nprocs=world, join=True)


if __name__ == "__main__":
    main()
