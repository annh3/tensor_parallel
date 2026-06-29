# train.py
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.parallel import (
    parallelize_module, ColwiseParallel, RowwiseParallel,
)


def main():
    # torchrun sets these:
    rank       = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world      = int(os.environ["WORLD_SIZE"])

    # bind THIS rank to its own GPU BEFORE init — critical, else all land on GPU 0
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")

    # device mesh over the 2 GPUs
    mesh = init_device_mesh("cuda", (world,))

    # ---- the two-layer MLP ----
    hidden = 64
    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(hidden, hidden, bias=False)
            self.fc2 = nn.Linear(hidden, hidden, bias=False)
        def forward(self, x):
            return self.fc2(F.relu(self.fc1(x)))

    torch.manual_seed(0)                 # same init on every rank
    model = MLP().cuda()

    # ---- DTensor TP plan: fc1 column, fc2 row ----
    parallelize_module(model, mesh, {
        "fc1": ColwiseParallel(),
        "fc2": RowwiseParallel(),
    })

    # ---- VERIFY LAYER 1: params became sharded DTensors ----
    if rank == 0:
        for n, p in model.named_parameters():
            print(n, type(p).__name__, getattr(p, "placements", None),
                  "local", tuple(p.to_local().shape))

    # ---- forward + backward ----
    torch.manual_seed(1)
    x = torch.randn(16, hidden, device="cuda", requires_grad=True)
    y = model(x)
    y.sum().backward()

    # ---- VERIFY LAYER 2: compare against single-process reference ----
    if rank == 0:
        torch.manual_seed(0)
        ref = MLP().cuda()
        x_ref = x.detach().clone().requires_grad_()
        y_ref = ref(x_ref)
        y_ref.sum().backward()

        y_full = y.full_tensor() if hasattr(y, "full_tensor") else y
        g1_full = model.fc1.weight.grad.full_tensor()
        g2_full = model.fc2.weight.grad.full_tensor()

        eq = lambda a, b: torch.allclose(a, b, atol=1e-4)
        print("forward ", eq(y_full, y_ref))
        print("grad fc1", eq(g1_full, ref.fc1.weight.grad))
        print("grad fc2", eq(g2_full, ref.fc2.weight.grad))

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
