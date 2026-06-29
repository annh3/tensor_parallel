import modal

# ---- image: install torch + your deps ----
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch~=2.6")
    .add_local_dir(".", remote_path="/root/code")   # your train.py lives here
)

app = modal.App("tp-mlp-test", image=image)


@app.function(gpu="A100-80GB:2", timeout=60 * 30)
def launch():
    # invoke torchrun in-process for SINGLE-NODE multi-GPU (2 GPUs, one node)
    from torch.distributed.run import parse_args, run
    run(parse_args([
        "--standalone",            # single-node: handles rendezvous automatically
        "--nproc-per-node=2",      # 2 ranks = 2 GPUs
        "/root/code/train.py",
    ]))


@app.local_entrypoint()
def main():
    launch.remote()
