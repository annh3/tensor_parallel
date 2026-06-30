"""
modal run app.py --tiny --check

modal run app.py
"""
import modal

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")   
    .pip_install("torch~=2.6", "einops", "git+https://github.com/annh3/flux2_training.git")
    .add_local_dir(".", remote_path="/root/code")
)

app = modal.App("flux-tp-check", image=image)

@app.function(gpu="A10G:2", timeout=60 * 30) 
# @app.function(gpu="A100-80GB:2", timeout=60 * 30)
def launch(tiny: bool = False, check: bool = False):
    import subprocess, os
    env = {"TINY": "1" if tiny else "0", "CHECK": "1" if check else "0"}
    subprocess.run(
        ["torchrun", "--standalone", "--nproc-per-node=2", "/root/code/flux2_klein4b_dtensor.py"],
        cwd="/root/code", check=True, env={**os.environ, **env},
    )

@app.local_entrypoint()
def main(tiny: bool = False, check: bool = False):
    launch.remote(tiny=tiny, check=check)