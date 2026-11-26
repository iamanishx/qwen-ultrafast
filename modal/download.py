"""Download model weights into the shared Modal volume (CPU only).

    modal run modal/download.py                       # bf16 checkpoint
    modal run modal/download.py --repo Qwen/Qwen3.8-27B-FP8
"""
import modal

app = modal.App("qwen-ultrafast-download")
vol = modal.Volume.from_name("qwen38-hf-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub[hf_xet]>=1.0")
    .env({"HF_HOME": "/cache", "HF_XET_HIGH_PERFORMANCE": "1"})
)


@app.function(image=image, volumes={"/cache": vol}, timeout=3 * 3600, cpu=8, memory=32768)
def download(repo: str):
    import os
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"])
    total = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)
    print(f"cached {repo} -> {path} ({total / 1e9:.1f} GB)")
    vol.commit()
    return path


@app.local_entrypoint()
def main(repo: str = "Qwen/Qwen3.8-27B"):
    print(download.remote(repo))
