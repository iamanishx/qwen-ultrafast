"""Build, test and benchmark qwen-ultrafast on Modal.

    modal run modal/app.py::check                  # compile everything (CPU only, no GPU billed)
    modal run modal/app.py::test                   # correctness vs Hugging Face on a B200
    modal run modal/app.py::bench                  # tetris prompt, decode speed on a B200
    modal run modal/app.py::bench --args "--drafts 4 --temperature 0.7 --top-p 0.8"
    modal run modal/app.py::serve_bench            # the HTTP server, measured like baseline/
    modal run modal/app.py::shell --cmd "nvidia-smi"

Weights come from the `qwen38-hf-cache` volume (fill it with modal/download.py). Build
artifacts live in the `qwen-ultrafast-build` volume so rebuilds are incremental.
"""
import modal

app = modal.App("qwen-ultrafast")

weights = modal.Volume.from_name("qwen38-hf-cache", create_if_missing=True)
build = modal.Volume.from_name("qwen-ultrafast-build", create_if_missing=True)

MODEL = "Qwen/Qwen3.8-27B"
TETRIS = "implement the tetris game. output HTML code directly - no explanation."

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("build-essential", "pkg-config", "curl", "ca-certificates", "git", "cmake", "clang")
    .run_commands(
        "curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable",
    )
    .pip_install("torch", "transformers>=5.8", "accelerate", "huggingface_hub[hf_xet]>=1.0")
    .env(
        {
            "PATH": "/root/.cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "HF_HOME": "/cache",
            "HF_HUB_OFFLINE": "1",
            "CARGO_TARGET_DIR": "/build/target",
            "CARGO_HOME": "/build/cargo-home",
            "RUSTUP_HOME": "/root/.rustup",
            "QUF_SM": "sm_100a",
        }
    )
    .add_local_dir(
        ".",
        remote_path="/src",
        ignore=["target", ".git", "baseline", "**/__pycache__", "models"],
    )
)

VOLUMES = {"/cache": weights, "/build": build}
BIN = "/build/target/release/quf-run"


def sh(cmd: str, check: bool = True) -> int:
    import subprocess

    print(f"$ {cmd}", flush=True)
    proc = subprocess.run(cmd, shell=True, cwd="/src")
    if check and proc.returncode != 0:
        raise SystemExit(f"command failed with status {proc.returncode}: {cmd}")
    return proc.returncode


def model_dir(model: str = MODEL) -> str:
    import glob

    snapshots = sorted(glob.glob(f"/cache/hub/models--{model.replace('/', '--')}/snapshots/*"))
    if not snapshots:
        raise SystemExit(f"{model} is not in the volume; run modal/download.py --repo {model} first")
    return snapshots[-1]


def sync_sources(src: str = "/src", dst: str = "/build/src"):
    """Mirror the mounted sources into the build volume, rewriting only files whose bytes
    changed. Cargo decides what to rebuild from mtimes, and the mount carries the mtimes of
    the developer's machine, whose clock need not agree with the container's."""
    import os

    keep = set()
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d not in ("target", ".git", "__pycache__")]
        for name in files:
            a = os.path.join(root, name)
            rel = os.path.relpath(a, src)
            keep.add(rel)
            b = os.path.join(dst, rel)
            data = open(a, "rb").read()
            if not os.path.exists(b) or open(b, "rb").read() != data:
                os.makedirs(os.path.dirname(b), exist_ok=True)
                with open(b, "wb") as f:
                    f.write(data)
    for root, _, files in os.walk(dst):
        for name in files:
            b = os.path.join(root, name)
            if os.path.relpath(b, dst) not in keep:
                os.remove(b)


def cargo_build():
    sync_sources()
    rc = sh("cd /build/src && bash modal/build.sh", check=False)
    build.commit()
    if rc != 0:
        raise SystemExit("build failed")


@app.function(image=image, volumes=VOLUMES, timeout=1800, cpu=16, memory=16384)
def check():
    """Compile the kernels and the Rust workspace without a GPU."""
    cargo_build()
    sh(f"ls -la {BIN}")


GPU = dict(image=image, volumes=VOLUMES, gpu="B200", cpu=16, memory=98304, timeout=3600)


@app.function(**GPU)
def test(args: str = ""):
    """Logits and greedy output against Hugging Face Transformers; drafting is lossless."""
    import os

    cargo_build()
    ref = "/cache/ref/tetris.json"
    if not os.path.exists(ref):
        os.makedirs("/cache/ref", exist_ok=True)
        sh(f"python tools/reference.py --model {model_dir()} --out {ref}")
        weights.commit()
    sh(f"{BIN} --model {model_dir()} --ref {ref} {args}")


@app.function(**GPU)
def bench(args: str = "", prompt: str = TETRIS, runs: int = 3, max_tokens: int = 4096):
    """Single-stream decode speed on the tetris prompt."""
    import shlex

    cargo_build()
    sh(
        f"{BIN} --model {model_dir()} --prompt {shlex.quote(prompt)} --runs {runs} "
        f"--max-tokens {max_tokens} --quiet --json /tmp/bench.json {args}"
    )
    sh("cat /tmp/bench.json")


@app.function(**GPU)
def shell(cmd: str = "nvidia-smi", build_first: bool = False):
    """Run an arbitrary command in the GPU container; {BIN}, {MODEL_DIR} and {FP8_DIR} are
    substituted."""
    if build_first:
        cargo_build()
    cmd = cmd.replace("{BIN}", BIN).replace("{MODEL_DIR}", model_dir())
    if "{FP8_DIR}" in cmd:
        cmd = cmd.replace("{FP8_DIR}", model_dir(MODEL + "-FP8"))
    sh(cmd)


@app.function(**GPU)
def serve_bench(out: str = "/cache/quf_results"):
    """Start the OpenAI-compatible server for the bf16 and FP8 checkpoints and measure the
    tetris prompt over HTTP (greedy and sampling), the way baseline/ measures vLLM and SGLang."""
    cargo_build()
    sh(f"bash tools/serve_bench.sh /build/target/release/quf-server {model_dir()} {model_dir(MODEL + '-FP8')} {out}")
    weights.commit()
