"""Public-baseline single-stream decode speed of Qwen3.8-27B under vLLM on one B200.

Everything heavy runs on Modal; the local side only prints / stores small JSON results.

One GPU container serves several `vllm serve` configurations back to back (one server
process per speculative-decoding setting), benchmarks each from a streaming client on
localhost, then exits. Nothing is deployed, so no GPU is left idling.

Commands (run from the repo root):

    # (1) bf16, greedy, no speculative decoding; also writes the reference completion
    #     to /cache/baseline/tetris_greedy_bf16.json on the volume
    modal run baseline/modal_vllm.py --model bf16 --spec 0 --save-reference

    # (2)+(3) bf16, MTP speculative decoding N=1..4, greedy and model-card sampling
    modal run baseline/modal_vllm.py --model bf16 --spec 1,2,3,4 --sampling

    # (4) FP8 checkpoint, greedy, without and with MTP (N = best from (2))
    modal run baseline/modal_vllm.py --model fp8 --spec 0,3

    # everything bf16 in one container
    modal run baseline/modal_vllm.py --model bf16 --spec 0,1,2,3,4 --sampling --save-reference

Options: --runs 3, --max-tokens 4096, --rust-frontend/--no-rust-frontend,
--extra-args "<more vllm serve flags>", --tag <suffix for the result file>.
Results: baseline/results/vllm_<model>_<tag>.json (local) and
/cache/baseline/results/ on the volume.
"""
import json
import os
import pathlib
import time

import modal

MODELS = {"bf16": "Qwen/Qwen3.8-27B", "fp8": "Qwen/Qwen3.8-27B-FP8"}
PROMPT = "implement the tetris game. output HTML code directly - no explanation."
PORT = 8000
SERVED = "qwen"
# Model-card sampling settings for non-thinking mode.
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
GREEDY = {"temperature": 0}

app = modal.App("qwen38-baseline-vllm")
vol = modal.Volume.from_name("qwen38-hf-cache", create_if_missing=True)

# Recipe (https://recipes.vllm.ai/Qwen/Qwen3.8-27B): vLLM >= 0.17.0 and
# transformers >= 5.8.0. CUDA *devel* base because flashinfer JIT-compiles kernels.
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm>=0.17.0", "transformers>=5.8.0", "httpx")
    .env({"HF_HOME": "/cache", "HF_HUB_OFFLINE": "1", "VLLM_DO_NOT_TRACK": "1"})
)


def _serve_cmd(repo: str, spec: int, extra_args: str) -> list[str]:
    import shlex

    cmd = [
        "vllm", "serve", repo,
        "--host", "127.0.0.1", "--port", str(PORT),
        "--served-model-name", SERVED,
        # flags from the vLLM recipe's single-GPU BF16 launch
        "--tensor-parallel-size", "1",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen3_coder",
        "--reasoning-parser", "qwen3",
        "--mm-encoder-tp-mode", "data",
    ]
    if spec > 0:
        cmd += ["--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": spec})]
    return cmd + shlex.split(extra_args)


def _stream_once(client, params: dict, max_tokens: int, want_ids: bool = False) -> dict:
    """One streaming chat completion; timestamps every SSE chunk on arrival."""
    body = {
        "model": SERVED,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        **params,
    }
    if want_ids:
        body["return_token_ids"] = True
    text, reasoning, ids = [], [], []
    usage, finish = None, None
    t_first = t_last = None
    n_chunks = 0
    t0 = time.perf_counter()
    with client.stream("POST", "/v1/chat/completions", json=body) as r:
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.read().decode()[:2000]}")
        for line in r.iter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            now = time.perf_counter()
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                rc = d.get("reasoning_content") or d.get("reasoning")
                if rc:
                    reasoning.append(rc)
                tok = ch.get("token_ids") or d.get("token_ids")
                if tok:
                    ids.extend(tok)
                if d.get("content"):
                    text.append(d["content"])
                    n_chunks += 1
                    if t_first is None:
                        t_first = now
                    t_last = now
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    t_end = time.perf_counter()
    if usage is None or t_first is None:
        raise RuntimeError(f"no usage / no content in stream (usage={usage}, chunks={n_chunks})")
    ct = usage["completion_tokens"]
    window = t_last - t_first
    return {
        "completion_tokens": ct,
        "prompt_tokens": usage.get("prompt_tokens"),
        "finish_reason": finish,
        "ttft_s": t_first - t0,
        "decode_window_s": window,
        # the metric asked for: completion_tokens / (t_last_token - t_first_content_token)
        "decode_tps": ct / window if window > 0 else None,
        "e2e_tps": ct / (t_end - t0),
        "total_s": t_end - t0,
        "content_chunks": n_chunks,
        "reasoning_chars": sum(map(len, reasoning)),
        "text": "".join(text),
        "token_ids": ids,
    }


def _spec_metrics(client) -> dict:
    out = {}
    try:
        for line in client.get("/metrics").text.splitlines():
            if line.startswith("vllm:spec_decode") and not line.startswith("#"):
                k, v = line.rsplit(" ", 1)
                out[k] = float(v)
    except Exception as e:  # metrics are best effort
        out["error"] = repr(e)
    return out


def _stats(runs: list[dict], key: str) -> dict:
    import statistics

    v = [r[key] for r in runs]
    return {"min": min(v), "median": statistics.median(v), "max": max(v)}


@app.function(image=image, gpu="B200", volumes={"/cache": vol}, timeout=75 * 60, cpu=8, memory=65536)
def bench(model: str, specs: list[int], sampling: bool, save_reference: bool, runs: int,
          max_tokens: int, rust_frontend: bool, extra_args: str, tag: str) -> dict:
    import signal
    import subprocess

    import httpx

    repo = MODELS[model]
    env_info = {
        "gpu": subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True).stdout.strip(),
        "pip": subprocess.run(
            "pip list 2>/dev/null | grep -iE '^(vllm|torch|transformers|flashinfer|xformers|tokenizers) '",
            shell=True, capture_output=True, text=True).stdout.strip().splitlines(),
    }
    print("ENV", json.dumps(env_info), flush=True)
    # bf16 greedy no-spec completion from an earlier --save-reference run, for an output cross-check
    ref_text = None
    try:
        ref_text = json.load(open("/cache/baseline/tetris_greedy_bf16.json"))["text"]
    except Exception:
        pass
    out = {"model": repo, "env": env_info, "prompt": PROMPT, "max_tokens": max_tokens,
           "rust_frontend": rust_frontend, "configs": []}

    for spec in specs:
        cmd = _serve_cmd(repo, spec, extra_args)
        cfg = {"spec_tokens": spec, "cmd": " ".join(cmd), "results": {}}
        out["configs"].append(cfg)
        log_path = f"/tmp/vllm_{model}_spec{spec}.log"
        env = dict(os.environ)
        if rust_frontend:
            env["VLLM_USE_RUST_FRONTEND"] = "1"
        print(f"\n===== spec={spec}: {cfg['cmd']}", flush=True)
        t_start = time.time()
        log = open(log_path, "w")
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            client = httpx.Client(base_url=f"http://127.0.0.1:{PORT}", timeout=httpx.Timeout(600, connect=5))
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"vllm serve exited with code {proc.returncode}")
                if time.time() - t_start > 25 * 60:
                    raise RuntimeError("vllm serve not healthy after 25 min")
                try:
                    if client.get("/health").status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(3)
            cfg["startup_s"] = time.time() - t_start
            print(f"server healthy after {cfg['startup_s']:.0f}s", flush=True)

            modes = [("greedy", GREEDY)] + ([("sampling", SAMPLING)] if sampling else [])
            for mode, params in modes:
                want_ref = save_reference and mode == "greedy" and spec == 0
                warm = _stream_once(client, params, max_tokens, want_ids=want_ref)
                print(f"[{mode}] warm-up: {warm['completion_tokens']} tok, "
                      f"{warm['decode_tps']:.1f} tok/s, finish={warm['finish_reason']}", flush=True)
                m0 = _spec_metrics(client)
                rs = []
                for i in range(runs):
                    p = dict(params) if mode == "greedy" else {**params, "seed": i}
                    r = _stream_once(client, p, max_tokens)
                    print(f"[{mode}] run {i}: {r['completion_tokens']} tok, decode {r['decode_tps']:.2f} tok/s, "
                          f"e2e {r['e2e_tps']:.2f} tok/s, ttft {r['ttft_s'] * 1000:.0f} ms, "
                          f"chunks {r['content_chunks']}, finish={r['finish_reason']}", flush=True)
                    rs.append(r)
                m1 = _spec_metrics(client)
                res = {
                    "params": params,
                    "decode_tps": _stats(rs, "decode_tps"),
                    "e2e_tps": _stats(rs, "e2e_tps"),
                    "ttft_ms": {k: v * 1000 for k, v in _stats(rs, "ttft_s").items()},
                    "completion_tokens": [r["completion_tokens"] for r in rs],
                    "prompt_tokens": rs[0]["prompt_tokens"],
                    "finish_reasons": [r["finish_reason"] for r in rs],
                    "reasoning_chars": [r["reasoning_chars"] for r in rs],
                    "runs_identical_text": len({r["text"] for r in rs} | {warm["text"]}) == 1,
                    "spec_metrics_delta": {k: m1[k] - m0.get(k, 0.0) for k in m1
                                           if isinstance(m1[k], float) and m1[k] - m0.get(k, 0.0) != 0},
                    "runs": [{k: v for k, v in r.items() if k not in ("text", "token_ids")} for r in rs],
                }
                if mode == "greedy" and ref_text is not None:
                    n, t = 0, rs[0]["text"]
                    while n < min(len(t), len(ref_text)) and t[n] == ref_text[n]:
                        n += 1
                    res["common_prefix_chars_with_reference"] = n
                    res["chars"], res["reference_chars"] = len(t), len(ref_text)
                d = res["spec_metrics_delta"]
                acc = next((v for k, v in d.items() if "num_accepted_tokens_total" in k and "per_pos" not in k), None)
                drf = next((v for k, v in d.items() if "num_draft_tokens_total" in k), None)
                if acc is not None and drf:
                    res["acceptance_rate"] = acc / drf
                cfg["results"][mode] = res
                print(f"[{mode}] SUMMARY spec={spec} decode tok/s {res['decode_tps']} "
                      f"acceptance={res.get('acceptance_rate')}", flush=True)

                if want_ref:
                    ref = {"model": repo, "engine": "vllm", "env": env_info, "cmd": cfg["cmd"],
                           "prompt": PROMPT, "request": {**params, "max_tokens": max_tokens,
                                                         "chat_template_kwargs": {"enable_thinking": False}},
                           "completion_tokens": warm["completion_tokens"],
                           "prompt_tokens": warm["prompt_tokens"],
                           "finish_reason": warm["finish_reason"],
                           "text": warm["text"],
                           "measured_runs_identical_text": res["runs_identical_text"]}
                    if warm["token_ids"]:
                        ref["token_ids"], ref["token_ids_source"] = warm["token_ids"], "return_token_ids (stream)"
                    else:
                        try:
                            t = client.post("/tokenize", json={"model": SERVED, "prompt": warm["text"],
                                                               "add_special_tokens": False}).json()
                            ref["token_ids"] = t["tokens"]
                            ref["token_ids_source"] = "re-tokenized text via /tokenize (no special tokens, no EOS)"
                        except Exception as e:
                            ref["token_ids"], ref["token_ids_source"] = None, f"unavailable: {e!r}"
                    try:
                        t = client.post("/tokenize", json={
                            "model": SERVED, "messages": [{"role": "user", "content": PROMPT}],
                            "add_generation_prompt": True,
                            "chat_template_kwargs": {"enable_thinking": False}}).json()
                        ref["prompt_token_ids"] = t["tokens"]
                    except Exception as e:
                        ref["prompt_token_ids"] = None
                        ref["prompt_token_ids_error"] = repr(e)
                    os.makedirs("/cache/baseline", exist_ok=True)
                    with open("/cache/baseline/tetris_greedy_bf16.json", "w") as f:
                        json.dump(ref, f)
                    vol.commit()
                    n = len(ref["token_ids"]) if ref["token_ids"] else 0
                    print(f"reference saved: {n} token ids ({ref['token_ids_source']}), "
                          f"usage says {ref['completion_tokens']}", flush=True)
                    cfg["reference"] = {"token_ids_len": n, "token_ids_source": ref["token_ids_source"],
                                        "completion_tokens": ref["completion_tokens"]}
        except Exception as e:
            cfg["error"] = repr(e)
            print(f"!!!!! spec={spec} FAILED: {e!r}", flush=True)
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=60)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass
            log.close()
            lines = open(log_path, errors="replace").read().splitlines()
            keep = [l for l in lines if any(s in l for s in (
                "non-default args", "Initializing a V1 LLM engine", "SpecDecoding", "Speculative",
                "speculative", "Using", "resolved query dtypes", "quantization", "Launching Rust",
                "has no effect", "WARNING", "ERROR")) and "log_stats" not in l]
            cfg["log_highlights"] = keep[:60]
            if "error" in cfg:
                cfg["log_tail"] = lines[-80:]
                print("\n".join(lines[-80:]), flush=True)
            else:
                print("\n".join(keep[:60]), flush=True)
            time.sleep(5)  # let the GPU memory drain before the next server

    os.makedirs("/cache/baseline/results", exist_ok=True)
    with open(f"/cache/baseline/results/vllm_{model}_{tag}.json", "w") as f:
        json.dump(out, f, indent=1)
    vol.commit()
    return out


@app.local_entrypoint()
def main(model: str = "bf16", spec: str = "0", sampling: bool = False, save_reference: bool = False,
         runs: int = 3, max_tokens: int = 4096, rust_frontend: bool = True, extra_args: str = "",
         tag: str = ""):
    specs = [int(s) for s in spec.split(",")]
    tag = tag or "spec" + "-".join(map(str, specs)) + ("_samp" if sampling else "")
    out = bench.remote(model, specs, sampling, save_reference, runs, max_tokens, rust_frontend, extra_args, tag)
    dst = pathlib.Path(__file__).parent / "results" / f"vllm_{model}_{tag}.json"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {dst}")
    print("| model | spec N | mode | decode tok/s min/med/max | TTFT ms med | completion tokens | acceptance |")
    print("|---|---|---|---|---|---|---|")
    for c in out["configs"]:
        if "error" in c:
            print(f"| {model} | {c['spec_tokens']} | - | FAILED: {c['error'][:80]} | | | |")
        for mode, r in c["results"].items():
            d, acc = r["decode_tps"], r.get("acceptance_rate")
            print(f"| {model} | {c['spec_tokens']} | {mode} | {d['min']:.1f} / {d['median']:.1f} / {d['max']:.1f} "
                  f"| {r['ttft_ms']['median']:.0f} | {r['completion_tokens']} "
                  f"| {'' if acc is None else f'{acc:.3f}'} |")
