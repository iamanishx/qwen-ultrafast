"""Public-baseline single-stream decode speed of Qwen3.8-27B under SGLang on one B200.

Same prompt / metric / client as baseline/modal_vllm.py. The SGLang cookbook
(https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8-27B) only exposes its launch
command through an interactive generator, so the command here is assembled from the
flags its "Configuration Tips" section says every recipe carries:
`--reasoning-parser qwen3 --tool-call-parser qwen3_coder --kv-cache-dtype fp8_e4m3
--chunked-prefill-size 2048`, plus for MTP
`--speculative-algorithm EAGLE --speculative-num-steps 3 --speculative-eagle-topk 1
--speculative-num-draft-tokens 4`.

    modal run baseline/modal_sglang.py                    # no-spec and MTP, greedy
    modal run baseline/modal_sglang.py --spec 1 --sampling
    modal run baseline/modal_sglang.py --model fp8 --extra-args "--attention-backend flashinfer"

--spec is a comma list of 0 (no speculation) / 1 (cookbook MTP flags).
Results: baseline/results/sglang_<model>_<tag>.json and /cache/baseline/results/.
"""
import json
import os
import pathlib
import time

import modal

MODELS = {"bf16": "Qwen/Qwen3.8-27B", "fp8": "Qwen/Qwen3.8-27B-FP8"}
PROMPT = "implement the tetris game. output HTML code directly - no explanation."
PORT = 30000
SERVED = "qwen"
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
GREEDY = {"temperature": 0}
MTP_FLAGS = ["--speculative-algorithm", "EAGLE", "--speculative-num-steps", "3",
             "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", "4"]

app = modal.App("qwen38-baseline-sglang")
vol = modal.Volume.from_name("qwen38-hf-cache", create_if_missing=True)
image = (
    modal.Image.from_registry("lmsysorg/sglang:latest")
    .entrypoint([])
    .env({"HF_HOME": "/cache", "HF_HUB_OFFLINE": "1"})
)


def _serve_cmd(repo: str, spec: int, extra_args: str) -> list[str]:
    import shlex

    cmd = ["sglang", "serve", "--model-path", repo, "--host", "127.0.0.1", "--port", str(PORT),
           "--served-model-name", SERVED,
           "--reasoning-parser", "qwen3", "--tool-call-parser", "qwen3_coder",
           "--kv-cache-dtype", "fp8_e4m3", "--chunked-prefill-size", "2048"]
    return cmd + (MTP_FLAGS if spec else []) + shlex.split(extra_args)


def _stream_once(sess, params: dict, max_tokens: int) -> dict:
    body = {"model": SERVED, "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}, **params}
    text, usage, finish = [], None, None
    t_first = t_last = None
    n_chunks = reasoning_chars = 0
    t0 = time.perf_counter()
    with sess.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", json=body, stream=True, timeout=600) as r:
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:2000]}")
        for raw in r.iter_lines():
            line = raw.decode("utf-8", "replace")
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
                reasoning_chars += len(d.get("reasoning_content") or d.get("reasoning") or "")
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
        raise RuntimeError(f"no usage / no content in stream (usage={usage}, chunks={n_chunks}, "
                           f"reasoning_chars={reasoning_chars})")
    ct, window = usage["completion_tokens"], t_last - t_first
    return {"completion_tokens": ct, "prompt_tokens": usage.get("prompt_tokens"), "finish_reason": finish,
            "ttft_s": t_first - t0, "decode_window_s": window,
            "decode_tps": ct / window if window > 0 else None, "e2e_tps": ct / (t_end - t0),
            "total_s": t_end - t0, "content_chunks": n_chunks, "reasoning_chars": reasoning_chars,
            "text": "".join(text)}


def _stats(runs, key):
    import statistics

    v = [r[key] for r in runs]
    return {"min": min(v), "median": statistics.median(v), "max": max(v)}


@app.function(image=image, gpu="B200", volumes={"/cache": vol}, timeout=60 * 60, cpu=8, memory=65536)
def bench(model: str, specs: list[int], sampling: bool, runs: int, max_tokens: int,
          extra_args: str, tag: str) -> dict:
    import signal
    import subprocess

    import requests

    repo = MODELS[model]
    env_info = {
        "gpu": subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True).stdout.strip(),
        "pip": subprocess.run(
            "pip list 2>/dev/null | grep -iE '^(sglang|torch|transformers|flashinfer[-_a-z]*|sglang[-_a-z]*) '",
            shell=True, capture_output=True, text=True).stdout.strip().splitlines(),
    }
    print("ENV", json.dumps(env_info), flush=True)
    # reference completion written by modal_vllm.py --save-reference, for an output cross-check
    ref_text = None
    try:
        ref_text = json.load(open("/cache/baseline/tetris_greedy_bf16.json"))["text"]
    except Exception:
        pass
    out = {"model": repo, "env": env_info, "prompt": PROMPT, "max_tokens": max_tokens, "configs": []}

    for spec in specs:
        cmd = _serve_cmd(repo, spec, extra_args)
        cfg = {"mtp": bool(spec), "cmd": " ".join(cmd), "results": {}}
        out["configs"].append(cfg)
        log_path = f"/tmp/sglang_{model}_spec{spec}.log"
        print(f"\n===== mtp={bool(spec)}: {cfg['cmd']}", flush=True)
        t_start = time.time()
        log = open(log_path, "w")
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            sess = requests.Session()
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"sglang exited with code {proc.returncode}")
                if time.time() - t_start > 20 * 60:
                    raise RuntimeError("sglang not healthy after 20 min")
                try:
                    if sess.get(f"http://127.0.0.1:{PORT}/health_generate", timeout=30).status_code == 200:
                        break
                except requests.RequestException:
                    pass
                time.sleep(3)
            cfg["startup_s"] = time.time() - t_start
            print(f"server healthy after {cfg['startup_s']:.0f}s", flush=True)
            for mode, params in [("greedy", GREEDY)] + ([("sampling", SAMPLING)] if sampling else []):
                warm = _stream_once(sess, params, max_tokens)
                print(f"[{mode}] warm-up: {warm['completion_tokens']} tok, {warm['decode_tps']:.1f} tok/s, "
                      f"finish={warm['finish_reason']}", flush=True)
                rs = []
                for i in range(runs):
                    p = dict(params) if mode == "greedy" else {**params, "seed": i}
                    r = _stream_once(sess, p, max_tokens)
                    print(f"[{mode}] run {i}: {r['completion_tokens']} tok, decode {r['decode_tps']:.2f} tok/s, "
                          f"e2e {r['e2e_tps']:.2f} tok/s, ttft {r['ttft_s'] * 1000:.0f} ms, "
                          f"chunks {r['content_chunks']}, finish={r['finish_reason']}", flush=True)
                    rs.append(r)
                res = {"params": params, "decode_tps": _stats(rs, "decode_tps"), "e2e_tps": _stats(rs, "e2e_tps"),
                       "ttft_ms": {k: v * 1000 for k, v in _stats(rs, "ttft_s").items()},
                       "completion_tokens": [r["completion_tokens"] for r in rs],
                       "prompt_tokens": rs[0]["prompt_tokens"],
                       "finish_reasons": [r["finish_reason"] for r in rs],
                       "reasoning_chars": [r["reasoning_chars"] for r in rs],
                       "runs_identical_text": len({r["text"] for r in rs} | {warm["text"]}) == 1,
                       "runs": [{k: v for k, v in r.items() if k != "text"} for r in rs]}
                if mode == "greedy" and ref_text is not None:
                    a, n = rs[0]["text"], 0
                    while n < min(len(a), len(ref_text)) and a[n] == ref_text[n]:
                        n += 1
                    res["common_prefix_chars_with_vllm_reference"] = n
                    res["chars"], res["vllm_reference_chars"] = len(a), len(ref_text)
                cfg["results"][mode] = res
                print(f"[{mode}] SUMMARY mtp={bool(spec)} decode tok/s {res['decode_tps']}", flush=True)
        except Exception as e:
            cfg["error"] = repr(e)
            print(f"!!!!! mtp={bool(spec)} FAILED: {e!r}", flush=True)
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
                "server_args", "ServerArgs", "accept len", "attention", "backend", "WARNING", "ERROR", "version"))]
            dec = [l for l in lines if "Decode batch" in l]
            cfg["log_highlights"] = [l[:3000] for l in keep[:40]] + dec[-12:]
            if "error" in cfg:
                cfg["log_tail"] = lines[-80:]
                print("\n".join(lines[-80:]), flush=True)
            else:
                print("\n".join(l[:600] for l in cfg["log_highlights"]), flush=True)
            time.sleep(5)

    os.makedirs("/cache/baseline/results", exist_ok=True)
    with open(f"/cache/baseline/results/sglang_{model}_{tag}.json", "w") as f:
        json.dump(out, f, indent=1)
    vol.commit()
    return out


@app.local_entrypoint()
def main(model: str = "bf16", spec: str = "0,1", sampling: bool = False, runs: int = 3,
         max_tokens: int = 4096, extra_args: str = "", tag: str = ""):
    specs = [int(s) for s in spec.split(",")]
    tag = tag or "spec" + "-".join(map(str, specs)) + ("_samp" if sampling else "")
    out = bench.remote(model, specs, sampling, runs, max_tokens, extra_args, tag)
    dst = pathlib.Path(__file__).parent / "results" / f"sglang_{model}_{tag}.json"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {dst}")
    print("| model | MTP | mode | decode tok/s min/med/max | TTFT ms med | completion tokens |")
    print("|---|---|---|---|---|---|")
    for c in out["configs"]:
        if "error" in c:
            print(f"| {model} | {c['mtp']} | - | FAILED: {c['error'][:80]} | | |")
        for mode, r in c["results"].items():
            d = r["decode_tps"]
            print(f"| {model} | {c['mtp']} | {mode} | {d['min']:.1f} / {d['median']:.1f} / {d['max']:.1f} "
                  f"| {r['ttft_ms']['median']:.0f} | {r['completion_tokens']} |")
