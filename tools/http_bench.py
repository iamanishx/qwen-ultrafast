"""Single-stream decode speed through the OpenAI-compatible API (same method as baseline/).

decode tok/s = completion_tokens / (last content chunk - first content chunk).
"""
import argparse, json, statistics, time, urllib.request

TETRIS = "implement the tetris game. output HTML code directly - no explanation."


def one(url, body):
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    sent = time.perf_counter()
    first = last = None
    usage, finish, text = None, None, []
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            usage = ev.get("usage") or usage
            for ch in ev.get("choices", []):
                finish = ch.get("finish_reason") or finish
                piece = ch.get("delta", {}).get("content")
                if piece:
                    last = time.perf_counter()
                    first = first or last
                    text.append(piece)
    done = time.perf_counter()
    n = usage["completion_tokens"]
    return {"completion_tokens": n, "finish_reason": finish, "ttft_ms": (first - sent) * 1e3,
            "decode_tok_s": n / (last - first), "e2e_tok_s": n / (done - sent), "chars": len("".join(text))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--prompt", default=TETRIS)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--sampling", action="store_true", help="temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5")
    ap.add_argument("--label", default="")
    ap.add_argument("--json")
    a = ap.parse_args()
    body = {"model": "m", "messages": [{"role": "user", "content": a.prompt}], "max_tokens": a.max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    body.update({"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5} if a.sampling else {"temperature": 0})
    one(a.url, dict(body, seed=0))  # warm-up
    runs = [one(a.url, dict(body, seed=s)) for s in range(a.runs)]
    d = [r["decode_tok_s"] for r in runs]
    t = [r["ttft_ms"] for r in runs]
    print(f"{a.label} {'sampling' if a.sampling else 'greedy'}: decode tok/s min/median/max {min(d):.1f} / {statistics.median(d):.1f} / {max(d):.1f}"
          f" | e2e {statistics.median(r['e2e_tok_s'] for r in runs):.1f} | TTFT ms {min(t):.0f} / {statistics.median(t):.0f} / {max(t):.0f}"
          f" | tokens {[r['completion_tokens'] for r in runs]} finish {[r['finish_reason'] for r in runs]}", flush=True)
    if a.json:
        json.dump({"label": a.label, "sampling": a.sampling, "runs": runs}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
