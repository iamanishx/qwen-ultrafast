"""Reference dump from Hugging Face Transformers for `quf-run --ref`.

Writes the prompt's token ids, the top-5 logits at every prompt position and the greedy
continuation, all computed by the stock bf16 implementation.

    python tools/reference.py --model /path/to/Qwen3.8-27B --out ref.json
"""
import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT = "implement the tetris game. output HTML code directly - no explanation."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--new-tokens", type=int, default=192)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    text = tok.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
    with torch.no_grad():
        logits = model(input_ids=ids).logits[0].float()
        vals, idx = logits.topk(5, dim=-1)
        out = model.generate(input_ids=ids, max_new_tokens=args.new_tokens, do_sample=False)
    greedy = out[0, ids.shape[1]:].tolist()
    dump = {
        "prompt": args.prompt,
        "rendered": text,
        "prompt_ids": ids[0].tolist(),
        "top": [[[int(i), float(v)] for i, v in zip(ri, rv)] for ri, rv in zip(idx.tolist(), vals.tolist())],
        "greedy_ids": greedy,
        "greedy_text": tok.decode(greedy),
    }
    with open(args.out, "w") as f:
        json.dump(dump, f)
    print(f"{ids.shape[1]} prompt tokens, {len(greedy)} greedy tokens -> {args.out}")
    print(dump["greedy_text"][:400])


if __name__ == "__main__":
    main()
