# Public baselines: Qwen3.8-27B single-stream decode on one B200

Measured 2026-11-26 on Modal, `gpu="B200"` (`NVIDIA B200, 183359 MiB`, driver 620.70.06).
Every number below is copied from the run output stored in `baseline/results/*.json`
(the same files are on the volume under `/cache/baseline/results/`). Nothing is estimated.

## Method

- One request at a time, streaming, from a client in the same container as the server (localhost).
- Prompt (chat, one user message): `implement the tetris game. output HTML code directly - no explanation.`
  with `chat_template_kwargs: {"enable_thinking": false}`, `max_tokens: 4096`. Prompt is 26 tokens.
- **decode tok/s = completion_tokens / (arrival of last content chunk − arrival of first content chunk)**.
  TTFT = request sent → first content chunk. Per config: 1 warm-up request, then 3 measured runs.
- Every run of every config stopped at the 4096-token limit (`finish_reason: length`), so the
  completion token count is 4096 everywhere. No reasoning text was emitted in any run.
- With speculative decoding one chunk carries several tokens, so the metric counts the first
  chunk's tokens without their time. End-to-end tok/s (4096 / total request time) is in the JSON
  files and is about 0.5% lower at most than the decode figure for the greedy runs.
- Greedy = `temperature: 0`. Sampling = the model card's non-thinking settings
  `temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5`, with `seed` 0, 1, 2 for the three runs.

## Results

### vLLM 0.30.0

| # | Checkpoint | MTP N | Mode | decode tok/s min / median / max | TTFT ms min / median / max | Completion tokens | Draft acceptance |
|---|---|---|---|---|---|---|---|
| 1 | bf16 | none | greedy | 93.5 / **93.5** / 93.5 | 46 / 49 / 50 | 4096 | n/a |
| 2 | bf16 | 1 | greedy | 170.0 / **170.0** / 170.1 | 38 / 43 / 47 | 4096 | 0.971 |
| 2 | bf16 | 2 | greedy | 234.5 / **234.6** / 234.6 | 30 / 36 / 40 | 4096 | 0.937 |
| 2 | bf16 | 3 | greedy | 286.7 / **286.7** / 286.8 | 44 / 44 / 48 | 4096 | 0.909 |
| 2 | bf16 | 4 | greedy | 333.6 / **333.7** / 333.7 | 41 / 46 / 46 | 4096 | 0.887 |
| extra | bf16 | 5 | greedy | 358.9 / **358.9** / 358.9 | 36 / 37 / 37 | 4096 | 0.836 |
| extra | bf16 | 6 | greedy | 376.7 / **376.8** / 376.9 | 39 / 40 / 43 | 4096 | 0.787 |
| extra | bf16 | 8 | greedy | 370.4 / **370.5** / 370.5 | 43 / 43 / 44 | 4096 | 0.684 |
| 3 | bf16 | 1 | sampling | 164.0 / **164.3** / 164.5 | 40 / 43 / 2387 | 4096 | 0.943 |
| 3 | bf16 | 2 | sampling | 222.9 / **223.1** / 226.1 | 30 / 38 / 2193 | 4096 | 0.899 |
| 3 | bf16 | 3 | sampling | 261.8 / **268.3** / 268.4 | 40 / 47 / 48 | 4096 | 0.843 |
| 3 | bf16 | 4 | sampling | 295.1 / **296.4** / 311.1 | 45 / 47 / 3412 | 4096 | 0.795 |
| extra | bf16 | 5 | sampling | 315.5 / **319.7** / 327.4 | 42 / 43 / 3088 | 4096 | 0.744 |
| extra | bf16 | 6 | sampling | 328.9 / **336.7** / 339.4 | 27 / 41 / 3129 | 4096 | 0.698 |
| extra | bf16 | 8 | sampling | 320.7 / **330.7** / 334.3 | 28 / 46 / 3187 | 4096 | 0.604 |
| 4 | FP8 | none | greedy | 111.1 / **111.1** / 111.1 | 22 / 24 / 26 | 4096 | n/a |
| 4 | FP8 | 4 | greedy | 372.2 / **372.2** / 372.4 | 25 / 26 / 33 | 4096 | 0.871 |
| extra | FP8 | 6 | greedy | 381.4 / **381.4** / 381.5 | 52 / 54 / 55 | 4096 | 0.789 |

`#` is the config number from the task brief; "extra" rows go beyond the requested N = 1..4.

- **Best within the requested N = 1..4 is N = 4**: 333.7 tok/s greedy, 296.4 tok/s with sampling (bf16).
- Speed keeps rising past 4 and **peaks at N = 6**: 376.8 tok/s greedy, 336.7 tok/s sampling (bf16);
  N = 8 is slower than N = 6.
- **Fastest configuration measured overall: FP8 + MTP N = 6, greedy, 381.4 tok/s.**
- Draft acceptance = accepted draft tokens / proposed draft tokens over the 3 measured runs, from
  the `vllm:spec_decode_num_accepted_tokens_total` and `..._num_draft_tokens_total` counters.

Per-position acceptance (accepted at position *k* / number of draft rounds) and mean tokens emitted per
verify step, greedy runs:

| Checkpoint | N | Draft rounds (3 runs) | Tokens per step | Acceptance at position 1..N |
|---|---|---|---|---|
| bf16 | 1 | 6234 | 1.97 | 0.971 |
| bf16 | 2 | 4278 | 2.87 | 0.966, 0.907 |
| bf16 | 3 | 3297 | 3.73 | 0.968, 0.914, 0.844 |
| bf16 | 4 | 2700 | 4.55 | 0.978, 0.924, 0.864, 0.783 |
| bf16 | 5 | 2373 | 5.18 | 0.965, 0.908, 0.838, 0.765, 0.704 |
| bf16 | 6 | 2148 | 5.72 | 0.965, 0.890, 0.804, 0.758, 0.687, 0.619 |
| bf16 | 8 | 1902 | 6.47 | 0.948, 0.874, 0.800, 0.719, 0.658, 0.565, 0.487, 0.420 |
| FP8 | 4 | 2742 | 4.48 | 0.965, 0.904, 0.840, 0.774 |
| FP8 | 6 | 2142 | 5.74 | 0.959, 0.895, 0.818, 0.749, 0.688, 0.627 |

Sampling runs, same columns:

| Checkpoint | N | Draft rounds (3 runs) | Tokens per step | Acceptance at position 1..N |
|---|---|---|---|---|
| bf16 | 1 | 6322 | 1.94 | 0.943 |
| bf16 | 2 | 4391 | 2.80 | 0.941, 0.858 |
| bf16 | 3 | 3482 | 3.53 | 0.933, 0.843, 0.754 |
| bf16 | 4 | 2939 | 4.18 | 0.921, 0.832, 0.752, 0.678 |
| bf16 | 5 | 2603 | 4.72 | 0.922, 0.830, 0.742, 0.655, 0.573 |
| bf16 | 6 | 2370 | 5.19 | 0.910, 0.812, 0.731, 0.654, 0.577, 0.505 |
| bf16 | 8 | 2109 | 5.83 | 0.905, 0.812, 0.720, 0.636, 0.555, 0.477, 0.396, 0.329 |

### SGLang 0.5.23

| # | Checkpoint | Speculation | Mode | decode tok/s min / median / max | TTFT ms min / median / max | Completion tokens |
|---|---|---|---|---|---|---|
| 5 | bf16 | none | greedy | 96.7 / **96.8** / 96.8 | 52 / 53 / 84 | 4096 |
| 5 | bf16 | MTP (EAGLE, 3 steps, 4 draft tokens) | greedy | 285.3 / **285.3** / 285.4 | 59 / 61 / 61 | 4096 |

SGLang acceptance statistics were not collected. SGLang sampling and SGLang FP8 were not run.

## Exact versions and flags

### vLLM

- Image: `nvidia/cuda:12.8.1-devel-ubuntu22.04` + Python 3.12, `uv pip install "vllm>=0.17.0" "transformers>=5.8.0"`
  which resolved to **vllm 0.30.0, torch 2.13.0, transformers 5.24.1, tokenizers 0.23.3**.
  The recipe (https://recipes.vllm.ai/Qwen/Qwen3.8-27B) asks for vLLM >= 0.17.0 and transformers >= 5.8.0;
  the stable PyPI release was sufficient, no nightly needed.
- Environment: `VLLM_USE_RUST_FRONTEND=1` (from the recipe), `HF_HOME=/cache`, `HF_HUB_OFFLINE=1`.
- Command (flags from the recipe's single-GPU launch):

  ```
  vllm serve Qwen/Qwen3.8-27B --host 127.0.0.1 --port 8000 --served-model-name qwen \
    --tensor-parallel-size 1 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --reasoning-parser qwen3 --mm-encoder-tp-mode data
  ```

  MTP rows add `--speculative-config '{"method": "mtp", "num_speculative_tokens": N}'`.
  FP8 rows use `Qwen/Qwen3.8-27B-FP8` with the same flags.
- No `--max-model-len`, `--kv-cache-dtype` or `--gpu-memory-utilization` override: max model len 262144,
  bf16 KV cache.
- What the engine log reports: V1 engine, "V2 Model Runner", `FLASHINFER` attention backend
  (`decode_backend=trtllm-gen`, `arch=sm100`), FlashInfer GDN prefill kernel, torch.compile plus
  piecewise CUDA graphs, FlashInfer top-p/top-k sampling.
- The Rust frontend logs that `enable_auto_tool_choice` "currently has no effect in Rust frontend".

### SGLang

- Image: `lmsysorg/sglang:latest` as pulled on 2026-11-26: **sglang 0.5.23, sglang-kernel 0.4.10,
  torch 2.14.1+cu130, transformers 5.19.0, flashinfer 0.7.2**.
- Command:

  ```
  sglang serve --model-path Qwen/Qwen3.8-27B --host 127.0.0.1 --port 30000 --served-model-name qwen \
    --reasoning-parser qwen3 --tool-call-parser qwen3_coder --kv-cache-dtype fp8_e4m3 --chunked-prefill-size 2048
  ```

  MTP row adds `--speculative-algorithm EAGLE --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4`.
- **This is not a verbatim cookbook command.** The cookbook
  (https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8-27B) only exposes its launch command
  through an interactive generator that could not be read, and it does not list the B200. The command
  above is assembled from the flags its "Configuration Tips" section says every recipe carries.
  `--mamba-full-memory-ratio` was left at its default and `--attention-backend` was not set.
- Note the cookbook pins an **FP8 KV cache** (`fp8_e4m3`) even for the bf16 checkpoint, so the SGLang
  rows are not numerically like-for-like with the vLLM bf16 rows (bf16 KV cache).
- Log: linear-attention kernel backend `decode=triton, prefill=triton, verify=triton`, CUDA graphs on.

## Output notes

- Reference completion for the engine comparison: `/cache/baseline/tetris_greedy_bf16.json` on volume
  `qwen38-hf-cache`. It holds the vLLM bf16 greedy no-speculation completion: `text` (10751 chars),
  `token_ids` (4096 ids, taken from the stream via `return_token_ids`, not re-tokenised),
  `prompt_token_ids` (from `/tokenize`), the request parameters and the serve command.
  The completion is truncated at 4096 tokens, so the HTML is not a complete page.
- Greedy output was byte-identical across the warm-up and the 3 measured runs in every greedy config
  (vLLM and SGLang, with and without MTP).
- Greedy output is **not** identical across engines or checkpoints. Compared with the vLLM bf16 reference,
  the first differing character is at offset 346 for SGLang bf16 no-spec, 657 for SGLang bf16 MTP and
  346 for vLLM FP8 MTP N=6. The custom engine should not expect a token-exact match with the reference
  beyond the first few hundred characters.
- Not checked: whether vLLM bf16 greedy output with MTP (N = 1..8) matches the no-spec reference, and
  where vLLM FP8 no-spec / FP8 N=4 diverge. The comparison was added to the script after those runs.
- In 6 of the 7 vLLM sampling configs (all but N = 3) the first measured run (the first request carrying `seed`) had a
  TTFT of 2.2–3.4 s; the other runs were 27–48 ms. Decode tok/s is unaffected because it excludes TTFT.
  The cause was not investigated.

## Not run / failures

- No configuration failed.
- vLLM sampling was only run with MTP on bf16 (N = 1, 2, 3, 4, 5, 6, 8); no-spec sampling and FP8 sampling
  were not run.
- N = 7 was not run. FP8 was run with N = 4 (best of the requested range) and N = 6 (best overall on bf16) only.
- SGLang: sampling, FP8, and MTP depths other than the cookbook's 3 steps / 4 draft tokens were not run.

## Re-running

```
modal run baseline/modal_vllm.py --model bf16 --spec 0 --save-reference      # config 1 + reference file
modal run baseline/modal_vllm.py --model bf16 --spec 1,2,3,4 --sampling      # configs 2 and 3
modal run baseline/modal_vllm.py --model bf16 --spec 5,6,8 --sampling        # extra depths
modal run baseline/modal_vllm.py --model fp8 --spec 0,4                      # config 4
modal run baseline/modal_vllm.py --model fp8 --spec 6                        # FP8 at the best depth
modal run baseline/modal_sglang.py --spec 0,1                                # config 5
```

Each command starts one B200 container, runs its `vllm serve` / `sglang serve` processes back to back,
and exits; nothing is deployed. Server start-up took 96–501 s per configuration.

## GPU time used

About 78 minutes of server-up time summed over 7 B200 containers (start-up plus requests, from the
recorded timings), roughly 85 minutes (about 1.4 B200-hours) including container boot and teardown.
Two containers ran concurrently for part of that. All apps have exited.
