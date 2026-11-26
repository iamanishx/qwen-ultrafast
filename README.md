# qwen-ultrafast

A single-stream inference engine for [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)
written from scratch in Rust and CUDA for one NVIDIA B200. No PyTorch, no cuBLAS, no
framework at run time: the Rust host loads the safetensors checkpoint, drives the CUDA driver
API directly, and every matrix product runs in hand-written tensor-core kernels.

It is faster than vLLM and SGLang at decoding one sequence on the same GPU, and its output
with speculative drafting is bit-identical to its output without it.

## Results

One B200 on Modal, one request at a time, measured over the OpenAI-compatible HTTP API from a
client in the same container. Prompt: `implement the tetris game. output HTML code directly -
no explanation.` (26 prompt tokens, thinking off), 4096 completion tokens, one warm-up request
then three measured runs. Decode tok/s = completion tokens / (last content chunk − first
content chunk). Median of the three runs:

| Checkpoint | Mode | qwen-ultrafast | vLLM 0.30.0 (best MTP depth) | SGLang 0.5.23 |
|---|---|---|---|---|
| bf16 | greedy | **396.1** | 376.8 (MTP 6) | 285.3 (MTP) |
| bf16 | sampling | **361.7** | 336.7 (MTP 6) | not run |
| FP8 (`Qwen/Qwen3.8-27B-FP8`) | greedy | **424.4** | 381.4 (MTP 6) | not run |
| FP8 | sampling | **376.4** | not run | not run |

Sampling is the model card's non-thinking setting: temperature 0.7, top_p 0.8, top_k 20,
presence_penalty 1.5, seeds 0, 1, 2.

Things the table does not show:

- **Time to first token is worse here**: 60–64 ms against roughly 25–55 ms for the vLLM configurations above.
  Prefill runs through the same 8-row kernels as decoding and has not been optimised.
- **Without drafting this engine is slower than vLLM**: 83.7 tok/s against 93.5 (bf16, greedy).
  The win comes from a cheaper draft-and-verify step (7 drafts per step, about 6.1 tokens
  accepted per 15.4 ms step on this prompt), not from a faster plain forward pass.
- These are numbers for one prompt that produces HTML/JavaScript, which the MTP head predicts
  well. Text that is harder to draft will be slower for every engine in the table.
- The baselines serve many concurrent requests; this engine serves exactly one at a time.

Raw runs are in [`results/`](results) (this engine) and [`baseline/results/`](baseline/results);
the baseline method, versions and flags are in [`baseline/RESULTS.md`](baseline/RESULTS.md).

## Correctness

`modal run modal/app.py::test` compares the engine with Hugging Face Transformers on the same
bf16 checkpoint:

- chat template and tokenizer output identical to Transformers;
- the argmax matches at 26/26 prompt positions (top-5 logit difference: mean 0.11, max 1.32
  on logits of magnitude ~20–30, from bf16 accumulation order);
- the greedy continuation is identical for the first 96 of 192 tokens and then departs at a
  near-tie, as two bf16 implementations do;
- decoding with 1, 2, 3, 4, 5 and 7 drafts produces exactly the tokens of decoding with none.

The FP8 path runs the official FP8 checkpoint's weights and additionally quantises
activations to FP8 inside the GEMMs (two e4m3 terms per value), so its logits differ slightly
from a bf16-activation implementation of the same checkpoint. Its argmax also matched the bf16
Transformers reference at 26/26 prompt positions. The draft head uses FP8 weights and a
65536-token vocabulary subset in both modes; that only affects how often drafts are accepted,
never the output.

## How it works

Qwen3.8-27B (`qwen3_5` architecture) is 64 layers of width 5120: three Gated DeltaNet
linear-attention layers followed by one full-attention layer, sixteen times, plus a
multi-token-prediction (MTP) head trained with the model.

- **Skinny tensor-core GEMM.** A decode step has at most 8 rows (the last token plus up to 7
  drafts), so each matrix product is a wide weight matrix times an 8-column activation block.
  Weights are re-packed at load time into the exact register layout of the `mma` A operand,
  so a warp loads its fragment with one wide load per lane and no shuffling; activations sit
  in shared memory as B fragments. bf16 uses `m16n8k16`, FP8 uses the `m16n8k32` e4m3
  instruction of `sm_100a`. Work is claimed dynamically from an atomic counter so all 148 SMs
  stay busy on matrices of any shape.
- **Fused epilogues.** RMSNorm is split across kernels (the producer emits the scaled
  activations and per-tile sums of squares, the consumer finishes the normalisation), SiLU
  gating is fused into the gate/up product, residual adds into the down projection.
- **Gated DeltaNet state kept on the device** in fp32 and never rolled back: a step records
  rank-1 updates for every row, and the next step replays only the accepted ones.
- **Attention as GEMMs over the KV cache**: scores, causal softmax and value mixing each run
  on tensor cores for all 8 rows at once, so step time barely grows with context.
- **Draft and verify.** After each step the MTP head drafts up to 7 tokens (0.3 ms each, with
  FP8 weights and a hot-vocabulary output layer); the next step verifies all of them in one
  batched pass. The verifier samples each position itself, so the output distribution is
  exactly the model's whether or not drafts are accepted.
- **FP8.** The checkpoint's 128×128 block scales are folded into the packed layout; activations
  are converted once per GEMM into two e4m3 terms with a power-of-two scale per block and row.

The kernels are plain CUDA C++ with inline `mma` PTX (`crates/kernels/cu`), compiled to cubins
by `nvcc` at build time and loaded through the driver API (`crates/cuda`).

## Layout

```
crates/cuda      minimal bindings to the CUDA driver API (libloading)
crates/kernels   the CUDA kernels and their build script
crates/engine    checkpoint loading, packing, the model, generation, chat template
                 bins: quf-run (CLI + reference check), quf-bench (GEMM micro-benchmark)
crates/server    quf-server: OpenAI-compatible HTTP server
modal/           build, test and benchmark on Modal
tools/           reference dump (Transformers), benchmark scripts
baseline/        vLLM and SGLang baseline scripts and results
results/         this engine's HTTP benchmark runs
```

## Running it

Everything here was built and measured on Modal; the scripts assume a Modal account with B200
access.

```bash
modal run modal/download.py                                  # bf16 weights into a volume
modal run modal/download.py --repo Qwen/Qwen3.8-27B-FP8
modal run modal/app.py::check                                # compile (CPU only)
modal run modal/app.py::test                                 # correctness vs Transformers
modal run modal/app.py::bench --args "--drafts 7"            # in-process decode speed
modal run modal/app.py::serve_bench                          # the table above
```

On a machine with a B200, CUDA 12.9+ and Rust:

```bash
cargo build --release
target/release/quf-server --model /path/to/Qwen3.8-27B --port 8000
curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "implement the tetris game."}],
  "stream": true, "max_tokens": 4096}'
```

`--model` is a directory holding the checkpoint's `config.json`, tokenizer files and
safetensors. `quf-run --help` lists the CLI options.

## Limits

- One B200 (`sm_100a`), one sequence at a time; requests queue.
- Text only: the vision tower is not loaded. Tools are rendered into the prompt by the chat
  template, but tool calls and reasoning are returned as plain text, not parsed.
- Context window 32768 tokens by default (`--max-ctx`); the model supports more.
- `/v1/chat/completions` only (streaming and non-streaming), plus `/v1/models` and `/health`.

## Credits

The idea of a model-specific, framework-free engine built around a skinny tensor-core GEMM
and MTP draft-and-verify comes from
[basetenlabs/deepseek-ultrafast](https://github.com/basetenlabs/deepseek-ultrafast). No code
from that repository is used here.

Licensed under Apache-2.0.
