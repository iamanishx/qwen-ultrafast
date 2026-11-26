#!/usr/bin/env bash
# Step-time ablation: drop one kernel class at a time (run inside the GPU container).
BIN=$1; MODEL=$2
for skip in none gdn_step attn_step attn_step,attn_kv_write gemm_scale_silu gemm_scale_store gemm_add_emit \
            gemm_scale_silu,gemm_scale_store,gemm_add_emit gdn_step,attn_step,attn_kv_write \
            gdn_step,attn_step,attn_kv_write,gemm_scale_silu,gemm_scale_store,gemm_add_emit,embed,zero_u32; do
  echo "skip=$skip: $(QUF_SKIP=$skip $BIN --model $MODEL --raw-prompt 'The quick brown fox jumps over the lazy dog. Once upon a time' --max-tokens 200 --drafts 0 --quiet --no-mtp 2>&1 | grep '^run 0' | sed 's/.*| //')"
done
