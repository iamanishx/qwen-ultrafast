#!/usr/bin/env bash
# Headline numbers on the tetris prompt (run inside the GPU container).
#   final_bench.sh BIN BF16_DIR FP8_DIR
BIN=$1; BF16=$2; FP8=$3
P='implement the tetris game. output HTML code directly - no explanation.'
SAMP="--temperature 0.7 --top-p 0.8 --top-k 20 --presence-penalty 1.5"
run() { # label model drafts args...
  local label=$1 model=$2 d=$3; shift 3
  $BIN --model $model --prompt "$P" --max-tokens 4096 --drafts $d --runs 3 --quiet "$@" 2>&1 | grep -E '^run|rror' | sed "s/^/$label drafts=$d /"
}
run "bf16 greedy" $BF16 7
run "bf16 greedy" $BF16 0
run "bf16 sample" $BF16 7 $SAMP
run "bf16 sample" $BF16 5 $SAMP
run "bf16 sample" $BF16 3 $SAMP
run "fp8 greedy" $FP8 7
run "fp8 greedy" $FP8 0
run "fp8 sample" $FP8 7 $SAMP
run "fp8 sample" $FP8 5 $SAMP
