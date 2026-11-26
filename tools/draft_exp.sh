#!/usr/bin/env bash
# Draft-head experiments on the tetris prompt (run inside the GPU container).
BIN=$1; MODEL=$2
P='implement the tetris game. output HTML code directly - no explanation.'
run() { echo "$1: $(env $1 $BIN --model $MODEL --prompt "$P" --max-tokens 4096 --drafts 7 --quiet 2>&1 | grep -E '^run|Error' | sed 's/^run 0: //')"; }
run QUF_HOT_SLOTS=32768
run QUF_HOT_SLOTS=65536
run QUF_HOT_SLOTS=131072
run QUF_HOT_SLOTS=248320
run QUF_EXACT_MTP=1
run QUF_EXACT_DRAFTS=1
