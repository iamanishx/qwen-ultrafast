#!/usr/bin/env bash
# Decode speed on the tetris prompt for several draft depths (run inside the GPU container).
BIN=$1; MODEL=$2; shift 2
P='implement the tetris game. output HTML code directly - no explanation.'
for d in 0 2 3 4 5 7; do
  echo "drafts=$d $*: $($BIN --model $MODEL --prompt "$P" --max-tokens 4096 --drafts $d --quiet "$@" 2>&1 | grep '^run' | sed 's/^run 0: //')"
done
