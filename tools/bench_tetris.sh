#!/usr/bin/env bash
# Decode speed on the tetris prompt for several draft depths (run inside the GPU container).
#   bench_tetris.sh BIN MODEL_DIR "0 3 5 7" [extra quf-run args]
BIN=$1; MODEL=$2; DRAFTS=$3; shift 3
P='implement the tetris game. output HTML code directly - no explanation.'
for d in $DRAFTS; do
  echo "drafts=$d $*: $($BIN --model $MODEL --prompt "$P" --max-tokens 4096 --drafts $d --quiet "$@" 2>&1 | grep '^run' | sed 's/^run 0: //')"
done
