#!/usr/bin/env bash
# Starts the server for each checkpoint and measures it over HTTP (run inside the GPU container).
#   serve_bench.sh SERVER_BIN BF16_DIR FP8_DIR [OUT_DIR]
SRV=$1; BF16=$2; FP8=$3; OUT=${4:-/tmp}; HERE=$(dirname "$0")
mkdir -p $OUT
for kind in bf16 fp8; do
  dir=$BF16; [ $kind = fp8 ] && dir=$FP8
  $SRV --model $dir --port 8000 --drafts 7 2> /tmp/server_$kind.log &
  pid=$!
  for i in $(seq 120); do curl -sf localhost:8000/health > /dev/null && break; sleep 1; done
  curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"Say hi in five words."}],"max_tokens":32,"temperature":0}'; echo
  python3 $HERE/http_bench.py --label $kind --json $OUT/quf_${kind}_greedy.json
  python3 $HERE/http_bench.py --label $kind --sampling --json $OUT/quf_${kind}_sampling.json
  kill $pid; wait $pid 2>/dev/null
  tail -2 /tmp/server_$kind.log
done
