#!/usr/bin/env bash
# Does GEMM throughput hold under sustained load? (run inside the GPU container)
B=/build/target/release/quf-bench
for it in 50 1000 20000 60000; do $B --n 34816 --k 5120 --kernel gemm_scale_silu --p 2 --copies 64 --iters $it; done
nvidia-smi --query-gpu=power.draw,power.limit,temperature.gpu,clocks.sm,clocks.mem,utilization.gpu --format=csv
($B --n 34816 --k 5120 --kernel gemm_scale_silu --p 2 --copies 64 --iters 150000 &) ; sleep 4
nvidia-smi --query-gpu=power.draw,power.limit,temperature.gpu,clocks.sm,clocks.mem,utilization.gpu --format=csv,noheader
sleep 8
for it in 50 1000 20000; do $B --n 5120 --k 17408 --kernel gemm_add_emit --p 10 --copies 64 --iters $it; done
