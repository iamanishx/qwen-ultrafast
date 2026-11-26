B=/build/target/release/quf-bench
for c in 1 2 8 64; do $B --n 34816 --k 5120 --kernel gemm_scale_silu --p 2 --copies $c --iters 128; done
for c in 1 64; do $B --n 16480 --k 5120 --kernel gemm_scale_store --p 4 --copies $c --iters 128; done
for c in 1 64; do $B --n 5120 --k 17408 --kernel gemm_add_emit --p 10 --copies $c --iters 128; done
for c in 1 64; do $B --n 5120 --k 6144 --kernel gemm_add_emit --p 10 --copies $c --iters 128; done
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
