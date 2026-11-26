#!/usr/bin/env bash
# GEMM micro-benchmark over the model's matrix shapes (run inside the GPU container).
B=/build/target/release/quf-bench
for k in gemm gemm8; do
  $B --n 16384 --k 5120  --kernel ${k}_scale_store --p 4     # GDN input projections
  $B --n 14336 --k 5120  --kernel ${k}_scale_store --p 4     # attention input projections
  $B --n 5120  --k 6144  --kernel ${k}_add_emit    --p 10    # mixer output projection
  $B --n 34816 --k 5120  --kernel ${k}_scale_silu  --p 2     # MLP gate/up
  $B --n 5120  --k 17408 --kernel ${k}_add_emit    --p 10    # MLP down
  $B --n 248320 --k 5120 --kernel ${k}_scale_store --p 2 --iters 10   # LM head
done
