#!/usr/bin/env bash
# What does switching between kernels cost? (run inside the GPU container)
B=/build/target/release/quf-bench
A="--n 34816 --k 5120 --p 2 --copies 64 --iters 2000"
$B $A --kernel gemm_scale_silu
$B $A --kernel gemm_scale_silu --alt gemm_scale_store
$B $A --kernel gemm_scale_silu --alt gemm_store
$B $A --kernel gemm_scale_silu --tiny 1
$B $A --kernel gemm_store
$B $A --kernel gemm_scale_store
A="--n 5120 --k 6144 --p 10 --copies 64 --iters 2000"
$B $A --kernel gemm_add_emit
$B $A --kernel gemm_add_emit --alt gemm_store
$B $A --kernel gemm_add_emit --tiny 1
