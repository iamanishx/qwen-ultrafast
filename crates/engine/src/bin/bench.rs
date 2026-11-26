//! GEMM micro-benchmark: times one kernel on a synthetic matrix, without loading a model.
//!
//!   quf-bench --n 34816 --k 5120 --kernel gemm_scale_silu --threads 1024 --grid 148 --p 2

use anyhow::{anyhow, Result};
use quf_cuda::{Arg, DevBuf};
use std::time::Instant;

fn main() -> Result<()> {
    let mut n = 34816usize;
    let mut k = 5120usize;
    let mut kernel = "gemm_store".to_string();
    let mut threads = 1024u32;
    let mut grid = 0u32;
    let mut p = 1u32;
    let mut iters = 50usize;
    let mut copies = 1usize;
    let mut alt = String::new();
    let mut tiny = false;
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let v = it.next().ok_or_else(|| anyhow!("{flag} needs a value"))?;
        match flag.as_str() {
            "--n" => n = v.parse()?,
            "--k" => k = v.parse()?,
            "--kernel" => kernel = v,
            "--threads" => threads = v.parse()?,
            "--grid" => grid = v.parse()?,
            "--p" => p = v.parse()?,
            "--iters" => iters = v.parse()?,
            "--copies" => copies = v.parse()?,
            "--alt" => alt = v,
            "--tiny" => tiny = v == "1",
            other => return Err(anyhow!("unknown argument {other}")),
        }
    }
    let dev = quf_cuda::init(0)?;
    let kernels = quf_kernels::Kernels::load()?;
    let f = kernels.lookup(&kernel)?;
    let fill = kernels.lookup("fill_u16")?;
    if grid == 0 {
        grid = dev.sm_count;
    }
    let fp8 = kernel.starts_with("gemm8");
    if fp8 && grid > dev.sm_count {
        // The fp8 kernels' barrier waits for every block of the grid, so all must be resident.
        return Err(anyhow!("fp8 kernels need grid <= {} (one block per SM)", dev.sm_count));
    }
    let nwarps = threads / 32;
    let bytes = n.div_ceil(16) * (k / 32) * if fp8 { 512 } else { 1024 };
    let sw = DevBuf::from_slice(&vec![1.0f32; (n / 128 + 2) * (k / 128 + 1)])?;
    // `copies` distinct matrices, visited round-robin: with more than one, every launch
    // streams memory that was not touched recently, as in a real decode step.
    let mut ws = Vec::new();
    for _ in 0..copies {
        let w = DevBuf::alloc(bytes)?;
        // A small positive value in either format; it does not matter for timing.
        fill.launch((1024, 1), 256, 0, &[Arg::P(w.ptr()), Arg::P((bytes / 2) as u64), Arg::I(if fp8 { 0x3838 } else { 0x3c00 })])?;
        ws.push(w);
    }
    let xfrag = DevBuf::zeroed(k * 16)?;
    let xpart = DevBuf::from_slice(&vec![1.0f32; k / 16 * 8])?;
    let aux = DevBuf::from_slice(&vec![1.0f32; n.max(k)])?;
    let y = DevBuf::zeroed(16 * n * 4)?;
    let yfrag = DevBuf::zeroed(n.max(k) * 16)?;
    let ypart = DevBuf::zeroed((n / 16 + 1) * 8 * 4)?;
    let claims = DevBuf::zeroed((iters + 8) * 8)?;
    let x8 = DevBuf::zeroed(k * 16)?;
    let sx8 = DevBuf::zeroed((k / 128 + 1) * 32)?;
    let window = ((k / 32).min(272) * 512 + k / 128 * 32) as u32;
    let smem = window + nwarps * 128 * 4 + 8 * nwarps * 4 + 128;
    // `--alt NAME` alternates with a second GEMM variant on the same data, `--tiny 1` puts a
    // trivial kernel between launches: both test what switching kernels costs.
    let f2 = if alt.is_empty() { None } else { Some(kernels.lookup(&alt)?) };
    let zero = kernels.lookup("zero_u32")?;
    let scratch = DevBuf::zeroed(4096)?;
    let launch = |slot: usize| {
        if tiny {
            zero.launch((1, 1), 32, 0, &[Arg::P(scratch.ptr()), Arg::I(16)])?;
        }
        let f = match &f2 {
            Some(f2) if slot % 2 == 1 => f2,
            _ => &f,
        };
        f.launch(
            (grid, 1),
            threads,
            smem,
            &[
                Arg::P(ws[slot % copies].ptr()),
                Arg::P(xfrag.ptr()),
                Arg::P(xpart.ptr()),
                Arg::P(y.ptr()),
                Arg::P(claims.ptr() + (slot * 8) as u64),
                Arg::P(aux.ptr()),
                Arg::P(yfrag.ptr()),
                Arg::P(ypart.ptr()),
                Arg::P(sw.ptr()),
                Arg::P(x8.ptr()),
                Arg::P(sx8.ptr()),
                Arg::I(n as i32),
                Arg::I(k as i32),
                Arg::I(n as i32),
                Arg::I(p as i32),
                Arg::F(1e-6),
            ],
        )
    };
    for slot in 0..4 {
        launch(slot)?;
    }
    quf_cuda::synchronize()?;
    let start = Instant::now();
    for i in 0..iters {
        launch(4 + i)?;
    }
    quf_cuda::synchronize()?;
    let us = start.elapsed().as_secs_f64() * 1e6 / iters as f64;
    let mut out = [0f32; 4];
    y.read(0, &mut out)?;
    println!(
        "{kernel:>16} n={n:<6} k={k:<5} threads={threads:<4} grid={grid:<3} p={p:<2} copies={copies:<3}: {us:>8.1} us  {:>6.2} TB/s  (y[0]={})",
        bytes as f64 / us / 1e6,
        out[0]
    );
    Ok(())
}
