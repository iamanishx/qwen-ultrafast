//! Single-GPU inference engine for the Qwen3.5 model family (Qwen3.8-27B).

pub mod chat;
pub mod config;
pub mod engine;
pub mod generate;
pub mod model;
pub mod weights;

pub use engine::{Engine, MAXB, TOPK};
pub use generate::{generate, generate_steps, GenParams, GenStats};

use anyhow::Result;
use std::path::Path;

/// Initialises the GPU, loads the kernels and the checkpoint in `model_dir`.
pub fn load(model_dir: &Path, gpu: i32, max_ctx: usize, with_mtp: bool) -> Result<Engine> {
    let dev = quf_cuda::init(gpu)?;
    eprintln!("gpu {}: {} ({} SMs, {:.0} GB)", dev.ordinal, dev.name, dev.sm_count, dev.total_mem as f64 / 1e9);
    let kernels = quf_kernels::Kernels::load()?;
    let model = model::Model::load(model_dir, &dev, &kernels, with_mtp)?;
    Engine::new(dev, kernels, model, max_ctx)
}
