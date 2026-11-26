//! The compiled CUDA kernels and typed handles to them.

use anyhow::{anyhow, Result};
use quf_cuda::{Func, Module};

include!(concat!(env!("OUT_DIR"), "/cubins.rs"));

/// Largest dynamic shared-memory request of any kernel (the GEMM activation window).
pub const MAX_SMEM: u32 = 160 * 1024;

/// Every kernel of the engine, loaded into the current context.
pub struct Kernels {
    modules: Vec<Module>,
    pub pack_bf16: Func,
    pub zero_u32: Func,
    pub gemm_store: Func,
    pub gemm_scale_store: Func,
    pub gemm_scale_silu: Func,
    pub gemm_add_emit: Func,
    pub gemm_store_emit: Func,
    pub embed: Func,
    pub mtp_input: Func,
    pub gdn_step: Func,
    pub attn_prep: Func,
    pub attn_scores: Func,
    pub attn_soft: Func,
    pub attn_mix: Func,
    pub topk: Func,
}

impl Kernels {
    pub fn load() -> Result<Self> {
        let module = |name: &str| -> Result<Module> {
            let image = CUBINS
                .iter()
                .find(|(n, _)| *n == name)
                .ok_or_else(|| anyhow!("cubin {name} was not built"))?
                .1;
            if image.is_empty() {
                return Err(anyhow!("built with QUF_SKIP_NVCC=1: no kernels embedded"));
            }
            Module::load(image)
        };
        let gemm = module("gemm")?;
        let model = module("model")?;
        Ok(Self {
            pack_bf16: gemm.function("pack_bf16", 0)?,
            zero_u32: gemm.function("zero_u32", 0)?,
            gemm_store: gemm.function("gemm_store", MAX_SMEM)?,
            gemm_scale_store: gemm.function("gemm_scale_store", MAX_SMEM)?,
            gemm_scale_silu: gemm.function("gemm_scale_silu", MAX_SMEM)?,
            gemm_add_emit: gemm.function("gemm_add_emit", MAX_SMEM)?,
            gemm_store_emit: gemm.function("gemm_store_emit", MAX_SMEM)?,
            embed: model.function("embed", 0)?,
            mtp_input: model.function("mtp_input", 0)?,
            gdn_step: model.function("gdn_step", MAX_SMEM)?,
            attn_prep: model.function("attn_prep", 0)?,
            attn_scores: model.function("attn_scores", 0)?,
            attn_soft: model.function("attn_soft", 0)?,
            attn_mix: model.function("attn_mix", MAX_SMEM)?,
            topk: model.function("topk", 0)?,
            modules: vec![gemm, model],
        })
    }

    /// Looks up any kernel by name (used by the benchmarks for experimental variants).
    pub fn lookup(&self, name: &str) -> Result<Func> {
        self.modules
            .iter()
            .find_map(|m| m.function(name, MAX_SMEM).ok())
            .ok_or_else(|| anyhow!("no kernel named {name}"))
    }
}
