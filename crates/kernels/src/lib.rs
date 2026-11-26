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
    pub pack_fp8: Func,
    pub fp8_block_scale: Func,
    pub fp8_quantize: Func,
    pub absmax_cols: Func,
    pub hot_set_rows: Func,
    /// GEMM variants, indexed by weight format: `[bf16, fp8]`.
    pub gemm_store: [Func; 2],
    pub gemm_scale_store: [Func; 2],
    pub gemm_scale_silu: [Func; 2],
    pub gemm_add_emit: [Func; 2],
    pub gemm_store_emit: [Func; 2],
    pub embed: Func,
    pub mtp_input: Func,
    pub gdn_step: Func,
    pub attn_prep: Func,
    pub attn_scores: Func,
    pub attn_soft: Func,
    pub attn_mix: Func,
    pub topk: Func,
    pub topk_cand: Func,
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
        let pair = |name: &str| -> Result<[Func; 2]> {
            Ok([
                gemm.function(&format!("gemm_{name}"), MAX_SMEM)?,
                gemm.function(&format!("gemm8_{name}"), MAX_SMEM)?,
            ])
        };
        Ok(Self {
            pack_bf16: gemm.function("pack_bf16", 0)?,
            zero_u32: gemm.function("zero_u32", 0)?,
            pack_fp8: gemm.function("pack_fp8", 0)?,
            fp8_block_scale: gemm.function("fp8_block_scale", 0)?,
            fp8_quantize: gemm.function("fp8_quantize", 0)?,
            absmax_cols: gemm.function("absmax_cols", 0)?,
            hot_set_rows: gemm.function("hot_set_rows", 0)?,
            gemm_store: pair("store")?,
            gemm_scale_store: pair("scale_store")?,
            gemm_scale_silu: pair("scale_silu")?,
            gemm_add_emit: pair("add_emit")?,
            gemm_store_emit: pair("store_emit")?,
            embed: model.function("embed", 0)?,
            mtp_input: model.function("mtp_input", 0)?,
            gdn_step: model.function("gdn_step", MAX_SMEM)?,
            attn_prep: model.function("attn_prep", 0)?,
            attn_scores: model.function("attn_scores", 0)?,
            attn_soft: model.function("attn_soft", 0)?,
            attn_mix: model.function("attn_mix", MAX_SMEM)?,
            topk: model.function("topk", 0)?,
            topk_cand: model.function("topk_cand", 0)?,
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
