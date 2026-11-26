//! The model's weights on the device, in the layouts the kernels read.

use crate::config::TextConfig;
use crate::weights::{Checkpoint, Tensor};
use anyhow::{bail, Result};
use quf_cuda::{Arg, DevBuf, Device};
use quf_kernels::Kernels;
use std::path::Path;
use std::time::Instant;

/// A weight matrix packed for the skinny GEMM, with its launch plan.
pub struct Mat {
    pub buf: DevBuf,
    pub n: usize,
    pub k: usize,
    /// K sub-slices per tile (warps that share one 16-row tile).
    pub p: u32,
    pub grid: u32,
    pub smem: u32,
}

pub const GEMM_WARPS: u32 = 32;
const WIN_CH: usize = 272;

impl Mat {
    fn plan(buf: DevBuf, n: usize, k: usize, sm_count: u32) -> Self {
        let ntiles = n.div_ceil(16) as u32;
        let nch = (k / 32) as u32;
        // A unit of work is `GEMM_WARPS / p` tiles, each summed by `p` warps over disjoint
        // K slices. Pick the split that minimises the longest per-warp stream when the
        // units are spread over the SMs; every unit also pays for claiming it and reducing
        // its partial sums, measured at roughly three chunks' worth of streaming.
        const UNIT_OVERHEAD: u32 = 3;
        let (mut p, mut best) = (1u32, u32::MAX);
        for cand in 1..=GEMM_WARPS {
            let units = ntiles.div_ceil(GEMM_WARPS / cand);
            let cost = units.div_ceil(sm_count) * (nch.div_ceil(cand) + UNIT_OVERHEAD);
            if cost < best {
                best = cost;
                p = cand;
            }
        }
        let units = ntiles.div_ceil(GEMM_WARPS / p);
        let win = (k / 32).min(WIN_CH) as u32;
        let smem = win * 512 + GEMM_WARPS * 128 * 4 + 8 * GEMM_WARPS * 4 + 128;
        Self { buf, n, k, p, grid: units.min(sm_count), smem }
    }
}

pub enum Mixer {
    /// Gated DeltaNet. `w_in` stacks the qkv, z, b and a projections.
    Gdn { w_in: Mat, w_out: Mat, convw: DevBuf, neg_a: DevBuf, dt_bias: DevBuf, normw: DevBuf },
    /// Full attention. `w_in` stacks the q (with gate), k and v projections.
    Attn { w_in: Mat, w_out: Mat, qnorm1: DevBuf, knorm1: DevBuf },
}

pub struct Layer {
    pub in_norm1: DevBuf,
    pub post_norm1: DevBuf,
    pub mixer: Mixer,
    /// gate_proj and up_proj, packed so that a tile pairs eight gate rows with their up rows.
    pub w_gu: Mat,
    pub w_down: Mat,
}

/// The multi-token-prediction head used to draft tokens.
pub struct Mtp {
    pub we1: DevBuf,
    pub wh1: DevBuf,
    pub fc: Mat,
    pub layer: Layer,
    pub norm1: DevBuf,
}

pub struct Model {
    pub cfg: TextConfig,
    /// Raw bf16 embedding table, [vocab][hidden].
    pub embed: DevBuf,
    pub layers: Vec<Layer>,
    pub final_norm1: DevBuf,
    pub lm_head: Mat,
    pub mtp: Option<Mtp>,
    pub inv_freq: DevBuf,
}

struct Loader<'a> {
    ckpt: &'a Checkpoint,
    kernels: &'a Kernels,
    staging: DevBuf,
    sm_count: u32,
    bytes: usize,
}

impl Loader<'_> {
    /// Stacks the given `[rows][K]` bf16 tensors and packs them for the GEMM.
    fn mat(&mut self, names: &[String]) -> Result<Mat> {
        self.mat_with(names, false)
    }

    /// With `paired`, the two tensors are interleaved eight rows at a time (see `pack_bf16`).
    fn mat_with(&mut self, names: &[String], paired: bool) -> Result<Mat> {
        let ckpt = self.ckpt;
        let parts: Vec<Tensor> = names.iter().map(|n| ckpt.get(n)).collect::<Result<_>>()?;
        let k = parts[0].cols();
        let mut n = 0usize;
        for t in &parts {
            if t.dtype != "BF16" {
                bail!("{} is {}, expected BF16", t.name, t.dtype);
            }
            if t.cols() != k || t.shape.len() != 2 {
                bail!("{} has shape {:?}, cannot stack on K={k}", t.name, t.shape);
            }
            self.staging.write(n * k * 2, t.data)?;
            n += t.rows();
        }
        if k % 32 != 0 {
            bail!("{}: K={k} is not a multiple of 32", names[0]);
        }
        if paired && (parts.len() != 2 || parts[0].rows() != parts[1].rows() || parts[0].rows() % 8 != 0) {
            bail!("{}: paired packing needs two equal halves of a multiple of 8 rows", names[0]);
        }
        let packed_bytes = n.div_ceil(16) * (k / 32) * 1024;
        let buf = DevBuf::alloc(packed_bytes)?;
        self.kernels.pack_bf16.launch(
            (4096, 1),
            256,
            0,
            &[
                Arg::P(self.staging.ptr()),
                Arg::P(buf.ptr()),
                Arg::I(n as i32),
                Arg::I(k as i32),
                Arg::I(if paired { (n / 2) as i32 } else { 0 }),
            ],
        )?;
        quf_cuda::synchronize()?;
        self.bytes += packed_bytes;
        let mat = Mat::plan(buf, n, k, self.sm_count);
        if std::env::var_os("QUF_VERBOSE").is_some() {
            eprintln!("  {}: {n}x{k} p={} grid={}", names[0], mat.p, mat.grid);
        }
        Ok(mat)
    }

    fn vec(&self, name: &str) -> Result<Vec<f32>> {
        self.ckpt.get(name)?.to_f32()
    }

    fn dev(&self, values: &[f32]) -> Result<DevBuf> {
        DevBuf::from_slice(values)
    }

    /// `1 + weight` of an RMSNorm (the family stores the weight as an offset from one).
    fn norm1(&self, name: &str) -> Result<DevBuf> {
        let w: Vec<f32> = self.vec(name)?.iter().map(|v| 1.0 + v).collect();
        self.dev(&w)
    }

    fn attn(&mut self, prefix: &str) -> Result<Mixer> {
        let p = |s: &str| format!("{prefix}.self_attn.{s}");
        Ok(Mixer::Attn {
            w_in: self.mat(&[p("q_proj.weight"), p("k_proj.weight"), p("v_proj.weight")])?,
            w_out: self.mat(&[p("o_proj.weight")])?,
            qnorm1: self.norm1(&p("q_norm.weight"))?,
            knorm1: self.norm1(&p("k_norm.weight"))?,
        })
    }

    fn gdn(&mut self, prefix: &str) -> Result<Mixer> {
        let p = |s: &str| format!("{prefix}.linear_attn.{s}");
        let neg_a: Vec<f32> = self.vec(&p("A_log"))?.iter().map(|a| -a.exp()).collect();
        Ok(Mixer::Gdn {
            w_in: self.mat(&[
                p("in_proj_qkv.weight"),
                p("in_proj_z.weight"),
                p("in_proj_b.weight"),
                p("in_proj_a.weight"),
            ])?,
            w_out: self.mat(&[p("out_proj.weight")])?,
            convw: self.dev(&self.vec(&p("conv1d.weight"))?)?,
            neg_a: self.dev(&neg_a)?,
            dt_bias: self.dev(&self.vec(&p("dt_bias"))?)?,
            normw: self.dev(&self.vec(&p("norm.weight"))?)?,
        })
    }

    fn layer(&mut self, prefix: &str, kind: &str) -> Result<Layer> {
        let mixer = match kind {
            "linear_attention" => self.gdn(prefix)?,
            "full_attention" => self.attn(prefix)?,
            other => bail!("unknown layer type {other}"),
        };
        Ok(Layer {
            in_norm1: self.norm1(&format!("{prefix}.input_layernorm.weight"))?,
            post_norm1: self.norm1(&format!("{prefix}.post_attention_layernorm.weight"))?,
            mixer,
            w_gu: self
                .mat_with(&[format!("{prefix}.mlp.gate_proj.weight"), format!("{prefix}.mlp.up_proj.weight")], true)?,
            w_down: self.mat(&[format!("{prefix}.mlp.down_proj.weight")])?,
        })
    }
}

impl Model {
    pub fn load(dir: &Path, dev: &Device, kernels: &Kernels, with_mtp: bool) -> Result<Self> {
        let cfg = TextConfig::load(dir)?;
        let ckpt = Checkpoint::open(dir)?;
        let prefetch = ckpt.prefetch();
        let start = Instant::now();

        let (h, inter, vocab) = (cfg.hidden_size, cfg.intermediate_size, cfg.vocab_size);
        let staging_bytes = (vocab * h * 2).max(2 * inter * h * 2).max(h * 2 * h * 2);
        let mut loader =
            Loader { ckpt: &ckpt, kernels, staging: DevBuf::alloc(staging_bytes)?, sm_count: dev.sm_count, bytes: 0 };

        let embed_t = ckpt.get("model.language_model.embed_tokens.weight")?;
        if embed_t.dtype != "BF16" || embed_t.shape != [vocab, h] {
            bail!("unexpected embedding table {:?} {}", embed_t.shape, embed_t.dtype);
        }
        let embed = DevBuf::from_slice(embed_t.data)?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for (i, kind) in cfg.layer_types.iter().enumerate() {
            layers.push(loader.layer(&format!("model.language_model.layers.{i}"), kind)?);
            if (i + 1) % 16 == 0 {
                eprintln!(
                    "  loaded {}/{} layers ({:.1} GB, {:.0} s)",
                    i + 1,
                    cfg.num_hidden_layers,
                    loader.bytes as f64 / 1e9,
                    start.elapsed().as_secs_f64()
                );
            }
        }
        let final_norm1 = loader.norm1("model.language_model.norm.weight")?;
        let lm_head = loader.mat(&["lm_head.weight".to_string()])?;

        let mtp = if with_mtp && cfg.mtp_num_hidden_layers > 0 && ckpt.has("mtp.fc.weight") {
            Some(Mtp {
                we1: loader.norm1("mtp.pre_fc_norm_embedding.weight")?,
                wh1: loader.norm1("mtp.pre_fc_norm_hidden.weight")?,
                fc: loader.mat(&["mtp.fc.weight".to_string()])?,
                layer: loader.layer("mtp.layers.0", "full_attention")?,
                norm1: loader.norm1("mtp.norm.weight")?,
            })
        } else {
            None
        };

        let inv_freq = DevBuf::from_slice(&cfg.inv_freq())?;
        let bytes = loader.bytes;
        drop(loader);
        drop(prefetch);
        eprintln!(
            "model loaded: {:.1} GB of packed weights in {:.0} s (mtp head: {})",
            bytes as f64 / 1e9,
            start.elapsed().as_secs_f64(),
            mtp.is_some()
        );
        Ok(Self { cfg, embed, layers, final_norm1, lm_head, mtp, inv_freq })
    }
}
