//! The model's weights on the device, in the layouts the kernels read.

use crate::config::TextConfig;
use crate::weights::{Checkpoint, Tensor};
use anyhow::{bail, Result};
use quf_cuda::{Arg, DevBuf, Device};
use quf_kernels::Kernels;
use std::path::Path;
use std::time::Instant;

/// How a matrix's weights are stored on the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fmt {
    Bf16 = 0,
    /// e4m3 with one scale per 128x128 block.
    Fp8 = 1,
}

/// A weight matrix packed for the skinny GEMM, with its launch plan.
pub struct Mat {
    pub buf: DevBuf,
    pub fmt: Fmt,
    /// Block scales of an fp8 matrix, `[n / 128][k / 128]`.
    pub scale: Option<DevBuf>,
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
    fn plan(buf: DevBuf, fmt: Fmt, scale: Option<DevBuf>, n: usize, k: usize, sm_count: u32) -> Self {
        let ntiles = n.div_ceil(16) as u32;
        let nch = (k / 32) as u32;
        // A unit of work is `GEMM_WARPS / p` tiles, each summed by `p` warps over disjoint
        // K slices. Pick the split that minimises the longest per-warp stream when the
        // units are spread over the SMs; every unit also pays for claiming it and reducing
        // its partial sums, measured at roughly three bf16 chunks' worth of streaming.
        // An fp8 chunk streams in half the time, so the same overhead weighs double.
        let unit_overhead = if fmt == Fmt::Fp8 { 6 } else { 3 };
        let (mut p, mut best) = (1u32, u32::MAX);
        for cand in 1..=GEMM_WARPS {
            let units = ntiles.div_ceil(GEMM_WARPS / cand);
            let cost = units.div_ceil(sm_count) * (nch.div_ceil(cand) + unit_overhead);
            if cost < best {
                best = cost;
                p = cand;
            }
        }
        let units = ntiles.div_ceil(GEMM_WARPS / p);
        let window = ((k / 32).min(WIN_CH) * 512 + k / 128 * 32) as u32;
        let smem = window + GEMM_WARPS * 128 * 4 + 8 * GEMM_WARPS * 4 + 128;
        Self { buf, fmt, scale, n, k, p, grid: units.min(sm_count), smem }
    }
}

pub enum Mixer {
    /// Gated DeltaNet. `w_in` stacks the qkv, z, b and a projections; when the checkpoint
    /// stores b and a in a different format than qkv and z they are a second matrix `w_ba`.
    Gdn { w_in: Mat, w_ba: Option<Mat>, w_out: Mat, convw: DevBuf, neg_a: DevBuf, dt_bias: DevBuf, normw: DevBuf },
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

/// Default number of slots of the hot-vocabulary draft head (`QUF_HOT_SLOTS` overrides it).
pub const HOT_SLOTS: usize = 65536;

/// The draft head: LM-head rows of [`HOT_SLOTS`] tokens, quantised to fp8 by this engine
/// with one scale per 128 columns. `Engine::note_tokens` keeps the token set current.
pub struct HotHead {
    /// One row per slot; `mat.n` is the number of slots.
    pub mat: Mat,
    /// Per-column-block scales used to quantise a row, `[k / 128]`.
    pub col_scale: DevBuf,
    /// Device copy of the slot -> token table.
    pub tok: DevBuf,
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
    /// The head that proposes draft tokens (the exact head verifies them, so it can cost
    /// acceptance but never correctness).
    pub draft_head: Option<HotHead>,
    pub mtp: Option<Mtp>,
    pub inv_freq: DevBuf,
}

struct Loader<'a> {
    ckpt: &'a Checkpoint,
    kernels: &'a Kernels,
    staging: DevBuf,
    sm_count: u32,
    bytes: usize,
    /// Quantise bf16 matrices to fp8 while loading (draft-only weights).
    quantize: bool,
}

impl Loader<'_> {
    /// Stacks the given `[rows][K]` bf16 tensors and packs them for the GEMM.
    fn mat(&mut self, names: &[String]) -> Result<Mat> {
        self.mat_with(names, false)
    }

    /// With `paired`, the two tensors are interleaved eight rows at a time (see `pack_bf16`).
    /// The tensors are all bf16, or all e4m3 with a `<name>_scale_inv` block-scale table each.
    fn mat_with(&mut self, names: &[String], paired: bool) -> Result<Mat> {
        let ckpt = self.ckpt;
        let parts: Vec<Tensor> = names.iter().map(|n| ckpt.get(n)).collect::<Result<_>>()?;
        let k = parts[0].cols();
        let fmt = match parts[0].dtype {
            "BF16" => Fmt::Bf16,
            "F8_E4M3" => Fmt::Fp8,
            other => bail!("{} has unsupported dtype {other}", parts[0].name),
        };
        let elem = if fmt == Fmt::Bf16 { 2 } else { 1 };
        let mut n = 0usize;
        let mut scales: Vec<f32> = Vec::new();
        for t in &parts {
            if t.dtype != parts[0].dtype {
                bail!("{} is {}, cannot stack on {}", t.name, t.dtype, parts[0].dtype);
            }
            if t.cols() != k || t.shape.len() != 2 {
                bail!("{} has shape {:?}, cannot stack on K={k}", t.name, t.shape);
            }
            if fmt == Fmt::Fp8 {
                let st = ckpt.get(&format!("{}_scale_inv", t.name))?;
                if t.rows() % 128 != 0 || k % 128 != 0 || st.shape != [t.rows() / 128, k / 128] {
                    bail!("{}: block scales {:?} do not match shape {:?}", t.name, st.shape, t.shape);
                }
                scales.extend(st.to_f32()?);
            }
            self.staging.write(n * k * elem, t.data)?;
            n += t.rows();
        }
        let run = if fmt == Fmt::Bf16 { 32 } else { 128 };
        if k % run != 0 {
            bail!("{}: K={k} is not a multiple of {run}", names[0]);
        }
        if paired && (parts.len() != 2 || parts[0].rows() != parts[1].rows() || parts[0].rows() % 8 != 0) {
            bail!("{}: paired packing needs two equal halves of a multiple of 8 rows", names[0]);
        }
        let half = if paired { n / 2 } else { 0 };
        if fmt == Fmt::Bf16 && self.quantize && n % 128 == 0 && k % 128 == 0 && half % 128 == 0 {
            let scale = self.quantize_staging(n, k)?;
            return self.pack(&names[0], Fmt::Fp8, Some(scale), n, k, half);
        }
        let scale = if fmt == Fmt::Fp8 { Some(DevBuf::from_slice(&scales)?) } else { None };
        self.pack(&names[0], fmt, scale, n, k, half)
    }

    /// Replaces the bf16 `[n][k]` matrix in the staging buffer by its block-scaled e4m3
    /// quantisation and returns the scales.
    fn quantize_staging(&mut self, n: usize, k: usize) -> Result<DevBuf> {
        let scale = DevBuf::alloc(n / 128 * (k / 128) * 4)?;
        let codes = DevBuf::alloc(n * k)?;
        let dims = [Arg::I(n as i32), Arg::I(k as i32)];
        self.kernels.fp8_block_scale.launch(
            ((k / 128) as u32, (n / 128) as u32),
            256,
            0,
            &[Arg::P(self.staging.ptr()), Arg::P(scale.ptr()), dims[0], dims[1]],
        )?;
        self.kernels.fp8_quantize.launch(
            (4096, 1),
            256,
            0,
            &[Arg::P(self.staging.ptr()), Arg::P(scale.ptr()), Arg::P(codes.ptr()), dims[0], dims[1]],
        )?;
        quf_cuda::synchronize()?;
        self.staging.copy_from(&codes, n * k)?;
        Ok(scale)
    }

    /// Packs the `[n][k]` matrix sitting in the staging buffer.
    fn pack(&mut self, name: &str, fmt: Fmt, scale: Option<DevBuf>, n: usize, k: usize, half: usize) -> Result<Mat> {
        let chunk_bytes = if fmt == Fmt::Bf16 { 1024 } else { 512 };
        let packed_bytes = n.div_ceil(16) * (k / 32) * chunk_bytes;
        let buf = DevBuf::alloc(packed_bytes)?;
        let kernel = if fmt == Fmt::Bf16 { &self.kernels.pack_bf16 } else { &self.kernels.pack_fp8 };
        kernel.launch(
            (4096, 1),
            256,
            0,
            &[Arg::P(self.staging.ptr()), Arg::P(buf.ptr()), Arg::I(n as i32), Arg::I(k as i32), Arg::I(half as i32)],
        )?;
        quf_cuda::synchronize()?;
        self.bytes += packed_bytes;
        let mat = Mat::plan(buf, fmt, scale, n, k, self.sm_count);
        if std::env::var_os("QUF_VERBOSE").is_some() {
            eprintln!("  {name}: {n}x{k} {fmt:?} p={} grid={}", mat.p, mat.grid);
        }
        Ok(mat)
    }

    /// Builds the hot-vocabulary draft head from the packed bf16 LM head, initially holding
    /// the first [`HOT_SLOTS`] token ids (BPE merges are numbered by decreasing frequency).
    fn hot_head(&mut self, lm_head: &Mat) -> Result<HotHead> {
        let (n, k) = (lm_head.n, lm_head.k);
        let slots = std::env::var("QUF_HOT_SLOTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(HOT_SLOTS)
            .next_multiple_of(128)
            .min(n / 128 * 128);
        if lm_head.fmt != Fmt::Bf16 || k % 128 != 0 || slots == 0 {
            bail!("cannot build a draft head from a {:?} {n}x{k} LM head", lm_head.fmt);
        }
        let maxbuf = DevBuf::zeroed(k / 128 * 4)?;
        self.kernels.absmax_cols.launch(
            (4096, 1),
            256,
            0,
            &[Arg::P(lm_head.buf.ptr()), Arg::P(maxbuf.ptr()), Arg::I(n as i32), Arg::I(k as i32)],
        )?;
        let mut maxbits = vec![0u32; k / 128];
        maxbuf.read(0, &mut maxbits)?;
        let col: Vec<f32> = maxbits.iter().map(|&b| f32::from_bits(b << 16).max(1e-30) / 240.0).collect();
        let col_scale = DevBuf::from_slice(&col)?;
        // The GEMM reads scales per (128-row block, 128-column block); every row block uses
        // the same ones here.
        let table: Vec<f32> = (0..slots / 128).flat_map(|_| col.iter().copied()).collect();
        let ids: Vec<i32> = (0..slots as i32).collect();
        let tok = DevBuf::from_slice(&ids)?;
        let bytes = slots / 16 * (k / 128) * 2048;
        let buf = DevBuf::alloc(bytes)?;
        self.kernels.hot_set_rows.launch(
            (slots as u32, 1),
            1024,
            0,
            &[Arg::P(lm_head.buf.ptr()), Arg::P(buf.ptr()), Arg::P(col_scale.ptr()), Arg::P(tok.ptr()), Arg::I(0), Arg::I(k as i32)],
        )?;
        quf_cuda::synchronize()?;
        self.bytes += bytes;
        let mat = Mat::plan(buf, Fmt::Fp8, Some(DevBuf::from_slice(&table)?), slots, k, self.sm_count);
        Ok(HotHead { mat, col_scale, tok })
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
        let qkvz = [p("in_proj_qkv.weight"), p("in_proj_z.weight")];
        let ba = [p("in_proj_b.weight"), p("in_proj_a.weight")];
        let split = self.ckpt.get(&qkvz[0])?.dtype != self.ckpt.get(&ba[0])?.dtype;
        let (w_in, w_ba) = if split {
            (self.mat(&qkvz)?, Some(self.mat(&ba)?))
        } else {
            (self.mat(&[qkvz, ba].concat())?, None)
        };
        Ok(Mixer::Gdn {
            w_in,
            w_ba,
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
            Loader { ckpt: &ckpt, kernels, staging: DevBuf::alloc(staging_bytes)?, sm_count: dev.sm_count, bytes: 0, quantize: false };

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
        let want_mtp = with_mtp && cfg.mtp_num_hidden_layers > 0 && ckpt.has("mtp.fc.weight");
        // Everything below only drafts. Unless asked for exact draft weights, it is
        // quantised to fp8 and the head is restricted to the hot vocabulary.
        let exact_drafts = std::env::var_os("QUF_EXACT_DRAFTS").is_some();
        let draft_head = if want_mtp && !exact_drafts { Some(loader.hot_head(&lm_head)?) } else { None };
        loader.quantize = !exact_drafts && std::env::var_os("QUF_EXACT_MTP").is_none();
        let mtp = if want_mtp {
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
        Ok(Self { cfg, embed, layers, final_norm1, lm_head, draft_head, mtp, inv_freq })
    }
}
