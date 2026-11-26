//! The decode engine: device state and the kernel sequence of one step.
//!
//! A step runs up to [`MAXB`] consecutive positions through the model at once: the last
//! sampled token followed by drafted tokens. Because every weight matrix is streamed once
//! for all rows, verifying drafts costs almost nothing extra. The caller then tells the
//! engine how many rows it keeps ([`Engine::accept`]); recurrent state of the rejected rows
//! was never committed, and their KV-cache slots are overwritten by the next step.

use crate::model::{Layer, Mat, Mixer, Model, GEMM_WARPS};
use std::collections::HashMap;
use anyhow::{bail, Result};
use quf_cuda::{Arg, DevBuf, Device, Func};
use quf_kernels::Kernels;

/// Rows a step can carry.
pub const MAXB: usize = 8;
/// Rows allocated per activation buffer, so that an eight-row view may start at any row.
const ROWS: usize = 2 * MAXB;
/// Candidates the device returns per row.
pub const TOPK: usize = 64;
/// Candidate slots per row of the one-pass top-k kernel.
const TOPK_CAP: usize = 255;
/// Counters available to the GEMM launches of a step.
const CLAIMS: usize = 4096;
const GDN_SMEM: u32 = 104 * 1024;

fn fbuf(rows: usize, dim: usize) -> Result<DevBuf> {
    DevBuf::zeroed(rows * dim * 4)
}

/// Per-layer recurrent state of a Gated DeltaNet layer. Buffers in pairs alternate between
/// "this step" and "previous step".
struct GdnState {
    proj: [DevBuf; 2],
    conv: [DevBuf; 2],
    s: DevBuf,
    upd: [DevBuf; 2],
}

/// A residual stream on the device: the f32 values, plus the form the next GEMM reads —
/// the values times the next norm's weight in fragment layout, and their sums of squares.
#[derive(Clone, Copy)]
struct Stream {
    x: u64,
    frag: u64,
    part: u64,
}

/// KV cache of a full-attention layer: keys `[kv heads][position][dim]`, values transposed
/// `[kv heads][dim][position]`, both bf16.
struct AttnState {
    k: DevBuf,
    vt: DevBuf,
}

enum LayerState {
    Gdn(GdnState),
    Attn(AttnState),
}

pub struct Engine {
    pub dev: Device,
    pub model: Model,
    k: Kernels,
    max_ctx: usize,
    states: Vec<LayerState>,
    mtp_state: Option<AttnState>,
    // activations: f32 `[ROWS][dim]`, or bf16 in the GEMM's fragment layout (`frag_*`)
    ids: DevBuf,
    ids2: DevBuf,
    x: DevBuf,
    aproj: DevBuf,
    /// Attention temporaries: query fragments, scores and probability fragments.
    qfrag: DevBuf,
    scores: DevBuf,
    pfrag: DevBuf,
    frag_x: DevBuf,
    part_x: DevBuf,
    frag_mix: DevBuf,
    frag_act: DevBuf,
    frag_cat: DevBuf,
    frag_m: DevBuf,
    part_m: DevBuf,
    logits: DevBuf,
    top_val: DevBuf,
    top_idx: DevBuf,
    top_cand: DevBuf,
    mx: DevBuf,
    draft_val: DevBuf,
    draft_idx: DevBuf,
    /// Scratch for the fp8 terms of a GEMM's activations and their scales.
    x8: DevBuf,
    sx8: DevBuf,
    /// Counters, two per GEMM launch of a step (work units, barrier).
    claims: DevBuf,
    claim_slot: std::cell::Cell<usize>,
    // hot-vocabulary draft head: slot -> token, token -> slot, and the next slot to recycle
    hot_ids: Vec<u32>,
    hot_slot: HashMap<u32, u32>,
    hot_victim: usize,
    // bookkeeping
    parity: usize,
    commit: usize,
    last_nb: usize,
    /// Feed the MTP head the pre-norm residual instead of the final-norm output.
    pub mtp_prenorm: bool,
    /// Position offset of the MTP head's attention relative to the token it embeds.
    pub mtp_pos_shift: i64,
}

impl Engine {
    pub fn new(dev: Device, k: Kernels, model: Model, max_ctx: usize) -> Result<Self> {
        // The attention kernels address the cache in 32-position chunks.
        let max_ctx = max_ctx.next_multiple_of(32);
        let c = &model.cfg;
        let h = c.hidden_size;
        let attn_ld = c.num_attention_heads * 2 * c.head_dim + 2 * c.num_key_value_heads * c.head_dim;
        let gdn_ld = 2 * c.key_dim() + 2 * c.value_dim() + 2 * c.linear_num_value_heads;
        let mix_dim = c.value_dim().max(c.num_attention_heads * c.head_dim);
        let kv_bytes = c.num_key_value_heads * max_ctx * c.head_dim * 2;
        let conv_dim = 2 * c.key_dim() + c.value_dim();
        let upd_bytes = MAXB * c.linear_num_value_heads * (1 + 2 * 128) * 4;

        let mut states = Vec::new();
        for layer in &model.layers {
            states.push(match layer.mixer {
                Mixer::Gdn { .. } => LayerState::Gdn(GdnState {
                    proj: [fbuf(ROWS, gdn_ld)?, fbuf(ROWS, gdn_ld)?],
                    conv: [fbuf(3, conv_dim)?, fbuf(3, conv_dim)?],
                    s: fbuf(c.linear_num_value_heads, 128 * 128)?,
                    upd: [DevBuf::zeroed(upd_bytes)?, DevBuf::zeroed(upd_bytes)?],
                }),
                Mixer::Attn { .. } => {
                    LayerState::Attn(AttnState { k: DevBuf::zeroed(kv_bytes)?, vt: DevBuf::zeroed(kv_bytes)? })
                }
            });
        }
        let hot_slots = model.draft_head.as_ref().map_or(0, |h| h.mat.n);
        let mtp_state = match model.mtp {
            Some(_) => Some(AttnState { k: DevBuf::zeroed(kv_bytes)?, vt: DevBuf::zeroed(kv_bytes)? }),
            None => None,
        };
        Ok(Self {
            max_ctx,
            states,
            mtp_state,
            ids: DevBuf::zeroed(ROWS * 4)?,
            ids2: DevBuf::zeroed(ROWS * 4)?,
            x: fbuf(ROWS, h)?,
            aproj: fbuf(ROWS, attn_ld)?,
            qfrag: DevBuf::zeroed(c.num_attention_heads * c.head_dim * MAXB * 2)?,
            scores: fbuf(c.num_attention_heads * MAXB, max_ctx)?,
            pfrag: DevBuf::zeroed(c.num_attention_heads * max_ctx * MAXB * 2)?,
            frag_x: DevBuf::zeroed(h * 16)?,
            part_x: fbuf(h / 16, MAXB)?,
            frag_m: DevBuf::zeroed(h * 16)?,
            part_m: fbuf(h / 16, MAXB)?,
            frag_mix: DevBuf::zeroed(mix_dim * 16)?,
            frag_act: DevBuf::zeroed(c.intermediate_size * 16)?,
            frag_cat: DevBuf::zeroed(2 * h * 16)?,
            logits: fbuf(ROWS, c.vocab_size)?,
            top_val: fbuf(MAXB, TOPK)?,
            top_idx: DevBuf::zeroed(MAXB * TOPK * 4)?,
            top_cand: DevBuf::zeroed(MAXB * (2 + 2 * TOPK_CAP) * 4)?,
            mx: fbuf(ROWS, h)?,
            draft_val: fbuf(1, MAXB)?,
            draft_idx: DevBuf::zeroed(MAXB * 4)?,
            x8: DevBuf::zeroed(c.intermediate_size.max(2 * h) * 16)?,
            sx8: fbuf(c.intermediate_size.max(2 * h) / 128 + 1, MAXB)?,
            claims: DevBuf::zeroed(CLAIMS * 4)?,
            claim_slot: std::cell::Cell::new(0),
            hot_ids: (0..hot_slots as u32).collect(),
            hot_slot: (0..hot_slots as u32).map(|t| (t, t)).collect(),
            hot_victim: hot_slots.saturating_sub(1),
            parity: 0,
            commit: 0,
            last_nb: 0,
            mtp_prenorm: false,
            mtp_pos_shift: 0,
            dev,
            model,
            k,
        })
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    pub fn has_mtp(&self) -> bool {
        self.model.mtp.is_some()
    }

    /// Forgets the sequence. KV caches need no clearing: positions that were not written by
    /// the current sequence get zero attention weight.
    pub fn reset(&mut self) -> Result<()> {
        for st in &self.states {
            if let LayerState::Gdn(g) = st {
                g.s.zero()?;
                g.conv[0].zero()?;
                g.conv[1].zero()?;
            }
        }
        self.parity = 0;
        self.commit = 0;
        self.last_nb = 0;
        Ok(())
    }

    fn main_stream(&self) -> Stream {
        Stream { x: self.x.ptr(), frag: self.frag_x.ptr(), part: self.part_x.ptr() }
    }

    fn mtp_stream(&self) -> Stream {
        Stream { x: self.mx.ptr(), frag: self.frag_m.ptr(), part: self.part_m.ptr() }
    }

    /// One skinny GEMM; see `gemm.cu` for the roles of the buffers of each variant.
    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, f: &[Func; 2], m: &Mat, xfrag: u64, xpart: u64, y: u64, ldy: usize, aux: u64, yfrag: u64, ypart: u64) -> Result<()> {
        let slot = self.claim_slot.get();
        if slot + 2 > CLAIMS {
            bail!("too many GEMM launches in one step");
        }
        self.claim_slot.set(slot + 2);
        f[m.fmt as usize].launch(
            (m.grid, 1),
            GEMM_WARPS * 32,
            m.smem,
            &[
                Arg::P(m.buf.ptr()),
                Arg::P(xfrag),
                Arg::P(xpart),
                Arg::P(y),
                Arg::P(self.claims.ptr() + (slot * 4) as u64),
                Arg::P(aux),
                Arg::P(yfrag),
                Arg::P(ypart),
                Arg::P(m.scale.as_ref().map_or(0, |s| s.ptr())),
                Arg::P(self.x8.ptr()),
                Arg::P(self.sx8.ptr()),
                Arg::I(m.n as i32),
                Arg::I(m.k as i32),
                Arg::I(ldy as i32),
                Arg::I(m.p as i32),
                Arg::F(self.model.cfg.rms_norm_eps as f32),
            ],
        )
    }

    /// Input projection of a mixer: normed residual -> f32 `y` with row stride `ldy`.
    fn proj_in(&self, m: &Mat, s: Stream, y: u64, ldy: usize) -> Result<()> {
        self.gemm(&self.k.gemm_scale_store, m, s.frag, s.part, y, ldy, 0, 0, 0)
    }

    /// Output projection: fragment-layout `x` added into the residual, which is re-emitted
    /// for the norm with weight `next_norm1`.
    fn proj_out(&self, m: &Mat, xfrag: u64, s: Stream, next_norm1: u64) -> Result<()> {
        self.gemm(&self.k.gemm_add_emit, m, xfrag, 0, s.x, self.model.cfg.hidden_size, next_norm1, s.frag, s.part)
    }

    /// Full attention block: projections, cache write, attention, output projection.
    fn attn_block(&self, layer: &Layer, st: &AttnState, s: Stream, nb: usize, pos0: usize, t0: usize) -> Result<()> {
        let c = &self.model.cfg;
        let Mixer::Attn { w_in, w_out, qnorm1, knorm1 } = &layer.mixer else { bail!("not an attention layer") };
        let eps = c.rms_norm_eps as f32;
        let (nh, nkv) = (c.num_attention_heads, c.num_key_value_heads);
        self.proj_in(w_in, s, self.aproj.ptr(), w_in.n)?;
        let g = nh / nkv;
        let t = pos0 + nb;
        let (ld, ctx) = (Arg::I(w_in.n as i32), Arg::I(self.max_ctx as i32));
        self.k.attn_prep.launch(
            (nkv as u32, nb as u32),
            256,
            0,
            &[
                Arg::P(self.aproj.ptr()),
                Arg::P(st.k.ptr()),
                Arg::P(st.vt.ptr()),
                Arg::P(self.qfrag.ptr()),
                Arg::P(knorm1.ptr()),
                Arg::P(qnorm1.ptr()),
                Arg::P(self.model.inv_freq.ptr()),
                Arg::I(pos0 as i32),
                ld,
                Arg::I(nh as i32),
                Arg::I(nkv as i32),
                ctx,
                Arg::F(eps),
            ],
        )?;
        self.k.attn_scores.launch(
            (nkv as u32, t.div_ceil(512) as u32),
            1024,
            0,
            &[
                Arg::P(st.k.ptr()),
                Arg::P(self.qfrag.ptr()),
                Arg::P(self.scores.ptr()),
                Arg::I(t as i32),
                ctx,
                Arg::I(g as i32),
                Arg::F(1.0 / (c.head_dim as f32).sqrt()),
            ],
        )?;
        self.k.attn_soft.launch(
            (nh as u32, MAXB as u32),
            1024,
            0,
            &[
                Arg::P(self.scores.ptr()),
                Arg::P(self.pfrag.ptr()),
                Arg::I(pos0 as i32),
                Arg::I(t0 as i32),
                Arg::I(nb as i32),
                Arg::I(t as i32),
                ctx,
                Arg::I(g as i32),
            ],
        )?;
        self.k.attn_mix.launch(
            (nkv as u32, (c.head_dim / 16) as u32),
            1024,
            (g * 16 * 1024) as u32,
            &[
                Arg::P(st.vt.ptr()),
                Arg::P(self.pfrag.ptr()),
                Arg::P(self.aproj.ptr()),
                Arg::P(self.frag_mix.ptr()),
                Arg::I(t as i32),
                ctx,
                ld,
                Arg::I(nh as i32),
                Arg::I(nkv as i32),
            ],
        )?;
        self.proj_out(w_out, self.frag_mix.ptr(), s, layer.post_norm1.ptr())
    }

    fn gdn_block(&self, layer: &Layer, st: &GdnState, s: Stream, nb: usize) -> Result<()> {
        let c = &self.model.cfg;
        let Mixer::Gdn { w_in, w_ba, w_out, convw, neg_a, dt_bias, normw } = &layer.mixer else {
            bail!("not a linear attention layer")
        };
        let (cur, prev) = (self.parity, self.parity ^ 1);
        // Row stride of the projection buffer: q | k | v | z | b | a.
        let ld = 2 * c.key_dim() + 2 * c.value_dim() + 2 * c.linear_num_value_heads;
        self.proj_in(w_in, s, st.proj[cur].ptr(), ld)?;
        if let Some(w_ba) = w_ba {
            self.proj_in(w_ba, s, st.proj[cur].ptr() + (w_in.n * 4) as u64, ld)?;
        }
        self.k.gdn_step.launch(
            (c.linear_num_value_heads as u32, 1),
            1024,
            GDN_SMEM,
            &[
                Arg::P(st.proj[cur].ptr()),
                Arg::P(st.proj[prev].ptr()),
                Arg::P(st.conv[prev].ptr()),
                Arg::P(st.conv[cur].ptr()),
                Arg::P(st.s.ptr()),
                Arg::P(st.upd[prev].ptr()),
                Arg::P(st.upd[cur].ptr()),
                Arg::P(convw.ptr()),
                Arg::P(neg_a.ptr()),
                Arg::P(dt_bias.ptr()),
                Arg::P(normw.ptr()),
                Arg::P(self.frag_mix.ptr()),
                Arg::I(nb as i32),
                Arg::I(self.commit as i32),
                Arg::I(ld as i32),
                Arg::I(c.key_dim() as i32),
                Arg::I(c.value_dim() as i32),
                Arg::I((c.linear_num_value_heads / c.linear_num_key_heads) as i32),
                Arg::F(c.rms_norm_eps as f32),
            ],
        )?;
        self.proj_out(w_out, self.frag_mix.ptr(), s, layer.post_norm1.ptr())
    }

    /// MLP: gate/up projection with the SiLU gating fused into its epilogue, then the down
    /// projection back into the residual, emitted for the norm with weight `next_norm1`.
    fn mlp_block(&self, layer: &Layer, s: Stream, next_norm1: u64) -> Result<()> {
        self.gemm(&self.k.gemm_scale_silu, &layer.w_gu, s.frag, s.part, 0, 0, 0, self.frag_act.ptr(), 0)?;
        self.proj_out(&layer.w_down, self.frag_act.ptr(), s, next_norm1)
    }

    /// Logits of the eight rows of a stream (emitted for its final norm) into `self.logits`,
    /// with row stride `head.n`.
    fn lm_head(&self, head: &Mat, s: Stream) -> Result<()> {
        self.proj_in(head, s, self.logits.ptr(), head.n)
    }

    /// Makes sure `toks` can be drafted: tokens the draft head does not hold replace the
    /// ones that have gone unused longest among its upper half (the lower half keeps the
    /// most common tokens of the vocabulary).
    pub fn note_tokens(&mut self, toks: &[u32]) -> Result<()> {
        let Some(hot) = &self.model.draft_head else { return Ok(()) };
        for &tok in toks {
            if self.hot_slot.contains_key(&tok) || tok as usize >= self.model.cfg.vocab_size {
                continue;
            }
            let slots = hot.mat.n;
            let slot = self.hot_victim;
            self.hot_victim = if slot <= slots / 2 { slots - 1 } else { slot - 1 };
            self.hot_slot.remove(&self.hot_ids[slot]);
            self.hot_ids[slot] = tok;
            self.hot_slot.insert(tok, slot as u32);
            hot.tok.write(slot * 4, &[tok as i32])?;
            self.k.hot_set_rows.launch(
                (1, 1),
                1024,
                0,
                &[
                    Arg::P(self.model.lm_head.buf.ptr()),
                    Arg::P(hot.mat.buf.ptr()),
                    Arg::P(hot.col_scale.ptr()),
                    Arg::P(hot.tok.ptr()),
                    Arg::I(slot as i32),
                    Arg::I(hot.mat.k as i32),
                ],
            )?;
        }
        Ok(())
    }

    /// Runs `toks` as positions `pos0..` on top of the rows accepted so far. Enqueues the
    /// work and returns; results are read with [`Engine::topk`].
    pub fn forward(&mut self, toks: &[u32], pos0: usize) -> Result<()> {
        let nb = toks.len();
        if nb == 0 || nb > MAXB {
            bail!("a step takes 1..={MAXB} rows, got {nb}");
        }
        if pos0 + nb > self.max_ctx {
            bail!("context of {} tokens exceeded", self.max_ctx);
        }
        let c = &self.model.cfg;
        self.k.zero_u32.launch((4, 1), 1024, 0, &[Arg::P(self.claims.ptr()), Arg::I(CLAIMS as i32)])?;
        self.claim_slot.set(0);
        let mut ids = [0i32; MAXB];
        for (slot, t) in ids.iter_mut().zip(toks) {
            *slot = *t as i32;
        }
        self.ids.write(0, &ids)?;
        let s = self.main_stream();
        let layers = &self.model.layers;
        self.k.embed.launch(
            (MAXB as u32, 1),
            (c.hidden_size / 16).next_multiple_of(32) as u32,
            0,
            &[
                Arg::P(self.ids.ptr()),
                Arg::P(self.model.embed.ptr()),
                Arg::P(s.x),
                Arg::P(layers[0].in_norm1.ptr()),
                Arg::P(s.frag),
                Arg::P(s.part),
                Arg::I(nb as i32),
                Arg::I(c.hidden_size as i32),
            ],
        )?;
        for (i, (layer, st)) in layers.iter().zip(&self.states).enumerate() {
            match st {
                LayerState::Gdn(g) => self.gdn_block(layer, g, s, nb)?,
                LayerState::Attn(a) => self.attn_block(layer, a, s, nb, pos0, 0)?,
            }
            let next = layers.get(i + 1).map_or(&self.model.final_norm1, |l| &l.in_norm1);
            self.mlp_block(layer, s, next.ptr())?;
        }
        self.parity ^= 1;
        self.last_nb = nb;
        self.commit = nb;
        Ok(())
    }

    /// Keeps only the first `rows` rows of the last step.
    pub fn accept(&mut self, rows: usize) {
        debug_assert!(rows >= 1 && rows <= self.last_nb);
        self.commit = rows;
    }

    /// The `k` best `(token, logit)` candidates of each of the first `rows` rows of the last
    /// step, best first. Waits for the step to finish.
    pub fn topk(&mut self, rows: usize, k: usize) -> Result<Vec<Vec<(u32, f32)>>> {
        let c = &self.model.cfg;
        let k = k.clamp(1, TOPK);
        self.lm_head(&self.model.lm_head, self.main_stream())?;
        if k > 1 {
            // One pass that returns a superset of the top k; sorted here.
            const W: usize = 2 + 2 * TOPK_CAP;
            self.k.topk_cand.launch(
                (rows as u32, 1),
                1024,
                0,
                &[
                    Arg::P(self.logits.ptr()),
                    Arg::P(self.top_cand.ptr()),
                    Arg::I(c.vocab_size as i32),
                    Arg::I(k as i32),
                    Arg::I(TOPK_CAP as i32),
                ],
            )?;
            let mut raw = vec![0i32; rows * W];
            self.top_cand.read(0, &mut raw)?;
            if raw.chunks(W).all(|r| (k..=TOPK_CAP).contains(&(r[0] as usize))) {
                return Ok(raw
                    .chunks(W)
                    .map(|r| {
                        let mut cands: Vec<(u32, f32)> = r[2..2 + 2 * r[0] as usize]
                            .chunks(2)
                            .map(|e| (e[1] as u32, f32::from_bits(e[0] as u32)))
                            .collect();
                        cands.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                        cands.truncate(k);
                        cands
                    })
                    .collect());
            }
            // More ties than slots: fall through to the exact selection kernel.
        }
        self.k.topk.launch(
            (rows as u32, 1),
            1024,
            0,
            &[
                Arg::P(self.logits.ptr()),
                Arg::P(self.top_val.ptr()),
                Arg::P(self.top_idx.ptr()),
                Arg::P(0),
                Arg::I(c.vocab_size as i32),
                Arg::I(k as i32),
                Arg::I(TOPK as i32),
            ],
        )?;
        let mut vals = [0f32; MAXB * TOPK];
        let mut idx = [0i32; MAXB * TOPK];
        self.top_val.read(0, &mut vals)?;
        self.top_idx.read(0, &mut idx)?;
        Ok((0..rows)
            .map(|m| (0..k).map(|r| (idx[m * TOPK + r] as u32, vals[m * TOPK + r])).collect())
            .collect())
    }

    /// One pass of the MTP head over `nb` rows: row `m` combines hidden state `hid[m]`
    /// (normalised with `src1` first, unless that is 0) with the embedding of device token
    /// `ids[m]`, as position `pos0 + m`. Leaves the head's residual in the MTP stream.
    fn mtp_pass(&self, hid: u64, src1: u64, ids: u64, nb: usize, pos0: usize) -> Result<()> {
        let (Some(mtp), Some(st)) = (&self.model.mtp, &self.mtp_state) else { bail!("checkpoint has no MTP head") };
        let c = &self.model.cfg;
        let h = c.hidden_size;
        self.k.mtp_input.launch(
            (MAXB as u32, 1),
            1024,
            0,
            &[
                Arg::P(ids),
                Arg::P(self.model.embed.ptr()),
                Arg::P(hid),
                Arg::P(src1),
                Arg::P(mtp.we1.ptr()),
                Arg::P(mtp.wh1.ptr()),
                Arg::P(self.frag_cat.ptr()),
                Arg::I(nb as i32),
                Arg::I(h as i32),
                Arg::F(c.rms_norm_eps as f32),
            ],
        )?;
        let s = self.mtp_stream();
        self.gemm(&self.k.gemm_store_emit, &mtp.fc, self.frag_cat.ptr(), 0, s.x, h, mtp.layer.in_norm1.ptr(), s.frag, s.part)?;
        let pos = (pos0 as i64 + self.mtp_pos_shift).max(1) as usize;
        if pos + nb > self.max_ctx {
            bail!("context of {} tokens exceeded", self.max_ctx);
        }
        self.attn_block(&mtp.layer, st, s, nb, pos, 1)?;
        self.mlp_block(&mtp.layer, s, mtp.norm1.ptr())
    }

    /// Records the first `next.len()` rows of the last step in the MTP head's cache, given
    /// the token that follows each row. `pos0` is the position of the step's first row.
    pub fn mtp_observe(&mut self, next: &[u32], pos0: usize) -> Result<()> {
        let mut ids = [0i32; MAXB];
        for (slot, t) in ids.iter_mut().zip(next) {
            *slot = *t as i32;
        }
        self.ids2.write(0, &ids)?;
        let src1 = if self.mtp_prenorm { 0 } else { self.model.final_norm1.ptr() };
        self.mtp_pass(self.x.ptr(), src1, self.ids2.ptr(), next.len(), pos0 + 1)
    }

    /// [`Engine::mtp_observe`], then drafts `n` tokens that follow `next`'s last token.
    pub fn mtp_draft(&mut self, next: &[u32], pos0: usize, n: usize) -> Result<Vec<u32>> {
        let h = self.model.cfg.hidden_size;
        let n = n.min(MAXB - 1);
        let rows = next.len();
        self.mtp_observe(next, pos0)?;
        let Some(mtp) = &self.model.mtp else { bail!("checkpoint has no MTP head") };
        // The row of `mx` holding the head's latest output.
        let mut row = rows - 1;
        for j in 0..n {
            if j > 0 {
                // Feed the head its own output and the token it just drafted.
                let hid = self.mx.ptr() + (row * h * 4) as u64;
                self.mtp_pass(hid, mtp.norm1.ptr(), self.draft_idx.ptr() + ((j - 1) * 4) as u64, 1, pos0 + rows + j)?;
                row = 0;
            }
            // Draft head: the hot vocabulary if there is one, else the exact head.
            let (head, map) = match &self.model.draft_head {
                Some(hot) => (&hot.mat, hot.tok.ptr()),
                None => (&self.model.lm_head, 0),
            };
            self.lm_head(head, self.mtp_stream())?;
            self.k.topk.launch(
                (1, 1),
                1024,
                0,
                &[
                    Arg::P(self.logits.ptr() + (row * head.n * 4) as u64),
                    Arg::P(self.draft_val.ptr() + (j * 4) as u64),
                    Arg::P(self.draft_idx.ptr() + (j * 4) as u64),
                    Arg::P(map),
                    Arg::I(head.n as i32),
                    Arg::I(1),
                    Arg::I(1),
                ],
            )?;
        }
        let mut idx = [0i32; MAXB];
        self.draft_idx.read(0, &mut idx)?;
        Ok(idx[..n].iter().map(|&t| t as u32).collect())
    }

    pub fn synchronize(&self) -> Result<()> {
        quf_cuda::synchronize()
    }
}
