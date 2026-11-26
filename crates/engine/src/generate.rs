//! The generation loop: prefill, then draft-and-verify decoding.

use crate::engine::{Engine, MAXB, TOPK};
use anyhow::Result;
use std::collections::HashSet;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct GenParams {
    pub max_tokens: usize,
    /// 0 selects greedy decoding.
    pub temperature: f32,
    /// At most [`TOPK`]; 0 means [`TOPK`].
    pub top_k: usize,
    pub top_p: f32,
    pub presence_penalty: f32,
    pub seed: u64,
    /// Tokens drafted by the MTP head per step (0 disables speculation).
    pub drafts: usize,
    pub stop_ids: Vec<u32>,
}

impl Default for GenParams {
    fn default() -> Self {
        Self {
            max_tokens: 1024,
            temperature: 0.0,
            top_k: 20,
            top_p: 1.0,
            presence_penalty: 0.0,
            seed: 0,
            drafts: 3,
            stop_ids: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct GenStats {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub prefill_s: f64,
    /// Time from the end of prefill to the last token.
    pub decode_s: f64,
    pub steps: usize,
    pub stopped: bool,
    /// Decode time spent running and reading the model steps, and drafting, respectively.
    pub verify_s: f64,
    pub draft_s: f64,
}

impl GenStats {
    pub fn tokens_per_s(&self) -> f64 {
        self.completion_tokens as f64 / self.decode_s.max(1e-9)
    }

    pub fn tokens_per_step(&self) -> f64 {
        self.completion_tokens as f64 / self.steps.max(1) as f64
    }

    pub fn step_ms(&self) -> f64 {
        self.decode_s * 1e3 / self.steps.max(1) as f64
    }
}

/// xorshift64* — small, fast, and reproducible from a seed.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn uniform(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / (1u64 << 24) as f32
    }
}

/// Samples from the device's candidate list (sorted by logit, best first).
fn sample(cands: &[(u32, f32)], p: &GenParams, seen: &HashSet<u32>, rng: &mut Rng) -> u32 {
    if p.temperature <= 0.0 && p.presence_penalty == 0.0 {
        return cands[0].0;
    }
    let mut c: Vec<(u32, f32)> = cands
        .iter()
        .map(|&(t, l)| (t, if seen.contains(&t) { l - p.presence_penalty } else { l }))
        .collect();
    c.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    if p.temperature <= 0.0 {
        return c[0].0;
    }
    c.truncate(if p.top_k == 0 { TOPK } else { p.top_k.min(TOPK) });
    let max = c[0].1;
    let mut probs: Vec<f32> = c.iter().map(|&(_, l)| ((l - max) / p.temperature).exp()).collect();
    let total: f32 = probs.iter().sum();
    let mut kept = probs.len();
    if p.top_p < 1.0 {
        let mut acc = 0.0;
        for (i, pr) in probs.iter().enumerate() {
            acc += pr / total;
            if acc >= p.top_p {
                kept = i + 1;
                break;
            }
        }
    }
    probs.truncate(kept);
    let total: f32 = probs.iter().sum();
    let mut r = rng.uniform() * total;
    for (i, pr) in probs.iter().enumerate() {
        r -= pr;
        if r <= 0.0 {
            return c[i].0;
        }
    }
    c[kept - 1].0
}

/// Generates a continuation of `prompt`. `on_token` receives every token as soon as it is
/// final and returns `false` to stop early.
///
/// Each decode step verifies the drafts of the previous one: row 0 is the last sampled
/// token, rows 1.. are drafts. The token sampled from row `i` is the model's own choice for
/// that position, so it is emitted as long as every earlier draft matched what was sampled.
/// The output distribution is therefore exactly the model's; drafts only decide how many
/// tokens a step yields.
pub fn generate(
    engine: &mut Engine,
    prompt: &[u32],
    params: &GenParams,
    mut on_token: impl FnMut(u32) -> bool,
) -> Result<GenStats> {
    generate_steps(engine, prompt, params, |toks| toks.iter().all(|&t| on_token(t)))
}

/// Like [`generate`], but `on_step` receives all tokens of one decode step at once.
pub fn generate_steps(
    engine: &mut Engine,
    prompt: &[u32],
    params: &GenParams,
    mut on_step: impl FnMut(&[u32]) -> bool,
) -> Result<GenStats> {
    let mut stats = GenStats { prompt_tokens: prompt.len(), ..Default::default() };
    anyhow::ensure!(!prompt.is_empty(), "empty prompt");
    let drafts_per_step = if engine.has_mtp() { params.drafts.min(MAXB - 1) } else { 0 };
    let greedy = params.temperature <= 0.0 && params.presence_penalty == 0.0;
    let k = if greedy { 1 } else { TOPK };
    let mut rng = Rng::new(params.seed);
    let mut seen: HashSet<u32> = HashSet::new();

    engine.reset()?;
    engine.note_tokens(prompt)?;
    let start = Instant::now();
    // Everything but the last prompt token; the MTP head sees each position with its
    // (known) successor so that its cache covers the prompt.
    let body = &prompt[..prompt.len() - 1];
    let mut pos = 0;
    for chunk in body.chunks(MAXB) {
        engine.forward(chunk, pos)?;
        if drafts_per_step > 0 {
            engine.mtp_observe(&prompt[pos + 1..pos + 1 + chunk.len()], pos)?;
        }
        pos += chunk.len();
    }
    engine.synchronize()?;
    stats.prefill_s = start.elapsed().as_secs_f64();

    let decode_start = Instant::now();
    let mut rows: Vec<u32> = vec![prompt[prompt.len() - 1]];
    let mut out: Vec<u32> = Vec::with_capacity(MAXB);
    'decode: while stats.completion_tokens < params.max_tokens {
        if pos + rows.len() > engine.max_ctx() {
            rows.truncate(engine.max_ctx().saturating_sub(pos));
            if rows.is_empty() {
                break;
            }
        }
        let step_start = Instant::now();
        engine.forward(&rows, pos)?;
        let cands = engine.topk(rows.len(), k)?;
        stats.steps += 1;
        stats.verify_s += step_start.elapsed().as_secs_f64();

        out.clear();
        for (i, row) in cands.iter().enumerate() {
            if i > 0 && rows[i] != out[i - 1] {
                break;
            }
            let tok = sample(row, params, &seen, &mut rng);
            out.push(tok);
            if params.presence_penalty != 0.0 {
                seen.insert(tok);
            }
        }
        let accepted = out.len();
        engine.accept(accepted);
        engine.note_tokens(&out)?;

        let (mut emit, mut done) = (0, false);
        for tok in &out {
            if params.stop_ids.contains(tok) {
                stats.stopped = true;
                done = true;
                break;
            }
            emit += 1;
            stats.completion_tokens += 1;
            if stats.completion_tokens >= params.max_tokens {
                done = true;
                break;
            }
        }
        if (emit > 0 && !on_step(&out[..emit])) || done {
            break 'decode;
        }

        let last = out[accepted - 1];
        rows.clear();
        rows.push(last);
        if drafts_per_step > 0 {
            let draft_start = Instant::now();
            rows.extend(engine.mtp_draft(&out, pos, drafts_per_step)?);
            stats.draft_s += draft_start.elapsed().as_secs_f64();
        }
        pos += accepted;
    }
    stats.decode_s = decode_start.elapsed().as_secs_f64();
    Ok(stats)
}
