//! Command-line runner: chat completion with speed report, or a correctness check against
//! a reference dump produced by `tools/reference.py`.

use anyhow::{anyhow, bail, Context, Result};
use quf_engine::chat::{Chat, Detokenizer};
use quf_engine::{generate, Engine, GenParams, MAXB};
use std::io::Write;
use std::path::PathBuf;

const USAGE: &str = "\
quf-run --model DIR [options]

  --prompt TEXT            user message (rendered with the chat template)
  --raw-prompt TEXT        text to continue, no chat template
  --ref FILE               check logits and greedy output against a reference dump
  --think                  leave the model's thinking mode on (default: off)
  --max-tokens N           default 1024
  --drafts N               tokens drafted per step by the MTP head, 0..7 (default 3)
  --temperature F          default 0 (greedy)
  --top-k N  --top-p F  --presence-penalty F  --seed N
  --runs N                 repeat the generation N times (default 1)
  --quiet                  do not print the generated text
  --json FILE              write run statistics as JSON
  --max-ctx N              context window to allocate (default 32768)
  --gpu N                  device ordinal (default 0)
  --no-mtp                 do not load the MTP head
  --mtp-prenorm            feed the MTP head the pre-norm hidden state
  --mtp-pos-shift N        offset of the MTP head's positions
";

#[derive(Default)]
struct Args {
    model: Option<PathBuf>,
    prompt: Option<String>,
    raw_prompt: Option<String>,
    reference: Option<PathBuf>,
    json: Option<PathBuf>,
    think: bool,
    quiet: bool,
    no_mtp: bool,
    mtp_prenorm: bool,
    mtp_pos_shift: i64,
    runs: usize,
    max_ctx: usize,
    gpu: i32,
    params: GenParams,
}

fn parse() -> Result<Args> {
    let mut a = Args { runs: 1, max_ctx: 32768, ..Default::default() };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut val = || it.next().ok_or_else(|| anyhow!("{flag} needs a value"));
        match flag.as_str() {
            "--model" => a.model = Some(val()?.into()),
            "--prompt" => a.prompt = Some(val()?),
            "--raw-prompt" => a.raw_prompt = Some(val()?),
            "--ref" => a.reference = Some(val()?.into()),
            "--json" => a.json = Some(val()?.into()),
            "--think" => a.think = true,
            "--quiet" => a.quiet = true,
            "--no-mtp" => a.no_mtp = true,
            "--mtp-prenorm" => a.mtp_prenorm = true,
            "--mtp-pos-shift" => a.mtp_pos_shift = val()?.parse()?,
            "--runs" => a.runs = val()?.parse()?,
            "--max-ctx" => a.max_ctx = val()?.parse()?,
            "--gpu" => a.gpu = val()?.parse()?,
            "--max-tokens" => a.params.max_tokens = val()?.parse()?,
            "--drafts" => a.params.drafts = val()?.parse()?,
            "--temperature" => a.params.temperature = val()?.parse()?,
            "--top-k" => a.params.top_k = val()?.parse()?,
            "--top-p" => a.params.top_p = val()?.parse()?,
            "--presence-penalty" => a.params.presence_penalty = val()?.parse()?,
            "--seed" => a.params.seed = val()?.parse()?,
            "-h" | "--help" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            other => bail!("unknown argument {other}\n\n{USAGE}"),
        }
    }
    Ok(a)
}

fn main() -> Result<()> {
    let args = parse()?;
    let model_dir = args.model.clone().ok_or_else(|| anyhow!("--model is required\n\n{USAGE}"))?;
    let chat = Chat::load(&model_dir)?;
    let mut engine = quf_engine::load(&model_dir, args.gpu, args.max_ctx, !args.no_mtp)?;
    engine.mtp_prenorm = args.mtp_prenorm;
    engine.mtp_pos_shift = args.mtp_pos_shift;

    if let Some(path) = &args.reference {
        return check_reference(&mut engine, &chat, path, &args);
    }

    let prompt_ids = if let Some(text) = &args.raw_prompt {
        chat.encode(text)?
    } else {
        let text = args.prompt.clone().ok_or_else(|| anyhow!("one of --prompt, --raw-prompt, --ref is required"))?;
        let messages = serde_json::json!([{"role": "user", "content": text}]);
        chat.encode(&chat.render(&messages, None, args.think)?)?
    };
    let mut params = args.params.clone();
    params.stop_ids = chat.eos_ids.clone();

    let mut runs = Vec::new();
    for run in 0..args.runs {
        let mut detok = Detokenizer::new(&chat);
        let show = !args.quiet && run == 0;
        let stats = generate(&mut engine, &prompt_ids, &params, |tok| {
            if show {
                if let Ok(piece) = detok.push(tok) {
                    print!("{piece}");
                    let _ = std::io::stdout().flush();
                }
            }
            true
        })?;
        if show {
            println!();
        }
        eprintln!(
            "run {run}: {} prompt tokens, prefill {:.3} s | {} tokens in {:.3} s = {:.1} tokens/s | {:.2} ms/step (verify {:.2} + draft {:.2}), {:.2} tokens/step",
            stats.prompt_tokens,
            stats.prefill_s,
            stats.completion_tokens,
            stats.decode_s,
            stats.tokens_per_s(),
            stats.step_ms(),
            stats.verify_s * 1e3 / stats.steps.max(1) as f64,
            stats.draft_s * 1e3 / stats.steps.max(1) as f64,
            stats.tokens_per_step(),
        );
        runs.push(serde_json::json!({
            "prompt_tokens": stats.prompt_tokens,
            "completion_tokens": stats.completion_tokens,
            "prefill_s": stats.prefill_s,
            "decode_s": stats.decode_s,
            "tokens_per_s": stats.tokens_per_s(),
            "step_ms": stats.step_ms(),
            "tokens_per_step": stats.tokens_per_step(),
        }));
    }
    quf_cuda::profile_report();
    if let Some(path) = &args.json {
        let report = serde_json::json!({
            "gpu": engine.dev.name,
            "drafts": params.drafts,
            "temperature": params.temperature,
            "runs": runs,
        });
        std::fs::write(path, serde_json::to_string_pretty(&report)?)?;
    }
    Ok(())
}

/// Compares the engine with a Hugging Face Transformers dump of the same checkpoint:
/// per-position top logits over the prompt, the greedy continuation, and that drafting
/// does not change the greedy output.
fn check_reference(engine: &mut Engine, chat: &Chat, path: &PathBuf, args: &Args) -> Result<()> {
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?)?;
    let ids = |v: &serde_json::Value| -> Vec<u32> {
        v.as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect()).unwrap_or_default()
    };
    let prompt = ids(&reference["prompt_ids"]);
    let greedy = ids(&reference["greedy_ids"]);
    let top = reference["top"].as_array().ok_or_else(|| anyhow!("reference has no `top`"))?;

    let mut template_ok = true;
    if let Some(text) = reference["prompt"].as_str() {
        let messages = serde_json::json!([{"role": "user", "content": text}]);
        let ours = chat.encode(&chat.render(&messages, None, false)?)?;
        template_ok = ours == prompt;
        println!("chat template + tokenizer: {}", if template_ok { "identical to Transformers" } else { "DIFFERS from Transformers" });
    }

    engine.reset()?;
    let (mut argmax_ok, mut max_diff, mut sum_diff, mut n_diff) = (0usize, 0f32, 0f64, 0usize);
    let mut pos = 0;
    for chunk in prompt.chunks(MAXB) {
        engine.forward(chunk, pos)?;
        let cands = engine.topk(chunk.len(), 5)?;
        for (i, row) in cands.iter().enumerate() {
            let want: Vec<(u32, f32)> = top[pos + i]
                .as_array()
                .ok_or_else(|| anyhow!("bad reference row"))?
                .iter()
                .map(|e| (e[0].as_u64().unwrap_or(0) as u32, e[1].as_f64().unwrap_or(0.0) as f32))
                .collect();
            if row[0].0 == want[0].0 {
                argmax_ok += 1;
            } else {
                eprintln!("  pos {}: argmax {} ({:.3}) vs reference {} ({:.3})", pos + i, row[0].0, row[0].1, want[0].0, want[0].1);
            }
            for (tok, logit) in row {
                if let Some((_, w)) = want.iter().find(|(t, _)| t == tok) {
                    let d = (logit - w).abs();
                    max_diff = max_diff.max(d);
                    sum_diff += d as f64;
                    n_diff += 1;
                }
            }
        }
        pos += chunk.len();
    }
    println!(
        "logits: argmax match {argmax_ok}/{} positions, top-5 logit diff max {max_diff:.4} mean {:.4}",
        prompt.len(),
        sum_diff / n_diff.max(1) as f64
    );

    let run = |engine: &mut Engine, drafts: usize| -> Result<(Vec<u32>, quf_engine::GenStats)> {
        let mut out = Vec::new();
        let params = GenParams { max_tokens: greedy.len(), drafts, ..args.params.clone() };
        let stats = generate(engine, &prompt, &params, |t| {
            out.push(t);
            true
        })?;
        Ok((out, stats))
    };
    let (plain, plain_stats) = run(engine, 0)?;
    let same = plain.iter().zip(&greedy).take_while(|(a, b)| a == b).count();
    println!(
        "greedy: {same}/{} tokens identical to the reference | {:.1} tokens/s, {:.2} ms/step",
        greedy.len(),
        plain_stats.tokens_per_s(),
        plain_stats.step_ms()
    );
    let mut lossless = true;
    if engine.has_mtp() {
        for drafts in [1usize, 2, 3, 4, 5, 7] {
            let (spec, stats) = run(engine, drafts)?;
            let equal = spec == plain;
            lossless &= equal;
            println!(
                "drafts {drafts}: output {} | {:.1} tokens/s, {:.2} ms/step, {:.2} tokens/step",
                if equal { "identical to no-draft decoding" } else { "DIFFERS from no-draft decoding" },
                stats.tokens_per_s(),
                stats.step_ms(),
                stats.tokens_per_step()
            );
        }
    }
    let ok = argmax_ok * 100 >= prompt.len() * 97 && same * 10 >= greedy.len() * 3 && lossless && template_ok;
    quf_cuda::profile_report();
    println!("RESULT: {}", if ok { "PASS" } else { "FAIL" });
    if !ok {
        std::process::exit(1);
    }
    Ok(())
}
