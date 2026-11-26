//! OpenAI-compatible HTTP server for the single-stream engine.
//!
//! The engine decodes one sequence at a time, so requests are served one after another on
//! the thread that owns the CUDA context. Endpoints:
//!
//!   GET  /health
//!   GET  /v1/models
//!   POST /v1/chat/completions   (`stream: true` gives server-sent events)

use anyhow::{anyhow, bail, Context, Result};
use quf_engine::chat::{Chat, Detokenizer};
use quf_engine::{generate_steps, Engine, GenParams, GenStats};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const USAGE: &str = "\
quf-server --model DIR [options]

  --host ADDR        default 0.0.0.0
  --port N           default 8000
  --name NAME        model name reported by the API (default: the directory's model id)
  --drafts N         tokens drafted per step, 0..7 (default 7)
  --max-ctx N        context window to allocate (default 32768)
  --gpu N            device ordinal (default 0)
";

const MAX_BODY: usize = 64 << 20;

struct Server {
    engine: Engine,
    chat: Chat,
    name: String,
    drafts: usize,
    max_ctx: usize,
    served: u64,
}

struct Request {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn read_request(stream: &TcpStream) -> Result<Request> {
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader.read_line(&mut line)?;
    let mut parts = line.split_whitespace();
    let method = parts.next().ok_or_else(|| anyhow!("empty request"))?.to_string();
    let path = parts.next().ok_or_else(|| anyhow!("request line has no path"))?.to_string();
    let mut length = 0usize;
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 || line.trim_end().is_empty() {
            break;
        }
        if let Some((key, value)) = line.split_once(':') {
            if key.eq_ignore_ascii_case("content-length") {
                length = value.trim().parse().context("bad Content-Length")?;
            }
        }
    }
    if length > MAX_BODY {
        bail!("request body of {length} bytes is too large");
    }
    let mut body = vec![0u8; length];
    reader.read_exact(&mut body)?;
    Ok(Request { method, path, body })
}

fn respond(stream: &mut TcpStream, status: &str, body: &Value) -> Result<()> {
    let text = body.to_string();
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
        text.len()
    )?;
    Ok(stream.flush()?)
}

fn error(stream: &mut TcpStream, status: &str, message: &str) -> Result<()> {
    respond(stream, status, &json!({"error": {"message": message, "type": "invalid_request_error"}}))
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Message content may be a string or a list of `{type: "text", text}` parts; the chat
/// template wants strings.
fn flatten_content(messages: &mut Value) -> Result<()> {
    for message in messages.as_array_mut().ok_or_else(|| anyhow!("`messages` must be an array"))? {
        let Some(parts) = message.get("content").and_then(Value::as_array) else { continue };
        let mut text = String::new();
        for part in parts {
            match part.get("type").and_then(Value::as_str) {
                Some("text") => text.push_str(part.get("text").and_then(Value::as_str).unwrap_or("")),
                other => bail!("unsupported content part type {other:?}: this server is text-only"),
            }
        }
        message["content"] = Value::String(text);
    }
    Ok(())
}

impl Server {
    fn handle(&mut self, stream: &mut TcpStream) -> Result<()> {
        let request = match read_request(stream) {
            Ok(r) => r,
            Err(e) => return error(stream, "400 Bad Request", &e.to_string()),
        };
        let path = request.path.split('?').next().unwrap_or("");
        match (request.method.as_str(), path) {
            ("GET", "/health") | ("GET", "/") => respond(stream, "200 OK", &json!({"status": "ok"})),
            ("GET", "/v1/models") => respond(
                stream,
                "200 OK",
                &json!({"object": "list", "data": [{"id": self.name, "object": "model", "created": now(), "owned_by": "quf"}]}),
            ),
            ("POST", "/v1/chat/completions") => {
                let body: Value = match serde_json::from_slice(&request.body) {
                    Ok(v) => v,
                    Err(e) => return error(stream, "400 Bad Request", &format!("invalid JSON: {e}")),
                };
                match self.prepare(&body) {
                    Ok((ids, params)) => self.complete(stream, &body, &ids, &params),
                    Err(e) => error(stream, "400 Bad Request", &e.to_string()),
                }
            }
            _ => error(stream, "404 Not Found", "unknown endpoint"),
        }
    }

    fn prepare(&self, body: &Value) -> Result<(Vec<u32>, GenParams)> {
        let mut messages = body.get("messages").cloned().ok_or_else(|| anyhow!("`messages` is required"))?;
        flatten_content(&mut messages)?;
        if body.get("n").and_then(Value::as_u64).unwrap_or(1) != 1 {
            bail!("only n = 1 is supported");
        }
        let think = body
            .pointer("/chat_template_kwargs/enable_thinking")
            .or_else(|| body.get("enable_thinking"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let ids = self.chat.encode(&self.chat.render(&messages, body.get("tools"), think)?)?;
        if ids.len() + 1 >= self.max_ctx {
            bail!("the prompt has {} tokens; the context window is {}", ids.len(), self.max_ctx);
        }
        let num = |key: &str| body.get(key).and_then(Value::as_f64);
        let room = self.max_ctx - ids.len() - 1;
        let max_tokens = num("max_completion_tokens").or(num("max_tokens")).map_or(room, |v| v.max(1.0) as usize);
        let params = GenParams {
            max_tokens: max_tokens.min(room),
            temperature: num("temperature").unwrap_or(0.7) as f32,
            top_k: num("top_k").unwrap_or(20.0) as usize,
            top_p: num("top_p").unwrap_or(0.8) as f32,
            presence_penalty: num("presence_penalty").unwrap_or(0.0) as f32,
            seed: body.get("seed").and_then(Value::as_u64).unwrap_or_else(|| now() ^ self.served.wrapping_mul(0x9E37_79B9)),
            drafts: self.drafts,
            stop_ids: self.chat.eos_ids.clone(),
        };
        Ok((ids, params))
    }

    fn complete(&mut self, stream: &mut TcpStream, body: &Value, ids: &[u32], params: &GenParams) -> Result<()> {
        self.served += 1;
        let id = format!("chatcmpl-{:x}{:04x}", now(), self.served);
        let created = now();
        let streaming = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
        let usage_chunk = body.pointer("/stream_options/include_usage").and_then(Value::as_bool).unwrap_or(false);
        let stops: Vec<String> = match body.get("stop") {
            Some(Value::String(s)) => vec![s.clone()],
            Some(Value::Array(a)) => a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect(),
            _ => Vec::new(),
        };
        let hold = stops.iter().map(String::len).max().unwrap_or(1).max(1) - 1;
        let name = self.name.clone();
        let chunk = |delta: Value, finish: Value| {
            json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": name,
                   "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
        };
        let send = |stream: &mut TcpStream, v: &Value| -> bool {
            write!(stream, "data: {v}\n\n").and_then(|_| stream.flush()).is_ok()
        };
        if streaming {
            write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
            send(stream, &chunk(json!({"role": "assistant", "content": ""}), Value::Null));
        }

        // The decode loop only hands each step's tokens to a writer thread, which turns them
        // into text, watches for stop strings and writes the events; `halt` is its way to end
        // the generation early.
        let chat = &self.chat;
        let engine = &mut self.engine;
        let halt = AtomicBool::new(false);
        let (tx, rx) = mpsc::channel::<Vec<u32>>();
        let (stats, written) = std::thread::scope(|scope| {
            let (chunk, send, stops, halt) = (&chunk, &send, &stops, &halt);
            let stream = &mut *stream;
            let writer = scope.spawn(move || {
                // `text` is everything decoded so far, `sent` how much of it was released. The
                // last `hold` bytes stay back until they cannot be the start of a stop string.
                let (mut text, mut sent, mut stop_hit, mut alive) = (String::new(), 0usize, false, true);
                let mut detok = Detokenizer::new(chat);
                for toks in rx.iter() {
                    if stop_hit || !alive {
                        continue;
                    }
                    for tok in toks {
                        if let Ok(piece) = detok.push(tok) {
                            text.push_str(&piece);
                        }
                    }
                    let mut from = sent.saturating_sub(hold);
                    while !text.is_char_boundary(from) {
                        from -= 1;
                    }
                    if let Some(at) = stops.iter().filter_map(|s| text[from..].find(s.as_str())).min() {
                        text.truncate(from + at);
                        stop_hit = true;
                    }
                    let mut upto = if stop_hit { text.len() } else { text.len().saturating_sub(hold) };
                    while !text.is_char_boundary(upto) {
                        upto -= 1;
                    }
                    if streaming && upto > sent {
                        alive = send(stream, &chunk(json!({"content": &text[sent..upto]}), Value::Null));
                        sent = upto;
                    }
                    if stop_hit || !alive {
                        halt.store(true, Ordering::Relaxed);
                    }
                }
                (text, sent, stop_hit, alive)
            });
            let stats = generate_steps(engine, ids, params, |toks| {
                tx.send(toks.to_vec()).is_ok() && !halt.load(Ordering::Relaxed)
            });
            drop(tx);
            (stats, writer.join())
        });
        let stats: GenStats = stats?;
        let (text, sent, stop_hit, alive) = written.map_err(|_| anyhow!("the writer thread panicked"))?;
        let emitted = stats.completion_tokens;
        let finish = if stop_hit || stats.stopped { "stop" } else { "length" };
        let usage = json!({
            "prompt_tokens": stats.prompt_tokens,
            "completion_tokens": emitted,
            "total_tokens": stats.prompt_tokens + emitted,
        });
        eprintln!(
            "{id}: {} prompt + {emitted} completion tokens, prefill {:.3} s, decode {:.3} s = {:.1} tokens/s ({:.2} tokens/step)",
            stats.prompt_tokens,
            stats.prefill_s,
            stats.decode_s,
            stats.tokens_per_s(),
            stats.tokens_per_step()
        );
        if !alive {
            return Ok(());
        }
        if streaming {
            if sent < text.len() {
                send(stream, &chunk(json!({"content": &text[sent..]}), Value::Null));
            }
            send(stream, &chunk(json!({}), json!(finish)));
            if usage_chunk {
                send(
                    stream,
                    &json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": self.name, "choices": [], "usage": usage}),
                );
            }
            write!(stream, "data: [DONE]\n\n")?;
            Ok(stream.flush()?)
        } else {
            respond(
                stream,
                "200 OK",
                &json!({
                    "id": id, "object": "chat.completion", "created": created, "model": self.name,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
                    "usage": usage,
                }),
            )
        }
    }
}

fn main() -> Result<()> {
    let (mut model, mut host, mut port, mut name) = (None::<PathBuf>, "0.0.0.0".to_string(), 8000u16, None::<String>);
    let (mut drafts, mut max_ctx, mut gpu) = (7usize, 32768usize, 0i32);
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut val = || it.next().ok_or_else(|| anyhow!("{flag} needs a value"));
        match flag.as_str() {
            "--model" => model = Some(val()?.into()),
            "--host" => host = val()?,
            "--port" => port = val()?.parse()?,
            "--name" => name = Some(val()?),
            "--drafts" => drafts = val()?.parse()?,
            "--max-ctx" => max_ctx = val()?.parse()?,
            "--gpu" => gpu = val()?.parse()?,
            "-h" | "--help" => {
                print!("{USAGE}");
                return Ok(());
            }
            other => bail!("unknown argument {other}\n\n{USAGE}"),
        }
    }
    let model = model.ok_or_else(|| anyhow!("--model is required\n\n{USAGE}"))?;
    let chat = Chat::load(&model)?;
    let engine = quf_engine::load(&model, gpu, max_ctx, drafts > 0)?;
    let name = name.unwrap_or_else(|| "Qwen/Qwen3.8-27B".to_string());
    let mut server = Server { engine, chat, name, drafts, max_ctx, served: 0 };

    let listener = TcpListener::bind((host.as_str(), port)).with_context(|| format!("binding {host}:{port}"))?;
    eprintln!("listening on http://{host}:{port}");
    for stream in listener.incoming() {
        let Ok(mut stream) = stream else { continue };
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
        if let Err(e) = server.handle(&mut stream) {
            eprintln!("request failed: {e:#}");
        }
    }
    Ok(())
}
