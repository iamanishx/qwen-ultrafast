//! Tokenizer and chat template of a checkpoint.

use anyhow::{anyhow, Context, Result};
use minijinja::{context, Environment, Error, ErrorKind, Value};
use std::path::Path;
use tokenizers::Tokenizer;

pub struct Chat {
    pub tokenizer: Tokenizer,
    template: String,
    pub eos_ids: Vec<u32>,
}

impl Chat {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json")).map_err(|e| anyhow!("tokenizer.json: {e}"))?;
        // `generation` is a Transformers extension that only marks the assistant span; an
        // always-true `if` keeps the template's whitespace control intact.
        let template = std::fs::read_to_string(model_dir.join("chat_template.jinja"))
            .context("reading chat_template.jinja")?
            .replace("{%- generation %}", "{%- if true %}")
            .replace("{%- endgeneration %}", "{%- endif %}")
            .replace("{% generation %}", "{% if true %}")
            .replace("{% endgeneration %}", "{% endif %}");
        let mut eos_ids = Vec::new();
        if let Ok(text) = std::fs::read_to_string(model_dir.join("generation_config.json")) {
            let v: serde_json::Value = serde_json::from_str(&text)?;
            match &v["eos_token_id"] {
                serde_json::Value::Array(a) => eos_ids.extend(a.iter().filter_map(|x| x.as_u64()).map(|x| x as u32)),
                serde_json::Value::Number(n) => eos_ids.extend(n.as_u64().map(|x| x as u32)),
                _ => {}
            }
        }
        for name in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(id) = tokenizer.token_to_id(name) {
                if !eos_ids.contains(&id) {
                    eos_ids.push(id);
                }
            }
        }
        Ok(Self { tokenizer, template, eos_ids })
    }

    /// Renders `messages` (OpenAI chat format) with the checkpoint's own template, ending
    /// with the assistant header.
    pub fn render(&self, messages: &serde_json::Value, tools: Option<&serde_json::Value>, enable_thinking: bool) -> Result<String> {
        let mut env = Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |msg: String| -> Result<Value, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, msg))
        });
        env.add_template("chat", &self.template)?;
        let rendered = env.get_template("chat")?.render(context! {
            messages => Value::from_serialize(messages),
            tools => tools.map(Value::from_serialize),
            add_generation_prompt => true,
            enable_thinking => enable_thinking,
        })?;
        Ok(rendered)
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.tokenizer.encode(text, false).map_err(|e| anyhow!("tokenize: {e}"))?.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer.decode(ids, false).map_err(|e| anyhow!("detokenize: {e}"))
    }
}

/// Turns a token stream into text pieces, holding back bytes that are not yet valid UTF-8.
pub struct Detokenizer<'a> {
    chat: &'a Chat,
    ids: Vec<u32>,
    emitted: usize,
}

impl<'a> Detokenizer<'a> {
    pub fn new(chat: &'a Chat) -> Self {
        Self { chat, ids: Vec::new(), emitted: 0 }
    }

    pub fn push(&mut self, id: u32) -> Result<String> {
        self.ids.push(id);
        let text = self.chat.decode(&self.ids)?;
        if text.ends_with('\u{fffd}') {
            return Ok(String::new());
        }
        let piece = text.get(self.emitted..).unwrap_or("").to_string();
        self.emitted = text.len();
        // Keep the decode window short: restart after a newline.
        if piece.ends_with('\n') {
            self.ids.clear();
            self.emitted = 0;
        }
        Ok(piece)
    }
}
