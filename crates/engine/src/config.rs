//! The subset of the checkpoint's `config.json` the text model needs.

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct RopeParameters {
    pub rope_theta: f64,
    #[serde(default = "default_partial")]
    pub partial_rotary_factor: f64,
}

fn default_partial() -> f64 {
    1.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct TextConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub layer_types: Vec<String>,
    pub linear_conv_kernel_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub rms_norm_eps: f64,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rope_parameters: RopeParameters,
    #[serde(default)]
    pub mtp_num_hidden_layers: usize,
}

#[derive(Debug, Clone, Deserialize)]
struct Root {
    text_config: TextConfig,
}

impl TextConfig {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("config.json");
        let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let cfg = serde_json::from_str::<Root>(&text).context("parsing config.json")?.text_config;
        cfg.validate()?;
        Ok(cfg)
    }

    /// The kernels are specialised for this family's head shapes; refuse anything else
    /// instead of computing garbage.
    fn validate(&self) -> Result<()> {
        if self.head_dim != 256 {
            bail!("attention head_dim {} is not supported (kernels assume 256)", self.head_dim);
        }
        if self.linear_key_head_dim != 128 || self.linear_value_head_dim != 128 {
            bail!("linear attention head dims must be 128");
        }
        if self.linear_conv_kernel_dim != 4 {
            bail!("linear_conv_kernel_dim must be 4");
        }
        if self.linear_num_value_heads % self.linear_num_key_heads != 0 {
            bail!("value heads must be a multiple of key heads");
        }
        let rot = (self.head_dim as f64 * self.rope_parameters.partial_rotary_factor) as usize;
        if rot != 64 {
            bail!("rotary dim {rot} is not supported (kernels assume 64)");
        }
        if self.num_attention_heads / self.num_key_value_heads > 8 {
            bail!("more than 8 query heads per kv head is not supported");
        }
        if self.hidden_size % 512 != 0 || self.hidden_size > 8192 {
            bail!("hidden size must be a multiple of 512 and at most 8192");
        }
        if self.intermediate_size % 32 != 0 {
            bail!("intermediate size must be a multiple of 32");
        }
        if self.layer_types.len() != self.num_hidden_layers {
            bail!("layer_types does not match num_hidden_layers");
        }
        Ok(())
    }

    pub fn key_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    pub fn value_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    /// RoPE inverse frequencies, computed in f32 like the reference implementation.
    pub fn inv_freq(&self) -> Vec<f32> {
        let dim = 64usize;
        (0..dim / 2)
            .map(|i| 1.0f32 / (self.rope_parameters.rope_theta as f32).powf((2 * i) as f32 / dim as f32))
            .collect()
    }
}
