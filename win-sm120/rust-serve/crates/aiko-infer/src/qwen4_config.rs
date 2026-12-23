//! Qwen4-35B-A3B (`qwen4_moe` / `qwen4_moe_text`) configuration parser.

use serde::Deserialize;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen4RopeParams {
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f32,
    #[serde(default)]
    pub mrope_interleaved: bool,
    #[serde(default)]
    pub mrope_section: Vec<usize>,
}

fn default_rope_theta() -> f32 {
    10_000_000.0
}
fn default_partial_rotary() -> f32 {
    0.25
}

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen4TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default = "default_hc_count")]
    pub hc_count: usize,
    #[serde(default = "default_hc_lr")]
    pub hc_lowrank: usize,
    // GDN (linear_attention)
    #[serde(default = "default_gdn_k_heads")]
    pub linear_num_key_heads: usize,
    #[serde(default = "default_gdn_v_heads")]
    pub linear_num_value_heads: usize,
    #[serde(default = "default_gdn_dim")]
    pub linear_key_head_dim: usize,
    #[serde(default = "default_gdn_dim")]
    pub linear_value_head_dim: usize,
    #[serde(default = "default_conv_k")]
    pub linear_conv_kernel_dim: usize,
    // QSA sparse indexer
    #[serde(default = "default_idx_budget")]
    pub indexer_budget: usize,
    #[serde(default = "default_idx_compress")]
    pub indexer_compress_ratio: usize,
    #[serde(default = "default_idx_hdim")]
    pub indexer_head_dim: usize,
    #[serde(default = "default_idx_nh")]
    pub indexer_n_heads: usize,
    #[serde(default = "default_idx_kvh")]
    pub indexer_kv_heads: usize,
    // MoE
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    // PLE
    #[serde(default)]
    pub ple_layer_ids: Vec<usize>,
    #[serde(default = "default_ple_dim")]
    pub ple_embed_dim: usize,
    #[serde(default = "default_conv_k")]
    pub ple_conv_kernel_size: usize,
    #[serde(default = "default_ngram_size")]
    pub ngram_size: usize,
    #[serde(default = "default_heads_per_ngram")]
    pub heads_per_ngram: usize,
    // RoPE
    #[serde(default)]
    pub rope_parameters: Option<Qwen4RopeParams>,
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f32,
}

fn default_eps() -> f32 {
    1e-6
}
fn default_max_pos() -> usize {
    1_048_576
}
fn default_hc_count() -> usize {
    4
}
fn default_hc_lr() -> usize {
    256
}
fn default_gdn_k_heads() -> usize {
    16
}
fn default_gdn_v_heads() -> usize {
    32
}
fn default_gdn_dim() -> usize {
    128
}
fn default_conv_k() -> usize {
    4
}
fn default_idx_budget() -> usize {
    2048
}
fn default_idx_compress() -> usize {
    4
}
fn default_idx_hdim() -> usize {
    128
}
fn default_idx_nh() -> usize {
    4
}
fn default_idx_kvh() -> usize {
    1
}
fn default_ple_dim() -> usize {
    2048
}
fn default_ngram_size() -> usize {
    3
}
fn default_heads_per_ngram() -> usize {
    8
}

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen4VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub temporal_patch_size: usize,
    pub out_hidden_size: usize,
    pub num_position_embeddings: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen4Config {
    pub model_type: String,
    pub text_config: Qwen4TextConfig,
    #[serde(default)]
    pub vision_config: Option<Qwen4VisionConfig>,
    #[serde(default = "default_img_tok")]
    pub image_token_id: u32,
}

fn default_img_tok() -> u32 {
    248_056
}

impl Qwen4Config {
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let p = dir.join("config.json");
        let raw = fs::read_to_string(&p)
            .map_err(|e| format!("failed to read Qwen4 config {:?}: {e}", p))?;
        serde_json::from_str(&raw).map_err(|e| format!("invalid Qwen4 config.json: {e}"))
    }

    pub fn is_qwen4_dir(dir: &Path) -> bool {
        let p = dir.join("config.json");
        let Ok(raw) = fs::read_to_string(p) else {
            return false;
        };
        serde_json::from_str::<serde_json::Value>(&raw)
            .ok()
            .and_then(|v| v.get("model_type").and_then(|s| s.as_str()).map(|s| s.to_string()))
            .is_some_and(|mt| mt.starts_with("qwen4"))
    }
}

impl Qwen4TextConfig {
    #[inline]
    pub fn is_linear_attn(&self, layer_idx: usize) -> bool {
        self.layer_types
            .get(layer_idx)
            .is_some_and(|s| s == "linear_attention")
    }

    #[inline]
    pub fn is_ple_layer(&self, layer_idx: usize) -> bool {
        // Note: config `ple_layer_ids: [2]` uses 1-based layer index -> `layers.1.ple`
        self.ple_layer_ids.iter().any(|&id| id == layer_idx + 1)
    }

    #[inline]
    pub fn gdn_qkv_dim(&self) -> usize {
        2 * self.linear_num_key_heads * self.linear_key_head_dim
            + self.linear_num_value_heads * self.linear_value_head_dim
    }

    #[inline]
    pub fn gdn_value_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    #[inline]
    pub fn rope_dim(&self) -> usize {
        ((self.head_dim as f32)
            * self
                .rope_parameters
                .as_ref()
                .map(|r| r.partial_rotary_factor)
                .unwrap_or(self.partial_rotary_factor)) as usize
    }

    #[inline]
    pub fn rope_theta(&self) -> f32 {
        self.rope_parameters
            .as_ref()
            .map(|r| r.rope_theta)
            .unwrap_or(10_000_000.0)
    }
}
