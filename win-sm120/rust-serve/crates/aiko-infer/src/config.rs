//! Parses NemoChonk / Mistral Large 5 `params.json` and maps the sparse
//! `consolidated.safetensors.index.json` layer IDs into ordered blocks.

use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    pub dim: usize,
    pub n_layers: usize,
    pub head_dim: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub norm_eps: f32,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub squared_relu_tanh_clamp_scale: f32,
    pub dsa: DsaConfig,
    pub moe: MoeConfig,
    pub gdp: GdpConfig,
    pub residual: ResidualConfig,
    #[serde(default)]
    pub mtp: Option<MtpConfig>,
    #[serde(default)]
    pub hybrid_layer_pattern: Option<String>,
    #[serde(default)]
    pub vision_encoder: Option<VisionEncoderConfig>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct VisionEncoderConfig {
    pub image_token_id: u32,
    pub image_break_token_id: u32,
    pub image_end_token_id: u32,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub mm_projector_id: String,
    #[serde(default = "default_spatial_merge")]
    pub spatial_merge_size: usize,
    pub hidden_size: usize,
    #[serde(default = "default_num_channels")]
    pub num_channels: usize,
    pub image_size: usize,
    #[serde(default)]
    pub max_image_size: Option<usize>,
    pub patch_size: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default)]
    pub add_pre_mm_projector_layer_norm: bool,
    #[serde(default)]
    pub adapter_bias: bool,
    #[serde(default)]
    pub projector_gelu_tanh_approximate: bool,
}

fn default_spatial_merge() -> usize {
    1
}
fn default_num_channels() -> usize {
    3
}
fn default_rope_theta() -> f32 {
    10000.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct MtpConfig {
    pub n_layers: usize,
    pub depth: usize,
    pub norm_strategy: String,
    pub is_moe: bool,
    pub shortcut_moe: bool,
    pub dsa: DsaConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DsaConfig {
    pub topk: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub norm_eps: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MoeConfig {
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub routed_scale: f32,
    pub expert_hidden_dim: usize,
    pub num_shared_experts: usize,
    pub expert_latent_dim: usize,
    pub router_bias_space: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GdpConfig {
    pub n_qk_heads: usize,
    pub n_v_heads: usize,
    pub qk_head_dim: usize,
    pub v_head_dim: usize,
    pub conv_kernel_size: usize,
    pub num_householder: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ResidualConfig {
    pub wide_residual: WideResidualConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WideResidualConfig {
    pub num_residuals: usize,
    pub retention: RetentionConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RetentionConfig {
    pub max_forget: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixerKind {
    None,
    Gdp,
    Dsa,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnKind {
    None,
    Dense,
    Moe,
}

#[derive(Debug, Clone)]
pub struct BlockSpec {
    /// Checkpoint tensor prefix index (e.g., `layers.5.*`).
    pub ckpt_id: usize,
    /// Logical decoder block index (`0..39` matching Python `model.layers.{idx}`).
    pub logical_block_idx: usize,
    pub mixer: MixerKind,
    pub ffn: FfnKind,
    pub gdp_idx: Option<usize>,
    pub dsa_idx: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct CheckpointIndex {
    pub weight_map: BTreeMap<String, String>,
}

impl ModelConfig {
    pub fn from_model_dir(
        model_dir: &Path,
    ) -> Result<(Self, CheckpointIndex, Vec<BlockSpec>), String> {
        let params_raw = fs::read_to_string(model_dir.join("params.json"))
            .map_err(|e| format!("failed to read params.json: {e}"))?;
        let cfg: Self =
            serde_json::from_str(&params_raw).map_err(|e| format!("invalid params.json: {e}"))?;

        let idx_raw = fs::read_to_string(model_dir.join("consolidated.safetensors.index.json"))
            .map_err(|e| format!("failed to read safetensors index: {e}"))?;
        let idx_val: serde_json::Value =
            serde_json::from_str(&idx_raw).map_err(|e| format!("invalid index json: {e}"))?;
        let wm_obj = idx_val
            .get("weight_map")
            .and_then(|v| v.as_object())
            .ok_or_else(|| "missing weight_map in index json".to_string())?;
        let mut weight_map = BTreeMap::new();
        for (k, v) in wm_obj {
            if let Some(s) = v.as_str() {
                weight_map.insert(k.clone(), s.to_string());
            }
        }
        let ckpt_idx = CheckpointIndex { weight_map };

        // Discover ordered sparse layer IDs from the actual checkpoint manifest.
        let mut layer_ids = std::collections::BTreeSet::new();
        for k in ckpt_idx.weight_map.keys() {
            if let Some(rest) = k.strip_prefix("layers.") {
                if let Some((num_s, _)) = rest.split_once('.') {
                    if let Ok(lid) = num_s.parse::<usize>() {
                        layer_ids.insert(lid);
                    }
                }
            }
        }

        let sub_to_blk: Vec<usize> = if let Some(ref pat) = cfg.hybrid_layer_pattern {
            let mut out = Vec::with_capacity(pat.len());
            let mut b: i32 = -1;
            for ch in pat.chars() {
                if ch == 'M' || ch == '*' {
                    b += 1;
                }
                out.push(b.max(0) as usize);
            }
            out
        } else {
            Vec::new()
        };

        let mut blocks = Vec::with_capacity(layer_ids.len());
        let mut next_gdp = 0usize;
        let mut next_dsa = 0usize;
        let mut fallback_blk = 0usize;
        for lid in layer_ids {
            let has_dsa = ckpt_idx
                .weight_map
                .contains_key(&format!("layers.{lid}.attention.indexer.wk.weight"));
            let has_gdp = ckpt_idx
                .weight_map
                .contains_key(&format!("layers.{lid}.attention.decay.A_log"));
            let has_moe = ckpt_idx
                .weight_map
                .contains_key(&format!("layers.{lid}.gate.weight"));
            let has_dense = ckpt_idx
                .weight_map
                .contains_key(&format!("layers.{lid}.ffn.ffn.w1.weight"));
            let mixer = if has_dsa {
                MixerKind::Dsa
            } else if has_gdp {
                MixerKind::Gdp
            } else {
                MixerKind::None
            };
            let ffn = if has_moe {
                FfnKind::Moe
            } else if has_dense {
                FfnKind::Dense
            } else {
                FfnKind::None
            };
            let logical_block_idx = sub_to_blk.get(lid).copied().unwrap_or_else(|| {
                let cur = fallback_blk;
                fallback_blk += 1;
                cur
            });
            let gdp_idx = if mixer == MixerKind::Gdp {
                let i = next_gdp;
                next_gdp += 1;
                Some(i)
            } else {
                None
            };
            let dsa_idx = if mixer == MixerKind::Dsa {
                let i = next_dsa;
                next_dsa += 1;
                Some(i)
            } else {
                None
            };
            blocks.push(BlockSpec {
                ckpt_id: lid,
                logical_block_idx,
                mixer,
                ffn,
                gdp_idx,
                dsa_idx,
            });
        }

        Ok((cfg, ckpt_idx, blocks))
    }

    pub fn gdp_q_dim(&self) -> usize {
        self.gdp.n_qk_heads * self.gdp.qk_head_dim
    }

    pub fn gdp_k_dim(&self) -> usize {
        self.gdp.n_qk_heads * self.gdp.num_householder * self.gdp.qk_head_dim
    }

    pub fn gdp_v_dim(&self) -> usize {
        self.gdp.n_v_heads * self.gdp.num_householder * self.gdp.v_head_dim
    }

    pub fn gdp_qkv_dim(&self) -> usize {
        self.gdp_q_dim() + self.gdp_k_dim() + self.gdp_v_dim()
    }
}
