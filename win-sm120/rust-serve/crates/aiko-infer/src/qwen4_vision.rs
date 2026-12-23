//! Qwen4-35B-A3B 27-layer ViT vision encoder configuration & placeholder handle.
//!
//! Full image encoding for Qwen4 checkpoints can be loaded here when vision tensors
//! are present; text-only inference runs cleanly when vision weights are absent.

use crate::qwen4_config::Qwen4VisionConfig;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Qwen4VisionMeta {
    pub cfg: Qwen4VisionConfig,
    pub available: bool,
}

impl Qwen4VisionMeta {
    pub fn inspect(model_dir: &Path, cfg: Option<&Qwen4VisionConfig>) -> Option<Self> {
        let vc = cfg?.clone();
        let available = model_dir.join("model.safetensors.index.json").is_file()
            && std::fs::read_to_string(model_dir.join("model.safetensors.index.json"))
                .ok()
                .is_some_and(|s| s.contains("model.visual."));
        Some(Self { cfg: vc, available })
    }
}
