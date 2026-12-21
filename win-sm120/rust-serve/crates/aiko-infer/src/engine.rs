//! Thread-safe pure-Rust native inference engine (`AikoNativeEngine`).
//! Connects `TekkenTokenizer` + `NemoChonkModel` + lossless `sampler`.

use crate::kernels_ffi::{AikoKernels, CudaDriver};
use crate::loader::load_model_weights;
use crate::model::NemoChonkModel;
use aiko_engine_core::sampler::{sample_logits_f32, SamplingParams, SplitMix64};
use aiko_engine_core::tekken::{ChatMessage, TekkenTokenizer, Utf8TokenDecoder};
use std::path::Path;
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone)]
pub struct GenerationChunk {
    pub text: String,
    pub finish_reason: Option<String>,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
}

pub struct AikoNativeEngine {
    pub tokenizer: Arc<TekkenTokenizer>,
    pub model_name: String,
    pub vocab_size: usize,
    model: Mutex<NemoChonkModel>,
}

impl AikoNativeEngine {
    pub fn load(
        model_dir: &Path,
        kernels_dll: &Path,
        device_id: i32,
        max_seq_len: usize,
        max_t: usize,
    ) -> Result<Arc<Self>, String> {
        let tokenizer = Arc::new(TekkenTokenizer::from_file(model_dir.join("tekken.json"))?);
        let drv = Arc::new(CudaDriver::load(device_id)?);
        let k = Arc::new(AikoKernels::load(kernels_dll, device_id)?);
        let stream = drv.create_stream()?;
        let (weights, _specs) =
            load_model_weights(model_dir, Arc::clone(&drv), Arc::clone(&k), stream)?;
        let vocab_size = weights.cfg.vocab_size;
        let model = NemoChonkModel::new(drv, k, stream, weights, max_seq_len, max_t)?;
        let model_name = model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("NemoChonk-Nano-95B-A7B-Preview")
            .to_string();
        Ok(Arc::new(Self {
            tokenizer,
            model_name,
            vocab_size,
            model: Mutex::new(model),
        }))
    }

    pub fn generate_text(
        &self,
        prompt_tokens: Vec<u32>,
        params: &SamplingParams,
        mut on_chunk: impl FnMut(GenerationChunk) -> bool,
    ) -> Result<(String, usize, usize), String> {
        let guard = self
            .model
            .lock()
            .map_err(|_| "model mutex poisoned".to_string())?;
        guard.drv.ensure_current()?;
        guard.reset_sequence_state()?;

        let mut logits = vec![0.0_f32; self.vocab_size];
        let mut scratch = Vec::with_capacity(1024);
        let mut rng = SplitMix64::new(params.seed.unwrap_or(0xA1C0_5EED_1234_5678));
        let mut dec = Utf8TokenDecoder::default();
        let prompt_len = prompt_tokens.len();

        // Prefill
        guard.forward_last_logits(&prompt_tokens, 0, &mut logits)?;
        let mut full_text = String::new();
        let mut generated = 0usize;

        for (step, pos) in (0..params.max_tokens).zip(prompt_len..) {
            let out = sample_logits_f32(&logits, params, &mut rng, &mut scratch, 0);
            generated += 1;
            let is_eos = out.token_id == self.tokenizer.eos_id;
            if is_eos {
                let tail = dec.flush();
                full_text.push_str(&tail);
                let _ = on_chunk(GenerationChunk {
                    text: tail,
                    finish_reason: Some("stop".into()),
                    prompt_tokens: prompt_len,
                    completion_tokens: generated,
                });
                break;
            }
            let piece = dec.push_token(&self.tokenizer, out.token_id, true);
            full_text.push_str(&piece);
            let is_last = step + 1 == params.max_tokens;
            let keep = on_chunk(GenerationChunk {
                text: piece,
                finish_reason: if is_last { Some("length".into()) } else { None },
                prompt_tokens: prompt_len,
                completion_tokens: generated,
            });
            if !keep || is_last {
                break;
            }
            // Decode next token
            guard.forward_last_logits(&[out.token_id], pos, &mut logits)?;
        }
        Ok((full_text, prompt_len, generated))
    }

    pub fn encode_chat(&self, messages: &[ChatMessage]) -> Vec<u32> {
        self.tokenizer
            .format_chat_messages(messages, Some("high"), true)
    }
}
