//! Thread-safe pure-Rust native inference engine (`AikoNativeEngine`).
//! Connects `TekkenTokenizer` + CUDA-graphed `NemoChonkModel` + lossless GPU-filtered sampler.

use crate::kernels_ffi::{AikoKernels, AikoSampleFilterOut, CudaDriver};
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

/// Lossless sample from the compact 2,064 B GPU-filtered candidate set (`temperature > 0`).
#[inline]
fn sample_from_filtered(
    f: &AikoSampleFilterOut,
    inv_temp: f32,
    params: &SamplingParams,
    rng: &mut SplitMix64,
    scratch: &mut Vec<(f32, u32)>,
) -> u32 {
    if params.temperature <= 0.0 {
        return f.argmax.max(0) as u32;
    }
    let cnt = (f.count as usize).min(f.ids.len());
    if cnt == 0 {
        return f.argmax.max(0) as u32;
    }
    if cnt == 1 {
        return f.ids[0].max(0) as u32;
    }
    scratch.clear();
    let max_l = f.max_logit;
    let mut sum = 0.0_f32;
    for i in 0..cnt {
        let e = ((f.logits[i] - max_l) * inv_temp).exp();
        sum += e;
        scratch.push((e, f.ids[i].max(0) as u32));
    }
    let need_sort = (params.top_k > 0 && (params.top_k as usize) < scratch.len())
        || (params.top_p > 0.0 && params.top_p < 1.0);
    if need_sort {
        scratch.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        if params.top_k > 0 && (params.top_k as usize) < scratch.len() {
            scratch.truncate(params.top_k as usize);
        }
        if params.top_p > 0.0 && params.top_p < 1.0 {
            let total: f32 = scratch.iter().map(|&(p, _)| p).sum();
            let cutoff = total * params.top_p;
            let mut acc = 0.0_f32;
            let mut keep = 1usize;
            for (idx, &(p, _)) in scratch.iter().enumerate() {
                acc += p;
                keep = idx + 1;
                if acc >= cutoff {
                    break;
                }
            }
            scratch.truncate(keep);
        }
        sum = scratch.iter().map(|&(p, _)| p).sum();
    }
    let u = rng.next_f32() * sum;
    let mut cdf = 0.0_f32;
    for &(p, tid) in scratch.iter() {
        cdf += p;
        if cdf >= u {
            return tid;
        }
    }
    scratch[scratch.len() - 1].1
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
        let mut guard = self
            .model
            .lock()
            .map_err(|_| "model mutex poisoned".to_string())?;
        guard.drv.ensure_current()?;
        guard.reset_sequence_state()?;

        let inv_temp = if params.temperature <= 0.0 {
            1.0
        } else {
            1.0 / params.temperature
        };
        let min_p_cutoff = if params.temperature <= 0.0 {
            // Greedy: only collect the exact max logit (0.0 cutoff => only max_logit passes).
            0.0
        } else if params.min_p > 0.0 {
            params.min_p.max(f32::MIN_POSITIVE).ln()
        } else {
            -24.0
        };

        let mut logits_fallback: Option<Vec<f32>> = None;
        let mut scratch = Vec::with_capacity(256);
        let mut rng = SplitMix64::new(params.seed.unwrap_or(0xA1C0_5EED_1234_5678));
        let mut dec = Utf8TokenDecoder::default();
        let prompt_len = prompt_tokens.len();

        // Prefill
        let mut filtered = guard.forward_filtered(&prompt_tokens, 0, inv_temp, min_p_cutoff)?;
        let mut full_text = String::new();
        let mut generated = 0usize;

        for (step, pos) in (0..params.max_tokens).zip(prompt_len..) {
            let token_id = if let Some(ref f) = filtered {
                sample_from_filtered(f, inv_temp, params, &mut rng, &mut scratch)
            } else {
                let buf = logits_fallback.get_or_insert_with(|| vec![0.0_f32; self.vocab_size]);
                guard.read_full_logits(buf)?;
                sample_logits_f32(buf, params, &mut rng, &mut scratch, 0).token_id
            };

            generated += 1;
            let is_eos = token_id == self.tokenizer.eos_id;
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
            let piece = dec.push_token(&self.tokenizer, token_id, true);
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
            // Decode next token via CUDA graph replay + 2 KiB candidate D2H!
            filtered = guard.forward_filtered(&[token_id], pos, inv_temp, min_p_cutoff)?;
        }
        Ok((full_text, prompt_len, generated))
    }

    pub fn encode_chat(&self, messages: &[ChatMessage]) -> Vec<u32> {
        self.tokenizer
            .format_chat_messages(messages, Some("high"), true)
    }
}
