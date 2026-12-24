//! Unified backend dispatch types for pure-Rust `AikoNativeEngine`.
//!
//! Supports both:
//! - `NativeModelArch::NemoChonk` (`TekkenTokenizer` + `MistralOutputParser` + `NemoChonkModel`)
//! - `NativeModelArch::Qwen4Moe` (`Qwen4Tokenizer` + `Qwen4OutputParser` + `Qwen4Model`)

use crate::ple::PleMode;
use aiko_engine_core::qwen4_tokenizer::{
    Qwen4OutputParser, Qwen4Tokenizer, QWEN4_ENDOFTEXT_ID, QWEN4_IM_END_ID, QWEN4_IM_START_ID,
};
use aiko_engine_core::tekken::{
    ChatMessage, MistralOutputParser, MistralParsedEvent, TekkenTokenizer,
};
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeModelArch {
    NemoChonk,
    Qwen4Moe,
}

impl NativeModelArch {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NemoChonk => "nemochonk",
            Self::Qwen4Moe => "qwen4_moe",
        }
    }
}

#[derive(Debug, Clone)]
pub struct EngineLoadOpts {
    pub disable_mtp: bool,
    pub dflash_dir: Option<PathBuf>,
    pub ple_mode: PleMode,
    pub ple_slab_dir: Option<PathBuf>,
    pub lora_dir: Option<PathBuf>,
}

impl Default for EngineLoadOpts {
    fn default() -> Self {
        Self {
            disable_mtp: false,
            dflash_dir: None,
            ple_mode: PleMode::Auto,
            ple_slab_dir: None,
            lora_dir: None,
        }
    }
}

pub enum NativeTokenizer {
    Tekken(Arc<TekkenTokenizer>),
    Qwen4(Arc<Qwen4Tokenizer>),
}

impl NativeTokenizer {
    #[inline]
    pub fn is_qwen4(&self) -> bool {
        matches!(self, Self::Qwen4(_))
    }

    #[inline]
    pub fn is_tekken(&self) -> bool {
        matches!(self, Self::Tekken(_))
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        match self {
            Self::Tekken(t) => t.vocab_size,
            Self::Qwen4(t) => t.vocab_size,
        }
    }

    #[inline]
    pub fn eos_id(&self) -> u32 {
        match self {
            Self::Tekken(t) => t.eos_id,
            Self::Qwen4(_) => QWEN4_IM_END_ID,
        }
    }

    #[inline]
    pub fn is_eos(&self, tid: u32) -> bool {
        match self {
            Self::Tekken(t) => tid == t.eos_id,
            Self::Qwen4(_) => tid == QWEN4_IM_END_ID || tid == QWEN4_ENDOFTEXT_ID,
        }
    }

    #[inline]
    pub fn default_stop_ids(&self) -> Vec<u32> {
        match self {
            Self::Tekken(t) => vec![t.eos_id],
            Self::Qwen4(_) => vec![QWEN4_IM_END_ID, QWEN4_ENDOFTEXT_ID],
        }
    }

    #[inline]
    pub fn is_special(&self, token_id: u32) -> bool {
        match self {
            Self::Tekken(t) => t.is_special(token_id),
            Self::Qwen4(t) => t.is_special(token_id),
        }
    }

    #[inline]
    pub fn encode(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<u32> {
        match self {
            Self::Tekken(t) => t.encode(text, add_bos, add_eos),
            Self::Qwen4(t) => {
                let mut ids = t.encode(text, false);
                if add_eos {
                    ids.push(QWEN4_IM_END_ID);
                }
                let _ = add_bos;
                ids
            }
        }
    }

    #[inline]
    pub fn encode_cached(&self, text: &str) -> Arc<Vec<u32>> {
        match self {
            Self::Tekken(t) => t.encode_cached(text),
            Self::Qwen4(t) => t.encode_cached(text),
        }
    }

    #[inline]
    pub fn decode(&self, token_ids: &[u32], skip_special: bool) -> String {
        match self {
            Self::Tekken(t) => t.decode(token_ids, skip_special),
            Self::Qwen4(t) => t.decode(token_ids, skip_special),
        }
    }

    #[inline]
    pub fn id_to_piece(&self, token_id: u32) -> String {
        match self {
            Self::Tekken(t) => t.id_to_piece(token_id),
            Self::Qwen4(t) => String::from_utf8_lossy(t.token_bytes(token_id)).into_owned(),
        }
    }

    pub fn format_chat_messages_with_tools(
        &self,
        messages: &[ChatMessage],
        tools_json: Option<&str>,
        reasoning_effort: Option<&str>,
        include_model_settings: bool,
    ) -> Vec<u32> {
        match self {
            Self::Tekken(t) => t.format_chat_messages_with_tools(
                messages,
                tools_json,
                reasoning_effort,
                include_model_settings,
            ),
            Self::Qwen4(t) => {
                let enable_thinking = if !include_model_settings {
                    Some(false)
                } else {
                    match reasoning_effort {
                        Some("off") | Some("none") => Some(false),
                        _ => Some(true),
                    }
                };
                t.format_chat_messages_with_tools(
                    messages,
                    tools_json,
                    reasoning_effort,
                    enable_thinking,
                    true,
                )
            }
        }
    }

    #[inline]
    pub fn new_output_parser(&self) -> NativeOutputParser {
        self.new_output_parser_with_thinking(true)
    }

    #[inline]
    pub fn new_output_parser_with_thinking(&self, thinking_enabled: bool) -> NativeOutputParser {
        match self {
            Self::Tekken(_) => NativeOutputParser::Mistral(MistralOutputParser::new()),
            Self::Qwen4(_) => NativeOutputParser::Qwen4(Qwen4OutputParser::new(thinking_enabled)),
        }
    }

    #[inline]
    pub fn inst_start_id(&self) -> u32 {
        match self {
            Self::Tekken(_) => aiko_engine_core::tekken::INST_START_ID,
            Self::Qwen4(_) => QWEN4_IM_START_ID,
        }
    }
}

pub enum NativeOutputParser {
    Mistral(MistralOutputParser),
    Qwen4(Qwen4OutputParser),
}

impl NativeOutputParser {
    #[inline]
    pub fn push_token(
        &mut self,
        tok: &NativeTokenizer,
        tid: u32,
        out: &mut Vec<MistralParsedEvent>,
    ) {
        match (self, tok) {
            (Self::Mistral(p), NativeTokenizer::Tekken(t)) => p.push_token(t, tid, out),
            (Self::Qwen4(p), NativeTokenizer::Qwen4(t)) => p.push_token(t, tid, out),
            _ => {}
        }
    }

    #[inline]
    pub fn finish(&mut self, out: &mut Vec<MistralParsedEvent>) {
        match self {
            Self::Mistral(p) => p.finish(out),
            Self::Qwen4(p) => p.finish(out),
        }
    }

    #[inline]
    pub fn has_tool_calls(&self) -> bool {
        match self {
            Self::Mistral(p) => p.has_tool_calls(),
            Self::Qwen4(p) => p.has_tool_calls(),
        }
    }

    #[inline]
    pub fn has_incomplete_tool_args(&self) -> bool {
        match self {
            Self::Mistral(p) => p.has_incomplete_tool_args(),
            Self::Qwen4(p) => p.has_incomplete_tool_args(),
        }
    }
}
