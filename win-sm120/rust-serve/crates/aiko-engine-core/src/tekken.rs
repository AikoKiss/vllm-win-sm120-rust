//! Native Rust Mistral Tekken v15 byte-level BPE tokenizer, streaming UTF-8
//! decoder, and chat template renderer (zero Python / zero `mistral_common`).

use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use fancy_regex::Regex;
use rustc_hash::FxHashMap;
use serde::Deserialize;
use std::fs;
use std::path::Path;

pub const DEFAULT_BOS_ID: u32 = 1;
pub const DEFAULT_EOS_ID: u32 = 2;
pub const INST_START_ID: u32 = 3;
pub const INST_END_ID: u32 = 4;
pub const SYSTEM_PROMPT_START_ID: u32 = 17;
pub const SYSTEM_PROMPT_END_ID: u32 = 18;
pub const THINK_START_ID: u32 = 34;
pub const THINK_END_ID: u32 = 35;
pub const MODEL_SETTINGS_START_ID: u32 = 36;
pub const MODEL_SETTINGS_END_ID: u32 = 37;

#[derive(Debug, Deserialize)]
struct TekkenFile {
    config: TekkenConfig,
    vocab: Vec<TekkenVocabEntry>,
    #[serde(default)]
    special_tokens: Vec<TekkenSpecialEntry>,
}

#[derive(Debug, Deserialize)]
struct TekkenConfig {
    pattern: String,
    num_vocab_tokens: usize,
    default_num_special_tokens: usize,
}

#[derive(Debug, Deserialize)]
struct TekkenVocabEntry {
    rank: u32,
    token_bytes: String,
}

#[derive(Debug, Deserialize)]
struct TekkenSpecialEntry {
    rank: u32,
    #[serde(default)]
    token_str: String,
}

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

pub struct TekkenTokenizer {
    pattern: Regex,
    /// Maps raw token bytes -> BPE rank (regular token ID = rank + num_special_tokens).
    ranks: FxHashMap<Vec<u8>, u32>,
    /// Maps token ID -> raw bytes (for regular tokens) or UTF-8 string bytes (for specials).
    id_to_bytes: Vec<Vec<u8>>,
    /// Special token strings indexed by ID `< num_special_tokens`.
    special_strs: Vec<String>,
    /// Special token ID -> string lookup.
    pub num_special_tokens: usize,
    pub vocab_size: usize,
    pub bos_id: u32,
    pub eos_id: u32,
}

impl TekkenTokenizer {
    /// Load a Mistral Tekken `tekken.json` tokenizer directly from disk.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let raw = fs::read(path.as_ref())
            .map_err(|e| format!("failed to read tekken.json {:?}: {e}", path.as_ref()))?;
        Self::from_json_bytes(&raw)
    }

    pub fn from_json_bytes(raw: &[u8]) -> Result<Self, String> {
        let tf: TekkenFile =
            serde_json::from_slice(raw).map_err(|e| format!("invalid tekken.json: {e}"))?;
        let pattern = Regex::new(&tf.config.pattern)
            .map_err(|e| format!("invalid tekken regex pattern: {e}"))?;
        let num_special = tf.config.default_num_special_tokens;
        let vocab_size = tf.config.num_vocab_tokens;
        let regular_cap = vocab_size.saturating_sub(num_special);

        let mut ranks: FxHashMap<Vec<u8>, u32> = FxHashMap::with_capacity_and_hasher(
            tf.vocab.len().min(regular_cap),
            Default::default(),
        );
        let mut id_to_bytes = vec![Vec::new(); vocab_size];
        let mut special_strs = vec![String::new(); num_special];

        let mut bos_id = DEFAULT_BOS_ID;
        let mut eos_id = DEFAULT_EOS_ID;
        for s in tf.special_tokens {
            let sid = s.rank as usize;
            if sid < num_special {
                if s.token_str == "<s>" {
                    bos_id = s.rank;
                } else if s.token_str == "</s>" {
                    eos_id = s.rank;
                }
                id_to_bytes[sid] = s.token_str.as_bytes().to_vec();
                special_strs[sid] = s.token_str;
            }
        }

        for entry in tf.vocab {
            if (entry.rank as usize) >= regular_cap {
                continue;
            }
            let bytes = BASE64
                .decode(&entry.token_bytes)
                .map_err(|e| format!("bad base64 token_bytes at rank {}: {e}", entry.rank))?;
            let id = num_special + entry.rank as usize;
            if id < vocab_size {
                id_to_bytes[id] = bytes.clone();
            }
            ranks.insert(bytes, entry.rank);
        }

        Ok(Self {
            pattern,
            ranks,
            id_to_bytes,
            special_strs,
            num_special_tokens: num_special,
            vocab_size,
            bos_id,
            eos_id,
        })
    }

    #[inline]
    pub fn is_special(&self, token_id: u32) -> bool {
        (token_id as usize) < self.num_special_tokens
    }

    /// Encode plain text using exact byte-level BPE matching `mistral_common` Tekkenizer
    /// (special token tags are NOT interpreted in raw `encode`, matching Python parity).
    pub fn encode(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        if add_bos {
            out.push(self.bos_id);
        }
        let offset = self.num_special_tokens as u32;
        for mat in self.pattern.find_iter(text).flatten() {
            let piece = mat.as_str().as_bytes();
            if piece.is_empty() {
                continue;
            }
            if let Some(&r) = self.ranks.get(piece) {
                out.push(r + offset);
            } else {
                self.bpe_encode_piece(piece, offset, &mut out);
            }
        }
        if add_eos {
            out.push(self.eos_id);
        }
        out
    }

    /// Exact tiktoken-style byte-pair merge loop (minimum rank pair merged first).
    fn bpe_encode_piece(&self, piece: &[u8], offset: u32, out: &mut Vec<u32>) {
        if piece.len() == 1 {
            if let Some(&r) = self.ranks.get(piece) {
                out.push(r + offset);
            }
            return;
        }
        // `parts` stores boundaries of current byte segments on the stack for typical pieces.
        let mut parts: smallvec::SmallVec<[usize; 64]> = (0..=piece.len()).collect();
        loop {
            let mut min_rank = u32::MAX;
            let mut min_idx = usize::MAX;
            for i in 0..parts.len().saturating_sub(2) {
                if let Some(&r) = self.ranks.get(&piece[parts[i]..parts[i + 2]]) {
                    if r < min_rank {
                        min_rank = r;
                        min_idx = i;
                    }
                }
            }
            if min_idx == usize::MAX {
                break;
            }
            parts.remove(min_idx + 1);
            if parts.len() <= 2 {
                break;
            }
        }
        for i in 0..parts.len().saturating_sub(1) {
            if let Some(&r) = self.ranks.get(&piece[parts[i]..parts[i + 1]]) {
                out.push(r + offset);
            }
        }
    }

    /// Decode a sequence of token IDs, skipping special tokens (matches `inner.decode`).
    pub fn decode(&self, token_ids: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::with_capacity(token_ids.len() * 4);
        for &tid in token_ids {
            let idx = tid as usize;
            if idx >= self.vocab_size {
                continue;
            }
            if skip_special && idx < self.num_special_tokens {
                continue;
            }
            bytes.extend_from_slice(&self.id_to_bytes[idx]);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Decode a single token to its string piece (special token text or lossy UTF-8 bytes).
    pub fn id_to_piece(&self, token_id: u32) -> String {
        let idx = token_id as usize;
        if idx >= self.vocab_size {
            return String::new();
        }
        if idx < self.num_special_tokens {
            return self.special_strs[idx].clone();
        }
        String::from_utf8_lossy(&self.id_to_bytes[idx]).into_owned()
    }

    /// Format Mistral v15 chat messages matching `MistralTokenizer.encode_chat_completion`.
    pub fn format_chat_messages(
        &self,
        messages: &[ChatMessage],
        reasoning_effort: Option<&str>,
        include_model_settings: bool,
    ) -> Vec<u32> {
        let mut tokens = Vec::with_capacity(128);
        tokens.push(self.bos_id);

        // Collect leading system prompt(s) first (Mistral v15 system-first rule).
        let mut sys_parts: Vec<&str> = Vec::new();
        let mut non_sys: Vec<&ChatMessage> = Vec::new();
        for m in messages {
            if m.role == "system" {
                sys_parts.push(m.content.as_str());
            } else {
                non_sys.push(m);
            }
        }
        if !sys_parts.is_empty() {
            tokens.push(SYSTEM_PROMPT_START_ID);
            let merged = sys_parts.join("\n\n");
            tokens.extend(self.encode(&merged, false, false));
            tokens.push(SYSTEM_PROMPT_END_ID);
        }

        if include_model_settings {
            let effort = reasoning_effort.unwrap_or("high");
            let settings_json = format!(r#"{{"reasoning_effort": "{effort}"}}"#);
            tokens.push(MODEL_SETTINGS_START_ID);
            tokens.extend(self.encode(&settings_json, false, false));
            tokens.push(MODEL_SETTINGS_END_ID);
        }

        for m in non_sys {
            match m.role.as_str() {
                "user" => {
                    tokens.push(INST_START_ID);
                    tokens.extend(self.encode(&m.content, false, false));
                    tokens.push(INST_END_ID);
                }
                "assistant" => {
                    tokens.extend(self.encode(&m.content, false, false));
                    tokens.push(self.eos_id);
                }
                _ => {
                    tokens.push(INST_START_ID);
                    tokens.extend(self.encode(&m.content, false, false));
                    tokens.push(INST_END_ID);
                }
            }
        }
        tokens
    }
}

/// Incremental UTF-8 decoder for token-by-token SSE streaming (never emits U+FFFD
/// mid-character for split emoji/CJK byte tokens).
#[derive(Default)]
pub struct Utf8TokenDecoder {
    pending: Vec<u8>,
}

impl Utf8TokenDecoder {
    pub fn push_token(
        &mut self,
        tok: &TekkenTokenizer,
        token_id: u32,
        skip_special: bool,
    ) -> String {
        let idx = token_id as usize;
        if idx >= tok.vocab_size || (skip_special && idx < tok.num_special_tokens) {
            return String::new();
        }
        self.pending.extend_from_slice(&tok.id_to_bytes[idx]);
        self.drain_valid()
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }

    fn drain_valid(&mut self) -> String {
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let out = s.to_owned();
                self.pending.clear();
                out
            }
            Err(e) => {
                let valid_up_to = e.valid_up_to();
                let out = std::str::from_utf8(&self.pending[..valid_up_to])
                    .unwrap_or("")
                    .to_owned();
                if e.error_len().is_some() {
                    // Truly invalid byte sequence; emit replacement and skip bad bytes.
                    let skip = valid_up_to + e.error_len().unwrap_or(1);
                    self.pending.drain(..skip);
                    return format!("{out}\u{FFFD}");
                }
                self.pending.drain(..valid_up_to);
                out
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Deserialize)]
    struct RefFile {
        bos_id: u32,
        eos_id: u32,
        text_cases: Vec<RefTextCase>,
        chat_cases: Vec<RefChatCase>,
    }

    #[derive(Deserialize)]
    struct RefTextCase {
        text: String,
        ids_no_bos: Vec<u32>,
        ids_bos: Vec<u32>,
        decoded: String,
    }

    #[derive(Deserialize)]
    struct RefChatCase {
        messages: Vec<RefMsg>,
        tokens: Vec<u32>,
    }

    #[derive(Deserialize)]
    struct RefMsg {
        role: String,
        content: String,
    }

    #[test]
    fn test_tekken_differential_matches_mistral_common() {
        let model_path = r"D:\Serving\Mistral 5 Nano\NemoChonk-Nano-95B-A7B-Preview\tekken.json";
        let ref_path = r"C:\Users\lenha\.gemini\antigravity\brain\b8015d7c-5bb9-4b6b-8f97-6a5eb7ae2595\scratch\tekken_ref.json";
        if !Path::new(model_path).exists() || !Path::new(ref_path).exists() {
            return;
        }
        let tok = TekkenTokenizer::from_file(model_path).expect("load tekken.json");
        let rf: RefFile =
            serde_json::from_slice(&fs::read(ref_path).expect("read ref")).expect("parse ref");
        assert_eq!(tok.bos_id, rf.bos_id);
        assert_eq!(tok.eos_id, rf.eos_id);

        for (i, c) in rf.text_cases.iter().enumerate() {
            let got_no_bos = tok.encode(&c.text, false, false);
            assert_eq!(
                got_no_bos, c.ids_no_bos,
                "text case {i} no_bos mismatch: {:?}",
                c.text
            );
            let got_bos = tok.encode(&c.text, true, false);
            assert_eq!(
                got_bos, c.ids_bos,
                "text case {i} bos mismatch: {:?}",
                c.text
            );
            let got_dec = tok.decode(&got_no_bos, true);
            assert_eq!(got_dec, c.decoded, "text case {i} decode mismatch");

            // Also verify streaming UTF-8 decoder produces identical string
            let mut dec = Utf8TokenDecoder::default();
            let mut streamed = String::new();
            for &id in &got_no_bos {
                streamed.push_str(&dec.push_token(&tok, id, true));
            }
            streamed.push_str(&dec.flush());
            assert_eq!(streamed, c.decoded, "text case {i} stream decode mismatch");
        }

        for (i, cc) in rf.chat_cases.iter().enumerate() {
            let msgs: Vec<ChatMessage> = cc
                .messages
                .iter()
                .map(|m| ChatMessage {
                    role: m.role.clone(),
                    content: m.content.clone(),
                })
                .collect();
            let got = tok.format_chat_messages(&msgs, Some("high"), true);
            assert_eq!(got, cc.tokens, "chat case {i} mismatch");
        }
    }
}
