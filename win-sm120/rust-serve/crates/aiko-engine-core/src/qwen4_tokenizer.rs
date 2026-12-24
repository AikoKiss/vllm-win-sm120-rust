//! Pure-Rust Qwen4 tiktoken BPE tokenizer, ChatML anti-injection renderer,
//! and strict `<think>` / `<tool_call><function=...><parameter=...>` output parser.
//!
//! Zero Python dependencies; exact parity with:
//! - `tokenization_qwen4.py` (`tiktoken.model` + `tokenizer_config.json`, vocab 248,320)
//! - `encoding_qwen4.py` / `chat_template.jinja` (`allow_special=false` on message bodies)
//! - `qwen4_parser_win.py` (no bare `<function=` outside `<tool_call>`, no spaces around specials)

use crate::tekken::{ChatContentPart, ChatMessage, MistralParsedEvent};
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use fancy_regex::Regex;
use rustc_hash::FxHashMap;
use serde::Deserialize;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};
use xxhash_rust::xxh3::xxh3_128;

pub const QWEN4_VOCAB_SIZE: usize = 248_320;
pub const QWEN4_BASE_VOCAB: usize = 248_044;
pub const QWEN4_ENDOFTEXT_ID: u32 = 248_044;
pub const QWEN4_IM_START_ID: u32 = 248_045;
pub const QWEN4_IM_END_ID: u32 = 248_046;
pub const QWEN4_VISION_START_ID: u32 = 248_053;
pub const QWEN4_VISION_END_ID: u32 = 248_054;
pub const QWEN4_VISION_PAD_ID: u32 = 248_055;
pub const QWEN4_IMAGE_PAD_ID: u32 = 248_056;
pub const QWEN4_VIDEO_PAD_ID: u32 = 248_057;
pub const QWEN4_TOOL_CALL_START_ID: u32 = 248_058;
pub const QWEN4_TOOL_CALL_END_ID: u32 = 248_059;
pub const QWEN4_THINK_START_ID: u32 = 248_068;
pub const QWEN4_THINK_END_ID: u32 = 248_069;
pub const QWEN4_MASK_ID: u32 = 248_077;

pub const QWEN4_PRETOKENIZE_REGEX: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

const SEG_CACHE_MAX_ENTRIES: usize = 512;
const SEG_CACHE_MAX_BYTES: usize = 131_072;

static QWEN4_CALL_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Deserialize)]
struct AddedTokenEntry {
    #[serde(default)]
    content: String,
}

#[derive(Debug, Deserialize)]
struct Qwen4TokenizerConfig {
    #[serde(default)]
    added_tokens_decoder: FxHashMap<String, AddedTokenEntry>,
    #[serde(default)]
    pretokenize_regex: Option<String>,
}

struct SegEntry {
    text: String,
    tokens: Arc<Vec<u32>>,
    tick: u64,
}

#[derive(Default)]
struct SegLru {
    clock: u64,
    map: FxHashMap<u128, SegEntry>,
}

impl SegLru {
    fn insert(&mut self, h: u128, text: &str, tokens: Arc<Vec<u32>>) {
        if self.map.len() >= SEG_CACHE_MAX_ENTRIES && !self.map.contains_key(&h) {
            if let Some(victim) = self.map.iter().min_by_key(|(_, e)| e.tick).map(|(&k, _)| k) {
                self.map.remove(&victim);
            }
        }
        self.clock = self.clock.wrapping_add(1);
        self.map.insert(
            h,
            SegEntry {
                text: text.to_owned(),
                tokens,
                tick: self.clock,
            },
        );
    }
}

pub struct Qwen4Tokenizer {
    pattern: Regex,
    ranks: FxHashMap<Vec<u8>, u32>,
    id_to_bytes: Vec<Vec<u8>>,
    special_by_str: FxHashMap<String, u32>,
    special_regex: Option<Regex>,
    pub num_base_tokens: usize,
    pub vocab_size: usize,
    pub eos_id: u32,
    pub pad_id: u32,
    seg_cache: RwLock<SegLru>,
}

impl Qwen4Tokenizer {
    /// Load a Qwen4 tokenizer from a model directory containing `tiktoken.model`
    /// and `tokenizer_config.json`.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, String> {
        let d = dir.as_ref();
        let model_path = d.join("tiktoken.model");
        let cfg_path = d.join("tokenizer_config.json");
        let model_txt = fs::read_to_string(&model_path)
            .map_err(|e| format!("failed to read {:?}: {e}", model_path))?;
        let cfg_bytes = fs::read(&cfg_path)
            .map_err(|e| format!("failed to read {:?}: {e}", cfg_path))?;
        Self::from_parts(&model_txt, &cfg_bytes)
    }

    pub fn from_parts(tiktoken_text: &str, tokenizer_config_json: &[u8]) -> Result<Self, String> {
        let cfg: Qwen4TokenizerConfig = serde_json::from_slice(tokenizer_config_json)
            .map_err(|e| format!("invalid Qwen4 tokenizer_config.json: {e}"))?;
        let pat = cfg
            .pretokenize_regex
            .as_deref()
            .unwrap_or(QWEN4_PRETOKENIZE_REGEX);
        let pattern =
            Regex::new(pat).map_err(|e| format!("invalid Qwen4 pretokenize regex: {e}"))?;

        let mut ranks: FxHashMap<Vec<u8>, u32> =
            FxHashMap::with_capacity_and_hasher(QWEN4_BASE_VOCAB, Default::default());
        let mut id_to_bytes = vec![Vec::new(); QWEN4_VOCAB_SIZE];
        let mut num_base = 0usize;

        for line in tiktoken_text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut it = trimmed.split_ascii_whitespace();
            let (Some(b64), Some(rank_s)) = (it.next(), it.next()) else {
                continue;
            };
            let rank: u32 = rank_s
                .parse()
                .map_err(|e| format!("invalid tiktoken rank '{rank_s}': {e}"))?;
            let bytes = BASE64
                .decode(b64)
                .map_err(|e| format!("invalid tiktoken base64 at rank {rank}: {e}"))?;
            if (rank as usize) < QWEN4_VOCAB_SIZE {
                id_to_bytes[rank as usize] = bytes.clone();
            }
            ranks.insert(bytes, rank);
            num_base += 1;
        }

        let mut special_by_str: FxHashMap<String, u32> = FxHashMap::default();
        let mut known_specials: FxHashMap<u32, String> = FxHashMap::default();
        for (id_s, entry) in cfg.added_tokens_decoder {
            if let Ok(id) = id_s.parse::<u32>() {
                if !entry.content.is_empty() {
                    known_specials.insert(id, entry.content);
                }
            }
        }
        let mut special_keys: Vec<String> = Vec::new();
        for tid in (num_base as u32)..(QWEN4_VOCAB_SIZE as u32) {
            let s = known_specials
                .remove(&tid)
                .unwrap_or_else(|| format!("<|reserved_token_{tid}|>"));
            id_to_bytes[tid as usize] = s.as_bytes().to_vec();
            special_keys.push(s.clone());
            special_by_str.insert(s, tid);
        }
        // Build alternation regex sorted longest-first for exact `allow_special=true` matching.
        special_keys.sort_by_key(|s| std::cmp::Reverse(s.len()));
        let escaped: Vec<String> = special_keys
            .iter()
            .filter(|s| !s.starts_with("<|reserved_token_"))
            .map(|s| fancy_regex::escape(s).into_owned())
            .collect();
        let special_regex = if escaped.is_empty() {
            None
        } else {
            Regex::new(&escaped.join("|")).ok()
        };

        let eos_id = special_by_str
            .get("<|im_end|>")
            .copied()
            .unwrap_or(QWEN4_IM_END_ID);
        let pad_id = special_by_str
            .get("<|endoftext|>")
            .copied()
            .unwrap_or(QWEN4_ENDOFTEXT_ID);

        Ok(Self {
            pattern,
            ranks,
            id_to_bytes,
            special_by_str,
            special_regex,
            num_base_tokens: num_base,
            vocab_size: QWEN4_VOCAB_SIZE,
            eos_id,
            pad_id,
            seg_cache: RwLock::new(SegLru::default()),
        })
    }

    #[inline]
    pub fn is_special(&self, token_id: u32) -> bool {
        (token_id as usize) >= self.num_base_tokens
    }

    pub fn encode(&self, text: &str, allow_special: bool) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        if allow_special {
            if let Some(ref srx) = self.special_regex {
                let mut pos = 0usize;
                for m in srx.find_iter(text).flatten() {
                    if m.start() > pos {
                        self.encode_plain(&text[pos..m.start()], &mut out);
                    }
                    if let Some(&sid) = self.special_by_str.get(m.as_str()) {
                        out.push(sid);
                    }
                    pos = m.end();
                }
                if pos < text.len() {
                    self.encode_plain(&text[pos..], &mut out);
                }
                return out;
            }
        }
        self.encode_plain(text, &mut out);
        out
    }

    /// Bit-exact LRU-cached encoding for message bodies & tool schemas (`allow_special=false`).
    pub fn encode_cached(&self, text: &str) -> Arc<Vec<u32>> {
        if text.is_empty() {
            return Arc::new(Vec::new());
        }
        if text.len() > SEG_CACHE_MAX_BYTES {
            return Arc::new(self.encode(text, false));
        }
        let h = xxh3_128(text.as_bytes());
        if let Ok(g) = self.seg_cache.read() {
            if let Some(e) = g.map.get(&h) {
                if e.text == text {
                    return Arc::clone(&e.tokens);
                }
            }
        }
        let toks = Arc::new(self.encode(text, false));
        if let Ok(mut g) = self.seg_cache.write() {
            if g.map.get(&h).is_none_or(|e| e.text != text) {
                g.insert(h, text, Arc::clone(&toks));
            }
        }
        toks
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        for mat in self.pattern.find_iter(text).flatten() {
            let piece = mat.as_str().as_bytes();
            if piece.is_empty() {
                continue;
            }
            if let Some(&r) = self.ranks.get(piece) {
                out.push(r);
            } else {
                self.bpe_encode_piece(piece, out);
            }
        }
    }

    fn bpe_encode_piece(&self, piece: &[u8], out: &mut Vec<u32>) {
        let len = piece.len();
        if len == 0 {
            return;
        }
        if len == 1 {
            if let Some(&r) = self.ranks.get(piece) {
                out.push(r);
            }
            return;
        }
        let mut parts: smallvec::SmallVec<[usize; 64]> = (0..=len).collect();
        let mut pair_ranks: smallvec::SmallVec<[u32; 64]> = smallvec::SmallVec::with_capacity(len);
        for i in 0..len - 1 {
            pair_ranks.push(self.ranks.get(&piece[i..i + 2]).copied().unwrap_or(u32::MAX));
        }
        while !pair_ranks.is_empty() {
            let mut min_rank = u32::MAX;
            let mut min_idx = usize::MAX;
            for (i, &r) in pair_ranks.iter().enumerate() {
                if r < min_rank {
                    min_rank = r;
                    min_idx = i;
                }
            }
            if min_idx == usize::MAX {
                break;
            }
            parts.remove(min_idx + 1);
            pair_ranks.remove(min_idx);
            if min_idx > 0 && min_idx - 1 < pair_ranks.len() {
                pair_ranks[min_idx - 1] = self
                    .ranks
                    .get(&piece[parts[min_idx - 1]..parts[min_idx + 1]])
                    .copied()
                    .unwrap_or(u32::MAX);
            }
            if min_idx < pair_ranks.len() {
                pair_ranks[min_idx] = self
                    .ranks
                    .get(&piece[parts[min_idx]..parts[min_idx + 2]])
                    .copied()
                    .unwrap_or(u32::MAX);
            }
        }
        for i in 0..parts.len().saturating_sub(1) {
            if let Some(&r) = self.ranks.get(&piece[parts[i]..parts[i + 1]]) {
                out.push(r);
            }
        }
    }

    pub fn token_bytes(&self, token_id: u32) -> &[u8] {
        let idx = token_id as usize;
        if idx < self.vocab_size {
            &self.id_to_bytes[idx]
        } else {
            &[]
        }
    }

    pub fn decode(&self, token_ids: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::with_capacity(token_ids.len() * 4);
        for &tid in token_ids {
            let idx = tid as usize;
            if idx >= self.vocab_size {
                continue;
            }
            if skip_special && idx >= self.num_base_tokens {
                continue;
            }
            bytes.extend_from_slice(&self.id_to_bytes[idx]);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Render OpenAI messages + optional tools using exact Qwen4 ChatML anti-injection semantics
    /// (matching `chat_template.jinja` & `encoding_qwen4.py`).
    pub fn format_chat_messages_with_tools(
        &self,
        messages: &[ChatMessage],
        tools_json: Option<&str>,
        reasoning_effort: Option<&str>,
        enable_thinking: Option<bool>,
        preserve_thinking: bool,
    ) -> Vec<u32> {
        let effort = match (enable_thinking, reasoning_effort) {
            (Some(false), _) => "off",
            (Some(true), Some("off") | Some("none")) => "off",
            (_, Some("xhigh")) => "xhigh",
            (_, Some("low")) => "low",
            (_, Some("off") | Some("none")) => "off",
            _ => "high",
        };
        let mut tokens = Vec::with_capacity(256);

        // System header with reasoning effort (+ optional tools block).
        tokens.push(QWEN4_IM_START_ID);
        tokens.extend_from_slice(&self.encode_cached(&format!(
            "system\nReasoning effort is set to {effort}."
        )));
        if let Some(tj) = tools_json {
            let trimmed = tj.trim();
            if !trimmed.is_empty() && trimmed != "[]" {
                if let Ok(arr) = serde_json::from_str::<Vec<serde_json::Value>>(trimmed) {
                    tokens.extend_from_slice(&self.encode_cached(
                        "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
                    ));
                    for tool in arr {
                        let line = match tool.get("type").and_then(|v| v.as_str()) {
                            Some("function") if tool.get("function").is_some() => {
                                format!("{tool}\n")
                            }
                            _ if tool.get("function").is_some() => {
                                format!(
                                    "{}\n",
                                    serde_json::json!({"type": "function", "function": tool["function"]})
                                )
                            }
                            _ => {
                                format!(
                                    "{}\n",
                                    serde_json::json!({"type": "function", "function": tool})
                                )
                            }
                        };
                        tokens.extend_from_slice(&self.encode_cached(&line));
                    }
                    tokens.extend_from_slice(&self.encode_cached(
                        "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>",
                    ));
                }
            }
        }
        tokens.push(QWEN4_IM_END_ID);
        tokens.extend_from_slice(&self.encode_cached("\n"));

        // Reorder contiguous text-only tool-result runs when all tool_call_ids resolve.
        let ordered = reorder_tool_messages(messages);

        let last_user_idx = if preserve_thinking {
            0
        } else {
            ordered
                .iter()
                .rposition(|m| m.role == "user")
                .unwrap_or(0)
        };

        for (idx, m) in ordered.iter().enumerate() {
            let role = if m.role == "developer" {
                "system"
            } else {
                m.role.as_str()
            };
            match role {
                "system" | "user" => {
                    tokens.push(QWEN4_IM_START_ID);
                    tokens.extend_from_slice(&self.encode_cached(&format!("{role}\n")));
                    if !m.content_parts.is_empty() {
                        for p in &m.content_parts {
                            match p {
                                ChatContentPart::Text(t) if !t.is_empty() => {
                                    tokens.extend_from_slice(&self.encode_cached(t));
                                }
                                ChatContentPart::ImageTokens(ids) => {
                                    tokens.extend_from_slice(ids);
                                }
                                _ => {}
                            }
                        }
                    } else {
                        tokens.extend_from_slice(&self.encode_cached(&m.content));
                    }
                    tokens.push(QWEN4_IM_END_ID);
                    tokens.extend_from_slice(&self.encode_cached("\n"));
                }
                "assistant" => {
                    let reasoning = if !preserve_thinking && idx < last_user_idx {
                        ""
                    } else {
                        m.reasoning_content.as_deref().unwrap_or("").trim()
                    };
                    tokens.push(QWEN4_IM_START_ID);
                    tokens.extend_from_slice(&self.encode_cached("assistant\n"));
                    tokens.push(QWEN4_THINK_START_ID);
                    if !reasoning.is_empty() {
                        tokens.extend_from_slice(&self.encode_cached(reasoning));
                    }
                    tokens.push(QWEN4_THINK_END_ID);
                    let content = m.content.trim();
                    if !content.is_empty() {
                        tokens.extend_from_slice(&self.encode_cached(content));
                    }
                    for tc in &m.tool_calls {
                        tokens.push(QWEN4_TOOL_CALL_START_ID);
                        tokens.extend_from_slice(&self.encode_cached(&format!(
                            "\n<function={}>\n",
                            tc.name
                        )));
                        if let Ok(serde_json::Value::Object(map)) =
                            serde_json::from_str::<serde_json::Value>(&tc.arguments)
                        {
                            for (k, v) in map {
                                let vs = match v {
                                    serde_json::Value::String(s) => s,
                                    other => other.to_string(),
                                };
                                tokens.extend_from_slice(&self.encode_cached(&format!(
                                    "<parameter={k}>\n{vs}\n</parameter>\n"
                                )));
                            }
                        }
                        tokens.extend_from_slice(&self.encode_cached("</function>\n"));
                        tokens.push(QWEN4_TOOL_CALL_END_ID);
                    }
                    tokens.push(QWEN4_IM_END_ID);
                    tokens.extend_from_slice(&self.encode_cached("\n"));
                }
                "tool" => {
                    tokens.push(QWEN4_IM_START_ID);
                    tokens.extend_from_slice(&self.encode_cached("tool\n"));
                    tokens.extend_from_slice(&self.encode_cached(&m.content));
                    tokens.extend_from_slice(&self.encode_cached("\n"));
                    tokens.push(QWEN4_IM_END_ID);
                    tokens.extend_from_slice(&self.encode_cached("\n"));
                }
                _ => {
                    tokens.push(QWEN4_IM_START_ID);
                    tokens.extend_from_slice(&self.encode_cached(&format!("{role}\n")));
                    tokens.extend_from_slice(&self.encode_cached(&m.content));
                    tokens.push(QWEN4_IM_END_ID);
                    tokens.extend_from_slice(&self.encode_cached("\n"));
                }
            }
        }

        // Generation prompt: `<|im_start|>assistant\n<think>` (+ `</think>` when effort == "off").
        tokens.push(QWEN4_IM_START_ID);
        tokens.extend_from_slice(&self.encode_cached("assistant\n"));
        tokens.push(QWEN4_THINK_START_ID);
        if effort == "off" {
            tokens.push(QWEN4_THINK_END_ID);
        }
        tokens
    }
}

fn flush_pending<'a>(
    out: &mut Vec<&'a ChatMessage>,
    pending: &mut Vec<(Option<usize>, &'a ChatMessage)>,
    unresolved: &mut bool,
) {
    if !*unresolved {
        pending.sort_by_key(|(pos, _)| pos.unwrap_or(usize::MAX));
    }
    for (_, m) in pending.drain(..) {
        out.push(m);
    }
    *unresolved = false;
}

fn reorder_tool_messages(messages: &[ChatMessage]) -> Vec<&ChatMessage> {
    let mut out: Vec<&ChatMessage> = Vec::with_capacity(messages.len());
    let mut call_ids: Vec<&str> = Vec::new();
    let mut pending: Vec<(Option<usize>, &ChatMessage)> = Vec::new();
    let mut unresolved = false;

    for m in messages {
        if m.role != "tool" {
            flush_pending(&mut out, &mut pending, &mut unresolved);
            if m.role == "assistant" {
                call_ids.clear();
                for tc in &m.tool_calls {
                    call_ids.push(tc.id.as_str());
                }
            }
            out.push(m);
        } else {
            if !m.content_parts.is_empty() {
                unresolved = true;
            }
            let pos = m
                .tool_call_id
                .as_deref()
                .and_then(|cid| call_ids.iter().position(|&id| id == cid));
            if pos.is_none() {
                unresolved = true;
            }
            pending.push((pos, m));
        }
    }
    flush_pending(&mut out, &mut pending, &mut unresolved);
    out
}

fn gen_call_id() -> String {
    let seq = QWEN4_CALL_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    format!("call_{nanos:08x}{seq:04x}")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Q4State {
    Reasoning,
    Content,
    InToolCall,
}

/// Streaming Qwen4 output parser matching `qwen4_parser_win.py`:
/// - Strict `<think>...</think>` reasoning extraction (`spaces_between_special_tokens = false`).
/// - Strict `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>`
///   (drops bare `<function=` outside `<tool_call>`).
pub struct Qwen4OutputParser {
    state: Q4State,
    buf: String,
    utf8_pending: Vec<u8>,
    tool_count: usize,
    active_tool_incomplete: bool,
}

impl Default for Qwen4OutputParser {
    fn default() -> Self {
        Self::new(true)
    }
}

impl Qwen4OutputParser {
    pub fn new(start_in_thinking: bool) -> Self {
        Self {
            state: if start_in_thinking {
                Q4State::Reasoning
            } else {
                Q4State::Content
            },
            buf: String::new(),
            utf8_pending: Vec::new(),
            tool_count: 0,
            active_tool_incomplete: false,
        }
    }

    pub fn has_tool_calls(&self) -> bool {
        self.tool_count > 0
    }

    pub fn has_incomplete_tool_args(&self) -> bool {
        self.active_tool_incomplete || self.state == Q4State::InToolCall
    }

    pub fn push_token(
        &mut self,
        tok: &Qwen4Tokenizer,
        tid: u32,
        events: &mut Vec<MistralParsedEvent>,
    ) {
        if tid == QWEN4_IM_END_ID || tid == QWEN4_ENDOFTEXT_ID {
            self.finish(events);
            return;
        }
        if tid == QWEN4_THINK_START_ID {
            self.flush_utf8();
            self.state = Q4State::Reasoning;
            return;
        }
        if tid == QWEN4_THINK_END_ID {
            self.flush_utf8();
            if self.state == Q4State::Reasoning {
                let txt = std::mem::take(&mut self.buf);
                if !txt.is_empty() {
                    events.push(MistralParsedEvent::Reasoning(txt));
                }
                self.state = Q4State::Content;
            }
            return;
        }
        if tid == QWEN4_TOOL_CALL_START_ID {
            self.flush_utf8();
            if self.state != Q4State::InToolCall {
                let txt = std::mem::take(&mut self.buf);
                if !txt.is_empty() {
                    match self.state {
                        Q4State::Reasoning => events.push(MistralParsedEvent::Reasoning(txt)),
                        Q4State::Content => events.push(MistralParsedEvent::Content(txt)),
                        Q4State::InToolCall => {}
                    }
                }
                self.state = Q4State::InToolCall;
                self.active_tool_incomplete = true;
            }
            return;
        }
        if tid == QWEN4_TOOL_CALL_END_ID {
            self.flush_utf8();
            if self.state == Q4State::InToolCall {
                self.emit_parsed_tool_call(events);
                self.state = Q4State::Content;
                self.active_tool_incomplete = false;
            }
            return;
        }
        if tok.is_special(tid) {
            return;
        }
        self.utf8_pending.extend_from_slice(tok.token_bytes(tid));
        self.flush_utf8();
        self.drain_events(events, false);
    }

    pub fn finish(&mut self, events: &mut Vec<MistralParsedEvent>) {
        self.flush_utf8();
        self.drain_events(events, true);
        if self.state == Q4State::InToolCall {
            self.active_tool_incomplete = true;
            return;
        }
        let rem = std::mem::take(&mut self.buf);
        if !rem.is_empty() {
            match self.state {
                Q4State::Reasoning => events.push(MistralParsedEvent::Reasoning(rem)),
                Q4State::Content => events.push(MistralParsedEvent::Content(rem)),
                Q4State::InToolCall => {}
            }
        }
    }

    fn flush_utf8(&mut self) {
        if self.utf8_pending.is_empty() {
            return;
        }
        match std::str::from_utf8(&self.utf8_pending) {
            Ok(s) => {
                self.buf.push_str(s);
                self.utf8_pending.clear();
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    if let Ok(s) = std::str::from_utf8(&self.utf8_pending[..valid]) {
                        self.buf.push_str(s);
                    }
                    self.utf8_pending.drain(..valid);
                }
                if e.error_len().is_some() {
                    self.buf.push('\u{FFFD}');
                    let skip = e.error_len().unwrap_or(1);
                    self.utf8_pending.drain(..skip.min(self.utf8_pending.len()));
                }
            }
        }
    }

    fn drain_events(&mut self, events: &mut Vec<MistralParsedEvent>, eof: bool) {
        loop {
            match self.state {
                Q4State::Reasoning => {
                    if let Some(pos) = self.buf.find("</think>") {
                        let txt = self.buf[..pos].to_string();
                        self.buf.drain(..pos + "</think>".len());
                        if !txt.is_empty() {
                            events.push(MistralParsedEvent::Reasoning(txt));
                        }
                        self.state = Q4State::Content;
                        continue;
                    }
                    let keep = if eof {
                        0
                    } else {
                        pending_tag_prefix_len(&self.buf, "</think>")
                    };
                    if self.buf.len() > keep {
                        let mut cut = self.buf.len() - keep;
                        while cut > 0 && !self.buf.is_char_boundary(cut) {
                            cut -= 1;
                        }
                        if cut > 0 {
                            let txt = self.buf[..cut].to_string();
                            self.buf.drain(..cut);
                            events.push(MistralParsedEvent::Reasoning(txt));
                        }
                    }
                    break;
                }
                Q4State::Content => {
                    if let Some(pos) = self.buf.find("<tool_call>") {
                        let txt = self.buf[..pos].to_string();
                        self.buf.drain(..pos + "<tool_call>".len());
                        if !txt.is_empty() {
                            events.push(MistralParsedEvent::Content(txt));
                        }
                        self.state = Q4State::InToolCall;
                        self.active_tool_incomplete = true;
                        continue;
                    }
                    let keep = if eof {
                        0
                    } else {
                        pending_tag_prefix_len(&self.buf, "<tool_call>")
                    };
                    if self.buf.len() > keep {
                        let mut cut = self.buf.len() - keep;
                        while cut > 0 && !self.buf.is_char_boundary(cut) {
                            cut -= 1;
                        }
                        if cut > 0 {
                            let txt = self.buf[..cut].to_string();
                            self.buf.drain(..cut);
                            events.push(MistralParsedEvent::Content(txt));
                        }
                    }
                    break;
                }
                Q4State::InToolCall => {
                    if self.buf.contains("</tool_call>") {
                        let end = self.buf.find("</tool_call>").unwrap();
                        let block = self.buf[..end].to_string();
                        self.buf.drain(..end + "</tool_call>".len());
                        parse_xml_tool_block(&block, &mut self.tool_count, events);
                        self.state = Q4State::Content;
                        self.active_tool_incomplete = false;
                        continue;
                    }
                    break;
                }
            }
        }
    }

    fn emit_parsed_tool_call(&mut self, events: &mut Vec<MistralParsedEvent>) {
        let block = std::mem::take(&mut self.buf);
        parse_xml_tool_block(&block, &mut self.tool_count, events);
    }
}

/// Longest proper prefix of `tag` that matches a suffix of `s` (`0` when no partial tag is pending).
#[inline]
fn pending_tag_prefix_len(s: &str, tag: &str) -> usize {
    let sb = s.as_bytes();
    let tb = tag.as_bytes();
    let max_k = sb.len().min(tb.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        if sb[sb.len() - k..] == tb[..k] {
            return k;
        }
    }
    0
}

fn parse_xml_tool_block(
    block: &str,
    tool_count: &mut usize,
    events: &mut Vec<MistralParsedEvent>,
) {
    let trimmed = block.trim();
    if trimmed.is_empty() {
        return;
    }
    if let Some(fstart) = trimmed.find("<function=") {
        let rest = &trimmed[fstart + "<function=".len()..];
        let Some(gt) = rest.find('>') else {
            return;
        };
        let name = rest[..gt].trim().to_string();
        let body = rest[gt + 1..]
            .strip_suffix("</function>")
            .or_else(|| rest[gt + 1..].find("</function>").map(|i| &rest[gt + 1..gt + 1 + i]))
            .unwrap_or(&rest[gt + 1..]);
        let mut args = serde_json::Map::new();
        let mut cursor = body;
        while let Some(ps) = cursor.find("<parameter=") {
            let pr = &cursor[ps + "<parameter=".len()..];
            let Some(pgt) = pr.find('>') else {
                break;
            };
            let key = pr[..pgt].trim().to_string();
            let val_area = &pr[pgt + 1..];
            let Some(pe) = val_area.find("</parameter>") else {
                break;
            };
            let raw_val = val_area[..pe]
                .strip_prefix('\n')
                .unwrap_or(&val_area[..pe]);
            let raw_val = raw_val.strip_suffix('\n').unwrap_or(raw_val);
            let jval = if raw_val.starts_with('{')
                || raw_val.starts_with('[')
                || raw_val == "true"
                || raw_val == "false"
                || raw_val == "null"
                || raw_val.parse::<i64>().is_ok()
                || raw_val.parse::<f64>().is_ok()
            {
                serde_json::from_str::<serde_json::Value>(raw_val)
                    .unwrap_or_else(|_| serde_json::Value::String(raw_val.to_string()))
            } else {
                serde_json::Value::String(raw_val.to_string())
            };
            args.insert(key, jval);
            cursor = &val_area[pe + "</parameter>".len()..];
        }
        let idx = *tool_count;
        *tool_count += 1;
        events.push(MistralParsedEvent::ToolCallStart {
            index: idx,
            id: gen_call_id(),
            name,
        });
        events.push(MistralParsedEvent::ToolCallArgsDelta {
            index: idx,
            delta: serde_json::Value::Object(args).to_string(),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_tokenizer_matches_python_tiktoken_golden() {
        let model_dir = Path::new(r"D:\qwen435b\training\checkpoints\exports\qwen4_nchapman_v19_nvfp4_qat");
        let golden_path = Path::new(r"C:\Users\lenha\.gemini\antigravity\brain\b8015d7c-5bb9-4b6b-8f97-6a5eb7ae2595\scratch\qwen4_tok_golden.json");
        if !model_dir.exists() || !golden_path.exists() {
            return;
        }
        let tok = Qwen4Tokenizer::from_dir(model_dir).expect("load Qwen4Tokenizer");
        assert_eq!(tok.vocab_size, 248_320);
        assert_eq!(tok.num_base_tokens, 248_044);
        assert_eq!(tok.eos_id, QWEN4_IM_END_ID);
        #[derive(Deserialize)]
        struct Case {
            text: String,
            allow_special: bool,
            ids: Vec<u32>,
        }
        let cases: Vec<Case> =
            serde_json::from_str(&fs::read_to_string(golden_path).unwrap()).unwrap();
        for (i, c) in cases.iter().enumerate() {
            let got = tok.encode(&c.text, c.allow_special);
            assert_eq!(
                got, c.ids,
                "case {i} mismatch (allow_special={}) for {:?}",
                c.allow_special, c.text
            );
            let got_cached = tok.encode_cached(&c.text);
            if !c.allow_special {
                assert_eq!(&*got_cached, &c.ids, "cached case {i} mismatch");
            }
        }
    }

    #[test]
    fn qwen4_xml_tool_block_parsing_and_no_bare_function() {
        let mut events = Vec::new();
        let mut p = Qwen4OutputParser::new(false);
        p.buf.push_str("Use <function=ignored> literally here.");
        p.drain_events(&mut events, true);
        p.finish(&mut events);
        assert!(!p.has_tool_calls());
        assert!(events.iter().any(|e| matches!(e, MistralParsedEvent::Content(s) if s.contains("<function=ignored>"))));

        let mut ev2 = Vec::new();
        let mut cnt = 0usize;
        parse_xml_tool_block(
            "\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n",
            &mut cnt,
            &mut ev2,
        );
        assert_eq!(cnt, 1);
        assert!(matches!(&ev2[0], MistralParsedEvent::ToolCallStart { name, .. } if name == "get_weather"));
        assert!(matches!(&ev2[1], MistralParsedEvent::ToolCallArgsDelta { delta, .. } if delta.contains("\"Tokyo\"") && delta.contains("\"days\":3")));
    }

    #[test]
    fn qwen4_zero_holdback_first_token_and_exact_split_tags() {
        // Immediate emission on short first tokens ("The", "200") with zero holdback
        let mut p = Qwen4OutputParser::new(true);
        let mut ev = Vec::new();
        p.buf.push_str("The");
        p.drain_events(&mut ev, false);
        assert_eq!(ev, vec![MistralParsedEvent::Reasoning("The".into())]);
        assert!(p.buf.is_empty());

        // Arbitrary byte/chunk splits across "</think>", false prefixes "</this>", and "<tool_call>"
        let full = "Step 1: </this> is fine</think>Answer <tool_caller> ok<tool_call>\n<function=ping>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>done";
        for step in [1usize, 2, 3, 5, 7, 11] {
            let mut ps = Qwen4OutputParser::new(true);
            let mut rsn = String::new();
            let mut cnt = String::new();
            let mut tools = 0usize;
            let mut out = Vec::new();
            for ch in full.as_bytes().chunks(step) {
                ps.utf8_pending.extend_from_slice(ch);
                ps.flush_utf8();
                ps.drain_events(&mut out, false);
            }
            ps.finish(&mut out);
            for e in out {
                match e {
                    MistralParsedEvent::Reasoning(s) => rsn.push_str(&s),
                    MistralParsedEvent::Content(s) => cnt.push_str(&s),
                    MistralParsedEvent::ToolCallStart { name, .. } => {
                        assert_eq!(name, "ping");
                        tools += 1;
                    }
                    MistralParsedEvent::ToolCallArgsDelta { .. } => {}
                }
            }
            assert_eq!(rsn, "Step 1: </this> is fine");
            assert_eq!(cnt, "Answer <tool_caller> okdone");
            assert_eq!(tools, 1);
        }
    }
}
