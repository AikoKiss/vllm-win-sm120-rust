//! Native Rust Mistral Tekken v15 byte-level BPE tokenizer, streaming UTF-8
//! decoder, and chat template renderer (zero Python / zero `mistral_common`).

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

const SEG_CACHE_MAX_ENTRIES: usize = 512;
const SEG_CACHE_MAX_TEXT_BYTES: usize = 131_072;

struct SegCacheEntry {
    text: String,
    tokens: Arc<Vec<u32>>,
    tick: u64,
}

#[derive(Default)]
struct SegmentLruCache {
    clock: u64,
    entries: FxHashMap<u128, SegCacheEntry>,
}

impl SegmentLruCache {
    fn get(&mut self, hash: u128, text: &str) -> Option<Arc<Vec<u32>>> {
        let e = self.entries.get_mut(&hash)?;
        if e.text != text {
            return None;
        }
        self.clock = self.clock.wrapping_add(1);
        e.tick = self.clock;
        Some(Arc::clone(&e.tokens))
    }

    fn insert(&mut self, hash: u128, text: &str, tokens: Arc<Vec<u32>>) {
        if self.entries.len() >= SEG_CACHE_MAX_ENTRIES && !self.entries.contains_key(&hash) {
            if let Some(victim) = self
                .entries
                .iter()
                .min_by_key(|(_, v)| v.tick)
                .map(|(&k, _)| k)
            {
                self.entries.remove(&victim);
            }
        }
        self.clock = self.clock.wrapping_add(1);
        self.entries.insert(
            hash,
            SegCacheEntry {
                text: text.to_owned(),
                tokens,
                tick: self.clock,
            },
        );
    }
}

static CALL_ID_COUNTER: AtomicU64 = AtomicU64::new(0);

pub const DEFAULT_BOS_ID: u32 = 1;
pub const DEFAULT_EOS_ID: u32 = 2;
pub const INST_START_ID: u32 = 3;
pub const INST_END_ID: u32 = 4;
pub const AVAILABLE_TOOLS_START_ID: u32 = 5;
pub const AVAILABLE_TOOLS_END_ID: u32 = 6;
pub const TOOL_RESULTS_START_ID: u32 = 7;
pub const TOOL_RESULTS_END_ID: u32 = 8;
pub const TOOL_CALLS_ID: u32 = 9;
pub const SYSTEM_PROMPT_START_ID: u32 = 17;
pub const SYSTEM_PROMPT_END_ID: u32 = 18;
pub const ARGS_ID: u32 = 32;
pub const CALL_ID_TOKEN: u32 = 33;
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone)]
pub enum ChatContentPart {
    Text(String),
    ImageTokens(Vec<u32>),
}

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub content_parts: Vec<ChatContentPart>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ChatToolCall>,
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            content_parts: Vec::new(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }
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
    seg_cache: RwLock<SegmentLruCache>,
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
            seg_cache: RwLock::new(SegmentLruCache::default()),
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

    /// Bit-exact LRU-cached encoding for reusable chat message / tool-schema segments.
    /// Guarantees exact string equality on cache hit (zero collision risk).
    pub fn encode_cached(&self, text: &str) -> Arc<Vec<u32>> {
        if text.is_empty() {
            return Arc::new(Vec::new());
        }
        if text.len() > SEG_CACHE_MAX_TEXT_BYTES {
            return Arc::new(self.encode(text, false, false));
        }
        let h = xxh3_128(text.as_bytes());
        if let Ok(g) = self.seg_cache.read() {
            if let Some(e) = g.entries.get(&h) {
                if e.text == text {
                    return Arc::clone(&e.tokens);
                }
            }
        }
        let toks = Arc::new(self.encode(text, false, false));
        if let Ok(mut g) = self.seg_cache.write() {
            if g.get(h, text).is_none() {
                g.insert(h, text, Arc::clone(&toks));
            }
        }
        toks
    }

    /// Exact tiktoken-style byte-pair merge loop (minimum rank pair merged first),
    /// caching per-pair ranks so each merge only re-hashes the two adjacent pairs (`O(L)` lookups).
    fn bpe_encode_piece(&self, piece: &[u8], offset: u32, out: &mut Vec<u32>) {
        let len = piece.len();
        if len == 0 {
            return;
        }
        if len == 1 {
            if let Some(&r) = self.ranks.get(piece) {
                out.push(r + offset);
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
        self.format_chat_messages_with_tools(
            messages,
            None,
            reasoning_effort,
            include_model_settings,
        )
    }

    /// Format Mistral v15 chat messages with optional `[AVAILABLE_TOOLS]`, reasoning traces,
    /// `[TOOL_CALLS]..[ARGS]..`, and `[TOOL_RESULTS]`.
    pub fn format_chat_messages_with_tools(
        &self,
        messages: &[ChatMessage],
        tools_json: Option<&str>,
        reasoning_effort: Option<&str>,
        include_model_settings: bool,
    ) -> Vec<u32> {
        let mut tokens = Vec::with_capacity(128);
        tokens.push(self.bos_id);

        // Collect leading system/developer prompt(s) first (Mistral v15 system-first rule).
        let mut sys_parts: Vec<&str> = Vec::new();
        let mut non_sys: Vec<&ChatMessage> = Vec::new();
        for m in messages {
            if m.role == "system" || m.role == "developer" {
                if !m.content.is_empty() {
                    sys_parts.push(m.content.as_str());
                }
            } else {
                non_sys.push(m);
            }
        }
        if !sys_parts.is_empty() {
            tokens.push(SYSTEM_PROMPT_START_ID);
            let merged = sys_parts.join("\n\n");
            tokens.extend_from_slice(&self.encode_cached(&merged));
            tokens.push(SYSTEM_PROMPT_END_ID);
        }

        if let Some(tj) = tools_json {
            let trimmed = tj.trim();
            if !trimmed.is_empty() && trimmed != "[]" {
                tokens.push(AVAILABLE_TOOLS_START_ID);
                tokens.extend_from_slice(&self.encode_cached(trimmed));
                tokens.push(AVAILABLE_TOOLS_END_ID);
            }
        }

        if include_model_settings {
            let effort = reasoning_effort.unwrap_or("high");
            let settings_json = format!(r#"{{"reasoning_effort": "{effort}"}}"#);
            tokens.push(MODEL_SETTINGS_START_ID);
            tokens.extend_from_slice(&self.encode_cached(&settings_json));
            tokens.push(MODEL_SETTINGS_END_ID);
        }

        for m in non_sys {
            match m.role.as_str() {
                "user" => {
                    tokens.push(INST_START_ID);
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
                    tokens.push(INST_END_ID);
                }
                "assistant" => {
                    if let Some(ref r) = m.reasoning_content {
                        if !r.is_empty() {
                            tokens.push(THINK_START_ID);
                            tokens.extend_from_slice(&self.encode_cached(r));
                            tokens.push(THINK_END_ID);
                        }
                    }
                    if !m.content.is_empty() {
                        tokens.extend_from_slice(&self.encode_cached(&m.content));
                    }
                    for tc in &m.tool_calls {
                        tokens.push(TOOL_CALLS_ID);
                        tokens.extend_from_slice(&self.encode_cached(&tc.name));
                        tokens.push(ARGS_ID);
                        tokens.extend_from_slice(&self.encode_cached(&tc.arguments));
                    }
                    tokens.push(self.eos_id);
                }
                "tool" => {
                    tokens.push(TOOL_RESULTS_START_ID);
                    tokens.extend_from_slice(&self.encode_cached(&m.content));
                    tokens.push(TOOL_RESULTS_END_ID);
                }
                _ => {
                    tokens.push(INST_START_ID);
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
                    tokens.push(INST_END_ID);
                }
            }
        }
        tokens
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MistralParsedEvent {
    Reasoning(String),
    Content(String),
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolCallArgsDelta {
        index: usize,
        delta: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MistralParseState {
    Content,
    Reasoning,
    ToolName,
    ToolCallId,
    ToolArgs,
    ToolJsonArray,
}

/// Streaming token-ID parser for Mistral v15 `[THINK]`/`[/THINK]` reasoning and
/// `[TOOL_CALLS]name[ARGS]{...}` (plus `[CALL_ID]`, `name{...}`, and JSON-array
/// `[TOOL_CALLS][{"name":...,"arguments":...}]` fallbacks).
pub struct MistralOutputParser {
    state: MistralParseState,
    dec: Utf8TokenDecoder,
    cur_tool_name: String,
    cur_tool_id: String,
    tool_count: usize,
    active_tool_index: Option<usize>,
    id_counter: u64,
    // JSON brace tracking for active ToolArgs to detect truncated/unclosed args
    args_seen_content: bool,
    args_depth: i32,
    args_in_str: bool,
    args_escape: bool,
    any_incomplete_args: bool,
    // Buffer for `[TOOL_CALLS][{...}]` JSON-array fallback
    json_array_buf: String,
    json_array_depth: i32,
    json_array_in_str: bool,
    json_array_escape: bool,
}

impl Default for MistralOutputParser {
    fn default() -> Self {
        Self::new()
    }
}

impl MistralOutputParser {
    pub fn new() -> Self {
        Self {
            state: MistralParseState::Content,
            dec: Utf8TokenDecoder::default(),
            cur_tool_name: String::new(),
            cur_tool_id: String::new(),
            tool_count: 0,
            active_tool_index: None,
            id_counter: 0,
            args_seen_content: false,
            args_depth: 0,
            args_in_str: false,
            args_escape: false,
            any_incomplete_args: false,
            json_array_buf: String::new(),
            json_array_depth: 0,
            json_array_in_str: false,
            json_array_escape: false,
        }
    }

    pub fn has_tool_calls(&self) -> bool {
        self.tool_count > 0
    }

    /// Returns true if any emitted tool call's JSON arguments ended unclosed/incomplete,
    /// or if a `[TOOL_CALLS]` JSON array remained unclosed at EOF.
    pub fn has_incomplete_tool_args(&self) -> bool {
        if self.any_incomplete_args {
            return true;
        }
        match self.state {
            MistralParseState::ToolArgs => {
                self.args_in_str || self.args_depth > 0 || !self.args_seen_content
            }
            MistralParseState::ToolJsonArray => !self.json_array_buf.trim().is_empty(),
            MistralParseState::ToolName | MistralParseState::ToolCallId => {
                !self.cur_tool_name.trim().is_empty()
            }
            _ => false,
        }
    }

    fn reset_args_tracker(&mut self) {
        self.args_seen_content = false;
        self.args_depth = 0;
        self.args_in_str = false;
        self.args_escape = false;
    }

    fn track_args_delta(&mut self, s: &str) {
        for ch in s.chars() {
            if !self.args_seen_content && !ch.is_whitespace() {
                self.args_seen_content = true;
            }
            if self.args_in_str {
                if self.args_escape {
                    self.args_escape = false;
                } else if ch == '\\' {
                    self.args_escape = true;
                } else if ch == '"' {
                    self.args_in_str = false;
                }
            } else {
                match ch {
                    '"' => self.args_in_str = true,
                    '{' | '[' => self.args_depth += 1,
                    '}' | ']' => self.args_depth -= 1,
                    _ => {}
                }
            }
        }
    }

    fn check_close_prev_args(&mut self) {
        if self.state == MistralParseState::ToolArgs
            && (self.args_in_str || self.args_depth > 0 || !self.args_seen_content)
        {
            self.any_incomplete_args = true;
        }
    }

    fn take_or_gen_call_id(&mut self) -> String {
        let explicit = self.cur_tool_id.trim().to_string();
        self.cur_tool_id.clear();
        if explicit.len() == 9 && explicit.chars().all(|c| c.is_ascii_alphanumeric()) {
            explicit
        } else {
            self.gen_mistral_call_id()
        }
    }

    fn flush_json_array(&mut self, out: &mut Vec<MistralParsedEvent>) {
        let raw = self.json_array_buf.trim().to_string();
        self.json_array_buf.clear();
        self.json_array_depth = 0;
        self.json_array_in_str = false;
        self.json_array_escape = false;
        if raw.is_empty() {
            return;
        }
        if let Ok(serde_json::Value::Array(items)) = serde_json::from_str::<serde_json::Value>(&raw)
        {
            let mut emitted_any = false;
            for item in items {
                let Some(obj) = item.as_object() else {
                    continue;
                };
                let name = obj
                    .get("name")
                    .and_then(|v| v.as_str())
                    .or_else(|| {
                        obj.get("function")
                            .and_then(|f| f.get("name"))
                            .and_then(|v| v.as_str())
                    })
                    .unwrap_or("")
                    .trim()
                    .to_string();
                if name.is_empty() {
                    continue;
                }
                let args_val = obj.get("arguments").or_else(|| {
                    obj.get("function").and_then(|f| f.get("arguments"))
                });
                let args = match args_val {
                    Some(serde_json::Value::String(s)) => s.clone(),
                    Some(v) => v.to_string(),
                    None => "{}".to_string(),
                };
                let explicit_id = obj
                    .get("id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                let id = if explicit_id.len() == 9
                    && explicit_id.chars().all(|c| c.is_ascii_alphanumeric())
                {
                    explicit_id
                } else {
                    self.gen_mistral_call_id()
                };
                let index = self.tool_count;
                self.tool_count += 1;
                self.active_tool_index = Some(index);
                out.push(MistralParsedEvent::ToolCallStart { index, id, name });
                out.push(MistralParsedEvent::ToolCallArgsDelta { index, delta: args });
                emitted_any = true;
            }
            if emitted_any {
                return;
            }
        }
        // Unparseable JSON array — treat as incomplete tool output if it started like a tool call
        if raw.contains("\"name\"") {
            self.any_incomplete_args = true;
        }
        out.push(MistralParsedEvent::Content(raw));
    }

    fn gen_mistral_call_id(&mut self) -> String {
        const ALPHANUM: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
        let global_seq = CALL_ID_COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        self.id_counter = self.id_counter.wrapping_add(1);
        let mut z = global_seq
            .wrapping_add(1)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(nanos.rotate_left(17))
            .wrapping_add(self.id_counter.wrapping_mul(0xBF58_476D_1CE4_E5B9));
        let mut id = String::with_capacity(9);
        for _ in 0..9 {
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let idx = ((z ^ (z >> 31)) as usize) % ALPHANUM.len();
            id.push(ALPHANUM[idx] as char);
        }
        id
    }

    fn emit_flushed(&mut self, text: String, out: &mut Vec<MistralParsedEvent>) {
        if text.is_empty() {
            return;
        }
        match self.state {
            MistralParseState::Content => out.push(MistralParsedEvent::Content(text)),
            MistralParseState::Reasoning => out.push(MistralParsedEvent::Reasoning(text)),
            MistralParseState::ToolName => self.cur_tool_name.push_str(&text),
            MistralParseState::ToolCallId => self.cur_tool_id.push_str(&text),
            MistralParseState::ToolArgs => {
                if let Some(index) = self.active_tool_index {
                    self.track_args_delta(&text);
                    out.push(MistralParsedEvent::ToolCallArgsDelta { index, delta: text });
                }
            }
            MistralParseState::ToolJsonArray => self.json_array_buf.push_str(&text),
        }
    }

    fn finalize_pending_tool_name(
        &mut self,
        default_empty_args: bool,
        out: &mut Vec<MistralParsedEvent>,
    ) {
        let name = self.cur_tool_name.trim().to_string();
        self.cur_tool_name.clear();
        if !name.is_empty() {
            let index = self.tool_count;
            self.tool_count += 1;
            self.active_tool_index = Some(index);
            let id = self.take_or_gen_call_id();
            out.push(MistralParsedEvent::ToolCallStart { index, id, name });
            self.reset_args_tracker();
            if default_empty_args {
                self.track_args_delta("{}");
                out.push(MistralParsedEvent::ToolCallArgsDelta {
                    index,
                    delta: "{}".to_string(),
                });
            }
        } else {
            self.cur_tool_id.clear();
        }
    }

    pub fn push_token(
        &mut self,
        tok: &TekkenTokenizer,
        tid: u32,
        out: &mut Vec<MistralParsedEvent>,
    ) {
        match tid {
            THINK_START_ID => {
                let flushed = self.dec.flush();
                self.emit_flushed(flushed, out);
                if matches!(self.state, MistralParseState::ToolName | MistralParseState::ToolCallId)
                {
                    self.finalize_pending_tool_name(true, out);
                } else if self.state == MistralParseState::ToolJsonArray {
                    self.flush_json_array(out);
                } else {
                    self.check_close_prev_args();
                }
                self.state = MistralParseState::Reasoning;
                return;
            }
            THINK_END_ID => {
                let flushed = self.dec.flush();
                if self.state == MistralParseState::Reasoning {
                    self.emit_flushed(flushed, out);
                    self.state = MistralParseState::Content;
                } else {
                    self.emit_flushed(flushed, out);
                }
                return;
            }
            TOOL_CALLS_ID => {
                let flushed = self.dec.flush();
                self.emit_flushed(flushed, out);
                if matches!(self.state, MistralParseState::ToolName | MistralParseState::ToolCallId)
                {
                    self.finalize_pending_tool_name(true, out);
                } else if self.state == MistralParseState::ToolJsonArray {
                    self.flush_json_array(out);
                } else {
                    self.check_close_prev_args();
                }
                self.cur_tool_name.clear();
                self.cur_tool_id.clear();
                self.state = MistralParseState::ToolName;
                return;
            }
            CALL_ID_TOKEN => {
                let flushed = self.dec.flush();
                self.emit_flushed(flushed, out);
                if self.state == MistralParseState::ToolName {
                    self.cur_tool_id.clear();
                    self.state = MistralParseState::ToolCallId;
                }
                return;
            }
            ARGS_ID => {
                if matches!(self.state, MistralParseState::ToolName | MistralParseState::ToolCallId)
                {
                    let flushed = self.dec.flush();
                    self.emit_flushed(flushed, out);
                    let name = self.cur_tool_name.trim().to_string();
                    self.cur_tool_name.clear();
                    if !name.is_empty() {
                        let index = self.tool_count;
                        self.tool_count += 1;
                        self.active_tool_index = Some(index);
                        let id = self.take_or_gen_call_id();
                        out.push(MistralParsedEvent::ToolCallStart { index, id, name });
                        self.reset_args_tracker();
                        self.state = MistralParseState::ToolArgs;
                    } else {
                        self.cur_tool_id.clear();
                        self.state = MistralParseState::Content;
                    }
                }
                // Ignore stray ARGS_ID when already inside ToolArgs/Content/Reasoning
                return;
            }
            _ => {}
        }
        if (tid as usize) < tok.num_special_tokens {
            return;
        }
        let piece = self.dec.push_token(tok, tid, true);
        if piece.is_empty() {
            return;
        }
        match self.state {
            MistralParseState::Reasoning => out.push(MistralParsedEvent::Reasoning(piece)),
            MistralParseState::Content => out.push(MistralParsedEvent::Content(piece)),
            MistralParseState::ToolName => {
                self.cur_tool_name.push_str(&piece);
                let trimmed = self.cur_tool_name.trim_start();
                if trimmed.starts_with('[') {
                    let rest = trimmed.to_string();
                    self.cur_tool_name.clear();
                    self.cur_tool_id.clear();
                    self.json_array_buf.clear();
                    self.json_array_depth = 0;
                    self.json_array_in_str = false;
                    self.json_array_escape = false;
                    self.state = MistralParseState::ToolJsonArray;
                    self.push_json_array_chunk(&rest, out);
                    return;
                }
                if let Some(brace_pos) = self.cur_tool_name.find('{') {
                    let name = self.cur_tool_name[..brace_pos].trim().to_string();
                    let args_start = self.cur_tool_name[brace_pos..].to_string();
                    self.cur_tool_name.clear();
                    if !name.is_empty() {
                        let index = self.tool_count;
                        self.tool_count += 1;
                        self.active_tool_index = Some(index);
                        let id = self.take_or_gen_call_id();
                        out.push(MistralParsedEvent::ToolCallStart { index, id, name });
                        self.reset_args_tracker();
                        self.track_args_delta(&args_start);
                        out.push(MistralParsedEvent::ToolCallArgsDelta {
                            index,
                            delta: args_start,
                        });
                        self.state = MistralParseState::ToolArgs;
                    } else {
                        self.cur_tool_id.clear();
                        out.push(MistralParsedEvent::Content(args_start));
                        self.state = MistralParseState::Content;
                    }
                }
            }
            MistralParseState::ToolCallId => {
                self.cur_tool_id.push_str(&piece);
                if let Some(brace_pos) = self.cur_tool_id.find('{') {
                    let args_start = self.cur_tool_id[brace_pos..].to_string();
                    self.cur_tool_id.truncate(brace_pos);
                    let name = self.cur_tool_name.trim().to_string();
                    self.cur_tool_name.clear();
                    if !name.is_empty() {
                        let index = self.tool_count;
                        self.tool_count += 1;
                        self.active_tool_index = Some(index);
                        let id = self.take_or_gen_call_id();
                        out.push(MistralParsedEvent::ToolCallStart { index, id, name });
                        self.reset_args_tracker();
                        self.track_args_delta(&args_start);
                        out.push(MistralParsedEvent::ToolCallArgsDelta {
                            index,
                            delta: args_start,
                        });
                        self.state = MistralParseState::ToolArgs;
                    } else {
                        self.cur_tool_id.clear();
                        out.push(MistralParsedEvent::Content(args_start));
                        self.state = MistralParseState::Content;
                    }
                }
            }
            MistralParseState::ToolArgs => {
                if let Some(index) = self.active_tool_index {
                    self.track_args_delta(&piece);
                    out.push(MistralParsedEvent::ToolCallArgsDelta {
                        index,
                        delta: piece,
                    });
                }
            }
            MistralParseState::ToolJsonArray => {
                self.push_json_array_chunk(&piece, out);
            }
        }
    }

    fn push_json_array_chunk(&mut self, chunk: &str, out: &mut Vec<MistralParsedEvent>) {
        let mut rest_after = String::new();
        let mut closed = false;
        for (byte_i, ch) in chunk.char_indices() {
            if closed {
                rest_after = chunk[byte_i..].to_string();
                break;
            }
            self.json_array_buf.push(ch);
            if self.json_array_in_str {
                if self.json_array_escape {
                    self.json_array_escape = false;
                } else if ch == '\\' {
                    self.json_array_escape = true;
                } else if ch == '"' {
                    self.json_array_in_str = false;
                }
            } else {
                match ch {
                    '"' => self.json_array_in_str = true,
                    '[' => self.json_array_depth += 1,
                    ']' => {
                        self.json_array_depth -= 1;
                        if self.json_array_depth <= 0 {
                            closed = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        if closed {
            self.flush_json_array(out);
            self.state = MistralParseState::Content;
            if !rest_after.is_empty() {
                out.push(MistralParsedEvent::Content(rest_after));
            }
        }
    }

    pub fn finish(&mut self, out: &mut Vec<MistralParsedEvent>) {
        let flushed = self.dec.flush();
        self.emit_flushed(flushed, out);
        match self.state {
            MistralParseState::ToolName | MistralParseState::ToolCallId => {
                self.finalize_pending_tool_name(true, out);
            }
            MistralParseState::ToolJsonArray => {
                self.flush_json_array(out);
                self.state = MistralParseState::Content;
            }
            MistralParseState::ToolArgs => {
                self.check_close_prev_args();
            }
            _ => {}
        }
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
                .map(|m| ChatMessage::new(m.role.clone(), m.content.clone()))
                .collect();
            let got = tok.format_chat_messages(&msgs, Some("high"), true);
            assert_eq!(got, cc.tokens, "chat case {i} mismatch");
        }
    }

    #[test]
    fn test_mistral_output_parser_thinking_and_tools() {
        let model_path = r"D:\Serving\Mistral 5 Nano\NemoChonk-Nano-95B-A7B-Preview\tekken.json";
        if !Path::new(model_path).exists() {
            return;
        }
        let tok = TekkenTokenizer::from_file(model_path).expect("load tekken.json");

        // 1. [THINK]reason[/THINK]answer with duplicate THINK_START, stray THINK_END, and emoji
        let mut seq = vec![THINK_START_ID, THINK_START_ID];
        seq.extend(tok.encode("Plan carefully 💡", false, false));
        seq.push(THINK_END_ID);
        seq.push(THINK_END_ID);
        seq.extend(tok.encode("Final answer.", false, false));

        let mut p = MistralOutputParser::new();
        let mut ev = Vec::new();
        for tid in seq {
            p.push_token(&tok, tid, &mut ev);
        }
        p.finish(&mut ev);
        let mut reasoning = String::new();
        let mut content = String::new();
        for e in ev {
            match e {
                MistralParsedEvent::Reasoning(s) => reasoning.push_str(&s),
                MistralParsedEvent::Content(s) => content.push_str(&s),
                _ => panic!("unexpected tool event"),
            }
        }
        assert_eq!(reasoning, "Plan carefully 💡");
        assert_eq!(content, "Final answer.");
        assert!(!p.has_tool_calls());

        // 2. [THINK]reason[TOOL_CALLS]get_weather[ARGS]{"city":"Paris"} + parallel second call
        let mut seq2 = vec![THINK_START_ID];
        seq2.extend(tok.encode("Need weather.", false, false));
        seq2.push(TOOL_CALLS_ID);
        seq2.extend(tok.encode("get_weather", false, false));
        seq2.push(ARGS_ID);
        seq2.extend(tok.encode(r#"{"city": "Paris"}"#, false, false));
        seq2.push(TOOL_CALLS_ID);
        seq2.extend(tok.encode("get_time", false, false));
        seq2.push(ARGS_ID);
        seq2.extend(tok.encode(r#"{"tz": "UTC"}"#, false, false));

        let mut p2 = MistralOutputParser::new();
        let mut ev2 = Vec::new();
        for tid in seq2 {
            p2.push_token(&tok, tid, &mut ev2);
        }
        p2.finish(&mut ev2);
        assert!(p2.has_tool_calls());
        let mut r2 = String::new();
        let mut calls: Vec<(usize, String, String, String)> = Vec::new();
        for e in ev2 {
            match e {
                MistralParsedEvent::Reasoning(s) => r2.push_str(&s),
                MistralParsedEvent::ToolCallStart { index, id, name } => {
                    assert_eq!(id.len(), 9);
                    assert!(id.chars().all(|c| c.is_ascii_alphanumeric()));
                    calls.push((index, id, name, String::new()));
                }
                MistralParsedEvent::ToolCallArgsDelta { index, delta } => {
                    calls[index].3.push_str(&delta);
                }
                MistralParsedEvent::Content(s) => panic!("unexpected content: {s}"),
            }
        }
        assert_eq!(r2, "Need weather.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].2, "get_weather");
        assert_eq!(calls[0].3, r#"{"city": "Paris"}"#);
        assert_eq!(calls[1].2, "get_time");
        assert_eq!(calls[1].3, r#"{"tz": "UTC"}"#);

        // 3. Fallback name{args} without [ARGS]
        let mut seq3 = vec![TOOL_CALLS_ID];
        seq3.extend(tok.encode(r#"ping{"ok":true}"#, false, false));
        let mut p3 = MistralOutputParser::new();
        let mut ev3 = Vec::new();
        for tid in seq3 {
            p3.push_token(&tok, tid, &mut ev3);
        }
        p3.finish(&mut ev3);
        assert!(p3.has_tool_calls());
        let mut id3 = String::new();
        let mut name3 = String::new();
        let mut args3 = String::new();
        for e in ev3 {
            match e {
                MistralParsedEvent::ToolCallStart { id, name, .. } => {
                    assert_eq!(id.len(), 9);
                    assert!(id.chars().all(|c| c.is_ascii_alphanumeric()));
                    id3 = id;
                    name3 = name;
                }
                MistralParsedEvent::ToolCallArgsDelta { delta, .. } => args3.push_str(&delta),
                _ => {}
            }
        }
        assert_eq!(name3, "ping");
        assert_eq!(args3, r#"{"ok":true}"#);
        assert_ne!(calls[0].1, calls[1].1);
        assert_ne!(calls[0].1, id3);
        assert_ne!(calls[1].1, id3);

        // 4. [CALL_ID] token does not corrupt tool name, explicit 9-char alnum ID preserved
        let mut seq4 = vec![TOOL_CALLS_ID];
        seq4.extend(tok.encode("write_file", false, false));
        seq4.push(CALL_ID_TOKEN);
        seq4.extend(tok.encode("AbC123xYz", false, false));
        seq4.push(ARGS_ID);
        seq4.extend(tok.encode(r#"{"path":"a.py","content":"x=1"}"#, false, false));
        let mut p4 = MistralOutputParser::new();
        let mut ev4 = Vec::new();
        for tid in seq4 {
            p4.push_token(&tok, tid, &mut ev4);
        }
        p4.finish(&mut ev4);
        assert!(!p4.has_incomplete_tool_args());
        let (mut id4, mut name4, mut args4) = (String::new(), String::new(), String::new());
        for e in ev4 {
            match e {
                MistralParsedEvent::ToolCallStart { id, name, .. } => {
                    id4 = id;
                    name4 = name;
                }
                MistralParsedEvent::ToolCallArgsDelta { delta, .. } => args4.push_str(&delta),
                _ => {}
            }
        }
        assert_eq!(name4, "write_file");
        assert_eq!(id4, "AbC123xYz");
        assert_eq!(args4, r#"{"path":"a.py","content":"x=1"}"#);

        // 5. JSON-array fallback [TOOL_CALLS][{"name":"a","arguments":{"k":1}},{"name":"b","arguments":{"k":2}}]
        let mut seq5 = vec![TOOL_CALLS_ID];
        seq5.extend(tok.encode(
            r#"[{"name":"read_file","arguments":{"path":"foo.rs"}},{"name":"ping","arguments":{"ok":true}}]"#,
            false,
            false,
        ));
        let mut p5 = MistralOutputParser::new();
        let mut ev5 = Vec::new();
        for tid in seq5 {
            p5.push_token(&tok, tid, &mut ev5);
        }
        p5.finish(&mut ev5);
        assert!(!p5.has_incomplete_tool_args());
        let mut arr_calls: Vec<(usize, String, String)> = Vec::new();
        for e in ev5 {
            match e {
                MistralParsedEvent::ToolCallStart { index, name, .. } => {
                    arr_calls.push((index, name, String::new()));
                }
                MistralParsedEvent::ToolCallArgsDelta { index, delta } => {
                    arr_calls[index].2.push_str(&delta);
                }
                other => panic!("unexpected event in json array fallback: {other:?}"),
            }
        }
        assert_eq!(arr_calls.len(), 2);
        assert_eq!(arr_calls[0].1, "read_file");
        assert_eq!(arr_calls[0].2, r#"{"path":"foo.rs"}"#);
        assert_eq!(arr_calls[1].1, "ping");
        assert_eq!(arr_calls[1].2, r#"{"ok":true}"#);

        // 6. Large 8KB write_file payload with escaped quotes/newlines/braces + stray ARGS_ID ignored
        let mut big_code = String::new();
        for i in 0..180 {
            big_code.push_str(&format!("def fn_{i}(x):\n    return {{\"val\": \"line {i} \\\"quoted\\\"\", \"n\": x + {i}}}\n"));
        }
        let big_args = serde_json::json!({
            "path": "C:/tmp/big_script.py",
            "content": big_code,
        })
        .to_string();
        assert!(big_args.len() > 8000);
        let mut seq6 = vec![TOOL_CALLS_ID];
        seq6.extend(tok.encode("write_file", false, false));
        seq6.push(ARGS_ID);
        let half = big_args.len() / 2;
        seq6.extend(tok.encode(&big_args[..half], false, false));
        seq6.push(ARGS_ID); // stray ARGS_ID mid-args must be ignored
        seq6.extend(tok.encode(&big_args[half..], false, false));
        let mut p6 = MistralOutputParser::new();
        let mut ev6 = Vec::new();
        for tid in seq6 {
            p6.push_token(&tok, tid, &mut ev6);
        }
        p6.finish(&mut ev6);
        assert!(!p6.has_incomplete_tool_args());
        let mut got6 = String::new();
        for e in ev6 {
            if let MistralParsedEvent::ToolCallArgsDelta { delta, .. } = e {
                got6.push_str(&delta);
            }
        }
        let parsed6: serde_json::Value = serde_json::from_str(&got6).expect("valid 8KB JSON");
        assert_eq!(parsed6["content"].as_str().unwrap(), big_code);

        // 7. Truncated JSON args detected by has_incomplete_tool_args()
        let mut seq7 = vec![TOOL_CALLS_ID];
        seq7.extend(tok.encode("tool_call", false, false));
        seq7.push(ARGS_ID);
        seq7.extend(tok.encode(r#"{"calls":[{"arguments":{"code":"print('MAR)"#, false, false));
        let mut p7 = MistralOutputParser::new();
        let mut ev7 = Vec::new();
        for tid in seq7 {
            p7.push_token(&tok, tid, &mut ev7);
        }
        p7.finish(&mut ev7);
        assert!(p7.has_tool_calls());
        assert!(p7.has_incomplete_tool_args());
    }

    #[test]
    fn test_format_chat_messages_with_tools_layout() {
        let model_path = r"D:\Serving\Mistral 5 Nano\NemoChonk-Nano-95B-A7B-Preview\tekken.json";
        if !Path::new(model_path).exists() {
            return;
        }
        let tok = TekkenTokenizer::from_file(model_path).expect("load tekken.json");
        let tools = r#"[{"type": "function", "function": {"name": "get_weather"}}]"#;
        let mut asst = ChatMessage::new("assistant", "Checking...");
        asst.reasoning_content = Some("Need weather.".into());
        asst.tool_calls.push(ChatToolCall {
            id: "abc123456".into(),
            name: "get_weather".into(),
            arguments: r#"{"city": "Paris"}"#.into(),
        });
        let mut tool_msg = ChatMessage::new("tool", r#"{"temp": 20}"#);
        tool_msg.tool_call_id = Some("abc123456".into());
        let msgs = vec![
            ChatMessage::new("system", "You are helpful."),
            ChatMessage::new("user", "Check weather in Paris"),
            asst,
            tool_msg,
        ];
        let ids = tok.format_chat_messages_with_tools(&msgs, Some(tools), Some("high"), true);
        assert_eq!(ids[0], tok.bos_id);
        assert_eq!(ids[1], SYSTEM_PROMPT_START_ID);
        assert!(ids.contains(&SYSTEM_PROMPT_END_ID));
        assert!(ids.contains(&AVAILABLE_TOOLS_START_ID));
        assert!(ids.contains(&AVAILABLE_TOOLS_END_ID));
        assert!(ids.contains(&MODEL_SETTINGS_START_ID));
        assert!(ids.contains(&MODEL_SETTINGS_END_ID));
        assert!(ids.contains(&INST_START_ID));
        assert!(ids.contains(&INST_END_ID));
        assert!(ids.contains(&THINK_START_ID));
        assert!(ids.contains(&THINK_END_ID));
        assert!(ids.contains(&TOOL_CALLS_ID));
        assert!(ids.contains(&ARGS_ID));
        assert!(ids.contains(&TOOL_RESULTS_START_ID));
        assert_eq!(*ids.last().unwrap(), TOOL_RESULTS_END_ID);
        // Verify ordering: SYSTEM < TOOLS < MODEL_SETTINGS < INST < THINK < TOOL_CALLS < ARGS < EOS < TOOL_RESULTS
        let pos = |t: u32| ids.iter().position(|&x| x == t).unwrap();
        assert!(pos(SYSTEM_PROMPT_END_ID) < pos(AVAILABLE_TOOLS_START_ID));
        assert!(pos(AVAILABLE_TOOLS_END_ID) < pos(MODEL_SETTINGS_START_ID));
        assert!(pos(MODEL_SETTINGS_END_ID) < pos(INST_START_ID));
        assert!(pos(INST_END_ID) < pos(THINK_START_ID));
        assert!(pos(THINK_END_ID) < pos(TOOL_CALLS_ID));
        assert!(pos(TOOL_CALLS_ID) < pos(ARGS_ID));
        assert!(pos(ARGS_ID) < pos(tok.eos_id));
        assert!(pos(tok.eos_id) < pos(TOOL_RESULTS_START_ID));
    }
}
