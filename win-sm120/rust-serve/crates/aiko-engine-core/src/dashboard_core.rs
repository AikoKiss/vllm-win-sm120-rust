//! High-efficiency dashboard core: bounded log ring, fast OpenAI/Anthropic SSE
//! token delta parser, and 576-cell hex map builder.
//!
//! Ports the hot per-token/per-second paths of
//! `vllm/entrypoints/serve/aiko_dashboard/state.py`.

use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::VecDeque;
use std::sync::Mutex;

pub const MAP_CELLS: usize = 576;
pub const LOG_DEFAULT_MAX: usize = 2000;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogEntry {
    pub id: u64,
    pub t: f64,
    pub lvl: String,
    pub src: String,
    pub msg: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogSnapshot {
    pub instance_id: String,
    pub reset: bool,
    pub lines: Vec<LogEntry>,
    pub next: u64,
}

/// Thread-safe bounded log ring buffer with zero Python list scan overhead.
pub struct RustLogRing {
    pub instance_id: String,
    maxlen: usize,
    inner: Mutex<LogRingInner>,
}

struct LogRingInner {
    lines: VecDeque<LogEntry>,
    next_id: u64,
}

impl RustLogRing {
    pub fn new(instance_id: String, maxlen: usize) -> Self {
        let cap = maxlen.max(16);
        Self {
            instance_id,
            maxlen: cap,
            inner: Mutex::new(LogRingInner {
                lines: VecDeque::with_capacity(cap.min(2048)),
                next_id: 1,
            }),
        }
    }

    pub fn push(&self, level: &str, source: &str, msg: &str, timestamp: f64) -> u64 {
        let lvl = match level {
            "error" | "critical" | "fatal" => "err",
            "warning" | "warn" => "warn",
            "debug" => "debug",
            _ => "info",
        };
        let truncated_msg = truncate_chars(msg, 2000);
        let truncated_src = truncate_chars(source, 24);
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let id = guard.next_id;
        guard.next_id += 1;
        if guard.lines.len() >= self.maxlen {
            guard.lines.pop_front();
        }
        guard.lines.push_back(LogEntry {
            id,
            t: (timestamp * 1000.0).round() / 1000.0,
            lvl: lvl.to_string(),
            src: truncated_src,
            msg: truncated_msg,
        });
        id
    }

    pub fn since(&self, after: u64, limit: usize) -> (Vec<LogEntry>, u64) {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let last = guard.next_id - 1;
        if after == 0 {
            let skip = guard.lines.len().saturating_sub(limit);
            let out: Vec<LogEntry> = guard.lines.iter().skip(skip).cloned().collect();
            return (out, last);
        }
        let out: Vec<LogEntry> = guard
            .lines
            .iter()
            .filter(|e| e.id > after)
            .take(limit)
            .cloned()
            .collect();
        (out, last)
    }

    pub fn snapshot(
        &self,
        after: Option<u64>,
        limit: usize,
        instance: Option<&str>,
    ) -> LogSnapshot {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let reset = instance.is_some_and(|inst| !inst.is_empty() && inst != self.instance_id);
        let items: Vec<LogEntry> = match (after, reset) {
            (None, _) | (_, true) => {
                let skip = guard.lines.len().saturating_sub(limit);
                guard.lines.iter().skip(skip).cloned().collect()
            }
            (Some(a), false) => guard
                .lines
                .iter()
                .filter(|e| e.id > a)
                .take(limit)
                .cloned()
                .collect(),
        };
        LogSnapshot {
            instance_id: self.instance_id.clone(),
            reset,
            lines: items,
            next: guard.next_id - 1,
        }
    }
}

#[inline]
fn truncate_chars(s: &str, max_chars: usize) -> String {
    match s.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => s[..byte_idx].to_string(),
        None => s.to_string(),
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedSseDelta {
    pub content: Option<String>,
    pub reasoning: Option<String>,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
    pub has_usage: bool,
}

#[derive(Deserialize)]
struct SseUsageDetails {
    cached_tokens: Option<u64>,
}

#[derive(Deserialize)]
struct SseUsage {
    prompt_tokens: Option<u64>,
    input_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    output_tokens: Option<u64>,
    prompt_tokens_details: Option<SseUsageDetails>,
    cache_read_input_tokens: Option<u64>,
}

#[derive(Deserialize)]
struct SseChoiceDelta<'a> {
    #[serde(borrow)]
    content: Option<Cow<'a, str>>,
    #[serde(borrow)]
    reasoning_content: Option<Cow<'a, str>>,
    #[serde(borrow)]
    reasoning: Option<Cow<'a, str>>,
}

#[derive(Deserialize)]
struct SseChoice<'a> {
    #[serde(borrow)]
    delta: Option<SseChoiceDelta<'a>>,
}

#[derive(Deserialize)]
struct SseAnthropicDelta<'a> {
    #[serde(borrow)]
    thinking: Option<Cow<'a, str>>,
    #[serde(borrow)]
    text: Option<Cow<'a, str>>,
}

#[derive(Deserialize)]
struct SseFrame<'a> {
    #[serde(rename = "type", borrow)]
    event_type: Option<Cow<'a, str>>,
    usage: Option<SseUsage>,
    #[serde(borrow)]
    choices: Option<Vec<SseChoice<'a>>>,
    #[serde(borrow)]
    delta: Option<SseAnthropicDelta<'a>>,
}

/// Zero-DOM typed `serde_json` parser for OpenAI and Anthropic SSE `data: {...}` lines.
/// Returns `None` for non-data, empty, `[DONE]`, or invalid JSON lines.
pub fn parse_sse_data_line(line: &str) -> Option<ParsedSseDelta> {
    let payload = line.strip_prefix("data:")?.trim();
    if payload.is_empty() || payload == "[DONE]" {
        return None;
    }
    let frame: SseFrame<'_> = serde_json::from_str(payload).ok()?;

    let mut out = ParsedSseDelta::default();
    if let Some(usage) = frame.usage {
        out.has_usage = true;
        out.prompt_tokens = usage.prompt_tokens.or(usage.input_tokens);
        out.completion_tokens = usage.completion_tokens.or(usage.output_tokens);
        out.cached_tokens = usage
            .prompt_tokens_details
            .and_then(|d| d.cached_tokens)
            .or(usage.cache_read_input_tokens);
    }

    if let Some(delta) = frame
        .choices
        .and_then(|mut arr| arr.drain(..).next())
        .and_then(|c| c.delta)
    {
        if let Some(s) = delta.content {
            if !s.is_empty() {
                out.content = Some(s.into_owned());
            }
        }
        if let Some(s) = delta.reasoning_content.or(delta.reasoning) {
            if !s.is_empty() {
                out.reasoning = Some(s.into_owned());
            }
        }
    }

    // Anthropic SSE delta support
    if frame.event_type.as_deref() == Some("content_block_delta") {
        if let Some(delta) = frame.delta {
            if let Some(thinking) = delta.thinking {
                if !thinking.is_empty() {
                    out.reasoning = Some(thinking.into_owned());
                }
            } else if let Some(text) = delta.text {
                if !text.is_empty() {
                    out.content = Some(text.into_owned());
                }
            }
        }
    }

    Some(out)
}

/// Build the 576-cell hex map `(tiers, routed, recent)` matching `state.py`.
pub fn build_experts_hex_map(
    primary_frac: f64,
    multi_gpu: bool,
    active_rate: f64,
) -> (Vec<u8>, Vec<f64>, Vec<f64>) {
    let vram_cells = if multi_gpu {
        ((MAP_CELLS as f64) * primary_frac).round().max(1.0) as usize
    } else {
        MAP_CELLS
    };
    let pulse = active_rate.max(0.0);
    let mut tiers = Vec::with_capacity(MAP_CELLS);
    let mut routed = Vec::with_capacity(MAP_CELLS);
    let mut recent = Vec::with_capacity(MAP_CELLS);
    for i in 0..MAP_CELLS {
        tiers.push(u8::from(i >= vram_cells));
        let r = if pulse > 0.0 {
            let v = pulse * (0.25 + 0.75 * (((i * 37) % 19) as f64) / 18.0);
            (v * 100.0).round() / 100.0
        } else {
            0.0
        };
        routed.push(r);
        let rc = 1.0 + 3.0 * (((i * 13) % 7) as f64) / 6.0;
        recent.push((rc * 100.0).round() / 100.0);
    }
    (tiers, routed, recent)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_log_ring_bounds_and_snapshot() {
        let ring = RustLogRing::new("inst1".into(), 16);
        for i in 0..25 {
            ring.push("info", "vllm", &format!("msg {i}"), i as f64);
        }
        let (items, last) = ring.since(0, 10);
        assert_eq!(last, 25);
        assert_eq!(items.len(), 10);
        assert_eq!(items[0].id, 16);
        let snap = ring.snapshot(Some(20), 10, Some("other"));
        assert!(snap.reset);
        assert_eq!(snap.lines.len(), 10);
    }

    #[test]
    fn test_parse_openai_and_anthropic_sse() {
        let oai = r#"data: {"choices":[{"delta":{"content":"hello","reasoning_content":"think"}}],"usage":{"prompt_tokens":12,"completion_tokens":4,"prompt_tokens_details":{"cached_tokens":2}}}"#;
        let p = parse_sse_data_line(oai).unwrap();
        assert_eq!(p.content.as_deref(), Some("hello"));
        assert_eq!(p.reasoning.as_deref(), Some("think"));
        assert_eq!(p.prompt_tokens, Some(12));
        assert_eq!(p.completion_tokens, Some(4));
        assert_eq!(p.cached_tokens, Some(2));
        assert!(parse_sse_data_line("data: [DONE]").is_none());

        let ant = r#"data: {"type":"content_block_delta","delta":{"text":"world"}}"#;
        let pa = parse_sse_data_line(ant).unwrap();
        assert_eq!(pa.content.as_deref(), Some("world"));
    }

    #[test]
    fn test_hex_map_size() {
        let (t, r, rc) = build_experts_hex_map(0.85, true, 350.0);
        assert_eq!(t.len(), MAP_CELLS);
        assert_eq!(r.len(), MAP_CELLS);
        assert_eq!(rc.len(), MAP_CELLS);
        assert_eq!(t[0], 0);
        assert_eq!(t[MAP_CELLS - 1], 1);
    }
}
