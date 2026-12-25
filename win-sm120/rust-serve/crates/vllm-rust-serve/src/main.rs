//! Zero-Python native Rust HTTP/1.1 + SSE serving frontend and Aiko Super Inference Engine
//! dashboard (`vllm-rust-serve`).
//!
//! Runs strictly in native mode against the pure-Rust `aiko-infer` engine and standalone
//! `aiko_kernels.dll` (no proxy mode, no upstream Python backend, no PyTorch/LibTorch).

mod dashboard;
mod dev_telemetry;
mod telemetry;

use aiko_engine_core::sampler::SamplingParams;
use aiko_engine_core::tekken::{
    ChatContentPart, ChatMessage, ChatToolCall, MistralParsedEvent,
};
use aiko_infer::backend::{EngineLoadOpts, NativeOutputParser, NativeTokenizer};
use aiko_infer::ple::PleMode;
use aiko_infer::vision::PreprocessedImage;
use aiko_infer::AikoNativeEngine;
use base64::Engine as _;
use bytes::Bytes;
use dashboard::AikoDashboard;
use http_body_util::{combinators::BoxBody, BodyExt, Empty, Full, StreamBody};
use hyper::body::{Frame, Incoming};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode, Uri};
use hyper_util::rt::TokioIo;
use serde::Serialize;
use std::collections::VecDeque;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use vllm_cuda_rt::{query_nvml_clocks, query_wddm_memory};

type RespBody = BoxBody<Bytes, hyper::Error>;

struct Metrics {
    started_at: Instant,
    total_requests: AtomicU64,
    active_requests: AtomicU64,
    total_errors: AtomicU64,
    recent_ttft_ms: Mutex<VecDeque<f64>>,
}

impl Metrics {
    fn new() -> Self {
        Self {
            started_at: Instant::now(),
            total_requests: AtomicU64::new(0),
            active_requests: AtomicU64::new(0),
            total_errors: AtomicU64::new(0),
            recent_ttft_ms: Mutex::new(VecDeque::with_capacity(256)),
        }
    }

    fn record_ttft(&self, ms: f64) {
        if let Ok(mut q) = self.recent_ttft_ms.lock() {
            if q.len() >= 256 {
                q.pop_front();
            }
            q.push_back(ms);
        }
    }

    fn ttft_stats(&self) -> (Option<f64>, Option<f64>, Option<f64>) {
        let Ok(q) = self.recent_ttft_ms.lock() else {
            return (None, None, None);
        };
        let len = q.len();
        if len == 0 {
            return (None, None, None);
        }
        let last = q.back().copied();
        let mut buf = [0.0_f64; 256];
        let n = len.min(256);
        for (dst, &src) in buf[..n].iter_mut().zip(q.iter()) {
            *dst = src;
        }
        drop(q);
        let slice = &mut buf[..n];
        let cmp = |a: &f64, b: &f64| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal);
        let mid = n / 2;
        let p50 = Some(*slice.select_nth_unstable_by(mid, cmp).1);
        let p95_idx = ((n as f64) * 0.95) as usize;
        let p95_idx = p95_idx.min(n - 1);
        let p95 = Some(*slice.select_nth_unstable_by(p95_idx, cmp).1);
        (last, p50, p95)
    }
}

struct EngineLaunchDefaults {
    model_dir: PathBuf,
    kernels_dll: PathBuf,
    max_seq_len: usize,
    gpu_mem_util: f64,
    load_opts: EngineLoadOpts,
}

struct AppState {
    gpu_index: i32,
    served_model_name: Arc<tokio::sync::RwLock<String>>,
    metrics: Arc<Metrics>,
    dash: Arc<AikoDashboard>,
    native_engine: Arc<tokio::sync::RwLock<Option<Arc<AikoNativeEngine>>>>,
    load_lock: Arc<tokio::sync::Mutex<()>>,
    defaults: EngineLaunchDefaults,
}

fn unix_epoch_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn parse_stop_param(v: Option<&serde_json::Value>) -> Vec<String> {
    match v {
        Some(serde_json::Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .filter_map(|x| x.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .collect(),
        _ => Vec::new(),
    }
}

fn decode_image_url_bytes(url: &str) -> Result<Vec<u8>, String> {
    let trimmed = url.trim();
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let Some((meta, payload)) = rest.split_once(',') else {
            return Err("invalid data URI: missing comma".into());
        };
        if !meta.to_ascii_lowercase().contains(";base64") {
            return Err("unsupported data URI encoding (expected ;base64)".into());
        }
        let cleaned: String = payload.chars().filter(|c| !c.is_whitespace()).collect();
        return base64::engine::general_purpose::STANDARD
            .decode(cleaned)
            .map_err(|e| format!("invalid base64 image payload: {e}"));
    }
    if let Some(rest) = trimmed.strip_prefix("file://") {
        let path_str = rest
            .strip_prefix('/')
            .filter(|s| s.len() >= 2 && s.as_bytes()[1] == b':')
            .unwrap_or(rest);
        return std::fs::read(path_str)
            .map_err(|e| format!("failed to read file URI '{path_str}': {e}"));
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return Err(
            "remote http(s) image URLs are not fetched by native server; send data:image/...;base64,... or file:// path"
                .into(),
        );
    }
    std::fs::read(trimmed).map_err(|e| format!("failed to read local image '{trimmed}': {e}"))
}

fn parse_chat_messages_multimodal(
    req_json: &serde_json::Value,
    eng: &AikoNativeEngine,
) -> Result<(Vec<ChatMessage>, Vec<PreprocessedImage>, u64), String> {
    let mut msgs = Vec::new();
    let mut mm_images = Vec::new();
    let mut mm_salt: u64 = 0;
    let Some(arr) = req_json.get("messages").and_then(|v| v.as_array()) else {
        return Ok((msgs, mm_images, 0));
    };
    for m in arr {
        let role = m
            .get("role")
            .and_then(|x| x.as_str())
            .unwrap_or("user")
            .to_string();
        let mut content_parts: Vec<ChatContentPart> = Vec::new();
        let mut has_mm_part = false;
        let content = match m.get("content") {
            Some(serde_json::Value::Array(parts)) => {
                let mut text_acc = String::new();
                for p in parts {
                    let ptype = p.get("type").and_then(|x| x.as_str()).unwrap_or("");
                    if ptype == "image_url" || p.get("image_url").is_some() {
                        let url_opt = p
                            .get("image_url")
                            .and_then(|iu| iu.get("url").and_then(|u| u.as_str()).or_else(|| iu.as_str()));
                        let Some(url) = url_opt else {
                            return Err("image_url part missing 'url'".into());
                        };
                        let bytes = decode_image_url_bytes(url)?;
                        let pre = eng.preprocess_image(&bytes)?;
                        mm_salt = mm_salt
                            .wrapping_mul(0x100000001b3)
                            .wrapping_add(pre.content_hash ^ 0x9e3779b97f4a7c15);
                        content_parts.push(ChatContentPart::ImageTokens(pre.marker_tokens.clone()));
                        mm_images.push(pre);
                        has_mm_part = true;
                    } else if let Some(t) = p.get("text").and_then(|x| x.as_str()) {
                        text_acc.push_str(t);
                        content_parts.push(ChatContentPart::Text(t.to_string()));
                    }
                }
                text_acc
            }
            other => extract_openai_content_text(other),
        };
        if !has_mm_part {
            content_parts.clear();
        }
        let reasoning_content = m
            .get("reasoning_content")
            .or_else(|| m.get("reasoning"))
            .and_then(|x| x.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string());
        let tool_call_id = m
            .get("tool_call_id")
            .and_then(|x| x.as_str())
            .map(|s| s.to_string());
        let tool_calls = m
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .map(|tcs| {
                tcs.iter()
                    .filter_map(|tc| {
                        let func = tc.get("function")?;
                        let name = func.get("name").and_then(|x| x.as_str())?.to_string();
                        let arguments = match func.get("arguments") {
                            Some(serde_json::Value::String(s)) => s.clone(),
                            Some(other) => other.to_string(),
                            None => "{}".to_string(),
                        };
                        let id = tc
                            .get("id")
                            .and_then(|x| x.as_str())
                            .unwrap_or("")
                            .to_string();
                        Some(ChatToolCall {
                            id,
                            name,
                            arguments,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        msgs.push(ChatMessage {
            role,
            content,
            content_parts,
            reasoning_content,
            tool_calls,
            tool_call_id,
        });
    }
    Ok((msgs, mm_images, mm_salt))
}

#[allow(dead_code)]
fn parse_chat_messages_json(req_json: &serde_json::Value) -> Vec<ChatMessage> {
    req_json
        .get("messages")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .map(|m| {
                    let role = m
                        .get("role")
                        .and_then(|x| x.as_str())
                        .unwrap_or("user")
                        .to_string();
                    let content = extract_openai_content_text(m.get("content"));
                    let reasoning_content = m
                        .get("reasoning_content")
                        .or_else(|| m.get("reasoning"))
                        .and_then(|x| x.as_str())
                        .filter(|s| !s.is_empty())
                        .map(|s| s.to_string());
                    let tool_call_id = m
                        .get("tool_call_id")
                        .and_then(|x| x.as_str())
                        .map(|s| s.to_string());
                    let tool_calls = m
                        .get("tool_calls")
                        .and_then(|v| v.as_array())
                        .map(|tcs| {
                            tcs.iter()
                                .filter_map(|tc| {
                                    let func = tc.get("function")?;
                                    let name = func.get("name").and_then(|x| x.as_str())?.to_string();
                                    let arguments = match func.get("arguments") {
                                        Some(serde_json::Value::String(s)) => s.clone(),
                                        Some(other) => other.to_string(),
                                        None => "{}".to_string(),
                                    };
                                    let id = tc
                                        .get("id")
                                        .and_then(|x| x.as_str())
                                        .unwrap_or("")
                                        .to_string();
                                    Some(ChatToolCall {
                                        id,
                                        name,
                                        arguments,
                                    })
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    ChatMessage {
                        role,
                        content,
                        content_parts: Vec::new(),
                        reasoning_content,
                        tool_calls,
                        tool_call_id,
                    }
                })
                .collect()
        })
        .unwrap_or_default()
}

fn parse_token_id_array(arr: &[serde_json::Value], vocab_size: usize) -> Result<Vec<u32>, String> {
    let mut ids = Vec::with_capacity(arr.len());
    for (idx, x) in arr.iter().enumerate() {
        let Some(v) = x.as_u64() else {
            return Err(format!(
                "invalid token ID at index {idx}: expected non-negative integer"
            ));
        };
        if v >= vocab_size as u64 {
            return Err(format!(
                "token ID {v} at index {idx} out of range (vocab_size={vocab_size})"
            ));
        }
        ids.push(v as u32);
    }
    Ok(ids)
}

fn parse_completion_prompts(
    req_json: &serde_json::Value,
    eng: &AikoNativeEngine,
    add_special: bool,
) -> Result<(Vec<Vec<u32>>, Vec<String>), String> {
    match req_json.get("prompt") {
        Some(serde_json::Value::String(s)) => {
            let toks = if s.is_empty() {
                Vec::new()
            } else {
                eng.tokenizer.encode(s, add_special, false)
            };
            Ok((vec![toks], vec![s.clone()]))
        }
        Some(serde_json::Value::Array(arr)) if !arr.is_empty() => {
            if arr[0].is_number() {
                let ids = parse_token_id_array(arr, eng.vocab_size)?;
                let txt = eng.tokenizer.decode(&ids, false);
                Ok((vec![ids], vec![txt]))
            } else {
                if arr.len() > 64 {
                    return Err(format!("too many prompts ({} > 64)", arr.len()));
                }
                let mut toks_list = Vec::with_capacity(arr.len());
                let mut txts_list = Vec::with_capacity(arr.len());
                for item in arr {
                    if let Some(s) = item.as_str() {
                        let toks = if s.is_empty() {
                            Vec::new()
                        } else {
                            eng.tokenizer.encode(s, add_special, false)
                        };
                        toks_list.push(toks);
                        txts_list.push(s.to_string());
                    } else if let Some(sub) = item.as_array() {
                        let ids = parse_token_id_array(sub, eng.vocab_size)?;
                        txts_list.push(eng.tokenizer.decode(&ids, false));
                        toks_list.push(ids);
                    } else {
                        return Err(
                            "each element of prompt array must be a string or token-ID array"
                                .into(),
                        );
                    }
                }
                if toks_list.is_empty() {
                    return Err("prompt array must not be empty".into());
                }
                Ok((toks_list, txts_list))
            }
        }
        Some(serde_json::Value::Array(_)) => Err("prompt array must not be empty".into()),
        Some(serde_json::Value::Null) | None => Ok((vec![Vec::new()], vec![String::new()])),
        Some(_) => Err("prompt must be a string, token-ID array, or array of prompts".into()),
    }
}

fn validate_sampling_params(
    temperature: f32,
    top_p: f32,
    min_p: f32,
    presence_penalty: f32,
    frequency_penalty: f32,
    repetition_penalty: f32,
) -> Result<(), String> {
    if !temperature.is_finite() || temperature < 0.0 {
        return Err("temperature must be a finite number >= 0.0".into());
    }
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err("top_p must be a finite number in (0.0, 1.0]".into());
    }
    if !min_p.is_finite() || !(0.0..=1.0).contains(&min_p) {
        return Err("min_p must be a finite number in [0.0, 1.0]".into());
    }
    if !repetition_penalty.is_finite() || repetition_penalty <= 0.0 {
        return Err("repetition_penalty must be a finite number > 0.0".into());
    }
    if !presence_penalty.is_finite() || !frequency_penalty.is_finite() {
        return Err("presence_penalty and frequency_penalty must be finite numbers".into());
    }
    Ok(())
}

fn format_prompt_logprobs_json(
    tok: &NativeTokenizer,
    prompt_tokens: &[u32],
    rows: &[Option<aiko_infer::model::PromptLogprobRow>],
) -> serde_json::Value {
    let mut arr = Vec::with_capacity(prompt_tokens.len());
    for (i, &tid) in prompt_tokens.iter().enumerate() {
        if i == 0 {
            arr.push(serde_json::Value::Null);
            continue;
        }
        let Some(Some(row)) = rows.get(i) else {
            arr.push(serde_json::Value::Null);
            continue;
        };
        let mut obj = serde_json::Map::new();
        for (rk, &(cid, clp)) in row.top_k.iter().enumerate() {
            let decoded = tok.id_to_piece(cid);
            obj.insert(
                cid.to_string(),
                serde_json::json!({
                    "logprob": clp,
                    "rank": rk + 1,
                    "decoded_token": decoded,
                }),
            );
        }
        // Always include the actual prompt token with its exact logprob and rank.
        let t_key = tid.to_string();
        if !obj.contains_key(&t_key) {
            obj.insert(
                t_key,
                serde_json::json!({
                    "logprob": row.target_logprob,
                    "rank": row.target_rank,
                    "decoded_token": tok.id_to_piece(tid),
                }),
            );
        }
        arr.push(serde_json::Value::Object(obj));
    }
    serde_json::Value::Array(arr)
}

async fn unload_active_engine(state: &AppState) -> bool {
    let maybe_eng = {
        let mut g = state.native_engine.write().await;
        g.take()
    };
    if let Some(eng) = maybe_eng {
        state.dash.set_model_unloaded();
        // Wait up to 30s for any in-flight request handles to drop before destroying CUDA context.
        let deadline = Instant::now() + Duration::from_secs(30);
        while Arc::strong_count(&eng) > 1 && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        tokio::task::spawn_blocking(move || {
            eng.shutdown();
            drop(eng);
        })
        .await
        .ok();
        true
    } else {
        false
    }
}

#[derive(Serialize)]
struct RustStatusResponse {
    server: &'static str,
    mode: &'static str,
    uptime_secs: f64,
    total_requests: u64,
    active_requests: u64,
    total_errors: u64,
    ttft_ms_last: Option<f64>,
    ttft_ms_p50: Option<f64>,
    ttft_ms_p95: Option<f64>,
    wddm: WddmJson,
    nvml: NvmlJson,
    stream_sync: StreamSyncJson,
    cutile: CutileJson,
}

#[derive(Serialize)]
struct StreamSyncJson {
    mode: &'static str,
    sm_arch: u32,
    cluster_launch: bool,
}

#[derive(Serialize)]
struct CutileJson {
    feature_enabled: bool,
    available: bool,
    tileiras_path: Option<String>,
    tileiras_version: Option<String>,
    bytecode_version: Option<String>,
    cache_dir: Option<String>,
}

#[derive(Serialize)]
struct WddmJson {
    status: i32,
    local_budget_gib: f64,
    local_usage_gib: f64,
    shared_sysmem_budget_gib: f64,
    shared_sysmem_usage_gib: f64,
    gpu_va_bits: u32,
}

#[derive(Serialize)]
struct NvmlJson {
    status: i32,
    graphics_mhz: u32,
    sm_mhz: u32,
    mem_mhz: u32,
    max_graphics_mhz: u32,
    max_mem_mhz: u32,
    pstate: u32,
    power_watts: f64,
    temp_c: u32,
    graphics_offset_mhz: i32,
    mem_offset_mhz: i32,
}

fn full_bytes(
    status: StatusCode,
    bytes: Vec<u8>,
    content_type: &'static str,
    cache: Option<&'static str>,
) -> Response<RespBody> {
    let mut resp = Response::new(
        Full::new(Bytes::from(bytes))
            .map_err(|never| match never {})
            .boxed(),
    );
    *resp.status_mut() = status;
    resp.headers_mut().insert(
        hyper::header::CONTENT_TYPE,
        hyper::header::HeaderValue::from_static(content_type),
    );
    if let Some(cc) = cache {
        resp.headers_mut().insert(
            hyper::header::CACHE_CONTROL,
            hyper::header::HeaderValue::from_static(cc),
        );
    }
    resp.headers_mut().insert(
        "x-served-by",
        hyper::header::HeaderValue::from_static("vllm-rust-serve"),
    );
    resp
}

fn full_json(status: StatusCode, body: String) -> Response<RespBody> {
    full_bytes(status, body.into_bytes(), "application/json", None)
}

fn empty_resp(status: StatusCode) -> Response<RespBody> {
    let mut resp = Response::new(Empty::new().map_err(|never| match never {}).boxed());
    *resp.status_mut() = status;
    resp.headers_mut().insert(
        "x-served-by",
        hyper::header::HeaderValue::from_static("vllm-rust-serve"),
    );
    resp
}

fn push_json_escaped(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
}

fn format_native_sse_chunk(
    rid: &str,
    model_id: &str,
    is_chat: bool,
    text: &str,
    finish_reason: Option<&str>,
) -> String {
    let mut s = String::with_capacity(192 + rid.len() + model_id.len() + text.len());
    s.push_str("data: {\"id\":\"");
    push_json_escaped(&mut s, rid);
    s.push_str(if is_chat {
        "\",\"object\":\"chat.completion.chunk\",\"model\":\""
    } else {
        "\",\"object\":\"text_completion\",\"model\":\""
    });
    push_json_escaped(&mut s, model_id);
    s.push_str(if is_chat {
        "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\""
    } else {
        "\",\"choices\":[{\"index\":0,\"text\":\""
    });
    push_json_escaped(&mut s, text);
    s.push_str(if is_chat {
        "\"},\"finish_reason\":"
    } else {
        "\",\"finish_reason\":"
    });
    match finish_reason {
        Some(fr) => {
            s.push('"');
            s.push_str(fr);
            s.push('"');
        }
        None => s.push_str("null"),
    }
    s.push_str("}]}\n\n");
    s
}

fn format_native_chat_delta_sse(rid: &str, model_id: &str, field: &str, text: &str) -> String {
    let mut s = String::with_capacity(192 + rid.len() + model_id.len() + field.len() + text.len());
    s.push_str("data: {\"id\":\"");
    push_json_escaped(&mut s, rid);
    s.push_str("\",\"object\":\"chat.completion.chunk\",\"model\":\"");
    push_json_escaped(&mut s, model_id);
    s.push_str("\",\"choices\":[{\"index\":0,\"delta\":{\"");
    s.push_str(field);
    s.push_str("\":\"");
    push_json_escaped(&mut s, text);
    s.push_str("\"},\"finish_reason\":null}]}\n\n");
    s
}

fn format_native_chat_tool_start_sse(
    rid: &str,
    model_id: &str,
    index: usize,
    id: &str,
    name: &str,
) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(256 + rid.len() + model_id.len() + id.len() + name.len());
    s.push_str("data: {\"id\":\"");
    push_json_escaped(&mut s, rid);
    s.push_str("\",\"object\":\"chat.completion.chunk\",\"model\":\"");
    push_json_escaped(&mut s, model_id);
    let _ = write!(
        s,
        "\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{index},\"id\":\""
    );
    push_json_escaped(&mut s, id);
    s.push_str("\",\"type\":\"function\",\"function\":{\"name\":\"");
    push_json_escaped(&mut s, name);
    s.push_str("\",\"arguments\":\"\"}}]},\"finish_reason\":null}]}\n\n");
    s
}

fn format_native_chat_tool_args_sse(
    rid: &str,
    model_id: &str,
    index: usize,
    args_delta: &str,
) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(224 + rid.len() + model_id.len() + args_delta.len());
    s.push_str("data: {\"id\":\"");
    push_json_escaped(&mut s, rid);
    s.push_str("\",\"object\":\"chat.completion.chunk\",\"model\":\"");
    push_json_escaped(&mut s, model_id);
    let _ = write!(s, "\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{index},\"function\":{{\"arguments\":\"");
    push_json_escaped(&mut s, args_delta);
    s.push_str("\"}}]},\"finish_reason\":null}]}\n\n");
    s
}

fn format_native_chat_finish_sse(rid: &str, model_id: &str, finish_reason: &str) -> String {
    let mut s = String::with_capacity(192 + rid.len() + model_id.len() + finish_reason.len());
    s.push_str("data: {\"id\":\"");
    push_json_escaped(&mut s, rid);
    s.push_str("\",\"object\":\"chat.completion.chunk\",\"model\":\"");
    push_json_escaped(&mut s, model_id);
    s.push_str("\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"");
    push_json_escaped(&mut s, finish_reason);
    s.push_str("\"}]}\n\n");
    s
}

fn extract_openai_content_text(v: Option<&serde_json::Value>) -> String {
    match v {
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(serde_json::Value::Array(arr)) => {
            let mut out = String::new();
            for item in arr {
                if let Some(s) = item.as_str() {
                    out.push_str(s);
                } else if item
                    .get("type")
                    .and_then(|t| t.as_str())
                    .is_none_or(|t| t == "text")
                {
                    if let Some(t) = item.get("text").and_then(|t| t.as_str()) {
                        out.push_str(t);
                    }
                }
            }
            out
        }
        _ => String::new(),
    }
}

fn format_native_sse_usage(
    rid: &str,
    model_id: &str,
    is_chat: bool,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(256 + rid.len() + model_id.len());
    s.push_str("data: {\"id\":\"");
    push_json_escaped(&mut s, rid);
    s.push_str(if is_chat {
        "\",\"object\":\"chat.completion.chunk\",\"model\":\""
    } else {
        "\",\"object\":\"text_completion\",\"model\":\""
    });
    push_json_escaped(&mut s, model_id);
    let _ = write!(
        s,
        "\",\"choices\":[],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}}}}}\n\n",
        prompt_tokens,
        completion_tokens,
        prompt_tokens + completion_tokens,
        cached_tokens
    );
    s
}

fn sse_unbounded_stream_resp(
    rx: mpsc::UnboundedReceiver<Result<Frame<Bytes>, hyper::Error>>,
) -> Response<RespBody> {
    let body = StreamBody::new(tokio_stream::wrappers::UnboundedReceiverStream::new(rx)).boxed();
    let mut resp = Response::new(body);
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(
        hyper::header::CONTENT_TYPE,
        hyper::header::HeaderValue::from_static("text/event-stream"),
    );
    resp.headers_mut().insert(
        hyper::header::CACHE_CONTROL,
        hyper::header::HeaderValue::from_static("no-cache"),
    );
    resp.headers_mut().insert(
        "x-accel-buffering",
        hyper::header::HeaderValue::from_static("no"),
    );
    resp
}

fn sse_stream_resp(rx: mpsc::Receiver<Result<Frame<Bytes>, hyper::Error>>) -> Response<RespBody> {
    let body = StreamBody::new(ReceiverStream::new(rx)).boxed();
    let mut resp = Response::new(body);
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(
        hyper::header::CONTENT_TYPE,
        hyper::header::HeaderValue::from_static("text/event-stream"),
    );
    resp.headers_mut().insert(
        hyper::header::CACHE_CONTROL,
        hyper::header::HeaderValue::from_static("no-cache"),
    );
    resp.headers_mut().insert(
        "x-accel-buffering",
        hyper::header::HeaderValue::from_static("no"),
    );
    resp.headers_mut().insert(
        "x-served-by",
        hyper::header::HeaderValue::from_static("vllm-rust-serve"),
    );
    resp
}

struct ActiveGuard<'a>(&'a AtomicU64);

impl Drop for ActiveGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

fn query_param(uri: &Uri, key: &str) -> Option<String> {
    let q = uri.query()?;
    for pair in q.split('&') {
        let (k, v) = pair.split_once('=')?;
        if k == key {
            return Some(v.replace("%20", " ").replace("%2F", "/"));
        }
    }
    None
}

fn apply_cors_headers(
    resp: &mut Response<RespBody>,
    origin: Option<&str>,
    req_headers: Option<&str>,
) {
    let h = resp.headers_mut();
    let allow_origin = origin
        .filter(|o| !o.is_empty())
        .and_then(|o| hyper::header::HeaderValue::from_str(o).ok());
    if let Some(ov) = allow_origin {
        h.insert(hyper::header::ACCESS_CONTROL_ALLOW_ORIGIN, ov);
        h.insert(
            hyper::header::ACCESS_CONTROL_ALLOW_CREDENTIALS,
            hyper::header::HeaderValue::from_static("true"),
        );
        h.insert(
            hyper::header::VARY,
            hyper::header::HeaderValue::from_static(
                "Origin, Access-Control-Request-Method, Access-Control-Request-Headers",
            ),
        );
    } else {
        h.insert(
            hyper::header::ACCESS_CONTROL_ALLOW_ORIGIN,
            hyper::header::HeaderValue::from_static("*"),
        );
    }
    h.insert(
        hyper::header::ACCESS_CONTROL_ALLOW_METHODS,
        hyper::header::HeaderValue::from_static("GET, POST, PUT, DELETE, PATCH, OPTIONS"),
    );
    let allow_headers = req_headers
        .filter(|s| !s.is_empty())
        .and_then(|s| hyper::header::HeaderValue::from_str(s).ok())
        .unwrap_or_else(|| {
            hyper::header::HeaderValue::from_static(
                "Authorization, Content-Type, X-Requested-With, Accept, Cache-Control, x-api-key, anthropic-version",
            )
        });
    h.insert(hyper::header::ACCESS_CONTROL_ALLOW_HEADERS, allow_headers);
    h.insert(
        hyper::header::ACCESS_CONTROL_EXPOSE_HEADERS,
        hyper::header::HeaderValue::from_static("*"),
    );
    h.insert(
        "access-control-allow-private-network",
        hyper::header::HeaderValue::from_static("true"),
    );
    h.insert(
        hyper::header::ACCESS_CONTROL_MAX_AGE,
        hyper::header::HeaderValue::from_static("86400"),
    );
}

async fn handle_request(
    req: Request<Incoming>,
    state: Arc<AppState>,
) -> Result<Response<RespBody>, hyper::Error> {
    let origin = req
        .headers()
        .get(hyper::header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());
    let req_headers = req
        .headers()
        .get(hyper::header::ACCESS_CONTROL_REQUEST_HEADERS)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());
    if req.method() == Method::OPTIONS {
        let mut resp = empty_resp(StatusCode::NO_CONTENT);
        apply_cors_headers(&mut resp, origin.as_deref(), req_headers.as_deref());
        return Ok(resp);
    }
    let mut resp = handle_request_inner(req, state).await?;
    apply_cors_headers(&mut resp, origin.as_deref(), req_headers.as_deref());
    Ok(resp)
}

async fn handle_request_inner(
    req: Request<Incoming>,
    state: Arc<AppState>,
) -> Result<Response<RespBody>, hyper::Error> {
    let method = req.method().clone();
    let path = req.uri().path().to_string();

    // Native Rust status endpoint
    if method == Method::GET && (path == "/v1/rust/status" || path == "/rust/status") {
        let w = query_wddm_memory(state.gpu_index);
        let n = query_nvml_clocks(state.gpu_index.max(0) as u32);
        let (last, p50, p95) = state.metrics.ttft_stats();
        let gib = (1024.0_f64).powi(3);
        let (stream_mode, sm_arch, cluster_launch) = {
            let g = state.native_engine.read().await;
            match g.as_ref() {
                Some(eng) => (eng.stream_sync_mode, eng.sm_arch, eng.supports_cluster_launch),
                None => ("unloaded", 0, false),
            }
        };
        #[cfg(feature = "cutile")]
        let cutile_info = {
            let st = aiko_cutile::TileIrCompiler::probe_status();
            CutileJson {
                feature_enabled: true,
                available: st.available,
                tileiras_path: st.tileiras_path,
                tileiras_version: st.tileiras_version,
                bytecode_version: st.bytecode_version,
                cache_dir: Some(st.cache_dir),
            }
        };
        #[cfg(not(feature = "cutile"))]
        let cutile_info = CutileJson {
            feature_enabled: false,
            available: false,
            tileiras_path: None,
            tileiras_version: None,
            bytecode_version: None,
            cache_dir: None,
        };
        let payload = RustStatusResponse {
            server: "vllm-rust-serve/0.2.0",
            mode: "native",
            uptime_secs: state.metrics.started_at.elapsed().as_secs_f64(),
            total_requests: state.metrics.total_requests.load(Ordering::Relaxed),
            active_requests: state.metrics.active_requests.load(Ordering::Relaxed),
            total_errors: state.metrics.total_errors.load(Ordering::Relaxed),
            ttft_ms_last: last,
            ttft_ms_p50: p50,
            ttft_ms_p95: p95,
            wddm: WddmJson {
                status: w.status,
                local_budget_gib: w.local_budget_bytes as f64 / gib,
                local_usage_gib: w.local_usage_bytes as f64 / gib,
                shared_sysmem_budget_gib: w.non_local_budget_bytes as f64 / gib,
                shared_sysmem_usage_gib: w.non_local_usage_bytes as f64 / gib,
                gpu_va_bits: w.gpu_va_bits,
            },
            nvml: NvmlJson {
                status: n.status,
                graphics_mhz: n.graphics_mhz,
                sm_mhz: n.sm_mhz,
                mem_mhz: n.mem_mhz,
                max_graphics_mhz: n.max_graphics_mhz,
                max_mem_mhz: n.max_mem_mhz,
                pstate: n.pstate,
                power_watts: n.power_mw as f64 / 1000.0,
                temp_c: n.temp_c,
                graphics_offset_mhz: n.graphics_offset_mhz,
                mem_offset_mhz: n.mem_offset_mhz,
            },
            stream_sync: StreamSyncJson {
                mode: stream_mode,
                sm_arch,
                cluster_launch,
            },
            cutile: cutile_info,
        };
        let json = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".to_string());
        return Ok(full_json(StatusCode::OK, json));
    }

    // Native Rust Aiko Dashboard routes (ZERO Python shim!)
    if method == Method::GET {
        if matches!(
            path.as_str(),
            "/" | "/api-monitor" | "/dashboard" | "/console"
        ) {
            if let Some((bytes, mime)) = state
                .dash
                .safe_static_file(&state.dash.web_dir, "index.html")
            {
                return Ok(full_bytes(StatusCode::OK, bytes, mime, Some("no-cache")));
            }
            return Ok(full_json(
                StatusCode::NOT_FOUND,
                r#"{"error":{"message":"web/index.html not found; pass --web-dir"}}"#.into(),
            ));
        }
        if let Some(rel) = path.strip_prefix("/web/") {
            if let Some((bytes, mime)) = state.dash.safe_static_file(&state.dash.web_dir, rel) {
                return Ok(full_bytes(StatusCode::OK, bytes, mime, Some("no-cache")));
            }
            return Ok(full_json(
                StatusCode::NOT_FOUND,
                r#"{"error":{"message":"asset not found"}}"#.into(),
            ));
        }
        if let Some(rel) = path.strip_prefix("/fonts/") {
            let fdir = state.dash.web_dir.join("fonts");
            if let Some((bytes, mime)) = state.dash.safe_static_file(&fdir, rel) {
                return Ok(full_bytes(
                    StatusCode::OK,
                    bytes,
                    mime,
                    Some("public, max-age=86400"),
                ));
            }
            return Ok(full_json(
                StatusCode::NOT_FOUND,
                r#"{"error":{"message":"font not found"}}"#.into(),
            ));
        }
        match path.as_str() {
            "/status" => {
                state
                    .dash
                    .reconcile_http_active(state.metrics.active_requests.load(Ordering::Relaxed));
                return Ok(full_json(
                    StatusCode::OK,
                    state.dash.snapshot_json().to_string(),
                ));
            }
            "/props" => {
                return Ok(full_json(
                    StatusCode::OK,
                    state.dash.props_json().to_string(),
                ))
            }
            "/api/state/stream" => {
                let (tx, rx) = mpsc::channel(16);
                let dash = Arc::clone(&state.dash);
                let metrics_st = Arc::clone(&state.metrics);
                let mut b_rx = dash.state_tx.subscribe();
                tokio::spawn(async move {
                    dash.reconcile_http_active(metrics_st.active_requests.load(Ordering::Relaxed));
                    let init = format!("event: state\ndata: {}\n\n", dash.snapshot_json());
                    if tx.send(Ok(Frame::data(Bytes::from(init)))).await.is_err() {
                        return;
                    }
                    loop {
                        match tokio::time::timeout(Duration::from_secs(10), b_rx.recv()).await {
                            Ok(Ok(payload)) => {
                                let msg = format!("event: state\ndata: {payload}\n\n");
                                if tx.send(Ok(Frame::data(Bytes::from(msg)))).await.is_err() {
                                    break;
                                }
                            }
                            Err(_) => {
                                if tx
                                    .send(Ok(Frame::data(Bytes::from_static(b": heartbeat\n\n"))))
                                    .await
                                    .is_err()
                                {
                                    break;
                                }
                            }
                            Ok(Err(tokio::sync::broadcast::error::RecvError::Lagged(_))) => {
                                continue
                            }
                            Ok(Err(tokio::sync::broadcast::error::RecvError::Closed)) => break,
                        }
                    }
                });
                return Ok(sse_stream_resp(rx));
            }
            "/api/logs" => {
                let after = query_param(req.uri(), "after")
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(0);
                let limit = query_param(req.uri(), "limit")
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(300);
                return Ok(full_json(
                    StatusCode::OK,
                    state.dash.read_logs_since(after, limit).to_string(),
                ));
            }
            "/api/logs/stream" => {
                let mut cur_after =
                    query_param(req.uri(), "after").and_then(|s| s.parse::<u64>().ok());
                let limit = query_param(req.uri(), "limit")
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(300);
                let mut cur_inst = query_param(req.uri(), "instance");
                let (tx, rx) = mpsc::channel(16);
                let dash = Arc::clone(&state.dash);
                tokio::spawn(async move {
                    let mut first = true;
                    let mut last_hb = Instant::now();
                    loop {
                        let data = dash.read_logs_snapshot(cur_after, limit, cur_inst.as_deref());
                        let has_lines = data
                            .get("lines")
                            .and_then(|x| x.as_array())
                            .is_some_and(|a| !a.is_empty());
                        let is_reset = data.get("reset").and_then(|x| x.as_bool()).unwrap_or(false);
                        if first || has_lines || is_reset {
                            let msg = format!("event: logs\ndata: {data}\n\n");
                            if tx.send(Ok(Frame::data(Bytes::from(msg)))).await.is_err() {
                                break;
                            }
                            cur_after = data.get("next").and_then(|x| x.as_u64());
                            cur_inst = data
                                .get("instance_id")
                                .and_then(|x| x.as_str())
                                .map(|s| s.to_string());
                            first = false;
                            last_hb = Instant::now();
                        } else if last_hb.elapsed() >= Duration::from_secs(10) {
                            if tx
                                .send(Ok(Frame::data(Bytes::from_static(b": heartbeat\n\n"))))
                                .await
                                .is_err()
                            {
                                break;
                            }
                            last_hb = Instant::now();
                        }
                        tokio::time::sleep(Duration::from_millis(350)).await;
                    }
                });
                return Ok(sse_stream_resp(rx));
            }
            "/api/monitor" => {
                let id = query_param(req.uri(), "id");
                return match state.dash.monitor_json(id.as_deref()) {
                    Some(v) => Ok(full_json(StatusCode::OK, v.to_string())),
                    None => Ok(full_json(
                        StatusCode::NOT_FOUND,
                        r#"{"error":{"message":"request not found"}}"#.into(),
                    )),
                };
            }
            "/api/aiko/config" | "/api/salty/config" => {
                return Ok(full_json(
                    StatusCode::OK,
                    state.dash.config_json().to_string(),
                ));
            }
            "/api/bench/metrics" => {
                if let Some(eng) = state.native_engine.read().await.as_ref() {
                    state.dash.update_engine_telemetry(eng.telemetry_snapshot());
                }
                let bm = state.dash.get_bench_metrics();
                return Ok(full_json(
                    StatusCode::OK,
                    serde_json::to_string(&bm).unwrap_or_else(|_| "{}".into()),
                ));
            }
            "/api/aiko/ssd-budget" => {
                return Ok(full_json(
                    StatusCode::OK,
                    state.dash.ssd_budget_json().to_string(),
                ));
            }
            "/api/docs/search" => {
                let q = query_param(req.uri(), "q").unwrap_or_default();
                return Ok(full_json(
                    StatusCode::OK,
                    state.dash.search_docs(&q).to_string(),
                ));
            }
            "/api/docs/read" => {
                let p = query_param(req.uri(), "path").unwrap_or_default();
                return Ok(full_json(
                    StatusCode::OK,
                    state.dash.read_doc(&p).to_string(),
                ));
            }
            "/v1/dev/telemetry" | "/api/dev/telemetry" => {
                let lim = query_param(req.uri(), "limit")
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(120);
                return Ok(full_json(
                    StatusCode::OK,
                    state.dash.dev_telemetry.snapshot_json(lim).to_string(),
                ));
            }
            "/v1/dev/telemetry/export" | "/api/dev/telemetry/export" => {
                let w = query_wddm_memory(state.gpu_index);
                let n = query_nvml_clocks(state.gpu_index.max(0) as u32);
                let gib = 1024.0_f64.powi(3);
                let rust_st = serde_json::json!({
                    "uptime_secs": state.metrics.started_at.elapsed().as_secs_f64(),
                    "total_requests": state.metrics.total_requests.load(Ordering::Relaxed),
                    "active_requests": state.metrics.active_requests.load(Ordering::Relaxed),
                    "total_errors": state.metrics.total_errors.load(Ordering::Relaxed),
                    "wddm_local_gib": w.local_usage_bytes as f64 / gib,
                    "wddm_local_budget_gib": w.local_budget_bytes as f64 / gib,
                    "wddm_shared_gib": w.non_local_usage_bytes as f64 / gib,
                    "nvml_sm_mhz": n.sm_mhz,
                    "nvml_mem_mhz": n.mem_mhz,
                    "nvml_power_w": n.power_mw as f64 / 1000.0,
                    "nvml_temp_c": n.temp_c,
                    "nvml_graphics_offset_mhz": n.graphics_offset_mhz,
                    "nvml_mem_offset_mhz": n.mem_offset_mhz,
                });
                let bundle = state.dash.dev_telemetry.export_bundle_json(
                    state.dash.snapshot_json(),
                    rust_st,
                    state.dash.config_json(),
                );
                let bytes = serde_json::to_vec_pretty(&bundle).unwrap_or_else(|_| b"{}".to_vec());
                let mut resp = full_bytes(
                    StatusCode::OK,
                    bytes,
                    "application/json; charset=utf-8",
                    Some("no-store"),
                );
                if let Ok(hv) = hyper::header::HeaderValue::from_str(
                    "attachment; filename=\"aiko-dev-telemetry.json\"",
                ) {
                    resp.headers_mut()
                        .insert(hyper::header::CONTENT_DISPOSITION, hv);
                }
                return Ok(resp);
            }
            _ => {}
        }
    }

    if method == Method::POST {
        match path.as_str() {
            "/api/monitor/clear" => {
                return Ok(full_json(
                    StatusCode::OK,
                    state.dash.monitor_clear().to_string(),
                ));
            }
            "/api/totals-reset" => {
                return Ok(full_json(
                    StatusCode::OK,
                    state.dash.reset_totals().to_string(),
                ));
            }
            "/api/pricing" => {
                let collected = req.into_body().collect().await?.to_bytes();
                let val: serde_json::Value = serde_json::from_slice(&collected).unwrap_or_default();
                return Ok(full_json(
                    StatusCode::OK,
                    state.dash.update_pricing(&val).to_string(),
                ));
            }
            "/v1/dev/telemetry" | "/api/dev/telemetry" => {
                let collected = req.into_body().collect().await?.to_bytes();
                let val: serde_json::Value = if collected.is_empty() {
                    serde_json::json!({})
                } else {
                    match serde_json::from_slice(&collected) {
                        Ok(v) => v,
                        Err(e) => {
                            return Ok(full_json(
                                StatusCode::BAD_REQUEST,
                                serde_json::json!({"error": {"message": format!("invalid JSON: {e}")}})
                                    .to_string(),
                            ));
                        }
                    }
                };
                let prev_en = state.dash.dev_telemetry.is_enabled();
                let enabled = val.get("enabled").and_then(|x| x.as_bool());
                let clear = val.get("clear").and_then(|x| x.as_bool()).unwrap_or(false);
                let jsonl_opt = if val.get("jsonl_path").is_some() {
                    Some(
                        val.get("jsonl_path")
                            .and_then(|x| x.as_str())
                            .map(|s| s.trim())
                            .filter(|s| !s.is_empty())
                            .map(PathBuf::from),
                    )
                } else {
                    None
                };
                let badge = state
                    .dash
                    .dev_telemetry
                    .set_config(enabled, clear, jsonl_opt);
                let new_en = state.dash.dev_telemetry.is_enabled();
                if new_en != prev_en {
                    state.dash.log(
                        "info",
                        "dev",
                        if new_en {
                            "Developer telemetry ENABLED (capturing microsecond waterfalls, ITL jitter & anomaly checks)"
                        } else {
                            "Developer telemetry DISABLED (0 ns lock-free bypass active)"
                        },
                    );
                } else if clear {
                    state
                        .dash
                        .log("info", "dev", "Developer telemetry traces & anomalies cleared");
                }
                state.dash.notify_state_change();
                return Ok(full_json(
                    StatusCode::OK,
                    serde_json::json!({ "ok": true, "dev_telemetry": badge }).to_string(),
                ));
            }
            "/v1/dev/telemetry/clear" | "/api/dev/telemetry/clear" => {
                let badge = state.dash.dev_telemetry.clear();
                state
                    .dash
                    .log("info", "dev", "Developer telemetry traces & anomalies cleared");
                state.dash.notify_state_change();
                return Ok(full_json(
                    StatusCode::OK,
                    serde_json::json!({ "ok": true, "dev_telemetry": badge }).to_string(),
                ));
            }
            "/v1/load" => {
                let collected = req.into_body().collect().await?.to_bytes();
                let body: serde_json::Value = if collected.is_empty() {
                    serde_json::json!({})
                } else {
                    match serde_json::from_slice(&collected) {
                        Ok(v) => v,
                        Err(e) => {
                            return Ok(full_json(
                                StatusCode::BAD_REQUEST,
                                serde_json::json!({"error": {"message": format!("invalid JSON: {e}"), "type": "invalid_request_error"}})
                                    .to_string(),
                            ));
                        }
                    }
                };
                let _guard = state.load_lock.lock().await;
                let model_dir = body
                    .get("model_dir")
                    .or_else(|| body.get("model_path"))
                    .and_then(|x| x.as_str())
                    .map(PathBuf::from)
                    .unwrap_or_else(|| state.defaults.model_dir.clone());
                let req_model_name = body
                    .get("model_name")
                    .or_else(|| body.get("model"))
                    .and_then(|x| x.as_str())
                    .map(|s| s.to_string());
                let max_seq_len = body
                    .get("max_seq_len")
                    .or_else(|| body.get("max_model_len"))
                    .and_then(|x| x.as_u64())
                    .map(|v| (v as usize).clamp(2048, aiko_infer::model::MAX_BLOCKS_PER_SEQ * aiko_infer::model::KV_BLOCK_SIZE))
                    .unwrap_or(state.defaults.max_seq_len);
                let gpu_mem_util = body
                    .get("gpu_mem_util")
                    .or_else(|| body.get("gpu_memory_utilization"))
                    .and_then(|x| x.as_f64())
                    .unwrap_or(state.defaults.gpu_mem_util);
                if let Some(env_obj) = body.get("env").and_then(|x| x.as_object()) {
                    for (k, v) in env_obj {
                        if let Some(s) = v.as_str() {
                            if s.is_empty() {
                                std::env::remove_var(k);
                            } else {
                                std::env::set_var(k, s);
                            }
                        } else if v.is_null() {
                            std::env::remove_var(k);
                        } else {
                            std::env::set_var(k, v.to_string());
                        }
                    }
                }
                let def_opts = &state.defaults.load_opts;
                let disable_mtp = body
                    .get("disable_mtp")
                    .and_then(|x| x.as_bool())
                    .unwrap_or_else(|| {
                        std::env::var("AIKO_DISABLE_MTP")
                            .ok()
                            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                            .unwrap_or(def_opts.disable_mtp)
                    });
                let dflash_dir = body
                    .get("dflash_dir")
                    .and_then(|x| x.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(PathBuf::from)
                    .or_else(|| {
                        std::env::var("AIKO_DFLASH_DIR")
                            .ok()
                            .filter(|s| !s.trim().is_empty())
                            .map(PathBuf::from)
                    })
                    .or_else(|| def_opts.dflash_dir.clone());
                let ple_mode = body
                    .get("ple_mode")
                    .and_then(|x| x.as_str())
                    .map(PleMode::parse)
                    .unwrap_or_else(|| {
                        std::env::var("AIKO_PLE_MODE")
                            .ok()
                            .map(|s| PleMode::parse(&s))
                            .unwrap_or(def_opts.ple_mode)
                    });
                let ple_slab_dir = body
                    .get("ple_slab_dir")
                    .and_then(|x| x.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(PathBuf::from)
                    .or_else(|| {
                        std::env::var("AIKO_PLE_SLAB_DIR")
                            .ok()
                            .filter(|s| !s.trim().is_empty())
                            .map(PathBuf::from)
                    })
                    .or_else(|| def_opts.ple_slab_dir.clone());
                let lora_dir = body
                    .get("lora_dir")
                    .and_then(|x| x.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(PathBuf::from)
                    .or_else(|| {
                        std::env::var("AIKO_LORA_DIR")
                            .ok()
                            .filter(|s| !s.trim().is_empty())
                            .map(PathBuf::from)
                    })
                    .or_else(|| def_opts.lora_dir.clone());
                if !model_dir.exists() {
                    return Ok(full_json(
                        StatusCode::BAD_REQUEST,
                        serde_json::json!({"error": {"message": format!("model_dir not found: {:?}", model_dir)}}).to_string(),
                    ));
                }
                // Free any currently loaded engine first so GPU 0 VRAM is fully available.
                let _ = unload_active_engine(&state).await;
                let dll = state.defaults.kernels_dll.clone();
                let gpu_idx = state.gpu_index;
                let wddm_pre = query_wddm_memory(gpu_idx);
                let local_budget = (wddm_pre.status == 0 && wddm_pre.local_budget_bytes > 0)
                    .then_some(wddm_pre.local_budget_bytes);
                let t0 = Instant::now();
                let load_res = tokio::task::spawn_blocking(move || {
                    AikoNativeEngine::load_with_full_opts(
                        &model_dir,
                        &dll,
                        gpu_idx,
                        max_seq_len,
                        6144,
                        gpu_mem_util,
                        local_budget,
                        EngineLoadOpts {
                            disable_mtp,
                            dflash_dir,
                            ple_mode,
                            ple_slab_dir,
                            lora_dir,
                        },
                    )
                })
                .await;
                return match load_res {
                    Ok(Ok(eng)) => {
                        let secs = t0.elapsed().as_secs_f64();
                        let mname = req_model_name.unwrap_or_else(|| eng.model_name.clone());
                        let kv_toks = eng.total_kv_slots;
                        let eff_ctx = eng.max_seq_len;
                        let vis = eng.has_vision;
                        let mem_info = eng.mem_info.clone();
                        let init_snap = eng.telemetry_snapshot();
                        {
                            let mut nm = state.served_model_name.write().await;
                            *nm = mname.clone();
                        }
                        {
                            let mut g = state.native_engine.write().await;
                            *g = Some(eng);
                        }
                        state
                            .dash
                            .set_engine_profile(&mname, eff_ctx as u64, vis, mem_info, init_snap);
                        state.dash.log(
                            "info",
                            "aiko",
                            &format!("Loaded {mname} in {secs:.1}s (kv_tokens={kv_toks}, vision={vis})"),
                        );
                        Ok(full_json(
                            StatusCode::OK,
                            serde_json::json!({
                                "ok": true,
                                "model": mname,
                                "load_secs": secs,
                                "max_seq_len": eff_ctx,
                                "kv_tokens": kv_toks,
                                "vision": vis
                            })
                            .to_string(),
                        ))
                    }
                    Ok(Err(e)) => Ok(full_json(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        serde_json::json!({"error": {"message": e}}).to_string(),
                    )),
                    Err(e) => Ok(full_json(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        serde_json::json!({"error": {"message": e.to_string()}}).to_string(),
                    )),
                };
            }
            "/v1/unload" => {
                let _guard = state.load_lock.lock().await;
                let was_loaded = unload_active_engine(&state).await;
                state.dash.log(
                    "info",
                    "aiko",
                    if was_loaded {
                        "Model unloaded; GPU 0 VRAM released."
                    } else {
                        "Unload requested (no model was loaded)."
                    },
                );
                return Ok(full_json(
                    StatusCode::OK,
                    serde_json::json!({"ok": true, "unloaded": was_loaded}).to_string(),
                ));
            }
            _ => {}
        }
    }

    // Pure-Rust native inference endpoints (zero Python, zero proxy).
    if method == Method::GET && path == "/health" {
        return Ok(empty_resp(StatusCode::OK));
    }
    if method == Method::GET && path == "/version" {
        return Ok(full_json(
            StatusCode::OK,
            r#"{"version":"0.34.0-aiko-rust-native"}"#.to_string(),
        ));
    }
    let current_eng_opt = { state.native_engine.read().await.clone() };
    let served_model_name = { state.served_model_name.read().await.clone() };
    if method == Method::GET && path == "/v1/models" {
        let data = if let Some(ref eng) = current_eng_opt {
            vec![serde_json::json!({
                "id": served_model_name,
                "object": "model",
                "owned_by": "aiko-super-inference-engine-rust",
                "max_model_len": eng.max_seq_len
            })]
        } else {
            Vec::new()
        };
        let body = serde_json::json!({
            "object": "list",
            "data": data
        })
        .to_string();
        return Ok(full_json(StatusCode::OK, body));
    }
    let Some(eng_owned) = current_eng_opt else {
        return Ok(full_json(
            StatusCode::SERVICE_UNAVAILABLE,
            r#"{"error":{"message":"No model is currently loaded. Call POST /v1/load first.","type":"server_error","code":"model_unloaded"}}"#.to_string(),
        ));
    };
    let eng = &eng_owned;
    {
        if method == Method::GET && path == "/metrics" {
            let snap = eng.telemetry_snapshot();
            let kv_pct = if snap.kv_blocks_total > 0 {
                (snap.kv_blocks_used as f64) / (snap.kv_blocks_total as f64)
            } else {
                0.0
            };
            let body = format!(
                "# TYPE vllm:prefix_cache_hits_total counter\n\
vllm:prefix_cache_hits_total {}\n\
# TYPE vllm:prefix_cache_queries_total counter\n\
vllm:prefix_cache_queries_total {}\n\
# TYPE vllm:spec_decode_num_drafts_total counter\n\
vllm:spec_decode_num_drafts_total {}\n\
# TYPE vllm:spec_decode_num_draft_tokens_total counter\n\
vllm:spec_decode_num_draft_tokens_total {}\n\
# TYPE vllm:spec_decode_num_accepted_tokens_total counter\n\
vllm:spec_decode_num_accepted_tokens_total {}\n\
# TYPE vllm:num_requests_running gauge\n\
vllm:num_requests_running {}\n\
# TYPE vllm:num_requests_waiting gauge\n\
vllm:num_requests_waiting {}\n\
# TYPE vllm:kv_cache_usage_perc gauge\n\
vllm:kv_cache_usage_perc {:.6}\n\
# TYPE vllm:dynamic_mtp_k gauge\n\
vllm:dynamic_mtp_k {}\n",
                snap.prefix_cache_hits,
                snap.prefix_cache_queries,
                snap.spec_drafts,
                snap.spec_draft_tokens,
                snap.spec_accepted_tokens,
                snap.num_requests_running,
                snap.num_requests_waiting,
                kv_pct,
                snap.dynamic_mtp_k,
            );
            return Ok(full_bytes(
                StatusCode::OK,
                body.into_bytes(),
                "text/plain; version=0.0.4; charset=utf-8",
                None,
            ));
        }
        if method == Method::POST
            && (path == "/v1/tokenize"
                || path == "/v1/detokenize"
                || path == "/v1/chat/completions/render"
                || path == "/v1/completions/render")
        {
            let raw = req.into_body().collect().await?.to_bytes();
            let req_json: serde_json::Value = match serde_json::from_slice(&raw) {
                Ok(v) => v,
                Err(e) => {
                    return Ok(full_json(
                        StatusCode::BAD_REQUEST,
                        serde_json::json!({"error": {"message": format!("invalid JSON: {e}"), "type": "invalid_request_error"}})
                            .to_string(),
                    ));
                }
            };
            if path == "/v1/detokenize" {
                let ids = match req_json.get("tokens").and_then(|v| v.as_array()) {
                    Some(a) => match parse_token_id_array(a, eng.vocab_size) {
                        Ok(v) => v,
                        Err(e) => {
                            return Ok(full_json(
                                StatusCode::BAD_REQUEST,
                                serde_json::json!({"error": {"message": e, "type": "invalid_request_error"}})
                                    .to_string(),
                            ));
                        }
                    },
                    None => Vec::new(),
                };
                let prompt = eng.tokenizer.decode(&ids, false);
                return Ok(full_json(
                    StatusCode::OK,
                    serde_json::json!({"prompt": prompt}).to_string(),
                ));
            }
            let add_special = req_json
                .get("add_special_tokens")
                .and_then(|x| x.as_bool())
                .unwrap_or(true);
            let is_chat_render = path == "/v1/chat/completions/render"
                || (path == "/v1/tokenize" && req_json.get("messages").is_some());
            let token_ids = if is_chat_render {
                let (msgs, _, _) = match parse_chat_messages_multimodal(&req_json, eng) {
                    Ok(v) => v,
                    Err(e) => {
                        return Ok(full_json(
                            StatusCode::BAD_REQUEST,
                            serde_json::json!({"error": {"message": e, "type": "invalid_request_error"}})
                                .to_string(),
                        ));
                    }
                };
                let tools_json = req_json
                    .get("tools")
                    .and_then(|v| v.as_array())
                    .filter(|a| !a.is_empty())
                    .map(|a| serde_json::to_string(a).unwrap_or_default());
                let enable_thinking = req_json
                    .get("chat_template_kwargs")
                    .and_then(|o| o.get("enable_thinking"))
                    .and_then(|x| x.as_bool());
                let reasoning_effort = req_json
                    .get("reasoning_effort")
                    .and_then(|x| x.as_str())
                    .or_else(|| {
                        req_json
                            .get("reasoning")
                            .and_then(|o| o.get("effort"))
                            .and_then(|x| x.as_str())
                    });
                eng.encode_chat_full(&msgs, tools_json.as_deref(), reasoning_effort, enable_thinking)
            } else {
                match parse_completion_prompts(&req_json, eng, add_special) {
                    Ok((plist, _)) => plist.into_iter().next().unwrap_or_default(),
                    Err(e) => {
                        return Ok(full_json(
                            StatusCode::BAD_REQUEST,
                            serde_json::json!({"error": {"message": e, "type": "invalid_request_error"}})
                                .to_string(),
                        ));
                    }
                }
            };
            if path == "/v1/tokenize" {
                return Ok(full_json(
                    StatusCode::OK,
                    serde_json::json!({
                        "count": token_ids.len(),
                        "max_model_len": eng.max_seq_len,
                        "tokens": token_ids,
                    })
                    .to_string(),
                ));
            }
            let avail = eng.max_seq_len.saturating_sub(token_ids.len()).max(1);
            let max_tokens = req_json
                .get("max_tokens")
                .or_else(|| req_json.get("max_completion_tokens"))
                .and_then(|x| x.as_u64())
                .map(|v| (v as usize).min(avail))
                .unwrap_or_else(|| avail.clamp(1, 32768));
            let rid = format!(
                "{}-{}",
                if is_chat_render { "chatcmpl" } else { "cmpl" },
                unix_epoch_secs()
            );
            let resp = serde_json::json!({
                "request_id": rid,
                "token_ids": token_ids,
                "model": served_model_name,
                "stream": req_json.get("stream").and_then(|x| x.as_bool()).unwrap_or(false),
                "return_token_ids": req_json.get("return_token_ids").and_then(|x| x.as_bool()).unwrap_or(false),
                "sampling_params": {
                    "temperature": req_json.get("temperature").and_then(|x| x.as_f64()).unwrap_or(1.0),
                    "top_p": req_json.get("top_p").and_then(|x| x.as_f64()).unwrap_or(1.0),
                    "top_k": req_json.get("top_k").and_then(|x| x.as_i64()).unwrap_or(-1),
                    "min_p": req_json.get("min_p").and_then(|x| x.as_f64()).unwrap_or(0.0),
                    "presence_penalty": req_json.get("presence_penalty").and_then(|x| x.as_f64()).unwrap_or(0.0),
                    "frequency_penalty": req_json.get("frequency_penalty").and_then(|x| x.as_f64()).unwrap_or(0.0),
                    "repetition_penalty": req_json.get("repetition_penalty").and_then(|x| x.as_f64()).unwrap_or(1.0),
                    "max_tokens": max_tokens,
                    "stop": parse_stop_param(req_json.get("stop")),
                    "seed": req_json.get("seed").cloned().unwrap_or(serde_json::Value::Null),
                }
            });
            return Ok(full_json(StatusCode::OK, resp.to_string()));
        }
        if method == Method::POST && (path == "/v1/completions" || path == "/v1/chat/completions") {
            let req_t0 = Instant::now();
            let dev_on = state.dash.dev_telemetry.is_enabled();
            state.metrics.total_requests.fetch_add(1, Ordering::Relaxed);
            let prev_active = state
                .metrics
                .active_requests
                .fetch_add(1, Ordering::Relaxed);
            let is_chat = path == "/v1/chat/completions";
            let raw = match req.into_body().collect().await {
                Ok(b) => b.to_bytes(),
                Err(e) => {
                    state
                        .metrics
                        .active_requests
                        .fetch_sub(1, Ordering::Relaxed);
                    state.metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                    return Err(e);
                }
            };
            let req_json: serde_json::Value = match serde_json::from_slice(&raw) {
                Ok(v) => v,
                Err(e) => {
                    state
                        .metrics
                        .active_requests
                        .fetch_sub(1, Ordering::Relaxed);
                    state.metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                    if dev_on {
                        let msg = format!("invalid JSON: {e}");
                        for w in state.dash.dev_telemetry.record_early_error(
                            "bad-json",
                            &path,
                            &served_model_name,
                            400,
                            &msg,
                            req_t0.elapsed().as_secs_f64() * 1000.0,
                        ) {
                            state.dash.log("warn", "dev", &w);
                        }
                        state.dash.notify_state_change();
                    }
                    return Ok(full_json(
                        StatusCode::BAD_REQUEST,
                        serde_json::json!({"error": {"message": format!("invalid JSON: {e}"), "type": "invalid_request_error"}})
                            .to_string(),
                    ));
                }
            };
            let http_parse_us = if dev_on {
                req_t0.elapsed().as_micros() as u64
            } else {
                0
            };
            let rid = state.dash.begin_request_with_raw(&path, &raw, &req_json);
            let stream = req_json
                .get("stream")
                .and_then(|x| x.as_bool())
                .unwrap_or(false);
            let include_usage = req_json
                .get("stream_options")
                .and_then(|o| o.get("include_usage"))
                .and_then(|x| x.as_bool())
                .unwrap_or(false);
            let enable_thinking = req_json
                .get("chat_template_kwargs")
                .and_then(|o| o.get("enable_thinking"))
                .and_then(|x| x.as_bool());
            let reasoning_effort = req_json
                .get("reasoning_effort")
                .and_then(|x| x.as_str())
                .or_else(|| {
                    req_json
                        .get("reasoning")
                        .and_then(|o| o.get("effort"))
                        .and_then(|x| x.as_str())
                })
                .map(|s| s.to_string());
            let tools_json = req_json
                .get("tools")
                .and_then(|v| v.as_array())
                .filter(|a| !a.is_empty())
                .map(|a| serde_json::to_string(a).unwrap_or_default());
            let temperature = req_json
                .get("temperature")
                .and_then(|x| x.as_f64())
                .unwrap_or(1.0) as f32;
            let top_p = req_json
                .get("top_p")
                .and_then(|x| x.as_f64())
                .unwrap_or(1.0) as f32;
            let min_p = req_json
                .get("min_p")
                .and_then(|x| x.as_f64())
                .unwrap_or(0.005) as f32;
            let seed = req_json.get("seed").and_then(|x| x.as_u64());
            let top_k = req_json
                .get("top_k")
                .and_then(|x| x.as_i64())
                .unwrap_or(0)
                .max(0) as i32;
            let presence_penalty = req_json
                .get("presence_penalty")
                .and_then(|x| x.as_f64())
                .unwrap_or(0.0) as f32;
            let frequency_penalty = req_json
                .get("frequency_penalty")
                .and_then(|x| x.as_f64())
                .unwrap_or(0.0) as f32;
            let repetition_penalty = req_json
                .get("repetition_penalty")
                .and_then(|x| x.as_f64())
                .unwrap_or(1.0) as f32;
            if let Err(e) = validate_sampling_params(
                temperature,
                top_p,
                min_p,
                presence_penalty,
                frequency_penalty,
                repetition_penalty,
            ) {
                state
                    .metrics
                    .active_requests
                    .fetch_sub(1, Ordering::Relaxed);
                state.metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                state.dash.finish_request(&rid, 400, Some(e.clone()));
                if dev_on {
                    for w in state.dash.dev_telemetry.record_early_error(
                        &rid,
                        &path,
                        &served_model_name,
                        400,
                        &e,
                        req_t0.elapsed().as_secs_f64() * 1000.0,
                    ) {
                        state.dash.log("warn", "dev", &w);
                    }
                }
                return Ok(full_json(
                    StatusCode::BAD_REQUEST,
                    serde_json::json!({"error": {"message": e, "type": "invalid_request_error"}})
                        .to_string(),
                ));
            }
            let ignore_eos = req_json
                .get("ignore_eos")
                .and_then(|x| x.as_bool())
                .unwrap_or(false);
            let stop_strs = parse_stop_param(req_json.get("stop"));
            let add_special = req_json
                .get("add_special_tokens")
                .and_then(|x| x.as_bool())
                .unwrap_or(true);
            let return_token_ids = req_json
                .get("return_token_ids")
                .and_then(|x| x.as_bool())
                .unwrap_or(false);
            let echo = req_json
                .get("echo")
                .and_then(|x| x.as_bool())
                .unwrap_or(false);
            let n_choices = req_json
                .get("n")
                .and_then(|x| x.as_u64())
                .unwrap_or(1)
                .clamp(1, 8) as usize;
            let logprobs_k = req_json
                .get("logprobs")
                .and_then(|x| x.as_u64())
                .unwrap_or(0)
                .min(20) as usize;
            let prompt_logprobs_k: Option<usize> = match req_json.get("prompt_logprobs") {
                Some(serde_json::Value::Bool(true)) => Some(1),
                Some(serde_json::Value::Number(num)) => {
                    num.as_u64().map(|v| (v as usize).min(20))
                }
                _ => None,
            };
            let tok_t0 = dev_on.then(Instant::now);
            let (prompt_tokens, prompt_text_echo, all_prompts, mm_images, mm_salt) = if is_chat {
                let (msgs, imgs, salt) = match parse_chat_messages_multimodal(&req_json, eng) {
                    Ok(v) => v,
                    Err(e) => {
                        state
                            .metrics
                            .active_requests
                            .fetch_sub(1, Ordering::Relaxed);
                        state.metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                        state.dash.finish_request(&rid, 400, Some(e.clone()));
                        return Ok(full_json(
                            StatusCode::BAD_REQUEST,
                            serde_json::json!({"error": {"message": e, "type": "invalid_request_error"}})
                                .to_string(),
                        ));
                    }
                };
                let pt = eng.encode_chat_full(
                    &msgs,
                    tools_json.as_deref(),
                    reasoning_effort.as_deref(),
                    enable_thinking,
                );
                (pt, String::new(), Vec::new(), imgs, salt)
            } else {
                let (plist, tlist) = match parse_completion_prompts(&req_json, eng, add_special) {
                    Ok(v) => v,
                    Err(e) => {
                        state
                            .metrics
                            .active_requests
                            .fetch_sub(1, Ordering::Relaxed);
                        state.metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                        state.dash.finish_request(&rid, 400, Some(e.clone()));
                        return Ok(full_json(
                            StatusCode::BAD_REQUEST,
                            serde_json::json!({"error": {"message": e, "type": "invalid_request_error"}})
                                .to_string(),
                        ));
                    }
                };
                let pairs: Vec<(Vec<u32>, String)> = plist.into_iter().zip(tlist).collect();
                let (p0, t0) = pairs.first().cloned().unwrap_or_default();
                (p0, t0, pairs, Vec::new(), 0)
            };
            let tokenize_us = tok_t0.map_or(0, |t| t.elapsed().as_micros() as u64);
            let allow_zero_mt = !is_chat && prompt_logprobs_k.is_some();
            let req_max_tok_raw = req_json
                .get("max_tokens")
                .or_else(|| req_json.get("max_completion_tokens"))
                .and_then(|x| x.as_u64());
            let zero_gen_ok = allow_zero_mt && req_max_tok_raw == Some(0);
            let ctx_bad = |pt: &[u32]| {
                pt.is_empty()
                    || if zero_gen_ok {
                        pt.len() > eng.max_seq_len
                    } else {
                        pt.len() >= eng.max_seq_len
                    }
            };
            let bad_prompt = if !is_chat && all_prompts.len() > 1 {
                all_prompts.iter().find(|(p, _)| ctx_bad(p)).map(|(p, _)| p.len())
            } else if ctx_bad(&prompt_tokens) {
                Some(prompt_tokens.len())
            } else {
                None
            };
            if let Some(plen) = bad_prompt {
                let (err_msg, code) = if plen == 0 {
                    ("Prompt must contain at least 1 token.".to_string(), "invalid_request_error")
                } else {
                    (
                        format!(
                            "This model's maximum context length is {} tokens, however your prompt has {} tokens.",
                            eng.max_seq_len, plen
                        ),
                        "context_length_exceeded",
                    )
                };
                state
                    .metrics
                    .active_requests
                    .fetch_sub(1, Ordering::Relaxed);
                state.metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                state.dash.finish_request(&rid, 400, Some(err_msg.clone()));
                if dev_on {
                    for w in state.dash.dev_telemetry.record_early_error(
                        &rid,
                        &path,
                        &served_model_name,
                        400,
                        &err_msg,
                        req_t0.elapsed().as_secs_f64() * 1000.0,
                    ) {
                        state.dash.log("warn", "dev", &w);
                    }
                }
                return Ok(full_json(
                    StatusCode::BAD_REQUEST,
                    serde_json::json!({
                        "error": {
                            "message": err_msg,
                            "type": "invalid_request_error",
                            "code": code
                        }
                    })
                    .to_string(),
                ));
            }
            let avail = eng.max_seq_len.saturating_sub(prompt_tokens.len()).max(1);
            let max_tokens = req_max_tok_raw
                .map(|v| {
                    if allow_zero_mt && v == 0 {
                        0
                    } else {
                        (v as usize).min(avail).max(1)
                    }
                })
                .unwrap_or_else(|| avail.clamp(1, 32768));
            let sp = SamplingParams {
                temperature,
                top_p,
                top_k,
                min_p,
                presence_penalty,
                frequency_penalty,
                repetition_penalty,
                ignore_eos,
                max_tokens,
                seed,
                stop: stop_strs,
            };
            let model_id = served_model_name.clone();
            let eng_c = Arc::clone(eng);
            let dash_c = Arc::clone(&state.dash);
            let metrics_c = Arc::clone(&state.metrics);
            let rid_c = rid.clone();
            let ttft_recorded = Arc::new(AtomicBool::new(false));
            let thinking_flag = is_chat
                && enable_thinking.unwrap_or(
                    !matches!(reasoning_effort.as_deref(), Some("none") | Some("off")),
                );
            let dev_rec = if dev_on {
                let init_snap = eng.telemetry_snapshot();
                state.dash.dev_telemetry.begin_trace(
                    &rid,
                    &path,
                    &model_id,
                    stream,
                    thinking_flag,
                    prompt_tokens.len(),
                    max_tokens,
                    req_t0,
                    http_parse_us,
                    tokenize_us,
                    prev_active,
                    &init_snap,
                )
            } else {
                None
            };
            let worker_probe = dev_rec.as_ref().map(|r| Arc::clone(&r.worker_probe));

            if stream {
                struct NativeStreamGuard {
                    tx: mpsc::UnboundedSender<Result<Frame<Bytes>, hyper::Error>>,
                    dash: Arc<AikoDashboard>,
                    eng: Arc<AikoNativeEngine>,
                    metrics: Arc<Metrics>,
                    rid: String,
                    model_id: String,
                    is_chat: bool,
                    parser: Option<Arc<std::sync::Mutex<NativeOutputParser>>>,
                    dev_rec: Option<Arc<dev_telemetry::DevReqRecorder>>,
                    finished: AtomicBool,
                }
                impl NativeStreamGuard {
                    fn mark_finished(
                        &self,
                        status: u16,
                        err: Option<String>,
                        finish_reason: Option<&str>,
                    ) {
                        if !self.finished.swap(true, Ordering::AcqRel) {
                            let rem_active =
                                self.metrics.active_requests.fetch_sub(1, Ordering::Relaxed);
                            if status >= 400 {
                                self.metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                            }
                            let end_snap = self.eng.telemetry_snapshot();
                            self.dash.update_engine_telemetry(end_snap.clone());
                            if let Some(ref rec) = self.dev_rec {
                                let solo_ok = rec.active_at_start == 0 && rem_active <= 1;
                                for w in self.dash.dev_telemetry.finish_trace(
                                    rec,
                                    status,
                                    finish_reason.unwrap_or("stop"),
                                    err.as_deref(),
                                    None,
                                    None,
                                    solo_ok,
                                    &end_snap,
                                ) {
                                    self.dash.log("warn", "dev", &w);
                                }
                            }
                            self.dash
                                .finish_request_full(&self.rid, status, err, finish_reason, None);
                        }
                    }
                }
                impl Drop for NativeStreamGuard {
                    fn drop(&mut self) {
                        if self.finished.swap(true, Ordering::AcqRel) {
                            return;
                        }
                        let rem_active =
                            self.metrics.active_requests.fetch_sub(1, Ordering::Relaxed);
                        let mut has_tools = false;
                        let mut inc_tools = false;
                        if self.is_chat {
                            if let Some(ref parser_arc) = self.parser {
                                let mut events = Vec::new();
                                if let Ok(mut p) = parser_arc.lock() {
                                    p.finish(&mut events);
                                    has_tools = p.has_tool_calls();
                                    inc_tools = p.has_incomplete_tool_args();
                                }
                                for ev in events {
                                    let line = match ev {
                                        MistralParsedEvent::Reasoning(txt) => {
                                            format_native_chat_delta_sse(
                                                &self.rid,
                                                &self.model_id,
                                                "reasoning_content",
                                                &txt,
                                            )
                                        }
                                        MistralParsedEvent::Content(txt) => {
                                            format_native_chat_delta_sse(
                                                &self.rid,
                                                &self.model_id,
                                                "content",
                                                &txt,
                                            )
                                        }
                                        MistralParsedEvent::ToolCallStart { index, id, name } => {
                                            format_native_chat_tool_start_sse(
                                                &self.rid,
                                                &self.model_id,
                                                index,
                                                &id,
                                                &name,
                                            )
                                        }
                                        MistralParsedEvent::ToolCallArgsDelta { index, delta } => {
                                            format_native_chat_tool_args_sse(
                                                &self.rid,
                                                &self.model_id,
                                                index,
                                                &delta,
                                            )
                                        }
                                    };
                                    let _ = self.tx.send(Ok(Frame::data(Bytes::from(line))));
                                }
                            }
                            // Unexpected drop before normal finish_reason: never falsely stamp
                            // "tool_calls" for potentially incomplete tool arguments.
                            let _ = has_tools;
                            let fline =
                                format_native_chat_finish_sse(&self.rid, &self.model_id, "length");
                            let _ = self.tx.send(Ok(Frame::data(Bytes::from(fline))));
                        } else {
                            let fline = format_native_sse_chunk(
                                &self.rid,
                                &self.model_id,
                                false,
                                "",
                                Some("length"),
                            );
                            let _ = self.tx.send(Ok(Frame::data(Bytes::from(fline))));
                        }
                        let _ = self
                            .tx
                            .send(Ok(Frame::data(Bytes::from_static(b"data: [DONE]\n\n"))));
                        let end_snap = self.eng.telemetry_snapshot();
                        self.dash.update_engine_telemetry(end_snap.clone());
                        if let Some(ref rec) = self.dev_rec {
                            rec.set_tool_state(has_tools, inc_tools);
                            rec.mark_client_disconnected();
                            let solo_ok = rec.active_at_start == 0 && rem_active <= 1;
                            for w in self.dash.dev_telemetry.finish_trace(
                                rec,
                                200,
                                "length",
                                None,
                                None,
                                None,
                                solo_ok,
                                &end_snap,
                            ) {
                                self.dash.log("warn", "dev", &w);
                            }
                        }
                        self.dash
                            .finish_request_full(&self.rid, 200, None, Some("length"), None);
                    }
                }

                let (tx, rx) = mpsc::unbounded_channel();
                let model_id_cb = model_id.clone();
                let rid_cb = rid_c.clone();
                let dash_cb = Arc::clone(&dash_c);
                let req_tracker = dash_cb.get_req_tracker(&rid_cb);
                let thinking_on = enable_thinking.unwrap_or(
                    !matches!(reasoning_effort.as_deref(), Some("none") | Some("off")),
                );
                let cb: aiko_infer::engine::StreamCallback = if is_chat {
                    let parser = Arc::new(std::sync::Mutex::new(
                        eng_c.tokenizer.new_output_parser_with_thinking(thinking_on),
                    ));
                    let guard = NativeStreamGuard {
                        tx: tx.clone(),
                        dash: Arc::clone(&dash_cb),
                        eng: Arc::clone(&eng_c),
                        metrics: Arc::clone(&metrics_c),
                        rid: rid_cb.clone(),
                        model_id: model_id_cb.clone(),
                        is_chat: true,
                        parser: Some(Arc::clone(&parser)),
                        dev_rec: dev_rec.clone(),
                        finished: AtomicBool::new(false),
                    };
                    let metrics_cb = Arc::clone(&metrics_c);
                    let ttft_cb = Arc::clone(&ttft_recorded);
                    let tok_cb = Arc::clone(&eng_c.tokenizer);
                    let dev_cb = dev_rec.clone();
                    Arc::new(move |item| match item {
                        Ok(chunk) => {
                            if let Some(ref rec) = dev_cb {
                                rec.on_raw_chunk(
                                    chunk.token_id,
                                    chunk.completion_tokens,
                                    chunk.cached_tokens,
                                );
                            }
                            let mut alive = !tx.is_closed();
                            let mut has_tools = false;
                            let mut has_incomplete_tools = false;
                            let mut events = Vec::with_capacity(4);
                            if let Ok(mut p) = parser.lock() {
                                if let Some(tid) = chunk.token_id {
                                    p.push_token(&tok_cb, tid, &mut events);
                                }
                                if chunk.finish_reason.is_some() {
                                    p.finish(&mut events);
                                }
                                has_tools = p.has_tool_calls();
                                has_incomplete_tools = p.has_incomplete_tool_args();
                            }
                            if let Some(ref rec) = dev_cb {
                                rec.set_tool_state(has_tools, has_incomplete_tools);
                                if !events.is_empty() || chunk.finish_reason.is_some() {
                                    rec.on_wire_emit();
                                }
                            }
                            if (!events.is_empty() || chunk.finish_reason.is_some())
                                && !ttft_cb.swap(true, Ordering::AcqRel)
                            {
                                metrics_cb.record_ttft(req_t0.elapsed().as_secs_f64() * 1000.0);
                            }
                            let mut emitted_dash = false;
                            for ev in events {
                                match ev {
                                    MistralParsedEvent::Reasoning(txt) => {
                                        emitted_dash = true;
                                        let line = format_native_chat_delta_sse(
                                            &rid_cb,
                                            &model_id_cb,
                                            "reasoning_content",
                                            &txt,
                                        );
                                        if tx.send(Ok(Frame::data(Bytes::from(line)))).is_err() {
                                            alive = false;
                                        }
                                        dash_cb.record_native_token_fast(
                                            &rid_cb,
                                            req_tracker.as_ref(),
                                            "",
                                            &txt,
                                            chunk.prompt_tokens,
                                            chunk.completion_tokens,
                                            chunk.cached_tokens,
                                        );
                                    }
                                    MistralParsedEvent::Content(txt) => {
                                        emitted_dash = true;
                                        let line = format_native_chat_delta_sse(
                                            &rid_cb,
                                            &model_id_cb,
                                            "content",
                                            &txt,
                                        );
                                        if tx.send(Ok(Frame::data(Bytes::from(line)))).is_err() {
                                            alive = false;
                                        }
                                        dash_cb.record_native_token_fast(
                                            &rid_cb,
                                            req_tracker.as_ref(),
                                            &txt,
                                            "",
                                            chunk.prompt_tokens,
                                            chunk.completion_tokens,
                                            chunk.cached_tokens,
                                        );
                                    }
                                    MistralParsedEvent::ToolCallStart { index, id, name } => {
                                        emitted_dash = true;
                                        let line = format_native_chat_tool_start_sse(
                                            &rid_cb,
                                            &model_id_cb,
                                            index,
                                            &id,
                                            &name,
                                        );
                                        if tx.send(Ok(Frame::data(Bytes::from(line)))).is_err() {
                                            alive = false;
                                        }
                                        dash_cb.record_tool_call_fast(
                                            req_tracker.as_ref(),
                                            index,
                                            Some(&id),
                                            Some(&name),
                                            "",
                                        );
                                        dash_cb.record_native_token_fast(
                                            &rid_cb,
                                            req_tracker.as_ref(),
                                            "",
                                            "",
                                            chunk.prompt_tokens,
                                            chunk.completion_tokens,
                                            chunk.cached_tokens,
                                        );
                                    }
                                    MistralParsedEvent::ToolCallArgsDelta { index, delta } => {
                                        let line = format_native_chat_tool_args_sse(
                                            &rid_cb,
                                            &model_id_cb,
                                            index,
                                            &delta,
                                        );
                                        if tx.send(Ok(Frame::data(Bytes::from(line)))).is_err() {
                                            alive = false;
                                        }
                                        dash_cb.record_tool_call_fast(
                                            req_tracker.as_ref(),
                                            index,
                                            None,
                                            None,
                                            &delta,
                                        );
                                    }
                                }
                            }
                            if !emitted_dash {
                                dash_cb.record_native_token_fast(
                                    &rid_cb,
                                    req_tracker.as_ref(),
                                    "",
                                    "",
                                    chunk.prompt_tokens,
                                    chunk.completion_tokens,
                                    chunk.cached_tokens,
                                );
                            }
                            if let Some(fr) = chunk.finish_reason.as_deref() {
                                let final_fr = if has_incomplete_tools {
                                    "length"
                                } else if fr == "stop" && has_tools {
                                    "tool_calls"
                                } else {
                                    fr
                                };
                                if alive {
                                    let fline = format_native_chat_finish_sse(
                                        &rid_cb,
                                        &model_id_cb,
                                        final_fr,
                                    );
                                    let _ = tx.send(Ok(Frame::data(Bytes::from(fline))));
                                }
                                if include_usage && alive {
                                    let usage_line = format_native_sse_usage(
                                        &rid_cb,
                                        &model_id_cb,
                                        true,
                                        chunk.prompt_tokens,
                                        chunk.completion_tokens,
                                        chunk.cached_tokens,
                                    );
                                    let _ = tx.send(Ok(Frame::data(Bytes::from(usage_line))));
                                }
                                let _ = tx
                                    .send(Ok(Frame::data(Bytes::from_static(b"data: [DONE]\n\n"))));
                                guard.mark_finished(200, None, Some(final_fr));
                                return false;
                            }
                            if !alive {
                                if let Some(ref rec) = dev_cb {
                                    rec.mark_client_disconnected();
                                }
                            }
                            alive
                        }
                        Err(e) => {
                            let _ =
                                tx.send(Ok(Frame::data(Bytes::from_static(b"data: [DONE]\n\n"))));
                            guard.mark_finished(500, Some(e), Some("error"));
                            false
                        }
                    })
                } else {
                    let guard = NativeStreamGuard {
                        tx: tx.clone(),
                        dash: Arc::clone(&dash_cb),
                        eng: Arc::clone(&eng_c),
                        metrics: Arc::clone(&metrics_c),
                        rid: rid_cb.clone(),
                        model_id: model_id_cb.clone(),
                        is_chat: false,
                        parser: None,
                        dev_rec: dev_rec.clone(),
                        finished: AtomicBool::new(false),
                    };
                    let metrics_cb = Arc::clone(&metrics_c);
                    let ttft_cb = Arc::clone(&ttft_recorded);
                    let dev_cb = dev_rec.clone();
                    Arc::new(move |item| match item {
                        Ok(chunk) => {
                            if let Some(ref rec) = dev_cb {
                                rec.on_raw_chunk(
                                    chunk.token_id,
                                    chunk.completion_tokens,
                                    chunk.cached_tokens,
                                );
                                rec.on_wire_emit();
                            }
                            if !ttft_cb.swap(true, Ordering::AcqRel) {
                                metrics_cb.record_ttft(req_t0.elapsed().as_secs_f64() * 1000.0);
                            }
                            let line = format_native_sse_chunk(
                                &rid_cb,
                                &model_id_cb,
                                false,
                                &chunk.text,
                                chunk.finish_reason.as_deref(),
                            );
                            let alive = tx.send(Ok(Frame::data(Bytes::from(line)))).is_ok();
                            if !alive {
                                if let Some(ref rec) = dev_cb {
                                    rec.mark_client_disconnected();
                                }
                            }
                            dash_cb.record_native_token_fast(
                                &rid_cb,
                                req_tracker.as_ref(),
                                &chunk.text,
                                "",
                                chunk.prompt_tokens,
                                chunk.completion_tokens,
                                chunk.cached_tokens,
                            );
                            if chunk.finish_reason.is_some() {
                                if include_usage && alive {
                                    let usage_line = format_native_sse_usage(
                                        &rid_cb,
                                        &model_id_cb,
                                        false,
                                        chunk.prompt_tokens,
                                        chunk.completion_tokens,
                                        chunk.cached_tokens,
                                    );
                                    let _ = tx.send(Ok(Frame::data(Bytes::from(usage_line))));
                                }
                                let _ = tx
                                    .send(Ok(Frame::data(Bytes::from_static(b"data: [DONE]\n\n"))));
                                guard.mark_finished(200, None, chunk.finish_reason.as_deref());
                                return false;
                            }
                            alive
                        }
                        Err(e) => {
                            let _ =
                                tx.send(Ok(Frame::data(Bytes::from_static(b"data: [DONE]\n\n"))));
                            guard.mark_finished(500, Some(e), Some("error"));
                            false
                        }
                    })
                };
                if let Err(e) = eng_c.submit_stream_cb_mm_probed(
                    prompt_tokens,
                    mm_images,
                    mm_salt,
                    &sp,
                    0,
                    worker_probe,
                    cb,
                ) {
                    metrics_c.total_errors.fetch_add(1, Ordering::Relaxed);
                    if let Some(ref rec) = dev_rec {
                        let snap = eng.telemetry_snapshot();
                        for w in state.dash.dev_telemetry.finish_trace(
                            rec,
                            500,
                            "error",
                            Some(&e),
                            Some(0),
                            Some(0),
                            false,
                            &snap,
                        ) {
                            dash_c.log("warn", "dev", &w);
                        }
                    }
                    dash_c.finish_request(&rid_c, 500, Some(e.clone()));
                    return Ok(full_json(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        serde_json::json!({"error": e}).to_string(),
                    ));
                }
                return Ok(sse_unbounded_stream_resp(rx));
            }
            let _active_guard = ActiveGuard(&state.metrics.active_requests);
            struct NonStreamDashGuard {
                dash: Arc<AikoDashboard>,
                eng: Arc<AikoNativeEngine>,
                rid: String,
                dev_rec: Option<Arc<dev_telemetry::DevReqRecorder>>,
                disarmed: bool,
            }
            impl NonStreamDashGuard {
                fn disarm(&mut self) {
                    self.disarmed = true;
                }
            }
            impl Drop for NonStreamDashGuard {
                fn drop(&mut self) {
                    if self.disarmed {
                        return;
                    }
                    let end_snap = self.eng.telemetry_snapshot();
                    self.dash.update_engine_telemetry(end_snap.clone());
                    if let Some(ref rec) = self.dev_rec {
                        rec.mark_client_disconnected();
                        for w in self.dash.dev_telemetry.finish_trace(
                            rec,
                            499,
                            "abort",
                            Some("client disconnected"),
                            None,
                            None,
                            false,
                            &end_snap,
                        ) {
                            self.dash.log("warn", "dev", &w);
                        }
                    }
                    self.dash.finish_request_full(
                        &self.rid,
                        499,
                        Some("client disconnected".to_string()),
                        Some("abort"),
                        None,
                    );
                }
            }
            let mut ns_dash_guard = NonStreamDashGuard {
                dash: Arc::clone(&state.dash),
                eng: Arc::clone(&eng_c),
                rid: rid.clone(),
                dev_rec: dev_rec.clone(),
                disarmed: false,
            };
            if is_chat {
                let tok_ns = Arc::clone(&eng_c.tokenizer);
                let dash_ns = Arc::clone(&state.dash);
                let req_tr_ns = dash_ns.get_req_tracker(&rid);
                let metrics_ns = Arc::clone(&metrics_c);
                let ttft_ns = Arc::clone(&ttft_recorded);
                let rid_ns = rid.clone();
                let pt_for_resp = prompt_tokens.clone();
                let thinking_on = enable_thinking.unwrap_or(
                    !matches!(reasoning_effort.as_deref(), Some("none") | Some("off")),
                );
                let dev_ns = dev_rec.clone();
                let probe_ns = worker_probe;
                let out = tokio::task::spawn_blocking(move || {
                    let mut parser = eng_c.tokenizer.new_output_parser_with_thinking(thinking_on);
                    let mut reasoning = String::new();
                    let mut content = String::new();
                    let mut tool_calls: Vec<ChatToolCall> = Vec::new();
                    let mut events = Vec::new();
                    let mut has_incomplete_tools = false;
                    let res = eng_c.generate_with_options_probed(
                        prompt_tokens,
                        mm_images,
                        mm_salt,
                        &sp,
                        logprobs_k,
                        None,
                        false,
                        probe_ns,
                        |chunk| {
                            if let Some(ref rec) = dev_ns {
                                rec.on_raw_chunk(
                                    chunk.token_id,
                                    chunk.completion_tokens,
                                    chunk.cached_tokens,
                                );
                            }
                            if !ttft_ns.swap(true, Ordering::AcqRel) {
                                metrics_ns.record_ttft(req_t0.elapsed().as_secs_f64() * 1000.0);
                            }
                            events.clear();
                            if let Some(tid) = chunk.token_id {
                                parser.push_token(&tok_ns, tid, &mut events);
                            }
                            if chunk.finish_reason.is_some() {
                                parser.finish(&mut events);
                                has_incomplete_tools = parser.has_incomplete_tool_args();
                            }
                            if let Some(ref rec) = dev_ns {
                                rec.set_tool_state(parser.has_tool_calls(), has_incomplete_tools);
                                if !events.is_empty() || chunk.finish_reason.is_some() {
                                    rec.on_wire_emit();
                                }
                            }
                            let mut emitted = false;
                            for ev in events.drain(..) {
                                match ev {
                                    MistralParsedEvent::Reasoning(s) => {
                                        emitted = true;
                                        dash_ns.record_native_token_fast(
                                            &rid_ns,
                                            req_tr_ns.as_ref(),
                                            "",
                                            &s,
                                            chunk.prompt_tokens,
                                            chunk.completion_tokens,
                                            chunk.cached_tokens,
                                        );
                                        reasoning.push_str(&s);
                                    }
                                    MistralParsedEvent::Content(s) => {
                                        emitted = true;
                                        dash_ns.record_native_token_fast(
                                            &rid_ns,
                                            req_tr_ns.as_ref(),
                                            &s,
                                            "",
                                            chunk.prompt_tokens,
                                            chunk.completion_tokens,
                                            chunk.cached_tokens,
                                        );
                                        content.push_str(&s);
                                    }
                                    MistralParsedEvent::ToolCallStart { index, id, name } => {
                                        emitted = true;
                                        dash_ns.record_tool_call_fast(
                                            req_tr_ns.as_ref(),
                                            index,
                                            Some(&id),
                                            Some(&name),
                                            "",
                                        );
                                        dash_ns.record_native_token_fast(
                                            &rid_ns,
                                            req_tr_ns.as_ref(),
                                            "",
                                            "",
                                            chunk.prompt_tokens,
                                            chunk.completion_tokens,
                                            chunk.cached_tokens,
                                        );
                                        while tool_calls.len() <= index {
                                            tool_calls.push(ChatToolCall {
                                                id: String::new(),
                                                name: String::new(),
                                                arguments: String::new(),
                                            });
                                        }
                                        tool_calls[index].id = id;
                                        tool_calls[index].name = name;
                                    }
                                    MistralParsedEvent::ToolCallArgsDelta { index, delta } => {
                                        dash_ns.record_tool_call_fast(
                                            req_tr_ns.as_ref(),
                                            index,
                                            None,
                                            None,
                                            &delta,
                                        );
                                        if let Some(tc) = tool_calls.get_mut(index) {
                                            tc.arguments.push_str(&delta);
                                        }
                                    }
                                }
                            }
                            if !emitted {
                                dash_ns.record_native_token_fast(
                                    &rid_ns,
                                    req_tr_ns.as_ref(),
                                    "",
                                    "",
                                    chunk.prompt_tokens,
                                    chunk.completion_tokens,
                                    chunk.cached_tokens,
                                );
                            }
                            true
                        },
                    );
                    res.map(|(_, pt, ct, _, _, gen_ids, stop_reason, cached_toks)| {
                        (
                            reasoning,
                            content,
                            tool_calls,
                            has_incomplete_tools,
                            pt,
                            ct,
                            gen_ids,
                            stop_reason,
                            cached_toks,
                        )
                    })
                })
                .await;
                return match out {
                    Ok(Ok((
                        reasoning,
                        content,
                        tool_calls,
                        has_incomplete_tools,
                        pt,
                        ct,
                        gen_ids,
                        stop_reason,
                        cached_toks,
                    ))) => {
                        let has_tools = !tool_calls.is_empty();
                        let finish_reason = if has_incomplete_tools {
                            "length"
                        } else if stop_reason.is_some() {
                            "stop"
                        } else if ct >= max_tokens {
                            "length"
                        } else if has_tools {
                            "tool_calls"
                        } else {
                            "stop"
                        };
                        let mut msg_obj = serde_json::Map::new();
                        msg_obj.insert("role".into(), serde_json::json!("assistant"));
                        if content.is_empty() && has_tools {
                            msg_obj.insert("content".into(), serde_json::Value::Null);
                        } else {
                            msg_obj.insert("content".into(), serde_json::json!(content));
                        }
                        if !reasoning.is_empty() {
                            msg_obj
                                .insert("reasoning_content".into(), serde_json::json!(reasoning));
                        }
                        if has_tools {
                            let tc_json: Vec<serde_json::Value> = tool_calls
                                .into_iter()
                                .map(|tc| {
                                    serde_json::json!({
                                        "id": tc.id,
                                        "type": "function",
                                        "function": {
                                            "name": tc.name,
                                            "arguments": tc.arguments,
                                        }
                                    })
                                })
                                .collect();
                            msg_obj.insert("tool_calls".into(), serde_json::Value::Array(tc_json));
                        }
                        let mut choice_obj = serde_json::json!({
                            "index": 0,
                            "message": serde_json::Value::Object(msg_obj),
                            "finish_reason": finish_reason,
                            "stop_reason": stop_reason,
                        });
                        if return_token_ids {
                            choice_obj["token_ids"] = serde_json::json!(gen_ids);
                        }
                        let mut resp_json = serde_json::json!({
                            "id": rid,
                            "object": "chat.completion",
                            "created": unix_epoch_secs(),
                            "model": model_id,
                            "system_fingerprint": "aiko-rust-sm120",
                            "choices": [choice_obj],
                            "usage": { "prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct, "prompt_tokens_details": { "cached_tokens": cached_toks } }
                        });
                        if return_token_ids {
                            resp_json["prompt_token_ids"] = serde_json::json!(pt_for_resp);
                        }
                        let resp_str = resp_json.to_string();
                        let end_snap = eng.telemetry_snapshot();
                        state.dash.update_engine_telemetry(end_snap.clone());
                        if let Some(ref rec) = dev_rec {
                            let cur_act = state.metrics.active_requests.load(Ordering::Relaxed);
                            let solo_ok = rec.active_at_start == 0 && cur_act <= 1;
                            for w in state.dash.dev_telemetry.finish_trace(
                                rec,
                                200,
                                finish_reason,
                                None,
                                Some(ct),
                                Some(cached_toks),
                                solo_ok,
                                &end_snap,
                            ) {
                                state.dash.log("warn", "dev", &w);
                            }
                        }
                        ns_dash_guard.disarm();
                        state.dash.finish_request_full(
                            &rid,
                            200,
                            None,
                            Some(finish_reason),
                            Some(&resp_str),
                        );
                        Ok(full_json(StatusCode::OK, resp_str))
                    }
                    Ok(Err(e)) => {
                        state.metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                        if let Some(ref rec) = dev_rec {
                            let snap = eng.telemetry_snapshot();
                            for w in state.dash.dev_telemetry.finish_trace(
                                rec,
                                500,
                                "error",
                                Some(&e),
                                None,
                                None,
                                false,
                                &snap,
                            ) {
                                state.dash.log("warn", "dev", &w);
                            }
                        }
                        ns_dash_guard.disarm();
                        state.dash.finish_request(&rid, 500, Some(e.clone()));
                        Ok(full_json(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            serde_json::json!({"error": {"message": e}}).to_string(),
                        ))
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        state.metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                        ns_dash_guard.disarm();
                        state.dash.finish_request(&rid, 500, Some(msg.clone()));
                        Ok(full_json(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            serde_json::json!({"error": {"message": msg}}).to_string(),
                        ))
                    }
                };
            }
            let dash_ns = Arc::clone(&state.dash);
            let req_tr_ns = dash_ns.get_req_tracker(&rid);
            let metrics_ns = Arc::clone(&metrics_c);
            let ttft_ns = Arc::clone(&ttft_recorded);
            let rid_ns = rid.clone();
            let pt_for_resp = prompt_tokens.clone();
            let pt_for_outer = if return_token_ids {
                prompt_tokens.clone()
            } else {
                Vec::new()
            };
            let tok_for_plp = Arc::clone(&eng_c.tokenizer);
            let dev_ns = dev_rec.clone();
            let probe_ns = worker_probe;
            let out = tokio::task::spawn_blocking(move || {
                let prompts_to_run = if all_prompts.is_empty() {
                    vec![(prompt_tokens, prompt_text_echo)]
                } else {
                    all_prompts
                };
                let mut choices = Vec::with_capacity(prompts_to_run.len() * n_choices);
                let mut total_pt = 0usize;
                let mut total_ct = 0usize;
                let mut final_cached = 0usize;
                let mut probe_once = probe_ns;
                for (pi, (p_toks, p_txt)) in prompts_to_run.into_iter().enumerate() {
                    let p_avail = eng_c.max_seq_len.saturating_sub(p_toks.len()).max(1);
                    let p_max_tokens = if allow_zero_mt && max_tokens == 0 {
                        0
                    } else {
                        max_tokens.min(p_avail).max(1)
                    };
                    for ci in 0..n_choices {
                        let mut sp_i = sp.clone();
                        sp_i.max_tokens = p_max_tokens;
                        if let Some(s) = sp_i.seed {
                            sp_i.seed = Some(s.wrapping_add((pi * n_choices + ci) as u64));
                        }
                        let plp_k_i = if ci == 0 { prompt_logprobs_k } else { None };
                        let (text, pt, ct, top_lps, plp_rows, gen_ids, stop_reason, cached_toks) =
                            eng_c.generate_with_options_probed(
                                p_toks.clone(),
                                Vec::new(),
                                0,
                                &sp_i,
                                logprobs_k,
                                plp_k_i,
                                allow_zero_mt,
                                probe_once.take(),
                                |chunk| {
                                    if let Some(ref rec) = dev_ns {
                                        rec.on_raw_chunk(
                                            chunk.token_id,
                                            chunk.completion_tokens,
                                            chunk.cached_tokens,
                                        );
                                        rec.on_wire_emit();
                                    }
                                    if !ttft_ns.swap(true, Ordering::AcqRel) {
                                        metrics_ns
                                            .record_ttft(req_t0.elapsed().as_secs_f64() * 1000.0);
                                    }
                                    dash_ns.record_native_token_fast(
                                        &rid_ns,
                                        req_tr_ns.as_ref(),
                                        &chunk.text,
                                        "",
                                        chunk.prompt_tokens,
                                        chunk.completion_tokens,
                                        chunk.cached_tokens,
                                    );
                                    true
                                },
                            )?;
                        if ci == 0 {
                            total_pt += pt;
                        }
                        total_ct += ct;
                        final_cached += cached_toks;
                        let finish_reason = if stop_reason.is_some() {
                            "stop"
                        } else if ct >= p_max_tokens {
                            "length"
                        } else {
                            "stop"
                        };
                        let lp_json = if logprobs_k > 0 {
                            let arr: Vec<serde_json::Value> = top_lps
                                .into_iter()
                                .map(|step| {
                                    let mut m = serde_json::Map::new();
                                    for (tok, lp) in step {
                                        m.insert(tok, serde_json::json!(lp));
                                    }
                                    serde_json::Value::Object(m)
                                })
                                .collect();
                            serde_json::json!({ "top_logprobs": arr })
                        } else {
                            serde_json::Value::Null
                        };
                        let out_text = if echo {
                            format!("{p_txt}{text}")
                        } else {
                            text
                        };
                        let mut c_obj = serde_json::json!({
                            "index": pi * n_choices + ci,
                            "text": out_text,
                            "logprobs": lp_json,
                            "finish_reason": finish_reason,
                            "stop_reason": stop_reason,
                        });
                        if let Some(ref rows) = plp_rows {
                            c_obj["prompt_logprobs"] =
                                format_prompt_logprobs_json(&tok_for_plp, &p_toks, rows);
                        }
                        if return_token_ids {
                            c_obj["token_ids"] = serde_json::json!(gen_ids);
                        }
                        choices.push(c_obj);
                    }
                }
                let _ = pt_for_resp;
                Ok::<_, String>((choices, total_pt, total_ct, final_cached))
            })
            .await;
            return match out {
                Ok(Ok((choices, pt, ct, cached_toks))) => {
                    let first_fr = choices
                        .first()
                        .and_then(|c| c.get("finish_reason"))
                        .and_then(|x| x.as_str());
                    let mut resp_json = serde_json::json!({
                        "id": rid,
                        "object": "text_completion",
                        "created": unix_epoch_secs(),
                        "model": model_id,
                        "system_fingerprint": "aiko-rust-sm120",
                        "choices": choices,
                        "usage": { "prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct, "prompt_tokens_details": { "cached_tokens": cached_toks } }
                    });
                    if return_token_ids {
                        resp_json["prompt_token_ids"] = serde_json::json!(pt_for_outer);
                    }
                    let resp_str = resp_json.to_string();
                    let end_snap = eng.telemetry_snapshot();
                    state.dash.update_engine_telemetry(end_snap.clone());
                    if let Some(ref rec) = dev_rec {
                        let cur_act = state.metrics.active_requests.load(Ordering::Relaxed);
                        let solo_ok = rec.active_at_start == 0 && cur_act <= 1;
                        for w in state.dash.dev_telemetry.finish_trace(
                            rec,
                            200,
                            first_fr.unwrap_or("stop"),
                            None,
                            Some(ct),
                            Some(cached_toks),
                            solo_ok,
                            &end_snap,
                        ) {
                            state.dash.log("warn", "dev", &w);
                        }
                    }
                    ns_dash_guard.disarm();
                    state
                        .dash
                        .finish_request_full(&rid, 200, None, first_fr, Some(&resp_str));
                    Ok(full_json(StatusCode::OK, resp_str))
                }
                Ok(Err(e)) => {
                    state.metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                    if let Some(ref rec) = dev_rec {
                        let snap = eng.telemetry_snapshot();
                        for w in state.dash.dev_telemetry.finish_trace(
                            rec,
                            500,
                            "error",
                            Some(&e),
                            None,
                            None,
                            false,
                            &snap,
                        ) {
                            state.dash.log("warn", "dev", &w);
                        }
                    }
                    ns_dash_guard.disarm();
                    state.dash.finish_request(&rid, 500, Some(e.clone()));
                    Ok(full_json(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        serde_json::json!({"error": {"message": e}}).to_string(),
                    ))
                }
                Err(e) => {
                    let msg = e.to_string();
                    state.metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                    ns_dash_guard.disarm();
                    state.dash.finish_request(&rid, 500, Some(msg.clone()));
                    Ok(full_json(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        serde_json::json!({"error": {"message": msg}}).to_string(),
                    ))
                }
            };
        }
        Ok(full_json(
            StatusCode::NOT_FOUND,
            r#"{"error":{"message":"not found"}}"#.to_string(),
        ))
    }
}

struct CliConfig {
    host: String,
    port: u16,
    gpu_index: i32,
    model_name: String,
    model_name_explicit: bool,
    max_context: u64,
    max_context_explicit: bool,
    max_model_len: Option<usize>,
    gpu_memory_utilization: f64,
    max_slots: u64,
    max_slots_explicit: bool,
    web_dir: PathBuf,
    docs_dir: Option<PathBuf>,
    ssd_report: Option<PathBuf>,
    model_dir: Option<PathBuf>,
    dflash_dir: Option<PathBuf>,
    ple_mode: Option<String>,
    ple_slab_dir: Option<PathBuf>,
    lora_dir: Option<PathBuf>,
    kernels_dll: Option<PathBuf>,
    dev_telemetry: bool,
    dev_telemetry_jsonl: Option<PathBuf>,
}

fn print_help() {
    println!(
        "vllm-rust-serve 0.2.0 — Pure-Rust native Aiko Super Inference Engine server & dashboard\n\
         Options:\n  \
           --model-dir PATH          Checkpoint directory (required)\n  \
           --kernels-dll PATH        Path to aiko_kernels.dll (default: beside exe)\n  \
           --host ADDR               Bind host (default: 0.0.0.0)\n  \
           --port PORT               Listen port (default: 8105)\n  \
           --gpu INDEX               GPU index for inference/WDDM/NVML (default: 0)\n  \
           --model-name NAME         Served model name (alias: --served-model-name)\n  \
           --max-context N           Context length shown in dashboard (default: max_seq_len)\n  \
           --max-model-len N         Max context tokens (default: 1048576)\n  \
           --gpu-memory-utilization F VRAM fraction for KV auto-sizing (default: 0.97)\n  \
           --max-slots N             Concurrency slots shown in dashboard (default: 64)\n  \
           --web-dir PATH            Path to aiko_dashboard/web static assets\n  \
           --docs-dir PATH           Repo root for /api/docs/search & read\n  \
           --ssd-report PATH         Path to ssd_expert_limit_report.json\n  \
           --dev-telemetry           Enable deep developer waterfall & anomaly telemetry at boot\n  \
           --dev-telemetry-jsonl P   Append per-request dev telemetry JSONL traces to file P\n  \
           --mode native             Optional compatibility flag (native is the only mode)\n  \
           --help                    Print this help and exit"
    );
}

fn parse_args() -> CliConfig {
    let mut cfg = CliConfig {
        host: "0.0.0.0".to_string(),
        port: 8105,
        gpu_index: 0,
        model_name: "NemoChonk-Nano-95B-A7B-Preview".to_string(),
        model_name_explicit: false,
        max_context: 1_048_576,
        max_context_explicit: false,
        max_model_len: None,
        gpu_memory_utilization: 0.97,
        max_slots: 64,
        max_slots_explicit: false,
        web_dir: PathBuf::from("vllm/entrypoints/serve/aiko_dashboard/web"),
        docs_dir: Some(PathBuf::from(".")),
        ssd_report: None,
        model_dir: None,
        dflash_dir: None,
        ple_mode: None,
        ple_slab_dir: None,
        lora_dir: None,
        kernels_dll: None,
        dev_telemetry: std::env::var("AIKO_DEV_TELEMETRY")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")),
        dev_telemetry_jsonl: std::env::var("AIKO_DEV_TELEMETRY_JSONL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from),
    };
    let mut web_dir_explicit = false;
    let mut docs_dir_explicit = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            "--mode" => {
                if let Some(v) = args.next() {
                    if v != "native" {
                        eprintln!(
                            "Error: --mode {v:?} is no longer supported; vllm-rust-serve only supports native mode."
                        );
                        std::process::exit(2);
                    }
                } else {
                    eprintln!("Error: --mode requires a value (only 'native' is supported).");
                    std::process::exit(2);
                }
            }
            "--host" => {
                if let Some(v) = args.next() {
                    cfg.host = v;
                }
            }
            "--port" => {
                if let Some(v) = args.next() {
                    cfg.port = v.parse().expect("invalid --port");
                }
            }
            "--gpu" => {
                if let Some(v) = args.next() {
                    cfg.gpu_index = v.parse().expect("invalid --gpu");
                }
            }
            "--model-name" | "--served-model-name" => {
                if let Some(v) = args.next() {
                    cfg.model_name = v;
                    cfg.model_name_explicit = true;
                }
            }
            "--max-context" => {
                if let Some(v) = args.next() {
                    cfg.max_context = v.parse().expect("invalid --max-context");
                    cfg.max_context_explicit = true;
                }
            }
            "--max-model-len" => {
                if let Some(v) = args.next() {
                    cfg.max_model_len = Some(v.parse().expect("invalid --max-model-len"));
                }
            }
            "--gpu-memory-utilization" => {
                if let Some(v) = args.next() {
                    cfg.gpu_memory_utilization =
                        v.parse().expect("invalid --gpu-memory-utilization");
                }
            }
            "--max-slots" => {
                if let Some(v) = args.next() {
                    cfg.max_slots = v.parse().expect("invalid --max-slots");
                    cfg.max_slots_explicit = true;
                }
            }
            "--web-dir" => {
                if let Some(v) = args.next() {
                    cfg.web_dir = PathBuf::from(v);
                    web_dir_explicit = true;
                }
            }
            "--docs-dir" => {
                cfg.docs_dir = args.next().map(PathBuf::from);
                docs_dir_explicit = true;
            }
            "--ssd-report" => {
                cfg.ssd_report = args.next().map(PathBuf::from);
            }
            "--model-dir" => {
                cfg.model_dir = args.next().map(PathBuf::from);
            }
            "--dflash-dir" => {
                cfg.dflash_dir = args.next().map(PathBuf::from);
            }
            "--ple-mode" => {
                cfg.ple_mode = args.next();
            }
            "--ple-slab-dir" => {
                cfg.ple_slab_dir = args.next().map(PathBuf::from);
            }
            "--lora-dir" => {
                cfg.lora_dir = args.next().map(PathBuf::from);
            }
            "--kernels-dll" => {
                cfg.kernels_dll = args.next().map(PathBuf::from);
            }
            "--dev-telemetry" => {
                cfg.dev_telemetry = true;
            }
            "--no-dev-telemetry" => {
                cfg.dev_telemetry = false;
            }
            "--dev-telemetry-jsonl" => {
                cfg.dev_telemetry_jsonl = args.next().map(PathBuf::from);
            }
            other => {
                eprintln!("Unknown arg ignored: {other}");
            }
        }
    }
    if !web_dir_explicit && !cfg.web_dir.join("index.html").is_file() {
        let mut seeds = Vec::new();
        if let Ok(cwd) = std::env::current_dir() {
            seeds.push(cwd);
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(p) = exe.parent() {
                seeds.push(p.to_path_buf());
            }
        }
        'probe: for seed in &seeds {
            let mut cur: Option<&std::path::Path> = Some(seed.as_path());
            for _ in 0..7 {
                let Some(anc) = cur else { break };
                for rel in ["vllm/entrypoints/serve/aiko_dashboard/web", "web"] {
                    let cand = anc.join(rel);
                    if cand.join("index.html").is_file() {
                        cfg.web_dir = cand;
                        if !docs_dir_explicit {
                            cfg.docs_dir = Some(anc.to_path_buf());
                        }
                        break 'probe;
                    }
                }
                cur = anc.parent();
            }
        }
    }
    cfg
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let cfg = parse_args();

    let Some(model_dir) = cfg.model_dir.clone() else {
        eprintln!(
            "Error: --model-dir <path> is required (vllm-rust-serve runs strictly in native mode)."
        );
        std::process::exit(2);
    };
    let dll_path = cfg.kernels_dll.clone().unwrap_or_else(|| {
        std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.join("aiko_kernels.dll")))
            .unwrap_or_else(|| PathBuf::from("aiko_kernels.dll"))
    });
    let native_max_seq_len = cfg
        .max_model_len
        .unwrap_or(aiko_infer::model::DEFAULT_MAX_SEQ_LEN)
        .clamp(
            2048,
            aiko_infer::model::MAX_BLOCKS_PER_SEQ * aiko_infer::model::KV_BLOCK_SIZE,
        );
    let wddm_pre = query_wddm_memory(cfg.gpu_index);
    let local_budget = (wddm_pre.status == 0 && wddm_pre.local_budget_bytes > 0)
        .then_some(wddm_pre.local_budget_bytes);
    let dflash_dir = cfg.dflash_dir.clone().or_else(|| {
        std::env::var("AIKO_DFLASH_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
    });
    let ple_mode = cfg
        .ple_mode
        .as_deref()
        .map(PleMode::parse)
        .unwrap_or_else(|| {
            std::env::var("AIKO_PLE_MODE")
                .ok()
                .map(|s| PleMode::parse(&s))
                .unwrap_or(PleMode::Auto)
        });
    let ple_slab_dir = cfg.ple_slab_dir.clone().or_else(|| {
        std::env::var("AIKO_PLE_SLAB_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
    });
    let lora_dir = cfg.lora_dir.clone().or_else(|| {
        std::env::var("AIKO_LORA_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
    });
    let disable_mtp = std::env::var("AIKO_DISABLE_MTP")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    eprintln!(
        "[vllm-rust-serve] Loading ZERO-PYTHON native engine from {:?} using {:?} (max_seq_len={}, gpu_mem_util={:.2}, dflash={:?}, ple={})",
        model_dir, dll_path, native_max_seq_len, cfg.gpu_memory_utilization, dflash_dir, ple_mode.as_str()
    );
    let load_opts = EngineLoadOpts {
        disable_mtp,
        dflash_dir,
        ple_mode,
        ple_slab_dir,
        lora_dir,
    };
    let native_engine = AikoNativeEngine::load_with_full_opts(
        &model_dir,
        &dll_path,
        cfg.gpu_index,
        native_max_seq_len,
        6144,
        cfg.gpu_memory_utilization,
        local_budget,
        load_opts.clone(),
    )?;
    let served_model_name = if cfg.model_name_explicit {
        cfg.model_name.clone()
    } else {
        native_engine.model_name.clone()
    };
    eprintln!(
        "[vllm-rust-serve] Native engine READY: {} (vocab={}, max_seq_len={}, kv_tokens={} ({} blks), ZERO Python)",
        served_model_name,
        native_engine.vocab_size,
        native_engine.max_seq_len,
        native_engine.total_kv_slots,
        native_engine.num_kv_blocks
    );

    let effective_max_context = if cfg.max_context_explicit {
        cfg.max_context
    } else {
        native_engine.max_seq_len as u64
    };

    let dev_hub = dev_telemetry::DevTelemetryHub::new(
        cfg.gpu_index,
        cfg.dev_telemetry,
        cfg.dev_telemetry_jsonl.clone(),
    );
    let dash = AikoDashboard::new(
        cfg.gpu_index.max(0) as u32,
        served_model_name.clone(),
        effective_max_context,
        cfg.max_slots,
        cfg.max_slots_explicit,
        cfg.web_dir.clone(),
        cfg.docs_dir.clone(),
        cfg.ssd_report.clone(),
        dev_hub,
    );
    dash.set_engine_profile(
        &served_model_name,
        effective_max_context,
        native_engine.has_vision,
        native_engine.mem_info.clone(),
        native_engine.telemetry_snapshot(),
    );

    let native_engine_slot = Arc::new(tokio::sync::RwLock::new(Some(Arc::clone(&native_engine))));
    {
        let tel_slot = Arc::clone(&native_engine_slot);
        let tel_dash = Arc::clone(&dash);
        tokio::spawn(async move {
            let mut iv = tokio::time::interval(Duration::from_millis(250));
            loop {
                iv.tick().await;
                let maybe_eng = tel_slot.read().await.clone();
                let Some(tel_eng) = maybe_eng else {
                    continue;
                };
                tel_dash.update_engine_telemetry(tel_eng.telemetry_snapshot());
            }
        });
    }

    let state = Arc::new(AppState {
        gpu_index: cfg.gpu_index,
        served_model_name: Arc::new(tokio::sync::RwLock::new(served_model_name)),
        metrics: Arc::new(Metrics::new()),
        dash,
        native_engine: native_engine_slot,
        load_lock: Arc::new(tokio::sync::Mutex::new(())),
        defaults: EngineLaunchDefaults {
            model_dir,
            kernels_dll: dll_path,
            max_seq_len: native_max_seq_len,
            gpu_mem_util: cfg.gpu_memory_utilization,
            load_opts,
        },
    });

    let addr: SocketAddr = format!("{}:{}", cfg.host, cfg.port).parse()?;
    let listener = TcpListener::bind(addr).await?;
    let nvml = query_nvml_clocks(cfg.gpu_index.max(0) as u32);
    let wddm = query_wddm_memory(cfg.gpu_index);
    let gib = (1024.0_f64).powi(3);
    eprintln!(
        "[vllm-rust-serve] mode=native Listening on http://{} | web={:?} | GPU {}: {} MHz core ({:+} MHz), {} MHz mem ({:+} MHz), WDDM local={:.2}/{:.2} GiB, shared={:.3} GiB, VA={}b",
        addr,
        cfg.web_dir,
        cfg.gpu_index,
        nvml.graphics_mhz,
        nvml.graphics_offset_mhz,
        nvml.mem_mhz,
        nvml.mem_offset_mhz,
        wddm.local_usage_bytes as f64 / gib,
        wddm.local_budget_bytes as f64 / gib,
        wddm.non_local_usage_bytes as f64 / gib,
        wddm.gpu_va_bits,
    );

    // Companion IPv6 listener when bound to 0.0.0.0 so http://localhost:PORT works on Windows too.
    if cfg.host == "0.0.0.0" {
        let v6_addr_str = format!("[::]:{}", cfg.port);
        if let Ok(v6_addr) = v6_addr_str.parse::<SocketAddr>() {
            if let Ok(v6_listener) = TcpListener::bind(v6_addr).await {
                let st_v6 = Arc::clone(&state);
                eprintln!("[vllm-rust-serve] Also listening on http://{}", v6_addr);
                tokio::spawn(async move {
                    loop {
                        let Ok((stream, _)) = v6_listener.accept().await else {
                            continue;
                        };
                        let _ = stream.set_nodelay(true);
                        let io = TokioIo::new(stream);
                        let st = Arc::clone(&st_v6);
                        tokio::spawn(async move {
                            let svc = service_fn(move |req| handle_request(req, Arc::clone(&st)));
                            if let Err(err) = http1::Builder::new()
                                .keep_alive(true)
                                .pipeline_flush(true)
                                .writev(true)
                                .serve_connection(io, svc)
                                .await
                            {
                                let msg = err.to_string();
                                if !msg.contains("connection closed") && !msg.contains("aborted") {
                                    eprintln!("[vllm-rust-serve] v6 connection error: {msg}");
                                }
                            }
                        });
                    }
                });
            }
        }
    }

    loop {
        let (stream, _) = listener.accept().await?;
        let _ = stream.set_nodelay(true);
        let io = TokioIo::new(stream);
        let st = Arc::clone(&state);
        tokio::spawn(async move {
            let svc = service_fn(move |req| handle_request(req, Arc::clone(&st)));
            if let Err(err) = http1::Builder::new()
                .keep_alive(true)
                .pipeline_flush(true)
                .writev(true)
                .serve_connection(io, svc)
                .await
            {
                let msg = err.to_string();
                if !msg.contains("connection closed") && !msg.contains("aborted") {
                    eprintln!("[vllm-rust-serve] connection error: {msg}");
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cors_and_pna_headers_echo_origin_and_request_headers() {
        let mut resp = empty_resp(StatusCode::NO_CONTENT);
        apply_cors_headers(
            &mut resp,
            Some("https://thelogygames.com"),
            Some("authorization, content-type"),
        );
        let h = resp.headers();
        assert_eq!(
            h.get(hyper::header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .and_then(|v| v.to_str().ok()),
            Some("https://thelogygames.com")
        );
        assert_eq!(
            h.get(hyper::header::ACCESS_CONTROL_ALLOW_CREDENTIALS)
                .and_then(|v| v.to_str().ok()),
            Some("true")
        );
        assert_eq!(
            h.get("access-control-allow-private-network")
                .and_then(|v| v.to_str().ok()),
            Some("true")
        );
        assert_eq!(
            h.get(hyper::header::ACCESS_CONTROL_ALLOW_HEADERS)
                .and_then(|v| v.to_str().ok()),
            Some("authorization, content-type")
        );
        assert!(h
            .get(hyper::header::ACCESS_CONTROL_ALLOW_METHODS)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|m| m.contains("POST") && m.contains("OPTIONS")));
    }
}
