//! Zero-shim native Rust HTTP/1.1 + SSE serving frontend and Aiko Super Inference Engine
//! dashboard (`vllm-rust-serve`).
//!
//! Modes:
//! - `--mode proxy` (default): Zero-buffer SSE reverse proxy + native Rust dashboard,
//!   telemetry, Prometheus metrics scraping, and request monitor in front of a GPU backend
//!   (default backend `127.0.0.1:8107`, never touching port `8106`).
//! - `--mode native`: Hooks directly into the pure-Rust `aiko-infer` engine (Phase D).

mod dashboard;
mod telemetry;

use aiko_engine_core::sampler::SamplingParams;
use aiko_engine_core::tekken::{
    ChatMessage, ChatToolCall, MistralOutputParser, MistralParsedEvent,
};
use aiko_infer::AikoNativeEngine;
use bytes::Bytes;
use dashboard::{parse_prometheus_bench_metrics, AikoDashboard};
use http_body_util::{combinators::BoxBody, BodyExt, Empty, Full, StreamBody};
use hyper::body::{Body, Frame, Incoming};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode, Uri};
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use hyper_util::rt::{TokioExecutor, TokioIo};
use serde::Serialize;
use std::collections::VecDeque;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::pin::Pin;
use std::process::{Child, Command};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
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

struct AppState {
    backend_host: String,
    backend_port: u16,
    gpu_index: i32,
    served_model_name: String,
    client: Client<HttpConnector, BoxBody<Bytes, hyper::Error>>,
    metrics: Metrics,
    dash: Arc<AikoDashboard>,
    native_engine: Option<Arc<AikoNativeEngine>>,
}

#[derive(Serialize)]
struct RustStatusResponse {
    server: &'static str,
    mode: String,
    uptime_secs: f64,
    backend: String,
    total_requests: u64,
    active_requests: u64,
    total_errors: u64,
    ttft_ms_last: Option<f64>,
    ttft_ms_p50: Option<f64>,
    ttft_ms_p95: Option<f64>,
    wddm: WddmJson,
    nvml: NvmlJson,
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
) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(192 + rid.len() + model_id.len());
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
        "\",\"choices\":[],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}\n\n",
        prompt_tokens,
        completion_tokens,
        prompt_tokens + completion_tokens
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

/// Zero-buffer streaming body wrapper that taps SSE chunks for live dashboard stats.
struct TapBody {
    inner: Incoming,
    dash: Arc<AikoDashboard>,
    req_id: String,
    status: u16,
    finished: bool,
}

impl Body for TapBody {
    type Data = Bytes;
    type Error = hyper::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        match Pin::new(&mut self.inner).poll_frame(cx) {
            Poll::Ready(Some(Ok(frame))) => {
                if let Some(data) = frame.data_ref() {
                    self.dash.feed_sse_chunk(&self.req_id, data);
                }
                Poll::Ready(Some(Ok(frame)))
            }
            Poll::Ready(Some(Err(e))) => {
                if !self.finished {
                    self.finished = true;
                    self.dash
                        .finish_request(&self.req_id, self.status, Some(e.to_string()));
                }
                Poll::Ready(Some(Err(e)))
            }
            Poll::Ready(None) => {
                if !self.finished {
                    self.finished = true;
                    self.dash.finish_request(&self.req_id, self.status, None);
                }
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

impl Drop for TapBody {
    fn drop(&mut self) {
        if !self.finished {
            self.finished = true;
            self.dash.finish_request(&self.req_id, self.status, None);
        }
    }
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

async fn handle_request(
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
        let payload = RustStatusResponse {
            server: "vllm-rust-serve/0.2.0",
            mode: state.dash.engine_mode.clone(),
            uptime_secs: state.metrics.started_at.elapsed().as_secs_f64(),
            backend: format!("http://{}:{}", state.backend_host, state.backend_port),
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
                return Ok(full_json(
                    StatusCode::OK,
                    state.dash.snapshot_json().to_string(),
                ))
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
                let mut b_rx = dash.state_tx.subscribe();
                tokio::spawn(async move {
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
            "/v1/load" => {
                return Ok(full_json(
                    StatusCode::OK,
                    r#"{"ok":true,"message":"Model is already loaded."}"#.into(),
                ));
            }
            "/v1/unload" => {
                return Ok(full_json(
                    StatusCode::BAD_REQUEST,
                    r#"{"error":{"message":"Dynamic unload is not supported in single-model mode."}}"#.into(),
                ));
            }
            _ => {}
        }
    }

    // Native zero-Python inference endpoints when `--mode native` is active!
    if let Some(ref eng) = state.native_engine {
        if method == Method::GET && path == "/health" {
            return Ok(empty_resp(StatusCode::OK));
        }
        if method == Method::GET && path == "/version" {
            return Ok(full_json(
                StatusCode::OK,
                r#"{"version":"0.34.0-aiko-rust-native"}"#.to_string(),
            ));
        }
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
            return Ok(Response::builder()
                .status(StatusCode::OK)
                .header(
                    hyper::header::CONTENT_TYPE,
                    "text/plain; version=0.0.4; charset=utf-8",
                )
                .body(Full::new(Bytes::from(body)).map_err(|e| match e {}).boxed())
                .unwrap());
        }
        if method == Method::GET && path == "/v1/models" {
            let mut model_obj = serde_json::json!({
                "id": state.served_model_name,
                "object": "model",
                "owned_by": "aiko-super-inference-engine-rust"
            });
            if let Some(ref eng) = state.native_engine {
                model_obj["max_model_len"] = serde_json::json!(eng.max_seq_len);
            }
            let body = serde_json::json!({
                "object": "list",
                "data": [model_obj]
            })
            .to_string();
            return Ok(full_json(StatusCode::OK, body));
        }
        if method == Method::POST && (path == "/v1/completions" || path == "/v1/chat/completions") {
            let is_chat = path == "/v1/chat/completions";
            let raw = req.into_body().collect().await?.to_bytes();
            let req_json: serde_json::Value = serde_json::from_slice(&raw).unwrap_or_default();
            let rid = state.dash.begin_request(&path, &req_json);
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
            let logprobs_k = req_json
                .get("logprobs")
                .and_then(|x| x.as_u64())
                .unwrap_or(0)
                .min(20) as usize;
            let prompt_tokens = if is_chat {
                let msgs: Vec<ChatMessage> = req_json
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
                                                let name = func
                                                    .get("name")
                                                    .and_then(|x| x.as_str())?
                                                    .to_string();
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
                                    reasoning_content,
                                    tool_calls,
                                    tool_call_id,
                                }
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                eng.encode_chat_full(
                    &msgs,
                    tools_json.as_deref(),
                    reasoning_effort.as_deref(),
                    enable_thinking,
                )
            } else {
                let p = req_json
                    .get("prompt")
                    .and_then(|x| x.as_str())
                    .unwrap_or("");
                eng.tokenizer.encode(p, true, false)
            };
            if prompt_tokens.len() >= eng.max_seq_len {
                let err_msg = format!(
                    "This model's maximum context length is {} tokens, however your prompt has {} tokens.",
                    eng.max_seq_len,
                    prompt_tokens.len()
                );
                state.dash.finish_request(&rid, 400, Some(err_msg.clone()));
                return Ok(full_json(
                    StatusCode::BAD_REQUEST,
                    serde_json::json!({
                        "error": {
                            "message": err_msg,
                            "type": "invalid_request_error",
                            "code": "context_length_exceeded"
                        }
                    })
                    .to_string(),
                ));
            }
            let avail = eng.max_seq_len.saturating_sub(prompt_tokens.len()).max(1);
            let max_tokens = req_json
                .get("max_tokens")
                .or_else(|| req_json.get("max_completion_tokens"))
                .and_then(|x| x.as_u64())
                .map(|v| (v as usize).min(avail).max(1))
                .unwrap_or_else(|| avail.clamp(1, 32768));
            let sp = SamplingParams {
                temperature,
                top_p,
                top_k: 0,
                min_p,
                max_tokens,
                seed,
                stop: Vec::new(),
            };
            let model_id = state.served_model_name.clone();
            let eng_c = Arc::clone(eng);
            let dash_c = Arc::clone(&state.dash);
            let rid_c = rid.clone();

            if stream {
                struct NativeStreamGuard {
                    tx: mpsc::UnboundedSender<Result<Frame<Bytes>, hyper::Error>>,
                    dash: Arc<AikoDashboard>,
                    rid: String,
                    model_id: String,
                    is_chat: bool,
                    parser: Option<Arc<std::sync::Mutex<MistralOutputParser>>>,
                    finished: std::sync::atomic::AtomicBool,
                }
                impl NativeStreamGuard {
                    fn mark_finished(&self, status: u16, err: Option<String>) {
                        if !self
                            .finished
                            .swap(true, std::sync::atomic::Ordering::AcqRel)
                        {
                            self.dash.finish_request(&self.rid, status, err);
                        }
                    }
                }
                impl Drop for NativeStreamGuard {
                    fn drop(&mut self) {
                        if self
                            .finished
                            .swap(true, std::sync::atomic::Ordering::AcqRel)
                        {
                            return;
                        }
                        let mut has_tools = false;
                        if self.is_chat {
                            if let Some(ref parser_arc) = self.parser {
                                let mut events = Vec::new();
                                if let Ok(mut p) = parser_arc.lock() {
                                    p.finish(&mut events);
                                    has_tools = p.has_tool_calls();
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
                            let fr = if has_tools { "tool_calls" } else { "length" };
                            let fline =
                                format_native_chat_finish_sse(&self.rid, &self.model_id, fr);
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
                        self.dash.finish_request(&self.rid, 200, None);
                    }
                }

                let (tx, rx) = mpsc::unbounded_channel();
                let model_id_cb = model_id.clone();
                let rid_cb = rid_c.clone();
                let dash_cb = Arc::clone(&dash_c);
                let cb: aiko_infer::engine::StreamCallback = if is_chat {
                    let parser = Arc::new(std::sync::Mutex::new(MistralOutputParser::new()));
                    let guard = NativeStreamGuard {
                        tx: tx.clone(),
                        dash: Arc::clone(&dash_cb),
                        rid: rid_cb.clone(),
                        model_id: model_id_cb.clone(),
                        is_chat: true,
                        parser: Some(Arc::clone(&parser)),
                        finished: std::sync::atomic::AtomicBool::new(false),
                    };
                    let tok_cb = Arc::clone(&eng_c.tokenizer);
                    Arc::new(move |item| match item {
                        Ok(chunk) => {
                            let mut alive = true;
                            let mut has_tools = false;
                            let mut events = Vec::with_capacity(4);
                            if let Ok(mut p) = parser.lock() {
                                if let Some(tid) = chunk.token_id {
                                    p.push_token(&tok_cb, tid, &mut events);
                                }
                                if chunk.finish_reason.is_some() {
                                    p.finish(&mut events);
                                }
                                has_tools = p.has_tool_calls();
                            }
                            let mut emitted_dash = false;
                            for ev in events {
                                match ev {
                                    MistralParsedEvent::Reasoning(txt) => {
                                        emitted_dash = true;
                                        dash_cb.record_native_token(
                                            &rid_cb,
                                            "",
                                            &txt,
                                            chunk.prompt_tokens,
                                            chunk.completion_tokens,
                                        );
                                        let line = format_native_chat_delta_sse(
                                            &rid_cb,
                                            &model_id_cb,
                                            "reasoning_content",
                                            &txt,
                                        );
                                        if tx.send(Ok(Frame::data(Bytes::from(line)))).is_err() {
                                            alive = false;
                                        }
                                    }
                                    MistralParsedEvent::Content(txt) => {
                                        emitted_dash = true;
                                        dash_cb.record_native_token(
                                            &rid_cb,
                                            &txt,
                                            "",
                                            chunk.prompt_tokens,
                                            chunk.completion_tokens,
                                        );
                                        let line = format_native_chat_delta_sse(
                                            &rid_cb,
                                            &model_id_cb,
                                            "content",
                                            &txt,
                                        );
                                        if tx.send(Ok(Frame::data(Bytes::from(line)))).is_err() {
                                            alive = false;
                                        }
                                    }
                                    MistralParsedEvent::ToolCallStart { index, id, name } => {
                                        emitted_dash = true;
                                        dash_cb.record_native_token(
                                            &rid_cb,
                                            "",
                                            "",
                                            chunk.prompt_tokens,
                                            chunk.completion_tokens,
                                        );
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
                                    }
                                }
                            }
                            if !emitted_dash {
                                dash_cb.record_native_token(
                                    &rid_cb,
                                    "",
                                    "",
                                    chunk.prompt_tokens,
                                    chunk.completion_tokens,
                                );
                            }
                            if let Some(fr) = chunk.finish_reason.as_deref() {
                                let final_fr = if fr == "stop" && has_tools {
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
                                    );
                                    let _ = tx.send(Ok(Frame::data(Bytes::from(usage_line))));
                                }
                                let _ = tx
                                    .send(Ok(Frame::data(Bytes::from_static(b"data: [DONE]\n\n"))));
                                guard.mark_finished(200, None);
                                return false;
                            }
                            alive
                        }
                        Err(e) => {
                            let _ =
                                tx.send(Ok(Frame::data(Bytes::from_static(b"data: [DONE]\n\n"))));
                            guard.mark_finished(500, Some(e));
                            false
                        }
                    })
                } else {
                    let guard = NativeStreamGuard {
                        tx: tx.clone(),
                        dash: Arc::clone(&dash_cb),
                        rid: rid_cb.clone(),
                        model_id: model_id_cb.clone(),
                        is_chat: false,
                        parser: None,
                        finished: std::sync::atomic::AtomicBool::new(false),
                    };
                    Arc::new(move |item| match item {
                        Ok(chunk) => {
                            let line = format_native_sse_chunk(
                                &rid_cb,
                                &model_id_cb,
                                false,
                                &chunk.text,
                                chunk.finish_reason.as_deref(),
                            );
                            dash_cb.record_native_token(
                                &rid_cb,
                                &chunk.text,
                                "",
                                chunk.prompt_tokens,
                                chunk.completion_tokens,
                            );
                            let alive = tx.send(Ok(Frame::data(Bytes::from(line)))).is_ok();
                            if chunk.finish_reason.is_some() {
                                if include_usage && alive {
                                    let usage_line = format_native_sse_usage(
                                        &rid_cb,
                                        &model_id_cb,
                                        false,
                                        chunk.prompt_tokens,
                                        chunk.completion_tokens,
                                    );
                                    let _ = tx.send(Ok(Frame::data(Bytes::from(usage_line))));
                                }
                                let _ = tx
                                    .send(Ok(Frame::data(Bytes::from_static(b"data: [DONE]\n\n"))));
                                guard.mark_finished(200, None);
                                return false;
                            }
                            alive
                        }
                        Err(e) => {
                            let _ =
                                tx.send(Ok(Frame::data(Bytes::from_static(b"data: [DONE]\n\n"))));
                            guard.mark_finished(500, Some(e));
                            false
                        }
                    })
                };
                if let Err(e) = eng_c.submit_stream_cb(prompt_tokens, &sp, 0, cb) {
                    dash_c.finish_request(&rid_c, 500, Some(e.clone()));
                    return Ok(full_json(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        serde_json::json!({"error": e}).to_string(),
                    ));
                }
                return Ok(sse_unbounded_stream_resp(rx));
            }
            if is_chat {
                let tok_ns = Arc::clone(&eng_c.tokenizer);
                let dash_ns = Arc::clone(&state.dash);
                let rid_ns = rid.clone();
                let out = tokio::task::spawn_blocking(move || {
                    let mut parser = MistralOutputParser::new();
                    let mut reasoning = String::new();
                    let mut content = String::new();
                    let mut tool_calls: Vec<ChatToolCall> = Vec::new();
                    let mut events = Vec::new();
                    let res = eng_c.generate_text_with_logprobs(
                        prompt_tokens,
                        &sp,
                        logprobs_k,
                        |chunk| {
                            events.clear();
                            if let Some(tid) = chunk.token_id {
                                parser.push_token(&tok_ns, tid, &mut events);
                            }
                            if chunk.finish_reason.is_some() {
                                parser.finish(&mut events);
                            }
                            let mut emitted = false;
                            for ev in events.drain(..) {
                                match ev {
                                    MistralParsedEvent::Reasoning(s) => {
                                        emitted = true;
                                        dash_ns.record_native_token(
                                            &rid_ns,
                                            "",
                                            &s,
                                            chunk.prompt_tokens,
                                            chunk.completion_tokens,
                                        );
                                        reasoning.push_str(&s);
                                    }
                                    MistralParsedEvent::Content(s) => {
                                        emitted = true;
                                        dash_ns.record_native_token(
                                            &rid_ns,
                                            &s,
                                            "",
                                            chunk.prompt_tokens,
                                            chunk.completion_tokens,
                                        );
                                        content.push_str(&s);
                                    }
                                    MistralParsedEvent::ToolCallStart { index, id, name } => {
                                        emitted = true;
                                        dash_ns.record_native_token(
                                            &rid_ns,
                                            "",
                                            "",
                                            chunk.prompt_tokens,
                                            chunk.completion_tokens,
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
                                        if let Some(tc) = tool_calls.get_mut(index) {
                                            tc.arguments.push_str(&delta);
                                        }
                                    }
                                }
                            }
                            if !emitted {
                                dash_ns.record_native_token(
                                    &rid_ns,
                                    "",
                                    "",
                                    chunk.prompt_tokens,
                                    chunk.completion_tokens,
                                );
                            }
                            true
                        },
                    );
                    res.map(|(_, pt, ct, _)| (reasoning, content, tool_calls, pt, ct))
                })
                .await;
                return match out {
                    Ok(Ok((reasoning, content, tool_calls, pt, ct))) => {
                        state.dash.finish_request(&rid, 200, None);
                        let has_tools = !tool_calls.is_empty();
                        let finish_reason = if ct >= max_tokens {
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
                        let resp_json = serde_json::json!({
                            "id": rid,
                            "object": "chat.completion",
                            "model": model_id,
                            "choices": [{
                                "index": 0,
                                "message": serde_json::Value::Object(msg_obj),
                                "finish_reason": finish_reason,
                            }],
                            "usage": { "prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct }
                        });
                        Ok(full_json(StatusCode::OK, resp_json.to_string()))
                    }
                    Ok(Err(e)) => {
                        state.dash.finish_request(&rid, 500, Some(e.clone()));
                        Ok(full_json(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            serde_json::json!({"error": {"message": e}}).to_string(),
                        ))
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        state.dash.finish_request(&rid, 500, Some(msg.clone()));
                        Ok(full_json(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            serde_json::json!({"error": {"message": msg}}).to_string(),
                        ))
                    }
                };
            }
            let dash_ns = Arc::clone(&state.dash);
            let rid_ns = rid.clone();
            let out = tokio::task::spawn_blocking(move || {
                eng_c.generate_text_with_logprobs(prompt_tokens, &sp, logprobs_k, |chunk| {
                    dash_ns.record_native_token(
                        &rid_ns,
                        &chunk.text,
                        "",
                        chunk.prompt_tokens,
                        chunk.completion_tokens,
                    );
                    true
                })
            })
            .await;
            return match out {
                Ok(Ok((text, pt, ct, top_lps))) => {
                    state.dash.finish_request(&rid, 200, None);
                    let finish_reason = if ct >= max_tokens { "length" } else { "stop" };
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
                    let resp_json = serde_json::json!({
                        "id": rid,
                        "object": "text_completion",
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "text": text,
                            "logprobs": lp_json,
                            "finish_reason": finish_reason,
                        }],
                        "usage": { "prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct }
                    });
                    Ok(full_json(StatusCode::OK, resp_json.to_string()))
                }
                Ok(Err(e)) => {
                    state.dash.finish_request(&rid, 500, Some(e.clone()));
                    Ok(full_json(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        serde_json::json!({"error": {"message": e}}).to_string(),
                    ))
                }
                Err(e) => {
                    let msg = e.to_string();
                    state.dash.finish_request(&rid, 500, Some(msg.clone()));
                    Ok(full_json(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        serde_json::json!({"error": {"message": msg}}).to_string(),
                    ))
                }
            };
        }
        return Ok(full_json(
            StatusCode::NOT_FOUND,
            r#"{"error":{"message":"not found"}}"#.to_string(),
        ));
    }

    // Reverse proxy everything else (inference endpoints, /health, /v1/models, /metrics, etc.)
    let is_inference = path.starts_with("/v1/chat/completions")
        || path.starts_with("/v1/completions")
        || path.starts_with("/v1/messages")
        || path.starts_with("/v1/responses");

    let t0 = Instant::now();
    state.metrics.total_requests.fetch_add(1, Ordering::Relaxed);
    state
        .metrics
        .active_requests
        .fetch_add(1, Ordering::Relaxed);
    let _active_guard = ActiveGuard(&state.metrics.active_requests);

    let path_and_query = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str())
        .unwrap_or("/");
    let uri_str = format!(
        "http://{}:{}{}",
        state.backend_host, state.backend_port, path_and_query
    );
    let uri: Uri = match uri_str.parse() {
        Ok(u) => u,
        Err(_) => {
            state.metrics.total_errors.fetch_add(1, Ordering::Relaxed);
            return Ok(empty_resp(StatusCode::BAD_REQUEST));
        }
    };

    let (mut parts, incoming_body) = req.into_parts();
    parts.uri = uri;
    parts.headers.remove(hyper::header::HOST);

    #[derive(serde::Deserialize)]
    struct ReqMeta<'a> {
        #[serde(borrow)]
        model: Option<std::borrow::Cow<'a, str>>,
        stream: Option<bool>,
    }

    let (tap_req_id, upstream_body): (Option<String>, RespBody) = if is_inference {
        let bytes = incoming_body.collect().await?.to_bytes();
        let meta: ReqMeta<'_> = serde_json::from_slice(&bytes).unwrap_or(ReqMeta {
            model: None,
            stream: None,
        });
        let rid = state.dash.begin_request_meta(
            &path,
            meta.model.as_deref(),
            meta.stream.unwrap_or(false),
            bytes.len(),
        );
        let b = Full::new(bytes).map_err(|never| match never {}).boxed();
        (Some(rid), b)
    } else {
        (None, incoming_body.boxed())
    };

    let upstream_req = Request::from_parts(parts, upstream_body);
    let resp = match state.client.request(upstream_req).await {
        Ok(r) => r,
        Err(e) => {
            state.metrics.total_errors.fetch_add(1, Ordering::Relaxed);
            if let Some(ref rid) = tap_req_id {
                state.dash.finish_request(
                    rid,
                    StatusCode::BAD_GATEWAY.as_u16(),
                    Some(e.to_string()),
                );
            }
            let msg = serde_json::json!({
                "error": {
                    "message": format!("Rust frontend backend error: {e}"),
                    "type": "backend_unavailable"
                }
            })
            .to_string();
            return Ok(full_json(StatusCode::BAD_GATEWAY, msg));
        }
    };

    if is_inference {
        state
            .metrics
            .record_ttft(t0.elapsed().as_secs_f64() * 1000.0);
    }

    let (mut resp_parts, resp_body) = resp.into_parts();
    resp_parts.headers.insert(
        "x-served-by",
        hyper::header::HeaderValue::from_static("vllm-rust-serve"),
    );

    if let Some(rid) = tap_req_id {
        let status_u16 = resp_parts.status.as_u16();
        let tapped = TapBody {
            inner: resp_body,
            dash: Arc::clone(&state.dash),
            req_id: rid,
            status: status_u16,
            finished: false,
        };
        Ok(Response::from_parts(resp_parts, tapped.boxed()))
    } else {
        Ok(Response::from_parts(resp_parts, resp_body.boxed()))
    }
}

struct CliConfig {
    mode: String,
    host: String,
    port: u16,
    backend_host: String,
    backend_port: u16,
    gpu_index: i32,
    model_name: String,
    model_name_explicit: bool,
    max_context: u64,
    max_context_explicit: bool,
    max_model_len: Option<usize>,
    gpu_memory_utilization: f64,
    max_slots: u64,
    web_dir: PathBuf,
    docs_dir: Option<PathBuf>,
    ssd_report: Option<PathBuf>,
    model_dir: Option<PathBuf>,
    kernels_dll: Option<PathBuf>,
    launch_python: Option<String>,
    launch_script: Option<String>,
    extra_backend_args: Vec<String>,
}

fn print_help() {
    println!(
        "vllm-rust-serve 0.2.0 — Native Rust Aiko Super Inference Engine server & dashboard\n\
         Options:\n  \
           --mode proxy|native       Serving mode (default: proxy)\n  \
           --host ADDR               Bind host (default: 0.0.0.0)\n  \
           --port PORT               Listen port (default: 8105)\n  \
           --backend-host ADDR       Upstream GPU backend host (default: 127.0.0.1)\n  \
           --backend-port PORT       Upstream GPU backend port (default: 8107)\n  \
           --gpu INDEX               GPU index for WDDM/NVML status (default: 0)\n  \
           --model-name NAME         Served model name (default: NemoChonk-Nano-95B-A7B-Preview)\n  \
           --max-context N           Context length shown in dashboard (default: 1048576 proxy, max_seq_len native)\n  \
           --max-model-len N         Max context tokens for --mode native (default: 1048576)\n  \
           --gpu-memory-utilization F VRAM fraction for native KV auto-sizing (default: 0.97)\n  \
           --max-slots N             Concurrency slots shown in dashboard (default: 64)\n  \
           --web-dir PATH            Path to aiko_dashboard/web static assets\n  \
           --docs-dir PATH           Repo root for /api/docs/search & read\n  \
           --ssd-report PATH         Path to ssd_expert_limit_report.json\n  \
           --model-dir PATH          Checkpoint dir for zero-Python --mode native\n  \
           --kernels-dll PATH        Path to aiko_kernels.dll (default: beside exe)\n  \
           --launch-python PATH      Optional backend Python executable\n  \
           --launch-script PATH      Optional backend launcher script\n  \
           --help                    Print this help and exit"
    );
}

fn parse_args() -> CliConfig {
    let mut cfg = CliConfig {
        mode: "proxy".to_string(),
        host: "0.0.0.0".to_string(),
        port: 8105,
        backend_host: "127.0.0.1".to_string(),
        backend_port: 8107,
        gpu_index: 0,
        model_name: "NemoChonk-Nano-95B-A7B-Preview".to_string(),
        model_name_explicit: false,
        max_context: 1_048_576,
        max_context_explicit: false,
        max_model_len: None,
        gpu_memory_utilization: 0.97,
        max_slots: 64,
        web_dir: PathBuf::from("vllm/entrypoints/serve/aiko_dashboard/web"),
        docs_dir: Some(PathBuf::from(".")),
        ssd_report: None,
        model_dir: None,
        kernels_dll: None,
        launch_python: None,
        launch_script: None,
        extra_backend_args: Vec::new(),
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            "--mode" => {
                if let Some(v) = args.next() {
                    cfg.mode = v;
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
            "--backend-host" => {
                if let Some(v) = args.next() {
                    cfg.backend_host = v;
                }
            }
            "--backend-port" => {
                if let Some(v) = args.next() {
                    cfg.backend_port = v.parse().expect("invalid --backend-port");
                }
            }
            "--gpu" => {
                if let Some(v) = args.next() {
                    cfg.gpu_index = v.parse().expect("invalid --gpu");
                }
            }
            "--model-name" => {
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
                }
            }
            "--web-dir" => {
                if let Some(v) = args.next() {
                    cfg.web_dir = PathBuf::from(v);
                }
            }
            "--docs-dir" => {
                cfg.docs_dir = args.next().map(PathBuf::from);
            }
            "--ssd-report" => {
                cfg.ssd_report = args.next().map(PathBuf::from);
            }
            "--model-dir" => {
                cfg.model_dir = args.next().map(PathBuf::from);
            }
            "--kernels-dll" => {
                cfg.kernels_dll = args.next().map(PathBuf::from);
            }
            "--launch-python" => {
                cfg.launch_python = args.next();
            }
            "--launch-script" => {
                cfg.launch_script = args.next();
            }
            "--" => {
                cfg.extra_backend_args.extend(args);
                break;
            }
            other => {
                eprintln!("Unknown arg ignored: {other}");
            }
        }
    }
    cfg
}

struct ChildGuard(Option<Child>);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let cfg = parse_args();

    let _child_guard = if let (Some(py), Some(script)) = (&cfg.launch_python, &cfg.launch_script) {
        eprintln!(
            "[vllm-rust-serve] Launching GPU backend on {}:{} via {} {}",
            cfg.backend_host, cfg.backend_port, py, script
        );
        let mut cmd = Command::new(py);
        cmd.arg(script)
            .arg("--host")
            .arg(&cfg.backend_host)
            .arg("--port")
            .arg(cfg.backend_port.to_string())
            .args(&cfg.extra_backend_args);
        let child = cmd.spawn()?;
        ChildGuard(Some(child))
    } else {
        ChildGuard(None)
    };

    let mut connector = HttpConnector::new();
    connector.set_nodelay(true);
    connector.set_keepalive(Some(Duration::from_secs(60)));
    connector.set_connect_timeout(Some(Duration::from_secs(10)));

    let client: Client<HttpConnector, BoxBody<Bytes, hyper::Error>> =
        Client::builder(TokioExecutor::new())
            .pool_idle_timeout(Duration::from_secs(120))
            .pool_max_idle_per_host(32)
            .http1_title_case_headers(false)
            .build(connector);

    let native_engine = if cfg.mode == "native" {
        let model_dir = cfg
            .model_dir
            .clone()
            .expect("--mode native requires --model-dir <path>");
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
        eprintln!(
            "[vllm-rust-serve] Loading ZERO-PYTHON native engine from {:?} using {:?} (max_seq_len={}, gpu_mem_util={:.2})",
            model_dir, dll_path, native_max_seq_len, cfg.gpu_memory_utilization
        );
        let eng = AikoNativeEngine::load(
            &model_dir,
            &dll_path,
            cfg.gpu_index,
            native_max_seq_len,
            6144,
            cfg.gpu_memory_utilization,
            local_budget,
        )?;
        let served_label = if cfg.model_name_explicit {
            &cfg.model_name
        } else {
            &eng.model_name
        };
        eprintln!(
            "[vllm-rust-serve] Native engine READY: {} (vocab={}, max_seq_len={}, kv_tokens={} ({} blks), ZERO Python)",
            served_label, eng.vocab_size, eng.max_seq_len, eng.total_kv_slots, eng.num_kv_blocks
        );
        Some(eng)
    } else {
        None
    };

    let served_model_name = match (&native_engine, cfg.model_name_explicit) {
        (Some(_), true) | (None, _) => cfg.model_name.clone(),
        (Some(eng), false) => eng.model_name.clone(),
    };
    let effective_max_context = match (&native_engine, cfg.max_context_explicit) {
        (Some(eng), false) => eng.max_seq_len as u64,
        _ => cfg.max_context,
    };

    let dash = AikoDashboard::new(
        served_model_name.clone(),
        effective_max_context,
        cfg.max_slots,
        cfg.mode.clone(),
        cfg.web_dir.clone(),
        cfg.docs_dir.clone(),
        cfg.ssd_report.clone(),
    );

    if let Some(ref eng) = native_engine {
        let tel_eng = Arc::clone(eng);
        let tel_dash = Arc::clone(&dash);
        tokio::spawn(async move {
            let mut iv = tokio::time::interval(std::time::Duration::from_millis(500));
            loop {
                iv.tick().await;
                let s = tel_eng.telemetry_snapshot();
                let kv_pct = if s.kv_blocks_total > 0 {
                    (s.kv_blocks_used as f64) / (s.kv_blocks_total as f64)
                } else {
                    0.0
                };
                tel_dash.update_bench_metrics(dashboard::BenchMetrics {
                    prefix_cache_hits: s.prefix_cache_hits as f64,
                    prefix_cache_queries: s.prefix_cache_queries as f64,
                    spec_drafts: s.spec_drafts as f64,
                    spec_draft_tokens: s.spec_draft_tokens as f64,
                    spec_accepted_tokens: s.spec_accepted_tokens as f64,
                    dynamic_mtp_k: Some(s.dynamic_mtp_k as f64),
                    num_requests_running: s.num_requests_running as f64,
                    num_requests_waiting: s.num_requests_waiting as f64,
                    kv_cache_usage_perc: kv_pct,
                    num_preemptions: 0.0,
                });
            }
        });
    }

    // Background Prometheus /metrics poller in proxy mode.
    if cfg.mode == "proxy" {
        let poll_client = client.clone();
        let poll_dash = Arc::clone(&dash);
        let metrics_uri_str = format!("http://{}:{}/metrics", cfg.backend_host, cfg.backend_port);
        tokio::spawn(async move {
            let mut iv = tokio::time::interval(Duration::from_secs(2));
            loop {
                iv.tick().await;
                let Ok(uri) = metrics_uri_str.parse::<Uri>() else {
                    continue;
                };
                let req = Request::builder()
                    .method(Method::GET)
                    .uri(uri)
                    .body(Empty::new().map_err(|never| match never {}).boxed());
                let Ok(req) = req else { continue };
                if let Ok(resp) = poll_client.request(req).await {
                    if resp.status().is_success() {
                        if let Ok(body) = resp.into_body().collect().await {
                            let raw_bytes = body.to_bytes();
                            let text = String::from_utf8_lossy(&raw_bytes);
                            let bm = parse_prometheus_bench_metrics(&text);
                            poll_dash.update_bench_metrics(bm);
                        }
                    }
                }
            }
        });
    }

    let state = Arc::new(AppState {
        backend_host: cfg.backend_host.clone(),
        backend_port: cfg.backend_port,
        gpu_index: cfg.gpu_index,
        served_model_name,
        client,
        metrics: Metrics::new(),
        dash,
        native_engine,
    });

    let addr: SocketAddr = format!("{}:{}", cfg.host, cfg.port).parse()?;
    let listener = TcpListener::bind(addr).await?;
    let nvml = query_nvml_clocks(cfg.gpu_index.max(0) as u32);
    let wddm = query_wddm_memory(cfg.gpu_index);
    let gib = (1024.0_f64).powi(3);
    eprintln!(
        "[vllm-rust-serve] mode={} Listening on http://{} -> backend http://{}:{} | web={:?} | GPU {}: {} MHz core ({:+} MHz), {} MHz mem ({:+} MHz), WDDM local={:.2}/{:.2} GiB, shared={:.3} GiB, VA={}b",
        cfg.mode,
        addr,
        cfg.backend_host,
        cfg.backend_port,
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
