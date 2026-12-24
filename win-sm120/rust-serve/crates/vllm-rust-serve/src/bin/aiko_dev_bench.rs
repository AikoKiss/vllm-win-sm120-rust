//! `aiko-dev-bench` — Sidecar Latency Waterfall, Correctness & Bug-Hunter Benchmark CLI
//! for `vllm-rust-serve` (`vllm-win-sm120-rust`).
//!
//! Runs alongside a live `vllm-rust-serve` daemon (`--url http://127.0.0.1:8105`), automatically
//! toggling `/v1/dev/telemetry` during the run to capture microsecond server-side stage waterfalls,
//! client-side wire TTFM & ITL jitter, prefix-cache greedy determinism, stream-vs-nonstream parity,
//! thinking/JSON/tool-call parser hygiene, multi-slot concurrency isolation, mid-stream abort slot
//! cleanup, and WDDM/NVML hardware health deltas.

use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper::{Method, Request, Uri};
use hyper_util::rt::TokioIo;
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::net::TcpStream;

static NONCE_SEQ: AtomicU64 = AtomicU64::new(1);

fn fresh_nonce(tag: &str) -> String {
    let seq = NONCE_SEQ.fetch_add(1, Ordering::Relaxed);
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    format!("[DEVBENCH-{tag}-{ms:x}-{seq}]")
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

#[derive(Debug, Clone, Serialize)]
struct PctSummary {
    count: usize,
    min: f64,
    p50: f64,
    p95: f64,
    p99: f64,
    max: f64,
    mean: f64,
}

fn pct_summary(vals: &[f64]) -> Option<PctSummary> {
    let mut s: Vec<f64> = vals.iter().copied().filter(|x| x.is_finite()).collect();
    if s.is_empty() {
        return None;
    }
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    let sum: f64 = s.iter().sum();
    let pick = |q: f64| -> f64 {
        let idx = ((n as f64 - 1.0) * q).round() as usize;
        round3(s[idx.min(n - 1)])
    };
    Some(PctSummary {
        count: n,
        min: round3(s[0]),
        p50: pick(0.50),
        p95: pick(0.95),
        p99: pick(0.99),
        max: round3(s[n - 1]),
        mean: round3(sum / (n as f64)),
    })
}

#[derive(Debug, Clone)]
struct BenchArgs {
    base_url: String,
    suite: String,
    concurrency: Option<usize>,
    repeat: usize,
    out_json: Option<PathBuf>,
    out_md: Option<PathBuf>,
    keep_dev_telemetry: bool,
    no_toggle: bool,
    api_key: Option<String>,
}

fn print_help() {
    println!(
        "aiko-dev-bench — Sidecar Latency, Correctness & Diagnostic Benchmark for vllm-rust-serve\n\
         Usage:\n  \
           aiko-dev-bench [OPTIONS]\n\n\
         Options:\n  \
           --url URL                 Base URL of running server (default: http://127.0.0.1:8105)\n  \
           --suite SUITE             Suite: quick | all | latency | correctness | concurrency | edge (default: quick)\n  \
           --concurrency N           Parallel requests in concurrency check (default: 2 quick, 4 all)\n  \
           --repeat N                Repeat full suite N iterations for soak hunting (default: 1)\n  \
           --out PATH                Save full structured JSON report to PATH\n  \
           --md PATH                 Save Markdown scorecard report to PATH\n  \
           --keep-dev-telemetry      Keep /v1/dev/telemetry enabled after benchmark finishes\n  \
           --no-toggle               Do not toggle or clear /v1/dev/telemetry automatically\n  \
           --api-key KEY             Optional Bearer token\n  \
           --help                    Show this help message"
    );
}

fn parse_args() -> BenchArgs {
    let mut cfg = BenchArgs {
        base_url: "http://127.0.0.1:8105".to_string(),
        suite: "quick".to_string(),
        concurrency: None,
        repeat: 1,
        out_json: None,
        out_md: None,
        keep_dev_telemetry: false,
        no_toggle: false,
        api_key: std::env::var("AIKO_API_KEY").ok().filter(|s| !s.is_empty()),
    };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            "--url" => {
                if let Some(v) = args.next() {
                    cfg.base_url = v.trim_end_matches('/').to_string();
                }
            }
            "--suite" => {
                if let Some(v) = args.next() {
                    cfg.suite = v.to_ascii_lowercase();
                }
            }
            "--concurrency" | "-c" => {
                if let Some(v) = args.next() {
                    cfg.concurrency = v.parse().ok();
                }
            }
            "--repeat" | "-n" => {
                if let Some(v) = args.next() {
                    cfg.repeat = v.parse::<usize>().unwrap_or(1).max(1);
                }
            }
            "--out" => {
                cfg.out_json = args.next().map(PathBuf::from);
            }
            "--md" => {
                cfg.out_md = args.next().map(PathBuf::from);
            }
            "--keep-dev-telemetry" => {
                cfg.keep_dev_telemetry = true;
            }
            "--no-toggle" => {
                cfg.no_toggle = true;
            }
            "--api-key" => {
                cfg.api_key = args.next().filter(|s| !s.is_empty());
            }
            other => {
                eprintln!("[aiko-dev-bench] ignoring unknown flag: {other}");
            }
        }
    }
    cfg
}

#[derive(Clone)]
struct EndpointTarget {
    host_header: String,
    connect_addr: String,
    api_key: Option<String>,
}

impl EndpointTarget {
    fn from_base_url(base_url: &str, api_key: Option<String>) -> Result<Self, String> {
        let uri: Uri = base_url
            .parse()
            .map_err(|e| format!("invalid --url '{base_url}': {e}"))?;
        let host = uri
            .host()
            .ok_or_else(|| format!("missing host in --url '{base_url}'"))?;
        let port = uri.port_u16().unwrap_or(8105);
        let connect_host = if host.starts_with('[') {
            host.to_string()
        } else if host.contains(':') {
            format!("[{host}]")
        } else {
            host.to_string()
        };
        Ok(Self {
            host_header: format!("{connect_host}:{port}"),
            connect_addr: format!("{connect_host}:{port}"),
            api_key,
        })
    }

    async fn open_sender(&self) -> Result<http1::SendRequest<Full<Bytes>>, String> {
        let stream = TcpStream::connect(&self.connect_addr)
            .await
            .map_err(|e| format!("connect {} failed: {e}", self.connect_addr))?;
        let _ = stream.set_nodelay(true);
        let io = TokioIo::new(stream);
        let (sender, conn) = http1:: handshake(io)
            .await
            .map_err(|e| format!("http1 handshake failed: {e}"))?;
        tokio::spawn(async move {
            let _ = conn.await;
        });
        Ok(sender)
    }

    async fn request_json(
        &self,
        method: Method,
        path: &str,
        body: Option<&Value>,
    ) -> Result<(u16, Value, f64), String> {
        let mut sender = self.open_sender().await?;
        let payload = match body {
            Some(v) => Bytes::from(v.to_string()),
            None => Bytes::new(),
        };
        let mut builder = Request::builder()
            .method(method)
            .uri(path)
            .header("Host", &self.host_header)
            .header("Accept", "application/json");
        if body.is_some() {
            builder = builder.header("Content-Type", "application/json");
        }
        if let Some(ref k) = self.api_key {
            builder = builder.header("Authorization", format!("Bearer {k}"));
        }
        let req = builder
            .body(Full::new(payload))
            .map_err(|e| format!("build request: {e}"))?;
        let t0 = Instant::now();
        let resp = sender
            .send_request(req)
            .await
            .map_err(|e| format!("send {path}: {e}"))?;
        let status = resp.status().as_u16();
        let raw = resp
            .into_body()
            .collect()
            .await
            .map_err(|e| format!("read {path}: {e}"))?
            .to_bytes();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let val = if raw.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(&raw)
                .unwrap_or_else(|_| json!({ "_raw": String::from_utf8_lossy(&raw) }))
        };
        Ok((status, val, elapsed_ms))
    }
}

#[derive(Debug, Clone, Default)]
struct AssembledToolCall {
    id: String,
    name: String,
    arguments: String,
}

#[derive(Debug, Clone, Serialize)]
struct StreamRunResult {
    name: String,
    path: String,
    http_status: u16,
    ttfm_ms: Option<f64>,
    wall_ms: f64,
    decode_ms: f64,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    sse_events: usize,
    saw_done: bool,
    finish_reason: Option<String>,
    prefill_tok_s: Option<f64>,
    decode_tok_s: Option<f64>,
    itl_ms: Option<PctSummary>,
    content: String,
    reasoning: String,
    tool_calls_count: usize,
    tool_calls_valid_json: bool,
    error: Option<String>,
}

async fn run_sse_probe(
    target: &EndpointTarget,
    name: &str,
    path: &str,
    body: &Value,
    abort_after_events: Option<usize>,
) -> Result<(StreamRunResult, Vec<AssembledToolCall>), String> {
    let stream = TcpStream::connect(&target.connect_addr)
        .await
        .map_err(|e| format!("connect {}: {e}", target.connect_addr))?;
    let _ = stream.set_nodelay(true);
    let io = TokioIo::new(stream);
    let (mut sender, conn) = http1::handshake(io)
        .await
        .map_err(|e| format!("handshake: {e}"))?;
    let conn_task = tokio::spawn(async move {
        let _ = conn.await;
    });

    let payload = Bytes::from(body.to_string());
    let mut builder = Request::builder()
        .method(Method::POST)
        .uri(path)
        .header("Host", &target.host_header)
        .header("Content-Type", "application/json")
        .header("Accept", "text/event-stream");
    if let Some(ref k) = target.api_key {
        builder = builder.header("Authorization", format!("Bearer {k}"));
    }
    let req = builder
        .body(Full::new(payload))
        .map_err(|e| format!("build sse req: {e}"))?;

    let t0 = Instant::now();
    let resp = sender
        .send_request(req)
        .await
        .map_err(|e| format!("send sse {path}: {e}"))?;
    let http_status = resp.status().as_u16();
    let mut resp_body = resp.into_body();

    if http_status >= 400 {
        let raw = resp_body
            .collect()
            .await
            .map(|c| c.to_bytes())
            .unwrap_or_default();
        let wall_ms = round3(t0.elapsed().as_secs_f64() * 1000.0);
        return Ok((
            StreamRunResult {
                name: name.to_string(),
                path: path.to_string(),
                http_status,
                ttfm_ms: None,
                wall_ms,
                decode_ms: 0.0,
                prompt_tokens: 0,
                cached_tokens: 0,
                completion_tokens: 0,
                sse_events: 0,
                saw_done: false,
                finish_reason: None,
                prefill_tok_s: None,
                decode_tok_s: None,
                itl_ms: None,
                content: String::new(),
                reasoning: String::new(),
                tool_calls_count: 0,
                tool_calls_valid_json: true,
                error: Some(String::from_utf8_lossy(&raw).into_owned()),
            },
            Vec::new(),
        ));
    }

    let mut line_buf = String::new();
    let mut ttfm_ms: Option<f64> = None;
    let mut last_tok_at: Option<Instant> = None;
    let mut itl_deltas_ms: Vec<f64> = Vec::new();
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls: Vec<AssembledToolCall> = Vec::new();
    let mut finish_reason: Option<String> = None;
    let mut prompt_tokens = 0usize;
    let mut cached_tokens = 0usize;
    let mut completion_tokens = 0usize;
    let mut sse_events = 0usize;
    let mut saw_done = false;

    'outer: while let Some(frame_res) = resp_body.frame().await {
        let frame = frame_res.map_err(|e| format!("sse frame err: {e}"))?;
        let Ok(chunk) = frame.into_data() else {
            continue;
        };
        let now = Instant::now();
        line_buf.push_str(&String::from_utf8_lossy(&chunk));
        while let Some(nl_pos) = line_buf.find('\n') {
            let mut line = line_buf[..nl_pos].to_string();
            line_buf.drain(..=nl_pos);
            if line.ends_with('\r') {
                line.pop();
            }
            let Some(data_str) = line.strip_prefix("data: ") else {
                continue;
            };
            if data_str == "[DONE]" {
                saw_done = true;
                break 'outer;
            }
            let Ok(ev) = serde_json::from_str::<Value>(data_str) else {
                continue;
            };
            sse_events += 1;

            if let Some(u) = ev.get("usage") {
                if let Some(pt) = u.get("prompt_tokens").and_then(|x| x.as_u64()) {
                    prompt_tokens = pt as usize;
                }
                if let Some(ct) = u.get("completion_tokens").and_then(|x| x.as_u64()) {
                    completion_tokens = ct as usize;
                }
                if let Some(cached) = u
                    .get("prompt_tokens_details")
                    .and_then(|d| d.get("cached_tokens"))
                    .and_then(|x| x.as_u64())
                {
                    cached_tokens = cached as usize;
                }
            }

            let mut had_token_payload = false;
            if let Some(c0) = ev
                .get("choices")
                .and_then(|c| c.as_array())
                .and_then(|a| a.first())
            {
                if let Some(fr) = c0.get("finish_reason").and_then(|x| x.as_str()) {
                    finish_reason = Some(fr.to_string());
                }
                if let Some(txt) = c0.get("text").and_then(|x| x.as_str()) {
                    if !txt.is_empty() {
                        had_token_payload = true;
                        content.push_str(txt);
                    }
                }
                if let Some(delta) = c0.get("delta") {
                    if let Some(rc) = delta.get("reasoning_content").and_then(|x| x.as_str()) {
                        if !rc.is_empty() {
                            had_token_payload = true;
                            reasoning.push_str(rc);
                        }
                    }
                    if let Some(ct) = delta.get("content").and_then(|x| x.as_str()) {
                        if !ct.is_empty() {
                            had_token_payload = true;
                            content.push_str(ct);
                        }
                    }
                    if let Some(tcs) = delta.get("tool_calls").and_then(|x| x.as_array()) {
                        for tc in tcs {
                            had_token_payload = true;
                            let idx = tc.get("index").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                            while tool_calls.len() <= idx {
                                tool_calls.push(AssembledToolCall::default());
                            }
                            if let Some(id) = tc.get("id").and_then(|x| x.as_str()) {
                                if !id.is_empty() {
                                    tool_calls[idx].id = id.to_string();
                                }
                            }
                            if let Some(f) = tc.get("function") {
                                if let Some(nm) = f.get("name").and_then(|x| x.as_str()) {
                                    if !nm.is_empty() {
                                        tool_calls[idx].name = nm.to_string();
                                    }
                                }
                                if let Some(args) = f.get("arguments").and_then(|x| x.as_str()) {
                                    tool_calls[idx].arguments.push_str(args);
                                }
                            }
                        }
                    }
                }
            }

            if had_token_payload {
                if ttfm_ms.is_none() {
                    ttfm_ms = Some(round3(t0.elapsed().as_secs_f64() * 1000.0));
                } else if let Some(prev) = last_tok_at {
                    itl_deltas_ms.push(now.saturating_duration_since(prev).as_secs_f64() * 1000.0);
                }
                last_tok_at = Some(now);
            }

            if let Some(limit_ev) = abort_after_events {
                if sse_events >= limit_ev {
                    drop(resp_body);
                    drop(sender);
                    conn_task.abort();
                    break 'outer;
                }
            }
        }
    }

    let wall_ms = round3(t0.elapsed().as_secs_f64() * 1000.0);
    let first_ms = ttfm_ms.unwrap_or(wall_ms);
    let decode_ms = round3((wall_ms - first_ms).max(0.0));
    let fresh_prompt = prompt_tokens.saturating_sub(cached_tokens);
    let prefill_tok_s = (fresh_prompt > 0 && first_ms >= 0.5)
        .then(|| round2((fresh_prompt as f64) / (first_ms / 1000.0)));
    let eff_out = if completion_tokens > 0 {
        completion_tokens
    } else {
        itl_deltas_ms.len() + usize::from(ttfm_ms.is_some())
    };
    let decode_tok_s =
        (eff_out > 1 && decode_ms >= 2.0).then(|| round2(((eff_out - 1) as f64) / (decode_ms / 1000.0)));

    let tool_calls_valid_json = tool_calls
        .iter()
        .all(|tc| !tc.name.is_empty() && serde_json::from_str::<Value>(&tc.arguments).is_ok());

    Ok((
        StreamRunResult {
            name: name.to_string(),
            path: path.to_string(),
            http_status,
            ttfm_ms,
            wall_ms,
            decode_ms,
            prompt_tokens,
            cached_tokens,
            completion_tokens: eff_out,
            sse_events,
            saw_done,
            finish_reason,
            prefill_tok_s,
            decode_tok_s,
            itl_ms: pct_summary(&itl_deltas_ms),
            content,
            reasoning,
            tool_calls_count: tool_calls.len(),
            tool_calls_valid_json,
            error: None,
        },
        tool_calls,
    ))
}

fn synthetic_cold_document(target_chars: usize, seed_tag: &str) -> String {
    let mut s = format!("Context Header {seed_tag}:\n");
    let blocks = [
        "SM120 Blackwell tensor cores execute block-scaled NVFP4 matrix multiplications with E4M3 group-16 micro-scales and FP32 accumulation.",
        "Per-Layer N-Gram Embeddings (PLE) hash 2-gram and 3-gram token contexts across 16 heads of 128 BF16 dimensions stored in DDR5 RAM.",
        "DFlash-2 speculative decoding drafts 7 future tokens in parallel from 5 tapped hidden layers and verifies the 8-token block losslessly.",
        "QSA paged attention partitions KV and indexer caches into 64-token blocks with reference-counted prefix sharing and GDN recurrent state snapshots.",
    ];
    let mut idx = 0usize;
    while s.len() < target_chars {
        s.push_str(&format!("[Section {:04}] {}\n", idx, blocks[idx % blocks.len()]));
        idx += 1;
    }
    s.truncate(target_chars);
    s
}

#[derive(Debug, Clone, Serialize)]
struct CheckVerdict {
    check: String,
    status: &'static str, // "PASS" | "WARN" | "FAIL"
    detail: String,
}

#[derive(Debug, Serialize)]
struct FullBenchReport {
    schema: &'static str,
    timestamp_unix: u64,
    base_url: String,
    suite: String,
    model: String,
    iterations: usize,
    summary: BTreeMap<String, usize>,
    latency_probes: Vec<StreamRunResult>,
    checks: Vec<CheckVerdict>,
    hardware_delta: Value,
    server_stage_percentiles: Value,
    unexpected_server_anomalies: Vec<Value>,
}

fn format_markdown_report(rep: &FullBenchReport) -> String {
    let mut md = String::new();
    md.push_str(&format!(
        "# Aiko Dev Benchmark Report (`{}` on `{}`)\n\n",
        rep.model, rep.base_url
    ));
    md.push_str(&format!(
        "- **Suite**: `{}` (`{}` iteration(s))\n- **Checks**: `{} PASS` · `{} WARN` · `{} FAIL`\n\n",
        rep.suite,
        rep.iterations,
        rep.summary.get("PASS").copied().unwrap_or(0),
        rep.summary.get("WARN").copied().unwrap_or(0),
        rep.summary.get("FAIL").copied().unwrap_or(0),
    ));
    if !rep.latency_probes.is_empty() {
        md.push_str("## Client Wire Latency & Throughput Matrix\n\n");
        md.push_str("| Probe | Prompt | Cached | Out | Wire TTFM (ms) | ITL p50 / p95 / max (ms) | Prefill (tok/s) | Decode (tok/s) |\n");
        md.push_str("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
        for r in &rep.latency_probes {
            let itl_s = match &r.itl_ms {
                Some(p) => format!("{:.2} / {:.2} / {:.2}", p.p50, p.p95, p.max),
                None => "-".to_string(),
            };
            md.push_str(&format!(
                "| `{}` | {} | {} | {} | {} | {} | {} | {} |\n",
                r.name,
                r.prompt_tokens,
                r.cached_tokens,
                r.completion_tokens,
                r.ttfm_ms.map_or("-".into(), |v| format!("{v:.2}")),
                itl_s,
                r.prefill_tok_s.map_or("-".into(), |v| format!("{v:.0}")),
                r.decode_tok_s.map_or("-".into(), |v| format!("{v:.1}")),
            ));
        }
        md.push('\n');
    }
    md.push_str("## Diagnostic & Bug-Hunter Verdicts\n\n");
    md.push_str("| Status | Check | Detail |\n| :--- | :--- | :--- |\n");
    for c in &rep.checks {
        md.push_str(&format!("| **{}** | `{}` | {} |\n", c.status, c.check, c.detail));
    }
    md
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let args = parse_args();
    let target = EndpointTarget::from_base_url(&args.base_url, args.api_key.clone())?;

    println!(
        "[aiko-dev-bench] Connecting to {} (suite={}, repeat={})...",
        args.base_url, args.suite, args.repeat
    );

    let (m_st, models_json, _) = target.request_json(Method::GET, "/v1/models", None).await?;
    if m_st != 200 {
        eprintln!("[aiko-dev-bench] ERROR: GET /v1/models returned HTTP {m_st}: {models_json}");
        std::process::exit(2);
    }
    let model = models_json
        .get("data")
        .and_then(|d| d.as_array())
        .and_then(|a| a.first())
        .and_then(|m| m.get("id"))
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string();
    if model.is_empty() {
        eprintln!("[aiko-dev-bench] ERROR: No model is currently loaded on {}.", args.base_url);
        std::process::exit(2);
    }
    let max_model_len = models_json
        .get("data")
        .and_then(|d| d.as_array())
        .and_then(|a| a.first())
        .and_then(|m| m.get("max_model_len"))
        .and_then(|x| x.as_u64())
        .unwrap_or(65536) as usize;

    let (_, pre_rust_st, _) = target
        .request_json(Method::GET, "/v1/rust/status", None)
        .await?;
    let (_, pre_dev_st, _) = target
        .request_json(Method::GET, "/v1/dev/telemetry?limit=1", None)
        .await?;
    let was_dev_enabled = pre_dev_st
        .get("enabled")
        .and_then(|x| x.as_bool())
        .unwrap_or(false);

    // Warm up CUDA JIT / cuBLASLt workspaces with one untimed 8-token probe before clearing dev traces.
    let _ = run_sse_probe(
        &target,
        "warmup",
        "/v1/chat/completions",
        &json!({
            "model": model,
            "stream": true,
            "max_tokens": 8,
            "temperature": 0.0,
            "chat_template_kwargs": { "enable_thinking": false },
            "messages": [{ "role": "user", "content": format!("{} Reply OK.", fresh_nonce("warmup")) }]
        }),
        None,
    )
    .await;

    if !args.no_toggle {
        let _ = target
            .request_json(
                Method::POST,
                "/v1/dev/telemetry",
                Some(&json!({ "enabled": true, "clear": true })),
            )
            .await?;
    }

    let run_latency = matches!(args.suite.as_str(), "quick" | "all" | "latency");
    let run_correctness = matches!(args.suite.as_str(), "quick" | "all" | "correctness");
    let run_concurrency = matches!(args.suite.as_str(), "quick" | "all" | "concurrency");
    let run_edge = matches!(args.suite.as_str(), "quick" | "all" | "edge");
    let conc_n = args
        .concurrency
        .unwrap_or(if args.suite == "all" { 4 } else { 2 })
        .max(2);

    let mut latency_probes: Vec<StreamRunResult> = Vec::new();
    let mut checks: Vec<CheckVerdict> = Vec::new();
    let mut expected_http_400 = 0usize;
    let mut expected_disconnects = 0usize;

    for iter in 0..args.repeat {
        let it_tag = format!("it{}", iter + 1);

        // ---- 1. LATENCY WATERFALL MATRIX ----
        if run_latency {
            let b_comp = json!({
                "model": model,
                "prompt": format!("{} Complete this engineering maxim in one sentence: Low-latency inference requires", fresh_nonce(&it_tag)),
                "max_tokens": 32,
                "temperature": 0.0,
                "stream": true,
                "stream_options": { "include_usage": true }
            });
            let (r_comp, _) = run_sse_probe(
                &target,
                &format!("comp_short_{it_tag}"),
                "/v1/completions",
                &b_comp,
                None,
            )
            .await?;
            checks.push(CheckVerdict {
                check: format!("latency.comp_short.{it_tag}"),
                status: if r_comp.http_status == 200 && r_comp.saw_done && r_comp.completion_tokens > 0 {
                    "PASS"
                } else {
                    "FAIL"
                },
                detail: format!(
                    "TTFM={:.2} ms, decode={} tok/s ({} out tok)",
                    r_comp.ttfm_ms.unwrap_or(0.0),
                    r_comp.decode_tok_s.unwrap_or(0.0),
                    r_comp.completion_tokens
                ),
            });
            latency_probes.push(r_comp);

            let b_chat_nt = json!({
                "model": model,
                "stream": true,
                "stream_options": { "include_usage": true },
                "max_tokens": 64,
                "temperature": 0.0,
                "chat_template_kwargs": { "enable_thinking": false },
                "messages": [{ "role": "user", "content": format!("{} Explain CUDA warp divergence in 3 crisp sentences.", fresh_nonce(&it_tag)) }]
            });
            let (r_nt, _) = run_sse_probe(
                &target,
                &format!("chat_short_nothink_{it_tag}"),
                "/v1/chat/completions",
                &b_chat_nt,
                None,
            )
            .await?;
            let itl_max = r_nt.itl_ms.as_ref().map_or(0.0, |p| p.max);
            checks.push(CheckVerdict {
                check: format!("latency.chat_short_nothink.{it_tag}"),
                status: if r_nt.http_status != 200 || !r_nt.saw_done || r_nt.completion_tokens == 0 {
                    "FAIL"
                } else if itl_max > 95.0 {
                    "WARN"
                } else {
                    "PASS"
                },
                detail: format!(
                    "TTFM={:.2} ms, decode={:.1} tok/s, ITL p50={:.2} ms / max={:.2} ms",
                    r_nt.ttfm_ms.unwrap_or(0.0),
                    r_nt.decode_tok_s.unwrap_or(0.0),
                    r_nt.itl_ms.as_ref().map_or(0.0, |p| p.p50),
                    itl_max
                ),
            });
            latency_probes.push(r_nt);

            let b_chat_th = json!({
                "model": model,
                "stream": true,
                "stream_options": { "include_usage": true },
                "max_tokens": 96,
                "temperature": 0.0,
                "chat_template_kwargs": { "enable_thinking": true },
                "messages": [{ "role": "user", "content": format!("{} Compute 17 * 23 step by step.", fresh_nonce(&it_tag)) }]
            });
            let (r_th, _) = run_sse_probe(
                &target,
                &format!("chat_short_think_{it_tag}"),
                "/v1/chat/completions",
                &b_chat_th,
                None,
            )
            .await?;
            let leaked_tag = r_th.content.contains("<think>")
                || r_th.content.contains("</think>")
                || r_th.content.contains("[THINK]")
                || r_th.content.contains("[/THINK]");
            checks.push(CheckVerdict {
                check: format!("parser.thinking_tag_hygiene.{it_tag}"),
                status: if r_th.http_status == 200 && !leaked_tag {
                    "PASS"
                } else {
                    "FAIL"
                },
                detail: format!(
                    "TTFM={:.2} ms, reasoning_chars={}, content_chars={}, leaked_raw_tags={}",
                    r_th.ttfm_ms.unwrap_or(0.0),
                    r_th.reasoning.len(),
                    r_th.content.len(),
                    leaked_tag
                ),
            });
            latency_probes.push(r_th);

            let doc_1k5 = synthetic_cold_document(5600, &fresh_nonce(&format!("p1k5-{it_tag}")));
            let b_1k5 = json!({
                "model": model,
                "stream": true,
                "stream_options": { "include_usage": true },
                "max_tokens": 64,
                "temperature": 0.0,
                "chat_template_kwargs": { "enable_thinking": false },
                "messages": [{ "role": "user", "content": format!("{doc_1k5}\nSummarize the four components above in two sentences.") }]
            });
            let (r_1k5, _) = run_sse_probe(
                &target,
                &format!("chat_prefill_1k5_{it_tag}"),
                "/v1/chat/completions",
                &b_1k5,
                None,
            )
            .await?;
            checks.push(CheckVerdict {
                check: format!("latency.prefill_1k5.{it_tag}"),
                status: if r_1k5.http_status == 200 && r_1k5.prompt_tokens >= 900 {
                    "PASS"
                } else {
                    "FAIL"
                },
                detail: format!(
                    "prompt={} tok (cached={}), TTFM={:.2} ms, prefill={:.0} tok/s, decode={:.1} tok/s",
                    r_1k5.prompt_tokens,
                    r_1k5.cached_tokens,
                    r_1k5.ttfm_ms.unwrap_or(0.0),
                    r_1k5.prefill_tok_s.unwrap_or(0.0),
                    r_1k5.decode_tok_s.unwrap_or(0.0)
                ),
            });
            latency_probes.push(r_1k5);

            if (args.suite == "all" || args.suite == "latency") && max_model_len >= 8192 {
                let doc_6k = synthetic_cold_document(23000, &fresh_nonce(&format!("p6k-{it_tag}")));
                let b_6k = json!({
                    "model": model,
                    "stream": true,
                    "stream_options": { "include_usage": true },
                    "max_tokens": 32,
                    "temperature": 0.0,
                    "chat_template_kwargs": { "enable_thinking": false },
                    "messages": [{ "role": "user", "content": format!("{doc_6k}\nState the block size of QSA paged attention in one sentence.") }]
                });
                let (r_6k, _) = run_sse_probe(
                    &target,
                    &format!("chat_prefill_6k_{it_tag}"),
                    "/v1/chat/completions",
                    &b_6k,
                    None,
                )
                .await?;
                checks.push(CheckVerdict {
                    check: format!("latency.prefill_6k.{it_tag}"),
                    status: if r_6k.http_status == 200 && r_6k.prompt_tokens >= 3500 {
                        "PASS"
                    } else {
                        "FAIL"
                    },
                    detail: format!(
                        "prompt={} tok, TTFM={:.2} ms, prefill={:.0} tok/s",
                        r_6k.prompt_tokens,
                        r_6k.ttfm_ms.unwrap_or(0.0),
                        r_6k.prefill_tok_s.unwrap_or(0.0)
                    ),
                });
                latency_probes.push(r_6k);
            }
        }

        // ---- 2. CORRECTNESS, PREFIX CACHE DETERMINISM & PARSER SUITE ----
        if run_correctness {
            // 2a. Cold -> Warm1 -> Warm2 Prefix Cache Recall & Greedy Determinism
            let shared_doc =
                synthetic_cold_document(5200, &fresh_nonce(&format!("pcache-{it_tag}")));
            let b_pc = json!({
                "model": model,
                "stream": true,
                "stream_options": { "include_usage": true },
                "max_tokens": 128,
                "temperature": 0.0,
                "reasoning_effort": "none",
                "chat_template_kwargs": { "enable_thinking": false },
                "messages": [{ "role": "user", "content": format!("{shared_doc}\nList the exact names of the 4 technologies in order.") }]
            });
            let (pc_cold, _) = run_sse_probe(
                &target,
                &format!("prefix_cold_{it_tag}"),
                "/v1/chat/completions",
                &b_pc,
                None,
            )
            .await?;
            let (pc_warm1, _) = run_sse_probe(
                &target,
                &format!("prefix_warm_{it_tag}"),
                "/v1/chat/completions",
                &b_pc,
                None,
            )
            .await?;
            let (pc_warm2, _) = run_sse_probe(
                &target,
                &format!("prefix_warm2_{it_tag}"),
                "/v1/chat/completions",
                &b_pc,
                None,
            )
            .await?;
            let full_cold = format!("{}{}", pc_cold.reasoning, pc_cold.content);
            let full_w1 = format!("{}{}", pc_warm1.reasoning, pc_warm1.content);
            let full_w2 = format!("{}{}", pc_warm2.reasoning, pc_warm2.content);
            let warm_repeatable = full_w1 == full_w2 && !full_w1.is_empty();
            let cold_eq_warm = full_cold == full_w1;
            let low_w = full_w1.to_ascii_lowercase();
            let concept_groups: &[&[&str]] = &[
                &["nvfp4", "blackwell", "sm120"],
                &["ple", "per-layer", "n-gram"],
                &["dflash", "speculative"],
                &["qsa", "paged attention"],
            ];
            let recalled = concept_groups
                .iter()
                .filter(|grp| grp.iter().any(|k| low_w.contains(k)))
                .count();
            let recall_ok = recalled >= 3;
            let cache_hit_ok = pc_warm1.cached_tokens >= 512;
            let speedup = if pc_warm1.ttfm_ms.unwrap_or(0.0) > 0.0 {
                pc_cold.ttfm_ms.unwrap_or(0.0) / pc_warm1.ttfm_ms.unwrap_or(1.0)
            } else {
                1.0
            };
            checks.push(CheckVerdict {
                check: format!("correctness.prefix_cache_integrity.{it_tag}"),
                status: if recall_ok && cache_hit_ok {
                    "PASS"
                } else if recall_ok || cache_hit_ok {
                    "WARN"
                } else {
                    "FAIL"
                },
                detail: format!(
                    "cold={:.2} ms -> warm={:.2} ms ({speedup:.2}x, cached={}/{} tok), facts_recalled={recall_ok}, bit_exact(w1==w2:{warm_repeatable}, c==w1:{cold_eq_warm})",
                    pc_cold.ttfm_ms.unwrap_or(0.0),
                    pc_warm1.ttfm_ms.unwrap_or(0.0),
                    pc_warm1.cached_tokens,
                    pc_warm1.prompt_tokens,
                ),
            });
            latency_probes.push(pc_warm1);

            // 2b. Stream vs Non-Stream Greedy Parity
            let parity_prompt = format!(
                "{} Name the first five prime numbers separated by commas and nothing else.",
                fresh_nonce(&format!("parity-{it_tag}"))
            );
            let b_str = json!({
                "model": model,
                "stream": true,
                "stream_options": { "include_usage": true },
                "max_tokens": 96,
                "temperature": 0.0,
                "chat_template_kwargs": { "enable_thinking": false },
                "messages": [{ "role": "user", "content": parity_prompt }]
            });
            let (r_str, _) = run_sse_probe(
                &target,
                &format!("parity_stream_{it_tag}"),
                "/v1/chat/completions",
                &b_str,
                None,
            )
            .await?;
            let mut b_nonstr = b_str.clone();
            b_nonstr["stream"] = json!(false);
            b_nonstr.as_object_mut().unwrap().remove("stream_options");
            let (ns_st, ns_val, _) = target
                .request_json(Method::POST, "/v1/chat/completions", Some(&b_nonstr))
                .await?;
            let ns_txt = ns_val
                .get("choices")
                .and_then(|c| c.as_array())
                .and_then(|a| a.first())
                .and_then(|c| c.get("message"))
                .and_then(|m| m.get("content"))
                .and_then(|x| x.as_str())
                .unwrap_or("");
            let parity_ok = ns_st == 200 && r_str.content == ns_txt && !ns_txt.is_empty();
            checks.push(CheckVerdict {
                check: format!("correctness.stream_vs_nonstream_parity.{it_tag}"),
                status: if parity_ok { "PASS" } else { "FAIL" },
                detail: format!(
                    "stream_len={} vs nonstream_len={}, exact_equal={}",
                    r_str.content.len(),
                    ns_txt.len(),
                    r_str.content == ns_txt
                ),
            });

            // 2c. Structured JSON Generation Validity
            let b_json = json!({
                "model": model,
                "stream": true,
                "stream_options": { "include_usage": true },
                "max_tokens": 220,
                "temperature": 0.0,
                "chat_template_kwargs": { "enable_thinking": false },
                "messages": [{
                    "role": "user",
                    "content": format!("{} Output ONLY a raw JSON array of 4 objects (no markdown fences, no commentary). Each object must have keys \"id\" (1..4) and \"arch\" (\"sm120\").", fresh_nonce(&format!("json-{it_tag}")))
                }]
            });
            let (r_json, _) = run_sse_probe(
                &target,
                &format!("structured_json_{it_tag}"),
                "/v1/chat/completions",
                &b_json,
                None,
            )
            .await?;
            let trimmed_j = r_json
                .content
                .trim()
                .trim_start_matches("```json")
                .trim_start_matches("```")
                .trim_end_matches("```")
                .trim();
            let parsed_arr = serde_json::from_str::<Value>(trimmed_j)
                .ok()
                .and_then(|v| v.as_array().map(|a| a.len()));
            checks.push(CheckVerdict {
                check: format!("correctness.structured_json.{it_tag}"),
                status: if parsed_arr == Some(4) {
                    "PASS"
                } else if parsed_arr.is_some() {
                    "WARN"
                } else {
                    "FAIL"
                },
                detail: format!(
                    "valid_json_array_items={:?} (chars={})",
                    parsed_arr,
                    r_json.content.len()
                ),
            });

            // 2d. Streaming Tool-Call Parser Integrity
            let b_tool = json!({
                "model": model,
                "stream": true,
                "stream_options": { "include_usage": true },
                "max_tokens": 128,
                "temperature": 0.0,
                "chat_template_kwargs": { "enable_thinking": false },
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "query_gpu_clock",
                        "description": "Query live SM and memory clocks for a GPU index",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "gpu_index": { "type": "integer" }
                            },
                            "required": ["gpu_index"]
                        }
                    }
                }],
                "messages": [{
                    "role": "user",
                    "content": format!("{} Call query_gpu_clock for gpu_index 0 right now.", fresh_nonce(&format!("tool-{it_tag}")))
                }]
            });
            let (r_tool, tcs) = run_sse_probe(
                &target,
                &format!("tool_call_stream_{it_tag}"),
                "/v1/chat/completions",
                &b_tool,
                None,
            )
            .await?;
            let leaked_xml = r_tool.content.contains("<tool_call>")
                || r_tool.content.contains("</tool_call>")
                || r_tool.content.contains("[TOOL_CALLS]");
            let tool_ok = r_tool.tool_calls_count >= 1
                && r_tool.tool_calls_valid_json
                && tcs.first().is_some_and(|t| t.name == "query_gpu_clock")
                && r_tool.finish_reason.as_deref() == Some("tool_calls")
                && !leaked_xml;
            checks.push(CheckVerdict {
                check: format!("parser.tool_call_streaming.{it_tag}"),
                status: if tool_ok { "PASS" } else { "WARN" },
                detail: format!(
                    "calls={}, valid_args_json={}, finish={:?}, leaked_xml={}, first_args={}",
                    r_tool.tool_calls_count,
                    r_tool.tool_calls_valid_json,
                    r_tool.finish_reason,
                    leaked_xml,
                    tcs.first().map_or("-", |t| t.arguments.as_str())
                ),
            });
        }

        // ---- 3. MULTI-SLOT CONCURRENCY & ISOLATION ----
        if run_concurrency {
            let anchors = ["ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO", "FOXTROT", "GOLF", "HOTEL"];
            let c_t0 = Instant::now();
            let mut handles = Vec::with_capacity(conc_n);
            for slot_i in 0..conc_n {
                let tgt = target.clone();
                let mdl = model.clone();
                let kw = anchors[slot_i % anchors.len()].to_string();
                let nonce = fresh_nonce(&format!("conc-{it_tag}-s{slot_i}"));
                handles.push(tokio::spawn(async move {
                    let body = json!({
                        "model": mdl,
                        "stream": true,
                        "stream_options": { "include_usage": true },
                        "max_tokens": 112,
                        "temperature": 0.0,
                        "chat_template_kwargs": { "enable_thinking": false },
                        "messages": [{
                            "role": "user",
                            "content": format!("{nonce} Begin your response with the exact token {kw} and then write two short sentences about systems programming.")
                        }]
                    });
                    let res = run_sse_probe(
                        &tgt,
                        &format!("conc_slot_{slot_i}"),
                        "/v1/chat/completions",
                        &body,
                        None,
                    )
                    .await;
                    (kw, res)
                }));
            }
            let mut all_200 = true;
            let mut all_isolated = true;
            let mut total_out_toks = 0usize;
            let mut max_p95_itl = 0.0_f64;
            for h in handles {
                let (kw, res) = h.await?;
                let (r, _) = res?;
                if r.http_status != 200 || !r.saw_done {
                    all_200 = false;
                }
                if !r.content.to_ascii_uppercase().contains(&kw) {
                    all_isolated = false;
                }
                total_out_toks += r.completion_tokens;
                if let Some(ref p) = r.itl_ms {
                    max_p95_itl = max_p95_itl.max(p.p95);
                }
            }
            let conc_wall_s = c_t0.elapsed().as_secs_f64().max(0.001);
            let agg_tok_s = round2((total_out_toks as f64) / conc_wall_s);
            checks.push(CheckVerdict {
                check: format!("concurrency.{conc_n}_way_isolation.{it_tag}"),
                status: if all_200 && all_isolated {
                    "PASS"
                } else if all_200 {
                    "WARN"
                } else {
                    "FAIL"
                },
                detail: format!(
                    "{conc_n} parallel streams: all_200={all_200}, anchor_isolated={all_isolated}, aggregate={agg_tok_s} tok/s ({total_out_toks} tok in {conc_wall_s:.2}s), worst_p95_ITL={max_p95_itl:.2} ms"
                ),
            });
        }

        // ---- 4. EDGE CASES, ERROR GUARDS & MID-STREAM ABORT SLOT-LEAK CHECK ----
        if run_edge {
            let (st_bad_temp, _, _) = target
                .request_json(
                    Method::POST,
                    "/v1/chat/completions",
                    Some(&json!({
                        "model": model,
                        "temperature": -2.0,
                        "messages": [{ "role": "user", "content": "hi" }]
                    })),
                )
                .await?;
            expected_http_400 += 1;
            let (st_empty, _, _) = target
                .request_json(
                    Method::POST,
                    "/v1/completions",
                    Some(&json!({
                        "model": model,
                        "prompt": "",
                        "max_tokens": 8
                    })),
                )
                .await?;
            expected_http_400 += 1;
            checks.push(CheckVerdict {
                check: format!("edge.validation_400_guards.{it_tag}"),
                status: if st_bad_temp == 400 && st_empty == 400 {
                    "PASS"
                } else {
                    "FAIL"
                },
                detail: format!(
                    "negative_temp_http={st_bad_temp} (expected 400), empty_prompt_http={st_empty} (expected 400)"
                ),
            });

            // Mid-stream TCP abort leak check
            let b_abort = json!({
                "model": model,
                "stream": true,
                "max_tokens": 256,
                "temperature": 0.0,
                "chat_template_kwargs": { "enable_thinking": false },
                "messages": [{
                    "role": "user",
                    "content": format!("{} Write a 300-word detailed technical history of GPU tensor cores.", fresh_nonce(&format!("abort-{it_tag}")))
                }]
            });
            let _ = run_sse_probe(
                &target,
                &format!("abort_probe_{it_tag}"),
                "/v1/chat/completions",
                &b_abort,
                Some(6),
            )
            .await?;
            expected_disconnects += 1;

            // Allow worker 300 ms to observe closed sink and release slot & active_requests.
            let mut settled_zero = false;
            let mut rem_act = 99u64;
            let mut rem_slots = 99u64;
            for _ in 0..12 {
                tokio::time::sleep(Duration::from_millis(50)).await;
                let (_, rs, _) = target
                    .request_json(Method::GET, "/v1/rust/status", None)
                    .await?;
                let (_, ds, _) = target.request_json(Method::GET, "/status", None).await?;
                rem_act = rs
                    .get("active_requests")
                    .and_then(|x| x.as_u64())
                    .unwrap_or(99);
                rem_slots = ds
                    .get("live")
                    .and_then(|l| l.get("slots"))
                    .and_then(|s| s.get("active"))
                    .and_then(|x| x.as_u64())
                    .unwrap_or(99);
                if rem_act == 0 && rem_slots == 0 {
                    settled_zero = true;
                    break;
                }
            }
            checks.push(CheckVerdict {
                check: format!("edge.mid_stream_abort_cleanup.{it_tag}"),
                status: if settled_zero { "PASS" } else { "FAIL" },
                detail: format!(
                    "aborted after 6 SSE chunks -> active_requests={rem_act}, active_slots={rem_slots} (settled_clean={settled_zero})"
                ),
            });
        }
    }

    // ---- POST-FLIGHT SERVER DEV TELEMETRY & HARDWARE AUDIT ----
    let (_, post_rust_st, _) = target
        .request_json(Method::GET, "/v1/rust/status", None)
        .await?;
    let (_, post_dev_st, _) = target
        .request_json(Method::GET, "/v1/dev/telemetry?limit=256", None)
        .await?;

    if !args.no_toggle && !args.keep_dev_telemetry && !was_dev_enabled {
        let _ = target
            .request_json(
                Method::POST,
                "/v1/dev/telemetry",
                Some(&json!({ "enabled": false })),
            )
            .await?;
    }

    let pre_shared_gib = pre_rust_st
        .get("wddm")
        .and_then(|w| w.get("shared_sysmem_usage_gib"))
        .and_then(|x| x.as_f64())
        .unwrap_or(0.0);
    let post_shared_gib = post_rust_st
        .get("wddm")
        .and_then(|w| w.get("shared_sysmem_usage_gib"))
        .and_then(|x| x.as_f64())
        .unwrap_or(0.0);
    let shared_delta_mib = round2((post_shared_gib - pre_shared_gib) * 1024.0);
    checks.push(CheckVerdict {
        check: "hardware.wddm_vram_spill_audit".to_string(),
        status: if shared_delta_mib <= 16.0 {
            "PASS"
        } else {
            "WARN"
        },
        detail: format!(
            "WDDM local={:.2} GiB, shared={:.3} -> {:.3} GiB (delta {:+.2} MiB)",
            post_rust_st
                .get("wddm")
                .and_then(|w| w.get("local_usage_gib"))
                .and_then(|x| x.as_f64())
                .unwrap_or(0.0),
            pre_shared_gib,
            post_shared_gib,
            shared_delta_mib
        ),
    });

    // Inspect server-side anomalies, discounting intentional edge-suite 400s & disconnect probes.
    let mut rem_expected_400 = expected_http_400;
    let mut rem_expected_disc = expected_disconnects;
    let mut unexpected_anoms: Vec<Value> = Vec::new();
    if let Some(arr) = post_dev_st.get("anomalies").and_then(|x| x.as_array()) {
        for a in arr {
            let kind = a.get("kind").and_then(|x| x.as_str()).unwrap_or("");
            if kind == "http_error" && rem_expected_400 > 0 {
                rem_expected_400 -= 1;
                continue;
            }
            if kind == "client_disconnect" && rem_expected_disc > 0 {
                rem_expected_disc -= 1;
                continue;
            }
            unexpected_anoms.push(a.clone());
        }
    }
    checks.push(CheckVerdict {
        check: "server.dev_telemetry_anomaly_audit".to_string(),
        status: if unexpected_anoms.is_empty() {
            "PASS"
        } else {
            "WARN"
        },
        detail: format!(
            "captured_traces={}, unexpected_anomalies={}",
            post_dev_st
                .get("total_captured")
                .and_then(|x| x.as_u64())
                .unwrap_or(0),
            unexpected_anoms.len()
        ),
    });

    let mut summary: BTreeMap<String, usize> = BTreeMap::new();
    summary.insert("PASS".into(), 0);
    summary.insert("WARN".into(), 0);
    summary.insert("FAIL".into(), 0);
    for c in &checks {
        *summary.entry(c.status.to_string()).or_insert(0) += 1;
    }

    let hw_delta = json!({
        "pre_wddm": pre_rust_st.get("wddm"),
        "post_wddm": post_rust_st.get("wddm"),
        "wddm_shared_delta_mib": shared_delta_mib,
        "post_nvml": post_rust_st.get("nvml"),
    });
    let stage_pcts = post_dev_st
        .get("stage_percentiles")
        .cloned()
        .unwrap_or(Value::Null);

    let report = FullBenchReport {
        schema: "aiko.dev_bench.report.v1",
        timestamp_unix: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
        base_url: args.base_url.clone(),
        suite: args.suite.clone(),
        model: model.clone(),
        iterations: args.repeat,
        summary: summary.clone(),
        latency_probes,
        checks,
        hardware_delta: hw_delta,
        server_stage_percentiles: stage_pcts.clone(),
        unexpected_server_anomalies: unexpected_anoms,
    };

    // ---- Print Clean Developer Console Scorecard ----
    println!("\n==================== AIKO DEV BENCHMARK SCORECARD ====================");
    println!("Model : {} (max_len={})", report.model, max_model_len);
    println!("Target: {} (suite={}, iterations={})", report.base_url, report.suite, report.iterations);
    if !report.latency_probes.is_empty() {
        println!("\n--- Client Wire Latency & Throughput ---");
        println!(
            "{:<28} {:>7} {:>7} {:>5} {:>10} {:>18} {:>11} {:>11}",
            "Probe", "Prompt", "Cached", "Out", "TTFM(ms)", "ITL p50/p95/max", "Prefill/s", "Decode/s"
        );
        for r in &report.latency_probes {
            let itl_s = match &r.itl_ms {
                Some(p) => format!("{:.1}/{:.1}/{:.1}", p.p50, p.p95, p.max),
                None => "-".into(),
            };
            println!(
                "{:<28} {:>7} {:>7} {:>5} {:>10} {:>18} {:>11} {:>11}",
                r.name,
                r.prompt_tokens,
                r.cached_tokens,
                r.completion_tokens,
                r.ttfm_ms.map_or("-".into(), |v| format!("{v:.2}")),
                itl_s,
                r.prefill_tok_s.map_or("-".into(), |v| format!("{v:.0}")),
                r.decode_tok_s.map_or("-".into(), |v| format!("{v:.1}")),
            );
        }
    }
    if stage_pcts.is_object() {
        println!("\n--- Server Internal Stage Percentiles (p50 / p95 / max ms) ---");
        for key in [
            "http_parse_ms",
            "tokenize_ms",
            "queue_wait_ms",
            "gpu_prefill_ms",
            "ttfm_ms",
            "parser_holdback_ms",
            "itl_p50_ms",
            "itl_max_ms",
        ] {
            if let Some(o) = stage_pcts.get(key).and_then(|v| v.as_object()) {
                println!(
                    "  {:<20} p50={:>7.3} ms | p95={:>7.3} ms | max={:>7.3} ms (n={})",
                    key,
                    o.get("p50").and_then(|x| x.as_f64()).unwrap_or(0.0),
                    o.get("p95").and_then(|x| x.as_f64()).unwrap_or(0.0),
                    o.get("max").and_then(|x| x.as_f64()).unwrap_or(0.0),
                    o.get("count").and_then(|x| x.as_u64()).unwrap_or(0),
                );
            }
        }
    }
    println!("\n--- Diagnostic & Bug-Hunter Checks ---");
    for c in &report.checks {
        println!("  [{:<4}] {:<44} {}", c.status, c.check, c.detail);
    }
    println!(
        "\nVERDICT: {} PASS | {} WARN | {} FAIL",
        summary.get("PASS").copied().unwrap_or(0),
        summary.get("WARN").copied().unwrap_or(0),
        summary.get("FAIL").copied().unwrap_or(0),
    );
    println!("======================================================================");

    if let Some(ref p) = args.out_json {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        std::fs::write(p, serde_json::to_vec_pretty(&report)?)?;
        println!("[aiko-dev-bench] Wrote JSON report to {:?}", p);
    }
    if let Some(ref p) = args.out_md {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        std::fs::write(p, format_markdown_report(&report))?;
        println!("[aiko-dev-bench] Wrote Markdown report to {:?}", p);
    }

    if summary.get("FAIL").copied().unwrap_or(0) > 0 {
        std::process::exit(1);
    }
    Ok(())
}
