//! Native Rust Aiko Super Inference Engine dashboard state & HTTP/SSE routes.
//!
//! Replaces Python `vllm/entrypoints/serve/aiko_dashboard/{api_router,state,telemetry}.py`
//! completely — zero Python / zero PyO3 shim on the serving & monitoring path.

use crate::telemetry::TelemetryStore;
use aiko_engine_core::dashboard_core::{build_experts_hex_map, RustLogRing};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::broadcast;

pub const ENGINE_NAME: &str = "Aiko Super Inference Engine";
pub const MAP_CELLS: usize = 576;
const MAX_MONITOR_RECORDS: usize = 200;
const MAX_HISTORY_REQS: usize = 40;

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn unix_secs_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct BenchMetrics {
    pub prefix_cache_hits: f64,
    pub prefix_cache_queries: f64,
    pub spec_drafts: f64,
    pub spec_draft_tokens: f64,
    pub spec_accepted_tokens: f64,
    pub dynamic_mtp_k: Option<f64>,
    pub num_requests_running: f64,
    pub num_requests_waiting: f64,
    pub kv_cache_usage_perc: f64,
    pub num_preemptions: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Totals {
    pub since: u64,
    pub requests: u64,
    pub prompt: u64,
    pub reused: u64,
    pub written: u64,
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub cost_input_per_million: f64,
    pub cost_output_per_million: f64,
    pub cost_cache_write_per_million: Option<f64>,
    pub cost_cache_hit_per_million: Option<f64>,
    pub cost_usd: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct LiveReqState {
    pub id: String,
    pub path: String,
    pub method: String,
    pub started_at: f64,
    pub ttft_ms: Option<f64>,
    pub output_tokens_est: u64,
    pub prompt_tokens_est: u64,
    pub cached_tokens: u64,
    pub model: String,
    pub stream: bool,
    pub status: Option<u16>,
    pub elapsed_ms: f64,
    pub tok_s: f64,
    pub preview: String,
    pub reasoning_preview: String,
    pub error: Option<String>,
}

/// Lock-free per-request atomic token counters so hot SSE streaming avoids locking `dash.inner`
/// on every generated token across concurrent streams once the 400-byte preview is populated.
pub struct ReqTokenTracker {
    pub prompt_tokens: AtomicU64,
    pub output_tokens: AtomicU64,
    pub has_first_tok: AtomicBool,
    pub preview_full: AtomicBool,
    pub reasoning_full: AtomicBool,
}

pub struct ActiveReqHandle {
    pub id: String,
    pub started: Instant,
    pub first_token_at: Option<Instant>,
    pub path: String,
    pub model: String,
    pub stream: bool,
    pub cached_tokens: u64,
    pub preview: String,
    pub reasoning_preview: String,
    pub tracker: Arc<ReqTokenTracker>,
}

struct SsdReportCache {
    mtime: Option<SystemTime>,
    cached: Value,
}

struct DashboardInner {
    totals: Totals,
    live_reqs: HashMap<String, ActiveReqHandle>,
    records: VecDeque<LiveReqState>,
    history_reqs: VecDeque<Value>,
    best_tok_s: Option<f64>,
    best_prefill_tok_s: Option<f64>,
    bench_metrics: BenchMetrics,
    last_dyn_k: Option<i64>,
    ssd_cache: Option<SsdReportCache>,
}

pub struct AikoDashboard {
    pub model_name: String,
    pub max_context: u64,
    active_model_name: Mutex<String>,
    active_max_context: AtomicU64,
    model_loaded: AtomicBool,
    has_vision: AtomicBool,
    pub max_slots: u64,
    pub engine_mode: String,
    pub web_dir: PathBuf,
    pub docs_dir: Option<PathBuf>,
    pub ssd_report_path: Option<PathBuf>,
    pub started_at: u64,
    pub telemetry: TelemetryStore,
    pub logs: RustLogRing,
    inner: Mutex<DashboardInner>,
    next_req_id: AtomicU64,
    pub state_tx: broadcast::Sender<String>,
}

impl AikoDashboard {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model_name: String,
        max_context: u64,
        max_slots: u64,
        web_dir: PathBuf,
        docs_dir: Option<PathBuf>,
        ssd_report_path: Option<PathBuf>,
    ) -> Arc<Self> {
        let engine_mode = "native".to_string();
        let now = unix_secs();
        let ring = RustLogRing::new(format!("rust-{now:x}"), 1000);
        ring.push(
            "info",
            "aiko",
            &format!("{ENGINE_NAME} (native Rust, mode={engine_mode}) initialized"),
            unix_secs_f64(),
        );
        let (state_tx, _) = broadcast::channel(32);
        let telemetry = TelemetryStore::new();
        let dash = Arc::new(Self {
            model_name: model_name.clone(),
            max_context,
            active_model_name: Mutex::new(model_name),
            active_max_context: AtomicU64::new(max_context),
            model_loaded: AtomicBool::new(true),
            has_vision: AtomicBool::new(false),
            max_slots,
            engine_mode,
            web_dir,
            docs_dir,
            ssd_report_path,
            started_at: now,
            telemetry,
            logs: ring,
            inner: Mutex::new(DashboardInner {
                totals: Totals {
                    since: now,
                    requests: 0,
                    prompt: 0,
                    reused: 0,
                    written: 0,
                    prompt_ms: 0.0,
                    decode_ms: 0.0,
                    cost_input_per_million: 0.0,
                    cost_output_per_million: 0.0,
                    cost_cache_write_per_million: None,
                    cost_cache_hit_per_million: None,
                    cost_usd: 0.0,
                },
                live_reqs: HashMap::new(),
                records: VecDeque::with_capacity(MAX_MONITOR_RECORDS),
                history_reqs: VecDeque::with_capacity(MAX_HISTORY_REQS),
                best_tok_s: None,
                best_prefill_tok_s: None,
                bench_metrics: BenchMetrics::default(),
                last_dyn_k: None,
                ssd_cache: None,
            }),
            next_req_id: AtomicU64::new(1),
            state_tx,
        });

        let weak_tel = Arc::clone(&dash);
        dash.telemetry.clone().spawn_sampler(move || {
            let (tok_s, pre_s) = weak_tel.current_rates();
            (tok_s, pre_s)
        });

        // 1 Hz SSE state broadcaster.
        let dash_bg = Arc::clone(&dash);
        tokio::spawn(async move {
            let mut iv = tokio::time::interval(std::time::Duration::from_secs(1));
            loop {
                iv.tick().await;
                if dash_bg.state_tx.receiver_count() > 0 {
                    let payload = dash_bg.snapshot_json().to_string();
                    let _ = dash_bg.state_tx.send(payload);
                }
            }
        });

        dash
    }

    pub fn log(&self, level: &str, source: &str, text: &str) {
        self.logs.push(level, source, text, unix_secs_f64());
    }

    pub fn set_model_loaded(&self, name: &str, max_ctx: u64, vision: bool) {
        if let Ok(mut g) = self.active_model_name.lock() {
            *g = name.to_string();
        }
        self.active_max_context.store(max_ctx, Ordering::Relaxed);
        self.has_vision.store(vision, Ordering::Relaxed);
        self.model_loaded.store(true, Ordering::Relaxed);
        let _ = self.state_tx.send(self.snapshot_json().to_string());
    }

    pub fn set_model_unloaded(&self) {
        self.model_loaded.store(false, Ordering::Relaxed);
        self.has_vision.store(false, Ordering::Relaxed);
        let _ = self.state_tx.send(self.snapshot_json().to_string());
    }

    pub fn active_model_info(&self) -> (String, u64, bool, bool) {
        let name = self
            .active_model_name
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| self.model_name.clone());
        (
            name,
            self.active_max_context.load(Ordering::Relaxed),
            self.model_loaded.load(Ordering::Relaxed),
            self.has_vision.load(Ordering::Relaxed),
        )
    }

    pub fn update_bench_metrics(&self, bm: BenchMetrics) {
        let mut switched: Option<(Option<i64>, i64)> = None;
        if let Ok(mut g) = self.inner.lock() {
            if let Some(k) = bm.dynamic_mtp_k {
                let ki = k.round() as i64;
                if g.last_dyn_k != Some(ki) {
                    switched = Some((g.last_dyn_k, ki));
                    g.last_dyn_k = Some(ki);
                }
            }
            g.bench_metrics = bm;
        }
        if let Some((Some(prev), next)) = switched {
            self.log(
                "info",
                "aiko",
                &format!("Dynamic MTP depth switched: k={prev} -> k={next}"),
            );
        }
    }

    pub fn get_bench_metrics(&self) -> BenchMetrics {
        self.inner
            .lock()
            .map(|g| g.bench_metrics.clone())
            .unwrap_or_default()
    }

    /// Zero-DOM request tracker for the hot native inference path.
    pub fn begin_request_meta(
        &self,
        path: &str,
        model: Option<&str>,
        stream: bool,
        raw_bytes_len: usize,
    ) -> String {
        let id = format!("req-{}", self.next_req_id.fetch_add(1, Ordering::Relaxed));
        let model_name = model.unwrap_or(&self.model_name).to_string();
        let prompt_est = (raw_bytes_len / 4).max(1) as u64;
        let tracker = Arc::new(ReqTokenTracker {
            prompt_tokens: AtomicU64::new(prompt_est),
            output_tokens: AtomicU64::new(0),
            has_first_tok: AtomicBool::new(false),
            preview_full: AtomicBool::new(false),
            reasoning_full: AtomicBool::new(false),
        });
        if let Ok(mut g) = self.inner.lock() {
            g.live_reqs.insert(
                id.clone(),
                ActiveReqHandle {
                    id: id.clone(),
                    started: Instant::now(),
                    first_token_at: None,
                    path: path.to_string(),
                    model: model_name,
                    stream,
                    cached_tokens: 0,
                    preview: String::new(),
                    reasoning_preview: String::new(),
                    tracker,
                },
            );
        }
        id
    }

    pub fn get_req_tracker(&self, req_id: &str) -> Option<Arc<ReqTokenTracker>> {
        self.inner
            .lock()
            .ok()
            .and_then(|g| g.live_reqs.get(req_id).map(|r| Arc::clone(&r.tracker)))
    }

    pub fn begin_request(&self, path: &str, req_json: &Value) -> String {
        let model = if self.engine_mode == "native" {
            Some(self.model_name.as_str())
        } else {
            req_json.get("model").and_then(|v| v.as_str())
        };
        let stream = req_json
            .get("stream")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let approx = req_json
            .get("messages")
            .and_then(|v| v.as_array())
            .map(|a| a.len() * 64)
            .unwrap_or(128);
        self.begin_request_meta(path, model, stream, approx)
    }

    /// Lock-free atomic fast path for native Rust streaming tokens.
    #[inline]
    pub fn record_native_token_fast(
        &self,
        req_id: &str,
        tracker: Option<&ReqTokenTracker>,
        content: &str,
        reasoning: &str,
        prompt_tokens: usize,
        completion_tokens: usize,
    ) {
        if let Some(tr) = tracker {
            tr.prompt_tokens
                .store(prompt_tokens as u64, Ordering::Relaxed);
            tr.output_tokens
                .store(completion_tokens as u64, Ordering::Relaxed);
            let has_text = !content.is_empty() || !reasoning.is_empty();
            if !has_text {
                return;
            }
            let need_lock = !tr.has_first_tok.load(Ordering::Relaxed)
                || (!content.is_empty() && !tr.preview_full.load(Ordering::Relaxed))
                || (!reasoning.is_empty() && !tr.reasoning_full.load(Ordering::Relaxed));
            if !need_lock {
                return;
            }
        }
        self.record_native_token(req_id, content, reasoning, prompt_tokens, completion_tokens);
    }

    /// Zero-parse fast path for native Rust streaming tokens (avoids re-parsing serialized SSE JSON).
    pub fn record_native_token(
        &self,
        req_id: &str,
        content: &str,
        reasoning: &str,
        prompt_tokens: usize,
        completion_tokens: usize,
    ) {
        let Ok(mut g) = self.inner.lock() else {
            return;
        };
        let Some(r) = g.live_reqs.get_mut(req_id) else {
            return;
        };
        if !content.is_empty() || !reasoning.is_empty() {
            if r.first_token_at.is_none() {
                r.first_token_at = Some(Instant::now());
                r.tracker.has_first_tok.store(true, Ordering::Relaxed);
            }
            if !content.is_empty() && r.preview.len() < 400 {
                r.preview.push_str(content);
                if r.preview.len() >= 400 {
                    r.tracker.preview_full.store(true, Ordering::Relaxed);
                }
            }
            if !reasoning.is_empty() && r.reasoning_preview.len() < 400 {
                r.reasoning_preview.push_str(reasoning);
                if r.reasoning_preview.len() >= 400 {
                    r.tracker.reasoning_full.store(true, Ordering::Relaxed);
                }
            }
        }
        r.tracker
            .prompt_tokens
            .store(prompt_tokens as u64, Ordering::Relaxed);
        r.tracker
            .output_tokens
            .store(completion_tokens as u64, Ordering::Relaxed);
    }

    pub fn finish_request(&self, req_id: &str, status: u16, error: Option<String>) {
        let Ok(mut g) = self.inner.lock() else {
            return;
        };
        let Some(r) = g.live_reqs.remove(req_id) else {
            return;
        };
        let prompt_toks = r.tracker.prompt_tokens.load(Ordering::Relaxed);
        let output_toks = r.tracker.output_tokens.load(Ordering::Relaxed);
        let elapsed_ms = r.started.elapsed().as_secs_f64() * 1000.0;
        let ttft_ms = r
            .first_token_at
            .map(|t| t.duration_since(r.started).as_secs_f64() * 1000.0);
        let decode_ms = ttft_ms
            .map(|t| (elapsed_ms - t).max(1.0))
            .unwrap_or(elapsed_ms.max(1.0));
        let decode_toks = output_toks.saturating_sub(1);
        let tok_s = if decode_toks > 0 && ttft_ms.is_some() {
            (decode_toks as f64) * 1000.0 / decode_ms
        } else {
            0.0
        };
        let prefill_s = ttft_ms
            .filter(|&t| t > 0.1)
            .map(|t| (prompt_toks.saturating_sub(r.cached_tokens) as f64) * 1000.0 / t);

        g.totals.requests += 1;
        g.totals.prompt += prompt_toks;
        g.totals.reused += r.cached_tokens;
        g.totals.written += output_toks;
        if let Some(t) = ttft_ms {
            g.totals.prompt_ms += t;
        }
        g.totals.decode_ms += decode_ms;
        if decode_toks >= 8 && decode_ms >= 10.0 && g.best_tok_s.is_none_or(|b| tok_s > b) {
            g.best_tok_s = Some((tok_s * 10.0).round() / 10.0);
        }
        if let Some(ps) = prefill_s {
            if g.best_prefill_tok_s.is_none_or(|b| ps > b) {
                g.best_prefill_tok_s = Some((ps * 10.0).round() / 10.0);
            }
        }

        let finish_reason = if status >= 400 || error.is_some() {
            "error"
        } else {
            "stop"
        };
        let started_unix = unix_secs_f64() - elapsed_ms / 1000.0;
        let ttft_s = ttft_ms.map(|t| (t / 1000.0 * 1000.0).round() / 1000.0);
        let dur_s = (elapsed_ms / 1000.0 * 1000.0).round() / 1000.0;
        let tok_s_r = (tok_s * 10.0).round() / 10.0;
        let prefill_r = prefill_s.map(|ps| (ps * 10.0).round() / 10.0);

        let rec = LiveReqState {
            id: r.id.clone(),
            path: r.path.clone(),
            method: "POST".into(),
            started_at: started_unix,
            ttft_ms: ttft_ms.map(|t| (t * 10.0).round() / 10.0),
            output_tokens_est: output_toks,
            prompt_tokens_est: prompt_toks,
            cached_tokens: r.cached_tokens,
            model: r.model.clone(),
            stream: r.stream,
            status: Some(status),
            elapsed_ms: (elapsed_ms * 10.0).round() / 10.0,
            tok_s: tok_s_r,
            preview: r.preview,
            reasoning_preview: r.reasoning_preview,
            error,
        };
        if g.records.len() >= MAX_MONITOR_RECORDS {
            g.records.pop_front();
        }
        g.records.push_back(rec);

        if g.history_reqs.len() >= MAX_HISTORY_REQS {
            g.history_reqs.pop_front();
        }
        g.history_reqs.push_back(json!({
            "time": started_unix,
            "id": r.id,
            "model": r.model,
            "slot": 0,
            "path": r.path,
            "prompt_tokens": prompt_toks,
            "cached_tokens": r.cached_tokens,
            "prefill_tok_s": prefill_r,
            "ttft_s": ttft_s,
            "ttft_ms": ttft_ms.map(|t| (t * 10.0).round() / 10.0),
            "output_tokens": output_toks,
            "decode_tok_s": tok_s_r,
            "duration_s": dur_s,
            "finish": finish_reason,
            "status": status,
        }));
    }

    pub fn current_rates(&self) -> (f64, f64) {
        let Ok(g) = self.inner.lock() else {
            return (0.0, 0.0);
        };
        let mut tok_s = 0.0;
        let mut pre_s = 0.0;
        for r in g.live_reqs.values() {
            if let Some(ft) = r.first_token_at {
                let dec_toks = r.tracker.output_tokens.load(Ordering::Relaxed).saturating_sub(1);
                if dec_toks > 0 {
                    let d = ft.elapsed().as_secs_f64().max(0.05);
                    tok_s += (dec_toks as f64) / d;
                }
            } else {
                let e = r.started.elapsed().as_secs_f64().max(0.05);
                pre_s += (r.tracker.prompt_tokens.load(Ordering::Relaxed) as f64) / e;
            }
        }
        (tok_s, pre_s)
    }

    pub fn snapshot_json(&self) -> Value {
        let tel = self.telemetry.snapshot();
        let gpus = &tel.hardware.gpus;
        let total_vram: u64 = gpus.iter().map(|g| g.mem_total).sum::<u64>().max(1);
        let primary_frac = gpus
            .first()
            .map(|g| (g.mem_total as f64) / (total_vram as f64))
            .unwrap_or(1.0);

        let (
            totals,
            bm,
            active_cnt,
            reqs,
            best_tok_s,
            best_pre_s,
            dyn_k,
            live_state,
            last_pt,
            last_gt,
            last_el,
        ) = {
            let Ok(g) = self.inner.lock() else {
                return json!({});
            };
            let active = g.live_reqs.len() as u64;
            let state_str = if active > 0 {
                if g.live_reqs.values().any(|r| r.first_token_at.is_some()) {
                    "generating"
                } else {
                    "reading"
                }
            } else {
                "idle"
            };
            let last_r = g.live_reqs.values().next();
            (
                g.totals.clone(),
                g.bench_metrics.clone(),
                active,
                g.history_reqs.iter().cloned().collect::<Vec<_>>(),
                g.best_tok_s,
                g.best_prefill_tok_s,
                g.bench_metrics.dynamic_mtp_k.map(|k| k.round() as i64),
                state_str,
                last_r.map(|r| r.tracker.prompt_tokens.load(Ordering::Relaxed)),
                last_r.map(|r| r.tracker.output_tokens.load(Ordering::Relaxed)),
                last_r.map(|r| (r.started.elapsed().as_secs_f64() * 10.0).round() / 10.0),
            )
        };

        let (cur_tok_s, cur_pre_s) = self.current_rates();
        let active_rate = if live_state == "generating" {
            cur_tok_s
        } else {
            cur_pre_s * 0.05
        };
        let (tiers, routed, recent) =
            build_experts_hex_map(primary_frac, gpus.len() > 1, active_rate);
        let tier_ints: Vec<u16> = tiers.into_iter().map(u16::from).collect();

        let ver = match dyn_k {
            Some(k) => format!("vLLM 0.34.0 · Rust · {} · MTP k={k}", self.engine_mode),
            None => format!("vLLM 0.34.0 · Rust · {}", self.engine_mode),
        };
        let gpu_mem_used: u64 = gpus.iter().map(|g| g.mem_used).sum();

        let (cur_model, cur_max_ctx, is_loaded, has_vis) = self.active_model_info();
        let mut engine_obj = json!({
            "model": cur_model,
            "max_context": cur_max_ctx,
            "version": ver,
            "commit": "win-sm120-rust",
            "spill": Value::Null,
            "expert_total": MAP_CELLS,
            "gpu_weight_bytes": gpu_mem_used,
            "host_weight_bytes": 0,
            "drafts_offered": if bm.spec_draft_tokens > 0.0 { json!(bm.spec_draft_tokens as u64) } else { Value::Null },
            "drafts_accepted": if bm.spec_accepted_tokens > 0.0 { json!(bm.spec_accepted_tokens as u64) } else { Value::Null },
        });
        if let Some(k) = dyn_k {
            engine_obj["dynamic_mtp_k"] = json!(k);
        }

        let mut basalt_obj = json!({
            "gpus": gpus.len().max(1),
            "kv": if bm.kv_cache_usage_perc > 0.0 { format!("{:.0}%", bm.kv_cache_usage_perc * 100.0) } else { "auto".to_string() },
            "slots": self.max_slots,
            "video": false,
        });
        if let Some(k) = dyn_k {
            basalt_obj["mtp_k"] = json!(k);
        }
        let modalities = if has_vis {
            json!(["text", "image"])
        } else {
            json!(["text"])
        };
        let models_arr = if is_loaded {
            json!([{
                "id": cur_model,
                "object": "model",
                "created": self.started_at,
                "owned_by": "aiko-super-inference-engine",
                "context_length": cur_max_ctx,
                "status": { "value": "loaded" },
                "asleep": false,
                "running": active_cnt,
                "queued": bm.num_requests_waiting as u64,
                "architecture": { "input_modalities": modalities },
                "basalt": basalt_obj,
            }])
        } else {
            json!([])
        };

        json!({
            "engine": engine_obj,
            "live": {
                "state": if is_loaded { live_state } else { "unloaded" },
                "prompt_tokens": last_pt,
                "generated": last_gt,
                "elapsed_s": last_el,
                "tok_s": if live_state == "generating" { json!((cur_tok_s * 10.0).round() / 10.0) } else { Value::Null },
                "prefill_tok_s_mean": if live_state == "reading" { json!((cur_pre_s * 10.0).round() / 10.0) } else { Value::Null },
                "phase": Value::Null,
                "load": Value::Null,
                "queued": bm.num_requests_waiting as u64,
                "slots": {
                    "total": self.max_slots,
                    "active": active_cnt,
                    "queue_depth": bm.num_requests_waiting as u64,
                },
                "queue": [],
                "kv": {
                    "used_tokens": (bm.kv_cache_usage_perc * (cur_max_ctx as f64)).round() as u64,
                    "capacity_tokens": cur_max_ctx,
                },
                "preempted": bm.num_preemptions as u64,
            },
            "slots": [],
            "requests": reqs,
            "best": {
                "tok_s": best_tok_s,
                "prefill_tok_s": best_pre_s,
            },
            "experts_map": {
                "kind": "weights",
                "total": MAP_CELLS,
                "window_s": 1,
                "tier": tier_ints,
                "routed": routed,
                "recent": recent,
            },
            "gaps": Value::Null,
            "started": self.started_at,
            "totals": totals,
            "conversation": { "parked": 0, "bytes": 0 },
            "hardware": tel.hardware,
            "hardware_static": tel.hardware_static,
            "history": tel.history,
            "models": models_arr,
            "swap": Value::Null,
        })
    }

    pub fn props_json(&self) -> Value {
        let bm = self.get_bench_metrics();
        let (cur_model, cur_max_ctx, _is_loaded, has_vis) = self.active_model_info();
        let ver = match bm.dynamic_mtp_k {
            Some(k) => format!(
                "vLLM 0.34.0 · Rust · {} · MTP k={}",
                self.engine_mode,
                k.round() as i64
            ),
            None => format!("vLLM 0.34.0 · Rust · {}", self.engine_mode),
        };
        json!({
            "default_generation_settings": {
                "n_ctx": cur_max_ctx,
                "params": { "n_predict": -1 }
            },
            "total_slots": self.max_slots,
            "model_alias": cur_model,
            "modalities": { "vision": has_vis, "video": false },
            "models_autoload": false,
            "is_sleeping": false,
            "build_info": format!("{ENGINE_NAME} ({ver})"),
            "basalt": { "version": ver, "capabilities": ["logprobs", "prompt_logprobs"] }
        })
    }

    pub fn monitor_json(&self, id: Option<&str>) -> Option<Value> {
        let g = self.inner.lock().ok()?;
        if let Some(target) = id {
            return g
                .records
                .iter()
                .find(|r| r.id == target)
                .map(|r| serde_json::to_value(r).unwrap_or(Value::Null));
        }
        let items: Vec<&LiveReqState> = g.records.iter().rev().collect();
        Some(json!({ "requests": items, "active": g.live_reqs.len() }))
    }

    pub fn monitor_clear(&self) -> Value {
        if let Ok(mut g) = self.inner.lock() {
            g.records.clear();
        }
        json!({ "ok": true })
    }

    pub fn update_pricing(&self, body: &Value) -> Value {
        let Ok(mut g) = self.inner.lock() else {
            return json!({ "ok": false });
        };
        if let Some(v) = body.get("cost_input_per_million").and_then(|x| x.as_f64()) {
            g.totals.cost_input_per_million = v;
        }
        if let Some(v) = body.get("cost_output_per_million").and_then(|x| x.as_f64()) {
            g.totals.cost_output_per_million = v;
        }
        json!({ "ok": true, "totals": g.totals })
    }

    pub fn reset_totals(&self) -> Value {
        let Ok(mut g) = self.inner.lock() else {
            return json!({ "ok": false });
        };
        let now = unix_secs();
        g.totals.since = now;
        g.totals.requests = 0;
        g.totals.prompt = 0;
        g.totals.reused = 0;
        g.totals.written = 0;
        g.totals.prompt_ms = 0.0;
        g.totals.decode_ms = 0.0;
        g.totals.cost_usd = 0.0;
        json!({ "ok": true, "totals": g.totals })
    }

    pub fn config_json(&self) -> Value {
        json!({
            "engine": ENGINE_NAME,
            "runtime": "native-rust",
            "mode": self.engine_mode,
            "model": self.model_name,
            "max_context": self.max_context,
            "max_slots": self.max_slots,
        })
    }

    pub fn ssd_budget_json(&self) -> Value {
        let mut candidates: Vec<PathBuf> = Vec::with_capacity(3);
        if let Some(p) = &self.ssd_report_path {
            candidates.push(p.clone());
        }
        if let Ok(env_p) = std::env::var("AIKO_SSD_REPORT_PATH") {
            if !env_p.is_empty() {
                candidates.push(PathBuf::from(env_p));
            }
        }
        candidates.push(PathBuf::from("win-sm120/ssd_expert_limit_report.json"));
        for p in candidates {
            if p.is_file() {
                let mtime = fs::metadata(&p).and_then(|m| m.modified()).ok();
                if let Ok(g) = self.inner.lock() {
                    if let Some(ref c) = g.ssd_cache {
                        if c.mtime.is_some() && c.mtime == mtime {
                            return c.cached.clone();
                        }
                    }
                }
                if let Ok(raw) = fs::read_to_string(&p) {
                    if let Ok(val) = serde_json::from_str::<Value>(&raw) {
                        if let Ok(mut g) = self.inner.lock() {
                            g.ssd_cache = Some(SsdReportCache {
                                mtime,
                                cached: val.clone(),
                            });
                        }
                        return val;
                    }
                }
            }
        }
        json!({
            "status": "not_calibrated",
            "message": "Run win-sm120/ssd_expert_limit.py to generate ssd_expert_limit_report.json."
        })
    }

    pub fn read_logs_since(&self, after: u64, limit: usize) -> Value {
        let (lines, last) = self.logs.since(after, limit.clamp(1, 500));
        json!({ "lines": lines, "last": last })
    }

    pub fn read_logs_snapshot(
        &self,
        after: Option<u64>,
        limit: usize,
        instance: Option<&str>,
    ) -> Value {
        let snap = self.logs.snapshot(after, limit.clamp(1, 500), instance);
        serde_json::to_value(snap).unwrap_or_else(
            |_| json!({ "instance_id": "rust", "reset": false, "lines": [], "next": 0 }),
        )
    }

    pub fn safe_static_file(&self, base: &Path, rel: &str) -> Option<(Vec<u8>, &'static str)> {
        let base_c = base.canonicalize().ok()?;
        let rel_clean = rel
            .trim_start_matches('/')
            .replace('/', std::path::MAIN_SEPARATOR_STR);
        let full = base_c.join(rel_clean).canonicalize().ok()?;
        if !full.starts_with(&base_c) || !full.is_file() {
            return None;
        }
        let bytes = fs::read(&full).ok()?;
        let ext = full
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let mime = match ext.as_str() {
            "html" => "text/html; charset=utf-8",
            "css" => "text/css; charset=utf-8",
            "js" | "mjs" => "application/javascript; charset=utf-8",
            "json" => "application/json; charset=utf-8",
            "svg" => "image/svg+xml",
            "png" => "image/png",
            "webp" => "image/webp",
            "woff2" => "font/woff2",
            "woff" => "font/woff",
            "txt" => "text/plain; charset=utf-8",
            _ => "application/octet-stream",
        };
        Some((bytes, mime))
    }

    pub fn search_docs(&self, q: &str) -> Value {
        let q_low = q.to_ascii_lowercase();
        let mut results = Vec::new();
        let Some(ref root) = self.docs_dir else {
            return json!({ "results": results });
        };
        for name in ["README.md", "win-sm120/HANDOFF.md"] {
            let p = root.join(name);
            if let Ok(text) = fs::read_to_string(&p) {
                if q_low.is_empty() || text.to_ascii_lowercase().contains(&q_low) {
                    results.push(json!({ "path": name, "title": name }));
                }
            }
        }
        json!({ "results": results })
    }

    pub fn read_doc(&self, path: &str) -> Value {
        let Some(ref root) = self.docs_dir else {
            return json!({ "error": "docs disabled" });
        };
        if let Some((bytes, _)) = self.safe_static_file(root, path) {
            return json!({
                "path": path,
                "content": String::from_utf8_lossy(&bytes).into_owned(),
            });
        }
        json!({ "error": "doc not found" })
    }
}
