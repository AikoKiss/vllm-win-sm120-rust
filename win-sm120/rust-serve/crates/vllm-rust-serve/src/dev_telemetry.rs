//! Lock-free toggleable Developer Telemetry & Automatic Engine Bug/Anomaly Detector.
//!
//! When disabled (default unless `--dev-telemetry` or `AIKO_DEV_TELEMETRY=1`, or enabled live via
//! `POST /v1/dev/telemetry`), `DevTelemetryHub::begin_trace` executes a single `Ordering::Relaxed`
//! atomic boolean load (`<0.3 ns`, zero allocations, zero syscalls, zero mutexes).
//!
//! When enabled, captures per-request microsecond stage waterfalls (`http_parse` -> `tokenize` ->
//! `worker_queue` -> `gpu_prefill` -> `first_raw_tok` -> `first_wire_ttfm` -> per-token `ITL`
//! distribution -> `spec_decode` efficiency -> `WDDM/NVML` delta) and automatically detects 11
//! classes of engine regressions/bugs in real time, with optional JSONL flight-recorder persistence.

use aiko_infer::engine::{EngineTelemetrySnapshot, WorkerStageProbe};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, VecDeque};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use vllm_cuda_rt::{query_nvml_clocks, query_wddm_memory};

const MAX_TRACES: usize = 512;
const MAX_ANOMALIES: usize = 256;
const MAX_ITL_SAMPLES: usize = 4096;
const TAIL_TOKEN_WINDOW: usize = 128;

fn now_unix_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct PercentileStats {
    pub count: usize,
    pub min: f64,
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
    pub mean: f64,
}

pub fn compute_percentiles_f64(vals: &[f64]) -> Option<PercentileStats> {
    if vals.is_empty() {
        return None;
    }
    let mut sorted: Vec<f64> = vals.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return None;
    }
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len();
    let sum: f64 = sorted.iter().sum();
    let pick = |q: f64| -> f64 {
        let idx = ((n as f64 - 1.0) * q).round() as usize;
        round3(sorted[idx.min(n - 1)])
    };
    Some(PercentileStats {
        count: n,
        min: round3(sorted[0]),
        p50: pick(0.50),
        p95: pick(0.95),
        p99: pick(0.99),
        max: round3(sorted[n - 1]),
        mean: round3(sum / (n as f64)),
    })
}

/// Exact tail repetition loop detector over generated token IDs.
/// Returns `Some((period, repeats))` if the tail ends with `repeats >= 6` consecutive copies
/// of a pattern of length `period in 1..=12` spanning at least 16 tokens (or >= 10 repeats of 1 token).
pub fn detect_tail_token_loop(tokens: &[u32]) -> Option<(usize, usize)> {
    let n = tokens.len();
    if n < 10 {
        return None;
    }
    for period in 1..=12 {
        let min_reps = if period == 1 {
            12
        } else if period == 2 {
            8
        } else {
            6
        };
        if n < period * min_reps {
            continue;
        }
        let pat = &tokens[n - period..n];
        // Ignore trivial whitespace-like 2-rep noise unless all `min_reps` blocks match identically.
        let mut reps = 1usize;
        while n >= (reps + 1) * period {
            let start = n - (reps + 1) * period;
            if &tokens[start..start + period] == pat {
                reps += 1;
            } else {
                break;
            }
        }
        if reps >= min_reps {
            return Some((period, reps));
        }
    }
    None
}

#[derive(Debug, Clone, Serialize)]
pub struct DevAnomaly {
    pub seq: u64,
    pub time: f64,
    pub req_id: String,
    pub severity: &'static str, // "warn" | "error"
    pub kind: &'static str,
    pub message: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct DevTraceRecord {
    pub seq: u64,
    pub req_id: String,
    pub path: String,
    pub model: String,
    pub stream: bool,
    pub thinking_enabled: bool,
    pub started_at: f64,
    pub finished_at: f64,
    pub http_status: u16,
    pub finish_reason: String,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub output_tokens: usize,
    pub max_tokens: usize,
    pub active_at_start: u64,
    // Microsecond / millisecond stage waterfall
    pub http_parse_ms: f64,
    pub tokenize_ms: f64,
    pub queue_wait_ms: f64,
    pub gpu_prefill_ms: f64,
    pub first_raw_tok_ms: Option<f64>,
    pub ttfm_ms: Option<f64>,
    pub parser_holdback_ms: Option<f64>,
    pub parser_holdback_tokens: u64,
    pub wall_ms: f64,
    pub decode_ms: f64,
    pub prefill_tok_s: Option<f64>,
    pub decode_tok_s: Option<f64>,
    // Inter-token latency (ITL) distribution
    pub itl_count: usize,
    pub itl_p50_ms: Option<f64>,
    pub itl_p95_ms: Option<f64>,
    pub itl_p99_ms: Option<f64>,
    pub itl_max_ms: Option<f64>,
    pub itl_mean_ms: Option<f64>,
    pub itl_stalls_gt_80ms: usize,
    // Speculative decoding
    pub spec_drafts: u64,
    pub spec_offered: u64,
    pub spec_accepted: u64,
    pub spec_accept_pct: Option<f64>,
    pub tokens_per_step: Option<f64>,
    // Hardware / WDDM health snapshot at finish
    pub wddm_local_gib: f64,
    pub wddm_shared_mib: f64,
    pub wddm_shared_delta_mib: f64,
    pub gpu_sm_mhz: u32,
    pub gpu_temp_c: u32,
    pub gpu_power_w: f64,
    pub gpu_throttle: String,
    pub error: Option<String>,
    pub anomalies: Vec<String>,
}

struct RecorderTimingBuf {
    last_tok_at: Option<Instant>,
    itl_us: Vec<u32>,
    tail_tokens: VecDeque<u32>,
}

/// Active per-request recorder allocated ONLY when `DevTelemetryHub::is_enabled()` is `true`.
pub struct DevReqRecorder {
    pub req_id: String,
    pub path: String,
    pub model: String,
    pub stream: bool,
    pub thinking_enabled: bool,
    pub max_tokens: usize,
    pub prompt_tokens: usize,
    pub req_t0: Instant,
    pub started_unix: f64,
    pub http_parse_us: u64,
    pub tokenize_us: u64,
    pub active_at_start: u64,
    pub spec_start: (u64, u64, u64),
    pub wddm_shared_start: u64,
    pub worker_probe: Arc<WorkerStageProbe>,
    raw_tok_count: AtomicU64,
    first_raw_tok_us: AtomicU64,
    first_wire_us: AtomicU64,
    holdback_tokens_at_wire: AtomicU64,
    cached_tokens: AtomicU64,
    output_tokens: AtomicU64,
    has_tools: AtomicBool,
    unterminated_tools: AtomicBool,
    client_disconnected: AtomicBool,
    buf: Mutex<RecorderTimingBuf>,
}

impl DevReqRecorder {
    #[inline]
    pub fn on_raw_chunk(
        &self,
        token_id: Option<u32>,
        completion_tokens: usize,
        cached_tokens: usize,
    ) {
        let now = Instant::now();
        let elapsed_us = (self.req_t0.elapsed().as_micros() as u64).max(1);
        let prev_n = self.raw_tok_count.fetch_add(1, Ordering::Relaxed);
        if prev_n == 0 {
            self.first_raw_tok_us.store(elapsed_us, Ordering::Relaxed);
        }
        self.cached_tokens
            .store(cached_tokens as u64, Ordering::Relaxed);
        self.output_tokens
            .store(completion_tokens as u64, Ordering::Relaxed);
        if let Ok(mut g) = self.buf.lock() {
            if let Some(prev_at) = g.last_tok_at {
                if g.itl_us.len() < MAX_ITL_SAMPLES {
                    let dt = now.saturating_duration_since(prev_at).as_micros() as u64;
                    g.itl_us.push(dt.min(u32::MAX as u64) as u32);
                }
            }
            g.last_tok_at = Some(now);
            if let Some(tid) = token_id {
                if g.tail_tokens.len() >= TAIL_TOKEN_WINDOW {
                    g.tail_tokens.pop_front();
                }
                g.tail_tokens.push_back(tid);
            }
        }
    }

    #[inline]
    pub fn on_wire_emit(&self) {
        let us = (self.req_t0.elapsed().as_micros() as u64).max(1);
        if self
            .first_wire_us
            .compare_exchange(0, us, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            let raw_so_far = self.raw_tok_count.load(Ordering::Relaxed);
            self.holdback_tokens_at_wire
                .store(raw_so_far.saturating_sub(1), Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn set_tool_state(&self, has_tools: bool, unterminated_tools: bool) {
        if has_tools {
            self.has_tools.store(true, Ordering::Relaxed);
        }
        self.unterminated_tools
            .store(unterminated_tools, Ordering::Relaxed);
    }

    #[inline]
    pub fn mark_client_disconnected(&self) {
        self.client_disconnected.store(true, Ordering::Relaxed);
    }
}

struct HubInner {
    traces: VecDeque<DevTraceRecord>,
    anomalies: VecDeque<DevAnomaly>,
    anomaly_counts: BTreeMap<String, u64>,
    jsonl_path: Option<PathBuf>,
    total_captured: u64,
    total_anomalies: u64,
}

pub struct DevTelemetryHub {
    gpu_index: i32,
    enabled: AtomicBool,
    next_trace_seq: AtomicU64,
    next_anom_seq: AtomicU64,
    started_unix: u64,
    cached_wddm_local: AtomicU64,
    cached_wddm_shared: AtomicU64,
    cached_sm_mhz: AtomicU64,
    cached_temp_c: AtomicU64,
    cached_power_mw: AtomicU64,
    inner: Mutex<HubInner>,
}

impl DevTelemetryHub {
    pub fn new(gpu_index: i32, initial_enabled: bool, jsonl_path: Option<PathBuf>) -> Arc<Self> {
        let started_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let hub = Arc::new(Self {
            gpu_index,
            enabled: AtomicBool::new(initial_enabled),
            next_trace_seq: AtomicU64::new(1),
            next_anom_seq: AtomicU64::new(1),
            started_unix,
            cached_wddm_local: AtomicU64::new(0),
            cached_wddm_shared: AtomicU64::new(0),
            cached_sm_mhz: AtomicU64::new(0),
            cached_temp_c: AtomicU64::new(0),
            cached_power_mw: AtomicU64::new(0),
            inner: Mutex::new(HubInner {
                traces: VecDeque::with_capacity(MAX_TRACES),
                anomalies: VecDeque::with_capacity(MAX_ANOMALIES),
                anomaly_counts: BTreeMap::new(),
                jsonl_path,
                total_captured: 0,
                total_anomalies: 0,
            }),
        });
        hub.refresh_hw_atomics();
        let weak = Arc::downgrade(&hub);
        let _ = std::thread::Builder::new()
            .name("aiko-dev-hw-poll".into())
            .spawn(move || loop {
                std::thread::sleep(std::time::Duration::from_millis(500));
                let Some(h) = weak.upgrade() else {
                    break;
                };
                if h.is_enabled() {
                    h.refresh_hw_atomics();
                }
            });
        hub
    }

    fn refresh_hw_atomics(&self) {
        let w = query_wddm_memory(self.gpu_index);
        if w.status == 0 {
            self.cached_wddm_local
                .store(w.local_usage_bytes, Ordering::Relaxed);
            self.cached_wddm_shared
                .store(w.non_local_usage_bytes, Ordering::Relaxed);
        }
        let n = query_nvml_clocks(self.gpu_index.max(0) as u32);
        if n.status == 0 {
            self.cached_sm_mhz
                .store(n.sm_mhz as u64, Ordering::Relaxed);
            self.cached_temp_c
                .store(n.temp_c as u64, Ordering::Relaxed);
            self.cached_power_mw
                .store(n.power_mw as u64, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    pub fn set_config(
        &self,
        enabled: Option<bool>,
        clear: bool,
        jsonl_path: Option<Option<PathBuf>>,
    ) -> Value {
        if let Some(en) = enabled {
            self.enabled.store(en, Ordering::Relaxed);
            if en {
                self.refresh_hw_atomics();
            }
        }
        if let Ok(mut g) = self.inner.lock() {
            if clear {
                g.traces.clear();
                g.anomalies.clear();
                g.anomaly_counts.clear();
                g.total_captured = 0;
                g.total_anomalies = 0;
            }
            if let Some(jp) = jsonl_path {
                g.jsonl_path = jp;
            }
        }
        self.status_badge_json()
    }

    pub fn clear(&self) -> Value {
        self.set_config(None, true, None)
    }

    /// Tiny O(1) summary embedded in `/status` so the WebUI topbar `DEV` pill updates in real time.
    pub fn status_badge_json(&self) -> Value {
        let en = self.is_enabled();
        let (traces, anomalies, total_anomalies, jsonl) = if let Ok(g) = self.inner.lock() {
            (
                g.traces.len(),
                g.anomalies.len(),
                g.total_anomalies,
                g.jsonl_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
            )
        } else {
            (0, 0, 0, None)
        };
        json!({
            "enabled": en,
            "traces": traces,
            "anomalies": anomalies,
            "total_anomalies": total_anomalies,
            "jsonl_path": jsonl,
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn begin_trace(
        &self,
        req_id: &str,
        path: &str,
        model: &str,
        stream: bool,
        thinking_enabled: bool,
        prompt_tokens: usize,
        max_tokens: usize,
        req_t0: Instant,
        http_parse_us: u64,
        tokenize_us: u64,
        active_at_start: u64,
        eng_snap: &EngineTelemetrySnapshot,
    ) -> Option<Arc<DevReqRecorder>> {
        if !self.is_enabled() {
            return None;
        }
        let shared_start = self.cached_wddm_shared.load(Ordering::Relaxed);
        Some(Arc::new(DevReqRecorder {
            req_id: req_id.to_string(),
            path: path.to_string(),
            model: model.to_string(),
            stream,
            thinking_enabled,
            max_tokens,
            prompt_tokens,
            req_t0,
            started_unix: now_unix_f64(),
            http_parse_us,
            tokenize_us,
            active_at_start,
            spec_start: (
                eng_snap.spec_drafts,
                eng_snap.spec_draft_tokens,
                eng_snap.spec_accepted_tokens,
            ),
            wddm_shared_start: shared_start,
            worker_probe: WorkerStageProbe::new(),
            raw_tok_count: AtomicU64::new(0),
            first_raw_tok_us: AtomicU64::new(0),
            first_wire_us: AtomicU64::new(0),
            holdback_tokens_at_wire: AtomicU64::new(0),
            cached_tokens: AtomicU64::new(0),
            output_tokens: AtomicU64::new(0),
            has_tools: AtomicBool::new(false),
            unterminated_tools: AtomicBool::new(false),
            client_disconnected: AtomicBool::new(false),
            buf: Mutex::new(RecorderTimingBuf {
                last_tok_at: None,
                itl_us: Vec::with_capacity(256),
                tail_tokens: VecDeque::with_capacity(TAIL_TOKEN_WINDOW),
            }),
        }))
    }

    /// Record an early HTTP error (400/500 before generation starts) when dev telemetry is ON.
    pub fn record_early_error(
        &self,
        req_id: &str,
        path: &str,
        model: &str,
        http_status: u16,
        err_msg: &str,
        elapsed_ms: f64,
    ) -> Vec<String> {
        if !self.is_enabled() {
            return Vec::new();
        }
        let now = now_unix_f64();
        let seq = self.next_trace_seq.fetch_add(1, Ordering::Relaxed);
        let msg = format!("{req_id} ({path}) HTTP {http_status}: {err_msg}");
        let trace = DevTraceRecord {
            seq,
            req_id: req_id.to_string(),
            path: path.to_string(),
            model: model.to_string(),
            stream: false,
            thinking_enabled: false,
            started_at: now - elapsed_ms / 1000.0,
            finished_at: now,
            http_status,
            finish_reason: "error".to_string(),
            prompt_tokens: 0,
            cached_tokens: 0,
            output_tokens: 0,
            max_tokens: 0,
            active_at_start: 0,
            http_parse_ms: round3(elapsed_ms),
            tokenize_ms: 0.0,
            queue_wait_ms: 0.0,
            gpu_prefill_ms: 0.0,
            first_raw_tok_ms: None,
            ttfm_ms: None,
            parser_holdback_ms: None,
            parser_holdback_tokens: 0,
            wall_ms: round3(elapsed_ms),
            decode_ms: 0.0,
            prefill_tok_s: None,
            decode_tok_s: None,
            itl_count: 0,
            itl_p50_ms: None,
            itl_p95_ms: None,
            itl_p99_ms: None,
            itl_max_ms: None,
            itl_mean_ms: None,
            itl_stalls_gt_80ms: 0,
            spec_drafts: 0,
            spec_offered: 0,
            spec_accepted: 0,
            spec_accept_pct: None,
            tokens_per_step: None,
            wddm_local_gib: 0.0,
            wddm_shared_mib: 0.0,
            wddm_shared_delta_mib: 0.0,
            gpu_sm_mhz: 0,
            gpu_temp_c: 0,
            gpu_power_w: 0.0,
            gpu_throttle: String::new(),
            error: Some(err_msg.to_string()),
            anomalies: vec![format!("http_error: {msg}")],
        };
        let anom = DevAnomaly {
            seq: self.next_anom_seq.fetch_add(1, Ordering::Relaxed),
            time: now,
            req_id: req_id.to_string(),
            severity: if http_status >= 500 { "error" } else { "warn" },
            kind: "http_error",
            message: msg.clone(),
        };
        self.commit_trace_and_anomalies(trace, vec![anom]);
        vec![msg]
    }

    #[allow(clippy::too_many_arguments)]
    pub fn finish_trace(
        &self,
        rec: &DevReqRecorder,
        http_status: u16,
        finish_reason: &str,
        error: Option<&str>,
        final_output_tokens: Option<usize>,
        final_cached_tokens: Option<usize>,
        solo_non_overlapping: bool,
        eng_snap: &EngineTelemetrySnapshot,
    ) -> Vec<String> {
        let wall_ms = rec.req_t0.elapsed().as_secs_f64() * 1000.0;
        let finished_unix = now_unix_f64();
        let (q_us, pf_us, _probe_chunks) = rec.worker_probe.timings_us();
        let raw_first_us = rec.first_raw_tok_us.load(Ordering::Relaxed);
        let wire_first_us = rec.first_wire_us.load(Ordering::Relaxed);
        let holdback_toks = rec.holdback_tokens_at_wire.load(Ordering::Relaxed);
        let out_toks = final_output_tokens
            .unwrap_or_else(|| rec.output_tokens.load(Ordering::Relaxed) as usize);
        let cached_toks = final_cached_tokens
            .unwrap_or_else(|| rec.cached_tokens.load(Ordering::Relaxed) as usize)
            .min(rec.prompt_tokens);

        let first_raw_ms = (raw_first_us > 0).then(|| round3(raw_first_us as f64 / 1000.0));
        let ttfm_ms = if wire_first_us > 0 {
            Some(round3(wire_first_us as f64 / 1000.0))
        } else {
            first_raw_ms
        };
        let holdback_ms = match (first_raw_ms, ttfm_ms) {
            (Some(r), Some(w)) if w >= r => Some(round3(w - r)),
            _ => None,
        };

        let prefill_anchor_ms = first_raw_ms
            .or(ttfm_ms)
            .unwrap_or_else(|| (pf_us as f64 / 1000.0).max(0.1));
        let decode_ms = (wall_ms - prefill_anchor_ms).max(0.0);
        let fresh_prompt = rec.prompt_tokens.saturating_sub(cached_toks);
        let prefill_ms_for_rate = if pf_us > 0 {
            pf_us as f64 / 1000.0
        } else {
            prefill_anchor_ms
        };
        let prefill_tok_s = (fresh_prompt > 0 && prefill_ms_for_rate >= 0.5)
            .then(|| round2((fresh_prompt as f64) / (prefill_ms_for_rate / 1000.0)));
        let decode_tok_s = (out_toks > 1 && decode_ms >= 2.0)
            .then(|| round2(((out_toks - 1) as f64) / (decode_ms / 1000.0)));

        let (itl_ms_vec, tail_vec) = if let Ok(g) = rec.buf.lock() {
            let itls: Vec<f64> = g.itl_us.iter().map(|&u| (u as f64) / 1000.0).collect();
            let tail: Vec<u32> = g.tail_tokens.iter().copied().collect();
            (itls, tail)
        } else {
            (Vec::new(), Vec::new())
        };
        let itl_stalls = itl_ms_vec.iter().filter(|&&m| m > 80.0).count();
        let itl_stats = compute_percentiles_f64(&itl_ms_vec);

        let (spec_drafts, spec_offered, spec_accepted) = if solo_non_overlapping {
            (
                eng_snap.spec_drafts.saturating_sub(rec.spec_start.0),
                eng_snap.spec_draft_tokens.saturating_sub(rec.spec_start.1),
                eng_snap
                    .spec_accepted_tokens
                    .saturating_sub(rec.spec_start.2),
            )
        } else {
            (0, 0, 0)
        };
        let spec_accept_pct = (spec_offered > 0)
            .then(|| round2((spec_accepted as f64) / (spec_offered as f64) * 100.0));
        let tokens_per_step = (spec_drafts > 0 && out_toks > spec_accepted as usize).then(|| {
            let target_steps = (out_toks as u64).saturating_sub(spec_accepted).max(1);
            round2((out_toks as f64) / (target_steps as f64))
        });

        let gib = 1024.0_f64.powi(3);
        let mib = 1024.0_f64.powi(2);
        let wddm_local_bytes = self.cached_wddm_local.load(Ordering::Relaxed);
        let wddm_shared_bytes = self.cached_wddm_shared.load(Ordering::Relaxed);
        let wddm_local_gib = round3(wddm_local_bytes as f64 / gib);
        let wddm_shared_mib = round2(wddm_shared_bytes as f64 / mib);
        let wddm_delta_bytes = wddm_shared_bytes.saturating_sub(rec.wddm_shared_start);
        let wddm_shared_delta_mib = round2(wddm_delta_bytes as f64 / mib);

        let nvml_sm = self.cached_sm_mhz.load(Ordering::Relaxed) as u32;
        let nvml_temp = self.cached_temp_c.load(Ordering::Relaxed) as u32;
        let nvml_power = (self.cached_power_mw.load(Ordering::Relaxed) as f64) / 1000.0;
        let gpu_throttle = if nvml_temp >= 87 {
            "thermal_high".to_string()
        } else {
            String::new()
        };

        // ---- Automatic Engine Bug & Anomaly Detection ----
        let mut anoms: Vec<DevAnomaly> = Vec::new();
        let mut push_anom = |severity: &'static str, kind: &'static str, message: String| {
            anoms.push(DevAnomaly {
                seq: self.next_anom_seq.fetch_add(1, Ordering::Relaxed),
                time: finished_unix,
                req_id: rec.req_id.clone(),
                severity,
                kind,
                message,
            });
        };

        if http_status >= 400 || error.is_some() {
            push_anom(
                if http_status >= 500 { "error" } else { "warn" },
                "http_error",
                format!(
                    "{} HTTP {}: {}",
                    rec.req_id,
                    http_status,
                    error.unwrap_or("request failed")
                ),
            );
        }
        if rec.client_disconnected.load(Ordering::Relaxed) {
            push_anom(
                "warn",
                "client_disconnect",
                format!(
                    "{} client disconnected mid-stream at {} output tokens",
                    rec.req_id, out_toks
                ),
            );
        }
        let has_tools = rec.has_tools.load(Ordering::Relaxed);
        let unterm_tools = rec.unterminated_tools.load(Ordering::Relaxed);
        if http_status == 200
            && rec.max_tokens > 0
            && out_toks == 0
            && !has_tools
            && !rec.client_disconnected.load(Ordering::Relaxed)
        {
            push_anom(
                "error",
                "empty_completion",
                format!(
                    "{} returned 0 completion tokens (prompt_tokens={}, max_tokens={})",
                    rec.req_id, rec.prompt_tokens, rec.max_tokens
                ),
            );
        }
        if unterm_tools {
            push_anom(
                "error",
                "unterminated_tool_args",
                format!(
                    "{} ended with incomplete/unterminated tool_call arguments (finish={finish_reason})",
                    rec.req_id
                ),
            );
        }
        if let Some((period, reps)) = detect_tail_token_loop(&tail_vec) {
            push_anom(
                "error",
                "degenerate_repetition",
                format!(
                    "{} detected tail token repetition loop (period={} tok repeated {}x at end of {} output tokens)",
                    rec.req_id, period, reps, out_toks
                ),
            );
        }
        let hb_limit = if has_tools {
            64
        } else if rec.thinking_enabled {
            8
        } else {
            2
        };
        if holdback_toks > hb_limit {
            push_anom(
                "warn",
                "parser_holdback_high",
                format!(
                    "{} output parser held back {} tokens ({:.1} ms) before first wire SSE emission",
                    rec.req_id,
                    holdback_toks,
                    holdback_ms.unwrap_or(0.0)
                ),
            );
        }
        let q_ms = q_us as f64 / 1000.0;
        if rec.active_at_start <= 1 && q_ms > 50.0 {
            push_anom(
                "warn",
                "queue_contention",
                format!(
                    "{} spent {:.1} ms waiting in worker queue despite low concurrency (active_at_start={})",
                    rec.req_id, q_ms, rec.active_at_start
                ),
            );
        }
        if let Some(t_ms) = ttfm_ms {
            if rec.prompt_tokens <= 512 && q_ms < 20.0 && t_ms > 120.0 {
                push_anom(
                    "warn",
                    "ttfm_spike",
                    format!(
                        "{} short-prompt TTFM spike {:.1} ms (prompt={} tok, gpu_prefill={:.1} ms)",
                        rec.req_id,
                        t_ms,
                        rec.prompt_tokens,
                        pf_us as f64 / 1000.0
                    ),
                );
            }
        }
        if let Some(ref st) = itl_stats {
            if out_toks >= 8 && st.max > 90.0 && st.max > (st.p50.max(1.0) * 5.0) {
                push_anom(
                    "warn",
                    "itl_stall",
                    format!(
                        "{} mid-decode ITL stall: max={:.1} ms vs p50={:.1} ms ({} stalls >80 ms)",
                        rec.req_id, st.max, st.p50, itl_stalls
                    ),
                );
            }
        }
        if wddm_delta_bytes > 16 * 1024 * 1024 {
            push_anom(
                "error",
                "wddm_shared_spill",
                format!(
                    "{} WDDM non-local shared RAM increased by +{:.1} MiB (total {:.1} MiB) — check VRAM budget!",
                    rec.req_id, wddm_shared_delta_mib, wddm_shared_mib
                ),
            );
        }
        if !gpu_throttle.is_empty() {
            push_anom(
                "warn",
                "gpu_throttle",
                format!(
                    "{} GPU {} clock throttle active: {} ({}°C, {:.0} W)",
                    rec.req_id, self.gpu_index, gpu_throttle, nvml_temp, nvml_power
                ),
            );
        }

        let anom_labels: Vec<String> = anoms
            .iter()
            .map(|a| format!("{}: {}", a.kind, a.message))
            .collect();
        let warn_msgs: Vec<String> = anoms.iter().map(|a| a.message.clone()).collect();

        let trace = DevTraceRecord {
            seq: self.next_trace_seq.fetch_add(1, Ordering::Relaxed),
            req_id: rec.req_id.clone(),
            path: rec.path.clone(),
            model: rec.model.clone(),
            stream: rec.stream,
            thinking_enabled: rec.thinking_enabled,
            started_at: rec.started_unix,
            finished_at: finished_unix,
            http_status,
            finish_reason: finish_reason.to_string(),
            prompt_tokens: rec.prompt_tokens,
            cached_tokens: cached_toks,
            output_tokens: out_toks,
            max_tokens: rec.max_tokens,
            active_at_start: rec.active_at_start,
            http_parse_ms: round3(rec.http_parse_us as f64 / 1000.0),
            tokenize_ms: round3(rec.tokenize_us as f64 / 1000.0),
            queue_wait_ms: round3(q_ms),
            gpu_prefill_ms: round3(pf_us as f64 / 1000.0),
            first_raw_tok_ms: first_raw_ms,
            ttfm_ms,
            parser_holdback_ms: holdback_ms,
            parser_holdback_tokens: holdback_toks,
            wall_ms: round3(wall_ms),
            decode_ms: round3(decode_ms),
            prefill_tok_s,
            decode_tok_s,
            itl_count: itl_ms_vec.len(),
            itl_p50_ms: itl_stats.as_ref().map(|s| s.p50),
            itl_p95_ms: itl_stats.as_ref().map(|s| s.p95),
            itl_p99_ms: itl_stats.as_ref().map(|s| s.p99),
            itl_max_ms: itl_stats.as_ref().map(|s| s.max),
            itl_mean_ms: itl_stats.as_ref().map(|s| s.mean),
            itl_stalls_gt_80ms: itl_stalls,
            spec_drafts,
            spec_offered,
            spec_accepted,
            spec_accept_pct,
            tokens_per_step,
            wddm_local_gib,
            wddm_shared_mib,
            wddm_shared_delta_mib,
            gpu_sm_mhz: nvml_sm,
            gpu_temp_c: nvml_temp,
            gpu_power_w: round2(nvml_power),
            gpu_throttle,
            error: error.map(|s| s.to_string()),
            anomalies: anom_labels,
        };

        self.commit_trace_and_anomalies(trace, anoms);
        warn_msgs
    }

    fn commit_trace_and_anomalies(&self, trace: DevTraceRecord, anoms: Vec<DevAnomaly>) {
        let mut jsonl_target: Option<(PathBuf, String)> = None;
        if let Ok(mut g) = self.inner.lock() {
            g.total_captured += 1;
            if g.traces.len() >= MAX_TRACES {
                g.traces.pop_front();
            }
            if let Some(ref p) = g.jsonl_path {
                if let Ok(line) = serde_json::to_string(&trace) {
                    jsonl_target = Some((p.clone(), line));
                }
            }
            g.traces.push_back(trace);
            for a in anoms {
                g.total_anomalies += 1;
                *g.anomaly_counts.entry(a.kind.to_string()).or_insert(0) += 1;
                if g.anomalies.len() >= MAX_ANOMALIES {
                    g.anomalies.pop_front();
                }
                g.anomalies.push_back(a);
            }
        }
        if let Some((path, line)) = jsonl_target {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = std::fs::create_dir_all(parent);
                }
            }
            if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&path) {
                let _ = writeln!(f, "{line}");
            }
        }
    }

    pub fn snapshot_json(&self, trace_limit: usize) -> Value {
        let en = self.is_enabled();
        let Ok(g) = self.inner.lock() else {
            return json!({ "enabled": en });
        };
        let lim = trace_limit.clamp(1, MAX_TRACES);

        let collect_vals = |f: fn(&DevTraceRecord) -> Option<f64>| -> Option<PercentileStats> {
            let v: Vec<f64> = g.traces.iter().filter_map(f).collect();
            compute_percentiles_f64(&v)
        };

        let stage_summary = json!({
            "http_parse_ms": collect_vals(|t| Some(t.http_parse_ms)),
            "tokenize_ms": collect_vals(|t| Some(t.tokenize_ms)),
            "queue_wait_ms": collect_vals(|t| Some(t.queue_wait_ms)),
            "gpu_prefill_ms": collect_vals(|t| (t.gpu_prefill_ms > 0.0).then_some(t.gpu_prefill_ms)),
            "ttfm_ms": collect_vals(|t| t.ttfm_ms),
            "parser_holdback_ms": collect_vals(|t| t.parser_holdback_ms),
            "itl_p50_ms": collect_vals(|t| t.itl_p50_ms),
            "itl_p95_ms": collect_vals(|t| t.itl_p95_ms),
            "itl_max_ms": collect_vals(|t| t.itl_max_ms),
            "prefill_tok_s": collect_vals(|t| t.prefill_tok_s),
            "decode_tok_s": collect_vals(|t| t.decode_tok_s),
            "spec_accept_pct": collect_vals(|t| t.spec_accept_pct),
            "tokens_per_step": collect_vals(|t| t.tokens_per_step),
        });

        let traces_newest: Vec<&DevTraceRecord> = g.traces.iter().rev().take(lim).collect();
        let anoms_newest: Vec<&DevAnomaly> = g.anomalies.iter().rev().take(128).collect();

        json!({
            "enabled": en,
            "gpu_index": self.gpu_index,
            "started": self.started_unix,
            "total_captured": g.total_captured,
            "retained_traces": g.traces.len(),
            "total_anomalies": g.total_anomalies,
            "retained_anomalies": g.anomalies.len(),
            "anomalies_by_kind": g.anomaly_counts,
            "jsonl_path": g.jsonl_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
            "stage_percentiles": stage_summary,
            "anomalies": anoms_newest,
            "traces": traces_newest,
        })
    }

    pub fn export_bundle_json(&self, dash_status: Value, rust_status: Value, config: Value) -> Value {
        json!({
            "schema": "aiko.dev_telemetry.bundle.v1",
            "exported_at": now_unix_f64(),
            "config": config,
            "rust_status": rust_status,
            "dashboard_status": dash_status,
            "dev_telemetry": self.snapshot_json(MAX_TRACES),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_hub_returns_none_with_zero_recording() {
        let hub = DevTelemetryHub::new(0, false, None);
        assert!(!hub.is_enabled());
        let snap = EngineTelemetrySnapshot::default();
        let rec = hub.begin_trace(
            "req-1",
            "/v1/chat/completions",
            "Qwen4-35B-A3B",
            true,
            false,
            32,
            64,
            Instant::now(),
            15,
            40,
            0,
            &snap,
        );
        assert!(rec.is_none());
    }

    #[test]
    fn tail_token_loop_detector_catches_degenerate_cycles_and_ignores_normal_text() {
        // Normal varied sequence -> None
        let normal: Vec<u32> = (100..220).collect();
        assert_eq!(detect_tail_token_loop(&normal), None);

        // Single-token stutter 14x -> Some((1, 14))
        let mut stutter = vec![10, 20, 30, 40];
        stutter.extend(std::iter::repeat_n(777u32, 14));
        assert_eq!(detect_tail_token_loop(&stutter), Some((1, 14)));

        // 4-token phrase loop 7x -> Some((4, 7))
        let mut phrase_loop = vec![1, 2, 3, 4, 5];
        for _ in 0..7 {
            phrase_loop.extend_from_slice(&[42, 43, 44, 45]);
        }
        assert_eq!(detect_tail_token_loop(&phrase_loop), Some((4, 7)));
    }

    #[test]
    fn enabled_hub_records_waterfall_and_flags_empty_completion() {
        let hub = DevTelemetryHub::new(0, true, None);
        let snap = EngineTelemetrySnapshot::default();
        let rec = hub
            .begin_trace(
                "req-99",
                "/v1/chat/completions",
                "Qwen4-35B-A3B",
                true,
                false,
                48,
                64,
                Instant::now(),
                120,
                250,
                1,
                &snap,
            )
            .expect("recorder active when enabled");
        let warns = hub.finish_trace(&rec, 200, "stop", None, Some(0), Some(0), true, &snap);
        assert!(
            warns.iter().any(|w| w.contains("0 completion tokens")),
            "expected empty_completion anomaly, got {warns:?}"
        );
        let j = hub.snapshot_json(10);
        assert_eq!(j["total_captured"], 1);
        assert!(j["total_anomalies"].as_u64().unwrap_or(0) >= 1);
    }
}
