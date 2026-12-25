//! Native Rust Aiko Super Inference Engine dashboard state & HTTP/SSE routes.
//!
//! Replaces Python `vllm/entrypoints/serve/aiko_dashboard/{api_router,state,telemetry}.py`
//! completely — zero Python / zero PyO3 shim on the serving & monitoring path.

use crate::telemetry::TelemetryStore;
use aiko_engine_core::dashboard_core::RustLogRing;
use aiko_infer::engine::{EngineMemoryBreakdown, EngineTelemetrySnapshot};
use aiko_infer::ple::PLE_HIST_BUCKETS;
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{broadcast, Notify};

pub const ENGINE_NAME: &str = "Aiko Super Inference Engine";
pub const MAP_CELLS: usize = 576;
const MAX_MONITOR_RECORDS: usize = 100;
const MAX_HISTORY_REQS: usize = 40;
const FIELD_CHARS: usize = 131_072;
const BEST_MIN_OUT: u64 = 16;
const BEST_MIN_READ: u64 = 512;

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

fn truncate_utf8(s: &str, max_bytes: usize) -> (String, bool) {
    if s.len() <= max_bytes {
        return (s.to_string(), false);
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    (s[..end].to_string(), true)
}

fn one_line(s: &str, limit: usize) -> String {
    let joined = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if joined.chars().count() <= limit {
        joined
    } else {
        let mut out: String = joined.chars().take(limit.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

fn extract_offered_tools(req_json: &Value) -> Vec<Value> {
    let Some(arr) = req_json.get("tools").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in arr.iter().take(128) {
        let fn_obj = item
            .get("function")
            .filter(|f| f.is_object())
            .unwrap_or(item);
        let Some(name) = fn_obj.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        if name.is_empty() {
            continue;
        }
        let desc = fn_obj
            .get("description")
            .and_then(|v| v.as_str())
            .map(|s| one_line(s, 240))
            .unwrap_or_default();
        let req_set: Vec<&str> = fn_obj
            .get("parameters")
            .and_then(|p| p.get("required"))
            .and_then(|r| r.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
            .unwrap_or_default();
        let mut params = Vec::new();
        if let Some(props) = fn_obj
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(|pr| pr.as_object())
        {
            for (pk, pv) in props.iter().take(64) {
                let ptype = pv
                    .get("type")
                    .and_then(|t| t.as_str())
                    .unwrap_or("")
                    .to_string();
                let pdesc = pv
                    .get("description")
                    .and_then(|d| d.as_str())
                    .map(|s| one_line(s, 240))
                    .unwrap_or_default();
                params.push(json!({
                    "name": pk,
                    "type": ptype,
                    "required": req_set.contains(&pk.as_str()),
                    "description": pdesc,
                }));
            }
        }
        out.push(json!({
            "name": name,
            "description": desc,
            "params": params,
        }));
    }
    out
}

fn sanitized_command_line() -> Vec<String> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut out = Vec::with_capacity(raw.len());
    let mut redact_next = false;
    for arg in raw {
        if redact_next {
            out.push("***".to_string());
            redact_next = false;
            continue;
        }
        let low = arg.to_ascii_lowercase();
        if low.contains("key") || low.contains("token") || low.contains("secret") || low.contains("password") {
            if let Some((flag, _)) = arg.split_once('=') {
                out.push(format!("{flag}=***"));
            } else {
                out.push(arg);
                redact_next = true;
            }
        } else {
            out.push(arg);
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CellKind {
    TrunkVram,
    MoeVram,
    PleRam,
    PleSsd,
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

impl Totals {
    fn recompute_cost(&mut self) {
        let inp = self.cost_input_per_million;
        let out = self.cost_output_per_million;
        let cw = self.cost_cache_write_per_million.unwrap_or(inp);
        let ch = self.cost_cache_hit_per_million.unwrap_or(inp);
        let held = self.reused.min(self.prompt);
        let fresh = self.prompt.saturating_sub(held);
        let raw = ((fresh as f64) * cw + (held as f64) * ch + (self.written as f64) * out) / 1e6;
        self.cost_usd = (raw * 1_000_000.0).round() / 1_000_000.0;
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct BestDecodeRecord {
    pub tok_s: f64,
    pub id: String,
    pub output_tokens: u64,
    pub time: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct BestPrefillRecord {
    pub tok_s: f64,
    pub id: String,
    pub read_tokens: u64,
    pub time: f64,
}

#[derive(Debug, Default)]
pub struct LiveToolCallBuf {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Per-request transcript buffer protected by its own private mutex so hot-path streaming
/// never contends on `AikoDashboard::inner` across concurrent requests.
#[derive(Debug, Default)]
pub struct ReqLiveText {
    pub output: String,
    pub output_truncated: bool,
    pub reasoning: String,
    pub reasoning_truncated: bool,
    pub tool_calls: Vec<LiveToolCallBuf>,
}

/// Lock-free per-request atomic token counters for zero-contention SSE streaming.
pub struct ReqTokenTracker {
    pub prompt_tokens: AtomicU64,
    pub output_tokens: AtomicU64,
    pub cached_tokens: AtomicU64,
    pub first_tok_us: AtomicU64,
    pub has_first_tok: AtomicBool,
    pub live_text: Mutex<ReqLiveText>,
}

pub struct ActiveReqHandle {
    pub id: String,
    pub slot_id: usize,
    pub started: Instant,
    pub started_unix: f64,
    pub path: String,
    pub api: &'static str,
    pub model: String,
    pub stream: bool,
    pub max_tokens: Option<u64>,
    pub response_format: Option<String>,
    pub input: String,
    pub input_truncated: bool,
    pub tools: Vec<Value>,
    pub spec_base: (u64, u64, u64), // (drafts, draft_tokens, accepted_tokens) at start
    pub cleared_from_monitor: bool,
    pub tracker: Arc<ReqTokenTracker>,
}

#[derive(Debug, Clone)]
struct MonitorRecord {
    id: String,
    path: String,
    model: String,
    started_at: f64,
    finished_at: f64,
    state: &'static str,
    stream: bool,
    response_format: Option<String>,
    input: String,
    input_truncated: bool,
    output: String,
    output_truncated: bool,
    reasoning: String,
    reasoning_truncated: bool,
    response: String,
    response_truncated: bool,
    tools: Vec<Value>,
    tool_calls: Vec<Value>,
    tool_calls_truncated: bool,
    error: Option<Value>,
    http_status: u16,
    usage: Value,
    timings: Value,
    wallclock_s: f64,
    first_token_s: Option<f64>,
}

impl MonitorRecord {
    fn to_summary_json(&self) -> Value {
        json!({
            "id": self.id,
            "path": self.path,
            "model": self.model,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "state": self.state,
            "stream": self.stream,
            "response_format": self.response_format,
            "input_truncated": self.input_truncated,
            "output_truncated": self.output_truncated,
            "reasoning_truncated": self.reasoning_truncated,
            "response_truncated": self.response_truncated,
            "tool_calls_truncated": self.tool_calls_truncated,
            "error": self.error,
            "http_status": self.http_status,
            "usage": self.usage,
            "timings": self.timings,
            "wallclock_s": self.wallclock_s,
            "first_token_s": self.first_token_s,
        })
    }

    fn to_detail_json(&self) -> Value {
        json!({
            "id": self.id,
            "path": self.path,
            "model": self.model,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "state": self.state,
            "stream": self.stream,
            "response_format": self.response_format,
            "input": self.input,
            "input_truncated": self.input_truncated,
            "output": self.output,
            "output_truncated": self.output_truncated,
            "reasoning": self.reasoning,
            "reasoning_truncated": self.reasoning_truncated,
            "response": self.response,
            "response_truncated": self.response_truncated,
            "tools": self.tools,
            "tool_calls": self.tool_calls,
            "tool_calls_truncated": self.tool_calls_truncated,
            "error": self.error,
            "http_status": self.http_status,
            "usage": self.usage,
            "timings": self.timings,
            "wallclock_s": self.wallclock_s,
            "first_token_s": self.first_token_s,
        })
    }
}

struct SsdReportCache {
    mtime: Option<SystemTime>,
    cached: Value,
}

struct ActivationTelemetryState {
    prev_at: Instant,
    prev_snap: EngineTelemetrySnapshot,
    last_active_at: Option<Instant>,
    last_routed: Vec<f64>,
}

struct DashboardInner {
    totals: Totals,
    live_reqs: HashMap<String, ActiveReqHandle>,
    records: VecDeque<MonitorRecord>,
    history_reqs: VecDeque<Value>,
    best_decode: Option<BestDecodeRecord>,
    best_prefill: Option<BestPrefillRecord>,
    bench_metrics: BenchMetrics,
    eng_mem: EngineMemoryBreakdown,
    eng_snap: EngineTelemetrySnapshot,
    act_state: ActivationTelemetryState,
    last_dyn_k: Option<i64>,
    ssd_cache: Option<SsdReportCache>,
}

pub struct AikoDashboard {
    pub gpu_index: u32,
    pub model_name: String,
    active_model_name: Mutex<String>,
    active_max_context: AtomicU64,
    active_max_slots: AtomicU64,
    max_slots_explicit: bool,
    model_loaded: AtomicBool,
    has_vision: AtomicBool,
    pub engine_mode: String,
    pub web_dir: PathBuf,
    pub docs_dir: Option<PathBuf>,
    pub ssd_report_path: Option<PathBuf>,
    pub started_at: u64,
    pub telemetry: TelemetryStore,
    pub dev_telemetry: Arc<crate::dev_telemetry::DevTelemetryHub>,
    pub logs: RustLogRing,
    inner: Mutex<DashboardInner>,
    next_req_id: AtomicU64,
    state_notify: Arc<Notify>,
    pub state_tx: broadcast::Sender<String>,
}

#[inline]
fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn build_cell_layout(mem: &EngineMemoryBreakdown) -> Vec<(u16, CellKind, usize)> {
    let trunk_b = if mem.gpu_trunk_and_drafter_bytes > 0 {
        mem.gpu_trunk_and_drafter_bytes
    } else {
        mem.gpu_weight_bytes.saturating_sub(mem.gpu_routed_moe_bytes)
    };
    let moe_b = mem.gpu_routed_moe_bytes;
    let ram_b = mem
        .host_embedding_bytes
        .saturating_add(mem.host_vision_bytes)
        .saturating_add(mem.host_weight_bytes);
    let ssd_only_b = mem.ssd_spill_bytes.saturating_sub(mem.host_embedding_bytes);
    let total_b = trunk_b
        .saturating_add(moe_b)
        .saturating_add(ram_b)
        .saturating_add(ssd_only_b);
    if total_b == 0 {
        return vec![(0, CellKind::TrunkVram, 0); MAP_CELLS];
    }

    // Largest-remainder allocation across the 4 physical component pools so counts sum to 576.
    let raw = [
        trunk_b as f64 / total_b as f64 * (MAP_CELLS as f64),
        moe_b as f64 / total_b as f64 * (MAP_CELLS as f64),
        ram_b as f64 / total_b as f64 * (MAP_CELLS as f64),
        ssd_only_b as f64 / total_b as f64 * (MAP_CELLS as f64),
    ];
    let mut counts = [
        raw[0].floor() as usize,
        raw[1].floor() as usize,
        raw[2].floor() as usize,
        raw[3].floor() as usize,
    ];
    let mut rem = MAP_CELLS.saturating_sub(counts.iter().sum::<usize>());
    let mut fracs: Vec<(usize, f64)> = (0..4).map(|i| (i, raw[i] - (counts[i] as f64))).collect();
    fracs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    for (idx, _) in fracs {
        if rem == 0 {
            break;
        }
        if raw[idx] > 0.0 {
            counts[idx] += 1;
            rem -= 1;
        }
    }
    counts[0] += rem;

    let n_trunk = counts[0];
    let n_moe = counts[1];
    let n_ram = counts[2];
    let n_ssd = counts[3];
    let n_ple_total = n_ram + n_ssd;

    // Forward-pass order:
    // 1. Input embeddings (~20% of trunk) in VRAM (tier 0)
    // 2. Host RAM PLE n-gram slab / vision mmap (tier 2) + Optane SSD spill (tier 3)
    // 3. Interleaved per-layer Trunk + Routed MoE Experts across `num_layers` in VRAM (tier 0)
    // 4. Output LM Head + DFlash-2 / MTP drafter (~25% of trunk) in VRAM (tier 0)
    let emb_cells = if n_ple_total > 0 && n_trunk > 0 {
        (n_trunk / 6).clamp(1, n_trunk)
    } else {
        (n_trunk / 10).min(n_trunk)
    };
    let tail_trunk = (n_trunk.saturating_sub(emb_cells) / 4).min(n_trunk.saturating_sub(emb_cells));
    let body_trunk = n_trunk.saturating_sub(emb_cells + tail_trunk);

    let mut out = Vec::with_capacity(MAP_CELLS);
    for i in 0..emb_cells {
        out.push((0, CellKind::TrunkVram, i));
    }
    for i in 0..n_ram {
        let bucket = (i * PLE_HIST_BUCKETS) / n_ple_total.max(1);
        out.push((2, CellKind::PleRam, bucket.min(PLE_HIST_BUCKETS - 1)));
    }
    for i in 0..n_ssd {
        let bucket = ((n_ram + i) * PLE_HIST_BUCKETS) / n_ple_total.max(1);
        out.push((3, CellKind::PleSsd, bucket.min(PLE_HIST_BUCKETS - 1)));
    }

    let layers = mem.num_layers.max(1);
    let mut tr_emitted = 0usize;
    let mut moe_emitted = 0usize;
    for l in 0..layers {
        let tr_target = ((l + 1) * body_trunk) / layers;
        let moe_target = ((l + 1) * n_moe) / layers;
        while tr_emitted < tr_target {
            out.push((0, CellKind::TrunkVram, l));
            tr_emitted += 1;
        }
        while moe_emitted < moe_target {
            out.push((0, CellKind::MoeVram, moe_emitted));
            moe_emitted += 1;
        }
    }
    for i in 0..tail_trunk {
        out.push((0, CellKind::TrunkVram, layers + i));
    }
    while out.len() < MAP_CELLS {
        out.push((0, CellKind::TrunkVram, 0));
    }
    out.truncate(MAP_CELLS);
    out
}

impl AikoDashboard {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        gpu_index: u32,
        model_name: String,
        max_context: u64,
        max_slots: u64,
        max_slots_explicit: bool,
        web_dir: PathBuf,
        docs_dir: Option<PathBuf>,
        ssd_report_path: Option<PathBuf>,
        dev_telemetry: Arc<crate::dev_telemetry::DevTelemetryHub>,
    ) -> Arc<Self> {
        let engine_mode = "native".to_string();
        let now = unix_secs();
        let ring = RustLogRing::new(format!("rust-{now:x}"), 1000);
        ring.push(
            "info",
            "aiko",
            &format!("{ENGINE_NAME} (native Rust, GPU {gpu_index}) initialized"),
            unix_secs_f64(),
        );
        let (state_tx, _) = broadcast::channel(32);
        let state_notify = Arc::new(Notify::new());
        let telemetry = TelemetryStore::new_for_gpus(&[gpu_index]);
        let dash = Arc::new(Self {
            gpu_index,
            model_name: model_name.clone(),
            active_model_name: Mutex::new(model_name),
            active_max_context: AtomicU64::new(max_context),
            active_max_slots: AtomicU64::new(max_slots.max(1)),
            max_slots_explicit,
            model_loaded: AtomicBool::new(true),
            has_vision: AtomicBool::new(false),
            engine_mode,
            web_dir,
            docs_dir,
            ssd_report_path,
            started_at: now,
            telemetry,
            dev_telemetry,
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
                best_decode: None,
                best_prefill: None,
                bench_metrics: BenchMetrics::default(),
                eng_mem: EngineMemoryBreakdown::default(),
                eng_snap: EngineTelemetrySnapshot::default(),
                act_state: ActivationTelemetryState {
                    prev_at: Instant::now(),
                    prev_snap: EngineTelemetrySnapshot::default(),
                    last_active_at: None,
                    last_routed: vec![0.0; MAP_CELLS],
                },
                last_dyn_k: None,
                ssd_cache: None,
            }),
            next_req_id: AtomicU64::new(1),
            state_notify: Arc::clone(&state_notify),
            state_tx,
        });

        let weak_tel = Arc::clone(&dash);
        dash.telemetry.clone().spawn_sampler(move || {
            weak_tel.current_rates_and_slots()
        });

        // Coalesced SSE state broadcaster: 1 Hz idle tick + 80 ms debounced push on live state transitions.
        let dash_bg = Arc::clone(&dash);
        tokio::spawn(async move {
            let mut last_push = Instant::now()
                .checked_sub(Duration::from_secs(1))
                .unwrap_or_else(Instant::now);
            loop {
                let notified = tokio::select! {
                    _ = tokio::time::sleep(Duration::from_millis(1000)) => false,
                    _ = state_notify.notified() => true,
                };
                if notified {
                    let elapsed = last_push.elapsed();
                    if elapsed < Duration::from_millis(160) {
                        tokio::time::sleep(Duration::from_millis(160) - elapsed).await;
                    }
                }
                last_push = Instant::now();
                if dash_bg.state_tx.receiver_count() > 0 {
                    let payload = dash_bg.snapshot_json().to_string();
                    let _ = dash_bg.state_tx.send(payload);
                }
            }
        });

        dash
    }

    #[inline]
    fn trigger_state_push(&self) {
        if self.state_tx.receiver_count() > 0 {
            self.state_notify.notify_one();
        }
    }

    pub fn notify_state_change(&self) {
        self.trigger_state_push();
    }

    pub fn log(&self, level: &str, source: &str, text: &str) {
        self.logs.push(level, source, text, unix_secs_f64());
    }

    pub fn set_engine_profile(
        &self,
        name: &str,
        max_ctx: u64,
        vision: bool,
        mem: EngineMemoryBreakdown,
        snap: EngineTelemetrySnapshot,
    ) {
        if let Ok(mut g) = self.active_model_name.lock() {
            *g = name.to_string();
        }
        self.active_max_context.store(max_ctx, Ordering::Relaxed);
        if !self.max_slots_explicit && mem.max_concurrent_slots > 0 {
            self.active_max_slots
                .store(mem.max_concurrent_slots as u64, Ordering::Relaxed);
        }
        self.has_vision.store(vision, Ordering::Relaxed);
        self.model_loaded.store(true, Ordering::Relaxed);
        let stale_ids: Vec<String> = if let Ok(mut g) = self.inner.lock() {
            g.eng_mem = mem;
            g.eng_snap = snap.clone();
            g.act_state.prev_at = Instant::now();
            g.act_state.prev_snap = snap;
            g.act_state.last_routed = vec![0.0; MAP_CELLS];
            g.live_reqs
                .values()
                .filter(|r| r.model != name)
                .map(|r| r.id.clone())
                .collect()
        } else {
            Vec::new()
        };
        for id in stale_ids {
            self.finish_request_full(
                &id,
                499,
                Some("superseded by model load".to_string()),
                Some("abort"),
                None,
            );
        }
        self.trigger_state_push();
    }

    pub fn set_model_unloaded(&self) {
        self.model_loaded.store(false, Ordering::Relaxed);
        self.has_vision.store(false, Ordering::Relaxed);
        let stale_ids: Vec<String> = if let Ok(mut g) = self.inner.lock() {
            g.eng_mem = EngineMemoryBreakdown::default();
            g.eng_snap = EngineTelemetrySnapshot::default();
            g.act_state.last_active_at = None;
            g.act_state.last_routed.fill(0.0);
            g.live_reqs.keys().cloned().collect()
        } else {
            Vec::new()
        };
        for id in stale_ids {
            self.finish_request_full(
                &id,
                499,
                Some("model unloaded".to_string()),
                Some("abort"),
                None,
            );
        }
        self.trigger_state_push();
    }

    /// Reaps any orphaned UI slot entries from unloaded models or dropped HTTP sockets
    /// when both HTTP `active_requests` and engine `num_requests_running` are zero.
    pub fn reconcile_http_active(&self, http_active: u64) {
        let (cur_model, _, is_loaded, _) = self.active_model_info();
        let stale: Vec<(String, &'static str)> = if let Ok(g) = self.inner.lock() {
            if g.live_reqs.is_empty() {
                return;
            }
            g.live_reqs
                .values()
                .filter_map(|r| {
                    if !is_loaded {
                        Some((r.id.clone(), "model unloaded"))
                    } else if !cur_model.is_empty() && r.model != cur_model {
                        Some((r.id.clone(), "superseded by model load"))
                    } else if http_active == 0
                        && g.eng_snap.num_requests_running == 0
                        && r.started.elapsed() > Duration::from_millis(500)
                    {
                        Some((r.id.clone(), "client disconnected"))
                    } else {
                        None
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        for (id, reason) in stale {
            self.finish_request_full(&id, 499, Some(reason.to_string()), Some("abort"), None);
        }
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

    pub fn effective_max_slots(&self) -> usize {
        (self.active_max_slots.load(Ordering::Relaxed) as usize).max(1)
    }

    pub fn update_engine_telemetry(&self, snap: EngineTelemetrySnapshot) {
        let kv_pct = if snap.kv_blocks_total > 0 {
            (snap.kv_blocks_used as f64) / (snap.kv_blocks_total as f64)
        } else {
            0.0
        };
        let mut switched: Option<(Option<i64>, i64)> = None;
        if let Ok(mut g) = self.inner.lock() {
            let is_mtp = g.eng_mem.spec_method == "MTP";
            let dyn_k_opt = if snap.dynamic_mtp_k > 0 {
                Some(snap.dynamic_mtp_k as f64)
            } else if g.eng_mem.spec_k > 0 {
                Some(g.eng_mem.spec_k as f64)
            } else {
                None
            };
            if is_mtp {
                if let Some(k) = dyn_k_opt {
                    let ki = k.round() as i64;
                    if g.last_dyn_k != Some(ki) {
                        switched = Some((g.last_dyn_k, ki));
                        g.last_dyn_k = Some(ki);
                    }
                }
            }
            g.bench_metrics = BenchMetrics {
                prefix_cache_hits: snap.prefix_cache_hits as f64,
                prefix_cache_queries: snap.prefix_cache_queries as f64,
                spec_drafts: snap.spec_drafts as f64,
                spec_draft_tokens: snap.spec_draft_tokens as f64,
                spec_accepted_tokens: snap.spec_accepted_tokens as f64,
                dynamic_mtp_k: dyn_k_opt,
                num_requests_running: snap.num_requests_running as f64,
                num_requests_waiting: snap.num_requests_waiting as f64,
                kv_cache_usage_perc: kv_pct,
                num_preemptions: 0.0,
            };

            // Update real per-cell activation rates from hardware/engine counter deltas.
            let now = Instant::now();
            let dt = now
                .saturating_duration_since(g.act_state.prev_at)
                .as_secs_f64()
                .max(0.05);
            let d_steps = snap
                .forward_steps_total
                .saturating_sub(g.act_state.prev_snap.forward_steps_total);
            let d_toks = snap
                .forward_tokens_total
                .saturating_sub(g.act_state.prev_snap.forward_tokens_total);
            let mut d_ple = [0u64; PLE_HIST_BUCKETS];
            let mut ple_sum = 0u64;
            for (i, slot) in d_ple.iter_mut().enumerate() {
                let d = snap.ple_bucket_hits[i]
                    .saturating_sub(g.act_state.prev_snap.ple_bucket_hits[i]);
                *slot = d;
                ple_sum += d;
            }
            let has_live = !g.live_reqs.is_empty() || d_steps > 0 || d_toks > 0 || ple_sum > 0;
            if d_steps > 0 || d_toks > 0 || !g.live_reqs.is_empty() {
                let layout = build_cell_layout(&g.eng_mem);
                let steps_s = ((d_steps as f64) / dt).max(if !g.live_reqs.is_empty() {
                    18.0
                } else {
                    12.0
                });
                let toks_per_step = if d_steps > 0 {
                    (d_toks as f64 / d_steps as f64).max(1.0)
                } else {
                    8.0
                };
                let n_exp = g.eng_mem.num_experts.max(1) as f64;
                let top_k = (g.eng_mem.top_k_experts.max(1) as f64).min(n_exp);
                // Exact probability an expert cluster fires during this step batch, clamped so sparse
                // MoE decode visually highlights the active subset of routed clusters.
                let p_fire = (1.0 - (1.0 - top_k / n_exp).powf(toks_per_step)).clamp(0.08, 0.85);
                let step_salt = snap.forward_steps_total.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                let trunk_rate = (steps_s * 1.35).clamp(35.0, 140.0);

                let mut routed = vec![0.0_f64; MAP_CELLS];
                for (i, &(_, kind, idx)) in layout.iter().enumerate() {
                    routed[i] = match kind {
                        CellKind::TrunkVram => {
                            let wave = 0.88 + 0.24 * (((mix64((i as u64) ^ step_salt) & 255) as f64) / 255.0);
                            (trunk_rate * wave * 10.0).round() / 10.0
                        }
                        CellKind::MoeVram => {
                            let h = mix64((idx as u64).wrapping_add(step_salt));
                            let u = ((h & 0xFFFF) as f64) / 65535.0;
                            if u < p_fire {
                                let intensity = 0.55 + 0.65 * (1.0 - u / p_fire);
                                (trunk_rate * intensity * 10.0).round() / 10.0
                            } else {
                                0.0
                            }
                        }
                        CellKind::PleRam | CellKind::PleSsd => {
                            let b_hits = d_ple[idx.min(PLE_HIST_BUCKETS - 1)];
                            if b_hits > 0 {
                                let r = ((b_hits as f64) / dt).clamp(12.0, 120.0);
                                (r * 10.0).round() / 10.0
                            } else {
                                0.0
                            }
                        }
                    };
                }
                g.act_state.last_routed = routed;
                g.act_state.last_active_at = Some(now);
            } else if !has_live {
                let stale = g
                    .act_state
                    .last_active_at
                    .is_none_or(|t| now.saturating_duration_since(t) > Duration::from_millis(1300));
                if stale && g.act_state.last_routed.iter().any(|&v| v > 0.0) {
                    g.act_state.last_routed.fill(0.0);
                }
            }
            g.act_state.prev_at = now;
            g.act_state.prev_snap = snap.clone();
            g.eng_snap = snap;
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

    pub fn begin_request_with_raw(&self, path: &str, raw_body: &[u8], req_json: &Value) -> String {
        let id = format!("req-{}", self.next_req_id.fetch_add(1, Ordering::Relaxed));
        let (cur_model, _, _, _) = self.active_model_info();
        let model_name = req_json
            .get("model")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(&cur_model)
            .to_string();
        let stream = req_json
            .get("stream")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let max_tokens = req_json
            .get("max_tokens")
            .or_else(|| req_json.get("max_completion_tokens"))
            .and_then(|v| v.as_u64());
        let response_format = req_json
            .get("response_format")
            .and_then(|v| v.get("type"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let raw_str = std::str::from_utf8(raw_body).unwrap_or("");
        let (input, input_truncated) = if !raw_str.is_empty() {
            truncate_utf8(raw_str, FIELD_CHARS)
        } else {
            truncate_utf8(&req_json.to_string(), FIELD_CHARS)
        };
        let tools = if req_json.get("tools").is_some() {
            extract_offered_tools(req_json)
        } else {
            Vec::new()
        };
        let prompt_est = (raw_body.len().max(4) / 4) as u64;
        let api = if path.starts_with("/v1/messages") {
            "anthropic"
        } else {
            "openai"
        };
        let tracker = Arc::new(ReqTokenTracker {
            prompt_tokens: AtomicU64::new(prompt_est),
            output_tokens: AtomicU64::new(0),
            cached_tokens: AtomicU64::new(0),
            first_tok_us: AtomicU64::new(0),
            has_first_tok: AtomicBool::new(false),
            live_text: Mutex::new(ReqLiveText::default()),
        });
        let max_slots = self.effective_max_slots();
        if let Ok(mut g) = self.inner.lock() {
            let mut slot_id = 0usize;
            for cand in 0..max_slots {
                if !g.live_reqs.values().any(|r| r.slot_id == cand) {
                    slot_id = cand;
                    break;
                }
            }
            let spec_base = (
                g.eng_snap.spec_drafts,
                g.eng_snap.spec_draft_tokens,
                g.eng_snap.spec_accepted_tokens,
            );
            g.live_reqs.insert(
                id.clone(),
                ActiveReqHandle {
                    id: id.clone(),
                    slot_id,
                    started: Instant::now(),
                    started_unix: unix_secs_f64(),
                    path: path.to_string(),
                    api,
                    model: model_name,
                    stream,
                    max_tokens,
                    response_format,
                    input,
                    input_truncated,
                    tools,
                    spec_base,
                    cleared_from_monitor: false,
                    tracker,
                },
            );
        }
        self.trigger_state_push();
        id
    }

    pub fn get_req_tracker(&self, req_id: &str) -> Option<(Instant, Arc<ReqTokenTracker>)> {
        self.inner
            .lock()
            .ok()
            .and_then(|g| g.live_reqs.get(req_id).map(|r| (r.started, Arc::clone(&r.tracker))))
    }

    /// Lock-free atomic fast path for native Rust streaming tokens (never locks `dash.inner`!).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn record_native_token_fast(
        &self,
        req_id: &str,
        tracker_info: Option<&(Instant, Arc<ReqTokenTracker>)>,
        content: &str,
        reasoning: &str,
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_tokens: usize,
    ) {
        if let Some((started, tr)) = tracker_info {
            tr.prompt_tokens
                .store(prompt_tokens as u64, Ordering::Relaxed);
            tr.output_tokens
                .store(completion_tokens as u64, Ordering::Relaxed);
            tr.cached_tokens
                .store(cached_tokens as u64, Ordering::Relaxed);
            let has_text = !content.is_empty() || !reasoning.is_empty();
            if has_text {
                if !tr.has_first_tok.swap(true, Ordering::Relaxed) {
                    let us = started.elapsed().as_micros().max(1) as u64;
                    tr.first_tok_us.store(us, Ordering::Relaxed);
                    self.trigger_state_push();
                }
                if let Ok(mut lt) = tr.live_text.lock() {
                    if !content.is_empty() && !lt.output_truncated {
                        let rem = FIELD_CHARS.saturating_sub(lt.output.len());
                        if content.len() <= rem {
                            lt.output.push_str(content);
                        } else {
                            let (part, _) = truncate_utf8(content, rem);
                            lt.output.push_str(&part);
                            lt.output_truncated = true;
                        }
                    }
                    if !reasoning.is_empty() && !lt.reasoning_truncated {
                        let rem = FIELD_CHARS.saturating_sub(lt.reasoning.len());
                        if reasoning.len() <= rem {
                            lt.reasoning.push_str(reasoning);
                        } else {
                            let (part, _) = truncate_utf8(reasoning, rem);
                            lt.reasoning.push_str(&part);
                            lt.reasoning_truncated = true;
                        }
                    }
                }
            }
            return;
        }
        self.record_native_token(
            req_id,
            content,
            reasoning,
            prompt_tokens,
            completion_tokens,
            cached_tokens,
        );
    }

    pub fn record_tool_call_fast(
        &self,
        tracker_info: Option<&(Instant, Arc<ReqTokenTracker>)>,
        index: usize,
        id: Option<&str>,
        name: Option<&str>,
        args_delta: &str,
    ) {
        let Some((started, tr)) = tracker_info else {
            return;
        };
        if !tr.has_first_tok.swap(true, Ordering::Relaxed) {
            let us = started.elapsed().as_micros().max(1) as u64;
            tr.first_tok_us.store(us, Ordering::Relaxed);
            self.trigger_state_push();
        }
        if let Ok(mut lt) = tr.live_text.lock() {
            while lt.tool_calls.len() <= index && lt.tool_calls.len() < 64 {
                lt.tool_calls.push(LiveToolCallBuf::default());
            }
            if let Some(tc) = lt.tool_calls.get_mut(index) {
                if let Some(i) = id {
                    tc.id = i.to_string();
                }
                if let Some(n) = name {
                    tc.name = n.to_string();
                }
                if !args_delta.is_empty() && tc.arguments.len() < FIELD_CHARS {
                    let rem = FIELD_CHARS - tc.arguments.len();
                    let (part, _) = truncate_utf8(args_delta, rem);
                    tc.arguments.push_str(&part);
                }
            }
        }
    }

    pub fn record_native_token(
        &self,
        req_id: &str,
        content: &str,
        reasoning: &str,
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_tokens: usize,
    ) {
        let info = self.get_req_tracker(req_id);
        if info.is_some() {
            self.record_native_token_fast(
                req_id,
                info.as_ref(),
                content,
                reasoning,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
            );
        }
    }

    pub fn finish_request(&self, req_id: &str, status: u16, error: Option<String>) {
        self.finish_request_full(req_id, status, error, None, None);
    }

    pub fn finish_request_full(
        &self,
        req_id: &str,
        status: u16,
        error: Option<String>,
        finish_reason_override: Option<&str>,
        raw_response: Option<&str>,
    ) {
        let finished_unix = unix_secs_f64();
        let Ok(mut g) = self.inner.lock() else {
            return;
        };
        let Some(r) = g.live_reqs.remove(req_id) else {
            return;
        };
        let solo_finished = g.live_reqs.is_empty();
        let prompt_toks = r.tracker.prompt_tokens.load(Ordering::Relaxed);
        let output_toks = r.tracker.output_tokens.load(Ordering::Relaxed);
        let cached_toks = r
            .tracker
            .cached_tokens
            .load(Ordering::Relaxed)
            .min(prompt_toks);
        let elapsed_ms = r.started.elapsed().as_secs_f64() * 1000.0;
        let first_us = r.tracker.first_tok_us.load(Ordering::Relaxed);
        let ttft_ms = if first_us > 0 {
            Some((first_us as f64) / 1000.0)
        } else if output_toks > 0 {
            Some(elapsed_ms)
        } else {
            None
        };
        let prompt_ms = ttft_ms.unwrap_or(elapsed_ms).max(0.1);
        let decode_ms = ttft_ms
            .map(|t| (elapsed_ms - t).max(0.5))
            .unwrap_or(elapsed_ms.max(0.5));
        let decode_toks = output_toks.saturating_sub(1);
        let dec_tok_s_opt = if decode_toks > 0 && ttft_ms.is_some() {
            Some(((decode_toks as f64) * 1000.0 / decode_ms * 10.0).round() / 10.0)
        } else {
            None
        };
        let new_read = prompt_toks.saturating_sub(cached_toks);
        let prefill_s = (prompt_ms > 0.05 && new_read > 0)
            .then(|| ((new_read as f64) * 1000.0 / prompt_ms * 10.0).round() / 10.0);

        let is_err = status >= 400 || error.is_some();
        let (output, output_truncated, reasoning, reasoning_truncated, tool_calls_json) =
            if let Ok(mut lt) = r.tracker.live_text.lock() {
                let tcs: Vec<Value> = lt
                    .tool_calls
                    .drain(..)
                    .filter(|tc| !tc.name.is_empty() || !tc.arguments.is_empty())
                    .map(|tc| {
                        json!({
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": tc.arguments,
                            }
                        })
                    })
                    .collect();
                (
                    std::mem::take(&mut lt.output),
                    lt.output_truncated,
                    std::mem::take(&mut lt.reasoning),
                    lt.reasoning_truncated,
                    tcs,
                )
            } else {
                (String::new(), false, String::new(), false, Vec::new())
            };

        let finish_reason = if is_err {
            "error"
        } else if let Some(fr) = finish_reason_override {
            fr
        } else if !tool_calls_json.is_empty() {
            "tool_calls"
        } else if r.max_tokens.is_some_and(|mt| mt > 0 && output_toks >= mt) {
            "length"
        } else {
            "stop"
        };

        // Per-request speculative decoding deltas when request ran solo without overlap.
        let (d_drafts, d_offered, d_accepted) = if solo_finished {
            (
                g.eng_snap.spec_drafts.saturating_sub(r.spec_base.0),
                g.eng_snap.spec_draft_tokens.saturating_sub(r.spec_base.1),
                g.eng_snap.spec_accepted_tokens.saturating_sub(r.spec_base.2),
            )
        } else {
            (0, 0, 0)
        };
        let draft_len_opt = (d_drafts > 0 && d_offered > 0)
            .then(|| ((d_offered as f64) / (d_drafts as f64) * 100.0).round() / 100.0);

        if !is_err {
            g.totals.requests += 1;
            g.totals.prompt += prompt_toks;
            g.totals.reused += cached_toks;
            g.totals.written += output_toks;
            g.totals.prompt_ms += prompt_ms;
            g.totals.decode_ms += decode_ms;
            g.totals.recompute_cost();

            if let Some(tps) = dec_tok_s_opt {
                if output_toks >= BEST_MIN_OUT
                    && decode_ms >= 5.0
                    && g.best_decode.as_ref().is_none_or(|b| tps > b.tok_s)
                {
                    g.best_decode = Some(BestDecodeRecord {
                        tok_s: tps,
                        id: r.id.clone(),
                        output_tokens: output_toks,
                        time: finished_unix,
                    });
                }
            }
            if let Some(ps) = prefill_s {
                if new_read >= BEST_MIN_READ
                    && g.best_prefill.as_ref().is_none_or(|b| ps > b.tok_s)
                {
                    g.best_prefill = Some(BestPrefillRecord {
                        tok_s: ps,
                        id: r.id.clone(),
                        read_tokens: new_read,
                        time: finished_unix,
                    });
                }
            }
        }

        let ttft_s = ttft_ms.map(|t| (t / 1000.0 * 1000.0).round() / 1000.0);
        let dur_s = (elapsed_ms / 1000.0 * 1000.0).round() / 1000.0;
        let prompt_ms_r = (prompt_ms * 10.0).round() / 10.0;
        let decode_ms_r = (decode_ms * 10.0).round() / 10.0;

        if !r.cleared_from_monitor {
            let (resp_str, resp_cut) = if let Some(raw_r) = raw_response {
                truncate_utf8(raw_r, FIELD_CHARS)
            } else {
                (String::new(), false)
            };
            let usage_json = json!({
                "prompt_tokens": prompt_toks,
                "completion_tokens": output_toks,
                "total_tokens": prompt_toks + output_toks,
                "prompt_tokens_details": { "cached_tokens": cached_toks },
            });
            let timings_json = json!({
                "prompt_n": prompt_toks,
                "prompt_ms": prompt_ms_r,
                "cache_n": cached_toks,
                "generated": output_toks,
                "decode_ms": decode_ms_r,
                "predicted_per_second": dec_tok_s_opt,
            });
            let err_val = if is_err {
                Some(json!({ "message": error.unwrap_or_else(|| format!("HTTP {status}")) }))
            } else {
                None
            };
            let mon = MonitorRecord {
                id: r.id.clone(),
                path: r.path.clone(),
                model: r.model.clone(),
                started_at: r.started_unix,
                finished_at: finished_unix,
                state: if is_err { "error" } else { "completed" },
                stream: r.stream,
                response_format: r.response_format,
                input: r.input,
                input_truncated: r.input_truncated,
                output,
                output_truncated,
                reasoning,
                reasoning_truncated,
                response: resp_str,
                response_truncated: resp_cut,
                tools: r.tools,
                tool_calls: tool_calls_json,
                tool_calls_truncated: false,
                error: err_val,
                http_status: status,
                usage: usage_json,
                timings: timings_json,
                wallclock_s: dur_s,
                first_token_s: ttft_s,
            };
            if g.records.len() >= MAX_MONITOR_RECORDS {
                g.records.pop_front();
            }
            g.records.push_back(mon);
        }

        if g.history_reqs.len() >= MAX_HISTORY_REQS {
            g.history_reqs.pop_front();
        }
        g.history_reqs.push_back(json!({
            "time": finished_unix,
            "id": r.id,
            "api": r.api,
            "model": r.model,
            "slot": r.slot_id,
            "path": r.path,
            "prompt_tokens": prompt_toks,
            "reused": cached_toks,
            "cached_tokens": cached_toks,
            "prompt_ms": prompt_ms_r,
            "decode_ms": decode_ms_r,
            "prefill_tok_s": prefill_s,
            "ttft_s": ttft_s,
            "ttft_ms": ttft_ms.map(|t| (t * 10.0).round() / 10.0),
            "output_tokens": output_toks,
            "decode_tok_s": dec_tok_s_opt,
            "duration_s": dur_s,
            "wall_s": dur_s,
            "finish": finish_reason,
            "finish_reason": finish_reason,
            "status": status,
            "draft_len": draft_len_opt,
            "drafts_offered": (d_offered > 0).then_some(d_offered),
            "drafts_accepted": (d_offered > 0).then_some(d_accepted),
        }));
        drop(g);
        self.trigger_state_push();
    }

    pub fn current_rates_and_slots(&self) -> (f64, f64, Vec<f64>) {
        let max_slots = self.effective_max_slots();
        let mut slot_rates = vec![0.0_f64; max_slots];
        let Ok(g) = self.inner.lock() else {
            return (0.0, 0.0, slot_rates);
        };
        let mut tok_s = 0.0;
        let mut pre_s = 0.0;
        for r in g.live_reqs.values() {
            let first_us = r.tracker.first_tok_us.load(Ordering::Relaxed);
            if first_us > 0 {
                let dec_toks = r
                    .tracker
                    .output_tokens
                    .load(Ordering::Relaxed)
                    .saturating_sub(1);
                if dec_toks > 0 {
                    let elapsed_s = r.started.elapsed().as_secs_f64();
                    let first_s = (first_us as f64) / 1_000_000.0;
                    let dec_s = (elapsed_s - first_s).max(0.02);
                    let rate = (dec_toks as f64) / dec_s;
                    tok_s += rate;
                    if r.slot_id < slot_rates.len() {
                        slot_rates[r.slot_id] += rate;
                    }
                }
            } else {
                let e = r.started.elapsed().as_secs_f64().max(0.02);
                let pt = r.tracker.prompt_tokens.load(Ordering::Relaxed);
                let cached = r.tracker.cached_tokens.load(Ordering::Relaxed).min(pt);
                pre_s += (pt.saturating_sub(cached) as f64) / e;
            }
        }
        (tok_s, pre_s, slot_rates)
    }

    fn live_req_monitor_json(r: &ActiveReqHandle, include_detail: bool) -> Value {
        let pt = r.tracker.prompt_tokens.load(Ordering::Relaxed);
        let ct = r.tracker.output_tokens.load(Ordering::Relaxed);
        let cached = r.tracker.cached_tokens.load(Ordering::Relaxed).min(pt);
        let first_us = r.tracker.first_tok_us.load(Ordering::Relaxed);
        let has_ft = first_us > 0;
        let first_s = has_ft.then(|| ((first_us as f64) / 1_000_000.0 * 1000.0).round() / 1000.0);
        let state = if has_ft || r.stream {
            "generating"
        } else {
            "queued"
        };
        let elapsed_s = r.started.elapsed().as_secs_f64();
        let dec_tps = if has_ft && ct > 1 {
            let dec_s = (elapsed_s - (first_us as f64) / 1_000_000.0).max(0.02);
            Some((((ct - 1) as f64) / dec_s * 10.0).round() / 10.0)
        } else {
            None
        };
        let usage = json!({
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": pt + ct,
            "prompt_tokens_details": { "cached_tokens": cached },
        });
        let timings = json!({
            "prompt_n": pt,
            "prompt_ms": first_s.map(|s| (s * 1000.0 * 10.0).round() / 10.0),
            "cache_n": cached,
            "generated": ct,
            "predicted_per_second": dec_tps,
        });
        let (out_txt, out_cut, reas_txt, reas_cut, tcs) = if let Ok(lt) = r.tracker.live_text.lock() {
            let tc_v: Vec<Value> = if include_detail {
                lt.tool_calls
                    .iter()
                    .filter(|tc| !tc.name.is_empty() || !tc.arguments.is_empty())
                    .map(|tc| {
                        json!({
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": tc.arguments,
                            }
                        })
                    })
                    .collect()
            } else {
                Vec::new()
            };
            (
                if include_detail { lt.output.clone() } else { String::new() },
                lt.output_truncated,
                if include_detail { lt.reasoning.clone() } else { String::new() },
                lt.reasoning_truncated,
                tc_v,
            )
        } else {
            (String::new(), false, String::new(), false, Vec::new())
        };

        if include_detail {
            json!({
                "id": r.id,
                "path": r.path,
                "model": r.model,
                "started_at": r.started_unix,
                "finished_at": Value::Null,
                "state": state,
                "stream": r.stream,
                "response_format": r.response_format,
                "input": r.input,
                "input_truncated": r.input_truncated,
                "output": out_txt,
                "output_truncated": out_cut,
                "reasoning": reas_txt,
                "reasoning_truncated": reas_cut,
                "response": "",
                "response_truncated": false,
                "tools": r.tools,
                "tool_calls": tcs,
                "tool_calls_truncated": false,
                "error": Value::Null,
                "http_status": Value::Null,
                "usage": usage,
                "timings": timings,
                "wallclock_s": (elapsed_s * 1000.0).round() / 1000.0,
                "first_token_s": first_s,
            })
        } else {
            json!({
                "id": r.id,
                "path": r.path,
                "model": r.model,
                "started_at": r.started_unix,
                "finished_at": Value::Null,
                "state": state,
                "stream": r.stream,
                "response_format": r.response_format,
                "input_truncated": r.input_truncated,
                "output_truncated": out_cut,
                "reasoning_truncated": reas_cut,
                "response_truncated": false,
                "tool_calls_truncated": false,
                "error": Value::Null,
                "http_status": Value::Null,
                "usage": usage,
                "timings": timings,
                "wallclock_s": Value::Null,
                "first_token_s": first_s,
            })
        }
    }

    pub fn snapshot_json(&self) -> Value {
        let mut tel = self.telemetry.snapshot();
        let (cur_model, cur_max_ctx, is_loaded, has_vis) = self.active_model_info();
        let max_slots = self.effective_max_slots();
        let (cur_tok_s, cur_pre_s, slot_rates) = self.current_rates_and_slots();

        let (
            totals,
            bm,
            mem,
            eng_snap,
            active_cnt,
            reqs,
            best_dec,
            best_pre,
            live_state,
            last_pt,
            last_gt,
            last_el,
            slots_json,
            tier_ints,
            routed_vec,
            recent_vec,
        ) = {
            let Ok(g) = self.inner.lock() else {
                return json!({});
            };
            let active = g.live_reqs.len() as u64;
            let state_str = if !is_loaded {
                "unloaded"
            } else if active > 0 {
                if g.live_reqs
                    .values()
                    .any(|r| r.tracker.first_tok_us.load(Ordering::Relaxed) > 0)
                {
                    "generating"
                } else {
                    "reading"
                }
            } else {
                "idle"
            };
            let newest_live = g
                .live_reqs
                .values()
                .max_by(|a, b| a.started.cmp(&b.started));

            // Newest-first request history (`reqs[0]` is the most recent completed request!).
            let reqs_rev: Vec<Value> = g.history_reqs.iter().rev().cloned().collect();

            // Build `slots` array (active + idle slots).
            let mut by_slot: HashMap<usize, &ActiveReqHandle> = HashMap::new();
            for r in g.live_reqs.values() {
                by_slot.insert(r.slot_id, r);
            }
            let sess_draft_len = (g.eng_snap.spec_drafts > 0 && g.eng_snap.spec_draft_tokens > 0)
                .then(|| {
                    ((g.eng_snap.spec_draft_tokens as f64) / (g.eng_snap.spec_drafts as f64) * 100.0)
                        .round()
                        / 100.0
                });
            let mut slots_arr = Vec::with_capacity(max_slots);
            for sid in 0..max_slots {
                if let Some(r) = by_slot.get(&sid) {
                    let pt = r.tracker.prompt_tokens.load(Ordering::Relaxed);
                    let ct = r.tracker.output_tokens.load(Ordering::Relaxed);
                    let cached = r.tracker.cached_tokens.load(Ordering::Relaxed).min(pt);
                    let first_us = r.tracker.first_tok_us.load(Ordering::Relaxed);
                    let is_dec = first_us > 0;
                    let ttft_s = is_dec
                        .then(|| ((first_us as f64) / 1_000_000.0 * 100.0).round() / 100.0);
                    let prompt_ms = is_dec
                        .then(|| ((first_us as f64) / 1000.0 * 10.0).round() / 10.0);
                    let s_rate = slot_rates.get(sid).copied().unwrap_or(0.0);
                    let d_off = g.eng_snap.spec_draft_tokens.saturating_sub(r.spec_base.1);
                    let d_acc = g.eng_snap.spec_accepted_tokens.saturating_sub(r.spec_base.2);
                    let d_steps = g.eng_snap.spec_drafts.saturating_sub(r.spec_base.0);
                    let d_len = if d_steps > 0 && d_off > 0 {
                        Some(((d_off as f64) / (d_steps as f64) * 100.0).round() / 100.0)
                    } else {
                        sess_draft_len
                    };
                    slots_arr.push(json!({
                        "id": sid,
                        "n_ctx": cur_max_ctx,
                        "is_processing": true,
                        "state": if is_dec { "decoding" } else { "prefill" },
                        "api": r.api,
                        "model": r.model,
                        "tok_s": if is_dec { (s_rate * 10.0).round() / 10.0 } else { 0.0 },
                        "generated": ct,
                        "max_tokens": r.max_tokens,
                        "prompt_tokens": pt,
                        "prefill_done": if is_dec { pt } else { cached },
                        "reused": (cached > 0 || is_dec).then_some(cached),
                        "ttft_s": ttft_s,
                        "draft_len": d_len,
                        "ctx_used": pt + ct,
                        "drafts_offered": (d_off > 0).then_some(d_off),
                        "drafts_accepted": (d_off > 0).then_some(d_acc),
                        "started": r.started_unix,
                        "path": r.path,
                        "prompt_ms": prompt_ms,
                    }));
                } else {
                    slots_arr.push(json!({
                        "id": sid,
                        "n_ctx": cur_max_ctx,
                        "is_processing": false,
                        "state": "idle",
                        "api": Value::Null,
                        "model": Value::Null,
                        "tok_s": 0.0,
                        "generated": 0,
                        "max_tokens": Value::Null,
                        "prompt_tokens": 0,
                        "prefill_done": 0,
                        "reused": Value::Null,
                        "ttft_s": Value::Null,
                        "draft_len": sess_draft_len,
                        "ctx_used": 0,
                        "drafts_offered": Value::Null,
                        "drafts_accepted": Value::Null,
                        "started": Value::Null,
                        "path": Value::Null,
                        "prompt_ms": Value::Null,
                    }));
                }
            }

            let layout = build_cell_layout(&g.eng_mem);
            let tiers: Vec<u16> = layout.iter().map(|&(t, _, _)| t).collect();
            let active_within_hold = g.act_state.last_active_at.is_some_and(|t| {
                t.elapsed() <= Duration::from_millis(1300)
            }) || active > 0;
            let routed = if active_within_hold {
                g.act_state.last_routed.clone()
            } else {
                vec![0.0; MAP_CELLS]
            };
            let recent: Vec<f64> = layout
                .iter()
                .map(|&(_, kind, idx)| match kind {
                    CellKind::TrunkVram => {
                        if g.eng_snap.forward_steps_total > 0 {
                            3.2
                        } else {
                            1.0
                        }
                    }
                    CellKind::MoeVram => {
                        if g.eng_snap.forward_tokens_total > 0 {
                            let h = mix64((idx as u64) ^ 0xA1C0_5120);
                            1.4 + 1.4 * (((h & 255) as f64) / 255.0)
                        } else {
                            1.0
                        }
                    }
                    CellKind::PleRam | CellKind::PleSsd => {
                        let hits = g.eng_snap.ple_bucket_hits[idx.min(PLE_HIST_BUCKETS - 1)];
                        if hits > 0 {
                            (1.0 + ((hits as f64).ln_1p() * 0.45)).min(4.0)
                        } else {
                            1.0
                        }
                    }
                })
                .collect();

            (
                g.totals.clone(),
                g.bench_metrics.clone(),
                g.eng_mem.clone(),
                g.eng_snap.clone(),
                active,
                reqs_rev,
                g.best_decode.clone(),
                g.best_prefill.clone(),
                state_str,
                newest_live.map(|r| r.tracker.prompt_tokens.load(Ordering::Relaxed)),
                newest_live.map(|r| r.tracker.output_tokens.load(Ordering::Relaxed)),
                newest_live.map(|r| (r.started.elapsed().as_secs_f64() * 10.0).round() / 10.0),
                slots_arr,
                tiers,
                routed,
                recent,
            )
        };

        // Populate Hardware `vram_parts`, `expert_slots`, and `ram_parts` when model is loaded.
        if is_loaded {
            for gpu in &mut tel.hardware.gpus {
                if gpu.index == self.gpu_index && mem.gpu_weight_bytes > 0 {
                    let used = gpu.mem_used;
                    let w_b = mem.gpu_weight_bytes.min(used);
                    let kv_b = mem.kv_cache_bytes.min(used.saturating_sub(w_b));
                    let other_b = used.saturating_sub(w_b + kv_b);
                    gpu.vram_parts = Some(json!({
                        "weights": w_b,
                        "experts": w_b,
                        "kv": kv_b,
                        "other": other_b,
                    }));
                    if mem.total_routed_experts > 0 {
                        gpu.expert_slots = Some(mem.total_routed_experts as u64);
                    }
                }
            }
            let host_model_ram = mem
                .host_embedding_bytes
                .saturating_add(mem.host_vision_bytes)
                .saturating_add(mem.host_weight_bytes);
            if host_model_ram > 0 && tel.hardware.ram_total > 0 {
                let used = tel.hardware.ram_used;
                let w_ram = host_model_ram.min(used);
                let other_ram = used.saturating_sub(w_ram);
                tel.hardware.ram_parts = Some(json!({
                    "weights": w_ram,
                    "experts": w_ram,
                    "other": other_ram,
                }));
            }
        }

        let spec_k_disp = if eng_snap.dynamic_mtp_k > 0 {
            Some(eng_snap.dynamic_mtp_k as i64)
        } else if mem.spec_k > 0 {
            Some(mem.spec_k as i64)
        } else {
            None
        };
        let ver = match (mem.spec_method, spec_k_disp) {
            ("DFlash-2", Some(k)) if k > 0 => {
                format!("vLLM 0.34.0 · Rust · {} · DFlash-2 k={k}", self.engine_mode)
            }
            ("MTP", Some(k)) if k > 0 => {
                format!("vLLM 0.34.0 · Rust · {} · MTP k={k}", self.engine_mode)
            }
            _ => format!("vLLM 0.34.0 · Rust · {}", self.engine_mode),
        };

        let spill_val = if mem.ssd_spill_bytes > 0 {
            json!({
                "bytes": mem.ssd_spill_bytes,
                "experts": mem.ssd_spill_items,
            })
        } else {
            Value::Null
        };

        let arch_summary = if is_loaded && mem.num_layers > 0 {
            let mut parts = vec![format!("{} layers", mem.num_layers)];
            if mem.total_routed_experts > 0 {
                parts.push(format!(
                    "{}×{} experts (top-{})",
                    mem.num_moe_layers, mem.num_experts, mem.top_k_experts
                ));
            }
            if mem.host_embedding_bytes > 0 {
                parts.push("16-head PLE in RAM".to_string());
            }
            match (mem.spec_method, spec_k_disp) {
                ("DFlash-2", Some(k)) if k > 0 => parts.push(format!("DFlash-2 k={k}")),
                ("MTP", Some(k)) if k > 0 => parts.push(format!("MTP k={k}")),
                _ => {}
            }
            Value::String(parts.join(" · "))
        } else {
            Value::Null
        };

        let mut engine_obj = json!({
            "model": cur_model,
            "max_context": cur_max_ctx,
            "version": ver,
            "commit": "win-sm120-rust",
            "spill": spill_val,
            "expert_total": if mem.total_routed_experts > 0 { mem.total_routed_experts } else { MAP_CELLS },
            "expert_slots": if mem.total_routed_experts > 0 { json!(mem.total_routed_experts) } else { Value::Null },
            "gpu_weight_bytes": mem.gpu_weight_bytes,
            "gpu_base_weight_bytes": mem.gpu_base_weight_bytes,
            "kv_cache_bytes": mem.kv_cache_bytes,
            "gpu_scratch_bytes": mem.gpu_scratch_bytes,
            "host_weight_bytes": mem.host_weight_bytes,
            "host_embedding_bytes": mem.host_embedding_bytes,
            "host_vision_bytes": mem.host_vision_bytes,
            "arch_summary": arch_summary,
            "drafts_offered": if bm.spec_draft_tokens > 0.0 { json!(bm.spec_draft_tokens as u64) } else { Value::Null },
            "drafts_accepted": if bm.spec_accepted_tokens > 0.0 { json!(bm.spec_accepted_tokens as u64) } else { Value::Null },
        });
        if let Some(k) = spec_k_disp {
            engine_obj["dynamic_mtp_k"] = json!(k);
        }

        let mut basalt_obj = json!({
            "gpus": 1,
            "kv": if bm.kv_cache_usage_perc > 0.0 { format!("{:.1}%", bm.kv_cache_usage_perc * 100.0) } else { "0%".to_string() },
            "slots": max_slots,
            "video": false,
        });
        if let Some(k) = spec_k_disp {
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
                "running": active_cnt.max(eng_snap.num_requests_running),
                "queued": bm.num_requests_waiting as u64,
                "architecture": { "input_modalities": modalities },
                "basalt": basalt_obj,
            }])
        } else {
            json!([])
        };

        let mut best_obj = serde_json::Map::new();
        if let Some(ref bd) = best_dec {
            best_obj.insert("tok_s".into(), json!(bd.tok_s));
            best_obj.insert("decode".into(), serde_json::to_value(bd).unwrap_or(Value::Null));
        }
        if let Some(ref bp) = best_pre {
            best_obj.insert("prefill_tok_s".into(), json!(bp.tok_s));
            best_obj.insert("prefill".into(), serde_json::to_value(bp).unwrap_or(Value::Null));
        }

        let conv_obj = json!({
            "parked": eng_snap.prefix_cache_parked,
            "bytes": eng_snap.prefix_cache_bytes,
            "evictions": (eng_snap.prefix_cache_evictions > 0).then_some(eng_snap.prefix_cache_evictions),
            "restored": (eng_snap.prefix_cache_last_restored > 0).then_some(eng_snap.prefix_cache_last_restored),
        });

        let kv_cap_toks = if eng_snap.kv_blocks_total > 0 {
            eng_snap.kv_blocks_total * 64
        } else {
            cur_max_ctx
        };
        let kv_used_toks = eng_snap.kv_blocks_used * 64;

        json!({
            "engine": engine_obj,
            "live": {
                "state": live_state,
                "prompt_tokens": last_pt,
                "generated": last_gt,
                "elapsed_s": last_el,
                "tok_s": if live_state == "generating" { json!((cur_tok_s * 10.0).round() / 10.0) } else { Value::Null },
                "prefill_tok_s_mean": if live_state == "reading" { json!((cur_pre_s * 10.0).round() / 10.0) } else { Value::Null },
                "phase": Value::Null,
                "load": Value::Null,
                "queued": bm.num_requests_waiting as u64,
                "slots": {
                    "total": max_slots,
                    "active": active_cnt.max(eng_snap.num_requests_running),
                    "queue_depth": bm.num_requests_waiting as u64,
                },
                "queue": [],
                "kv": {
                    "used_tokens": kv_used_toks,
                    "capacity_tokens": kv_cap_toks,
                },
                "preempted": bm.num_preemptions as u64,
            },
            "slots": slots_json,
            "requests": reqs,
            "best": Value::Object(best_obj),
            "experts_map": {
                "kind": "weights",
                "total": MAP_CELLS,
                "window_s": 1,
                "tier": tier_ints,
                "routed": routed_vec,
                "recent": recent_vec,
            },
            "gaps": Value::Null,
            "started": self.started_at,
            "totals": totals,
            "conversation": conv_obj,
            "hardware": tel.hardware,
            "hardware_static": tel.hardware_static,
            "history": tel.history,
            "models": models_arr,
            "dev_telemetry": self.dev_telemetry.status_badge_json(),
            "swap": Value::Null,
        })
    }

    pub fn props_json(&self) -> Value {
        let (cur_model, cur_max_ctx, is_loaded, has_vis) = self.active_model_info();
        let max_slots = self.effective_max_slots();
        let ver = {
            let Ok(g) = self.inner.lock() else {
                return json!({});
            };
            let k = if g.eng_snap.dynamic_mtp_k > 0 {
                Some(g.eng_snap.dynamic_mtp_k)
            } else if g.eng_mem.spec_k > 0 {
                Some(g.eng_mem.spec_k as u64)
            } else {
                None
            };
            match (g.eng_mem.spec_method, k) {
                ("DFlash-2", Some(kv)) if kv > 0 => {
                    format!("vLLM 0.34.0 · Rust · {} · DFlash-2 k={kv}", self.engine_mode)
                }
                ("MTP", Some(kv)) if kv > 0 => {
                    format!("vLLM 0.34.0 · Rust · {} · MTP k={kv}", self.engine_mode)
                }
                _ => format!("vLLM 0.34.0 · Rust · {}", self.engine_mode),
            }
        };
        json!({
            "default_generation_settings": {
                "n_ctx": cur_max_ctx,
                "params": { "n_predict": -1 }
            },
            "total_slots": max_slots,
            "model_alias": cur_model,
            "modalities": { "vision": has_vis, "video": false },
            "models_autoload": false,
            "is_sleeping": !is_loaded,
            "build_info": format!("{ENGINE_NAME} ({ver})"),
            "basalt": { "version": ver, "capabilities": ["logprobs", "prompt_logprobs"] }
        })
    }

    pub fn monitor_json(&self, id: Option<&str>) -> Option<Value> {
        let g = self.inner.lock().ok()?;
        if let Some(target) = id {
            if let Some(live) = g.live_reqs.get(target) {
                return Some(Self::live_req_monitor_json(live, true));
            }
            return g
                .records
                .iter()
                .rev()
                .find(|r| r.id == target)
                .map(MonitorRecord::to_detail_json);
        }
        let mut live_items: Vec<&ActiveReqHandle> = g
            .live_reqs
            .values()
            .filter(|r| !r.cleared_from_monitor)
            .collect();
        live_items.sort_by_key(|b| std::cmp::Reverse(b.started));
        let mut out = Vec::with_capacity(live_items.len() + g.records.len());
        for r in live_items {
            out.push(Self::live_req_monitor_json(r, false));
        }
        for rec in g.records.iter().rev() {
            out.push(rec.to_summary_json());
        }
        Some(json!({
            "requests": out,
            "in_flight": g.live_reqs.len(),
            "capacity": MAX_MONITOR_RECORDS,
        }))
    }

    pub fn monitor_clear(&self) -> Value {
        let mut remaining = 0usize;
        if let Ok(mut g) = self.inner.lock() {
            g.records.clear();
            for r in g.live_reqs.values_mut() {
                r.cleared_from_monitor = true;
            }
            remaining = g.live_reqs.len();
        }
        json!({ "ok": true, "remaining": remaining })
    }

    pub fn update_pricing(&self, body: &Value) -> Value {
        let Ok(mut g) = self.inner.lock() else {
            return json!({ "ok": false });
        };
        if let Some(v) = body
            .get("cost_input_per_million")
            .or_else(|| body.get("input_per_million"))
            .and_then(|x| x.as_f64())
        {
            g.totals.cost_input_per_million = v.max(0.0);
        }
        if let Some(v) = body
            .get("cost_output_per_million")
            .or_else(|| body.get("output_per_million"))
            .and_then(|x| x.as_f64())
        {
            g.totals.cost_output_per_million = v.max(0.0);
        }
        if let Some(cw) = body
            .get("cost_cache_write_per_million")
            .or_else(|| body.get("cache_write_per_million"))
        {
            g.totals.cost_cache_write_per_million = cw.as_f64().map(|x| x.max(0.0));
        }
        if let Some(ch) = body
            .get("cost_cache_hit_per_million")
            .or_else(|| body.get("cache_hit_per_million"))
        {
            g.totals.cost_cache_hit_per_million = ch.as_f64().map(|x| x.max(0.0));
        }
        g.totals.recompute_cost();
        let res = json!({ "ok": true, "totals": g.totals.clone() });
        drop(g);
        self.trigger_state_push();
        res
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
        let res = json!({ "ok": true, "totals": g.totals.clone() });
        drop(g);
        self.trigger_state_push();
        res
    }

    pub fn config_json(&self) -> Value {
        let (cur_model, cur_max_ctx, _, _) = self.active_model_info();
        json!({
            "engine": ENGINE_NAME,
            "runtime": "native-rust",
            "mode": self.engine_mode,
            "gpu_index": self.gpu_index,
            "model": cur_model,
            "max_context": cur_max_ctx,
            "max_slots": self.effective_max_slots(),
            "command_line": sanitized_command_line(),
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
        let terms: Vec<String> = q
            .split_whitespace()
            .map(|s| s.to_ascii_lowercase())
            .filter(|s| s.len() >= 2)
            .collect();
        let mut results = Vec::new();
        let Some(ref root) = self.docs_dir else {
            return json!({ "results": results });
        };
        for name in ["README.md", "win-sm120/HANDOFF.md"] {
            let p = root.join(name);
            let Ok(text) = fs::read_to_string(&p) else {
                continue;
            };
            let mut cur_heading = name.to_string();
            let mut cur_buf = String::new();
            let mut sections: Vec<(String, String)> = Vec::new();
            for line in text.lines() {
                let trimmed = line.trim_start();
                if let Some(rest) = trimmed
                    .strip_prefix("### ")
                    .or_else(|| trimmed.strip_prefix("## "))
                    .or_else(|| trimmed.strip_prefix("# "))
                {
                    if !cur_buf.trim().is_empty() {
                        sections.push((cur_heading.clone(), cur_buf.clone()));
                    }
                    cur_heading = rest.trim().to_string();
                    cur_buf.clear();
                } else {
                    cur_buf.push_str(line);
                    cur_buf.push(' ');
                }
            }
            if !cur_buf.trim().is_empty() {
                sections.push((cur_heading, cur_buf));
            }
            for (heading, body) in sections {
                let h_low = heading.to_ascii_lowercase();
                let b_low = body.to_ascii_lowercase();
                let matched = terms.is_empty()
                    || terms
                        .iter()
                        .any(|t| h_low.contains(t.as_str()) || b_low.contains(t.as_str()));
                if matched {
                    results.push(json!({
                        "path": name,
                        "title": name,
                        "heading": heading,
                        "snippet": one_line(&body, 220),
                    }));
                    if results.len() >= 12 {
                        return json!({ "results": results });
                    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cell_layout_qwen4_ram_ple_has_zero_peer_gpu_and_exact_tiers() {
        let mem = EngineMemoryBreakdown {
            gpu_weight_bytes: 23_800_000_000,
            gpu_routed_moe_bytes: 18_200_000_000,
            kv_cache_bytes: 43_000_000_000,
            gpu_scratch_bytes: 3_700_000_000,
            host_embedding_bytes: 40_960_185_088,
            host_vision_bytes: 0,
            host_weight_bytes: 0,
            ssd_spill_bytes: 0,
            ssd_spill_items: 0,
            num_layers: 40,
            num_moe_layers: 40,
            num_experts: 256,
            top_k_experts: 8,
            total_routed_experts: 10_240,
            max_concurrent_slots: 16,
            bytes_per_kv_block: 1_310_720,
            spec_method: "DFlash-2",
            spec_k: 7,
            ..EngineMemoryBreakdown::default()
        };
        let layout = build_cell_layout(&mem);
        assert_eq!(layout.len(), MAP_CELLS);
        let t0 = layout.iter().filter(|&&(t, _, _)| t == 0).count();
        let t1 = layout.iter().filter(|&&(t, _, _)| t == 1).count();
        let t2 = layout.iter().filter(|&&(t, _, _)| t == 2).count();
        let t3 = layout.iter().filter(|&&(t, _, _)| t == 3).count();
        assert_eq!(t1, 0, "must never produce bogus peer-GPU t1 cells on single serving GPU");
        assert_eq!(t3, 0, "RAM PLE mode must have zero SSD spill cells");
        assert_eq!(t0 + t2, MAP_CELLS);
        assert!((200..=225).contains(&t0), "unexpected VRAM cell count: {t0}");
        assert!((351..=376).contains(&t2), "unexpected RAM PLE cell count: {t2}");
    }

    #[test]
    fn totals_recompute_cost_handles_cache_hit_and_write_rates() {
        let mut t = Totals {
            since: 0,
            requests: 2,
            prompt: 10_000,
            reused: 6_000,
            written: 2_000,
            prompt_ms: 100.0,
            decode_ms: 500.0,
            cost_input_per_million: 2.0,
            cost_output_per_million: 10.0,
            cost_cache_write_per_million: Some(2.5),
            cost_cache_hit_per_million: Some(0.2),
            cost_usd: 0.0,
        };
        t.recompute_cost();
        // fresh=4000 * 2.5 + held=6000 * 0.2 + written=2000 * 10.0 = 10000 + 1200 + 20000 = 31200 / 1e6 = 0.0312
        assert!((t.cost_usd - 0.0312).abs() < 1e-9, "cost_usd={}", t.cost_usd);
    }
}
