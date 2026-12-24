//! Thread-safe pure-Rust native inference engine (`AikoNativeEngine`) with
//! continuous batching (`BS = 1..64`), paged KV/indexer blocks (`block_size = 64`),
//! dynamic batched MTP speculative decoding, seamless solo BS=1 fast path, and live
//! Prometheus-compatible telemetry.

use crate::backend::{EngineLoadOpts, NativeModelArch, NativeTokenizer};
use crate::config::VisionEncoderConfig;
use crate::kernels_ffi::{AikoKernels, AikoSampleFilterOut, CudaDriver};
use crate::loader::load_model_weights;
use crate::model::{
    NemoChonkModel, PagedDecodeBatch, PagedDecodeSeq, PagedMtpPrefillReq, PagedMtpUpdate,
    PagedPrefillReq, PromptLogprobRow, KV_BLOCK_SIZE, MAX_BATCH_M, MAX_BATCH_SEQS,
    MAX_BLOCKS_PER_SEQ, MAX_GDP_SLOTS, MAX_SPEC_K,
};
use crate::ple::{PleMode, PLE_HIST_BUCKETS, PLE_NGRAM_SIZE};
use crate::prefix_cache::{PendingGdpSnap, PrefixCache, PrefixMatch};
use crate::qwen4_config::Qwen4Config;
use crate::qwen4_loader::load_qwen4_weights;
use crate::qwen4_model::{Qwen4Model, Q4BatchSeq, Q4_KV_BLOCK_SIZE, Q4_MAX_BATCH_SEQS};
use crate::vision::{preprocess_image, PixtralVisionEncoder, PreprocessedImage};
use aiko_engine_core::dynamic_mtp::{DynamicMtpConfig, DynamicMtpController};
use aiko_engine_core::qwen4_tokenizer::{
    Qwen4Tokenizer, QWEN4_ENDOFTEXT_ID, QWEN4_IM_END_ID, QWEN4_IM_START_ID,
};
use aiko_engine_core::sampler::{apply_penalties_f32, sample_logits_f32, SamplingParams, SplitMix64};
use aiko_engine_core::tekken::{ChatMessage, TekkenTokenizer, Utf8TokenDecoder, INST_START_ID};
use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

static REQ_SEED_COUNTER: AtomicU64 = AtomicU64::new(1);
const SOLO_GDP_SLOTS: usize = 6;

fn fresh_request_seed() -> u64 {
    let seq = REQ_SEED_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0xA1C0_5EED_1234_5678);
    let mut z = nanos ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[derive(Debug, Clone)]
pub struct GenerationChunk {
    pub text: String,
    pub token_id: Option<u32>,
    pub finish_reason: Option<String>,
    pub stop_reason: Option<String>,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
    pub top_logprobs: Vec<(String, f32)>,
}

struct StopFilter {
    stops: Vec<String>,
    buf: String,
}

impl StopFilter {
    fn new(stops: &[String]) -> Self {
        let filtered: Vec<String> = stops.iter().filter(|s| !s.is_empty()).cloned().collect();
        Self {
            stops: filtered,
            buf: String::new(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.stops.is_empty()
    }

    fn push(&mut self, piece: &str) -> (String, Option<String>) {
        if self.stops.is_empty() {
            return (piece.to_string(), None);
        }
        self.buf.push_str(piece);
        // Find earliest stop match.
        let mut best: Option<(usize, &str)> = None;
        for s in &self.stops {
            if let Some(pos) = self.buf.find(s.as_str()) {
                if best.is_none_or(|(bp, _)| pos < bp) {
                    best = Some((pos, s.as_str()));
                }
            }
        }
        if let Some((pos, matched)) = best {
            let emit = self.buf[..pos].to_string();
            let matched_s = matched.to_string();
            self.buf.clear();
            return (emit, Some(matched_s));
        }
        // Hold back the longest suffix of `buf` that is a proper prefix of any stop string.
        let mut hold = 0usize;
        for s in &self.stops {
            let max_chk = self.buf.len().min(s.len().saturating_sub(1));
            for len in (1..=max_chk).rev() {
                if len <= hold {
                    break;
                }
                if self.buf.is_char_boundary(self.buf.len() - len)
                    && s.as_bytes().starts_with(&self.buf.as_bytes()[self.buf.len() - len..])
                {
                    hold = len;
                    break;
                }
            }
        }
        let emit_end = self.buf.len() - hold;
        let emit = self.buf[..emit_end].to_string();
        if emit_end > 0 {
            self.buf.drain(..emit_end);
        }
        (emit, None)
    }

    fn flush(&mut self) -> String {
        std::mem::take(&mut self.buf)
    }
}

#[derive(Debug, Clone, Default)]
pub struct EngineMemoryBreakdown {
    pub gpu_index: u32,
    pub gpu_weight_bytes: u64,
    pub gpu_base_weight_bytes: u64,
    pub gpu_routed_moe_bytes: u64,
    pub gpu_trunk_and_drafter_bytes: u64,
    pub kv_cache_bytes: u64,
    pub gpu_scratch_bytes: u64,
    pub host_embedding_bytes: u64,
    pub host_vision_bytes: u64,
    pub host_weight_bytes: u64,
    pub ssd_spill_bytes: u64,
    pub ssd_spill_items: u64,
    pub bytes_per_kv_block: u64,
    pub bytes_per_state_slot: u64,
    pub num_layers: usize,
    pub num_moe_layers: usize,
    pub num_experts: usize,
    pub top_k_experts: usize,
    pub total_routed_experts: usize,
    pub max_concurrent_slots: usize,
    pub spec_method: &'static str,
    pub spec_k: usize,
}

#[derive(Debug, Clone)]
pub struct EngineTelemetrySnapshot {
    pub prefix_cache_hits: u64,
    pub prefix_cache_queries: u64,
    pub prefix_cache_parked: u64,
    pub prefix_cache_bytes: u64,
    pub prefix_cache_evictions: u64,
    pub prefix_cache_last_restored: u64,
    pub spec_drafts: u64,
    pub spec_draft_tokens: u64,
    pub spec_accepted_tokens: u64,
    pub dynamic_mtp_k: u64,
    pub num_requests_running: u64,
    pub num_requests_waiting: u64,
    pub kv_blocks_used: u64,
    pub kv_blocks_total: u64,
    pub forward_tokens_total: u64,
    pub forward_steps_total: u64,
    pub ple_bucket_hits: [u64; PLE_HIST_BUCKETS],
}

impl Default for EngineTelemetrySnapshot {
    fn default() -> Self {
        Self {
            prefix_cache_hits: 0,
            prefix_cache_queries: 0,
            prefix_cache_parked: 0,
            prefix_cache_bytes: 0,
            prefix_cache_evictions: 0,
            prefix_cache_last_restored: 0,
            spec_drafts: 0,
            spec_draft_tokens: 0,
            spec_accepted_tokens: 0,
            dynamic_mtp_k: 0,
            num_requests_running: 0,
            num_requests_waiting: 0,
            kv_blocks_used: 0,
            kv_blocks_total: 0,
            forward_tokens_total: 0,
            forward_steps_total: 0,
            ple_bucket_hits: [0; PLE_HIST_BUCKETS],
        }
    }
}

pub struct EngineTelemetry {
    pub prefix_cache_hits: AtomicU64,
    pub prefix_cache_queries: AtomicU64,
    pub prefix_cache_parked: AtomicU64,
    pub prefix_cache_bytes: AtomicU64,
    pub prefix_cache_evictions: AtomicU64,
    pub prefix_cache_last_restored: AtomicU64,
    pub spec_drafts: AtomicU64,
    pub spec_draft_tokens: AtomicU64,
    pub spec_accepted_tokens: AtomicU64,
    pub dynamic_mtp_k: AtomicU64,
    pub num_requests_running: AtomicU64,
    pub num_requests_waiting: AtomicU64,
    pub kv_blocks_used: AtomicU64,
    pub kv_blocks_total: AtomicU64,
    pub forward_tokens_total: AtomicU64,
    pub forward_steps_total: AtomicU64,
    pub ple_buckets: Option<Arc<[AtomicU64; PLE_HIST_BUCKETS]>>,
}

impl Default for EngineTelemetry {
    fn default() -> Self {
        Self {
            prefix_cache_hits: AtomicU64::new(0),
            prefix_cache_queries: AtomicU64::new(0),
            prefix_cache_parked: AtomicU64::new(0),
            prefix_cache_bytes: AtomicU64::new(0),
            prefix_cache_evictions: AtomicU64::new(0),
            prefix_cache_last_restored: AtomicU64::new(0),
            spec_drafts: AtomicU64::new(0),
            spec_draft_tokens: AtomicU64::new(0),
            spec_accepted_tokens: AtomicU64::new(0),
            dynamic_mtp_k: AtomicU64::new(0),
            num_requests_running: AtomicU64::new(0),
            num_requests_waiting: AtomicU64::new(0),
            kv_blocks_used: AtomicU64::new(0),
            kv_blocks_total: AtomicU64::new(0),
            forward_tokens_total: AtomicU64::new(0),
            forward_steps_total: AtomicU64::new(0),
            ple_buckets: None,
        }
    }
}

impl EngineTelemetry {
    pub fn snapshot(&self) -> EngineTelemetrySnapshot {
        let mut ple_bucket_hits = [0u64; PLE_HIST_BUCKETS];
        if let Some(ref b) = self.ple_buckets {
            for (i, a) in b.iter().enumerate() {
                ple_bucket_hits[i] = a.load(Ordering::Relaxed);
            }
        }
        EngineTelemetrySnapshot {
            prefix_cache_hits: self.prefix_cache_hits.load(Ordering::Relaxed),
            prefix_cache_queries: self.prefix_cache_queries.load(Ordering::Relaxed),
            prefix_cache_parked: self.prefix_cache_parked.load(Ordering::Relaxed),
            prefix_cache_bytes: self.prefix_cache_bytes.load(Ordering::Relaxed),
            prefix_cache_evictions: self.prefix_cache_evictions.load(Ordering::Relaxed),
            prefix_cache_last_restored: self.prefix_cache_last_restored.load(Ordering::Relaxed),
            spec_drafts: self.spec_drafts.load(Ordering::Relaxed),
            spec_draft_tokens: self.spec_draft_tokens.load(Ordering::Relaxed),
            spec_accepted_tokens: self.spec_accepted_tokens.load(Ordering::Relaxed),
            dynamic_mtp_k: self.dynamic_mtp_k.load(Ordering::Relaxed),
            num_requests_running: self.num_requests_running.load(Ordering::Relaxed),
            num_requests_waiting: self.num_requests_waiting.load(Ordering::Relaxed),
            kv_blocks_used: self.kv_blocks_used.load(Ordering::Relaxed),
            kv_blocks_total: self.kv_blocks_total.load(Ordering::Relaxed),
            forward_tokens_total: self.forward_tokens_total.load(Ordering::Relaxed),
            forward_steps_total: self.forward_steps_total.load(Ordering::Relaxed),
            ple_bucket_hits,
        }
    }
}

pub type StreamCallback = Arc<dyn Fn(Result<GenerationChunk, String>) -> bool + Send + Sync>;

/// Optional zero-lock stage timing probe attached to a single request when dev telemetry is ON.
/// When dev telemetry is OFF, `probe` is `None` so hot-path overhead is zero.
#[derive(Debug)]
pub struct WorkerStageProbe {
    pub submitted_at: Instant,
    pub admitted_us: AtomicU64,
    pub first_chunk_us: AtomicU64,
    pub chunk_count: AtomicU64,
}

impl WorkerStageProbe {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            submitted_at: Instant::now(),
            admitted_us: AtomicU64::new(0),
            first_chunk_us: AtomicU64::new(0),
            chunk_count: AtomicU64::new(0),
        })
    }

    #[inline]
    pub fn mark_admitted(&self) {
        let us = (self.submitted_at.elapsed().as_micros() as u64).max(1);
        let _ = self
            .admitted_us
            .compare_exchange(0, us, Ordering::Relaxed, Ordering::Relaxed);
    }

    #[inline]
    pub fn mark_chunk(&self) {
        if self.chunk_count.fetch_add(1, Ordering::Relaxed) == 0 {
            let us = (self.submitted_at.elapsed().as_micros() as u64).max(1);
            self.first_chunk_us.store(us, Ordering::Relaxed);
        }
    }

    pub fn timings_us(&self) -> (u64, u64, u64) {
        let q = self.admitted_us.load(Ordering::Relaxed);
        let f = self.first_chunk_us.load(Ordering::Relaxed);
        let c = self.chunk_count.load(Ordering::Relaxed);
        (q, f.saturating_sub(q), c)
    }
}

#[derive(Clone)]
enum ChunkSinkInner {
    Chan(mpsc::Sender<Result<GenerationChunk, String>>),
    Cb(StreamCallback),
}

#[derive(Clone)]
struct ChunkSink {
    inner: ChunkSinkInner,
    probe: Option<Arc<WorkerStageProbe>>,
}

impl ChunkSink {
    #[inline]
    fn cb(cb: StreamCallback, probe: Option<Arc<WorkerStageProbe>>) -> Self {
        Self {
            inner: ChunkSinkInner::Cb(cb),
            probe,
        }
    }

    #[inline]
    fn chan(
        tx: mpsc::Sender<Result<GenerationChunk, String>>,
        probe: Option<Arc<WorkerStageProbe>>,
    ) -> Self {
        Self {
            inner: ChunkSinkInner::Chan(tx),
            probe,
        }
    }

    #[inline]
    fn mark_admitted(&self) {
        if let Some(ref p) = self.probe {
            p.mark_admitted();
        }
    }

    #[inline]
    fn send(&self, item: Result<GenerationChunk, String>) -> Result<(), ()> {
        if item.is_ok() {
            if let Some(ref p) = self.probe {
                p.mark_chunk();
            }
        }
        match &self.inner {
            ChunkSinkInner::Chan(tx) => tx.send(item).map_err(|_| ()),
            ChunkSinkInner::Cb(cb) => {
                if cb(item) {
                    Ok(())
                } else {
                    Err(())
                }
            }
        }
    }
}

struct WorkerSubmit {
    prompt_tokens: Vec<u32>,
    precomputed_hashes: Vec<u128>,
    mm_images: Vec<PreprocessedImage>,
    mm_salt: u64,
    params: SamplingParams,
    top_logprobs_k: usize,
    prompt_logprobs_k: Option<usize>,
    prompt_lp_tx: Option<mpsc::Sender<Result<Vec<Option<PromptLogprobRow>>, String>>>,
    allow_zero_max_tokens: bool,
    chunk_tx: ChunkSink,
}

struct ActiveSeq {
    prompt_len: usize,
    cached_tokens: usize,
    prompt_tokens_owned: Vec<u32>,
    mm_salt: u64,
    prefix_hashes: Vec<u128>,
    pending_gdp_snap: Option<PendingGdpSnap>,
    mtp_prefill_done: bool,
    params: SamplingParams,
    tok_counts: Option<HashMap<u32, u32>>,
    stop_filter: StopFilter,
    req_seed: u64,
    rng: SplitMix64,
    dec: Utf8TokenDecoder,
    block_table: Vec<i32>,
    gdp_slot: i32,
    last_tok: u32,
    draft_0: u32,
    target_pos: usize,
    generated: usize,
    mtp_synced: bool,
    screened_ok: bool,
    greedy: bool,
    chunk_tx: ChunkSink,
    dead: bool,
}

pub struct AikoNativeEngine {
    pub tokenizer: Arc<NativeTokenizer>,
    pub arch: NativeModelArch,
    pub ple_mode: Option<PleMode>,
    pub has_dflash2: bool,
    pub model_name: String,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub num_kv_blocks: usize,
    pub total_kv_slots: usize,
    pub disable_mtp: bool,
    pub has_vision: bool,
    pub vision_cfg: Option<VisionEncoderConfig>,
    pub stream_sync_mode: &'static str,
    pub sm_arch: u32,
    pub supports_cluster_launch: bool,
    pub mem_info: EngineMemoryBreakdown,
    pub telemetry: Arc<EngineTelemetry>,
    req_tx: Mutex<Option<mpsc::Sender<WorkerSubmit>>>,
    worker_handle: Mutex<Option<JoinHandle<()>>>,
}

fn attach_mm_if_needed(
    model: &mut NemoChonkModel,
    vision: Option<&PixtralVisionEncoder>,
    images: &[PreprocessedImage],
    prompt_tokens: &[u32],
) -> Result<(), String> {
    if images.is_empty() {
        model.clear_active_mm_embeds();
        return Ok(());
    }
    let vis = vision.ok_or_else(|| "loaded model does not have a vision encoder".to_string())?;
    let embeds = vis.encode_images(
        &model.drv,
        &model.k,
        model.stream,
        model.sc.lt_ws.ptr,
        model.sc.lt_ws.bytes as u64,
        images,
    )?;
    model.set_active_mm_embeds(&embeds, prompt_tokens, vis.cfg.image_token_id)
}

/// Lossless sample from the compact 2,064 B GPU-filtered candidate set (`temperature > 0`).
#[inline]
fn sample_from_filtered(
    f: &AikoSampleFilterOut,
    inv_temp: f32,
    params: &SamplingParams,
    rng: &mut SplitMix64,
    scratch: &mut Vec<(f32, u32)>,
) -> u32 {
    if params.temperature <= 0.0 {
        return f.argmax.max(0) as u32;
    }
    let cnt = (f.count as usize).min(f.ids.len());
    if cnt == 0 {
        return f.argmax.max(0) as u32;
    }
    if cnt == 1 {
        return f.ids[0].max(0) as u32;
    }
    scratch.clear();
    let max_l = f.max_logit;
    let mut sum = 0.0_f32;
    for i in 0..cnt {
        let e = ((f.logits[i] - max_l) * inv_temp).exp();
        sum += e;
        scratch.push((e, f.ids[i].max(0) as u32));
    }
    let need_sort = (params.top_k > 0 && (params.top_k as usize) < scratch.len())
        || (params.top_p > 0.0 && params.top_p < 1.0);
    if need_sort {
        scratch.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        if params.top_k > 0 && (params.top_k as usize) < scratch.len() {
            scratch.truncate(params.top_k as usize);
        }
        if params.top_p > 0.0 && params.top_p < 1.0 {
            let total: f32 = scratch.iter().map(|&(p, _)| p).sum();
            let cutoff = total * params.top_p;
            let mut acc = 0.0_f32;
            let mut keep = 1usize;
            for (idx, &(p, _)) in scratch.iter().enumerate() {
                acc += p;
                keep = idx + 1;
                if acc >= cutoff {
                    break;
                }
            }
            scratch.truncate(keep);
        }
        sum = scratch.iter().map(|&(p, _)| p).sum();
    }
    let u = rng.next_f32() * sum;
    let mut cdf = 0.0_f32;
    for &(p, tid) in scratch.iter() {
        cdf += p;
        if cdf >= u {
            return tid;
        }
    }
    scratch[scratch.len() - 1].1
}

#[inline]
fn is_screened_compatible(params: &SamplingParams) -> bool {
    !params.has_penalties()
        && !params.ignore_eos
        && (params.temperature <= 0.0
            || (params.min_p > 0.0 && params.top_p >= 1.0 && params.top_k <= 0))
}

#[inline]
fn requires_non_mtp_solo(sub: &WorkerSubmit) -> bool {
    sub.prompt_logprobs_k.is_some()
        || sub.top_logprobs_k > 0
        || sub.allow_zero_max_tokens
}

#[inline]
fn non_mtp_blocks_needed(sub: &WorkerSubmit, max_kv_blocks: usize) -> usize {
    let gen = if sub.allow_zero_max_tokens && sub.params.max_tokens == 0 {
        0
    } else {
        sub.params.max_tokens
    };
    blocks_needed(sub.prompt_tokens.len().saturating_add(gen)).min(max_kv_blocks)
}

#[inline]
fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

#[inline]
fn prefix_save_min_tokens() -> usize {
    std::env::var("AIKO_PREFIX_MIN_TOKENS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(256)
        .max(KV_BLOCK_SIZE + 1)
}

#[inline]
fn gpu_gdp_ring_size() -> usize {
    std::env::var("AIKO_GPU_GDP_RING")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(12)
        .min(MAX_GDP_SLOTS.saturating_sub(SOLO_GDP_SLOTS + 8))
}

#[inline]
fn profile_ttft_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("AIKO_PROFILE_TTFT")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Choose an optimal `KV_BLOCK_SIZE`-aligned prefix snapshot boundary.
/// Prefers the last block boundary strictly before the final user turn (`[INST]`)
/// so system+tools prompts immediately achieve 100% cache hits across distinct user
/// queries; falls back to the tail block boundary for multi-turn continuations.
#[inline]
fn choose_prefix_save_boundary(
    tokens: &[u32],
    hit_tokens: usize,
    min_save_tokens: usize,
) -> Option<usize> {
    let prompt_len = tokens.len();
    if prompt_len < min_save_tokens {
        return None;
    }
    if let Some(inst_pos) = tokens.iter().rposition(|&t| t == INST_START_ID) {
        let sb_turn = (inst_pos / KV_BLOCK_SIZE) * KV_BLOCK_SIZE;
        if sb_turn > hit_tokens && sb_turn < prompt_len && sb_turn >= KV_BLOCK_SIZE {
            return Some(sb_turn);
        }
    }
    let sb_tail = ((prompt_len - 1) / KV_BLOCK_SIZE) * KV_BLOCK_SIZE;
    if sb_tail > hit_tokens && sb_tail < prompt_len {
        Some(sb_tail)
    } else {
        None
    }
}

#[inline]
fn blocks_needed(seq_len: usize) -> usize {
    seq_len.div_ceil(KV_BLOCK_SIZE).max(1)
}

/// Zero-extra-VRAM LRU ring of GPU-resident GDP state slots (top `AIKO_GPU_GDP_RING` slots
/// of `0..MAX_GDP_SLOTS`), eliminating PCIe H2D restore latency on hot prefix-cache hits.
struct GpuGdpRing {
    free_slots: Vec<i32>,
    slots_total: usize,
    clock: u64,
    by_hash: HashMap<u128, (i32, u64)>,
}

impl GpuGdpRing {
    fn new(ring_size: usize) -> Self {
        let start = MAX_GDP_SLOTS.saturating_sub(ring_size) as i32;
        Self {
            free_slots: (start..MAX_GDP_SLOTS as i32).rev().collect(),
            slots_total: ring_size,
            clock: 1,
            by_hash: HashMap::new(),
        }
    }

    #[inline]
    fn next_tick(&mut self) -> u64 {
        let t = self.clock;
        self.clock = self.clock.wrapping_add(1);
        t
    }

    fn get(&mut self, hash: u128) -> Option<i32> {
        let tick = self.next_tick();
        let entry = self.by_hash.get_mut(&hash)?;
        entry.1 = tick;
        Some(entry.0)
    }

    fn alloc_for(&mut self, hash: u128) -> Option<i32> {
        if self.slots_total == 0 {
            return None;
        }
        let tick = self.next_tick();
        if let Some(entry) = self.by_hash.get_mut(&hash) {
            entry.1 = tick;
            return Some(entry.0);
        }
        let slot = if let Some(s) = self.free_slots.pop() {
            s
        } else {
            let victim = self
                .by_hash
                .iter()
                .min_by_key(|(_, (_, ts))| *ts)
                .map(|(&h, _)| h)?;
            self.by_hash.remove(&victim)?.0
        };
        self.by_hash.insert(hash, (slot, tick));
        Some(slot)
    }
}

struct PoolState {
    num_kv_blocks: usize,
    usable_gdp_slots: usize,
    /// `free_kv_blocks`: blocks neither active nor in `prefix_cache` (maintained as a BTreeSet for
    /// fast exact linear reservation at `0..N` for solo BS=1 and high-end allocation for paged!).
    free_kv_blocks: std::collections::BTreeSet<i32>,
    free_gdp_slots: Vec<i32>,
    gpu_gdp_ring: GpuGdpRing,
    prefix_cache: PrefixCache,
}

impl PoolState {
    fn new(num_kv_blocks: usize) -> Self {
        let ring_size = gpu_gdp_ring_size();
        let usable_gdp_slots = MAX_GDP_SLOTS.saturating_sub(ring_size);
        Self {
            num_kv_blocks,
            usable_gdp_slots,
            free_kv_blocks: (0..num_kv_blocks as i32).collect(),
            free_gdp_slots: (0..usable_gdp_slots as i32).rev().collect(),
            gpu_gdp_ring: GpuGdpRing::new(ring_size),
            prefix_cache: PrefixCache::new(num_kv_blocks),
        }
    }

    fn reset_if_idle(&mut self) {
        // Keep `prefix_cache` and `gpu_gdp_ring` intact! Only recycle transient GPU GDP slots.
        self.free_gdp_slots.clear();
        self.free_gdp_slots
            .extend((0..self.usable_gdp_slots as i32).rev());
    }

    fn kv_used(&self) -> u64 {
        self.num_kv_blocks.saturating_sub(self.free_kv_blocks.len()) as u64
    }

    fn total_available_for_alloc(&self) -> usize {
        self.free_kv_blocks.len() + self.prefix_cache.cached_block_count()
    }

    /// Allocate `count` blocks from the HIGH end of the pool (keeps low blocks `0..` clear for
    /// linear solo BS=1 multi-turn conversations), evicting oldest unpinned cached blocks if needed.
    fn alloc_kv(&mut self, count: usize) -> Option<Vec<i32>> {
        while self.free_kv_blocks.len() < count {
            let ev = self.prefix_cache.evict_one_unpinned()?;
            self.free_kv_blocks.insert(ev);
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.free_kv_blocks.pop_last()?);
        }
        Some(out)
    }

    /// Reserve contiguous physical blocks `[start..end)` for solo BS=1 (evicting any unpinned
    /// cached blocks occupying that range). Returns `None` if any block in `[start..end)` is
    /// currently unavailable or pinned.
    fn alloc_kv_linear_range(&mut self, start: usize, end: usize) -> Option<Vec<i32>> {
        for pb in start..end {
            let pbi = pb as i32;
            if !self.free_kv_blocks.contains(&pbi) {
                if self.prefix_cache.contains_phys(pbi) && !self.prefix_cache.is_phys_pinned(pbi) {
                    continue;
                }
                return None;
            }
        }
        let mut out = Vec::with_capacity(end - start);
        for pb in start..end {
            let pbi = pb as i32;
            if !self.free_kv_blocks.remove(&pbi) {
                let evicted = self.prefix_cache.evict_specific_if_unpinned(pbi);
                debug_assert!(evicted);
            }
            out.push(pbi);
        }
        Some(out)
    }

    /// Evict any unpinned cached prefix blocks overlapping linear physical range `0..num_blocks`
    /// before running `run_non_mtp_request` (which writes directly to linear KV slots `0..`).
    fn invalidate_linear_prefix_range(&mut self, num_blocks: usize) {
        let limit = num_blocks.min(self.num_kv_blocks);
        for pb in 0..limit {
            let pbi = pb as i32;
            if self.prefix_cache.evict_specific_if_unpinned(pbi) {
                self.free_kv_blocks.insert(pbi);
            }
        }
    }

    fn free_kv(&mut self, blocks: &[i32]) {
        for &pb in blocks {
            if !self.prefix_cache.contains_phys(pb) {
                self.free_kv_blocks.insert(pb);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_and_free(
        &mut self,
        tokens: &[u32],
        mm_salt: u64,
        block_table: &[i32],
        n_full: usize,
        mtp_cached: bool,
        snap: Option<PendingGdpSnap>,
        already_pinned_hashes: &[u128],
    ) {
        let to_free = self.prefix_cache.commit_prefix_blocks(
            tokens,
            mm_salt,
            block_table,
            n_full,
            mtp_cached,
            snap,
            already_pinned_hashes,
        );
        for pb in to_free {
            self.free_kv_blocks.insert(pb);
        }
    }

    fn alloc_gdp(&mut self) -> Option<i32> {
        self.free_gdp_slots.pop()
    }

    fn free_gdp(&mut self, slot: i32) {
        self.free_gdp_slots.push(slot);
    }
}

fn ensure_kv_blocks(seq: &mut ActiveSeq, target_tokens: usize, pools: &mut PoolState) -> bool {
    let raw_need = blocks_needed(target_tokens);
    if raw_need > MAX_BLOCKS_PER_SEQ {
        return false;
    }
    if seq.block_table.len() >= raw_need {
        return true;
    }
    let add = raw_need - seq.block_table.len();
    if let Some(extra) = pools.alloc_kv(add) {
        seq.block_table.extend(extra);
        true
    } else {
        false
    }
}

fn emit_tokens(tok: &TekkenTokenizer, seq: &mut ActiveSeq, emitted: &[u32]) -> (usize, bool) {
    let (cnt, fin, _) = emit_tokens_vis(tok, seq, emitted);
    (cnt, fin)
}

fn emit_tokens_vis(
    tok: &TekkenTokenizer,
    seq: &mut ActiveSeq,
    emitted: &[u32],
) -> (usize, bool, bool) {
    let rem = seq.params.max_tokens.saturating_sub(seq.generated);
    let emit_len = emitted.len().min(rem);
    let mut finished = false;
    let mut had_visible = false;
    for &tid in &emitted[..emit_len] {
        seq.generated += 1;
        if tid == tok.eos_id && !seq.params.ignore_eos {
            let tail = seq.dec.flush();
            let (out_txt, sr) = seq.stop_filter.push(&tail);
            let final_txt = if sr.is_some() {
                out_txt
            } else {
                out_txt + &seq.stop_filter.flush()
            };
            if !final_txt.is_empty() {
                had_visible = true;
            }
            let _ = seq.chunk_tx.send(Ok(GenerationChunk {
                text: final_txt,
                token_id: Some(tid),
                finish_reason: Some("stop".into()),
                stop_reason: sr,
                prompt_tokens: seq.prompt_len,
                completion_tokens: seq.generated,
                cached_tokens: seq.cached_tokens,
                top_logprobs: Vec::new(),
            }));
            finished = true;
            break;
        }
        let raw_piece = seq.dec.push_token(tok, tid, true);
        let (piece, matched_stop) = seq.stop_filter.push(&raw_piece);
        let is_last = seq.generated >= seq.params.max_tokens;
        let fr = if matched_stop.is_some() {
            Some("stop".into())
        } else if is_last {
            Some("length".into())
        } else {
            None
        };
        let final_piece = if matched_stop.is_none() && is_last && !seq.stop_filter.is_empty() {
            piece + &seq.stop_filter.flush()
        } else {
            piece
        };
        if !final_piece.is_empty() {
            had_visible = true;
        }
        let ok = seq
            .chunk_tx
            .send(Ok(GenerationChunk {
                text: final_piece,
                token_id: Some(tid),
                finish_reason: fr,
                stop_reason: matched_stop.clone(),
                prompt_tokens: seq.prompt_len,
                completion_tokens: seq.generated,
                cached_tokens: seq.cached_tokens,
                top_logprobs: Vec::new(),
            }))
            .is_ok();
        if !ok || is_last || matched_stop.is_some() {
            finished = true;
            break;
        }
    }
    if finished || seq.generated >= seq.params.max_tokens {
        seq.dead = true;
        finished = true;
    }
    (emit_len, finished, had_visible)
}

#[allow(clippy::too_many_arguments)]
fn run_non_mtp_request(
    model: &mut NemoChonkModel,
    vision: Option<&PixtralVisionEncoder>,
    tok: &TekkenTokenizer,
    vocab_size: usize,
    sub: WorkerSubmit,
) -> Result<(), String> {
    model.drv.ensure_current()?;
    model.reset_sequence_state()?;
    attach_mm_if_needed(model, vision, &sub.mm_images, &sub.prompt_tokens)?;
    let prompt_len = sub.prompt_tokens.len();
    let params = &sub.params;
    let inv_temp = if params.temperature <= 0.0 {
        1.0
    } else {
        1.0 / params.temperature
    };
    let min_p_cutoff = if params.temperature <= 0.0 {
        0.0
    } else if params.min_p > 0.0 {
        params.min_p.max(f32::MIN_POSITIVE).ln()
    } else {
        -24.0
    };
    let mut logits_fallback: Option<Vec<f32>> = None;
    let mut scratch = Vec::with_capacity(256);
    let mut rng = SplitMix64::new(params.seed.unwrap_or_else(fresh_request_seed));
    let mut dec = Utf8TokenDecoder::default();
    let mut stop_filter = StopFilter::new(&params.stop);
    let use_penalties = params.has_penalties();
    let mut tok_counts: HashMap<u32, u32> = if use_penalties {
        let mut m = HashMap::with_capacity(prompt_len + params.max_tokens.min(1024));
        for &t in &sub.prompt_tokens {
            *m.entry(t).or_insert(0) += 1;
        }
        m
    } else {
        HashMap::new()
    };

    let want_zero = sub.allow_zero_max_tokens && params.max_tokens == 0;
    let eff_max = if want_zero {
        0
    } else {
        params
            .max_tokens
            .min(model.kv.max_seq_len.saturating_sub(prompt_len))
            .max(1)
    };

    let mut filtered = if let Some(plp_k) = sub.prompt_logprobs_k {
        let plp_res = model.forward_prefill_with_prompt_logprobs(&sub.prompt_tokens, plp_k);
        model.clear_active_mm_embeds();
        let plp_failed = plp_res.is_err();
        if let Some(tx) = sub.prompt_lp_tx {
            let _ = tx.send(plp_res);
        } else {
            plp_res?;
        }
        if plp_failed {
            return Ok(());
        }
        if want_zero {
            let _ = sub.chunk_tx.send(Ok(GenerationChunk {
                text: String::new(),
                token_id: None,
                finish_reason: Some("length".into()),
                stop_reason: None,
                prompt_tokens: prompt_len,
                completion_tokens: 0,
                cached_tokens: 0,
                top_logprobs: Vec::new(),
            }));
            return Ok(());
        }
        None // Last token logits are already in `lm_logits_f32`!
    } else {
        let r = model.forward_filtered(&sub.prompt_tokens, 0, inv_temp, min_p_cutoff);
        model.clear_active_mm_embeds();
        r?
    };
    let force_full_logits =
        sub.top_logprobs_k > 0 || sub.prompt_logprobs_k.is_some() || use_penalties;
    for (step, pos) in (0..eff_max).zip(prompt_len..) {
        let generated = step + 1;
        let (token_id, top_lp) = if force_full_logits {
            let buf = logits_fallback.get_or_insert_with(|| vec![0.0_f32; vocab_size]);
            model.read_full_logits(buf)?;
            if use_penalties {
                apply_penalties_f32(buf, &tok_counts, params);
            }
            let out = sample_logits_f32(buf, params, &mut rng, &mut scratch, sub.top_logprobs_k);
            let decoded_lp: Vec<(String, f32)> = out
                .top_logprobs
                .into_iter()
                .map(|(tid, lp)| {
                    let mut d = Utf8TokenDecoder::default();
                    let s = d.push_token(tok, tid, true) + &d.flush();
                    (s, lp)
                })
                .collect();
            (out.token_id, decoded_lp)
        } else if let Some(ref f) = filtered {
            (
                sample_from_filtered(f, inv_temp, params, &mut rng, &mut scratch),
                Vec::new(),
            )
        } else {
            let buf = logits_fallback.get_or_insert_with(|| vec![0.0_f32; vocab_size]);
            model.read_full_logits(buf)?;
            (
                sample_logits_f32(buf, params, &mut rng, &mut scratch, 0).token_id,
                Vec::new(),
            )
        };
        if use_penalties {
            *tok_counts.entry(token_id).or_insert(0) += 1;
        }
        if token_id == tok.eos_id && !params.ignore_eos {
            let tail = dec.flush();
            let (out_txt, sr) = stop_filter.push(&tail);
            let final_txt = if sr.is_some() {
                out_txt
            } else {
                out_txt + &stop_filter.flush()
            };
            let _ = sub.chunk_tx.send(Ok(GenerationChunk {
                text: final_txt,
                token_id: Some(token_id),
                finish_reason: Some("stop".into()),
                stop_reason: sr,
                prompt_tokens: prompt_len,
                completion_tokens: generated,
                cached_tokens: 0,
                top_logprobs: top_lp,
            }));
            break;
        }
        let raw_piece = dec.push_token(tok, token_id, true);
        let (piece, matched_stop) = stop_filter.push(&raw_piece);
        let is_last = step + 1 == eff_max;
        let fr = if matched_stop.is_some() {
            Some("stop".into())
        } else if is_last {
            Some("length".into())
        } else {
            None
        };
        let final_piece = if matched_stop.is_none() && is_last && !stop_filter.is_empty() {
            piece + &stop_filter.flush()
        } else {
            piece
        };
        let ok = sub
            .chunk_tx
            .send(Ok(GenerationChunk {
                text: final_piece,
                token_id: Some(token_id),
                finish_reason: fr,
                stop_reason: matched_stop.clone(),
                prompt_tokens: prompt_len,
                completion_tokens: generated,
                cached_tokens: 0,
                top_logprobs: top_lp,
            }))
            .is_ok();
        if !ok || is_last || matched_stop.is_some() {
            break;
        }
        filtered = model.forward_filtered(&[token_id], pos, inv_temp, min_p_cutoff)?;
    }
    Ok(())
}

/// Exact BS=1 fused CUDA-graph screened MTP fast path, with zero-cost mid-generation
/// promotion to continuous batching if a second request arrives!
#[allow(clippy::too_many_arguments)]
fn run_solo_bs1_or_promote(
    model: &mut NemoChonkModel,
    vision: Option<&PixtralVisionEncoder>,
    tok: &TekkenTokenizer,
    vocab_size: usize,
    telemetry: &EngineTelemetry,
    use_block_verif: bool,
    min_prefix_save_tokens: usize,
    pools: &mut PoolState,
    rx: &mpsc::Receiver<WorkerSubmit>,
    pending: &mut VecDeque<WorkerSubmit>,
    sub: WorkerSubmit,
    prefix_match: Option<PrefixMatch>,
) -> Result<Option<ActiveSeq>, String> {
    model.drv.ensure_current()?;
    model.reset_sequence_state()?;
    pools.reset_if_idle();
    let prompt_len = sub.prompt_tokens.len();
    let max_kv_need = blocks_needed(prompt_len + sub.params.max_tokens + 8)
        .min(MAX_BLOCKS_PER_SEQ)
        .min(model.kv.num_kv_blocks);

    let t_solo_start = Instant::now();
    let prof_ttft = profile_ttft_enabled();
    let (hit_tokens, mut prefix_hashes, cached_last_h, cached_mtp_ok, restored_gdp) =
        if let Some(m) = prefix_match {
            let ht = m.hit_tokens();
            let ph = m.block_hashes;
            pools.prefix_cache.pin_hashes(&ph);
            let last_h = ph.last().copied();
            let ring_hit = last_h.and_then(|h| pools.gpu_gdp_ring.get(h));
            let res = if let Some(rs) = ring_hit {
                model.copy_gdp_slot_dtod(rs, 0)
            } else {
                let r = model.restore_gdp_snapshot(0, &m.conv_bytes, &m.ssm_bytes);
                if r.is_ok() {
                    if let Some(h) = last_h {
                        if let Some(rs) = pools.gpu_gdp_ring.alloc_for(h) {
                            let _ = model.copy_gdp_slot_dtod(0, rs);
                        }
                    }
                }
                r
            };
            if let Err(e) = res {
                pools.prefix_cache.unpin_hashes(&ph);
                return Err(e);
            }
            (ht, ph, Some(m.last_hidden_bf16), m.mtp_cached, true)
        } else {
            (0usize, Vec::new(), None, false, false)
        };
    let t_after_gdp = Instant::now();
    let hit_blocks = hit_tokens / KV_BLOCK_SIZE;
    let extra_block_table = match pools.alloc_kv_linear_range(hit_blocks, max_kv_need) {
        Some(v) => v,
        None => {
            pools.prefix_cache.unpin_hashes(&prefix_hashes);
            return Err("out of linear KV blocks for BS=1".to_string());
        }
    };
    let mut block_table = Vec::with_capacity(max_kv_need);
    for b in 0..hit_blocks {
        block_table.push(b as i32);
    }
    block_table.extend(extra_block_table);

    // Reserve slots 0..SOLO_GDP_SLOTS for the BS=1 6-slot rollback-free GDP pool.
    for _ in 0..SOLO_GDP_SLOTS {
        let _ = pools.alloc_gdp();
    }

    let save_boundary = if pools.prefix_cache.is_enabled() {
        choose_prefix_save_boundary(&sub.prompt_tokens, hit_tokens, min_prefix_save_tokens)
    } else {
        None
    };
    let mut stage_gdp_slot = save_boundary.and_then(|_| pools.alloc_gdp());

    telemetry
        .prefix_cache_queries
        .fetch_add(prompt_len as u64, Ordering::Relaxed);
    if hit_tokens > 0 {
        telemetry
            .prefix_cache_hits
            .fetch_add(hit_tokens as u64, Ordering::Relaxed);
        telemetry
            .prefix_cache_last_restored
            .store(hit_tokens as u64, Ordering::Relaxed);
    }
    telemetry
        .forward_tokens_total
        .fetch_add(prompt_len.saturating_sub(hit_tokens).max(1) as u64, Ordering::Relaxed);
    telemetry.forward_steps_total.fetch_add(1, Ordering::Relaxed);

    let params = sub.params.clone();
    let greedy = params.temperature <= 0.0;
    let inv_temp = if greedy {
        1.0
    } else {
        1.0 / params.temperature
    };
    let min_p_cutoff = if greedy {
        0.0
    } else if params.min_p > 0.0 {
        params.min_p.max(f32::MIN_POSITIVE).ln()
    } else {
        -24.0
    };
    let req_seed = params.seed.unwrap_or_else(fresh_request_seed);
    let mut rng = SplitMix64::new(req_seed);
    let mut dec = Utf8TokenDecoder::default();
    let mut stop_filter = StopFilter::new(&params.stop);
    let mut logits_fallback: Option<Vec<f32>> = None;
    let mut scratch = Vec::with_capacity(256);
    let mut generated = 0usize;

    telemetry.num_requests_running.store(1, Ordering::Relaxed);
    telemetry
        .kv_blocks_used
        .store(pools.kv_used(), Ordering::Relaxed);

    let mut mtp_ctrl = DynamicMtpController::new(DynamicMtpConfig {
        max_k: MAX_SPEC_K as i64,
        min_k: 1,
        batch_size_caps: None,
        ema_alpha: 0.25,
        cooldown_steps: 4,
        probe_steps: 8,
        probe_threshold: 0.55,
        hysteresis_margin: 0.02,
        draft_cost_ratio: 0.055,
        verify_cost_ratio: 0.14,
        bs1_verify_cost_ratio: Some(0.028),
        batch_verify_slope: 0.45,
    })
    .expect("valid DynamicMtpConfig");
    mtp_ctrl.current_k = 5;

    if let Err(e) = attach_mm_if_needed(model, vision, &sub.mm_images, &sub.prompt_tokens) {
        if let Some(st) = stage_gdp_slot.take() {
            pools.free_gdp(st);
        }
        pools.commit_and_free(
            &sub.prompt_tokens,
            sub.mm_salt,
            &block_table,
            0,
            false,
            None,
            &prefix_hashes,
        );
        for s in (0..SOLO_GDP_SLOTS as i32).rev() {
            pools.free_gdp(s);
        }
        return Err(e);
    }
    let pf_res = model.forward_prefill_for_mtp_cached(
        &sub.prompt_tokens,
        hit_tokens,
        restored_gdp,
        save_boundary,
        stage_gdp_slot,
        if cached_mtp_ok {
            cached_last_h.as_deref().map(Vec::as_slice)
        } else {
            None
        },
        inv_temp,
        min_p_cutoff,
    );
    model.clear_active_mm_embeds();
    let (pf_filt, staged_save_tokens) = match pf_res {
        Ok(r) => r,
        Err(e) => {
            if let Some(st) = stage_gdp_slot.take() {
                pools.free_gdp(st);
            }
            pools.commit_and_free(
                &sub.prompt_tokens,
                sub.mm_salt,
                &block_table,
                0,
                false,
                None,
                &prefix_hashes,
            );
            for s in (0..SOLO_GDP_SLOTS as i32).rev() {
                pools.free_gdp(s);
            }
            return Err(e);
        }
    };
    let n_full_commit = staged_save_tokens
        .map(|sb| sb / KV_BLOCK_SIZE)
        .unwrap_or(hit_blocks);
    let mut pending_gdp_snap: Option<PendingGdpSnap> = None;
    let mut last_tok = if let Some(ref f) = pf_filt {
        sample_from_filtered(f, inv_temp, &params, &mut rng, &mut scratch)
    } else {
        let buf = logits_fallback.get_or_insert_with(|| vec![0.0_f32; vocab_size]);
        model.read_full_logits(buf)?;
        sample_logits_f32(buf, &params, &mut rng, &mut scratch, 0).token_id
    };
    generated += 1;
    let mut stopped = last_tok == tok.eos_id;
    if stopped {
        let tail = dec.flush();
        let (out_txt, sr) = stop_filter.push(&tail);
        let final_txt = if sr.is_some() {
            out_txt
        } else {
            out_txt + &stop_filter.flush()
        };
        let _ = sub.chunk_tx.send(Ok(GenerationChunk {
            text: final_txt,
            token_id: Some(last_tok),
            finish_reason: Some("stop".into()),
            stop_reason: sr,
            prompt_tokens: prompt_len,
            completion_tokens: generated,
            cached_tokens: hit_tokens,
            top_logprobs: Vec::new(),
        }));
        if let (Some(tc), Some(st_slot)) = (staged_save_tokens, stage_gdp_slot.take()) {
            if let (Ok((cb, sb)), Ok(lh)) = (
                model.read_gdp_snapshot_pinned(st_slot),
                model.read_staged_last_h(),
            ) {
                pending_gdp_snap = Some((tc, cb, sb, lh));
            }
            pools.free_gdp(st_slot);
        } else if let Some(st_slot) = stage_gdp_slot.take() {
            pools.free_gdp(st_slot);
        }
        pools.commit_and_free(
            &sub.prompt_tokens,
            sub.mm_salt,
            &block_table,
            n_full_commit,
            false,
            pending_gdp_snap,
            &prefix_hashes,
        );
        for s in (0..SOLO_GDP_SLOTS as i32).rev() {
            pools.free_gdp(s);
        }
        return Ok(None);
    }
    let mut target_pos = prompt_len;
    let mtp_start_pos = if cached_mtp_ok && hit_tokens > 0 && (prompt_len - hit_tokens) < model.sc.max_t {
        hit_tokens - 1
    } else {
        prompt_len.saturating_sub(model.sc.max_t).max(hit_tokens)
    };
    let raw_piece = dec.push_token(tok, last_tok, true);
    let fast_think_on = std::env::var("AIKO_FAST_THINK_TTFT")
        .ok()
        .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("false"));
    let mut fast_think_tok0: Option<u32> = None;
    let (piece, matched_stop0, send_err_or_stop) = if fast_think_on
        && raw_piece.is_empty()
        && generated < params.max_tokens
        && !params.has_penalties()
        && prompt_len < model.kv.max_seq_len
        && (prompt_len - mtp_start_pos) < model.sc.max_t
    {
        // Silent Token-0 TTFT Fast-Path (100% lossless):
        // When token 0 is `[THINK]` (0 visible text), run one CUDA-graphed M=1 body step + INT6
        // screened LM head to put the first real visible token on the `/v1` wire BEFORE GDP snapshot DMA + MTP prefill!
        let _ = model.wait_aux_copy();
        match model.forward_decode_1_screened(last_tok, prompt_len, inv_temp, min_p_cutoff) {
            Ok(filt1) => {
                let tok1 = if let Some(ref f1) = filt1 {
                    sample_from_filtered(f1, inv_temp, &params, &mut rng, &mut scratch)
                } else {
                    let buf = logits_fallback.get_or_insert_with(|| vec![0.0_f32; vocab_size]);
                    if model.read_full_logits(buf).is_ok() {
                        sample_logits_f32(buf, &params, &mut rng, &mut scratch, 0).token_id
                    } else {
                        tok.eos_id
                    }
                };
                let prev_tok0 = last_tok;
                let _ = model.save_norm_x_row_to_target_hidden(prompt_len - mtp_start_pos);
                let pre_err = sub
                    .chunk_tx
                    .send(Ok(GenerationChunk {
                        text: String::new(),
                        token_id: Some(prev_tok0),
                        finish_reason: None,
                        stop_reason: None,
                        prompt_tokens: prompt_len,
                        completion_tokens: generated,
                        cached_tokens: hit_tokens,
                        top_logprobs: Vec::new(),
                    }))
                    .is_err();
                last_tok = tok1;
                target_pos = prompt_len + 1;
                generated += 1;
                fast_think_tok0 = Some(prev_tok0);
                if last_tok == tok.eos_id {
                    stopped = true;
                    let tail = dec.flush();
                    let (out_txt, sr) = stop_filter.push(&tail);
                    let final_txt = if sr.is_some() {
                        out_txt
                    } else {
                        out_txt + &stop_filter.flush()
                    };
                    let err1 = sub
                        .chunk_tx
                        .send(Ok(GenerationChunk {
                            text: final_txt,
                            token_id: Some(last_tok),
                            finish_reason: Some("stop".into()),
                            stop_reason: sr,
                            prompt_tokens: prompt_len,
                            completion_tokens: generated,
                            cached_tokens: hit_tokens,
                            top_logprobs: Vec::new(),
                        }))
                        .is_err();
                    (String::new(), None, pre_err || err1 || stopped)
                } else {
                    let rp1 = dec.push_token(tok, last_tok, true);
                    let (p1, ms1) = stop_filter.push(&rp1);
                    let err1 = sub
                        .chunk_tx
                        .send(Ok(GenerationChunk {
                            text: p1,
                            token_id: Some(last_tok),
                            finish_reason: ms1.as_ref().map(|_| "stop".into()),
                            stop_reason: ms1.clone(),
                            prompt_tokens: prompt_len,
                            completion_tokens: generated,
                            cached_tokens: hit_tokens,
                            top_logprobs: Vec::new(),
                        }))
                        .is_err();
                    (String::new(), ms1.clone(), pre_err || err1 || ms1.is_some())
                }
            }
            Err(_) => {
                let (p0, ms0) = stop_filter.push(&raw_piece);
                let err0 = sub
                    .chunk_tx
                    .send(Ok(GenerationChunk {
                        text: p0,
                        token_id: Some(last_tok),
                        finish_reason: ms0.as_ref().map(|_| "stop".into()),
                        stop_reason: ms0.clone(),
                        prompt_tokens: prompt_len,
                        completion_tokens: generated,
                        cached_tokens: hit_tokens,
                        top_logprobs: Vec::new(),
                    }))
                    .is_err();
                (String::new(), ms0.clone(), err0 || ms0.is_some())
            }
        }
    } else {
        let (p0, ms0) = stop_filter.push(&raw_piece);
        let err0 = sub
            .chunk_tx
            .send(Ok(GenerationChunk {
                text: p0,
                token_id: Some(last_tok),
                finish_reason: ms0.as_ref().map(|_| "stop".into()),
                stop_reason: ms0.clone(),
                prompt_tokens: prompt_len,
                completion_tokens: generated,
                cached_tokens: hit_tokens,
                top_logprobs: Vec::new(),
            }))
            .is_err();
        (String::new(), ms0.clone(), err0 || ms0.is_some())
    };
    let _ = (&piece, &matched_stop0);

    // First visible token is already on the wire! Now finalize the staged GDP snapshot via pinned DMA
    // and publish the prefix immediately so concurrent arrivals hit it while we decode.
    let t_after_tok0 = Instant::now();
    if let (Some(tc), Some(st_slot)) = (staged_save_tokens, stage_gdp_slot.take()) {
        if let (Ok((cb, sb)), Ok(lh)) = (
            model.read_gdp_snapshot_pinned(st_slot),
            model.read_staged_last_h(),
        ) {
            if let Some(&h) = sub
                .precomputed_hashes
                .get((tc / KV_BLOCK_SIZE).saturating_sub(1))
            {
                if let Some(rs) = pools.gpu_gdp_ring.alloc_for(h) {
                    let _ = model.copy_gdp_slot_dtod(st_slot, rs);
                }
            }
            pending_gdp_snap = Some((tc, cb, sb, lh));
        }
        pools.free_gdp(st_slot);
    } else if let Some(st_slot) = stage_gdp_slot.take() {
        pools.free_gdp(st_slot);
    }
    if send_err_or_stop {
        pools.commit_and_free(
            &sub.prompt_tokens,
            sub.mm_salt,
            &block_table,
            n_full_commit,
            false,
            pending_gdp_snap,
            &prefix_hashes,
        );
        for s in (0..SOLO_GDP_SLOTS as i32).rev() {
            pools.free_gdp(s);
        }
        return Ok(None);
    }
    let mut commit_slot: i32 = 0;
    let mtp_full_covered = hit_tokens == 0 || (cached_mtp_ok && mtp_start_pos <= hit_tokens);
    let mtp_cached_commit = if generated < params.max_tokens && !stopped {
        let ext_toks: Option<Vec<u32>> = fast_think_tok0.map(|t0| {
            let mut v = Vec::with_capacity(sub.prompt_tokens.len() + 1);
            v.extend_from_slice(&sub.prompt_tokens);
            v.push(t0);
            v
        });
        let mtp_prompt = ext_toks.as_deref().unwrap_or(&sub.prompt_tokens);
        let mtp_ok = model.forward_mtp_prefill_screened_at(
            mtp_prompt,
            mtp_start_pos,
            last_tok,
            if greedy { 0.0 } else { params.temperature },
            if greedy { 0.0 } else { params.min_p },
            req_seed as i64,
        );
        if let Err(e) = mtp_ok {
            pools.commit_and_free(
                &sub.prompt_tokens,
                sub.mm_salt,
                &block_table,
                n_full_commit,
                false,
                pending_gdp_snap,
                &prefix_hashes,
            );
            for s in (0..SOLO_GDP_SLOTS as i32).rev() {
                pools.free_gdp(s);
            }
            return Err(e);
        }
        mtp_full_covered && mtp_prompt.len() <= model.sc.max_t + hit_tokens
    } else {
        false
    };
    if prof_ttft {
        let t_after_mtp = Instant::now();
        eprintln!(
            "[aiko-infer][TTFT][solo] gdp_us={} pf_tok0_us={} mtp_pf_us={} hit={hit_tokens} suf={} total_toks={prompt_len}",
            (t_after_gdp - t_solo_start).as_micros(),
            (t_after_tok0 - t_after_gdp).as_micros(),
            (t_after_mtp - t_after_tok0).as_micros(),
            prompt_len.saturating_sub(hit_tokens),
        );
    }
    if pending_gdp_snap.is_some() {
        let (new_pinned, evicted) = pools.prefix_cache.publish_active_prefix(
            &sub.prompt_tokens,
            sub.mm_salt,
            &block_table,
            n_full_commit,
            mtp_cached_commit,
            pending_gdp_snap.take(),
            &prefix_hashes,
        );
        prefix_hashes = new_pinned;
        for pb in evicted {
            pools.free_kv_blocks.insert(pb);
        }
    }

    let mut emitted: Vec<u32> = Vec::with_capacity(6);
    let mut total_drafted = 0usize;
    let mut total_accepted = 0usize;
    let mut total_steps = 0usize;
    let mut sent_finish = false;
    let decode_t0 = Instant::now();

    while generated < params.max_tokens && !stopped {
        // Check if another request arrived; if so, seamlessly promote seq 0 to continuous batching!
        while let Ok(new_req) = rx.try_recv() {
            pending.push_back(new_req);
        }
        if !pending.is_empty() {
            let draft_0 = model.read_last_draft_0()?;
            model.promote_solo_to_batch_slot0()?;
            // Free the 5 unused solo GDP slots; keep `commit_slot` for seq 0!
            for s in 0..SOLO_GDP_SLOTS as i32 {
                if s != commit_slot {
                    pools.free_gdp(s);
                }
            }
            telemetry
                .num_requests_waiting
                .store(pending.len() as u64, Ordering::Relaxed);
            let mut params = sub.params;
            params.max_tokens = params
                .max_tokens
                .min(model.kv.max_seq_len.saturating_sub(prompt_len))
                .max(1);
            return Ok(Some(ActiveSeq {
                prompt_len,
                cached_tokens: hit_tokens,
                prompt_tokens_owned: sub.prompt_tokens,
                mm_salt: sub.mm_salt,
                prefix_hashes,
                pending_gdp_snap,
                mtp_prefill_done: mtp_cached_commit,
                params,
                tok_counts: None,
                stop_filter,
                req_seed,
                rng,
                dec,
                block_table,
                gdp_slot: commit_slot,
                last_tok,
                draft_0,
                target_pos,
                generated,
                mtp_synced: true,
                screened_ok: true,
                greedy,
                chunk_tx: sub.chunk_tx,
                dead: false,
            }));
        }

        let rem = params.max_tokens - generated;
        let max_pos_rem = model.kv.max_seq_len.saturating_sub(target_pos + 1);
        let k = (mtp_ctrl.select_k(1) as usize)
            .min(rem)
            .min(max_pos_rem)
            .min(MAX_SPEC_K);
        if k == 0 {
            break;
        }
        let acc = model.forward_mtp_draft_and_verify_screened(
            last_tok,
            target_pos,
            commit_slot,
            k,
            greedy,
            use_block_verif,
            &mut emitted,
        )?;
        mtp_ctrl.observe(k as i64, acc as i64);
        total_drafted += k;
        total_accepted += acc;
        total_steps += 1;
        telemetry.spec_drafts.fetch_add(1, Ordering::Relaxed);
        telemetry
            .spec_draft_tokens
            .fetch_add(k as u64, Ordering::Relaxed);
        telemetry
            .spec_accepted_tokens
            .fetch_add(acc as u64, Ordering::Relaxed);
        telemetry
            .dynamic_mtp_k
            .store(mtp_ctrl.current_k as u64, Ordering::Relaxed);
        telemetry
            .forward_tokens_total
            .fetch_add((k + 1) as u64, Ordering::Relaxed);
        telemetry.forward_steps_total.fetch_add(1, Ordering::Relaxed);

        let emit_len = emitted.len().min(rem);
        let will_stop = emitted[..emit_len].contains(&tok.eos_id)
            || (generated + emit_len >= params.max_tokens);
        if !will_stop {
            let n_committed = emitted.len();
            commit_slot = acc as i32;
            let update_start = target_pos;
            target_pos += n_committed;
            last_tok = emitted[n_committed - 1];
            model.forward_mtp_update_screened(&emitted, update_start, greedy)?;
        }
        for &tid in &emitted[..emit_len] {
            generated += 1;
            if tid == tok.eos_id {
                let tail = dec.flush();
                let (out_txt, sr) = stop_filter.push(&tail);
                let final_txt = if sr.is_some() {
                    out_txt
                } else {
                    out_txt + &stop_filter.flush()
                };
                let _ = sub.chunk_tx.send(Ok(GenerationChunk {
                    text: final_txt,
                    token_id: Some(tid),
                    finish_reason: Some("stop".into()),
                    stop_reason: sr,
                    prompt_tokens: prompt_len,
                    completion_tokens: generated,
                    cached_tokens: hit_tokens,
                    top_logprobs: Vec::new(),
                }));
                sent_finish = true;
                stopped = true;
                break;
            }
            let raw_piece = dec.push_token(tok, tid, true);
            let (piece, matched_stop) = stop_filter.push(&raw_piece);
            let is_last = generated >= params.max_tokens;
            let fr = if matched_stop.is_some() {
                Some("stop".into())
            } else if is_last {
                Some("length".into())
            } else {
                None
            };
            let final_piece = if matched_stop.is_none() && is_last && !stop_filter.is_empty() {
                piece + &stop_filter.flush()
            } else {
                piece
            };
            let keep = sub
                .chunk_tx
                .send(Ok(GenerationChunk {
                    text: final_piece,
                    token_id: Some(tid),
                    finish_reason: fr,
                    stop_reason: matched_stop.clone(),
                    prompt_tokens: prompt_len,
                    completion_tokens: generated,
                    cached_tokens: hit_tokens,
                    top_logprobs: Vec::new(),
                }))
                .is_ok();
            if is_last || !keep || matched_stop.is_some() {
                sent_finish = true;
                stopped = true;
                break;
            }
        }
    }
    if !sent_finish {
        let tail = dec.flush();
        let (out_txt, sr) = stop_filter.push(&tail);
        let final_txt = if sr.is_some() {
            out_txt
        } else {
            out_txt + &stop_filter.flush()
        };
        let _ = sub.chunk_tx.send(Ok(GenerationChunk {
            text: final_txt,
            token_id: None,
            finish_reason: Some(if sr.is_some() { "stop" } else { "length" }.into()),
            stop_reason: sr,
            prompt_tokens: prompt_len,
            completion_tokens: generated,
            cached_tokens: hit_tokens,
            top_logprobs: Vec::new(),
        }));
    }
    if total_steps > 0 {
        let elapsed_ms = decode_t0.elapsed().as_secs_f64() * 1000.0;
        let rate = 100.0 * (total_accepted as f64) / (total_drafted.max(1) as f64);
        let avg_tok = (total_accepted + total_steps) as f64 / (total_steps as f64);
        let avg_step_ms = elapsed_ms / (total_steps as f64);
        eprintln!(
            "[aiko-infer][MTP-SCR] steps={total_steps} drafted={total_drafted} accepted={total_accepted} ({rate:.1}%), avg_tok/step={avg_tok:.2}, avg_step_ms={avg_step_ms:.2}, final_k={}, bv={use_block_verif}, cached={hit_tokens}",
            mtp_ctrl.current_k
        );
    }
    pools.commit_and_free(
        &sub.prompt_tokens,
        sub.mm_salt,
        &block_table,
        n_full_commit,
        mtp_cached_commit,
        pending_gdp_snap,
        &prefix_hashes,
    );
    for s in 0..SOLO_GDP_SLOTS as i32 {
        pools.free_gdp(s);
    }
    Ok(None)
}

/// Exact BS=1 DFlash-2 parallel block speculative decoding loop (`block_size=16`, `K=15` on NemoChonk).
#[allow(clippy::too_many_arguments)]
fn run_solo_dflash2_bs1(
    model: &mut NemoChonkModel,
    tok: &TekkenTokenizer,
    vocab_size: usize,
    telemetry: &EngineTelemetry,
    pools: &mut PoolState,
    sub: WorkerSubmit,
) -> Result<(), String> {
    model.drv.ensure_current()?;
    model.reset_sequence_state()?;
    pools.reset_if_idle();
    let (blk, k_steps) = {
        let df = model.dflash.as_ref().expect("dflash loaded");
        (df.block_size(), df.num_spec_tokens())
    };
    let prompt_len = sub.prompt_tokens.len();
    let params = sub.params.clone();
    let greedy = params.temperature <= 0.0;
    let inv_temp = if greedy { 1.0 } else { 1.0 / params.temperature };
    let min_p_cutoff = if greedy {
        0.0
    } else if params.min_p > 0.0 {
        params.min_p.max(f32::MIN_POSITIVE).ln()
    } else {
        -24.0
    };
    let req_seed = params.seed.unwrap_or_else(fresh_request_seed);
    let mut rng = SplitMix64::new(req_seed);
    let mut dec = Utf8TokenDecoder::default();
    let mut stop_filter = StopFilter::new(&params.stop);
    let mut logits_fallback: Option<Vec<f32>> = None;
    let mut scratch = Vec::with_capacity(256);

    let max_kv_need = blocks_needed(prompt_len + params.max_tokens + blk + 8)
        .min(MAX_BLOCKS_PER_SEQ)
        .min(model.kv.num_kv_blocks);
    let block_table = pools
        .alloc_kv_linear_range(0, max_kv_need)
        .ok_or_else(|| "out of linear KV blocks for DFlash-2 BS=1".to_string())?;
    let mut gdp_slots = Vec::with_capacity(blk);
    for _ in 0..blk {
        let Some(sl) = pools.alloc_gdp() else {
            for s in gdp_slots.drain(..) {
                pools.free_gdp(s);
            }
            pools.free_kv(&block_table);
            return Err("out of GDP rollback slots for DFlash-2 BS=1".to_string());
        };
        gdp_slots.push(sl);
    }
    let cleanup = |pools: &mut PoolState, bt: &[i32], gs: &[i32]| {
        pools.free_kv(bt);
        for &s in gs {
            pools.free_gdp(s);
        }
    };

    telemetry.num_requests_running.store(1, Ordering::Relaxed);
    telemetry
        .kv_blocks_used
        .store(pools.kv_used(), Ordering::Relaxed);
    let pf_filt = match model.forward_prefill_for_dflash2(&sub.prompt_tokens, inv_temp, min_p_cutoff) {
        Ok(f) => f,
        Err(e) => {
            cleanup(pools, &block_table, &gdp_slots);
            return Err(e);
        }
    };
    let mut last_tok = if let Some(ref f) = pf_filt {
        sample_from_filtered(f, inv_temp, &params, &mut rng, &mut scratch)
    } else {
        let buf = logits_fallback.get_or_insert_with(|| vec![0.0_f32; vocab_size]);
        model.read_full_logits(buf)?;
        sample_logits_f32(buf, &params, &mut rng, &mut scratch, 0).token_id
    };
    let mut generated = 1usize;
    if last_tok == tok.eos_id {
        let final_txt = dec.flush() + &stop_filter.flush();
        let _ = sub.chunk_tx.send(Ok(GenerationChunk {
            text: final_txt,
            token_id: Some(last_tok),
            finish_reason: Some("stop".into()),
            stop_reason: None,
            prompt_tokens: prompt_len,
            completion_tokens: generated,
            cached_tokens: 0,
            top_logprobs: Vec::new(),
        }));
        cleanup(pools, &block_table, &gdp_slots);
        return Ok(());
    }
    let raw_piece = dec.push_token(tok, last_tok, true);
    let (piece, matched_stop0) = stop_filter.push(&raw_piece);
    if sub
        .chunk_tx
        .send(Ok(GenerationChunk {
            text: piece,
            token_id: Some(last_tok),
            finish_reason: matched_stop0.as_ref().map(|_| "stop".into()),
            stop_reason: matched_stop0.clone(),
            prompt_tokens: prompt_len,
            completion_tokens: generated,
            cached_tokens: 0,
            top_logprobs: Vec::new(),
        }))
        .is_err()
        || matched_stop0.is_some()
        || generated >= params.max_tokens
    {
        cleanup(pools, &block_table, &gdp_slots);
        return Ok(());
    }

    let mut target_pos = prompt_len;
    let mut commit_slot = gdp_slots[0];
    let mut step_slots = Vec::with_capacity(blk);
    let mut emitted = Vec::with_capacity(blk);
    let mut total_drafted = 0usize;
    let mut total_accepted = 0usize;
    let mut total_steps = 0usize;
    let mut sent_finish = false;
    let decode_t0 = Instant::now();
    let df_max_ctx = model.dflash.as_ref().unwrap().total_kv_slots;

    while generated < params.max_tokens && target_pos + blk <= df_max_ctx {
        step_slots.clear();
        step_slots.push(commit_slot);
        for &sl in &gdp_slots {
            if sl != commit_slot && step_slots.len() < blk {
                step_slots.push(sl);
            }
        }
        let acc = model.forward_dflash2_draft_and_verify_bs1(
            last_tok,
            target_pos,
            commit_slot,
            &step_slots,
            &block_table,
            if greedy { 0.0 } else { params.temperature },
            if greedy { 0.0 } else { params.min_p },
            req_seed,
            &mut emitted,
        )?;
        total_drafted += k_steps;
        total_accepted += acc;
        total_steps += 1;
        telemetry.spec_drafts.fetch_add(1, Ordering::Relaxed);
        telemetry
            .spec_draft_tokens
            .fetch_add(k_steps as u64, Ordering::Relaxed);
        telemetry
            .spec_accepted_tokens
            .fetch_add(acc as u64, Ordering::Relaxed);
        telemetry
            .dynamic_mtp_k
            .store(k_steps as u64, Ordering::Relaxed);
        telemetry
            .forward_tokens_total
            .fetch_add((k_steps + 1) as u64, Ordering::Relaxed);
        telemetry.forward_steps_total.fetch_add(1, Ordering::Relaxed);

        let rem = params.max_tokens - generated;
        let emit_len = emitted.len().min(rem);
        let mut stopped = false;
        for &tid in &emitted[..emit_len] {
            generated += 1;
            if tid == tok.eos_id {
                let tail = dec.flush();
                let (out_txt, sr) = stop_filter.push(&tail);
                let final_txt = if sr.is_some() {
                    out_txt
                } else {
                    out_txt + &stop_filter.flush()
                };
                let _ = sub.chunk_tx.send(Ok(GenerationChunk {
                    text: final_txt,
                    token_id: Some(tid),
                    finish_reason: Some("stop".into()),
                    stop_reason: sr,
                    prompt_tokens: prompt_len,
                    completion_tokens: generated,
                    cached_tokens: 0,
                    top_logprobs: Vec::new(),
                }));
                sent_finish = true;
                stopped = true;
                break;
            }
            let raw_piece = dec.push_token(tok, tid, true);
            let (piece, matched_stop) = stop_filter.push(&raw_piece);
            let is_last = generated >= params.max_tokens;
            let fr = if matched_stop.is_some() {
                Some("stop".into())
            } else if is_last {
                Some("length".into())
            } else {
                None
            };
            let final_piece = if matched_stop.is_none() && is_last && !stop_filter.is_empty() {
                piece + &stop_filter.flush()
            } else {
                piece
            };
            let keep = sub
                .chunk_tx
                .send(Ok(GenerationChunk {
                    text: final_piece,
                    token_id: Some(tid),
                    finish_reason: fr,
                    stop_reason: matched_stop.clone(),
                    prompt_tokens: prompt_len,
                    completion_tokens: generated,
                    cached_tokens: 0,
                    top_logprobs: Vec::new(),
                }))
                .is_ok();
            if is_last || !keep || matched_stop.is_some() {
                sent_finish = true;
                stopped = true;
                break;
            }
        }
        if stopped {
            break;
        }
        let n_committed = emitted.len();
        commit_slot = step_slots[acc];
        target_pos += n_committed;
        last_tok = emitted[n_committed - 1];
    }
    if !sent_finish {
        let final_txt = dec.flush() + &stop_filter.flush();
        let _ = sub.chunk_tx.send(Ok(GenerationChunk {
            text: final_txt,
            token_id: None,
            finish_reason: Some("length".into()),
            stop_reason: None,
            prompt_tokens: prompt_len,
            completion_tokens: generated,
            cached_tokens: 0,
            top_logprobs: Vec::new(),
        }));
    }
    if total_steps > 0 {
        let elapsed_ms = decode_t0.elapsed().as_secs_f64() * 1000.0;
        let rate = 100.0 * (total_accepted as f64) / (total_drafted.max(1) as f64);
        let avg_tok = (total_accepted + total_steps) as f64 / (total_steps as f64);
        let avg_step_ms = elapsed_ms / (total_steps as f64);
        eprintln!(
            "[aiko-infer][DFlash-2] steps={total_steps} drafted={total_drafted} accepted={total_accepted} ({rate:.1}%), avg_tok/step={avg_tok:.2}, avg_step_ms={avg_step_ms:.2}, K={k_steps}"
        );
    }
    cleanup(pools, &block_table, &gdp_slots);
    Ok(())
}

#[cfg(windows)]
fn boost_gpu_worker_priority() {
    extern "system" {
        fn GetCurrentThread() -> *mut std::ffi::c_void;
        fn SetThreadPriority(h_thread: *mut std::ffi::c_void, priority: i32) -> i32;
    }
    const THREAD_PRIORITY_ABOVE_NORMAL: i32 = 1;
    unsafe {
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
    }
}

#[cfg(not(windows))]
fn boost_gpu_worker_priority() {}

fn gpu_worker_loop(
    mut model: NemoChonkModel,
    vision: Option<Arc<PixtralVisionEncoder>>,
    tok: Arc<TekkenTokenizer>,
    vocab_size: usize,
    disable_mtp: bool,
    telemetry: Arc<EngineTelemetry>,
    rx: mpsc::Receiver<WorkerSubmit>,
) {
    boost_gpu_worker_priority();
    let use_block_verif = std::env::var("AIKO_MTP_BLOCK_VERIF")
        .ok()
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true);
    let batch_k_bs2: usize = std::env::var("AIKO_BATCH_K_BS2")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let batch_k_bs4: usize = std::env::var("AIKO_BATCH_K_BS4")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let batch_k_bs8: usize = std::env::var("AIKO_BATCH_K_BS8")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let min_prefix_save_tokens = prefix_save_min_tokens();
    let mut bs1_paged_mtp_ctrl = DynamicMtpController::new(DynamicMtpConfig {
        max_k: MAX_SPEC_K as i64,
        min_k: 1,
        batch_size_caps: None,
        ema_alpha: 0.25,
        cooldown_steps: 4,
        probe_steps: 8,
        probe_threshold: 0.55,
        hysteresis_margin: 0.02,
        draft_cost_ratio: 0.055,
        verify_cost_ratio: 0.14,
        bs1_verify_cost_ratio: Some(0.028),
        batch_verify_slope: 0.45,
    })
    .expect("valid bs1 DynamicMtpConfig");
    bs1_paged_mtp_ctrl.current_k = 4;
    let mut bs2_mtp_ctrl = DynamicMtpController::new(DynamicMtpConfig {
        max_k: 3,
        min_k: 1,
        batch_size_caps: None,
        ema_alpha: 0.25,
        cooldown_steps: 4,
        probe_steps: 20,
        probe_threshold: 0.40,
        hysteresis_margin: 0.03,
        draft_cost_ratio: 0.06,
        verify_cost_ratio: 0.14,
        bs1_verify_cost_ratio: None,
        batch_verify_slope: 0.0,
    })
    .expect("valid bs2 DynamicMtpConfig");
    let mut pools = PoolState::new(model.kv.num_kv_blocks);
    let mut pending: VecDeque<WorkerSubmit> = VecDeque::new();
    let mut active: Vec<ActiveSeq> = Vec::new();
    let mut scratch: Vec<(f32, u32)> = Vec::with_capacity(256);
    let mut logits_fallback: Option<Vec<f32>> = None;
    let mut bt_dirty = true;
    let mut dev_draft0_ready = false;

    loop {
        if active.is_empty() && pending.is_empty() {
            telemetry.num_requests_running.store(0, Ordering::Relaxed);
            telemetry.num_requests_waiting.store(0, Ordering::Relaxed);
            telemetry
                .kv_blocks_used
                .store(pools.kv_used(), Ordering::Relaxed);
            let (_, kv_only_b) = model.kv.total_vram_bytes();
            let blk_b = if model.kv.num_kv_blocks > 0 {
                kv_only_b / (model.kv.num_kv_blocks as u64)
            } else {
                0
            };
            telemetry
                .prefix_cache_parked
                .store(pools.prefix_cache.gdp_snap_count() as u64, Ordering::Relaxed);
            telemetry
                .prefix_cache_bytes
                .store(pools.prefix_cache.total_parked_bytes(blk_b), Ordering::Relaxed);
            telemetry
                .prefix_cache_evictions
                .store(pools.prefix_cache.eviction_count(), Ordering::Relaxed);
            match rx.recv() {
                Ok(sub) => {
                    pending.push_back(sub);
                }
                Err(_) => break,
            }
        }
        while let Ok(sub) = rx.try_recv() {
            pending.push_back(sub);
        }

        // Serialize solo-only requests (prompt_logprobs, top_logprobs, max_tokens=0, penalties)
        // whenever `active` is idle, regardless of how many requests are queued in `pending`.
        if active.is_empty() && pending.front().is_some_and(requires_non_mtp_solo) {
            let sub = pending.pop_front().unwrap();
            sub.chunk_tx.mark_admitted();
            pools.invalidate_linear_prefix_range(non_mtp_blocks_needed(
                &sub,
                model.kv.num_kv_blocks,
            ));
            let tx_err = sub.chunk_tx.clone();
            if let Err(e) =
                run_non_mtp_request(&mut model, vision.as_deref(), &tok, vocab_size, sub)
            {
                let _ = tx_err.send(Err(e));
            }
            pools.reset_if_idle();
            continue;
        }

        // Fast solo BS=1 path (zero overhead, seamless promotion if a 2nd request arrives!)
        if active.is_empty() && pending.len() == 1 {
            let sub = pending.pop_front().unwrap();
            let df_ok = !disable_mtp
                && sub.top_logprobs_k == 0
                && sub.prompt_logprobs_k.is_none()
                && !sub.allow_zero_max_tokens
                && sub.mm_images.is_empty()
                && sub.params.max_tokens > 1
                && !sub.params.has_penalties()
                && !sub.params.ignore_eos
                && (sub.params.temperature <= 0.0
                    || (sub.params.top_p >= 1.0 && sub.params.top_k <= 0))
                && model.dflash.as_ref().is_some_and(|df| {
                    sub.prompt_tokens.len() + sub.params.max_tokens + df.block_size() + 8
                        <= df.total_kv_slots
                        && blocks_needed(sub.prompt_tokens.len() + sub.params.max_tokens + df.block_size() + 8)
                            <= model.kv.num_kv_blocks
                });
            if df_ok {
                sub.chunk_tx.mark_admitted();
                let df_need = blocks_needed(
                    sub.prompt_tokens.len()
                        + sub.params.max_tokens
                        + model.dflash.as_ref().unwrap().block_size()
                        + 8,
                )
                .min(model.kv.num_kv_blocks);
                pools.invalidate_linear_prefix_range(df_need);
                let tx_err = sub.chunk_tx.clone();
                if let Err(e) =
                    run_solo_dflash2_bs1(&mut model, &tok, vocab_size, &telemetry, &mut pools, sub)
                {
                    let _ = tx_err.send(Err(e));
                }
                pools.reset_if_idle();
                continue;
            }
            let use_scr = model.has_screened_lm_head() && is_screened_compatible(&sub.params);
            let use_solo_mtp = !disable_mtp
                && sub.top_logprobs_k == 0
                && sub.prompt_logprobs_k.is_none()
                && !sub.allow_zero_max_tokens
                && model.w.mtp.is_some()
                && sub.params.max_tokens > 1
                && use_scr;
            if use_solo_mtp {
                let pmatch = pools.prefix_cache.match_prefix_hashed(
                    &sub.prompt_tokens,
                    sub.mm_salt,
                    &sub.precomputed_hashes,
                );
                let max_kv_need = blocks_needed(sub.prompt_tokens.len() + sub.params.max_tokens + 8)
                    .min(MAX_BLOCKS_PER_SEQ)
                    .min(model.kv.num_kv_blocks);
                let can_solo = match &pmatch {
                    Some(m) => {
                        m.is_linear()
                            && (m.hit_blocks.len()..max_kv_need).all(|pb| {
                                let pbi = pb as i32;
                                pools.free_kv_blocks.contains(&pbi)
                                    || (pools.prefix_cache.contains_phys(pbi)
                                        && !pools.prefix_cache.is_phys_pinned(pbi))
                            })
                    }
                    None => pools.prefix_cache.is_empty(),
                };
                if can_solo {
                    sub.chunk_tx.mark_admitted();
                    match run_solo_bs1_or_promote(
                        &mut model,
                        vision.as_deref(),
                        &tok,
                        vocab_size,
                        &telemetry,
                        use_block_verif,
                        min_prefix_save_tokens,
                        &mut pools,
                        &rx,
                        &mut pending,
                        sub,
                        pmatch,
                    ) {
                        Ok(Some(promoted)) => {
                            active.push(promoted);
                            bt_dirty = true;
                            dev_draft0_ready = false;
                        }
                        Ok(None) => continue,
                        Err(e) => {
                            eprintln!("[aiko-infer] solo BS=1 error: {e}");
                            pools.reset_if_idle();
                            continue;
                        }
                    }
                } else {
                    pending.push_front(sub);
                }
            } else if sub.top_logprobs_k > 0
                || sub.prompt_logprobs_k.is_some()
                || sub.allow_zero_max_tokens
            {
                sub.chunk_tx.mark_admitted();
                pools.invalidate_linear_prefix_range(non_mtp_blocks_needed(
                    &sub,
                    model.kv.num_kv_blocks,
                ));
                let tx_err = sub.chunk_tx.clone();
                if let Err(e) =
                    run_non_mtp_request(&mut model, vision.as_deref(), &tok, vocab_size, sub)
                {
                    let _ = tx_err.send(Err(e));
                }
                pools.reset_if_idle();
                continue;
            } else {
                // Route disable_mtp, max_tokens <= 1, penalties, and non-screened requests through
                // continuous batching so prefix cache is preserved and concurrent arrivals never stall!
                pending.push_front(sub);
            }
        }

        // ---- Continuous Batching Prefill-First Admission ----
        // Drain & prefill ALL ready pending prompts (across multiple chunks if > max_t)
        // BEFORE stepping decode, eliminating wasted intermediate decode steps on burst arrivals.
        if active.is_empty() {
            pools.reset_if_idle();
            bt_dirty = true;
        }
        while !pending.is_empty() && active.len() < MAX_BATCH_SEQS {
            while let Ok(sub) = rx.try_recv() {
                pending.push_back(sub);
            }
            let mut newly_admitted: Vec<(WorkerSubmit, Option<PrefixMatch>)> = Vec::new();
            let mut admit_tok_sum = 0usize;
            while active.len() + newly_admitted.len() < MAX_BATCH_SEQS && !pending.is_empty() {
                if requires_non_mtp_solo(pending.front().unwrap()) {
                    break; // Wait for `active` to drain, then run solo via `run_non_mtp_request`
                }
                let front_has_mm = !pending.front().unwrap().mm_images.is_empty();
                let front_len = pending.front().unwrap().prompt_tokens.len();
                let need_blks = blocks_needed(front_len + 8);
                if pools.total_available_for_alloc() < need_blks || pools.free_gdp_slots.is_empty()
                {
                    break;
                }
                let front_pm = {
                    let fp = pending.front().unwrap();
                    pools.prefix_cache.match_prefix_hashed(
                        &fp.prompt_tokens,
                        fp.mm_salt,
                        &fp.precomputed_hashes,
                    )
                };
                let hit_toks = front_pm.as_ref().map(|m| m.hit_tokens()).unwrap_or(0);
                let eff_suffix = front_len.saturating_sub(hit_toks);

                if front_has_mm {
                    if newly_admitted.is_empty() {
                        newly_admitted.push((pending.pop_front().unwrap(), front_pm));
                    }
                    break;
                }
                if !newly_admitted.is_empty() && !newly_admitted[0].0.mm_images.is_empty() {
                    break;
                }
                // Cold shared-prefix burst: admit the first prompt solo so it publishes its shared
                // prefix right after token 0, letting pending[1..N] hit it as one packed suffix batch!
                if newly_admitted.is_empty()
                    && active.is_empty()
                    && front_pm.is_none()
                    && front_len >= min_prefix_save_tokens
                    && pending.len() >= 2
                    && pools.prefix_cache.is_enabled()
                    && pending[1].mm_salt == pending[0].mm_salt
                    && common_prefix_len(&pending[0].prompt_tokens, &pending[1].prompt_tokens)
                        >= min_prefix_save_tokens
                {
                    newly_admitted.push((pending.pop_front().unwrap(), None));
                    break;
                }
                if eff_suffix > model.sc.max_t || front_len > MAX_BLOCKS_PER_SEQ * KV_BLOCK_SIZE {
                    if newly_admitted.is_empty() {
                        newly_admitted.push((pending.pop_front().unwrap(), front_pm));
                    }
                    break;
                }
                if !newly_admitted.is_empty()
                    && (admit_tok_sum + eff_suffix > model.sc.max_t || eff_suffix > 2048)
                {
                    break;
                }
                if !newly_admitted.is_empty() {
                    let first_hit = newly_admitted[0]
                        .1
                        .as_ref()
                        .map(|m| m.hit_tokens())
                        .unwrap_or(0);
                    if newly_admitted[0].0.prompt_tokens.len().saturating_sub(first_hit) > 2048 {
                        break;
                    }
                }
                let sub = pending.pop_front().unwrap();
                admit_tok_sum += eff_suffix;
                newly_admitted.push((sub, front_pm));
                if eff_suffix > 2048 {
                    break;
                }
            }
            if newly_admitted.is_empty() {
                break;
            }
            if let Err(e) = model.drv.ensure_current() {
                for (s, _) in newly_admitted {
                    let _ = s.chunk_tx.send(Err(e.clone()));
                }
                break;
            }
            let mut adm_blocks: Vec<Vec<i32>> = Vec::with_capacity(newly_admitted.len());
            let mut adm_gdp: Vec<i32> = Vec::with_capacity(newly_admitted.len());
            let mut adm_ok: Vec<WorkerSubmit> = Vec::with_capacity(newly_admitted.len());
            let mut adm_pmatch: Vec<Option<PrefixMatch>> = Vec::with_capacity(newly_admitted.len());
            let mut adm_hashes: Vec<Vec<u128>> = Vec::with_capacity(newly_admitted.len());
            for (s, pm) in newly_admitted {
                s.chunk_tx.mark_admitted();
                let nb = blocks_needed(s.prompt_tokens.len() + 8);
                let (hit_blks, phashes, extra_nb) = if let Some(ref m) = pm {
                    (
                        m.hit_blocks.clone(),
                        m.block_hashes.clone(),
                        nb.saturating_sub(m.hit_blocks.len()),
                    )
                } else {
                    (Vec::new(), Vec::new(), nb)
                };
                if !phashes.is_empty() {
                    pools.prefix_cache.pin_hashes(&phashes);
                }
                if let (Some(extra_bt), Some(gs)) = (pools.alloc_kv(extra_nb), pools.alloc_gdp()) {
                    let gdp_res = if let Some(ref m) = pm {
                        let last_h = phashes.last().copied();
                        if let Some(rs) = last_h.and_then(|h| pools.gpu_gdp_ring.get(h)) {
                            model.copy_gdp_slot_dtod(rs, gs)
                        } else {
                            let r = model.restore_gdp_snapshot(gs, &m.conv_bytes, &m.ssm_bytes);
                            if r.is_ok() {
                                if let Some(h) = last_h {
                                    if let Some(rs) = pools.gpu_gdp_ring.alloc_for(h) {
                                        let _ = model.copy_gdp_slot_dtod(gs, rs);
                                    }
                                }
                            }
                            r
                        }
                    } else {
                        // Cold paged prefill passes `has_init = 0` on chunk 0, overwriting `gs`
                        // directly from register 0.0f without reading prior conv/SSM state.
                        Ok(())
                    };
                    if let Err(e) = gdp_res {
                        pools.prefix_cache.unpin_hashes(&phashes);
                        pools.free_kv(&extra_bt);
                        pools.free_gdp(gs);
                        let _ = s.chunk_tx.send(Err(e));
                        continue;
                    }
                    let mut bt = hit_blks;
                    bt.extend(extra_bt);
                    adm_blocks.push(bt);
                    adm_gdp.push(gs);
                    adm_hashes.push(phashes);
                    adm_pmatch.push(pm);
                    adm_ok.push(s);
                } else {
                    pools.prefix_cache.unpin_hashes(&phashes);
                    pending.push_front(s);
                }
            }
            if adm_ok.is_empty() {
                break;
            }
            let total_expected_bs = active.len() + adm_ok.len() + pending.len();
            let eff_mtp_toks: usize = adm_ok
                .iter()
                .zip(adm_pmatch.iter())
                .map(|(s, pm)| {
                    let ht = pm.as_ref().map(|m| m.hit_tokens()).unwrap_or(0);
                    let extra = usize::from(pm.as_ref().is_some_and(|m| m.mtp_cached && ht > 0));
                    s.prompt_tokens.len().saturating_sub(ht) + extra
                })
                .sum();
            let all_short = adm_ok.len() == 1
                || (adm_ok
                    .iter()
                    .zip(adm_pmatch.iter())
                    .all(|(s, pm)| {
                        let ht = pm.as_ref().map(|m| m.hit_tokens()).unwrap_or(0);
                        s.prompt_tokens.len().saturating_sub(ht) <= 2048
                    })
                    && eff_mtp_toks <= model.sc.max_t);
            let can_mtp_pf = !disable_mtp
                && model.w.mtp.is_some()
                && model.has_screened_lm_head()
                && adm_ok.len() <= 32
                && total_expected_bs <= 32
                && all_short
                && adm_ok
                    .iter()
                    .all(|s| is_screened_compatible(&s.params) && s.top_logprobs_k == 0);
            for (s, pm) in adm_ok.iter().zip(adm_pmatch.iter()) {
                let hit_toks = pm.as_ref().map_or(0, |m| m.hit_tokens());
                telemetry
                    .prefix_cache_queries
                    .fetch_add(s.prompt_tokens.len() as u64, Ordering::Relaxed);
                if hit_toks > 0 {
                    telemetry
                        .prefix_cache_hits
                        .fetch_add(hit_toks as u64, Ordering::Relaxed);
                    telemetry
                        .prefix_cache_last_restored
                        .store(hit_toks as u64, Ordering::Relaxed);
                }
                telemetry.forward_tokens_total.fetch_add(
                    s.prompt_tokens.len().saturating_sub(hit_toks).max(1) as u64,
                    Ordering::Relaxed,
                );
            }
            telemetry.forward_steps_total.fetch_add(1, Ordering::Relaxed);
            let mut single_stage_slot: Option<i32> = None;
            let pf_reqs: Vec<PagedPrefillReq<'_>> = adm_ok
                .iter()
                .zip(adm_blocks.iter())
                .zip(adm_gdp.iter())
                .zip(adm_pmatch.iter())
                .map(|(((s, bt), &gs), pm)| {
                    let hit_tokens = pm.as_ref().map(|m| m.hit_tokens()).unwrap_or(0);
                    let save_boundary = if adm_ok.len() == 1 && pools.prefix_cache.is_enabled() {
                        choose_prefix_save_boundary(
                            &s.prompt_tokens,
                            hit_tokens,
                            min_prefix_save_tokens,
                        )
                    } else {
                        None
                    };
                    let stage_gdp_slot = if save_boundary.is_some() {
                        single_stage_slot = pools.alloc_gdp();
                        single_stage_slot
                    } else {
                        None
                    };
                    let cached_last_h = pm.as_ref().and_then(|m| {
                        if m.mtp_cached {
                            Some(m.last_hidden_bf16.as_slice())
                        } else {
                            None
                        }
                    });
                    PagedPrefillReq {
                        prompt_tokens: &s.prompt_tokens,
                        block_table: bt.as_slice(),
                        gdp_slot: gs,
                        start_pos: hit_tokens,
                        has_init_first: pm.is_some(),
                        save_boundary,
                        stage_gdp_slot,
                        cached_last_h,
                        inv_temp: if s.params.temperature <= 0.0 {
                            1.0
                        } else {
                            1.0 / s.params.temperature
                        },
                        min_p_cutoff: if s.params.has_penalties() || s.top_logprobs_k > 0 {
                            -100.0
                        } else if s.params.temperature <= 0.0 {
                            0.0
                        } else if s.params.min_p > 0.0 {
                            s.params.min_p.max(f32::MIN_POSITIVE).ln()
                        } else {
                            -24.0
                        },
                    }
                })
                .collect();
            let mm_attach_res = if adm_ok.len() == 1 && !adm_ok[0].mm_images.is_empty() {
                attach_mm_if_needed(
                    &mut model,
                    vision.as_deref(),
                    &adm_ok[0].mm_images,
                    &adm_ok[0].prompt_tokens,
                )
            } else {
                model.clear_active_mm_embeds();
                Ok(())
            };
            let pf_res = match mm_attach_res {
                Ok(()) => model.forward_prefill_paged_batch(&pf_reqs, can_mtp_pf),
                Err(e) => Err(e),
            };
            model.clear_active_mm_embeds();
            match pf_res {
                Ok(pf_outs) => {
                    let mut first_toks = Vec::with_capacity(adm_ok.len());
                    let mut rngs = Vec::with_capacity(adm_ok.len());
                    let mut seeds = Vec::with_capacity(adm_ok.len());
                    for (i, (sub, out)) in adm_ok.iter().zip(pf_outs.iter()).enumerate() {
                        let seed = sub.params.seed.unwrap_or_else(fresh_request_seed);
                        let mut rng = SplitMix64::new(seed);
                        let inv_temp = pf_reqs[i].inv_temp;
                        let use_pen = sub.params.has_penalties();
                        let uniform_ok = i == 0
                            || (sub.params.temperature == adm_ok[0].params.temperature
                                && sub.params.min_p == adm_ok[0].params.min_p);
                        let tok0 = if let (false, true, Some(filt)) =
                            (use_pen, uniform_ok, out.filtered.as_ref())
                        {
                            sample_from_filtered(
                                filt,
                                inv_temp,
                                &sub.params,
                                &mut rng,
                                &mut scratch,
                            )
                        } else {
                            let buf =
                                logits_fallback.get_or_insert_with(|| vec![0.0_f32; vocab_size]);
                            if model.read_logits_row(i, buf).is_ok() {
                                if use_pen {
                                    let mut tc: HashMap<u32, u32> =
                                        HashMap::with_capacity(sub.prompt_tokens.len().min(4096));
                                    for &t in &sub.prompt_tokens {
                                        *tc.entry(t).or_insert(0) += 1;
                                    }
                                    apply_penalties_f32(buf, &tc, &sub.params);
                                }
                                sample_logits_f32(buf, &sub.params, &mut rng, &mut scratch, 0)
                                    .token_id
                            } else {
                                tok.eos_id
                            }
                        };
                        first_toks.push(tok0);
                        rngs.push(rng);
                        seeds.push(seed);
                    }
                    // Emit token 0 immediately (fast TTFT) and keep only surviving prompts for MTP prefill.
                    let mut survivors: Vec<(ActiveSeq, usize, usize)> = Vec::new();
                    let mut rng_iter = rngs.into_iter();
                    let mut hash_iter = adm_hashes.into_iter();
                    let mut pm_iter = adm_pmatch.into_iter();
                    let mut emitted_list: Vec<(ActiveSeq, bool, usize, usize, Option<usize>, bool)> =
                        Vec::with_capacity(adm_ok.len());
                    for (i, ((sub, bt), gs)) in
                        adm_ok.into_iter().zip(adm_blocks).zip(adm_gdp).enumerate()
                    {
                        let tok0 = first_toks[i];
                        let prompt_len = sub.prompt_tokens.len();
                        let pm_i = pm_iter.next().flatten();
                        let hit_tokens = pm_i.as_ref().map(|m| m.hit_tokens()).unwrap_or(0);
                        let cached_mtp_ok = pm_i.as_ref().is_some_and(|m| m.mtp_cached);
                        let phashes = hash_iter.next().unwrap_or_default();
                        let cur_hid_off = pf_outs[i].hidden_offset;
                        let staged_tc = pf_outs[i].staged_save_tokens;
                        let mut seq_params = sub.params;
                        seq_params.max_tokens = seq_params
                            .max_tokens
                            .min(model.kv.max_seq_len.saturating_sub(prompt_len))
                            .max(1);
                        let tail_cap = if can_mtp_pf {
                            model.sc.max_t.saturating_sub(1).max(1)
                        } else {
                            model.sc.max_t
                        };
                        let mtp_start_pos = if cached_mtp_ok
                            && hit_tokens > 0
                            && (prompt_len - hit_tokens) < tail_cap
                        {
                            hit_tokens - 1
                        } else {
                            prompt_len.saturating_sub(tail_cap).max(hit_tokens)
                        };
                        let tok_counts = if seq_params.has_penalties() {
                            let mut tc = HashMap::with_capacity(
                                sub.prompt_tokens.len().min(4096)
                                    + seq_params.max_tokens.min(1024),
                            );
                            for &t in &sub.prompt_tokens {
                                *tc.entry(t).or_insert(0) += 1;
                            }
                            *tc.entry(tok0).or_insert(0) += 1;
                            Some(tc)
                        } else {
                            None
                        };
                        let mut seq = ActiveSeq {
                            prompt_len,
                            cached_tokens: hit_tokens,
                            prompt_tokens_owned: sub.prompt_tokens,
                            mm_salt: sub.mm_salt,
                            prefix_hashes: phashes,
                            pending_gdp_snap: None,
                            mtp_prefill_done: false,
                            greedy: seq_params.temperature <= 0.0,
                            screened_ok: is_screened_compatible(&seq_params),
                            stop_filter: StopFilter::new(&seq_params.stop),
                            tok_counts,
                            params: seq_params,
                            req_seed: seeds[i],
                            rng: rng_iter.next().unwrap_or_else(|| SplitMix64::new(seeds[i])),
                            dec: Utf8TokenDecoder::default(),
                            block_table: bt,
                            gdp_slot: gs,
                            last_tok: tok0,
                            draft_0: 0,
                            target_pos: prompt_len,
                            generated: 0,
                            mtp_synced: false,
                            chunk_tx: sub.chunk_tx,
                            dead: false,
                        };
                        let (_, fin, had_vis) = emit_tokens_vis(&tok, &mut seq, &[tok0]);
                        emitted_list.push((seq, fin, cur_hid_off, mtp_start_pos, staged_tc, had_vis));
                    }
                    // Silent Token-0 TTFT Fast-Path (100% lossless):
                    // When token 0 is a control/special token (e.g. `[THINK]`) emitting zero visible
                    // text, run one ~3ms M=1 target step to put the first real visible text token on
                    // the wire BEFORE blocking on GDP snapshot DMA + MTP prefill!
                    let fast_think_on = std::env::var("AIKO_FAST_THINK_TTFT")
                        .ok()
                        .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("false"));
                    let mut fast_think_tok0: Option<u32> = None;
                    if fast_think_on && active.is_empty() && emitted_list.len() == 1 {
                        let (ref mut seq, ref mut fin, cur_hid_off, mtp_start_pos, _, had_vis) =
                            emitted_list[0];
                        if !*fin
                            && !had_vis
                            && !seq.params.has_penalties()
                            && seq.generated < seq.params.max_tokens
                            && (!can_mtp_pf
                                || cur_hid_off + (seq.prompt_len - mtp_start_pos)
                                    < model.sc.max_t)
                            && ensure_kv_blocks(seq, seq.target_pos + 2, &mut pools)
                        {
                            let ds = [seq.gdp_slot];
                            let dseq = [PagedDecodeSeq {
                                last_tok: seq.last_tok,
                                draft_0: 0,
                                target_pos: seq.target_pos,
                                block_table: seq.block_table.as_slice(),
                                dst_slots: &ds,
                                temperature: if seq.greedy {
                                    0.0
                                } else {
                                    seq.params.temperature
                                },
                                min_p: if seq.greedy { 0.0 } else { seq.params.min_p },
                                seed: seq.req_seed as i64,
                            }];
                            let all_scr = model.has_screened_lm_head()
                                && (seq.greedy || seq.screened_ok);
                            let batch1 = PagedDecodeBatch {
                                seqs: &dseq,
                                k: 0,
                                all_greedy: seq.greedy,
                                all_screened: all_scr,
                                use_block_verif: false,
                                upload_bt: true,
                                use_dev_draft0: false,
                                skip_graph_capture: false,
                            };
                            if let Ok(mut outs) = model.forward_decode_paged_batch(&batch1) {
                                if let Some(out) = outs.pop() {
                                    let tok1 = if all_scr && !out.emitted.is_empty() {
                                        out.emitted[0]
                                    } else if let Some(ref f) = out.filtered_fallback {
                                        let inv_t = if seq.greedy {
                                            1.0
                                        } else {
                                            1.0 / seq.params.temperature
                                        };
                                        sample_from_filtered(
                                            f,
                                            inv_t,
                                            &seq.params,
                                            &mut seq.rng,
                                            &mut scratch,
                                        )
                                    } else {
                                        let buf = logits_fallback
                                            .get_or_insert_with(|| vec![0.0_f32; vocab_size]);
                                        if model.read_logits_row(0, buf).is_ok() {
                                            sample_logits_f32(
                                                buf,
                                                &seq.params,
                                                &mut seq.rng,
                                                &mut scratch,
                                                0,
                                            )
                                            .token_id
                                        } else {
                                            tok.eos_id
                                        }
                                    };
                                    let prev_tok0 = seq.last_tok;
                                    if can_mtp_pf {
                                        let dst_row = cur_hid_off + (seq.prompt_len - mtp_start_pos);
                                        if dst_row < model.sc.max_t {
                                            let _ = model.save_norm_x_row_to_target_hidden(dst_row);
                                        }
                                    }
                                    seq.last_tok = tok1;
                                    seq.target_pos += 1;
                                    let (_, f1, _) = emit_tokens_vis(&tok, seq, &[tok1]);
                                    if f1 {
                                        *fin = true;
                                    }
                                    fast_think_tok0 = Some(prev_tok0);
                                }
                            }
                        }
                    }
                    // Token 0 (and visible token 1 if token 0 was `[THINK]`) is already on the wire!
                    // Finalize any staged GDP snapshot via pinned DMA.
                    let finalized_snap = if let Some(st_slot) = single_stage_slot.take() {
                        let tc_opt = emitted_list.iter().find_map(|x| x.4);
                        let res = if let Some(tc) = tc_opt {
                            match (
                                model.read_gdp_snapshot_pinned(st_slot),
                                model.read_staged_last_h(),
                            ) {
                                (Ok((cb, sb)), Ok(lh)) => {
                                    if let Some(seq_ref) = emitted_list.iter().find(|x| x.4 == Some(tc)) {
                                        let h = crate::prefix_cache::precompute_block_hashes(
                                            &seq_ref.0.prompt_tokens_owned[..tc],
                                            seq_ref.0.mm_salt,
                                        )
                                        .pop();
                                        if let Some(bh) = h {
                                            if let Some(rs) = pools.gpu_gdp_ring.alloc_for(bh) {
                                                let _ = model.copy_gdp_slot_dtod(st_slot, rs);
                                            }
                                        }
                                    }
                                    Some((tc, cb, sb, lh))
                                }
                                _ => None,
                            }
                        } else {
                            None
                        };
                        pools.free_gdp(st_slot);
                        res
                    } else {
                        None
                    };
                    let mut snap_slot = finalized_snap;
                    for (mut seq, fin, cur_hid_off, mtp_start_pos, staged_tc, _) in emitted_list {
                        if staged_tc.is_some() {
                            seq.pending_gdp_snap = snap_slot.take();
                        }
                        if fin {
                            let n_full = seq
                                .pending_gdp_snap
                                .as_ref()
                                .map(|(tc, _, _, _)| tc / KV_BLOCK_SIZE)
                                .unwrap_or(seq.cached_tokens / KV_BLOCK_SIZE);
                            pools.commit_and_free(
                                &seq.prompt_tokens_owned,
                                seq.mm_salt,
                                &seq.block_table,
                                n_full,
                                false,
                                seq.pending_gdp_snap.take(),
                                &seq.prefix_hashes,
                            );
                            pools.free_gdp(seq.gdp_slot);
                        } else {
                            survivors.push((seq, cur_hid_off, mtp_start_pos));
                        }
                    }
                    if can_mtp_pf && !survivors.is_empty() {
                        let base_req_state = active.len();
                        let ext_toks_opt: Option<Vec<u32>> =
                            if survivors.len() == 1 {
                                fast_think_tok0.map(|t0| {
                                    let mut v = Vec::with_capacity(
                                        survivors[0].0.prompt_tokens_owned.len() + 1,
                                    );
                                    v.extend_from_slice(&survivors[0].0.prompt_tokens_owned);
                                    v.push(t0);
                                    v
                                })
                            } else {
                                None
                            };
                        let mtp_reqs: Vec<PagedMtpPrefillReq<'_>> = survivors
                            .iter()
                            .enumerate()
                            .map(|(si, (seq, hoff, mstart))| PagedMtpPrefillReq {
                                prompt_tokens: if si == 0 {
                                    ext_toks_opt
                                        .as_deref()
                                        .unwrap_or(seq.prompt_tokens_owned.as_slice())
                                } else {
                                    seq.prompt_tokens_owned.as_slice()
                                },
                                block_table: seq.block_table.as_slice(),
                                first_tok: seq.last_tok,
                                temperature: if seq.greedy {
                                    0.0
                                } else {
                                    seq.params.temperature
                                },
                                min_p: if seq.greedy { 0.0 } else { seq.params.min_p },
                                seed: seq.req_seed as i64,
                                hidden_offset: *hoff,
                                start_pos: *mstart,
                            })
                            .collect();
                        match model.forward_mtp_prefill_paged_batch(&mtp_reqs, base_req_state) {
                            Ok(d0s) => {
                                for ((seq, _, _), d0) in survivors.iter_mut().zip(d0s) {
                                    seq.draft_0 = d0;
                                    seq.mtp_synced = true;
                                    seq.mtp_prefill_done = true;
                                }
                            }
                            Err(e) => {
                                eprintln!("[aiko-infer] batched MTP prefill skipped: {e}");
                            }
                        }
                    }
                    // Immediately publish newly staged prefixes so queued shared-prefix requests hit them!
                    for (seq, _, _) in &mut survivors {
                        if let Some(snap) = seq.pending_gdp_snap.take() {
                            let n_full = snap.0 / KV_BLOCK_SIZE;
                            let (new_pinned, evicted) = pools.prefix_cache.publish_active_prefix(
                                &seq.prompt_tokens_owned,
                                seq.mm_salt,
                                &seq.block_table,
                                n_full,
                                seq.mtp_prefill_done,
                                Some(snap),
                                &seq.prefix_hashes,
                            );
                            seq.prefix_hashes = new_pinned;
                            for pb in evicted {
                                pools.free_kv_blocks.insert(pb);
                            }
                        }
                    }
                    for (seq, _, _) in survivors {
                        active.push(seq);
                    }
                    bt_dirty = true;
                    dev_draft0_ready = false;
                }
                Err(e) => {
                    if let Some(st_slot) = single_stage_slot.take() {
                        pools.free_gdp(st_slot);
                    }
                    eprintln!("[aiko-infer] batched prefill error: {e}");
                    for ((sub, (bt, gs)), ph) in adm_ok
                        .into_iter()
                        .zip(adm_blocks.into_iter().zip(adm_gdp))
                        .zip(adm_hashes)
                    {
                        pools.prefix_cache.unpin_hashes(&ph);
                        pools.free_kv(&bt);
                        pools.free_gdp(gs);
                        let _ = sub.chunk_tx.send(Err(e.clone()));
                    }
                }
            }
        }

        if active.is_empty() {
            continue;
        }

        // ---- Batched Decode / Speculative Verify Step ----
        let b_cnt = active.len();
        let all_greedy = active.iter().all(|s| s.greedy);
        let all_non_greedy_scr = active.iter().all(|s| !s.greedy && s.screened_ok);
        let all_screened = model.has_screened_lm_head() && (all_greedy || all_non_greedy_scr);
        let all_mtp_synced = active.iter().all(|s| s.mtp_synced);
        let desired_k = if disable_mtp || !all_screened || !all_mtp_synced || model.w.mtp.is_none()
        {
            0
        } else if b_cnt == 1 {
            bs1_paged_mtp_ctrl.select_k(1) as usize
        } else if b_cnt == 2 {
            if batch_k_bs2 == 0 {
                bs2_mtp_ctrl.select_k(2) as usize
            } else {
                batch_k_bs2
            }
        } else if b_cnt <= 4 {
            batch_k_bs4
        } else if b_cnt <= 8 {
            batch_k_bs8
        } else if b_cnt <= 32 {
            1
        } else {
            0
        };
        let mut k = desired_k;
        while k > 0 && (b_cnt * (k + 1) > MAX_BATCH_M || pools.free_gdp_slots.len() < b_cnt * k) {
            k -= 1;
        }
        // Make sure every sequence has enough KV blocks for `target_pos + k + 1`.
        for seq in &mut active {
            let old_len = seq.block_table.len();
            if !ensure_kv_blocks(seq, seq.target_pos + k + 2, &mut pools) {
                seq.dead = true;
            } else if seq.block_table.len() != old_len {
                bt_dirty = true;
            }
        }
        if active.iter().any(|s| s.dead) {
            let mut keep = Vec::with_capacity(active.len());
            for mut seq in active.drain(..) {
                if seq.dead {
                    pools.commit_and_free(
                        &seq.prompt_tokens_owned,
                        seq.mm_salt,
                        &seq.block_table,
                        0,
                        false,
                        seq.pending_gdp_snap.take(),
                        &seq.prefix_hashes,
                    );
                    pools.free_gdp(seq.gdp_slot);
                    let _ = seq
                        .chunk_tx
                        .send(Err("KV block pool exhausted".to_string()));
                } else {
                    keep.push(seq);
                }
            }
            active = keep;
            bt_dirty = true;
            if active.is_empty() {
                continue;
            }
        }
        let b_cnt = active.len();
        while k > 0 && (b_cnt * (k + 1) > MAX_BATCH_M || pools.free_gdp_slots.len() < b_cnt * k) {
            k -= 1;
        }

        // Allocate `k` temporary GDP slots per sequence (slot 0 = existing committed `gdp_slot`).
        let mut dst_slots_all: Vec<Vec<i32>> = Vec::with_capacity(b_cnt);
        let mut gdp_ok = true;
        for seq in &active {
            let mut v = Vec::with_capacity(k + 1);
            v.push(seq.gdp_slot);
            for _ in 0..k {
                if let Some(sl) = pools.alloc_gdp() {
                    v.push(sl);
                } else {
                    gdp_ok = false;
                    break;
                }
            }
            dst_slots_all.push(v);
            if !gdp_ok {
                break;
            }
        }
        if !gdp_ok {
            for ds in dst_slots_all.drain(..) {
                for &sl in &ds[1..] {
                    pools.free_gdp(sl);
                }
            }
            k = 0;
            for seq in &active {
                dst_slots_all.push(vec![seq.gdp_slot]);
            }
        }

        let decode_seqs: Vec<PagedDecodeSeq<'_>> = active
            .iter()
            .zip(dst_slots_all.iter())
            .map(|(s, ds)| PagedDecodeSeq {
                last_tok: s.last_tok,
                draft_0: s.draft_0,
                target_pos: s.target_pos,
                block_table: s.block_table.as_slice(),
                dst_slots: ds.as_slice(),
                temperature: if s.greedy { 0.0 } else { s.params.temperature },
                min_p: if s.greedy { 0.0 } else { s.params.min_p },
                seed: s.req_seed as i64,
            })
            .collect();
        let batch = PagedDecodeBatch {
            seqs: &decode_seqs,
            k,
            all_greedy,
            all_screened,
            use_block_verif,
            upload_bt: bt_dirty,
            use_dev_draft0: dev_draft0_ready && k >= 1,
            skip_graph_capture: false,
        };

        telemetry
            .num_requests_running
            .store(b_cnt as u64, Ordering::Relaxed);
        telemetry
            .num_requests_waiting
            .store(pending.len() as u64, Ordering::Relaxed);
        telemetry
            .kv_blocks_used
            .store(pools.kv_used(), Ordering::Relaxed);
        telemetry.dynamic_mtp_k.store(k as u64, Ordering::Relaxed);

        let dec_res = model.forward_decode_paged_batch(&batch);
        match dec_res {
            Ok(outs) => {
                bt_dirty = false;
                let mut total_acc = 0u64;
                let mut emitted_all: Vec<Vec<u32>> = Vec::with_capacity(b_cnt);
                let mut will_cont: Vec<bool> = Vec::with_capacity(b_cnt);
                let mut old_pos_all: Vec<usize> = Vec::with_capacity(b_cnt);

                let seq0_temp = active[0].params.temperature;
                let seq0_min_p = active[0].params.min_p;
                for (b, (seq, out)) in active.iter_mut().zip(outs).enumerate() {
                    let ds = &dst_slots_all[b];
                    let uniform_ok = b == 0
                        || (seq.params.temperature == seq0_temp
                            && seq.params.min_p == seq0_min_p);
                    let emitted = if all_screened {
                        out.emitted
                    } else if seq.tok_counts.is_none()
                        && uniform_ok
                        && out.filtered_fallback.is_some()
                    {
                        let f = out.filtered_fallback.as_ref().unwrap();
                        let inv_t = if seq.greedy {
                            1.0
                        } else {
                            1.0 / seq.params.temperature
                        };
                        vec![sample_from_filtered(
                            f,
                            inv_t,
                            &seq.params,
                            &mut seq.rng,
                            &mut scratch,
                        )]
                    } else {
                        let buf = logits_fallback.get_or_insert_with(|| vec![0.0_f32; vocab_size]);
                        let t = if model.read_logits_row(b, buf).is_ok() {
                            if let Some(ref mut tc) = seq.tok_counts {
                                apply_penalties_f32(buf, tc, &seq.params);
                            }
                            let tok_id =
                                sample_logits_f32(buf, &seq.params, &mut seq.rng, &mut scratch, 0)
                                    .token_id;
                            if let Some(ref mut tc) = seq.tok_counts {
                                *tc.entry(tok_id).or_insert(0) += 1;
                            }
                            tok_id
                        } else {
                            tok.eos_id
                        };
                        vec![t]
                    };
                    let acc = out.num_accepted.min(k);
                    total_acc += acc as u64;
                    let chosen_slot = ds[acc];
                    for (j, &sl) in ds.iter().enumerate() {
                        if j != acc {
                            pools.free_gdp(sl);
                        }
                    }
                    seq.gdp_slot = chosen_slot;
                    let rem = seq.params.max_tokens.saturating_sub(seq.generated);
                    let emit_len = emitted.len().min(rem);
                    let cont = !emitted[..emit_len].contains(&tok.eos_id)
                        && (seq.generated + emit_len < seq.params.max_tokens);
                    old_pos_all.push(seq.target_pos);
                    will_cont.push(cont);
                    emitted_all.push(emitted);
                }

                // Launch bucket-graphed GPU MTP update asynchronously BEFORE CPU `emit_tokens`
                // with ZERO host sync! Next decode step stages `draft_0` directly on the GPU.
                let any_finished = will_cont.iter().any(|&c| !c);
                let mut mtp_upd_launched = false;
                let mut upd_orig_b: Vec<usize> = Vec::new();
                if k >= 1 {
                    let updates: Vec<PagedMtpUpdate<'_>> = active
                        .iter()
                        .enumerate()
                        .filter(|(b, _)| will_cont[*b])
                        .map(|(b, seq)| {
                            upd_orig_b.push(b);
                            PagedMtpUpdate {
                                emitted: emitted_all[b].as_slice(),
                                start_pos: old_pos_all[b],
                                verify_row_idx: b,
                                block_table: seq.block_table.as_slice(),
                                temperature: if seq.greedy {
                                    0.0
                                } else {
                                    seq.params.temperature
                                },
                                min_p: if seq.greedy { 0.0 } else { seq.params.min_p },
                                seed: seq.req_seed as i64,
                            }
                        })
                        .collect();
                    if !updates.is_empty() {
                        match model.launch_mtp_update_paged_batch(&updates, k + 1, any_finished) {
                            Ok(()) => {
                                mtp_upd_launched = true;
                            }
                            Err(e) => {
                                eprintln!("[aiko-infer] batched MTP update launch error: {e}");
                            }
                        }
                    }
                    telemetry
                        .spec_drafts
                        .fetch_add(b_cnt as u64, Ordering::Relaxed);
                    telemetry
                        .spec_draft_tokens
                        .fetch_add((b_cnt * k) as u64, Ordering::Relaxed);
                    telemetry
                        .spec_accepted_tokens
                        .fetch_add(total_acc, Ordering::Relaxed);
                    telemetry
                        .forward_tokens_total
                        .fetch_add((b_cnt * (k + 1)) as u64, Ordering::Relaxed);
                    telemetry.forward_steps_total.fetch_add(1, Ordering::Relaxed);
                }

                // CPU detokenize & SSE streaming (overlaps 100% with GPU MTP update!).
                let mut next_active = Vec::with_capacity(b_cnt);
                let mut dropped_unexpected = false;
                for (b, (mut seq, emitted)) in active.into_iter().zip(emitted_all).enumerate() {
                    let (_, fin) = emit_tokens(&tok, &mut seq, &emitted);
                    if fin {
                        if will_cont[b] {
                            dropped_unexpected = true;
                        }
                        let n_full = seq
                            .pending_gdp_snap
                            .as_ref()
                            .map(|(tc, _, _, _)| tc / KV_BLOCK_SIZE)
                            .unwrap_or_else(|| {
                                seq.prefix_hashes
                                    .len()
                                    .max(seq.cached_tokens / KV_BLOCK_SIZE)
                            });
                        pools.commit_and_free(
                            &seq.prompt_tokens_owned,
                            seq.mm_salt,
                            &seq.block_table,
                            n_full,
                            seq.mtp_prefill_done,
                            seq.pending_gdp_snap.take(),
                            &seq.prefix_hashes,
                        );
                        pools.free_gdp(seq.gdp_slot);
                    } else {
                        seq.target_pos += emitted.len();
                        if let Some(&last) = emitted.last() {
                            seq.last_tok = last;
                        }
                        if k == 0 {
                            seq.mtp_synced = false;
                        }
                        next_active.push(seq);
                    }
                }
                active = next_active;
                if b_cnt == 1 && k >= 1 {
                    bs1_paged_mtp_ctrl.observe(k as i64, (total_acc as i64).clamp(0, k as i64));
                } else if b_cnt == 2 && batch_k_bs2 == 0 && k >= 1 {
                    let avg_acc = ((total_acc as f64) / 2.0).round() as i64;
                    bs2_mtp_ctrl.observe(k as i64, avg_acc.clamp(0, k as i64));
                }
                if mtp_upd_launched && !dropped_unexpected {
                    // Compacted block tables were already uploaded by `launch_mtp_update_paged_batch`!
                    bt_dirty = false;
                    dev_draft0_ready = true;
                    for seq in &mut active {
                        seq.mtp_synced = true;
                    }
                } else {
                    if any_finished || dropped_unexpected {
                        bt_dirty = true;
                    }
                    dev_draft0_ready = false;
                    if k >= 1 {
                        for seq in &mut active {
                            seq.mtp_synced = false;
                        }
                    }
                }
            }
            Err(e) => {
                eprintln!("[aiko-infer] batched decode error: {e}");
                for (mut seq, ds) in active.drain(..).zip(dst_slots_all) {
                    pools.commit_and_free(
                        &seq.prompt_tokens_owned,
                        seq.mm_salt,
                        &seq.block_table,
                        0,
                        false,
                        seq.pending_gdp_snap.take(),
                        &seq.prefix_hashes,
                    );
                    for sl in ds {
                        pools.free_gdp(sl);
                    }
                    let _ = seq.chunk_tx.send(Err(e.clone()));
                }
            }
        }
    }
}

struct Q4ActiveSeq {
    prompt_len: usize,
    params: SamplingParams,
    stop_filter: StopFilter,
    req_seed: u64,
    block_table: Vec<i32>,
    state_slot: i32,
    prev_tokens: [i64; PLE_NGRAM_SIZE - 1],
    last_tok: u32,
    target_pos: usize,
    generated: usize,
    cached_tokens: usize,
    chunk_tx: ChunkSink,
    dead: bool,
}

struct Q4PrefixEntry {
    tokens: Vec<u32>,
    kv_blocks: Vec<i32>,
    snap_slot: i32,
    last_used: u64,
}

struct Q4PrefixCache {
    cap: usize,
    tick: u64,
    evictions: u64,
    free_snaps: Vec<i32>,
    entries: Vec<Q4PrefixEntry>,
}

impl Q4PrefixCache {
    fn new(snap_start: i32, snap_count: usize) -> Self {
        let free_snaps = (snap_start..snap_start + snap_count as i32).rev().collect();
        Self {
            cap: snap_count,
            tick: 0,
            evictions: 0,
            free_snaps,
            entries: Vec::with_capacity(snap_count),
        }
    }

    fn sync_telemetry(&self, telemetry: &EngineTelemetry, bytes_per_blk: u64, bytes_per_slot: u64) {
        let parked = self.entries.len() as u64;
        let total_blks: u64 = self.entries.iter().map(|e| e.kv_blocks.len() as u64).sum();
        let bytes = total_blks
            .saturating_mul(bytes_per_blk)
            .saturating_add(parked.saturating_mul(bytes_per_slot));
        telemetry.prefix_cache_parked.store(parked, Ordering::Relaxed);
        telemetry.prefix_cache_bytes.store(bytes, Ordering::Relaxed);
        telemetry
            .prefix_cache_evictions
            .store(self.evictions, Ordering::Relaxed);
    }

    fn lookup(&mut self, prompt: &[u32]) -> Option<(usize, i32, Vec<i32>)> {
        let mut best: Option<(usize, usize)> = None;
        for (idx, e) in self.entries.iter().enumerate() {
            let n = e.tokens.len();
            if n < prompt.len()
                && prompt[..n] == e.tokens[..]
                && best.is_none_or(|(_, blen)| n > blen)
            {
                best = Some((idx, n));
            }
        }
        let (idx, n) = best?;
        self.tick += 1;
        let e = &mut self.entries[idx];
        e.last_used = self.tick;
        Some((n, e.snap_slot, e.kv_blocks.clone()))
    }

    fn contains_exact(&mut self, prefix: &[u32]) -> bool {
        for e in &mut self.entries {
            if e.tokens.len() == prefix.len() && e.tokens[..] == *prefix {
                self.tick += 1;
                e.last_used = self.tick;
                return true;
            }
        }
        false
    }

    fn reserve_slot(
        &mut self,
        free_blks: &mut Vec<i32>,
        block_refs: &mut [u32],
    ) -> Option<i32> {
        if self.cap == 0 {
            return None;
        }
        if let Some(s) = self.free_snaps.pop() {
            return Some(s);
        }
        let (evict_idx, _) = self
            .entries
            .iter()
            .enumerate()
            .min_by_key(|(_, e)| e.last_used)?;
        let evicted = self.entries.swap_remove(evict_idx);
        q4_release_blocks(free_blks, block_refs, evicted.kv_blocks);
        self.evictions = self.evictions.saturating_add(1);
        Some(evicted.snap_slot)
    }

    fn commit(&mut self, tokens: Vec<u32>, kv_blocks: Vec<i32>, snap_slot: i32, block_refs: &mut [u32]) {
        for &b in &kv_blocks {
            block_refs[b as usize] += 1;
        }
        self.tick += 1;
        self.entries.push(Q4PrefixEntry {
            tokens,
            kv_blocks,
            snap_slot,
            last_used: self.tick,
        });
    }
}

fn q4_pick_save_boundary(tokens: &[u32]) -> Option<usize> {
    if tokens.len() <= Q4_KV_BLOCK_SIZE {
        return None;
    }
    if let Some(pos) = tokens.iter().rposition(|&t| t == QWEN4_IM_START_ID) {
        let b = pos & !(Q4_KV_BLOCK_SIZE - 1);
        if b >= Q4_KV_BLOCK_SIZE && b < tokens.len() {
            return Some(b);
        }
    }
    let b = (tokens.len() - 1) & !(Q4_KV_BLOCK_SIZE - 1);
    if b >= Q4_KV_BLOCK_SIZE {
        Some(b)
    } else {
        None
    }
}

fn q4_alloc_blocks_ref(
    free_blks: &mut Vec<i32>,
    block_refs: &mut [u32],
    need_tokens: usize,
) -> Option<Vec<i32>> {
    let need_blks = need_tokens.div_ceil(Q4_KV_BLOCK_SIZE);
    if free_blks.len() < need_blks {
        return None;
    }
    let mut bt = Vec::with_capacity(need_blks);
    for _ in 0..need_blks {
        let b = free_blks.pop().unwrap();
        block_refs[b as usize] = 1;
        bt.push(b);
    }
    Some(bt)
}

fn q4_alloc_tail_blocks_ref(
    free_blks: &mut Vec<i32>,
    block_refs: &mut [u32],
    prefix_blks: &[i32],
    need_tokens: usize,
) -> Option<Vec<i32>> {
    let need_blks = need_tokens.div_ceil(Q4_KV_BLOCK_SIZE);
    let extra = need_blks.saturating_sub(prefix_blks.len());
    if free_blks.len() < extra {
        return None;
    }
    let mut bt = Vec::with_capacity(prefix_blks.len().max(need_blks));
    for &b in prefix_blks {
        block_refs[b as usize] += 1;
        bt.push(b);
    }
    for _ in 0..extra {
        let b = free_blks.pop().unwrap();
        block_refs[b as usize] = 1;
        bt.push(b);
    }
    Some(bt)
}

fn q4_release_blocks(free_blks: &mut Vec<i32>, block_refs: &mut [u32], bt: Vec<i32>) {
    for b in bt {
        let r = &mut block_refs[b as usize];
        debug_assert!(*r > 0);
        *r = r.saturating_sub(1);
        if *r == 0 {
            free_blks.push(b);
        }
    }
}

fn q4_ensure_block_ref(
    free_blks: &mut Vec<i32>,
    block_refs: &mut [u32],
    bt: &mut Vec<i32>,
    pos: usize,
) -> Result<i32, String> {
    let bi = pos / Q4_KV_BLOCK_SIZE;
    while bt.len() <= bi {
        let nb = free_blks
            .pop()
            .ok_or_else(|| "Qwen4 out of QSA KV blocks".to_string())?;
        block_refs[nb as usize] = 1;
        bt.push(nb);
    }
    Ok((bt[bi] << 6) | ((pos & 63) as i32))
}

fn q4_is_eos(tid: u32) -> bool {
    tid == QWEN4_IM_END_ID || tid == QWEN4_ENDOFTEXT_ID
}

#[allow(clippy::too_many_arguments)]
fn q4_emit_tok(
    tok: &Qwen4Tokenizer,
    stop_filter: &mut StopFilter,
    prompt_len: usize,
    cached_tokens: usize,
    max_tokens: usize,
    generated: &mut usize,
    tid: u32,
    chunk_tx: &ChunkSink,
) -> (bool, bool) {
    let is_eos = q4_is_eos(tid);
    if is_eos {
        let out_txt = stop_filter.flush();
        let _ = chunk_tx.send(Ok(GenerationChunk {
            text: out_txt,
            token_id: Some(tid),
            finish_reason: Some("stop".to_string()),
            stop_reason: None,
            prompt_tokens: prompt_len,
            completion_tokens: *generated,
            top_logprobs: Vec::new(),
            cached_tokens,
        }));
        return (true, false);
    }
    *generated += 1;
    let piece = tok.decode(&[tid], false);
    let (mut text, matched_stop) = stop_filter.push(&piece);
    let mut hit_stop = matched_stop.is_some();
    let hit_len = *generated >= max_tokens;
    let fin = if hit_stop {
        Some("stop".to_string())
    } else if hit_len {
        text.push_str(&stop_filter.flush());
        Some("length".to_string())
    } else {
        None
    };
    let ok = chunk_tx
        .send(Ok(GenerationChunk {
            text,
            token_id: Some(tid),
            finish_reason: fin,
            stop_reason: matched_stop,
            prompt_tokens: prompt_len,
            completion_tokens: *generated,
            top_logprobs: Vec::new(),
            cached_tokens,
        }))
        .is_ok();
    if !ok {
        hit_stop = true;
    }
    (hit_stop || hit_len, ok)
}

#[allow(clippy::too_many_arguments)]
fn run_qwen4_solo_dflash2_bs1(
    model: &mut Qwen4Model,
    tok: &Qwen4Tokenizer,
    telemetry: &EngineTelemetry,
    rx: &mpsc::Receiver<WorkerSubmit>,
    pending: &mut VecDeque<WorkerSubmit>,
    active: &mut Vec<Q4ActiveSeq>,
    free_blks: &mut Vec<i32>,
    block_refs: &mut [u32],
    free_slots: &mut Vec<i32>,
    prefix_cache: &mut Q4PrefixCache,
    sub: WorkerSubmit,
) -> Result<(), String> {
    let prompt_len = sub.prompt_tokens.len();
    let max_new = sub.params.max_tokens.max(1);
    let blk = model.dflash.as_ref().unwrap().block_size();
    let total_need = prompt_len + max_new + blk + 2;
    if free_slots.len() < blk + 1 {
        return Err("Qwen4 need at least block_size+1 state slots for DFlash-2".to_string());
    }
    // Zero-cost DFlash-2 prefix cache hit when cached prefix matches `model.last_df_tokens`.
    telemetry
        .prefix_cache_queries
        .fetch_add(prompt_len as u64, Ordering::Relaxed);
    let common_df = model
        .last_df_tokens
        .iter()
        .zip(&sub.prompt_tokens)
        .take_while(|(a, b)| a == b)
        .count();
    let hit = prefix_cache.lookup(&sub.prompt_tokens).and_then(|(c, hs, hb)| {
        if c <= common_df {
            Some((c, hs, hb))
        } else {
            None
        }
    });
    let mut commit_slot = free_slots.pop().unwrap();
    let (start_pos, mut bt) = if let Some((cached, hit_snap, hit_blks)) = hit {
        match q4_alloc_tail_blocks_ref(free_blks, block_refs, &hit_blks, total_need) {
            Some(bt) => {
                if let Err(e) = model.copy_state_slot(hit_snap, commit_slot) {
                    q4_release_blocks(free_blks, block_refs, bt);
                    free_slots.push(commit_slot);
                    return Err(e);
                }
                telemetry
                    .prefix_cache_hits
                    .fetch_add(cached as u64, Ordering::Relaxed);
                telemetry
                    .prefix_cache_last_restored
                    .store(cached as u64, Ordering::Relaxed);
                (cached, bt)
            }
            None => {
                free_slots.push(commit_slot);
                return Err("Qwen4 out of KV blocks for DFlash-2 BS=1".to_string());
            }
        }
    } else {
        match q4_alloc_blocks_ref(free_blks, block_refs, total_need) {
            Some(bt) => (0usize, bt),
            None => {
                free_slots.push(commit_slot);
                return Err("Qwen4 out of KV blocks for DFlash-2 BS=1".to_string());
            }
        }
    };
    telemetry.num_requests_running.store(1, Ordering::Relaxed);
    telemetry
        .kv_blocks_used
        .store((model.num_kv_blocks - free_blks.len()) as u64, Ordering::Relaxed);
    telemetry
        .dynamic_mtp_k
        .store((blk.saturating_sub(1)) as u64, Ordering::Relaxed);
    let mut scratch_slots: Vec<i32> = (0..blk).map(|_| free_slots.pop().unwrap()).collect();

    let temp = if sub.params.temperature <= 0.0 {
        0.0
    } else {
        sub.params.temperature
    };
    let min_p = if temp <= 0.0 { 0.0 } else { sub.params.min_p };
    let top_k = if temp <= 0.0 {
        0
    } else if sub.params.top_k > 0 {
        sub.params.top_k as usize
    } else {
        0
    };
    let top_p = if temp <= 0.0 { 1.0 } else { sub.params.top_p };
    let use_scr_pf = model.can_screen_solo(temp, min_p, top_k, top_p);
    let save_boundary = q4_pick_save_boundary(&sub.prompt_tokens).filter(|&sb| {
        sb > start_pos
            && !prefix_cache.contains_exact(&sub.prompt_tokens[..sb])
            && free_blks.len() >= sb / Q4_KV_BLOCK_SIZE + 64
    });
    let snap_slot = save_boundary.and_then(|_| prefix_cache.reserve_slot(free_blks, block_refs));
    let deferred_c_len = match model.forward_prefill_paged_prefix_screened(
        &sub.prompt_tokens,
        &bt,
        commit_slot,
        start_pos,
        save_boundary,
        snap_slot,
        true,
        true,
        use_scr_pf,
    ) {
        Ok(n) => n,
        Err(e) => {
            model.last_df_tokens.clear();
            if let Some(ss) = snap_slot {
                prefix_cache.free_snaps.push(ss);
            }
            q4_release_blocks(free_blks, block_refs, bt);
            free_slots.push(commit_slot);
            free_slots.extend(scratch_slots);
            return Err(e);
        }
    };
    if let (Some(sb), Some(ss)) = (save_boundary, snap_slot) {
        let nb = sb / Q4_KV_BLOCK_SIZE;
        prefix_cache.commit(
            sub.prompt_tokens[..sb].to_vec(),
            bt[..nb].to_vec(),
            ss,
            block_refs,
        );
    }
    telemetry
        .forward_tokens_total
        .fetch_add(prompt_len.saturating_sub(start_pos).max(1) as u64, Ordering::Relaxed);
    telemetry.forward_steps_total.fetch_add(1, Ordering::Relaxed);
    let req_seed = sub.params.seed.unwrap_or_else(fresh_request_seed);
    let first_tok = match model.sample_last_post_prefill(
        use_scr_pf,
        temp,
        min_p,
        top_k,
        top_p,
        req_seed,
        prompt_len as i64,
    ) {
        Ok(t) => t,
        Err(e) => {
            model.last_df_tokens.truncate(prompt_len.saturating_sub(deferred_c_len));
            q4_release_blocks(free_blks, block_refs, bt);
            free_slots.push(commit_slot);
            free_slots.extend(scratch_slots);
            return Err(e);
        }
    };

    let mut stop_filter = StopFilter::new(&sub.params.stop);
    let mut generated = 0usize;
    let mut prev_tokens: [i64; PLE_NGRAM_SIZE - 1] = [
        if prompt_len >= 2 { sub.prompt_tokens[prompt_len - 2] as i64 } else { -1 },
        if prompt_len >= 1 { sub.prompt_tokens[prompt_len - 1] as i64 } else { -1 },
    ];
    let (done0, _ok0) = q4_emit_tok(
        tok,
        &mut stop_filter,
        prompt_len,
        start_pos,
        max_new,
        &mut generated,
        first_tok,
        &sub.chunk_tx,
    );
    if done0 {
        model.last_df_tokens.clear();
        q4_release_blocks(free_blks, block_refs, bt);
        free_slots.push(commit_slot);
        free_slots.extend(scratch_slots);
        return Ok(());
    }

    let mut anchor_tok = first_tok;
    let mut target_pos = prompt_len;
    let mut emitted = Vec::with_capacity(blk);
    let mut steps = 0usize;
    let mut drafted_tot = 0usize;
    let mut acc_tot = 0usize;
    let t_dec = Instant::now();
    let df_max_ctx = model.dflash.as_ref().unwrap().total_kv_slots;

    // Drain any concurrent arrivals immediately after first token to avoid head-of-line blocking.
    while let Ok(s) = rx.try_recv() {
        pending.push_back(s);
    }
    if !pending.is_empty() || target_pos + blk > df_max_ctx || target_pos + blk > model.max_seq_len {
        model.last_df_tokens.clear();
        free_slots.extend(scratch_slots);
        if target_pos < model.max_seq_len {
            active.push(Q4ActiveSeq {
                prompt_len,
                params: sub.params,
                stop_filter,
                req_seed,
                block_table: bt,
                state_slot: commit_slot,
                prev_tokens,
                last_tok: anchor_tok,
                target_pos,
                generated,
                cached_tokens: start_pos,
                chunk_tx: sub.chunk_tx,
                dead: false,
            });
        } else {
            q4_release_blocks(free_blks, block_refs, bt);
            free_slots.push(commit_slot);
        }
        return Ok(());
    }
    // Commit deferred final-chunk DFlash-2 KV ingest AFTER first token is already on the wire!
    if let Err(e) = model.finish_deferred_dflash_ingest(deferred_c_len) {
        model.last_df_tokens.clear();
        q4_release_blocks(free_blks, block_refs, bt);
        free_slots.push(commit_slot);
        free_slots.extend(scratch_slots);
        return Err(e);
    }
    model.last_df_tokens.clear();
    model.last_df_tokens.extend_from_slice(&sub.prompt_tokens);

    let mut stopped_req = false;
    let mut preempted = false;
    loop {
        if target_pos + blk > df_max_ctx || target_pos + blk > model.max_seq_len {
            break;
        }
        if let Err(e) = q4_ensure_block_ref(free_blks, block_refs, &mut bt, target_pos + blk - 1) {
            q4_release_blocks(free_blks, block_refs, bt);
            free_slots.push(commit_slot);
            free_slots.extend(scratch_slots);
            return Err(e);
        }
        let n_acc = match model.forward_dflash2_draft_and_verify_bs1(
            anchor_tok,
            target_pos,
            prev_tokens,
            commit_slot,
            &scratch_slots,
            &bt,
            temp,
            min_p,
            top_k,
            top_p,
            req_seed,
            &mut emitted,
        ) {
            Ok(a) => a,
            Err(e) => {
                q4_release_blocks(free_blks, block_refs, bt);
                free_slots.push(commit_slot);
                free_slots.extend(scratch_slots);
                return Err(e);
            }
        };
        std::mem::swap(&mut scratch_slots[n_acc], &mut commit_slot);
        steps += 1;
        drafted_tot += blk - 1;
        acc_tot += n_acc;
        telemetry.spec_drafts.fetch_add(1, Ordering::Relaxed);
        telemetry.spec_draft_tokens.fetch_add((blk - 1) as u64, Ordering::Relaxed);
        telemetry.spec_accepted_tokens.fetch_add(n_acc as u64, Ordering::Relaxed);
        telemetry
            .forward_tokens_total
            .fetch_add(blk as u64, Ordering::Relaxed);
        telemetry.forward_steps_total.fetch_add(1, Ordering::Relaxed);

        let mut hist_stream = Vec::with_capacity(n_acc + 1);
        hist_stream.push(anchor_tok);
        for &et in emitted.iter().take(n_acc) {
            hist_stream.push(et);
        }
        model.last_df_tokens.extend_from_slice(&hist_stream);
        for t in hist_stream {
            prev_tokens[0] = prev_tokens[1];
            prev_tokens[1] = t as i64;
        }

        let mut stopped = false;
        for &tid in &emitted {
            let (d, _) = q4_emit_tok(
                tok,
                &mut stop_filter,
                prompt_len,
                start_pos,
                max_new,
                &mut generated,
                tid,
                &sub.chunk_tx,
            );
            if d {
                stopped = true;
                break;
            }
        }
        target_pos += n_acc + 1;
        anchor_tok = *emitted.last().unwrap_or(&anchor_tok);
        if stopped {
            stopped_req = true;
            break;
        }
        while let Ok(s) = rx.try_recv() {
            pending.push_back(s);
        }
        if !pending.is_empty() {
            preempted = true;
            break;
        }
    }

    let dec_s = t_dec.elapsed().as_secs_f64();
    if steps > 0 && dec_s > 0.0 {
        let gen_after = generated.saturating_sub(1);
        let tps = (gen_after as f64) / dec_s;
        eprintln!(
            "[aiko-infer][Qwen4-DFlash2] steps={steps} drafted={drafted_tot} accepted={acc_tot} avg_tok/step={:.2} avg_step_ms={:.2} tok/s={:.2} ple_hit={:?}",
            (gen_after as f64) / (steps as f64),
            (dec_s * 1000.0) / (steps as f64),
            tps,
            model.ple_cache_hit_rate(),
        );
    }
    if !stopped_req && (preempted || target_pos < model.max_seq_len) {
        free_slots.extend(scratch_slots);
        active.push(Q4ActiveSeq {
            prompt_len,
            params: sub.params,
            stop_filter,
            req_seed,
            block_table: bt,
            state_slot: commit_slot,
            prev_tokens,
            last_tok: anchor_tok,
            target_pos,
            generated,
            cached_tokens: start_pos,
            chunk_tx: sub.chunk_tx,
            dead: false,
        });
        return Ok(());
    }
    q4_release_blocks(free_blks, block_refs, bt);
    free_slots.push(commit_slot);
    free_slots.extend(scratch_slots);
    Ok(())
}

fn qwen4_gpu_worker_loop(
    mut model: Qwen4Model,
    tok: Arc<Qwen4Tokenizer>,
    telemetry: Arc<EngineTelemetry>,
    rx: mpsc::Receiver<WorkerSubmit>,
) {
    boost_gpu_worker_priority();
    let _ = model.drv.ensure_current();
    let mut free_blks: Vec<i32> = (0..model.num_kv_blocks as i32).rev().collect();
    let mut block_refs: Vec<u32> = vec![0; model.num_kv_blocks];
    let snap_count = if model.state_slots >= 20 {
        4
    } else if model.state_slots >= 14 {
        2
    } else {
        0
    };
    let usable_slots = model.state_slots - snap_count;
    let mut free_slots: Vec<i32> = (0..usable_slots as i32).rev().collect();
    let mut prefix_cache = Q4PrefixCache::new(usable_slots as i32, snap_count);
    let mut pending: VecDeque<WorkerSubmit> = VecDeque::new();
    let mut active: Vec<Q4ActiveSeq> = Vec::new();
    let mut next_tokens: Vec<u32> = Vec::with_capacity(Q4_MAX_BATCH_SEQS);
    let max_concurrent = usable_slots.min(Q4_MAX_BATCH_SEQS);
    eprintln!(
        "[aiko-infer][Qwen4] Worker ready: usable_slots={usable_slots} snap_slots={snap_count} max_concurrent={max_concurrent} kv_blocks={}",
        model.num_kv_blocks
    );

    let q4_mem = model.memory_breakdown(0);
    let bytes_per_blk = q4_mem.bytes_per_kv_block;
    let bytes_per_slot = q4_mem.bytes_per_state_slot;
    loop {
        if active.is_empty() && pending.is_empty() {
            telemetry.num_requests_running.store(0, Ordering::Relaxed);
            telemetry.num_requests_waiting.store(0, Ordering::Relaxed);
            telemetry
                .kv_blocks_used
                .store((model.num_kv_blocks - free_blks.len()) as u64, Ordering::Relaxed);
            prefix_cache.sync_telemetry(&telemetry, bytes_per_blk, bytes_per_slot);
            match rx.recv() {
                Ok(sub) => pending.push_back(sub),
                Err(_) => break,
            }
        }
        while let Ok(sub) = rx.try_recv() {
            pending.push_back(sub);
        }
        telemetry
            .kv_blocks_used
            .store((model.num_kv_blocks - free_blks.len()) as u64, Ordering::Relaxed);
        telemetry
            .num_requests_running
            .store(active.len() as u64, Ordering::Relaxed);
        telemetry
            .num_requests_waiting
            .store(pending.len() as u64, Ordering::Relaxed);
        prefix_cache.sync_telemetry(&telemetry, bytes_per_blk, bytes_per_slot);

        // Fast solo BS=1 DFlash-2 path.
        if active.is_empty()
            && pending.len() == 1
            && model.dflash.as_ref().is_some_and(|df| {
                let s = pending.front().unwrap();
                !s.params.has_penalties()
                    && s.prompt_logprobs_k.is_none()
                    && s.top_logprobs_k == 0
                    && s.prompt_tokens.len() + s.params.max_tokens.max(1) + df.block_size()
                        <= df.total_kv_slots
                    && usable_slots > df.block_size()
            })
        {
            let sub = pending.pop_front().unwrap();
            sub.chunk_tx.mark_admitted();
            let err_tx = sub.chunk_tx.clone();
            if let Err(e) = run_qwen4_solo_dflash2_bs1(
                &mut model,
                &tok,
                &telemetry,
                &rx,
                &mut pending,
                &mut active,
                &mut free_blks,
                &mut block_refs,
                &mut free_slots,
                &mut prefix_cache,
                sub,
            ) {
                let _ = err_tx.send(Err(e));
            }
            continue;
        }

        // Admit pending requests into state slots + paged QSA KV blocks (batched prefill!).
        let mut pf_batch: Vec<(WorkerSubmit, i32, usize, Vec<i32>, u64)> = Vec::new();
        let mut pf_batch_toks = 0usize;
        while active.len() + pf_batch.len() < max_concurrent && !pending.is_empty() {
            let Some(slot) = free_slots.pop() else {
                break;
            };
            let sub = pending.pop_front().unwrap();
            sub.chunk_tx.mark_admitted();
            let p_len = sub.prompt_tokens.len();
            if p_len == 0 || p_len >= model.max_seq_len {
                free_slots.push(slot);
                let _ = sub.chunk_tx.send(Err(format!(
                    "Qwen4 prompt_len {p_len} out of range (max={})",
                    model.max_seq_len
                )));
                continue;
            }
            telemetry
                .prefix_cache_queries
                .fetch_add(p_len as u64, Ordering::Relaxed);
            let hit = prefix_cache.lookup(&sub.prompt_tokens);
            let (start_pos, bt) = if let Some((cached, hit_snap, hit_blks)) = hit {
                match q4_alloc_tail_blocks_ref(&mut free_blks, &mut block_refs, &hit_blks, p_len + 1) {
                    Some(bt) => {
                        if let Err(e) = model.copy_state_slot(hit_snap, slot) {
                            q4_release_blocks(&mut free_blks, &mut block_refs, bt);
                            free_slots.push(slot);
                            let _ = sub.chunk_tx.send(Err(e));
                            continue;
                        }
                        telemetry
                            .prefix_cache_hits
                            .fetch_add(cached as u64, Ordering::Relaxed);
                        telemetry
                            .prefix_cache_last_restored
                            .store(cached as u64, Ordering::Relaxed);
                        (cached, bt)
                    }
                    None => {
                        free_slots.push(slot);
                        pending.push_front(sub);
                        break;
                    }
                }
            } else {
                match q4_alloc_blocks_ref(&mut free_blks, &mut block_refs, p_len + 1) {
                    Some(bt) => (0usize, bt),
                    None => {
                        free_slots.push(slot);
                        pending.push_front(sub);
                        break;
                    }
                }
            };

            let save_boundary = q4_pick_save_boundary(&sub.prompt_tokens).filter(|&sb| {
                sb > start_pos
                    && !prefix_cache.contains_exact(&sub.prompt_tokens[..sb])
                    && free_blks.len() >= sb / Q4_KV_BLOCK_SIZE + 64
            });
            let tail_len = p_len - start_pos;
            if save_boundary.is_none()
                && sub.prompt_lp_tx.is_none()
                && pf_batch_toks + tail_len <= model.max_t
            {
                let req_seed = sub.params.seed.unwrap_or_else(fresh_request_seed);
                pf_batch_toks += tail_len;
                pf_batch.push((sub, slot, start_pos, bt, req_seed));
                continue;
            }

            let max_new = sub.params.max_tokens.max(1).min(model.max_seq_len - p_len);
            let temp = if sub.params.temperature <= 0.0 { 0.0 } else { sub.params.temperature };
            let min_p = if temp <= 0.0 { 0.0 } else { sub.params.min_p };
            let top_k = if temp <= 0.0 { 0 } else { sub.params.top_k.max(0) as usize };
            let top_p = if temp <= 0.0 { 1.0 } else { sub.params.top_p };
            let use_scr_pf = model.can_screen_solo(temp, min_p, top_k, top_p);
            let snap_slot = save_boundary.and_then(|_| prefix_cache.reserve_slot(&mut free_blks, &mut block_refs));
            if let Err(e) = model.forward_prefill_paged_prefix_screened(
                &sub.prompt_tokens,
                &bt,
                slot,
                start_pos,
                save_boundary,
                snap_slot,
                false,
                false,
                use_scr_pf,
            ) {
                if let Some(ss) = snap_slot {
                    prefix_cache.free_snaps.push(ss);
                }
                q4_release_blocks(&mut free_blks, &mut block_refs, bt);
                free_slots.push(slot);
                let _ = sub.chunk_tx.send(Err(e));
                continue;
            }
            if let (Some(sb), Some(ss)) = (save_boundary, snap_slot) {
                let nb = sb / Q4_KV_BLOCK_SIZE;
                prefix_cache.commit(
                    sub.prompt_tokens[..sb].to_vec(),
                    bt[..nb].to_vec(),
                    ss,
                    &mut block_refs,
                );
            }
            let req_seed = sub.params.seed.unwrap_or_else(fresh_request_seed);
            let tok0 = match model.sample_last_post_prefill(use_scr_pf, temp, min_p, top_k, top_p, req_seed, p_len as i64) {
                Ok(t) => t,
                Err(e) => {
                    q4_release_blocks(&mut free_blks, &mut block_refs, bt);
                    free_slots.push(slot);
                    let _ = sub.chunk_tx.send(Err(e));
                    continue;
                }
            };
            if let Some(plp_tx) = sub.prompt_lp_tx {
                let _ = plp_tx.send(Err("prompt_logprobs not yet implemented for Qwen4".to_string()));
            }
            let mut stop_filter = StopFilter::new(&sub.params.stop);
            let mut generated = 0usize;
            let (done, _) = q4_emit_tok(
                &tok,
                &mut stop_filter,
                p_len,
                start_pos,
                max_new,
                &mut generated,
                tok0,
                &sub.chunk_tx,
            );
            if done {
                q4_release_blocks(&mut free_blks, &mut block_refs, bt);
                free_slots.push(slot);
                continue;
            }
            let prev_tokens = [
                if p_len >= 2 { sub.prompt_tokens[p_len - 2] as i64 } else { -1 },
                if p_len >= 1 { sub.prompt_tokens[p_len - 1] as i64 } else { -1 },
            ];
            active.push(Q4ActiveSeq {
                prompt_len: p_len,
                params: sub.params,
                stop_filter,
                req_seed,
                block_table: bt,
                state_slot: slot,
                prev_tokens,
                last_tok: tok0,
                target_pos: p_len,
                generated,
                cached_tokens: start_pos,
                chunk_tx: sub.chunk_tx,
                dead: false,
            });
        }

        if pf_batch.len() >= 2 {
            let mut first_toks = Vec::with_capacity(pf_batch.len());
            let pf_res = {
                let reqs: Vec<crate::qwen4_model::Q4PrefillBatchReq<'_>> = pf_batch
                    .iter()
                    .map(|(sub, slot, start_pos, bt, seed)| {
                        let temp = if sub.params.temperature <= 0.0 { 0.0 } else { sub.params.temperature };
                        let min_p = if temp <= 0.0 { 0.0 } else { sub.params.min_p };
                        let top_k = if temp <= 0.0 { 0 } else { sub.params.top_k.max(0) as usize };
                        let top_p = if temp <= 0.0 { 1.0 } else { sub.params.top_p };
                        crate::qwen4_model::Q4PrefillBatchReq {
                            tokens: &sub.prompt_tokens,
                            start_pos: *start_pos,
                            block_table: bt,
                            state_slot: *slot,
                            temp,
                            min_p,
                            top_k,
                            top_p,
                            seed: *seed,
                        }
                    })
                    .collect();
                model.forward_prefill_paged_batch(&reqs, &mut first_toks)
            };
            match pf_res {
                Ok(()) => {
                    for ((sub, slot, start_pos, bt, req_seed), tok0) in
                        pf_batch.into_iter().zip(first_toks)
                    {
                        let p_len = sub.prompt_tokens.len();
                        let max_new = sub.params.max_tokens.max(1).min(model.max_seq_len - p_len);
                        let mut stop_filter = StopFilter::new(&sub.params.stop);
                        let mut generated = 0usize;
                        let (done, _) = q4_emit_tok(
                            &tok,
                            &mut stop_filter,
                            p_len,
                            start_pos,
                            max_new,
                            &mut generated,
                            tok0,
                            &sub.chunk_tx,
                        );
                        if done {
                            q4_release_blocks(&mut free_blks, &mut block_refs, bt);
                            free_slots.push(slot);
                            continue;
                        }
                        let prev_tokens = [
                            if p_len >= 2 { sub.prompt_tokens[p_len - 2] as i64 } else { -1 },
                            if p_len >= 1 { sub.prompt_tokens[p_len - 1] as i64 } else { -1 },
                        ];
                        active.push(Q4ActiveSeq {
                            prompt_len: p_len,
                            params: sub.params,
                            stop_filter,
                            req_seed,
                            block_table: bt,
                            state_slot: slot,
                            prev_tokens,
                            last_tok: tok0,
                            target_pos: p_len,
                            generated,
                            cached_tokens: start_pos,
                            chunk_tx: sub.chunk_tx,
                            dead: false,
                        });
                    }
                }
                Err(e) => {
                    for (sub, slot, _, bt, _) in pf_batch {
                        q4_release_blocks(&mut free_blks, &mut block_refs, bt);
                        free_slots.push(slot);
                        let _ = sub.chunk_tx.send(Err(e.clone()));
                    }
                }
            }
        } else if let Some((sub, slot, start_pos, bt, req_seed)) = pf_batch.pop() {
            let p_len = sub.prompt_tokens.len();
            let max_new = sub.params.max_tokens.max(1).min(model.max_seq_len - p_len);
            let temp = if sub.params.temperature <= 0.0 { 0.0 } else { sub.params.temperature };
            let min_p = if temp <= 0.0 { 0.0 } else { sub.params.min_p };
            let top_k = if temp <= 0.0 { 0 } else { sub.params.top_k.max(0) as usize };
            let top_p = if temp <= 0.0 { 1.0 } else { sub.params.top_p };
            let use_scr_pf = model.can_screen_solo(temp, min_p, top_k, top_p);
            if let Err(e) = model.forward_prefill_paged_prefix_screened(
                &sub.prompt_tokens,
                &bt,
                slot,
                start_pos,
                None,
                None,
                false,
                false,
                use_scr_pf,
            ) {
                q4_release_blocks(&mut free_blks, &mut block_refs, bt);
                free_slots.push(slot);
                let _ = sub.chunk_tx.send(Err(e));
            } else {
                match model.sample_last_post_prefill(use_scr_pf, temp, min_p, top_k, top_p, req_seed, p_len as i64) {
                    Ok(tok0) => {
                        let mut stop_filter = StopFilter::new(&sub.params.stop);
                        let mut generated = 0usize;
                        let (done, _) = q4_emit_tok(
                            &tok,
                            &mut stop_filter,
                            p_len,
                            start_pos,
                            max_new,
                            &mut generated,
                            tok0,
                            &sub.chunk_tx,
                        );
                        if done {
                            q4_release_blocks(&mut free_blks, &mut block_refs, bt);
                            free_slots.push(slot);
                        } else {
                            let prev_tokens = [
                                if p_len >= 2 { sub.prompt_tokens[p_len - 2] as i64 } else { -1 },
                                if p_len >= 1 { sub.prompt_tokens[p_len - 1] as i64 } else { -1 },
                            ];
                            active.push(Q4ActiveSeq {
                                prompt_len: p_len,
                                params: sub.params,
                                stop_filter,
                                req_seed,
                                block_table: bt,
                                state_slot: slot,
                                prev_tokens,
                                last_tok: tok0,
                                target_pos: p_len,
                                generated,
                                cached_tokens: start_pos,
                                chunk_tx: sub.chunk_tx,
                                dead: false,
                            });
                        }
                    }
                    Err(e) => {
                        q4_release_blocks(&mut free_blks, &mut block_refs, bt);
                        free_slots.push(slot);
                        let _ = sub.chunk_tx.send(Err(e));
                    }
                }
            }
        }

        if active.is_empty() {
            continue;
        }

        // True batched CUDA-graphed decode step across all active sequences!
        let mut live_indices = Vec::with_capacity(active.len());
        let mut kv_slots = Vec::with_capacity(active.len());
        for (idx, seq) in active.iter_mut().enumerate() {
            if seq.target_pos >= model.max_seq_len {
                seq.dead = true;
                let _ = seq.chunk_tx.send(Ok(GenerationChunk {
                    text: seq.stop_filter.flush(),
                    token_id: None,
                    finish_reason: Some("length".to_string()),
                    stop_reason: None,
                    prompt_tokens: seq.prompt_len,
                    completion_tokens: seq.generated,
                    top_logprobs: Vec::new(),
                    cached_tokens: seq.cached_tokens,
                }));
                continue;
            }
            match q4_ensure_block_ref(&mut free_blks, &mut block_refs, &mut seq.block_table, seq.target_pos) {
                Ok(s) => {
                    live_indices.push(idx);
                    kv_slots.push(s);
                }
                Err(e) => {
                    seq.dead = true;
                    let _ = seq.chunk_tx.send(Err(e));
                }
            }
        }
        if !live_indices.is_empty() {
            let batch_seqs: Vec<Q4BatchSeq<'_>> = live_indices
                .iter()
                .zip(&kv_slots)
                .map(|(&idx, &kv_slot)| {
                    let seq = &active[idx];
                    let temp = if seq.params.temperature <= 0.0 { 0.0 } else { seq.params.temperature };
                    let min_p = if temp <= 0.0 { 0.0 } else { seq.params.min_p };
                    let top_k = if temp <= 0.0 { 0 } else { seq.params.top_k.max(0) as usize };
                    let top_p = if temp <= 0.0 { 1.0 } else { seq.params.top_p };
                    Q4BatchSeq {
                        tok: seq.last_tok,
                        pos: seq.target_pos as i32,
                        kv_slot,
                        state_slot: seq.state_slot,
                        prev_tokens: seq.prev_tokens,
                        block_table: &seq.block_table,
                        temp,
                        min_p,
                        top_k,
                        top_p,
                        seed: seq.req_seed,
                    }
                })
                .collect();
            match model.forward_decode_batch(&batch_seqs, &mut next_tokens) {
                Ok(()) => {
                    telemetry
                        .forward_tokens_total
                        .fetch_add(batch_seqs.len() as u64, Ordering::Relaxed);
                    telemetry.forward_steps_total.fetch_add(1, Ordering::Relaxed);
                    for (&idx, &next_tok) in live_indices.iter().zip(&next_tokens) {
                        let seq = &mut active[idx];
                        seq.prev_tokens[0] = seq.prev_tokens[1];
                        seq.prev_tokens[1] = seq.last_tok as i64;
                        seq.last_tok = next_tok;
                        seq.target_pos += 1;
                        let max_new = seq.params.max_tokens.max(1).min(model.max_seq_len - seq.prompt_len);
                        let (done, _) = q4_emit_tok(
                            &tok,
                            &mut seq.stop_filter,
                            seq.prompt_len,
                            seq.cached_tokens,
                            max_new,
                            &mut seq.generated,
                            next_tok,
                            &seq.chunk_tx,
                        );
                        if done {
                            seq.dead = true;
                        }
                    }
                }
                Err(e) => {
                    for &idx in &live_indices {
                        let seq = &mut active[idx];
                        seq.dead = true;
                        let _ = seq.chunk_tx.send(Err(e.clone()));
                    }
                }
            }
        }
        let mut i = 0;
        while i < active.len() {
            if active[i].dead {
                let s = active.remove(i);
                q4_release_blocks(&mut free_blks, &mut block_refs, s.block_table);
                free_slots.push(s.state_slot);
            } else {
                i += 1;
            }
        }
    }
}

impl AikoNativeEngine {
    pub fn load(
        model_dir: &Path,
        kernels_dll: &Path,
        device_id: i32,
        max_seq_len: usize,
        max_t: usize,
        gpu_mem_util: f64,
        local_budget_bytes: Option<u64>,
    ) -> Result<Arc<Self>, String> {
        let disable_mtp = std::env::var("AIKO_DISABLE_MTP")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let dflash_dir = std::env::var("AIKO_DFLASH_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(std::path::PathBuf::from);
        let ple_mode = std::env::var("AIKO_PLE_MODE")
            .ok()
            .map(|s| PleMode::parse(&s))
            .unwrap_or(PleMode::Auto);
        let ple_slab_dir = std::env::var("AIKO_PLE_SLAB_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(std::path::PathBuf::from);
        let lora_dir = std::env::var("AIKO_LORA_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(std::path::PathBuf::from);
        Self::load_with_full_opts(
            model_dir,
            kernels_dll,
            device_id,
            max_seq_len,
            max_t,
            gpu_mem_util,
            local_budget_bytes,
            EngineLoadOpts {
                disable_mtp,
                dflash_dir,
                ple_mode,
                ple_slab_dir,
                lora_dir,
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_with_opts(
        model_dir: &Path,
        kernels_dll: &Path,
        device_id: i32,
        max_seq_len: usize,
        max_t: usize,
        gpu_mem_util: f64,
        local_budget_bytes: Option<u64>,
        disable_mtp: bool,
        dflash_dir: Option<&Path>,
    ) -> Result<Arc<Self>, String> {
        Self::load_with_full_opts(
            model_dir,
            kernels_dll,
            device_id,
            max_seq_len,
            max_t,
            gpu_mem_util,
            local_budget_bytes,
            EngineLoadOpts {
                disable_mtp,
                dflash_dir: dflash_dir.map(|p| p.to_path_buf()),
                ple_mode: std::env::var("AIKO_PLE_MODE")
                    .ok()
                    .map(|s| PleMode::parse(&s))
                    .unwrap_or(PleMode::Auto),
                ple_slab_dir: std::env::var("AIKO_PLE_SLAB_DIR")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
                    .map(std::path::PathBuf::from),
                lora_dir: std::env::var("AIKO_LORA_DIR")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
                    .map(std::path::PathBuf::from),
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_with_full_opts(
        model_dir: &Path,
        kernels_dll: &Path,
        device_id: i32,
        max_seq_len: usize,
        max_t: usize,
        gpu_mem_util: f64,
        local_budget_bytes: Option<u64>,
        opts: EngineLoadOpts,
    ) -> Result<Arc<Self>, String> {
        let drv = Arc::new(CudaDriver::load(device_id)?);
        let k = Arc::new(AikoKernels::load(kernels_dll, device_id)?);
        let stream = drv.create_stream()?;

        if Qwen4Config::is_qwen4_dir(model_dir) {
            let tok_q4 = Arc::new(Qwen4Tokenizer::from_dir(model_dir)?);
            let weights = load_qwen4_weights(
                model_dir,
                &drv,
                stream,
                opts.ple_mode,
                opts.ple_slab_dir.as_deref(),
                opts.lora_dir.as_deref(),
            )?;
            let vocab_size = weights.cfg.text_config.vocab_size;
            let eff_ple_mode = weights.ple_table.as_ref().map(|t| t.mode);
            let vis_meta = crate::qwen4_vision::Qwen4VisionMeta::inspect(
                model_dir,
                weights.cfg.vision_config.as_ref(),
            );
            let has_vision = vis_meta.as_ref().is_some_and(|v| v.available);
            let q4_max_t = std::env::var("AIKO_Q4_MAX_T")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or_else(|| {
                    let free_gb = drv
                        .mem_get_info()
                        .map(|(free, _)| free / (1024 * 1024 * 1024))
                        .unwrap_or(0);
                    if free_gb >= 32 {
                        max_t.max(18432)
                    } else if free_gb >= 16 {
                        max_t.max(12288)
                    } else {
                        max_t.max(8192)
                    }
                })
                .clamp(256, 24576);
            let model = Qwen4Model::new(
                drv,
                k,
                stream,
                weights,
                max_seq_len,
                q4_max_t,
                gpu_mem_util,
                local_budget_bytes,
                opts.dflash_dir.as_deref(),
            )?;
            let mem_info = model.memory_breakdown(device_id.max(0) as u32);
            let ple_buckets = model
                .w
                .ple_table
                .as_ref()
                .map(|pt| Arc::clone(&pt.bucket_hits));
            let effective_max_seq_len = model.max_seq_len;
            let num_kv_blocks = model.num_kv_blocks;
            let total_kv_slots = model.total_kv_slots;
            let has_dflash2 = model.dflash.is_some();
            let stream_sync_mode = model.done_waiter.mode_name();
            let sm_arch = model.drv.sm_arch();
            let supports_cluster_launch = model.drv.supports_cluster_launch();
            let model_name = model_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("Qwen4-35B-A3B")
                .to_string();
            let telemetry = Arc::new(EngineTelemetry {
                ple_buckets,
                ..EngineTelemetry::default()
            });
            telemetry
                .kv_blocks_total
                .store(num_kv_blocks as u64, Ordering::Relaxed);
            if mem_info.spec_k > 0 {
                telemetry
                    .dynamic_mtp_k
                    .store(mem_info.spec_k as u64, Ordering::Relaxed);
            }
            let (req_tx, req_rx) = mpsc::channel();
            let tok_w = Arc::clone(&tok_q4);
            let tel_w = Arc::clone(&telemetry);
            let handle = std::thread::Builder::new()
                .name("aiko-qwen4-worker".into())
                .spawn(move || qwen4_gpu_worker_loop(model, tok_w, tel_w, req_rx))
                .map_err(|e| format!("failed to spawn qwen4 worker: {e}"))?;
            return Ok(Arc::new(Self {
                tokenizer: Arc::new(NativeTokenizer::Qwen4(tok_q4)),
                arch: NativeModelArch::Qwen4Moe,
                ple_mode: eff_ple_mode,
                has_dflash2,
                model_name,
                vocab_size,
                max_seq_len: effective_max_seq_len,
                num_kv_blocks,
                total_kv_slots,
                disable_mtp: opts.disable_mtp,
                has_vision,
                vision_cfg: None,
                stream_sync_mode,
                sm_arch,
                supports_cluster_launch,
                mem_info,
                telemetry,
                req_tx: Mutex::new(Some(req_tx)),
                worker_handle: Mutex::new(Some(handle)),
            }));
        }

        let disable_mtp = opts.disable_mtp;
        let dflash_dir = opts.dflash_dir.as_deref();
        let tokenizer = Arc::new(TekkenTokenizer::from_file(model_dir.join("tekken.json"))?);
        let (weights, _specs) =
            load_model_weights(model_dir, Arc::clone(&drv), Arc::clone(&k), stream)?;
        let vocab_size = weights.cfg.vocab_size;
        let vision_cfg = weights.cfg.vision_encoder.clone();
        let vision = if let Some(ref vc) = vision_cfg {
            PixtralVisionEncoder::from_model_dir(model_dir, vc, weights.cfg.dim)?
                .map(Arc::new)
        } else {
            None
        };
        let has_vision = vision.is_some();
        let nc_max_t = std::env::var("AIKO_MAX_T")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| {
                let free_gb = drv
                    .mem_get_info()
                    .map(|(free, _)| free / (1024 * 1024 * 1024))
                    .unwrap_or(0);
                if free_gb >= 28 {
                    max_t.max(22528)
                } else if free_gb >= 24 {
                    max_t.max(18432)
                } else if free_gb >= 16 {
                    max_t.max(12288)
                } else {
                    max_t
                }
            })
            .clamp(256, 24576);
        let model = NemoChonkModel::new_with_dflash(
            drv,
            k,
            stream,
            weights,
            max_seq_len,
            nc_max_t,
            gpu_mem_util,
            local_budget_bytes,
            dflash_dir,
        )?;
        let host_vision_bytes = vision.as_ref().map_or(0u64, |v| v.host_mmap_bytes());
        let mem_info = model.memory_breakdown(
            device_id.max(0) as u32,
            host_vision_bytes,
            disable_mtp,
        );
        let effective_max_seq_len = model.kv.max_seq_len;
        let num_kv_blocks = model.kv.num_kv_blocks;
        let total_kv_slots = model.kv.total_kv_slots;
        let has_dflash2 = model.dflash.is_some();
        let stream_sync_mode = model.done_waiter.mode_name();
        let sm_arch = model.drv.sm_arch();
        let supports_cluster_launch = model.drv.supports_cluster_launch();
        let model_name = model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("NemoChonk-Nano-95B-A7B-Preview")
            .to_string();
        let telemetry = Arc::new(EngineTelemetry::default());
        telemetry
            .kv_blocks_total
            .store(num_kv_blocks as u64, Ordering::Relaxed);
        if mem_info.spec_k > 0 {
            telemetry
                .dynamic_mtp_k
                .store(mem_info.spec_k as u64, Ordering::Relaxed);
        }
        let (req_tx, req_rx) = mpsc::channel();
        let tok_w = Arc::clone(&tokenizer);
        let tel_w = Arc::clone(&telemetry);
        let vis_w = vision.clone();
        let handle = std::thread::Builder::new()
            .name("aiko-gpu-worker".into())
            .spawn(move || {
                gpu_worker_loop(model, vis_w, tok_w, vocab_size, disable_mtp, tel_w, req_rx)
            })
            .map_err(|e| format!("failed to spawn gpu worker: {e}"))?;
        Ok(Arc::new(Self {
            tokenizer: Arc::new(NativeTokenizer::Tekken(tokenizer)),
            arch: NativeModelArch::NemoChonk,
            ple_mode: None,
            has_dflash2,
            model_name,
            vocab_size,
            max_seq_len: effective_max_seq_len,
            num_kv_blocks,
            total_kv_slots,
            disable_mtp,
            has_vision,
            vision_cfg: vision.as_ref().map(|v| v.cfg.clone()),
            stream_sync_mode,
            sm_arch,
            supports_cluster_launch,
            mem_info,
            telemetry,
            req_tx: Mutex::new(Some(req_tx)),
            worker_handle: Mutex::new(Some(handle)),
        }))
    }

    /// Cleanly stop the GPU worker thread and drop `NemoChonkModel` so all GPU VRAM is freed.
    pub fn shutdown(&self) {
        if let Ok(mut g) = self.req_tx.lock() {
            g.take();
        }
        if let Ok(mut h) = self.worker_handle.lock() {
            if let Some(jh) = h.take() {
                let _ = jh.join();
            }
        }
    }

    fn send_submit(&self, sub: WorkerSubmit) -> Result<(), String> {
        let g = self
            .req_tx
            .lock()
            .map_err(|_| "engine req_tx lock poisoned".to_string())?;
        let tx = g
            .as_ref()
            .ok_or_else(|| "engine is shutting down / unloaded".to_string())?;
        tx.send(sub)
            .map_err(|_| "GPU worker thread exited".to_string())
    }

    pub fn telemetry_snapshot(&self) -> EngineTelemetrySnapshot {
        self.telemetry.snapshot()
    }

    pub fn generate_text(
        &self,
        prompt_tokens: Vec<u32>,
        params: &SamplingParams,
        mut on_chunk: impl FnMut(GenerationChunk) -> bool,
    ) -> Result<(String, usize, usize), String> {
        self.generate_text_with_logprobs(prompt_tokens, params, 0, &mut on_chunk)
            .map(|(text, pt, ct, _)| (text, pt, ct))
    }

    pub fn preprocess_image(&self, bytes: &[u8]) -> Result<PreprocessedImage, String> {
        let vc = self
            .vision_cfg
            .as_ref()
            .ok_or_else(|| "loaded model does not have a vision encoder".to_string())?;
        preprocess_image(bytes, vc)
    }

    pub fn submit_stream_cb(
        &self,
        prompt_tokens: Vec<u32>,
        params: &SamplingParams,
        top_logprobs_k: usize,
        cb: StreamCallback,
    ) -> Result<(), String> {
        self.submit_stream_cb_mm(prompt_tokens, Vec::new(), 0, params, top_logprobs_k, cb)
    }

    pub fn submit_stream_cb_mm(
        &self,
        prompt_tokens: Vec<u32>,
        mm_images: Vec<PreprocessedImage>,
        mm_salt: u64,
        params: &SamplingParams,
        top_logprobs_k: usize,
        cb: StreamCallback,
    ) -> Result<(), String> {
        self.submit_stream_cb_mm_probed(
            prompt_tokens,
            mm_images,
            mm_salt,
            params,
            top_logprobs_k,
            None,
            cb,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn submit_stream_cb_mm_probed(
        &self,
        prompt_tokens: Vec<u32>,
        mm_images: Vec<PreprocessedImage>,
        mm_salt: u64,
        params: &SamplingParams,
        top_logprobs_k: usize,
        probe: Option<Arc<WorkerStageProbe>>,
        cb: StreamCallback,
    ) -> Result<(), String> {
        let precomputed_hashes = if self.arch == NativeModelArch::Qwen4Moe {
            Vec::new()
        } else {
            crate::prefix_cache::precompute_block_hashes(&prompt_tokens, mm_salt)
        };
        self.send_submit(WorkerSubmit {
            prompt_tokens,
            precomputed_hashes,
            mm_images,
            mm_salt,
            params: params.clone(),
            top_logprobs_k,
            prompt_logprobs_k: None,
            prompt_lp_tx: None,
            allow_zero_max_tokens: false,
            chunk_tx: ChunkSink::cb(cb, probe),
        })
    }

    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub fn generate_with_prompt_logprobs(
        &self,
        prompt_tokens: Vec<u32>,
        params: &SamplingParams,
        top_logprobs_k: usize,
        prompt_logprobs_k: Option<usize>,
        allow_zero_max_tokens: bool,
        on_chunk: impl FnMut(GenerationChunk) -> bool,
    ) -> Result<
        (
            String,
            usize,
            usize,
            Vec<Vec<(String, f32)>>,
            Option<Vec<Option<PromptLogprobRow>>>,
            Vec<u32>,
            Option<String>,
            usize,
        ),
        String,
    > {
        self.generate_with_options(
            prompt_tokens,
            Vec::new(),
            0,
            params,
            top_logprobs_k,
            prompt_logprobs_k,
            allow_zero_max_tokens,
            on_chunk,
        )
    }

    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub fn generate_with_options(
        &self,
        prompt_tokens: Vec<u32>,
        mm_images: Vec<PreprocessedImage>,
        mm_salt: u64,
        params: &SamplingParams,
        top_logprobs_k: usize,
        prompt_logprobs_k: Option<usize>,
        allow_zero_max_tokens: bool,
        on_chunk: impl FnMut(GenerationChunk) -> bool,
    ) -> Result<
        (
            String,
            usize,
            usize,
            Vec<Vec<(String, f32)>>,
            Option<Vec<Option<PromptLogprobRow>>>,
            Vec<u32>,
            Option<String>,
            usize,
        ),
        String,
    > {
        self.generate_with_options_probed(
            prompt_tokens,
            mm_images,
            mm_salt,
            params,
            top_logprobs_k,
            prompt_logprobs_k,
            allow_zero_max_tokens,
            None,
            on_chunk,
        )
    }

    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub fn generate_with_options_probed(
        &self,
        prompt_tokens: Vec<u32>,
        mm_images: Vec<PreprocessedImage>,
        mm_salt: u64,
        params: &SamplingParams,
        top_logprobs_k: usize,
        prompt_logprobs_k: Option<usize>,
        allow_zero_max_tokens: bool,
        probe: Option<Arc<WorkerStageProbe>>,
        mut on_chunk: impl FnMut(GenerationChunk) -> bool,
    ) -> Result<
        (
            String,
            usize,
            usize,
            Vec<Vec<(String, f32)>>,
            Option<Vec<Option<PromptLogprobRow>>>,
            Vec<u32>,
            Option<String>,
            usize,
        ),
        String,
    > {
        let prompt_len = prompt_tokens.len();
        let (chunk_tx, chunk_rx) = mpsc::channel();
        let (plp_tx, plp_rx) = if prompt_logprobs_k.is_some() {
            let (a, b) = mpsc::channel();
            (Some(a), Some(b))
        } else {
            (None, None)
        };
        let precomputed_hashes = if self.arch == NativeModelArch::Qwen4Moe {
            Vec::new()
        } else {
            crate::prefix_cache::precompute_block_hashes(&prompt_tokens, mm_salt)
        };
        self.send_submit(WorkerSubmit {
            prompt_tokens,
            precomputed_hashes,
            mm_images,
            mm_salt,
            params: params.clone(),
            top_logprobs_k,
            prompt_logprobs_k,
            prompt_lp_tx: plp_tx,
            allow_zero_max_tokens,
            chunk_tx: ChunkSink::chan(chunk_tx, probe),
        })?;
        let mut full_text = String::new();
        let mut generated = 0usize;
        let mut cached_toks = 0usize;
        let mut all_top_lp = Vec::new();
        let mut gen_ids = Vec::new();
        let mut stop_reason = None;
        while let Ok(item) = chunk_rx.recv() {
            let chunk = item?;
            full_text.push_str(&chunk.text);
            generated = chunk.completion_tokens;
            cached_toks = chunk.cached_tokens;
            if let Some(tid) = chunk.token_id {
                gen_ids.push(tid);
            }
            if chunk.stop_reason.is_some() {
                stop_reason = chunk.stop_reason.clone();
            }
            if top_logprobs_k > 0 && !chunk.top_logprobs.is_empty() {
                all_top_lp.push(chunk.top_logprobs.clone());
            }
            let finished = chunk.finish_reason.is_some();
            if !on_chunk(chunk) || finished {
                break;
            }
        }
        let plp_rows = match plp_rx {
            Some(rx) => Some(rx.recv().map_err(|_| "prompt_logprobs channel closed".to_string())??),
            None => None,
        };
        Ok((
            full_text,
            prompt_len,
            generated,
            all_top_lp,
            plp_rows,
            gen_ids,
            stop_reason,
            cached_toks,
        ))
    }

    #[allow(clippy::type_complexity)]
    pub fn generate_text_with_logprobs(
        &self,
        prompt_tokens: Vec<u32>,
        params: &SamplingParams,
        top_logprobs_k: usize,
        on_chunk: impl FnMut(GenerationChunk) -> bool,
    ) -> Result<(String, usize, usize, Vec<Vec<(String, f32)>>), String> {
        self.generate_with_prompt_logprobs(
            prompt_tokens,
            params,
            top_logprobs_k,
            None,
            false,
            on_chunk,
        )
        .map(|(text, pt, ct, top_lps, _, _, _, _)| (text, pt, ct, top_lps))
    }

    pub fn encode_chat_full(
        &self,
        messages: &[ChatMessage],
        tools_json: Option<&str>,
        reasoning_effort: Option<&str>,
        enable_thinking: Option<bool>,
    ) -> Vec<u32> {
        let is_tekken = self.tokenizer.is_tekken();
        let raw_eff = match (enable_thinking, reasoning_effort) {
            (Some(false), _) | (_, Some("none")) | (_, Some("off")) => "none",
            (_, Some(r)) if !r.trim().is_empty() => r.trim(),
            _ => "high",
        };
        // Mistral v15 / Mistral 5 Nano (Tekken) supports `low | high | max` inside
        // `[MODEL_SETTINGS]` and falls back to `high` if omitted or given `"none"`.
        let eff = if is_tekken {
            match raw_eff {
                "none" | "off" | "minimal" => "low",
                "xhigh" => "max",
                other => other,
            }
        } else {
            raw_eff
        };
        let include = eff != "none" || is_tekken;
        self.tokenizer.format_chat_messages_with_tools(
            messages,
            tools_json,
            Some(eff),
            include,
        )
    }

    pub fn encode_chat_opts(
        &self,
        messages: &[ChatMessage],
        reasoning_effort: Option<&str>,
        enable_thinking: Option<bool>,
    ) -> Vec<u32> {
        self.encode_chat_full(messages, None, reasoning_effort, enable_thinking)
    }

    pub fn encode_chat(&self, messages: &[ChatMessage]) -> Vec<u32> {
        self.encode_chat_opts(messages, None, None)
    }
}
