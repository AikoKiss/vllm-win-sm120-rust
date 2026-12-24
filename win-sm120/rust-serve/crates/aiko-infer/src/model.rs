//! Pure-Rust + CUDA `NemoChonkModel` forward pass (zero Python, zero LibTorch).
//!
//! Optimized fast path:
//! - Stacked fused GDP `wqkv` (`1` GEMM/GEMV instead of `3*M` launches)
//! - Lossless `bf16_c12` weight compression on LM head & `M=1` BF16 trunk weights
//! - Chained fused `wide_write_read_rms_norm` (cuts wide-residual passes in half: 177 -> 89)
//! - Swizzled F8_128x4 MXFP4 expert scales (`sf_is_swizzled = 1`)
//! - CUDA-graph-safe `sparse_mqa_fp8_decode_causal_devpos`
//! - Full 44-block `M=1` decode + LM head + `sample_filter_f32` captured into a single `CUgraphExec`
//! - Pinned host staging + `ParkMode::Spin` event wait + 2,064 B lossless D2H candidate sampling

use crate::abliteration::f32_to_bf16_bits;
use crate::capture::{retention_vec, stream_read_weights, write_vec, CaptureState, StepCaptureCfg};
use crate::config::{FfnKind, MixerKind};
use crate::kernels_ffi::{
    AikoKernels, AikoSampleFilterOut, CuEvent, CuStream, CudaDriver, CudaGraphExec, GpuBuf,
    PinnedBuf,
};
use crate::loader::{LoadedWeights, MtpWeights, MxFp8Linear};
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;

const SAMPLE_FILTER_BYTES: usize = std::mem::size_of::<AikoSampleFilterOut>();
const SPIN_LIMIT_US: u32 = 20_000;
const MAX_VERIFY_M: usize = 6; // k_draft up to 5 => verify M = k + 1 up to 6
pub const MAX_SPEC_K: usize = 5;
const GDP_SLOTS: usize = 6;
pub const KV_BLOCK_SIZE: usize = 64;
pub const DEFAULT_MAX_SEQ_LEN: usize = 1_048_576;
pub const MAX_BLOCKS_PER_SEQ: usize = 16_384; // 16,384 * 64 = 1,048,576 tokens (1M)
const IDX_SCORES_FLOATS: usize = 64 * 1024 * 1024; // 256 MiB flat tiled indexer budget (64 rows @ 1M keys == MAX_BATCH_M)
pub const MAX_GDP_SLOTS: usize = 64;
pub const MAX_BATCH_SEQS: usize = 64;
pub const MAX_BATCH_M: usize = 64;
const SCR_MAX_CAND_PER_ROW: usize = 32_768;
const SCR_MAX_SPARSE_DRAFT: usize = 8_192;
const KV_BF16_WS_MAX_TOKS: usize = 32_768; // 32 MiB L2-friendly pre-dequantized BF16 KV workspace

// Byte offsets inside `ModelScratch::batch_meta_dev` (8,192 B total, 16-byte aligned).
const BM_OFF_IDS: u64 = 0; // i32[64] (256 B)
const BM_OFF_POS: u64 = 256; // i32[64] (256 B)
const BM_OFF_SLOTS: u64 = 512; // i32[64] (256 B)
const BM_OFF_TOK_SEQ: u64 = 768; // i32[64] (256 B)
const BM_OFF_ROW_ENDS: u64 = 1024; // i32[64] (256 B)
const BM_OFF_QSL: u64 = 1280; // i32[65] (260 B)
const BM_OFF_PREV_SLOTS: u64 = 1552; // i32[64] (256 B)
const BM_OFF_DST_SLOTS: u64 = 1808; // i32[64] (256 B)
const BM_OFF_HAS_INIT: u64 = 2064; // u8[64] (64 B)
const BM_OFF_MTP_IDS: u64 = 2128; // i32[64] (256 B)
const BM_OFF_MTP_POS: u64 = 2384; // i32[64] (256 B)
const BM_OFF_MTP_SLOTS: u64 = 2640; // i32[64] (256 B)
const BM_OFF_MTP_TOK_SEQ: u64 = 2896; // i32[64] (256 B)
const BM_OFF_GATHER_HID: u64 = 3152; // i32[64] (256 B)
const BM_OFF_LAST_IDX: u64 = 3408; // i32[64] (256 B)
const BM_OFF_STAGE_BCNT: u64 = 3664; // i32[1] (4 B)
const BM_META_BYTES: usize = 8192;

#[derive(Clone, Copy)]
struct BatchMetaPtrs {
    ids: u64,
    pos: u64,
    slots: u64,
    tok_seq: u64,
    row_ends: u64,
    qsl: u64,
    prev_slot: u64,
    dst_slots: u64,
    has_init: u64,
}

// Byte offsets inside `ModelScratch::batch_scr_params` (7,776 B total, 8-byte aligned).
const BSCR_OFF_IDX_MAP_I64: u64 = 0; // i64[64] (512 B)
const BSCR_OFF_EXP_IDX_I32: u64 = 512; // i32[64] (256 B)
const BSCR_OFF_CU_LOGITS_I32: u64 = 768; // i32[65] (260 B)
const BSCR_OFF_IDX_MAP_I32: u64 = 1040; // i32[64] (256 B)
const BSCR_OFF_PREFILL_LEN_I32: u64 = 1296; // i32[64] (256 B)
const BSCR_OFF_ALLOW_SPARSE_U8: u64 = 1552; // u8[64] (64 B)
const BSCR_OFF_TEMP_F32: u64 = 1616; // f32[64] (256 B)
const BSCR_OFF_MIN_P_F32: u64 = 1872; // f32[64] (256 B)
const BSCR_OFF_SEEDS_I64: u64 = 2128; // i64[64] (512 B)
const BSCR_OFF_DRAFT_POS_I64: u64 = 2640; // i64[64] (512 B)
const BSCR_OFF_DRAFT_STEP_I64: u64 = 3152; // i64[1] (8 B)
const BSCR_OFF_VERIFY_POS_I64: u64 = 3160; // i64[64] (512 B)
const BSCR_OFF_OUT_DRAFT_TOK_I64: u64 = 3672; // i64[64] (512 B)
const BSCR_OFF_OUT_NUM_SAMPLED_I32: u64 = 4184; // i32[64] (256 B)
const BSCR_OFF_OUT_SAMPLED_I64: u64 = 4440; // i64[384] (3072 B: 64 * (MAX_SPEC_K + 1))
const BSCR_OFF_OUT_ARGMAX_VALS_F32: u64 = 7512; // f32[64] (256 B)
const BSCR_PARAMS_BYTES: usize = 7776;

// Byte offsets inside `ModelScratch::scr_params_dev` (256 B total, 8-byte aligned).
const SCR_OFF_IDX_MAP_I64: u64 = 0; // i64[1]
const SCR_OFF_EXP_IDX_I32: u64 = 8; // i32[6]
const SCR_OFF_IDX_MAP_I32: u64 = 32; // i32[1]
const SCR_OFF_PREFILL_LEN_I32: u64 = 40; // i32[1]
const SCR_OFF_ALLOW_SPARSE_U8: u64 = 44; // u8[1]
const SCR_OFF_TEMP_F32: u64 = 48; // f32[1]
const SCR_OFF_MIN_P_F32: u64 = 52; // f32[1]
const SCR_OFF_SEEDS_I64: u64 = 64; // i64[1]
const SCR_OFF_DRAFT_POS_I64: u64 = 72; // i64[1]
const SCR_OFF_DRAFT_STEP_I64: u64 = 80; // i64[1]
const SCR_OFF_CU_LOGITS_I32: u64 = 88; // i32[2] (contiguous with VERIFY_POS_I64!)
const SCR_OFF_VERIFY_POS_I64: u64 = 96; // i64[6]
const SCR_OFF_OUT_DRAFT_TOK_I64: u64 = 144; // i64[1]
const SCR_OFF_OUT_SAMPLED_I64: u64 = 152; // i64[6]
const SCR_OFF_OUT_NUM_SAMPLED_I32: u64 = 200; // i32[1]
const SCR_OFF_OUT_ARGMAX_VALS_F32: u64 = 208; // f32[6]
const SCR_PARAMS_BYTES: usize = 256;

pub struct KvStatePool {
    /// Per-DSA-layer FP8 528B KV rows `[max_seq_len, 528]`.
    pub dsa_kv: Vec<GpuBuf>,
    /// Per-DSA-layer FP8 132B indexer K rows `[max_seq_len, 132]`.
    pub dsa_idx_k: Vec<GpuBuf>,
    /// Optional MTP DSA BF16 KV rows `[max_seq_len, 512]` (`mtp.dsa.fp8_kv_cache = false`).
    pub mtp_kv_bf16: Option<GpuBuf>,
    /// Optional MTP DSA FP8 132B indexer K rows `[max_seq_len, 132]`.
    pub mtp_idx_k: Option<GpuBuf>,
    /// Per-GDP-layer conv1d state `[GDP_SLOTS, qkv_dim, 3]` BF16.
    pub gdp_conv: Vec<GpuBuf>,
    /// Per-GDP-layer recurrent state `[GDP_SLOTS, HV, V, 128]` F32.
    pub gdp_ssm: Vec<GpuBuf>,
    pub max_seq_len: usize,
    pub max_seqs: usize,
    pub num_kv_blocks: usize,
    pub total_kv_slots: usize,
}

pub struct ModelScratch {
    pub ids_i32: GpuBuf,
    pub pos_i32: GpuBuf,
    pub qsl_i32: GpuBuf,
    pub state_idx_i32: GpuBuf,
    pub has_init_u8: GpuBuf,
    /// Contiguous 32B decode metadata for single-H2D launch:
    /// `[id:i32@0, pos:i32@4, qsl0:i32@8, qsl1:i32@12, sidx:i32@16, has_init:u8@20]`
    pub decode_meta_dev: GpuBuf,
    /// Contiguous 128B speculative verify metadata for single-H2D launch:
    /// `ids[6]@0, pos[6]@24, qsl[2]@48, prev_slot@56, num_acc@60, sidx_6[6]@64, has_init@88`
    pub verify_meta_dev: GpuBuf,
    /// Contiguous 64B MTP step metadata (`ids[6]@0, pos[6]@24`)
    pub mtp_meta_dev: GpuBuf,
    pub streams: GpuBuf,
    pub new_streams: GpuBuf,
    pub norm_x: GpuBuf,
    pub sc_x: GpuBuf,
    pub target_hidden_save: GpuBuf,
    pub mtp_emb: GpuBuf,
    pub mtp_cat: GpuBuf,
    pub mtp_res0: GpuBuf,
    pub mtp_res1: GpuBuf,
    pub mtp_h_out: GpuBuf,
    pub mtp_step_h_in: GpuBuf,
    pub qkv: GpuBuf,
    pub gate_buf: GpuBuf,
    pub decay_beta_buf: GpuBuf,
    pub q_norm: GpuBuf,
    pub k_exp: GpuBuf,
    pub v_exp: GpuBuf,
    pub g_exp: GpuBuf,
    pub beta_exp: GpuBuf,
    pub gdp_rec: GpuBuf,
    pub attn_out: GpuBuf,
    pub attn_norm_out: GpuBuf,
    pub proj_out: GpuBuf,
    pub ffn_h: GpuBuf,
    pub router_logits: GpuBuf,
    pub topk_w: GpuBuf,
    pub topk_ids: GpuBuf,
    pub latent_in: GpuBuf,
    pub moe_inter: GpuBuf,
    pub latent_out: GpuBuf,
    pub routed_out: GpuBuf,
    pub shared_out: GpuBuf,
    pub mqa_qkv: GpuBuf,
    pub mqa_q: GpuBuf,
    pub kv_bf16_ws: GpuBuf,
    pub idx_q_in: GpuBuf,
    pub idx_q: GpuBuf,
    pub idx_q_fp8: GpuBuf,
    pub idx_kw: GpuBuf,
    pub idx_w_f32: GpuBuf,
    pub idx_scores: GpuBuf,
    pub idx_scores_floats: usize,
    pub idx_topk_ids: GpuBuf,
    pub idx_row_ends: GpuBuf,
    pub moe_grouped_meta: GpuBuf,
    pub moe_cutlass_meta: GpuBuf,
    pub moe_a_fp8: GpuBuf,
    pub moe_a_sf: GpuBuf,
    pub moe_h_bf16: GpuBuf,
    pub moe_h_fp8: GpuBuf,
    pub moe_h_sf: GpuBuf,
    pub moe_cutlass_ws: GpuBuf,
    pub act_fp8: GpuBuf,
    pub act_sf: GpuBuf,
    pub lt_ws: GpuBuf,
    pub side_lt_ws: GpuBuf,
    pub lm_logits_f32: GpuBuf,
    pub filter_out_dev: GpuBuf,
    pub filter_ws_max: GpuBuf,
    pub filter_ws_idx: GpuBuf,
    pub scr_ub: GpuBuf,
    pub scr_meta: GpuBuf,
    pub scr_cand_ids: GpuBuf,
    pub scr_cand_logits: GpuBuf,
    pub scr_q_dense: GpuBuf,
    pub scr_xq8: GpuBuf,
    pub scr_xs: GpuBuf,
    pub scr_xrn: GpuBuf,
    pub draft_cand_cnt: GpuBuf,
    pub draft_cand_ids: GpuBuf,
    pub draft_cand_probs: GpuBuf,
    pub scr_params_dev: GpuBuf,
    // Paged multi-sequence continuous batching buffers (all fixed GPU addresses)
    pub batch_slots_i32: GpuBuf,
    pub batch_tok_seq_i32: GpuBuf,
    pub batch_block_tables_i32: GpuBuf,
    pub batch_qsl_i32: GpuBuf,
    pub batch_prev_slot_i32: GpuBuf,
    pub batch_dst_slots_i32: GpuBuf,
    pub batch_has_init_u8: GpuBuf,
    pub batch_gather_idx_i32: GpuBuf,
    pub batch_last_idx_i32: GpuBuf,
    pub batch_mtp_ids_i32: GpuBuf,
    pub batch_mtp_pos_i32: GpuBuf,
    pub batch_mtp_slots_i32: GpuBuf,
    pub batch_mtp_tok_seq_i32: GpuBuf,
    pub batch_mtp_h_in: GpuBuf,
    pub batch_verify_ids_i32: GpuBuf,
    pub batch_scr_params: GpuBuf,
    pub batch_meta_dev: GpuBuf,
    pub last_h_stage: GpuBuf, // [dim] BF16 staged row for deferred prefix snapshot
    pub max_t: usize,
}

impl KvStatePool {
    pub fn total_vram_bytes(&self) -> (u64, u64) {
        let kv_only: u64 = self
            .dsa_kv
            .iter()
            .chain(self.dsa_idx_k.iter())
            .map(|b| b.bytes as u64)
            .sum::<u64>()
            + self.mtp_kv_bf16.as_ref().map_or(0, |b| b.bytes as u64)
            + self.mtp_idx_k.as_ref().map_or(0, |b| b.bytes as u64);
        let gdp_only: u64 = self
            .gdp_conv
            .iter()
            .chain(self.gdp_ssm.iter())
            .map(|b| b.bytes as u64)
            .sum();
        (kv_only + gdp_only, kv_only)
    }
}

impl ModelScratch {
    pub fn total_vram_bytes(&self) -> u64 {
        (self.ids_i32.bytes
            + self.pos_i32.bytes
            + self.qsl_i32.bytes
            + self.state_idx_i32.bytes
            + self.has_init_u8.bytes
            + self.decode_meta_dev.bytes
            + self.verify_meta_dev.bytes
            + self.mtp_meta_dev.bytes
            + self.streams.bytes
            + self.new_streams.bytes
            + self.norm_x.bytes
            + self.sc_x.bytes
            + self.target_hidden_save.bytes
            + self.mtp_emb.bytes
            + self.mtp_cat.bytes
            + self.mtp_res0.bytes
            + self.mtp_res1.bytes
            + self.mtp_h_out.bytes
            + self.mtp_step_h_in.bytes
            + self.qkv.bytes
            + self.gate_buf.bytes
            + self.decay_beta_buf.bytes
            + self.q_norm.bytes
            + self.k_exp.bytes
            + self.v_exp.bytes
            + self.g_exp.bytes
            + self.beta_exp.bytes
            + self.gdp_rec.bytes
            + self.attn_out.bytes
            + self.attn_norm_out.bytes
            + self.proj_out.bytes
            + self.ffn_h.bytes
            + self.router_logits.bytes
            + self.topk_w.bytes
            + self.topk_ids.bytes
            + self.latent_in.bytes
            + self.moe_inter.bytes
            + self.latent_out.bytes
            + self.routed_out.bytes
            + self.shared_out.bytes
            + self.mqa_qkv.bytes
            + self.mqa_q.bytes
            + self.kv_bf16_ws.bytes
            + self.idx_q_in.bytes
            + self.idx_q.bytes
            + self.idx_q_fp8.bytes
            + self.idx_kw.bytes
            + self.idx_w_f32.bytes
            + self.idx_scores.bytes
            + self.idx_topk_ids.bytes
            + self.idx_row_ends.bytes
            + self.moe_grouped_meta.bytes
            + self.moe_cutlass_meta.bytes
            + self.moe_a_fp8.bytes
            + self.moe_a_sf.bytes
            + self.moe_h_bf16.bytes
            + self.moe_h_fp8.bytes
            + self.moe_h_sf.bytes
            + self.moe_cutlass_ws.bytes
            + self.act_fp8.bytes
            + self.act_sf.bytes
            + self.lt_ws.bytes
            + self.side_lt_ws.bytes
            + self.lm_logits_f32.bytes
            + self.filter_out_dev.bytes
            + self.filter_ws_max.bytes
            + self.filter_ws_idx.bytes
            + self.scr_ub.bytes
            + self.scr_meta.bytes
            + self.scr_cand_ids.bytes
            + self.scr_cand_logits.bytes
            + self.scr_q_dense.bytes
            + self.scr_xq8.bytes
            + self.scr_xs.bytes
            + self.scr_xrn.bytes
            + self.draft_cand_cnt.bytes
            + self.draft_cand_ids.bytes
            + self.draft_cand_probs.bytes
            + self.scr_params_dev.bytes
            + self.batch_slots_i32.bytes
            + self.batch_tok_seq_i32.bytes
            + self.batch_block_tables_i32.bytes
            + self.batch_qsl_i32.bytes
            + self.batch_prev_slot_i32.bytes
            + self.batch_dst_slots_i32.bytes
            + self.batch_has_init_u8.bytes
            + self.batch_gather_idx_i32.bytes
            + self.batch_last_idx_i32.bytes
            + self.batch_mtp_ids_i32.bytes
            + self.batch_mtp_pos_i32.bytes
            + self.batch_mtp_slots_i32.bytes
            + self.batch_mtp_tok_seq_i32.bytes
            + self.batch_mtp_h_in.bytes
            + self.batch_verify_ids_i32.bytes
            + self.batch_scr_params.bytes
            + self.batch_meta_dev.bytes
            + self.last_h_stage.bytes) as u64
    }
}

pub struct DecodeGraphCache {
    pub exec: CudaGraphExec,
    pub inv_temp_bits: u32,
    pub cutoff_bits: u32,
}

const NC_PROF_NAMES: &[&str] = &[
    "embed",
    "wide_norm",
    "gdp_gemm",
    "gdp_kern",
    "dsa_gemm",
    "dsa_idx",
    "dsa_prep",
    "dsa_mqa",
    "moe_routed",
    "moe_shared",
    "dense_ffn",
];

struct NcProf {
    events: Vec<CuEvent>,
    spans: std::cell::RefCell<Vec<(usize, usize)>>,
    ev_cursor: std::cell::Cell<usize>,
}

impl NcProf {
    fn new(drv: &CudaDriver) -> Result<Self, String> {
        let mut events = Vec::with_capacity(2048);
        for _ in 0..2048 {
            events.push(drv.create_timed_event()?);
        }
        Ok(Self {
            events,
            spans: std::cell::RefCell::new(Vec::with_capacity(1024)),
            ev_cursor: std::cell::Cell::new(0),
        })
    }

    fn reset(&self) {
        self.spans.borrow_mut().clear();
        self.ev_cursor.set(0);
    }

    fn mark(&self, stream: CuStream) -> Option<usize> {
        let i = self.ev_cursor.get();
        if i >= self.events.len() {
            return None;
        }
        if self.events[i].record(stream).is_err() {
            return None;
        }
        self.ev_cursor.set(i + 1);
        Some(i)
    }

    fn span<F: FnOnce() -> Result<(), String>>(
        &self,
        slot: usize,
        stream: CuStream,
        f: F,
    ) -> Result<(), String> {
        let a = self.mark(stream);
        f()?;
        let b = self.mark(stream);
        if let (Some(ia), Some(ib)) = (a, b) {
            self.spans.borrow_mut().push((slot, (ia << 16) | ib));
        }
        Ok(())
    }

    fn flush(&self, drv: &CudaDriver, tag: &str) {
        let spans = self.spans.borrow();
        if spans.is_empty() {
            return;
        }
        let mut tot = [0.0_f64; NC_PROF_NAMES.len()];
        let mut grand = 0.0_f64;
        for &(slot, packed) in spans.iter() {
            let ia = packed >> 16;
            let ib = packed & 0xffff;
            if let Ok(ms) = drv.event_elapsed_ms(&self.events[ia], &self.events[ib]) {
                tot[slot] += ms as f64;
                grand += ms as f64;
            }
        }
        let mut parts = Vec::new();
        for (i, &name) in NC_PROF_NAMES.iter().enumerate() {
            if tot[i] > 0.005 {
                parts.push(format!("{name}={:.3}", tot[i]));
            }
        }
        eprintln!("[NCPROF] {tag} total={grand:.3}ms | {}", parts.join(" "));
    }
}

pub struct NemoChonkModel {
    pub drv: Arc<CudaDriver>,
    pub k: Arc<AikoKernels>,
    pub stream: CuStream,
    pub side_stream: CuStream,
    pub moe_fork_ev: CuEvent,
    pub moe_join_ev: CuEvent,
    pub gdp_dma_ev: CuEvent,
    pub gdp_dma_pending: bool,
    pub pf_meta_ev: CuEvent,
    pub pf_meta_pending: bool,
    pub aux_copy_stream: CuStream,
    pub aux_copy_ev: CuEvent,
    pub aux_copy_pending: bool,
    pub moe_overlap_enabled: bool,
    pub moe_fork_after_gdp_in: bool,
    pub moe_t1_max_m: usize,
    pub moe_decode_t1_max_m: usize,
    pub moe_t2_max_m: usize,
    pub w: LoadedWeights,
    pub kv: KvStatePool,
    pub sc: ModelScratch,
    pub done_waiter: crate::kernels_ffi::StreamWaiter,
    pub pin_in: PinnedBuf,     // up to 32 KiB disjoint staged H2D meta
    pub pin_bt: PinnedBuf,     // up to 128 KiB staged block tables
    pub pin_out: PinnedBuf,    // up to 8 KiB staged D2H screened outputs
    pub pin_filter: PinnedBuf, // MAX_BATCH_M * AikoSampleFilterOut
    pub pin_gdp: PinnedBuf,    // reusable host pinned GDP snapshot DMA buffer (0 B GPU VRAM!)
    pub pin_pf_meta: PinnedBuf, // pinned staging buffer for prefill metadata (eliminates WDDM bounce stalls)
    pub pf_ids: Vec<i32>,
    pub pf_pos: Vec<i32>,
    pub pf_slots: Vec<i32>,
    pub pf_tok_seq: Vec<i32>,
    pub pf_row_ends: Vec<i32>,
    pub decode_graph: Option<DecodeGraphCache>,
    pub verify_graphs: [Option<DecodeGraphCache>; MAX_VERIFY_M],
    pub mtp_graphs: [Option<DecodeGraphCache>; MAX_VERIFY_M],
    pub mtp_update_graphs: HashMap<(usize, bool, u8), CudaGraphExec>,
    pub mtp_draft_verify_graphs: HashMap<(usize, bool, bool, u8), CudaGraphExec>,
    pub batch_decode_graphs: HashMap<(usize, usize, bool, bool, bool, u8), CudaGraphExec>,
    pub batch_mtp_update_graphs: HashMap<(usize, usize, usize, u8), CudaGraphExec>,
    pub graph_disabled: bool,
    pub cap_active: std::sync::atomic::AtomicBool,
    pub cap_state: std::sync::Mutex<CaptureState>,
    pub cap_step_cfg: std::sync::Mutex<Option<StepCaptureCfg>>,
    pub active_mm: Option<(GpuBuf, Vec<usize>)>,
    pub dflash: Option<crate::dflash2::DFlash2State>,
    pub dflash_verify_graphs: HashMap<u8, CudaGraphExec>,
    nc_prof: Option<NcProf>,
}

pub struct PromptLogprobRow {
    pub target_logprob: f32,
    pub target_rank: usize,
    pub top_k: Vec<(u32, f32)>,
}

impl Drop for NemoChonkModel {
    fn drop(&mut self) {
        let _ = self.drv.ensure_current();
        if self.stream != 0 {
            let _ = self.drv.sync_stream(self.stream);
        }
        if self.side_stream != 0 {
            let _ = self.drv.sync_stream(self.side_stream);
        }
        if self.aux_copy_stream != 0 {
            let _ = self.drv.sync_stream(self.aux_copy_stream);
        }
        // Destroy all captured CUDA graphs before freeing streams and buffers.
        self.decode_graph = None;
        for g in &mut self.verify_graphs {
            *g = None;
        }
        for g in &mut self.mtp_graphs {
            *g = None;
        }
        self.mtp_update_graphs.clear();
        self.mtp_draft_verify_graphs.clear();
        self.batch_decode_graphs.clear();
        self.batch_mtp_update_graphs.clear();
        self.dflash_verify_graphs.clear();
        if let Some(ref mut df) = self.dflash {
            df.clear_graphs();
        }
        self.dflash = None;
        self.active_mm = None;
        if self.aux_copy_stream != 0 {
            self.drv.destroy_stream(self.aux_copy_stream);
            self.aux_copy_stream = 0;
        }
        if self.side_stream != 0 {
            self.drv.destroy_stream(self.side_stream);
            self.side_stream = 0;
        }
        if self.stream != 0 {
            self.drv.destroy_stream(self.stream);
            self.stream = 0;
        }
    }
}

impl NemoChonkModel {
    pub fn memory_breakdown(
        &self,
        gpu_index: u32,
        host_vision_bytes: u64,
        disable_mtp: bool,
    ) -> crate::engine::EngineMemoryBreakdown {
        let (df_w, df_kv, df_sc) = self
            .dflash
            .as_ref()
            .map_or((0u64, 0u64, 0u64), |d| d.memory_breakdown());
        let gpu_weight_bytes = self.w.total_vram_bytes + df_w;
        let aux_fast = self.w.fast_path_aux_vram_bytes();
        let gpu_base_weight_bytes = gpu_weight_bytes.saturating_sub(aux_fast);
        let gpu_routed_moe_bytes = self.w.routed_moe_vram_bytes();
        let gpu_trunk_and_drafter_bytes = gpu_weight_bytes.saturating_sub(gpu_routed_moe_bytes);
        let (kv_total, kv_only) = self.kv.total_vram_bytes();
        let kv_cache_bytes = kv_total + df_kv;
        let gpu_scratch_bytes = self.sc.total_vram_bytes() + df_sc;
        let bytes_per_kv_block = if self.kv.num_kv_blocks > 0 {
            kv_only / (self.kv.num_kv_blocks as u64)
        } else {
            0
        };
        let num_layers = self.w.blocks.len();
        let num_moe_layers = self.w.blocks.iter().filter(|b| b.moe.is_some()).count();
        let num_experts = self.w.cfg.moe.num_experts;
        let top_k_experts = self.w.cfg.moe.num_experts_per_tok;
        let (spec_method, spec_k) = if let Some(ref df) = self.dflash {
            ("DFlash-2", df.w.cfg.num_spec_tokens())
        } else if !disable_mtp && self.w.mtp.is_some() {
            ("MTP", MAX_SPEC_K)
        } else {
            ("none", 0)
        };
        crate::engine::EngineMemoryBreakdown {
            gpu_index,
            gpu_weight_bytes,
            gpu_base_weight_bytes,
            gpu_routed_moe_bytes,
            gpu_trunk_and_drafter_bytes,
            kv_cache_bytes,
            gpu_scratch_bytes,
            host_embedding_bytes: 0,
            host_vision_bytes,
            host_weight_bytes: 0,
            ssd_spill_bytes: 0,
            ssd_spill_items: 0,
            bytes_per_kv_block,
            bytes_per_state_slot: 0,
            num_layers,
            num_moe_layers,
            num_experts,
            top_k_experts,
            total_routed_experts: num_moe_layers * num_experts,
            max_concurrent_slots: MAX_BATCH_SEQS,
            spec_method,
            spec_k,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        drv: Arc<CudaDriver>,
        k: Arc<AikoKernels>,
        stream: CuStream,
        w: LoadedWeights,
        max_seq_len: usize,
        max_t: usize,
        gpu_mem_util: f64,
        local_budget_bytes: Option<u64>,
    ) -> Result<Self, String> {
        Self::new_with_dflash(
            drv,
            k,
            stream,
            w,
            max_seq_len,
            max_t,
            gpu_mem_util,
            local_budget_bytes,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_dflash(
        drv: Arc<CudaDriver>,
        k: Arc<AikoKernels>,
        stream: CuStream,
        w: LoadedWeights,
        max_seq_len: usize,
        max_t: usize,
        gpu_mem_util: f64,
        local_budget_bytes: Option<u64>,
        dflash_dir: Option<&std::path::Path>,
    ) -> Result<Self, String> {
        let h = w.cfg.dim;
        let ns = w.cfg.residual.wide_residual.num_residuals;
        let qkv_dim = w.cfg.gdp_qkv_dim();
        let nh = w.cfg.gdp.n_v_heads;
        let hh = w.cfg.gdp.num_householder;
        let v_dim = w.cfg.gdp.v_head_dim;
        let max_seqs = MAX_GDP_SLOTS;

        // Keep full 128 MiB Blackwell L2 cache available for normal traffic + 96 MiB Had1Bit table.
        // Only opt in to L2 persistence if explicitly requested via AIKO_MTP_L2_PERSIST_MB.
        let l2_persist_mb: i64 = std::env::var("AIKO_MTP_L2_PERSIST_MB")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        unsafe {
            if l2_persist_mb > 0 {
                let bytes = l2_persist_mb * 1024 * 1024;
                let _ = (k.l2_persist_set_limit)(0, bytes);
                if let Some(ref mtp) = w.mtp {
                    let pin_bytes = (mtp.eagle_linear.w_fp8.bytes as i64).min(bytes);
                    let _ =
                        (k.l2_persist_set_window)(stream, mtp.eagle_linear.w_fp8.ptr, pin_bytes, 1);
                }
            } else {
                let _ = (k.l2_persist_set_limit)(0, 0);
            }
        }
        let side_stream = drv.create_stream()?;
        let moe_fork_ev = drv.create_event()?;
        let moe_join_ev = drv.create_event()?;
        let gdp_dma_ev = drv.create_event()?;
        let pf_meta_ev = drv.create_event()?;
        let aux_copy_stream = drv.create_stream()?;
        let aux_copy_ev = drv.create_event()?;
        let moe_overlap_enabled = std::env::var("AIKO_MOE_OVERLAP")
            .ok()
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let moe_t1_max_m: usize = std::env::var("AIKO_MOE_T1_MAX_M")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let moe_decode_t1_max_m: usize = std::env::var("AIKO_MOE_DECODE_T1_MAX_M")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let moe_t2_max_m: usize = std::env::var("AIKO_MOE_T2_MAX_M")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32);
        if moe_overlap_enabled {
            eprintln!("[aiko-infer] Side-stream Routed MoE overlap ENABLED (AIKO_MOE_OVERLAP=0 to disable, moe_t1_max_m={moe_t1_max_m}, moe_decode_t1_max_m={moe_decode_t1_max_m}, moe_t2_max_m={moe_t2_max_m})");
        }

        let n_dsa = w
            .blocks
            .iter()
            .filter(|b| b.spec.mixer == MixerKind::Dsa)
            .count();
        let n_gdp = w
            .blocks
            .iter()
            .filter(|b| b.spec.mixer == MixerKind::Gdp)
            .count();

        let mut gdp_conv = Vec::with_capacity(n_gdp);
        let mut gdp_ssm = Vec::with_capacity(n_gdp);
        for _ in 0..n_gdp {
            let c = drv.alloc(max_seqs * qkv_dim * 3 * 2)?;
            let s = drv.alloc(max_seqs * nh * v_dim * 128 * 4)?;
            drv.memset_zero(c.ptr, c.bytes, stream)?;
            drv.memset_zero(s.ptr, s.bytes, stream)?;
            gdp_conv.push(c);
            gdp_ssm.push(s);
        }

        let max_k_tiles = (w.cfg.hidden_dim / 32).div_ceil(4) * 4;
        let m_pad = max_t.div_ceil(128) * 128;
        let e_cnt = w.cfg.moe.num_experts;
        let topk_e = w.cfg.moe.num_experts_per_tok;
        let e_l = w.cfg.moe.expert_latent_dim;
        let e_h = w.cfg.moe.expert_hidden_dim;
        let max_s = max_t * topk_e;
        let moe_t2_cap = moe_t2_max_m.max(moe_t1_max_m).max(MAX_BATCH_M).min(max_t);
        let e_l_sf_pad = (e_l / 32).div_ceil(4) * 4;
        let e_h_sf_pad = (e_h / 32).div_ceil(4) * 4;
        let idx_h = w.cfg.dsa.n_heads;
        let idx_d = w.cfg.dsa.head_dim;
        let idx_topk = w.cfg.dsa.topk;
        let grouped_meta_bytes = (((3 * 1024 + 8) + 64 * e_h.max(4096)) * 4).max(16);

        let sc = ModelScratch {
            ids_i32: drv.alloc(max_t * 4)?,
            pos_i32: drv.alloc(max_t * 4)?,
            qsl_i32: drv.alloc(8)?,
            state_idx_i32: drv.alloc(4)?,
            has_init_u8: drv.alloc(4)?,
            decode_meta_dev: drv.alloc(32)?,
            verify_meta_dev: drv.alloc(128)?,
            mtp_meta_dev: drv.alloc(64)?,
            streams: drv.alloc(max_t * h * ns * 2)?,
            new_streams: drv.alloc(max_t * h * ns * 2)?,
            norm_x: drv.alloc(max_t * h * 2)?,
            sc_x: drv.alloc(max_t * h * 2)?,
            target_hidden_save: drv.alloc(max_t * h * 2)?,
            mtp_emb: drv.alloc(max_t * h * 2)?,
            mtp_cat: drv.alloc(max_t * 2 * h * 2)?,
            mtp_res0: drv.alloc(max_t * h * 2)?,
            mtp_res1: drv.alloc(max_t * h * 2)?,
            mtp_h_out: drv.alloc(max_t * h * 2)?,
            mtp_step_h_in: drv.alloc(h * 2)?,
            qkv: drv.alloc(max_t * qkv_dim * 2)?,
            gate_buf: drv.alloc(max_t * nh * v_dim * 2)?,
            decay_beta_buf: drv.alloc(max_t * nh * (1 + hh) * 2)?,
            q_norm: drv.alloc(max_t * nh * 128 * 2)?,
            k_exp: drv.alloc(max_t * hh * nh * 128 * 2)?,
            v_exp: drv.alloc(max_t * hh * nh * v_dim * 2)?,
            g_exp: drv.alloc(max_t * hh * nh * 4)?,
            beta_exp: drv.alloc(max_t * hh * nh * 4)?,
            gdp_rec: drv.alloc(max_t * nh * 32)?,
            attn_out: drv.alloc(max_t * nh * v_dim * 2)?,
            attn_norm_out: drv.alloc(max_t * nh * v_dim * 2)?,
            proj_out: drv.alloc(max_t * h * 2)?,
            ffn_h: drv.alloc(max_t * w.cfg.hidden_dim * 2)?,
            router_logits: drv.alloc(max_t * e_cnt * 4)?,
            topk_w: drv.alloc(max_t * topk_e * 4)?,
            topk_ids: drv.alloc(max_t * topk_e * 4)?,
            latent_in: drv.alloc(max_t * e_l * 2)?,
            moe_inter: drv.alloc(moe_t2_cap * topk_e * e_h * 2)?,
            latent_out: drv.alloc(max_t * e_l * 2)?,
            routed_out: drv.alloc(max_t * h * 2)?,
            shared_out: drv.alloc(max_t * h * 2)?,
            mqa_qkv: drv.alloc(max_t * (w.cfg.n_heads + 2) * w.cfg.head_dim * 2)?,
            mqa_q: drv.alloc(max_t * w.cfg.n_heads * w.cfg.head_dim * 2)?,
            kv_bf16_ws: drv.alloc(KV_BF16_WS_MAX_TOKS.max(idx_topk) * 512 * 2)?,
            idx_q_in: drv.alloc(max_t * h * 2)?,
            idx_q: drv.alloc(max_t * idx_h * idx_d * 2)?,
            idx_q_fp8: drv.alloc(max_t * idx_h * idx_d)?,
            idx_kw: drv.alloc(max_t * (idx_d + idx_h) * 2)?,
            idx_w_f32: drv.alloc(max_t * idx_h * 4)?,
            idx_scores: drv.alloc(IDX_SCORES_FLOATS * 4)?,
            idx_scores_floats: IDX_SCORES_FLOATS,
            idx_topk_ids: drv.alloc(max_t * idx_topk * 4)?,
            idx_row_ends: drv.alloc(max_t * 4)?,
            moe_grouped_meta: drv.alloc(grouped_meta_bytes)?,
            moe_cutlass_meta: drv.alloc((41 * e_cnt + 4 * max_s) * 4)?,
            moe_a_fp8: drv.alloc(max_s * e_l)?,
            moe_a_sf: drv.alloc((max_s + 128 * e_cnt) * e_l_sf_pad)?,
            moe_h_bf16: drv.alloc(max_s * e_h * 2)?,
            moe_h_fp8: drv.alloc(max_s * e_h)?,
            moe_h_sf: drv.alloc((max_s + 128 * e_cnt) * e_h_sf_pad)?,
            moe_cutlass_ws: drv.alloc(32 * 1024 * 1024)?,
            act_fp8: drv.alloc(max_t * w.cfg.hidden_dim)?,
            act_sf: drv.alloc(m_pad * max_k_tiles)?,
            lt_ws: drv.alloc(32 * 1024 * 1024)?,
            side_lt_ws: drv.alloc(32 * 1024 * 1024)?,
            lm_logits_f32: drv.alloc(MAX_BATCH_M * w.cfg.vocab_size * 4)?,
            filter_out_dev: drv.alloc(MAX_BATCH_M * SAMPLE_FILTER_BYTES)?,
            filter_ws_max: drv.alloc(MAX_BATCH_M * 256 * 4)?,
            filter_ws_idx: drv.alloc(MAX_BATCH_M * 256 * 4)?,
            scr_ub: drv.alloc(MAX_BATCH_M * w.cfg.vocab_size * 4)?,
            scr_meta: drv.alloc(3 * MAX_BATCH_M * 4)?,
            scr_cand_ids: drv.alloc(MAX_BATCH_M * SCR_MAX_CAND_PER_ROW * 4)?,
            scr_cand_logits: drv.alloc(MAX_BATCH_M * SCR_MAX_CAND_PER_ROW * 4)?,
            scr_q_dense: {
                let b = drv.alloc(MAX_BATCH_M * w.cfg.vocab_size * 4)?;
                drv.memset_zero(b.ptr, b.bytes, stream)?;
                b
            },
            scr_xq8: drv.alloc(MAX_BATCH_M * h)?,
            scr_xs: drv.alloc(MAX_BATCH_M * (h / 32) * 4)?,
            scr_xrn: drv.alloc(MAX_BATCH_M * 4)?,
            draft_cand_cnt: {
                let b = drv.alloc(MAX_BATCH_SEQS * MAX_SPEC_K * 4)?;
                drv.memset_zero(b.ptr, b.bytes, stream)?;
                b
            },
            draft_cand_ids: drv.alloc(MAX_BATCH_SEQS * MAX_SPEC_K * SCR_MAX_SPARSE_DRAFT * 4)?,
            draft_cand_probs: drv.alloc(MAX_BATCH_SEQS * MAX_SPEC_K * SCR_MAX_SPARSE_DRAFT * 4)?,
            scr_params_dev: {
                let b = drv.alloc(SCR_PARAMS_BYTES)?;
                drv.memset_zero(b.ptr, b.bytes, stream)?;
                b
            },
            batch_slots_i32: drv.alloc(max_t * 4)?,
            batch_tok_seq_i32: drv.alloc(max_t * 4)?,
            batch_block_tables_i32: drv.alloc(MAX_BATCH_SEQS * MAX_BLOCKS_PER_SEQ * 4)?,
            batch_qsl_i32: drv.alloc((MAX_BATCH_SEQS + 1) * 4)?,
            batch_prev_slot_i32: drv.alloc(MAX_BATCH_SEQS * 4)?,
            batch_dst_slots_i32: drv.alloc(MAX_BATCH_SEQS * MAX_VERIFY_M * 4)?,
            batch_has_init_u8: drv.alloc(MAX_BATCH_SEQS)?,
            batch_gather_idx_i32: drv.alloc(max_t * 4)?,
            batch_last_idx_i32: drv.alloc(MAX_BATCH_SEQS * 4)?,
            batch_mtp_ids_i32: drv.alloc(MAX_BATCH_SEQS * 4)?,
            batch_mtp_pos_i32: drv.alloc(MAX_BATCH_SEQS * 4)?,
            batch_mtp_slots_i32: drv.alloc(MAX_BATCH_SEQS * 4)?,
            batch_mtp_tok_seq_i32: drv.alloc(MAX_BATCH_SEQS * 4)?,
            batch_mtp_h_in: {
                let b = drv.alloc(MAX_BATCH_SEQS * h * 2)?;
                drv.memset_zero(b.ptr, b.bytes, stream)?;
                b
            },
            batch_verify_ids_i32: drv.alloc(MAX_BATCH_M * 4)?,
            batch_scr_params: {
                let b = drv.alloc(BSCR_PARAMS_BYTES)?;
                drv.memset_zero(b.ptr, b.bytes, stream)?;
                b
            },
            batch_meta_dev: {
                let b = drv.alloc(BM_META_BYTES)?;
                drv.memset_zero(b.ptr, b.bytes, stream)?;
                b
            },
            last_h_stage: {
                let b = drv.alloc(h * 2)?;
                drv.memset_zero(b.ptr, b.bytes, stream)?;
                b
            },
            max_t,
        };
        let done_waiter = drv.create_stream_waiter(stream)?;
        eprintln!(
            "[aiko-infer] Stream sync: {} (sm_{}, cluster={})",
            done_waiter.mode_name(),
            drv.sm_arch(),
            drv.supports_cluster_launch(),
        );
        let mut pin_in = drv.alloc_pinned(32_768)?;
        let mut pin_bt = drv.alloc_pinned(MAX_BATCH_SEQS * MAX_BLOCKS_PER_SEQ * 4)?;
        let pin_out = drv.alloc_pinned(8_192)?;
        let pin_filter = drv.alloc_pinned(MAX_BATCH_M * SAMPLE_FILTER_BYTES)?;
        let conv_stride = w.cfg.gdp_qkv_dim() * 3 * 2;
        let ssm_stride = w.cfg.gdp.n_v_heads * w.cfg.gdp.v_head_dim * 128 * 4;
        let n_gdp = w.blocks.iter().filter(|b| b.gdp.is_some()).count();
        let pin_gdp_bytes = (n_gdp * (conv_stride + ssm_stride)).max(4096);
        let pin_gdp = drv.alloc_pinned(pin_gdp_bytes)?;
        let pin_pf_meta_bytes = (max_t.max(64) * 5 * 4 + 1024).max(4096);
        let pin_pf_meta = drv.alloc_pinned(pin_pf_meta_bytes)?;
        pin_in.as_mut_slice().fill(0);
        pin_bt.as_mut_slice().fill(0);
        drv.sync_stream(stream)?;

        // Load optional DFlash-2 drafter BEFORE auto-sizing target KV pool so VRAM stays bounded.
        let dflash = if let Some(df_dir) = dflash_dir {
            let df_w = crate::dflash2::DFlash2Weights::load(df_dir, &drv, stream)?;
            let df_max_ctx: usize = std::env::var("AIKO_DFLASH2_MAX_CTX")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(32_768)
                .clamp(2048, 262_144);
            let df_state =
                crate::dflash2::DFlash2State::new(df_w, &drv, &k, df_max_ctx, 1, max_t.max(2048))?;
            Some(df_state)
        } else {
            None
        };

        // Auto-size GPU KV pool from actual free VRAM / MCDM local budget after weights + scratch.
        let (cu_free, cu_total) = drv.mem_get_info()?;
        let used_now = cu_total.saturating_sub(cu_free);
        let phys_budget = local_budget_bytes
            .map(|b| (b as usize).min(cu_total))
            .unwrap_or(cu_total);
        let util = gpu_mem_util.clamp(0.50, 0.98);
        let target_cap = ((phys_budget as f64) * util) as usize;
        let min_headroom = if util <= 0.97 {
            2_684_354_560usize // 2.5 GiB MCDM/graph/cuBLASLt headroom
        } else {
            1_610_612_736usize // 1.5 GiB minimum headroom
        };
        let safe_cap = target_cap.min(phys_budget.saturating_sub(min_headroom));
        let kv_budget = safe_cap
            .saturating_sub(used_now)
            .min(cu_free.saturating_sub(min_headroom));
        let bytes_per_tok = n_dsa * (528 + 132) + usize::from(w.mtp.is_some()) * (512 * 2 + 132);
        let bytes_per_blk = KV_BLOCK_SIZE * bytes_per_tok;
        let num_kv_blocks = (kv_budget / bytes_per_blk).max(256);
        let total_kv_slots = num_kv_blocks * KV_BLOCK_SIZE;
        let effective_max_seq_len = max_seq_len
            .min(total_kv_slots)
            .min(MAX_BLOCKS_PER_SEQ * KV_BLOCK_SIZE);
        let gib = 1024.0_f64.powi(3);
        eprintln!(
            "[aiko-infer] GPU KV pool auto-sized: {} blocks ({} tokens, {:.2} GiB @ {} B/tok) | max_seq_len={} | MCDM budget={:.2} GiB, pre-KV used={:.2} GiB, headroom={:.2} GiB",
            num_kv_blocks,
            total_kv_slots,
            (num_kv_blocks * bytes_per_blk) as f64 / gib,
            bytes_per_tok,
            effective_max_seq_len,
            phys_budget as f64 / gib,
            used_now as f64 / gib,
            phys_budget.saturating_sub(used_now + num_kv_blocks * bytes_per_blk) as f64 / gib,
        );

        let mut dsa_kv = Vec::with_capacity(n_dsa);
        let mut dsa_idx_k = Vec::with_capacity(n_dsa);
        for _ in 0..n_dsa {
            let b = drv.alloc(total_kv_slots * 528)?;
            drv.memset_zero(b.ptr, b.bytes, stream)?;
            dsa_kv.push(b);
            let ik = drv.alloc(total_kv_slots * 132)?;
            drv.memset_zero(ik.ptr, ik.bytes, stream)?;
            dsa_idx_k.push(ik);
        }
        let (mtp_kv_bf16, mtp_idx_k) = if w.mtp.is_some() {
            let mkv = drv.alloc(total_kv_slots * 512 * 2)?;
            drv.memset_zero(mkv.ptr, mkv.bytes, stream)?;
            let mik = drv.alloc(total_kv_slots * 132)?;
            drv.memset_zero(mik.ptr, mik.bytes, stream)?;
            (Some(mkv), Some(mik))
        } else {
            (None, None)
        };
        let nc_prof_on = std::env::var("AIKO_NC_PROFILE")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let moe_fork_after_gdp_in = std::env::var("AIKO_MOE_FORK_POS")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let nc_prof = if nc_prof_on {
            Some(NcProf::new(&drv)?)
        } else {
            None
        };
        let graph_disabled = nc_prof_on
            || std::env::var("AIKO_NC_GRAPH")
                .ok()
                .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("false"));
        drv.sync_stream(stream)?;

        let mut model = Self {
            drv,
            k,
            stream,
            side_stream,
            moe_fork_ev,
            moe_join_ev,
            gdp_dma_ev,
            gdp_dma_pending: false,
            pf_meta_ev,
            pf_meta_pending: false,
            aux_copy_stream,
            aux_copy_ev,
            aux_copy_pending: false,
            moe_overlap_enabled,
            moe_fork_after_gdp_in,
            moe_t1_max_m,
            moe_decode_t1_max_m,
            moe_t2_max_m,
            w,
            kv: KvStatePool {
                dsa_kv,
                dsa_idx_k,
                mtp_kv_bf16,
                mtp_idx_k,
                gdp_conv,
                gdp_ssm,
                max_seq_len: effective_max_seq_len,
                max_seqs,
                num_kv_blocks,
                total_kv_slots,
            },
            sc,
            done_waiter,
            pin_in,
            pin_bt,
            pin_out,
            pin_filter,
            pin_gdp,
            pin_pf_meta,
            pf_ids: Vec::with_capacity(max_t),
            pf_pos: Vec::with_capacity(max_t),
            pf_slots: Vec::with_capacity(max_t),
            pf_tok_seq: Vec::with_capacity(max_t),
            pf_row_ends: Vec::with_capacity(max_t),
            decode_graph: None,
            verify_graphs: [const { None }; MAX_VERIFY_M],
            mtp_graphs: [const { None }; MAX_VERIFY_M],
            mtp_update_graphs: HashMap::new(),
            mtp_draft_verify_graphs: HashMap::new(),
            batch_decode_graphs: HashMap::new(),
            batch_mtp_update_graphs: HashMap::new(),
            graph_disabled,
            cap_active: std::sync::atomic::AtomicBool::new(false),
            cap_state: std::sync::Mutex::new(CaptureState::default()),
            cap_step_cfg: std::sync::Mutex::new(None),
            active_mm: None,
            dflash,
            dflash_verify_graphs: HashMap::new(),
            nc_prof,
        };
        model.warmup_startup_kernels();
        Ok(model)
    }

    /// Pre-warm cuBLASLt MXFP8/BF16 M-bucket heuristics (`M = 16..=2048`), `g_gdp_wy` chunked
    /// prefill scratch, and both solo + paged `M=1` decode CUDA graphs at engine load so the
    /// very first `/v1` request at any prompt size has zero cold-heuristic or graph-capture TTFT penalty.
    fn warmup_startup_kernels(&mut self) {
        if self.kv.max_seq_len < 512 || self.sc.max_t < 256 {
            return;
        }
        let saved_prof = self.nc_prof.take();
        let sidx_bytes: [u8; 4] = 0i32.to_le_bytes();
        let has_init_zero: [u8; 1] = [0u8];
        for &wm in &[16usize, 32, 64, 128, 256, 512, 1024, 2048] {
            if wm > self.sc.max_t || wm >= self.kv.max_seq_len {
                continue;
            }
            self.pf_ids.clear();
            self.pf_pos.clear();
            self.pf_row_ends.clear();
            for i in 0..wm {
                self.pf_ids.push(1);
                self.pf_pos.push(i as i32);
                self.pf_row_ends.push((i + 1) as i32);
            }
            let qsl_bytes: [u8; 8] = unsafe { std::mem::transmute([0i32, wm as i32]) };
            if self
                .upload_pf_solo_meta_pinned(&qsl_bytes, &sidx_bytes, &has_init_zero)
                .is_ok()
            {
                let _ = self.enqueue_forward_body(wm, 0, 0, false, false);
            }
        }
        // Pre-capture the temperature-independent 44-block M=1 solo body decode graph.
        let _ = self.forward_decode_1_screened(1, 1, 1.0, 0.0);
        // Pre-capture the 44-block paged BS=1 k=0 decode graphs (greedy + non-greedy) used on warm-cache hits.
        let dummy_bt = [0i32];
        let dummy_ds = [0i32];
        for &gr in &[true, false] {
            let dseq = [PagedDecodeSeq {
                last_tok: 1,
                draft_0: 0,
                target_pos: 1,
                block_table: &dummy_bt,
                dst_slots: &dummy_ds,
                temperature: if gr { 0.0 } else { 1.0 },
                min_p: if gr { 0.0 } else { 0.005 },
                seed: 1,
            }];
            let batch1 = PagedDecodeBatch {
                seqs: &dseq,
                k: 0,
                all_greedy: gr,
                all_screened: self.has_screened_lm_head(),
                use_block_verif: false,
                upload_bt: true,
                use_dev_draft0: false,
                skip_graph_capture: false,
            };
            let _ = self.forward_decode_paged_batch(&batch1);
        }
        let _ = self.reset_sequence_state();
        let _ = self.drv.sync_stream(self.stream);
        self.nc_prof = saved_prof;
    }

    pub fn reset_sequence_state(&self) -> Result<(), String> {
        // Solo prefill passes has_init=0 on chunk 0 (overwriting GDP conv/SSM slot 0 without
        // reading prior state), and sparse_minp_rejection_sample_kernel self-clears every
        // scattered entry of scr_q_dense back to 0.0f. Only draft_cand_cnt needs an async clear.
        self.drv.memset_zero(
            self.sc.draft_cand_cnt.ptr,
            self.sc.draft_cand_cnt.bytes,
            self.stream,
        )
    }

    pub fn zero_gdp_slot(&self, slot: i32) -> Result<(), String> {
        let s = slot as usize;
        let conv_stride = self.w.cfg.gdp_qkv_dim() * 3 * 2;
        let ssm_stride = self.w.cfg.gdp.n_v_heads * self.w.cfg.gdp.v_head_dim * 128 * 4;
        for c in &self.kv.gdp_conv {
            self.drv
                .memset_zero(c.ptr + (s * conv_stride) as u64, conv_stride, self.stream)?;
        }
        for st in &self.kv.gdp_ssm {
            self.drv
                .memset_zero(st.ptr + (s * ssm_stride) as u64, ssm_stride, self.stream)?;
        }
        Ok(())
    }

    /// Pure GPU-to-GPU copy of all GDP layers' conv + SSM state from `src_slot` -> `dst_slot`
    /// on an explicit CUDA stream. Zero host sync!
    pub fn copy_gdp_slot_dtod_on_stream(
        &self,
        src_slot: i32,
        dst_slot: i32,
        stream: CuStream,
    ) -> Result<(), String> {
        let ss = src_slot as usize;
        let ds = dst_slot as usize;
        let conv_stride = self.w.cfg.gdp_qkv_dim() * 3 * 2;
        let ssm_stride = self.w.cfg.gdp.n_v_heads * self.w.cfg.gdp.v_head_dim * 128 * 4;
        for c in &self.kv.gdp_conv {
            self.drv.dtod(
                c.ptr + (ds * conv_stride) as u64,
                c.ptr + (ss * conv_stride) as u64,
                conv_stride,
                stream,
            )?;
        }
        for st in &self.kv.gdp_ssm {
            self.drv.dtod(
                st.ptr + (ds * ssm_stride) as u64,
                st.ptr + (ss * ssm_stride) as u64,
                ssm_stride,
                stream,
            )?;
        }
        Ok(())
    }

    /// Pure GPU-to-GPU copy of all GDP layers' conv + SSM state from `src_slot` -> `dst_slot`.
    /// Zero host sync — used on the TTFT critical path before token 0 is emitted!
    pub fn copy_gdp_slot_dtod(&self, src_slot: i32, dst_slot: i32) -> Result<(), String> {
        self.copy_gdp_slot_dtod_on_stream(src_slot, dst_slot, self.stream)
    }

    /// Ensure any overlapped `aux_copy_stream` work (`target_hidden_save` / staged GDP snapshot)
    /// has finished before reading staged outputs or starting MTP prefill.
    pub fn wait_aux_copy(&mut self) -> Result<(), String> {
        if self.aux_copy_pending {
            self.drv.sync_stream(self.aux_copy_stream)?;
            self.aux_copy_pending = false;
        }
        Ok(())
    }

    /// Read staged `last_h_stage` BF16 row (`dim * 2` B) into an `Arc<Vec<u8>>` after token 0.
    pub fn read_staged_last_h(&mut self) -> Result<Arc<Vec<u8>>, String> {
        self.wait_aux_copy()?;
        let bytes = self.w.cfg.dim * 2;
        let mut out = vec![0u8; bytes];
        self.drv
            .dtoh(&mut out, self.sc.last_h_stage.ptr, self.stream)?;
        self.drv.sync_stream(self.stream)?;
        Ok(Arc::new(out))
    }

    /// Snapshot all GDP layers' conv + SSM state for `slot` via the reusable host pinned buffer
    /// (called *after* token 0 is emitted so TTFT is unaffected!).
    #[allow(clippy::type_complexity)]
    pub fn read_gdp_snapshot_pinned(
        &mut self,
        slot: i32,
    ) -> Result<(Arc<Vec<u8>>, Arc<Vec<u8>>), String> {
        self.wait_aux_copy()?;
        if self.gdp_dma_pending {
            self.gdp_dma_ev.spin_wait(SPIN_LIMIT_US)?;
            self.gdp_dma_pending = false;
        }
        let s = slot as usize;
        let conv_stride = self.w.cfg.gdp_qkv_dim() * 3 * 2;
        let ssm_stride = self.w.cfg.gdp.n_v_heads * self.w.cfg.gdp.v_head_dim * 128 * 4;
        let n_gdp = self.kv.gdp_conv.len();
        let conv_total = n_gdp * conv_stride;
        let ssm_total = n_gdp * ssm_stride;
        {
            let pin = self.pin_gdp.as_mut_slice();
            for (i, c) in self.kv.gdp_conv.iter().enumerate() {
                let off = i * conv_stride;
                self.drv.dtoh(
                    &mut pin[off..off + conv_stride],
                    c.ptr + (s * conv_stride) as u64,
                    self.stream,
                )?;
            }
            for (i, st) in self.kv.gdp_ssm.iter().enumerate() {
                let off = conv_total + i * ssm_stride;
                self.drv.dtoh(
                    &mut pin[off..off + ssm_stride],
                    st.ptr + (s * ssm_stride) as u64,
                    self.stream,
                )?;
            }
        }
        self.done_waiter.record_and_wait(self.stream, SPIN_LIMIT_US)?;
        let pin = self.pin_gdp.as_slice();
        Ok((
            Arc::new(pin[..conv_total].to_vec()),
            Arc::new(pin[conv_total..conv_total + ssm_total].to_vec()),
        ))
    }

    /// Snapshot all GDP layers' conv + SSM state for `slot` from GPU -> host RAM via pinned DMA.
    #[allow(clippy::type_complexity)]
    pub fn save_gdp_snapshot(&mut self, slot: i32) -> Result<(Arc<Vec<u8>>, Arc<Vec<u8>>), String> {
        self.read_gdp_snapshot_pinned(slot)
    }

    /// Restore a previously saved host-RAM GDP snapshot into GPU `slot` via pinned H2D DMA.
    /// Zero hard `sync_stream`: prefill launches immediately in stream order after the H2D DMA,
    /// and `gdp_dma_ev` protects `pin_gdp` before any subsequent host mutation of the staging buffer.
    pub fn restore_gdp_snapshot(
        &mut self,
        slot: i32,
        conv_bytes: &[u8],
        ssm_bytes: &[u8],
    ) -> Result<(), String> {
        if self.gdp_dma_pending {
            self.gdp_dma_ev.spin_wait(SPIN_LIMIT_US)?;
            self.gdp_dma_pending = false;
        }
        let s = slot as usize;
        let conv_stride = self.w.cfg.gdp_qkv_dim() * 3 * 2;
        let ssm_stride = self.w.cfg.gdp.n_v_heads * self.w.cfg.gdp.v_head_dim * 128 * 4;
        let n_gdp = self.kv.gdp_conv.len();
        let conv_total = n_gdp * conv_stride;
        let ssm_total = n_gdp * ssm_stride;
        if conv_bytes.len() != conv_total || ssm_bytes.len() != ssm_total {
            return Err(format!(
                "GDP snapshot size mismatch: conv={}/{conv_total} ssm={}/{ssm_total}",
                conv_bytes.len(),
                ssm_bytes.len(),
            ));
        }
        {
            let pin = self.pin_gdp.as_mut_slice();
            pin[..conv_total].copy_from_slice(conv_bytes);
            pin[conv_total..conv_total + ssm_total].copy_from_slice(ssm_bytes);
        }
        let pin = self.pin_gdp.as_slice();
        for (i, c) in self.kv.gdp_conv.iter().enumerate() {
            let off = i * conv_stride;
            self.drv.htod(
                c.ptr + (s * conv_stride) as u64,
                &pin[off..off + conv_stride],
                self.stream,
            )?;
        }
        for (i, st) in self.kv.gdp_ssm.iter().enumerate() {
            let off = conv_total + i * ssm_stride;
            self.drv.htod(
                st.ptr + (s * ssm_stride) as u64,
                &pin[off..off + ssm_stride],
                self.stream,
            )?;
        }
        self.gdp_dma_ev.record(self.stream)?;
        self.gdp_dma_pending = true;
        Ok(())
    }

    pub fn read_last_draft_0(&mut self) -> Result<u32, String> {
        self.drv.dtoh(
            &mut self.pin_out.as_mut_slice()[0..4],
            self.sc.verify_meta_dev.ptr + 4,
            self.stream,
        )?;
        self.done_waiter.record_and_wait(self.stream, SPIN_LIMIT_US)?;
        Ok(i32::from_le_bytes(self.pin_out.as_slice()[0..4].try_into().unwrap()) as u32)
    }

    fn linear_mxfp8(
        &self,
        out_ptr: u64,
        x_ptr: u64,
        lin: &MxFp8Linear,
        m: i32,
    ) -> Result<(), String> {
        // Empirical SM120 cutoffs: W8A16 GEMV wins up to M<=12 (and M<=16 for small N<=2048, K<=3072).
        let max_gemv_m = if lin.n <= 2048 && lin.k <= 3072 {
            16
        } else {
            12
        };
        if m <= max_gemv_m {
            return self.k.check("gemv_mxfp8", unsafe {
                (self.k.gemv_mxfp8)(
                    out_ptr,
                    x_ptr,
                    lin.w_fp8.ptr,
                    lin.w_sf.ptr,
                    0,
                    m,
                    lin.n as i32,
                    lin.k as i32,
                    0.0,
                    self.stream,
                )
            });
        }
        // `mxfp8_quantize_swizzled_sm120_kernel` launches grid.y = m_padded and self-zeroes
        // padded rows/cols, so no act_sf memset is needed.
        self.k.check("quantize_bf16_to_mxfp8_swizzled", unsafe {
            (self.k.quantize_bf16_to_mxfp8_swizzled)(
                self.sc.act_fp8.ptr,
                self.sc.act_sf.ptr,
                x_ptr,
                m,
                lin.k as i32,
                self.stream,
            )
        })?;
        self.k.check("gemm_mxfp8", unsafe {
            (self.k.gemm_mxfp8)(
                out_ptr,
                self.sc.act_fp8.ptr,
                self.sc.act_sf.ptr,
                lin.w_fp8.ptr,
                lin.w_sf.ptr,
                m,
                lin.n as i32,
                lin.k as i32,
                self.sc.lt_ws.ptr,
                self.sc.lt_ws.bytes as u64,
                self.stream,
            )
        })
    }

    /// Fused `clamped_relu2(w1 @ x) @ w2^T`: eliminates `clamped_relu2_bf16` launch
    /// and `ffn_act` HBM round-trip for both Dense FFN and MoE Shared FFN.
    fn linear_mxfp8_pair_clamped_relu2(
        &self,
        out_ptr: u64,
        x_ptr: u64,
        w1: &MxFp8Linear,
        w2: &MxFp8Linear,
        m: i32,
        clamp: f32,
    ) -> Result<(), String> {
        let max_gemv_m = 12;
        if m <= max_gemv_m {
            self.k.check("gemv_mxfp8_clamped_relu2", unsafe {
                (self.k.gemv_mxfp8)(
                    self.sc.ffn_h.ptr,
                    x_ptr,
                    w1.w_fp8.ptr,
                    w1.w_sf.ptr,
                    0,
                    m,
                    w1.n as i32,
                    w1.k as i32,
                    clamp,
                    self.stream,
                )
            })?;
            return self.k.check("gemv_mxfp8_w2", unsafe {
                (self.k.gemv_mxfp8)(
                    out_ptr,
                    self.sc.ffn_h.ptr,
                    w2.w_fp8.ptr,
                    w2.w_sf.ptr,
                    0,
                    m,
                    w2.n as i32,
                    w2.k as i32,
                    0.0,
                    self.stream,
                )
            });
        }
        if m <= 16 && w1.n <= 2048 && w1.k <= 3072 {
            self.k.check("gemv_mxfp8_clamped_relu2_hyb", unsafe {
                (self.k.gemv_mxfp8)(
                    self.sc.ffn_h.ptr,
                    x_ptr,
                    w1.w_fp8.ptr,
                    w1.w_sf.ptr,
                    0,
                    m,
                    w1.n as i32,
                    w1.k as i32,
                    clamp,
                    self.stream,
                )
            })?;
            self.k.check("quantize_bf16_to_mxfp8_swizzled_w2", unsafe {
                (self.k.quantize_bf16_to_mxfp8_swizzled)(
                    self.sc.act_fp8.ptr,
                    self.sc.act_sf.ptr,
                    self.sc.ffn_h.ptr,
                    m,
                    w2.k as i32,
                    self.stream,
                )
            })?;
            return self.k.check("gemm_mxfp8_w2_hyb", unsafe {
                (self.k.gemm_mxfp8)(
                    out_ptr,
                    self.sc.act_fp8.ptr,
                    self.sc.act_sf.ptr,
                    w2.w_fp8.ptr,
                    w2.w_sf.ptr,
                    m,
                    w2.n as i32,
                    w2.k as i32,
                    self.sc.lt_ws.ptr,
                    self.sc.lt_ws.bytes as u64,
                    self.stream,
                )
            });
        }
        self.linear_mxfp8(self.sc.ffn_h.ptr, x_ptr, w1, m)?;
        self.k.check("clamped_relu2_mxfp8_quant_swizzled", unsafe {
            (self.k.clamped_relu2_mxfp8_quant_swizzled)(
                self.sc.act_fp8.ptr,
                self.sc.act_sf.ptr,
                self.sc.ffn_h.ptr,
                m,
                w2.k as i32,
                clamp,
                self.stream,
            )
        })?;
        self.k.check("gemm_mxfp8_w2", unsafe {
            (self.k.gemm_mxfp8)(
                out_ptr,
                self.sc.act_fp8.ptr,
                self.sc.act_sf.ptr,
                w2.w_fp8.ptr,
                w2.w_sf.ptr,
                m,
                w2.n as i32,
                w2.k as i32,
                self.sc.lt_ws.ptr,
                self.sc.lt_ws.bytes as u64,
                self.stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_bf16_opt_c12_on_stream(
        &self,
        out_ptr: u64,
        x_ptr: u64,
        w_ptr: u64,
        c12_opt: Option<&GpuBuf>,
        m: i32,
        n: i32,
        kk: i32,
        out_fp32: bool,
        max_gemv_m: i32,
        lt_ws_ptr: u64,
        lt_ws_bytes: u64,
        stream: CuStream,
    ) -> Result<(), String> {
        if m <= max_gemv_m {
            if let Some(c12) = c12_opt {
                return self.k.check("bf16_c12_gemv", unsafe {
                    (self.k.bf16_c12_gemv)(
                        out_ptr,
                        x_ptr,
                        c12.ptr,
                        m,
                        n,
                        kk,
                        i32::from(out_fp32),
                        0,
                        stream,
                    )
                });
            }
            return self.k.check("gemv_bf16", unsafe {
                (self.k.gemv_bf16)(
                    out_ptr,
                    x_ptr,
                    w_ptr,
                    m,
                    n,
                    kk,
                    i32::from(out_fp32),
                    0,
                    stream,
                )
            });
        }
        self.k.check("gemm_bf16_ws", unsafe {
            (self.k.gemm_bf16_ws)(
                out_ptr,
                x_ptr,
                w_ptr,
                m,
                n,
                kk,
                i32::from(out_fp32),
                lt_ws_ptr,
                lt_ws_bytes,
                stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_bf16_opt_c12(
        &self,
        out_ptr: u64,
        x_ptr: u64,
        w_ptr: u64,
        c12_opt: Option<&GpuBuf>,
        m: i32,
        n: i32,
        kk: i32,
        out_fp32: bool,
    ) -> Result<(), String> {
        let max_gemv_m = if c12_opt.is_some() { 6 } else { 8 };
        self.linear_bf16_opt_c12_on_stream(
            out_ptr,
            x_ptr,
            w_ptr,
            c12_opt,
            m,
            n,
            kk,
            out_fp32,
            max_gemv_m,
            self.sc.lt_ws.ptr,
            self.sc.lt_ws.bytes as u64,
            self.stream,
        )
    }

    /// Enqueue the routed MoE chain (`gate`, `sigmoid_bias_topk`, `down_proj`, `mxfp4_moe`,
    /// `up_proj` -> `routed_out`) on `stream`. All touched scratch buffers are 100% disjoint
    /// from the mixer + shared-expert buffers on `self.stream`.
    #[allow(clippy::too_many_arguments)]
    fn enqueue_routed_moe_chain(
        &self,
        gate_bf16: u64,
        gate_c12: Option<&GpuBuf>,
        router_biases_f32: u64,
        down_proj: u64,
        down_proj_c12: Option<&GpuBuf>,
        up_proj: u64,
        up_proj_c12: Option<&GpuBuf>,
        experts_w1_fp4: u64,
        experts_w1_sf: u64,
        experts_w2_fp4: u64,
        experts_w2_sf: u64,
        experts_sf_swizzled: bool,
        routed_norm: u64,
        m: usize,
        moe_t1_limit: usize,
        lt_ws_ptr: u64,
        lt_ws_bytes: u64,
        stream: CuStream,
    ) -> Result<(), String> {
        let m_i = m as i32;
        let h = self.w.cfg.dim as i32;
        let eps = self.w.cfg.norm_eps;
        let clamp = self.w.cfg.squared_relu_tanh_clamp_scale;
        let e_cnt = self.w.cfg.moe.num_experts as i32;
        let topk = self.w.cfg.moe.num_experts_per_tok as i32;
        let e_h = self.w.cfg.moe.expert_hidden_dim as i32;
        let e_l = self.w.cfg.moe.expert_latent_dim as i32;

        let bias_on_logits = i32::from(self.w.cfg.moe.router_bias_space == "logit");
        // Fuse (gate_bf16, down_proj) into one c12_dual_gemv launch at M <= 12 when both exist.
        if m <= 12 {
            if let (Some(gc), Some(dc)) = (gate_c12, down_proj_c12) {
                self.k.check("bf16_c12_dual_gemv_gate_down", unsafe {
                    (self.k.bf16_c12_dual_gemv)(
                        self.sc.router_logits.ptr,
                        self.sc.latent_in.ptr,
                        self.sc.sc_x.ptr,
                        gc.ptr,
                        dc.ptr,
                        m_i,
                        e_cnt,
                        e_l,
                        h,
                        1,
                        0,
                        stream,
                    )
                })?;
                self.k.check("sigmoid_bias_topk", unsafe {
                    (self.k.sigmoid_bias_topk)(
                        self.sc.topk_w.ptr,
                        self.sc.topk_ids.ptr,
                        self.sc.router_logits.ptr,
                        router_biases_f32,
                        m_i,
                        e_cnt,
                        topk,
                        self.w.cfg.moe.routed_scale,
                        bias_on_logits,
                        stream,
                    )
                })?;
            } else {
                self.linear_bf16_opt_c12_on_stream(
                    self.sc.router_logits.ptr,
                    self.sc.sc_x.ptr,
                    gate_bf16,
                    gate_c12,
                    m_i,
                    e_cnt,
                    h,
                    true,
                    1,
                    lt_ws_ptr,
                    lt_ws_bytes,
                    stream,
                )?;
                self.k.check("sigmoid_bias_topk", unsafe {
                    (self.k.sigmoid_bias_topk)(
                        self.sc.topk_w.ptr,
                        self.sc.topk_ids.ptr,
                        self.sc.router_logits.ptr,
                        router_biases_f32,
                        m_i,
                        e_cnt,
                        topk,
                        self.w.cfg.moe.routed_scale,
                        bias_on_logits,
                        stream,
                    )
                })?;
                self.linear_bf16_opt_c12_on_stream(
                    self.sc.latent_in.ptr,
                    self.sc.sc_x.ptr,
                    down_proj,
                    down_proj_c12,
                    m_i,
                    e_l,
                    h,
                    false,
                    6,
                    lt_ws_ptr,
                    lt_ws_bytes,
                    stream,
                )?;
            }
        } else {
            self.linear_bf16_opt_c12_on_stream(
                self.sc.router_logits.ptr,
                self.sc.sc_x.ptr,
                gate_bf16,
                None,
                m_i,
                e_cnt,
                h,
                true,
                1,
                lt_ws_ptr,
                lt_ws_bytes,
                stream,
            )?;
            self.k.check("sigmoid_bias_topk", unsafe {
                (self.k.sigmoid_bias_topk)(
                    self.sc.topk_w.ptr,
                    self.sc.topk_ids.ptr,
                    self.sc.router_logits.ptr,
                    router_biases_f32,
                    m_i,
                    e_cnt,
                    topk,
                    self.w.cfg.moe.routed_scale,
                    bias_on_logits,
                    stream,
                )
            })?;
            self.linear_bf16_opt_c12_on_stream(
                self.sc.latent_in.ptr,
                self.sc.sc_x.ptr,
                down_proj,
                down_proj_c12,
                m_i,
                e_l,
                h,
                false,
                6,
                lt_ws_ptr,
                lt_ws_bytes,
                stream,
            )?;
        }
        if m <= moe_t1_limit {
            self.k.check("mxfp4_moe_t1", unsafe {
                (self.k.mxfp4_w4a16_moe_clamped_relu2)(
                    self.sc.latent_out.ptr,
                    self.sc.moe_inter.ptr,
                    self.sc.latent_in.ptr,
                    experts_w1_fp4,
                    experts_w1_sf,
                    experts_w2_fp4,
                    experts_w2_sf,
                    self.sc.topk_w.ptr,
                    self.sc.topk_ids.ptr,
                    m_i,
                    e_h,
                    e_l,
                    e_cnt,
                    topk,
                    clamp,
                    0,
                    i32::from(experts_sf_swizzled),
                    routed_norm,
                    eps,
                    stream,
                )
            })?;
        } else if m <= self.moe_t2_max_m {
            self.k.check("mxfp4_moe_t2_grouped", unsafe {
                (self.k.mxfp4_w4a16_moe_clamped_relu2)(
                    self.sc.latent_out.ptr,
                    self.sc.moe_inter.ptr,
                    self.sc.latent_in.ptr,
                    experts_w1_fp4,
                    experts_w1_sf,
                    experts_w2_fp4,
                    experts_w2_sf,
                    self.sc.topk_w.ptr,
                    self.sc.topk_ids.ptr,
                    m_i,
                    e_h,
                    e_l,
                    e_cnt,
                    topk,
                    clamp,
                    self.sc.moe_grouped_meta.ptr,
                    i32::from(experts_sf_swizzled),
                    routed_norm,
                    eps,
                    stream,
                )
            })?;
        } else {
            self.k.check("mxfp4_moe_t3_cutlass", unsafe {
                (self.k.mxfp4_moe_prefill_cutlass_sm120)(
                    self.sc.latent_out.ptr,
                    self.sc.latent_in.ptr,
                    experts_w1_fp4,
                    experts_w1_sf,
                    experts_w2_fp4,
                    experts_w2_sf,
                    self.sc.topk_w.ptr,
                    self.sc.topk_ids.ptr,
                    m_i,
                    e_h,
                    e_l,
                    e_cnt,
                    topk,
                    clamp,
                    routed_norm,
                    eps,
                    self.sc.moe_cutlass_ws.ptr,
                    self.sc.moe_cutlass_ws.bytes as u64,
                    self.sc.moe_cutlass_meta.ptr,
                    self.sc.moe_a_fp8.ptr,
                    self.sc.moe_a_sf.ptr,
                    self.sc.moe_h_bf16.ptr,
                    self.sc.moe_h_fp8.ptr,
                    self.sc.moe_h_sf.ptr,
                    stream,
                )
            })?;
        }
        self.linear_bf16_opt_c12_on_stream(
            self.sc.routed_out.ptr,
            self.sc.latent_out.ptr,
            up_proj,
            up_proj_c12,
            m_i,
            h,
            e_l,
            false,
            4,
            lt_ws_ptr,
            lt_ws_bytes,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_indexer_topk_solo(
        &self,
        idx_k_ptr: u64,
        row_ends_ptr: u64,
        m: usize,
        score_stride: i32,
        idx_topk: i32,
    ) -> Result<(), String> {
        self.enqueue_indexer_topk_solo_causal(idx_k_ptr, row_ends_ptr, m, score_stride, idx_topk, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_indexer_topk_solo_causal(
        &self,
        idx_k_ptr: u64,
        row_ends_ptr: u64,
        m: usize,
        score_stride: i32,
        idx_topk: i32,
        causal_base_end: Option<i32>,
    ) -> Result<(), String> {
        let idx_h = self.w.cfg.dsa.n_heads;
        let idx_d = self.w.cfg.dsa.head_dim;
        let base_tile_q =
            (self.sc.idx_scores_floats / (score_stride.max(1) as usize)).clamp(1, m.max(1));
        let mut q0 = 0usize;
        while q0 < m {
            let qn = (m - q0).min(base_tile_q);
            let qn_i = qn as i32;
            let tile_stride = if let Some(be) = causal_base_end {
                (((be.max(1) as usize) + q0 + qn - 1)
                    .min(score_stride.max(1) as usize)
                    .div_ceil(64)
                    * 64) as i32
            } else {
                score_stride
            };
            let q_fp8_ptr = self.sc.idx_q_fp8.ptr + (q0 * idx_h * idx_d) as u64;
            let w_f32_ptr = self.sc.idx_w_f32.ptr + (q0 * idx_h * 4) as u64;
            let re_ptr = row_ends_ptr + (q0 * 4) as u64;
            let tk_ptr = self.sc.idx_topk_ids.ptr + (q0 * idx_topk as usize * 4) as u64;
            self.k.check("indexer_mqa_logits_prefill", unsafe {
                (self.k.indexer_mqa_logits_prefill)(
                    self.sc.idx_scores.ptr,
                    q_fp8_ptr,
                    w_f32_ptr,
                    idx_k_ptr,
                    re_ptr,
                    qn_i,
                    tile_stride,
                    self.stream,
                )
            })?;
            self.k.check("dsa_radix_topk", unsafe {
                (self.k.dsa_radix_topk)(
                    tk_ptr,
                    self.sc.idx_scores.ptr,
                    re_ptr,
                    qn_i,
                    tile_stride,
                    idx_topk,
                    self.stream,
                )
            })?;
            q0 += qn;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_indexer_topk_paged(
        &self,
        idx_k_ptr: u64,
        tok_seq_ptr: u64,
        row_ends_ptr: u64,
        bt_ptr: u64,
        m: usize,
        score_stride: i32,
        idx_topk: i32,
    ) -> Result<(), String> {
        self.enqueue_indexer_topk_paged_causal(
            idx_k_ptr,
            tok_seq_ptr,
            row_ends_ptr,
            bt_ptr,
            m,
            score_stride,
            idx_topk,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_indexer_topk_paged_causal(
        &self,
        idx_k_ptr: u64,
        tok_seq_ptr: u64,
        row_ends_ptr: u64,
        bt_ptr: u64,
        m: usize,
        score_stride: i32,
        idx_topk: i32,
        causal_base_end: Option<i32>,
    ) -> Result<(), String> {
        let idx_h = self.w.cfg.dsa.n_heads;
        let idx_d = self.w.cfg.dsa.head_dim;
        let base_tile_q =
            (self.sc.idx_scores_floats / (score_stride.max(1) as usize)).clamp(1, m.max(1));
        let mut q0 = 0usize;
        while q0 < m {
            let qn = (m - q0).min(base_tile_q);
            let qn_i = qn as i32;
            let tile_stride = if let Some(be) = causal_base_end {
                (((be.max(1) as usize) + q0 + qn - 1)
                    .min(score_stride.max(1) as usize)
                    .div_ceil(64)
                    * 64) as i32
            } else {
                score_stride
            };
            let q_fp8_ptr = self.sc.idx_q_fp8.ptr + (q0 * idx_h * idx_d) as u64;
            let w_f32_ptr = self.sc.idx_w_f32.ptr + (q0 * idx_h * 4) as u64;
            let ts_ptr = tok_seq_ptr + (q0 * 4) as u64;
            let re_ptr = row_ends_ptr + (q0 * 4) as u64;
            let tk_ptr = self.sc.idx_topk_ids.ptr + (q0 * idx_topk as usize * 4) as u64;
            self.k.check("indexer_mqa_logits_paged", unsafe {
                (self.k.indexer_mqa_logits_paged)(
                    self.sc.idx_scores.ptr,
                    q_fp8_ptr,
                    w_f32_ptr,
                    idx_k_ptr,
                    ts_ptr,
                    re_ptr,
                    bt_ptr,
                    MAX_BLOCKS_PER_SEQ as i32,
                    qn_i,
                    tile_stride,
                    self.stream,
                )
            })?;
            self.k.check("dsa_radix_topk", unsafe {
                (self.k.dsa_radix_topk)(
                    tk_ptr,
                    self.sc.idx_scores.ptr,
                    re_ptr,
                    qn_i,
                    tile_stride,
                    idx_topk,
                    self.stream,
                )
            })?;
            q0 += qn;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lm_head_batched(&self, h_ptr: u64, m: i32, vocab: i32, h: i32) -> Result<(), String> {
        if let Some(ref c12) = self.w.output_c12 {
            return self.k.check("lm_head_c12_gemv", unsafe {
                (self.k.bf16_c12_gemv)(
                    self.sc.lm_logits_f32.ptr,
                    h_ptr,
                    c12.ptr,
                    m,
                    vocab,
                    h,
                    1,
                    0,
                    self.stream,
                )
            });
        }
        let ow = self.w.output_weight.as_ref().expect("lm head weight");
        self.k.check("lm_head_bf16_gemv", unsafe {
            (self.k.gemv_bf16)(
                self.sc.lm_logits_f32.ptr,
                h_ptr,
                ow.ptr,
                m,
                vocab,
                h,
                1,
                0,
                self.stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn lm_head(&self, last_h_ptr: u64, vocab: i32, h: i32) -> Result<(), String> {
        self.lm_head_batched(last_h_ptr, 1, vocab, h)
    }

    /// 100% mathematically lossless single-row LM head + candidate filter using the INT6-g64
    /// Cauchy-Schwarz upper-bound screen + exact BF16->FP32 candidate refinement (`630 MB` vs
    /// `1,610 MB` full BF16 read). Automatically materializes full `lm_logits_f32` if `> 256`
    /// candidates survive (`overflow != 0`) or when `min_p_logit_cutoff < -16.0`.
    fn lm_head_and_filter_1(
        &mut self,
        last_h_ptr: u64,
        inv_temp: f32,
        min_p_logit_cutoff: f32,
    ) -> Result<Option<AikoSampleFilterOut>, String> {
        let vocab = self.w.cfg.vocab_size as i32;
        let h = self.w.cfg.dim as i32;
        if min_p_logit_cutoff >= -16.0 {
            if let (Some(ref scr), Some(ref ow), Some(scr_fn)) = (
                &self.w.screened_lm_head,
                &self.w.output_weight,
                self.k.screened_lm_head_minp_filter_f32,
            ) {
                self.k.check("nc_scr_lm_head_minp_1", unsafe {
                    scr_fn(
                        self.sc.filter_out_dev.ptr,
                        last_h_ptr,
                        ow.ptr,
                        scr.w_q6_lo.ptr,
                        scr.w_q6_hi.ptr,
                        scr.w_scale_g64.ptr,
                        scr.w_res_norm_int6.ptr,
                        self.sc.scr_ub.ptr,
                        self.sc.scr_meta.ptr,
                        self.sc.scr_cand_ids.ptr,
                        self.sc.scr_cand_logits.ptr,
                        vocab,
                        h,
                        inv_temp,
                        min_p_logit_cutoff,
                        self.stream,
                    )
                })?;
                let filt = self.read_filtered_batch(1)?.into_iter().next().flatten();
                if filt.is_some() {
                    return Ok(filt);
                }
                // Overflow (> 256 surviving candidates): materialize exact full logits for host fallback.
                self.lm_head(last_h_ptr, vocab, h)?;
                return Ok(None);
            }
        }
        self.lm_head(last_h_ptr, vocab, h)?;
        self.k.check("sample_filter_f32", unsafe {
            (self.k.sample_filter_f32)(
                self.sc.filter_out_dev.ptr,
                self.sc.filter_ws_max.ptr,
                self.sc.filter_ws_idx.ptr,
                self.sc.lm_logits_f32.ptr,
                vocab,
                inv_temp,
                min_p_logit_cutoff,
                self.stream,
            )
        })?;
        Ok(self.read_filtered_batch(1)?.into_iter().next().flatten())
    }

    pub fn set_active_mm_embeds(
        &mut self,
        embeds_bf16: &[u16],
        prompt_tokens: &[u32],
        image_token_id: u32,
    ) -> Result<(), String> {
        let h = self.w.cfg.dim;
        let indices: Vec<usize> = prompt_tokens
            .iter()
            .enumerate()
            .filter_map(|(i, &t)| (t == image_token_id).then_some(i))
            .collect();
        if indices.len() * h != embeds_bf16.len() {
            return Err(format!(
                "mm_embeds count mismatch: {} image tokens * {} dim != {} bf16 elems",
                indices.len(),
                h,
                embeds_bf16.len()
            ));
        }
        if embeds_bf16.is_empty() {
            self.active_mm = None;
            return Ok(());
        }
        let buf = self.drv.alloc(embeds_bf16.len() * 2)?;
        let bytes = unsafe {
            std::slice::from_raw_parts(embeds_bf16.as_ptr().cast::<u8>(), embeds_bf16.len() * 2)
        };
        self.drv.htod(buf.ptr, bytes, self.stream)?;
        self.drv.sync_stream(self.stream)?;
        self.active_mm = Some((buf, indices));
        Ok(())
    }

    pub fn clear_active_mm_embeds(&mut self) {
        self.active_mm = None;
    }

    fn maybe_scatter_mm_embeds(&self, chunk_start: usize, m: usize) -> Result<(), String> {
        let Some((ref buf, ref indices)) = self.active_mm else {
            return Ok(());
        };
        let chunk_end = chunk_start + m;
        let lo = indices.partition_point(|&p| p < chunk_start);
        let hi = indices.partition_point(|&p| p < chunk_end);
        if lo >= hi {
            return Ok(());
        }
        let h = self.w.cfg.dim;
        let ns = self.w.cfg.residual.wide_residual.num_residuals;
        let local_idx: Vec<i32> = indices[lo..hi]
            .iter()
            .map(|&p| (p - chunk_start) as i32)
            .collect();
        let d_idx = self.drv.alloc(local_idx.len() * 4)?;
        self.upload_i32_slice(d_idx.ptr, &local_idx)?;
        let slice_ptr = buf.ptr + ((lo * h * 2) as u64);
        self.k.check("scatter_mm_embeds_bf16", unsafe {
            (self.k.scatter_mm_embeds_bf16)(
                self.sc.streams.ptr,
                slice_ptr,
                d_idx.ptr,
                local_idx.len() as i32,
                h as i32,
                ns as i32,
                self.stream,
            )
        })?;
        // Ensure `d_idx` is read before dropping.
        self.drv.sync_stream(self.stream)?;
        Ok(())
    }

    fn read_gpu_u16_vec(&self, ptr: u64, n_elems: usize) -> Result<Vec<u16>, String> {
        let mut out = vec![0u16; n_elems];
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n_elems * 2)
        };
        self.drv.dtoh(bytes, ptr, self.stream)?;
        self.drv.sync_stream(self.stream)?;
        Ok(out)
    }

    fn begin_capture_step(&self, tokens: &[u32]) {
        if !StepCaptureCfg::any_env_set() {
            return;
        }
        let h = self.w.cfg.dim;
        let cfg = self
            .cap_state
            .lock()
            .ok()
            .and_then(|mut cs| cs.begin_step(tokens, h));
        if let Some(c) = cfg {
            if let Ok(mut g) = self.cap_step_cfg.lock() {
                *g = Some(c);
            }
            self.cap_active.store(true, Ordering::Relaxed);
        }
    }

    fn end_capture_step(&self) {
        if self.cap_active.swap(false, Ordering::Relaxed) {
            if let Ok(mut g) = self.cap_step_cfg.lock() {
                *g = None;
            }
        }
    }

    /// Enqueue the full 44-block forward pass (+ optional LM head) assuming device metadata
    /// is already populated.
    /// - `meta_mode == 0`: prefill metadata (`ids_i32`, `pos_i32`, `qsl_i32`, `state_idx_i32`, `has_init_u8`)
    /// - `meta_mode == 1`: single-token decode metadata (`decode_meta_dev`, single 24B H2D)
    /// - `meta_mode == 2`: speculative verify metadata (`verify_meta_dev`, single 96B H2D, 6-slot GDP)
    fn enqueue_forward_body(
        &self,
        m: usize,
        start_pos: usize,
        meta_mode: u8,
        run_lm_head: bool,
        lm_head_all_rows: bool,
    ) -> Result<(), String> {
        self.enqueue_forward_body_ex(m, start_pos, meta_mode, run_lm_head, lm_head_all_rows, None)
    }

    fn enqueue_forward_body_ex(
        &self,
        m: usize,
        start_pos: usize,
        meta_mode: u8,
        run_lm_head: bool,
        lm_head_all_rows: bool,
        inline_snap: Option<(i32, i32)>,
    ) -> Result<(), String> {
        let m_i = m as i32;
        let h = self.w.cfg.dim as i32;
        let ns = self.w.cfg.residual.wide_residual.num_residuals as i32;
        let eps = self.w.cfg.norm_eps;
        let max_forget = self.w.cfg.residual.wide_residual.retention.max_forget;
        let clamp = self.w.cfg.squared_relu_tanh_clamp_scale;
        let blocks = &self.w.blocks;
        let n_blocks = blocks.len();

        let (ids_ptr, pos_ptr, qsl_ptr, sidx_ptr, has_init_ptr, prev_slot_ptr, num_acc_ptr) =
            match meta_mode {
                1 => {
                    let b = self.sc.decode_meta_dev.ptr;
                    (b, b + 4, b + 8, b + 16, b + 20, b + 16, 0)
                }
                2 => {
                    let b = self.sc.verify_meta_dev.ptr;
                    (b, b + 24, b + 48, b + 64, b + 88, b + 56, b + 60)
                }
                _ => (
                    self.sc.ids_i32.ptr,
                    self.sc.pos_i32.ptr,
                    self.sc.qsl_i32.ptr,
                    self.sc.state_idx_i32.ptr,
                    self.sc.has_init_u8.ptr,
                    self.sc.state_idx_i32.ptr,
                    0,
                ),
            };

        self.k.check("embed_repeat_wide", unsafe {
            (self.k.embed_repeat_wide)(
                self.sc.streams.ptr,
                self.w.tok_embeddings.ptr,
                ids_ptr,
                m_i,
                h,
                ns,
                self.stream,
            )
        })?;
        if meta_mode == 0 {
            self.maybe_scatter_mm_embeds(start_pos, m)?;
        }

        let mut cur_streams = self.sc.streams.ptr;
        let mut alt_streams = self.sc.new_streams.ptr;
        let do_cap = meta_mode == 0 && self.cap_active.load(Ordering::Relaxed);
        let mut cap_last_lidx: Option<usize> = None;
        let mut cap_attn_conn_host: Option<(&[f32], &[f32])> = None; // (write_logit, retention_logit)
        let mut cap_b39_alpha: Option<f32> = None;

        // Prime `norm_x` (and `sc_x` if block 0 has MoE) with a single entry read.
        let mut have_primed_read = false;
        if let Some(b0) = blocks.first() {
            if let (Some(an0), Some(ac0)) = (&b0.attn_norm, &b0.attn_conn) {
                let (sc_out, sc_rlogit, sc_w, sc_eps) = if let Some(mw) = &b0.moe {
                    (
                        self.sc.sc_x.ptr,
                        mw.shortcut_read_logit_f32.ptr,
                        mw.shortcut_pre_norm.ptr,
                        eps,
                    )
                } else {
                    (0, 0, 0, 0.0)
                };
                self.k.check("wide_read_entry", unsafe {
                    (self.k.wide_write_read_rms_norm)(
                        0,
                        self.sc.norm_x.ptr,
                        sc_out,
                        cur_streams,
                        0,
                        0,
                        0,
                        0,
                        max_forget,
                        ac0.read_logit_f32.ptr,
                        an0.ptr,
                        eps,
                        sc_rlogit,
                        sc_w,
                        sc_eps,
                        m_i,
                        h,
                        self.stream,
                    )
                })?;
                have_primed_read = true;
            }
        }

        for (bi, blk) in blocks.iter().enumerate() {
            let lidx = blk.spec.logical_block_idx;
            let is_blk_start = cap_last_lidx != Some(lidx);
            let is_blk_end =
                bi + 1 == n_blocks || blocks[bi + 1].spec.logical_block_idx != lidx;
            if do_cap && is_blk_start {
                cap_last_lidx = Some(lidx);
                cap_attn_conn_host = blk
                    .attn_conn
                    .as_ref()
                    .map(|c| (c.write_logit_host.as_slice(), c.retention_logit_host.as_slice()));
                if let Ok(cfg_g) = self.cap_step_cfg.lock() {
                    if let Some(ref ccfg) = *cfg_g {
                        if ccfg.do_heal
                            && (ccfg.heal_b_start..=ccfg.heal_b_end).contains(&lidx)
                            && !(ccfg.heal_role == "strip" && ccfg.heal_b39)
                        {
                            let pre = self.read_gpu_u16_vec(cur_streams, m * (ns as usize) * (h as usize))?;
                            if let Ok(mut cs) = self.cap_state.lock() {
                                cs.pre_streams.insert(lidx, pre);
                            }
                        }
                    }
                }
            }
            let mut moe_forked = false;
            // ---- Mixer ----
            if let (Some(an), Some(ac)) = (&blk.attn_norm, &blk.attn_conn) {
                if !have_primed_read {
                    let (sc_out, sc_rlogit, sc_w, sc_eps) = if let Some(mw) = &blk.moe {
                        (
                            self.sc.sc_x.ptr,
                            mw.shortcut_read_logit_f32.ptr,
                            mw.shortcut_pre_norm.ptr,
                            eps,
                        )
                    } else {
                        (0, 0, 0, 0.0)
                    };
                    self.k.check("wide_read_attn", unsafe {
                        (self.k.wide_write_read_rms_norm)(
                            0,
                            self.sc.norm_x.ptr,
                            sc_out,
                            cur_streams,
                            0,
                            0,
                            0,
                            0,
                            max_forget,
                            ac.read_logit_f32.ptr,
                            an.ptr,
                            eps,
                            sc_rlogit,
                            sc_w,
                            sc_eps,
                            m_i,
                            h,
                            self.stream,
                        )
                    })?;
                }

                // Side-stream Routed MoE overlap: `sc_x` is already ready, so fork routed MoE
                // onto `side_stream` in parallel with Mixer + `wide_write_attn_read_ffn` + `shared_experts`.
                // Per-stream `cublasLtHandle_t` makes concurrent `m > 6` prefill overlap 100% race-free.
                let defer_moe_fork = self.moe_fork_after_gdp_in
                    && m > 16
                    && matches!(blk.spec.mixer, MixerKind::Gdp);
                if self.moe_overlap_enabled
                    && self.nc_prof.is_none()
                    && blk.ffn_norm.is_some()
                    && !defer_moe_fork
                {
                    if let Some(mw) = &blk.moe {
                        self.moe_fork_ev.record(self.stream)?;
                        self.drv
                            .stream_wait_event(self.side_stream, &self.moe_fork_ev)?;
                        self.enqueue_routed_moe_chain(
                            mw.gate_bf16.ptr,
                            mw.gate_c12.as_ref(),
                            mw.router_biases_f32.ptr,
                            mw.down_proj.ptr,
                            mw.down_proj_c12.as_ref(),
                            mw.up_proj.ptr,
                            mw.up_proj_c12.as_ref(),
                            mw.experts_w1_fp4.ptr,
                            mw.experts_w1_sf.ptr,
                            mw.experts_w2_fp4.ptr,
                            mw.experts_w2_sf.ptr,
                            mw.experts_sf_swizzled,
                            mw.routed_norm.ptr,
                            m,
                            self.moe_t1_max_m,
                            self.sc.side_lt_ws.ptr,
                            self.sc.side_lt_ws.bytes as u64,
                            self.side_stream,
                        )?;
                        self.moe_join_ev.record(self.side_stream)?;
                        moe_forked = true;
                    }
                }

                match blk.spec.mixer {
                    MixerKind::Gdp => {
                        let gw = blk.gdp.as_ref().expect("gdp weights");
                        let gi = blk.spec.gdp_idx.expect("gdp idx");
                        let nh = self.w.cfg.gdp.n_v_heads as i32;
                        let hh = self.w.cfg.gdp.num_householder as i32;
                        let vd = self.w.cfg.gdp.v_head_dim as i32;
                        let q_d = self.w.cfg.gdp_q_dim() as i32;
                        let k_d = self.w.cfg.gdp_k_dim() as i32;
                        let v_d = self.w.cfg.gdp_v_dim() as i32;
                        let qkv_d = q_d + k_d + v_d;

                        // Fuse (wqkv, wo_gate, w_decay_beta) into one launch at M <= 6 when c12 weights exist.
                        let mut computed_decay_beta = false;
                        let moe_t1_limit = self.moe_t1_max_m;
                        if m <= 6 {
                            if let (Some(ref c_qkv), Some(ref c_g), Some(ref c_db)) =
                                (&gw.wqkv_c12, &gw.wo_gate_c12, &gw.w_decay_beta_c12)
                            {
                                self.k.check("bf16_c12_triple_gemv_gdp", unsafe {
                                    (self.k.bf16_c12_triple_gemv)(
                                        self.sc.qkv.ptr,
                                        self.sc.gate_buf.ptr,
                                        self.sc.decay_beta_buf.ptr,
                                        self.sc.norm_x.ptr,
                                        c_qkv.ptr,
                                        c_g.ptr,
                                        c_db.ptr,
                                        m_i,
                                        qkv_d,
                                        nh * vd,
                                        nh * (1 + hh),
                                        h,
                                        0,
                                        0,
                                        0,
                                        self.stream,
                                    )
                                })?;
                                computed_decay_beta = true;
                            } else if let (Some(ref c_qkv), Some(ref c_g)) =
                                (&gw.wqkv_c12, &gw.wo_gate_c12)
                            {
                                self.k.check("bf16_c12_dual_gemv_gdp", unsafe {
                                    (self.k.bf16_c12_dual_gemv)(
                                        self.sc.qkv.ptr,
                                        self.sc.gate_buf.ptr,
                                        self.sc.norm_x.ptr,
                                        c_qkv.ptr,
                                        c_g.ptr,
                                        m_i,
                                        qkv_d,
                                        nh * vd,
                                        h,
                                        0,
                                        0,
                                        self.stream,
                                    )
                                })?;
                            } else {
                                self.linear_bf16_opt_c12(
                                    self.sc.qkv.ptr,
                                    self.sc.norm_x.ptr,
                                    gw.wqkv.ptr,
                                    gw.wqkv_c12.as_ref(),
                                    m_i,
                                    qkv_d,
                                    h,
                                    false,
                                )?;
                                self.linear_bf16_opt_c12(
                                    self.sc.gate_buf.ptr,
                                    self.sc.norm_x.ptr,
                                    gw.wo_gate.ptr,
                                    gw.wo_gate_c12.as_ref(),
                                    m_i,
                                    nh * vd,
                                    h,
                                    false,
                                )?;
                            }
                        } else {
                            self.linear_bf16_opt_c12(
                                self.sc.qkv.ptr,
                                self.sc.norm_x.ptr,
                                gw.wqkv.ptr,
                                gw.wqkv_c12.as_ref(),
                                m_i,
                                qkv_d,
                                h,
                                false,
                            )?;
                            self.linear_bf16_opt_c12(
                                self.sc.gate_buf.ptr,
                                self.sc.norm_x.ptr,
                                gw.wo_gate.ptr,
                                gw.wo_gate_c12.as_ref(),
                                m_i,
                                nh * vd,
                                h,
                                false,
                            )?;
                        }
                        if !computed_decay_beta {
                            self.linear_bf16_opt_c12(
                                self.sc.decay_beta_buf.ptr,
                                self.sc.norm_x.ptr,
                                gw.w_decay_beta.ptr,
                                gw.w_decay_beta_c12.as_ref(),
                                m_i,
                                nh * (1 + hh),
                                h,
                                false,
                            )?;
                        }
                        let decay_ptr = self.sc.decay_beta_buf.ptr;
                        let beta_ptr = decay_ptr + (nh as u64) * 2;
                        if defer_moe_fork
                            && self.moe_overlap_enabled
                            && self.nc_prof.is_none()
                            && blk.ffn_norm.is_some()
                        {
                            if let Some(mw) = &blk.moe {
                                self.moe_fork_ev.record(self.stream)?;
                                self.drv
                                    .stream_wait_event(self.side_stream, &self.moe_fork_ev)?;
                                self.enqueue_routed_moe_chain(
                                    mw.gate_bf16.ptr,
                                    mw.gate_c12.as_ref(),
                                    mw.router_biases_f32.ptr,
                                    mw.down_proj.ptr,
                                    mw.down_proj_c12.as_ref(),
                                    mw.up_proj.ptr,
                                    mw.up_proj_c12.as_ref(),
                                    mw.experts_w1_fp4.ptr,
                                    mw.experts_w1_sf.ptr,
                                    mw.experts_w2_fp4.ptr,
                                    mw.experts_w2_sf.ptr,
                                    mw.experts_sf_swizzled,
                                    mw.routed_norm.ptr,
                                    m,
                                    moe_t1_limit,
                                    self.sc.side_lt_ws.ptr,
                                    self.sc.side_lt_ws.bytes as u64,
                                    self.side_stream,
                                )?;
                                self.moe_join_ev.record(self.side_stream)?;
                                moe_forked = true;
                            }
                        }

                        if meta_mode == 2 {
                            self.k.check("gdp_conv1d_spec_qkv_prep_and_write", unsafe {
                                (self.k.gdp_conv1d_spec_qkv_prep_and_write)(
                                    self.sc.q_norm.ptr,
                                    self.sc.k_exp.ptr,
                                    self.sc.v_exp.ptr,
                                    self.kv.gdp_conv[gi].ptr,
                                    self.sc.qkv.ptr,
                                    gw.conv_w.ptr,
                                    qsl_ptr,
                                    prev_slot_ptr,
                                    sidx_ptr,
                                    has_init_ptr,
                                    1,
                                    GDP_SLOTS as i32,
                                    nh,
                                    vd,
                                    hh,
                                    -1,
                                    self.stream,
                                )
                            })?;
                            self.k.check("gdp_spec_decode", unsafe {
                                (self.k.gdp_spec_decode)(
                                    self.sc.attn_out.ptr,
                                    self.sc.q_norm.ptr,
                                    self.sc.k_exp.ptr,
                                    self.sc.v_exp.ptr,
                                    decay_ptr,
                                    beta_ptr,
                                    gw.a_log_f32.ptr,
                                    gw.dt_bias_f32.ptr,
                                    self.kv.gdp_ssm[gi].ptr,
                                    sidx_ptr,
                                    qsl_ptr,
                                    num_acc_ptr,
                                    1,
                                    nh,
                                    nh,
                                    vd,
                                    hh,
                                    GDP_SLOTS as i32,
                                    -1,
                                    self.stream,
                                )
                            })?;
                        } else {
                            self.k.check("gdp_conv1d_qkv_prep", unsafe {
                                (self.k.gdp_conv1d_qkv_prep)(
                                    self.sc.q_norm.ptr,
                                    self.sc.k_exp.ptr,
                                    self.sc.v_exp.ptr,
                                    self.kv.gdp_conv[gi].ptr,
                                    self.sc.qkv.ptr,
                                    gw.conv_w.ptr,
                                    qsl_ptr,
                                    sidx_ptr,
                                    has_init_ptr,
                                    m_i,
                                    1,
                                    nh,
                                    nh,
                                    128,
                                    vd,
                                    hh,
                                    4,
                                    -1,
                                    self.stream,
                                )
                            })?;
                            if let (Some((snap_t, snap_sl)), Some(sw_snap)) =
                                (inline_snap, self.k.gdp_conv1d_state_write_snap)
                            {
                                self.k.check("gdp_conv1d_state_write_snap", unsafe {
                                    sw_snap(
                                        self.kv.gdp_conv[gi].ptr,
                                        self.sc.qkv.ptr,
                                        qsl_ptr,
                                        sidx_ptr,
                                        has_init_ptr,
                                        1,
                                        qkv_d,
                                        4,
                                        -1,
                                        snap_t,
                                        snap_sl,
                                        self.stream,
                                    )
                                })?;
                            } else {
                                self.k.check("gdp_conv1d_state_write", unsafe {
                                    (self.k.gdp_conv1d_state_write)(
                                        self.kv.gdp_conv[gi].ptr,
                                        self.sc.qkv.ptr,
                                        qsl_ptr,
                                        sidx_ptr,
                                        has_init_ptr,
                                        1,
                                        qkv_d,
                                        4,
                                        -1,
                                        self.stream,
                                    )
                                })?;
                            }
                            if m == 1 {
                                self.k.check("gdp_decode", unsafe {
                                    (self.k.gdp_decode)(
                                        self.sc.attn_out.ptr,
                                        self.sc.q_norm.ptr,
                                        self.sc.k_exp.ptr,
                                        self.sc.v_exp.ptr,
                                        decay_ptr,
                                        beta_ptr,
                                        gw.a_log_f32.ptr,
                                        gw.dt_bias_f32.ptr,
                                        self.kv.gdp_ssm[gi].ptr,
                                        sidx_ptr,
                                        qsl_ptr,
                                        1,
                                        nh,
                                        nh,
                                        vd,
                                        hh,
                                        -1,
                                        self.stream,
                                    )
                                })?;
                            } else {
                                self.k.check("gdp_gates_expand", unsafe {
                                    (self.k.gdp_gates_expand)(
                                        self.sc.g_exp.ptr,
                                        self.sc.beta_exp.ptr,
                                        decay_ptr,
                                        beta_ptr,
                                        gw.a_log_f32.ptr,
                                        gw.dt_bias_f32.ptr,
                                        m_i,
                                        nh,
                                        hh,
                                        self.stream,
                                    )
                                })?;
                                if let (Some((snap_t, snap_sl)), Some(scan_snap)) =
                                    (inline_snap, self.k.gdp_prefill_scan_snap)
                                {
                                    self.k.check("gdp_prefill_scan_snap", unsafe {
                                        scan_snap(
                                            self.sc.attn_out.ptr,
                                            self.kv.gdp_ssm[gi].ptr,
                                            self.sc.gdp_rec.ptr,
                                            self.sc.q_norm.ptr,
                                            self.sc.k_exp.ptr,
                                            self.sc.v_exp.ptr,
                                            self.sc.g_exp.ptr,
                                            self.sc.beta_exp.ptr,
                                            qsl_ptr,
                                            sidx_ptr,
                                            has_init_ptr,
                                            m_i,
                                            1,
                                            nh,
                                            nh,
                                            vd,
                                            -1,
                                            snap_t,
                                            snap_sl,
                                            self.stream,
                                        )
                                    })?;
                                } else {
                                    self.k.check("gdp_prefill_scan", unsafe {
                                        (self.k.gdp_prefill_scan)(
                                            self.sc.attn_out.ptr,
                                            self.kv.gdp_ssm[gi].ptr,
                                            self.sc.gdp_rec.ptr,
                                            self.sc.q_norm.ptr,
                                            self.sc.k_exp.ptr,
                                            self.sc.v_exp.ptr,
                                            self.sc.g_exp.ptr,
                                            self.sc.beta_exp.ptr,
                                            qsl_ptr,
                                            sidx_ptr,
                                            has_init_ptr,
                                            m_i,
                                            1,
                                            nh,
                                            nh,
                                            vd,
                                            -1,
                                            self.stream,
                                        )
                                    })?;
                                }
                            }
                        }
                        self.k.check("rmsnorm_gated_silu", unsafe {
                            (self.k.rmsnorm_gated_silu)(
                                self.sc.attn_norm_out.ptr,
                                self.sc.attn_out.ptr,
                                self.sc.gate_buf.ptr,
                                gw.o_norm.ptr,
                                m_i,
                                nh * vd,
                                eps,
                                self.stream,
                            )
                        })?;
                        if do_cap {
                            if let Ok(cfg_g) = self.cap_step_cfg.lock() {
                                if let Some(ref ccfg) = *cfg_g {
                                    if ccfg.do_heal
                                        && ccfg.heal_role == "strip"
                                        && !ccfg.heal_b39
                                        && (ccfg.heal_b_start..=ccfg.heal_b_end).contains(&lidx)
                                        && (ccfg.heal_joint || blk.ffn_norm.is_none())
                                    {
                                        let da = (nh * vd) as usize;
                                        let xa = self.read_gpu_u16_vec(self.sc.attn_norm_out.ptr, m * da)?;
                                        if let Ok(mut cs) = self.cap_state.lock() {
                                            cs.heal_attn_inputs.insert(lidx, (xa, da));
                                        }
                                    }
                                }
                            }
                        }
                        self.linear_bf16_opt_c12(
                            self.sc.proj_out.ptr,
                            self.sc.attn_norm_out.ptr,
                            gw.wo.ptr,
                            gw.wo_c12.as_ref(),
                            m_i,
                            h,
                            nh * vd,
                            false,
                        )?;
                    }
                    MixerKind::Dsa => {
                        let dw = blk.dsa.as_ref().expect("dsa weights");
                        let di = blk.spec.dsa_idx.expect("dsa idx");
                        let hq = self.w.cfg.n_heads as i32;
                        let hd = self.w.cfg.head_dim as i32;
                        let sm_scale = (hd as f32).powf(-0.5);
                        let idx_h = self.w.cfg.dsa.n_heads as i32;
                        let idx_d = self.w.cfg.dsa.head_dim as i32;
                        let idx_kw_dim = idx_d + idx_h; // 132
                        let idx_topk = self.w.cfg.dsa.topk as i32;
                        let idx_eps = self.w.cfg.dsa.norm_eps;
                        let weights_scale = (idx_d as f32).powf(-0.5) * (idx_h as f32).powf(-0.5);
                        let seq_kv = (start_pos + m) as i32;
                        // Reuse `qkv` scratch (unused in DSA blocks, >= hq*hd*2 per tok)
                        // to avoid `__restrict__` in-place aliasing with `mqa_q`.
                        let mqa_out = self.sc.qkv.ptr;

                        self.linear_mxfp8(self.sc.mqa_qkv.ptr, self.sc.norm_x.ptr, &dw.wqkv, m_i)?;
                        let q_ptr = if m == 1 {
                            let q = self.sc.mqa_qkv.ptr;
                            let k = q + (dw.nq as u64) * 2;
                            let v = k + (dw.nk as u64) * 2;
                            self.k.check("kv_pack_fp8_ds_mla", unsafe {
                                (self.k.kv_pack_fp8_ds_mla)(
                                    self.kv.dsa_kv[di].ptr,
                                    k,
                                    v,
                                    pos_ptr,
                                    1,
                                    self.stream,
                                )
                            })?;
                            q
                        } else {
                            self.k.check("split_qkv_pack_fp8_kv", unsafe {
                                (self.k.split_qkv_pack_fp8_kv)(
                                    self.sc.mqa_q.ptr,
                                    self.kv.dsa_kv[di].ptr,
                                    self.sc.mqa_qkv.ptr,
                                    pos_ptr,
                                    m_i,
                                    dw.nq as i32,
                                    self.stream,
                                )
                            })?;
                            self.sc.mqa_q.ptr
                        };

                        // Always populate the DSA indexer K cache so long-context decode/prefill
                        // has exact keys ready without retroactive recomputation.
                        self.linear_bf16_opt_c12(
                            self.sc.idx_kw.ptr,
                            self.sc.norm_x.ptr,
                            dw.indexer.wk_weights_proj.ptr,
                            None,
                            m_i,
                            idx_kw_dim,
                            h,
                            false,
                        )?;
                        self.k.check("indexer_k_norm_cache", unsafe {
                            (self.k.indexer_k_norm_cache)(
                                self.kv.dsa_idx_k[di].ptr,
                                self.sc.idx_kw.ptr,
                                dw.indexer.k_norm_w.ptr,
                                dw.indexer.k_norm_b.ptr,
                                pos_ptr,
                                m_i,
                                idx_kw_dim,
                                idx_eps,
                                1e-10,
                                self.stream,
                            )
                        })?;

                        if meta_mode == 2 && seq_kv <= idx_topk {
                            self.k
                                .check("sparse_mqa_fp8_verify_causal_devpos", unsafe {
                                    (self.k.sparse_mqa_fp8_verify_causal_devpos)(
                                        mqa_out,
                                        self.sc.mqa_q.ptr,
                                        self.kv.dsa_kv[di].ptr,
                                        pos_ptr,
                                        m_i,
                                        hq,
                                        sm_scale,
                                        self.stream,
                                    )
                                })?;
                        } else if meta_mode == 2 {
                            let score_stride = if seq_kv <= 8192 {
                                8192i32
                            } else if seq_kv <= 32768 {
                                32768i32
                            } else if seq_kv <= 131072 {
                                131072i32
                            } else {
                                self.kv.max_seq_len as i32
                            };
                            self.k.check("pos_plus_one", unsafe {
                                (self.k.pos_plus_one)(
                                    self.sc.idx_row_ends.ptr,
                                    pos_ptr,
                                    m_i,
                                    self.stream,
                                )
                            })?;
                            self.k.check("indexer_q_ln", unsafe {
                                (self.k.layer_norm_bf16)(
                                    self.sc.idx_q_in.ptr,
                                    self.sc.norm_x.ptr,
                                    dw.indexer.q_input_norm_w.ptr,
                                    dw.indexer.q_input_norm_b.ptr,
                                    m_i,
                                    h,
                                    idx_eps,
                                    self.stream,
                                )
                            })?;
                            self.linear_mxfp8(
                                self.sc.idx_q.ptr,
                                self.sc.idx_q_in.ptr,
                                &dw.indexer.wq_b,
                                m_i,
                            )?;
                            self.k.check("indexer_q_quant_scale", unsafe {
                                (self.k.indexer_q_quant_scale)(
                                    self.sc.idx_q_fp8.ptr,
                                    self.sc.idx_w_f32.ptr,
                                    self.sc.idx_q.ptr,
                                    self.sc.idx_kw.ptr + (idx_d as u64) * 2,
                                    m_i,
                                    idx_h,
                                    idx_kw_dim,
                                    weights_scale,
                                    1e-10,
                                    self.stream,
                                )
                            })?;
                            self.enqueue_indexer_topk_solo(
                                self.kv.dsa_idx_k[di].ptr,
                                self.sc.idx_row_ends.ptr,
                                m,
                                score_stride,
                                idx_topk,
                            )?;
                            self.k
                                .check("sparse_mqa_fp8_verify_sparse_devpos", unsafe {
                                    (self.k.sparse_mqa_fp8_verify_sparse_devpos)(
                                        mqa_out,
                                        self.sc.mqa_q.ptr,
                                        self.kv.dsa_kv[di].ptr,
                                        pos_ptr,
                                        self.sc.idx_topk_ids.ptr,
                                        m_i,
                                        hq,
                                        idx_topk,
                                        sm_scale,
                                        self.stream,
                                    )
                                })?;
                        } else if m == 1 {
                            if seq_kv <= idx_topk {
                                self.k.check("sparse_mqa_fp8_decode_devpos", unsafe {
                                    (self.k.sparse_mqa_fp8_decode_causal_devpos)(
                                        mqa_out,
                                        q_ptr,
                                        self.kv.dsa_kv[di].ptr,
                                        pos_ptr,
                                        hq,
                                        sm_scale,
                                        self.stream,
                                    )
                                })?;
                            } else {
                                let score_stride = self.kv.max_seq_len as i32;
                                self.k.check("pos_plus_one", unsafe {
                                    (self.k.pos_plus_one)(
                                        self.sc.idx_row_ends.ptr,
                                        pos_ptr,
                                        1,
                                        self.stream,
                                    )
                                })?;
                                self.k.check("indexer_q_ln", unsafe {
                                    (self.k.layer_norm_bf16)(
                                        self.sc.idx_q_in.ptr,
                                        self.sc.norm_x.ptr,
                                        dw.indexer.q_input_norm_w.ptr,
                                        dw.indexer.q_input_norm_b.ptr,
                                        1,
                                        h,
                                        idx_eps,
                                        self.stream,
                                    )
                                })?;
                                self.linear_mxfp8(
                                    self.sc.idx_q.ptr,
                                    self.sc.idx_q_in.ptr,
                                    &dw.indexer.wq_b,
                                    1,
                                )?;
                                self.k.check("indexer_q_quant_scale", unsafe {
                                    (self.k.indexer_q_quant_scale)(
                                        self.sc.idx_q_fp8.ptr,
                                        self.sc.idx_w_f32.ptr,
                                        self.sc.idx_q.ptr,
                                        self.sc.idx_kw.ptr + (idx_d as u64) * 2,
                                        1,
                                        idx_h,
                                        idx_kw_dim,
                                        weights_scale,
                                        1e-10,
                                        self.stream,
                                    )
                                })?;
                                self.enqueue_indexer_topk_solo(
                                    self.kv.dsa_idx_k[di].ptr,
                                    self.sc.idx_row_ends.ptr,
                                    1,
                                    score_stride,
                                    idx_topk,
                                )?;
                                self.k
                                    .check("sparse_mqa_fp8_verify_sparse_devpos", unsafe {
                                        (self.k.sparse_mqa_fp8_verify_sparse_devpos)(
                                            mqa_out,
                                            q_ptr,
                                            self.kv.dsa_kv[di].ptr,
                                            pos_ptr,
                                            self.sc.idx_topk_ids.ptr,
                                            1,
                                            hq,
                                            idx_topk,
                                            sm_scale,
                                            self.stream,
                                        )
                                    })?;
                            }
                        } else if seq_kv <= idx_topk {
                            self.k.check("kv_dequant_fp8_to_bf16", unsafe {
                                (self.k.kv_dequant_fp8_to_bf16)(
                                    self.sc.kv_bf16_ws.ptr,
                                    self.kv.dsa_kv[di].ptr,
                                    seq_kv,
                                    self.stream,
                                )
                            })?;
                            self.k.check("mqa_bf16_prefill_causal", unsafe {
                                (self.k.mqa_bf16_prefill_causal)(
                                    mqa_out,
                                    self.sc.mqa_q.ptr,
                                    self.sc.kv_bf16_ws.ptr,
                                    start_pos as i32,
                                    m_i,
                                    hq,
                                    seq_kv,
                                    sm_scale,
                                    self.stream,
                                )
                            })?;
                        } else if m > 32 && seq_kv <= KV_BF16_WS_MAX_TOKS as i32 {
                            let sp_i = start_pos as i32;
                            let dense_rows = ((idx_topk - sp_i).max(0) as usize).min(m);
                            let sparse_rows = m - dense_rows;
                            self.k.check("kv_dequant_fp8_to_bf16_sp", unsafe {
                                (self.k.kv_dequant_fp8_to_bf16)(
                                    self.sc.kv_bf16_ws.ptr,
                                    self.kv.dsa_kv[di].ptr,
                                    seq_kv,
                                    self.stream,
                                )
                            })?;
                            if dense_rows > 0 {
                                self.k.check("mqa_bf16_prefill_causal_head", unsafe {
                                    (self.k.mqa_bf16_prefill_causal)(
                                        mqa_out,
                                        self.sc.mqa_q.ptr,
                                        self.sc.kv_bf16_ws.ptr,
                                        sp_i,
                                        dense_rows as i32,
                                        hq,
                                        sp_i + dense_rows as i32,
                                        sm_scale,
                                        self.stream,
                                    )
                                })?;
                            }
                            if sparse_rows > 0 {
                                let sp_m = sparse_rows as i32;
                                let norm_sp =
                                    self.sc.norm_x.ptr + (dense_rows * (h as usize) * 2) as u64;
                                let kw_sp = self.sc.idx_kw.ptr
                                    + (dense_rows * (idx_kw_dim as usize) * 2) as u64;
                                let re_sp = self.sc.idx_row_ends.ptr + (dense_rows * 4) as u64;
                                let q_row_bytes = (hq as usize) * (hd as usize) * 2;
                                let q_sp = self.sc.mqa_q.ptr + (dense_rows * q_row_bytes) as u64;
                                let out_sp = mqa_out + (dense_rows * q_row_bytes) as u64;
                                let sp_base_end = sp_i + dense_rows as i32 + 1;
                                self.k.check("indexer_q_ln", unsafe {
                                    (self.k.layer_norm_bf16)(
                                        self.sc.idx_q_in.ptr,
                                        norm_sp,
                                        dw.indexer.q_input_norm_w.ptr,
                                        dw.indexer.q_input_norm_b.ptr,
                                        sp_m,
                                        h,
                                        idx_eps,
                                        self.stream,
                                    )
                                })?;
                                self.linear_mxfp8(
                                    self.sc.idx_q.ptr,
                                    self.sc.idx_q_in.ptr,
                                    &dw.indexer.wq_b,
                                    sp_m,
                                )?;
                                self.k.check("indexer_q_quant_scale", unsafe {
                                    (self.k.indexer_q_quant_scale)(
                                        self.sc.idx_q_fp8.ptr,
                                        self.sc.idx_w_f32.ptr,
                                        self.sc.idx_q.ptr,
                                        kw_sp + (idx_d as u64) * 2,
                                        sp_m,
                                        idx_h,
                                        idx_kw_dim,
                                        weights_scale,
                                        1e-10,
                                        self.stream,
                                    )
                                })?;
                                self.enqueue_indexer_topk_solo_causal(
                                    self.kv.dsa_idx_k[di].ptr,
                                    re_sp,
                                    sparse_rows,
                                    seq_kv,
                                    idx_topk,
                                    Some(sp_base_end),
                                )?;
                                self.k.check("mqa_bf16_prefill_sparse", unsafe {
                                    (self.k.mqa_bf16_prefill_sparse)(
                                        out_sp,
                                        q_sp,
                                        self.sc.kv_bf16_ws.ptr,
                                        self.sc.idx_topk_ids.ptr,
                                        sp_m,
                                        hq,
                                        seq_kv,
                                        idx_topk,
                                        sm_scale,
                                        self.stream,
                                    )
                                })?;
                            }
                        } else {
                            self.k.check("indexer_q_ln", unsafe {
                                (self.k.layer_norm_bf16)(
                                    self.sc.idx_q_in.ptr,
                                    self.sc.norm_x.ptr,
                                    dw.indexer.q_input_norm_w.ptr,
                                    dw.indexer.q_input_norm_b.ptr,
                                    m_i,
                                    h,
                                    idx_eps,
                                    self.stream,
                                )
                            })?;
                            self.linear_mxfp8(
                                self.sc.idx_q.ptr,
                                self.sc.idx_q_in.ptr,
                                &dw.indexer.wq_b,
                                m_i,
                            )?;
                            self.k.check("indexer_q_quant_scale", unsafe {
                                (self.k.indexer_q_quant_scale)(
                                    self.sc.idx_q_fp8.ptr,
                                    self.sc.idx_w_f32.ptr,
                                    self.sc.idx_q.ptr,
                                    self.sc.idx_kw.ptr + (idx_d as u64) * 2,
                                    m_i,
                                    idx_h,
                                    idx_kw_dim,
                                    weights_scale,
                                    1e-10,
                                    self.stream,
                                )
                            })?;
                            self.enqueue_indexer_topk_solo(
                                self.kv.dsa_idx_k[di].ptr,
                                self.sc.idx_row_ends.ptr,
                                m,
                                seq_kv,
                                idx_topk,
                            )?;
                            self.k.check("sparse_mqa_fp8_prefill_direct", unsafe {
                                (self.k.sparse_mqa_fp8_verify_sparse_devpos)(
                                    mqa_out,
                                    self.sc.mqa_q.ptr,
                                    self.kv.dsa_kv[di].ptr,
                                    pos_ptr,
                                    self.sc.idx_topk_ids.ptr,
                                    m_i,
                                    hq,
                                    idx_topk,
                                    sm_scale,
                                    self.stream,
                                )
                            })?;
                        }
                        if do_cap {
                            if let Ok(cfg_g) = self.cap_step_cfg.lock() {
                                if let Some(ref ccfg) = *cfg_g {
                                    if ccfg.do_heal
                                        && ccfg.heal_role == "strip"
                                        && !ccfg.heal_b39
                                        && (ccfg.heal_b_start..=ccfg.heal_b_end).contains(&lidx)
                                        && (ccfg.heal_joint || blk.ffn_norm.is_none())
                                    {
                                        let da = dw.wo.k;
                                        let xa = self.read_gpu_u16_vec(mqa_out, m * da)?;
                                        if let Ok(mut cs) = self.cap_state.lock() {
                                            cs.heal_attn_inputs.insert(lidx, (xa, da));
                                        }
                                    }
                                }
                            }
                        }
                        self.linear_mxfp8(self.sc.proj_out.ptr, mqa_out, &dw.wo, m_i)?;
                    }
                    MixerKind::None => {}
                }

                // Fused `wide_write_attn` + `wide_read_ffn` (when this block has an FFN)!
                if let (Some(fnm), Some(fc)) = (&blk.ffn_norm, &blk.ffn_conn) {
                    self.k.check("wide_write_attn_read_ffn", unsafe {
                        (self.k.wide_write_read_rms_norm)(
                            alt_streams,
                            self.sc.norm_x.ptr,
                            0,
                            cur_streams,
                            self.sc.proj_out.ptr,
                            0,
                            ac.write_logit_f32.ptr,
                            ac.retention_logit_f32.ptr,
                            max_forget,
                            fc.read_logit_f32.ptr,
                            fnm.ptr,
                            eps,
                            0,
                            0,
                            0.0,
                            m_i,
                            h,
                            self.stream,
                        )
                    })?;
                    std::mem::swap(&mut cur_streams, &mut alt_streams);
                    have_primed_read = true;
                } else {
                    self.k.check("wide_write_attn", unsafe {
                        (self.k.wide_write_read_rms_norm)(
                            alt_streams,
                            self.sc.norm_x.ptr,
                            0,
                            cur_streams,
                            self.sc.proj_out.ptr,
                            0,
                            ac.write_logit_f32.ptr,
                            ac.retention_logit_f32.ptr,
                            max_forget,
                            ac.read_logit_f32.ptr,
                            an.ptr,
                            eps,
                            0,
                            0,
                            0.0,
                            m_i,
                            h,
                            self.stream,
                        )
                    })?;
                    std::mem::swap(&mut cur_streams, &mut alt_streams);
                    have_primed_read = false;
                    if do_cap && is_blk_end {
                        if let Ok(cfg_g) = self.cap_step_cfg.lock() {
                            if let Some(ref ccfg) = *cfg_g {
                                let w_read = if bi + 1 < n_blocks {
                                    blocks[bi + 1]
                                        .attn_conn
                                        .as_ref()
                                        .map(|c| stream_read_weights(&c.read_logit_host))
                                        .unwrap_or_else(|| stream_read_weights(&self.w.readout_logit_host))
                                } else {
                                    stream_read_weights(&self.w.readout_logit_host)
                                };
                                let ret_a = retention_vec(&ac.retention_logit_host, max_forget);
                                let write_a = write_vec(&ac.write_logit_host);
                                let aa: f32 = (0..w_read.len())
                                    .map(|s| w_read[s] * write_a[s])
                                    .sum::<f32>()
                                    .max(1e-6);
                                let post = self.read_gpu_u16_vec(cur_streams, m * (ns as usize) * (h as usize))?;
                                if let Ok(mut cs) = self.cap_state.lock() {
                                    cs.record_block_end(
                                        ccfg,
                                        lidx,
                                        m,
                                        ns as usize,
                                        h as usize,
                                        &post,
                                        &w_read,
                                        &ret_a,
                                        aa,
                                        aa,
                                        false,
                                    );
                                }
                            }
                        }
                    }
                }
            }

            // ---- FFN ----
            if let (Some(fnm), Some(fc)) = (&blk.ffn_norm, &blk.ffn_conn) {
                if !have_primed_read {
                    self.k.check("wide_read_ffn", unsafe {
                        (self.k.wide_write_read_rms_norm)(
                            0,
                            self.sc.norm_x.ptr,
                            0,
                            cur_streams,
                            0,
                            0,
                            0,
                            0,
                            max_forget,
                            fc.read_logit_f32.ptr,
                            fnm.ptr,
                            eps,
                            0,
                            0,
                            0.0,
                            m_i,
                            h,
                            self.stream,
                        )
                    })?;
                }
                let (ffn_upd_ptr, ffn_extra_ptr) = match blk.spec.ffn {
                    FfnKind::Dense => {
                        let df = blk.dense.as_ref().expect("dense ffn");
                        self.linear_mxfp8_pair_clamped_relu2(
                            self.sc.proj_out.ptr,
                            self.sc.norm_x.ptr,
                            &df.w1,
                            &df.w2,
                            m_i,
                            clamp,
                        )?;
                        if do_cap && lidx == 39 {
                            if let Ok(cfg_g) = self.cap_step_cfg.lock() {
                                if let Some(ref ccfg) = *cfg_g {
                                    if ccfg.do_heal && ccfg.heal_role == "strip" && ccfg.heal_b39 {
                                        let dx = df.w2.k;
                                        let mut raw_h = self.read_gpu_u16_vec(self.sc.ffn_h.ptr, m * dx)?;
                                        if m > 16 {
                                            for b in &mut raw_h {
                                                let x = f32::from_bits((*b as u32) << 16);
                                                let r = x.max(0.0);
                                                let y = r * r;
                                                let cy = clamp * (y / clamp).tanh();
                                                *b = f32_to_bf16_bits(cy);
                                            }
                                        }
                                        if let Ok(mut cs) = self.cap_state.lock() {
                                            cs.heal_b39_x_cur = Some((raw_h, dx));
                                        }
                                    }
                                }
                            }
                        }
                        (self.sc.proj_out.ptr, 0u64)
                    }
                    FfnKind::Moe => {
                        let mw = blk.moe.as_ref().expect("moe ffn");
                        if !moe_forked {
                            self.enqueue_routed_moe_chain(
                                mw.gate_bf16.ptr,
                                mw.gate_c12.as_ref(),
                                mw.router_biases_f32.ptr,
                                mw.down_proj.ptr,
                                mw.down_proj_c12.as_ref(),
                                mw.up_proj.ptr,
                                mw.up_proj_c12.as_ref(),
                                mw.experts_w1_fp4.ptr,
                                mw.experts_w1_sf.ptr,
                                mw.experts_w2_fp4.ptr,
                                mw.experts_w2_sf.ptr,
                                mw.experts_sf_swizzled,
                                mw.routed_norm.ptr,
                                m,
                                self.moe_t1_max_m,
                                self.sc.lt_ws.ptr,
                                self.sc.lt_ws.bytes as u64,
                                self.stream,
                            )?;
                        }
                        self.linear_mxfp8_pair_clamped_relu2(
                            self.sc.shared_out.ptr,
                            self.sc.norm_x.ptr,
                            &mw.shared_w1,
                            &mw.shared_w2,
                            m_i,
                            clamp,
                        )?;
                        if moe_forked {
                            self.drv.stream_wait_event(self.stream, &self.moe_join_ev)?;
                        }
                        if do_cap {
                            if let Ok(cfg_g) = self.cap_step_cfg.lock() {
                                if let Some(ref ccfg) = *cfg_g {
                                    if ccfg.do_heal
                                        && ccfg.heal_role == "strip"
                                        && !ccfg.heal_b39
                                        && (ccfg.heal_b_start..=ccfg.heal_b_end).contains(&lidx)
                                    {
                                        let dm = self.w.cfg.moe.expert_latent_dim;
                                        let xm = self.read_gpu_u16_vec(self.sc.latent_out.ptr, m * dm)?;
                                        if let Ok(mut cs) = self.cap_state.lock() {
                                            cs.heal_moe_inputs.insert(lidx, (xm, dm));
                                        }
                                    }
                                }
                            }
                        }
                        // Fuse `routed_out + shared_out` directly inside `wide_write_read_rms_norm` (FP32)!
                        (self.sc.routed_out.ptr, self.sc.shared_out.ptr)
                    }
                    FfnKind::None => (0u64, 0u64),
                };

                // Chain `wide_write_ffn` directly with next block's `wide_read_attn` (+ `sc_x`!)
                // OR with the final readout norm on the last block!
                if bi + 1 < n_blocks {
                    let nb = &blocks[bi + 1];
                    if let (Some(nan), Some(nac)) = (&nb.attn_norm, &nb.attn_conn) {
                        let (sc_out, sc_rlogit, sc_w, sc_eps) = if let Some(mw) = &nb.moe {
                            (
                                self.sc.sc_x.ptr,
                                mw.shortcut_read_logit_f32.ptr,
                                mw.shortcut_pre_norm.ptr,
                                eps,
                            )
                        } else {
                            (0, 0, 0, 0.0)
                        };
                        self.k.check("wide_write_ffn_read_next", unsafe {
                            (self.k.wide_write_read_rms_norm)(
                                alt_streams,
                                self.sc.norm_x.ptr,
                                sc_out,
                                cur_streams,
                                ffn_upd_ptr,
                                ffn_extra_ptr,
                                fc.write_logit_f32.ptr,
                                fc.retention_logit_f32.ptr,
                                max_forget,
                                nac.read_logit_f32.ptr,
                                nan.ptr,
                                eps,
                                sc_rlogit,
                                sc_w,
                                sc_eps,
                                m_i,
                                h,
                                self.stream,
                            )
                        })?;
                        std::mem::swap(&mut cur_streams, &mut alt_streams);
                        have_primed_read = true;
                        if let Some(ref df) = self.dflash {
                            if df.tap_active {
                                if let Some(tap_idx) = df.should_tap_layer(lidx) {
                                    df.capture_tap_row(
                                        &self.k,
                                        self.sc.norm_x.ptr,
                                        m_i,
                                        h,
                                        tap_idx as i32,
                                        self.stream,
                                    )?;
                                }
                            }
                        }
                        if do_cap && is_blk_end {
                            if let Ok(cfg_g) = self.cap_step_cfg.lock() {
                                if let Some(ref ccfg) = *cfg_g {
                                    let w_read = stream_read_weights(&nb.attn_conn.as_ref().unwrap().read_logit_host);
                                    let ret_ffn = retention_vec(&fc.retention_logit_host, max_forget);
                                    let write_ffn = write_vec(&fc.write_logit_host);
                                    let (ret_tot, alpha_ffn, alpha_attn) = if let Some((wa, ra)) = cap_attn_conn_host {
                                        let ret_a = retention_vec(ra, max_forget);
                                        let write_a = write_vec(wa);
                                        let rt: Vec<f32> = (0..ret_ffn.len()).map(|s| ret_a[s] * ret_ffn[s]).collect();
                                        let af: f32 = (0..w_read.len()).map(|s| w_read[s] * write_ffn[s]).sum::<f32>().max(1e-6);
                                        let aa: f32 = (0..w_read.len()).map(|s| w_read[s] * ret_ffn[s] * write_a[s]).sum::<f32>().max(1e-6);
                                        (rt, af, aa)
                                    } else {
                                        let af: f32 = (0..w_read.len()).map(|s| w_read[s] * write_ffn[s]).sum::<f32>().max(1e-6);
                                        (ret_ffn, af, af)
                                    };
                                    let post = self.read_gpu_u16_vec(cur_streams, m * (ns as usize) * (h as usize))?;
                                    if let Ok(mut cs) = self.cap_state.lock() {
                                        cs.record_block_end(ccfg, lidx, m, ns as usize, h as usize, &post, &w_read, &ret_tot, alpha_ffn, alpha_attn, blk.moe.is_some());
                                    }
                                }
                            }
                        }
                        continue;
                    }
                } else {
                    // Last block: fuse `wide_write_ffn` + final readout!
                    self.k.check("wide_write_ffn_readout_final", unsafe {
                        (self.k.wide_write_read_rms_norm)(
                            alt_streams,
                            self.sc.norm_x.ptr,
                            0,
                            cur_streams,
                            ffn_upd_ptr,
                            ffn_extra_ptr,
                            fc.write_logit_f32.ptr,
                            fc.retention_logit_f32.ptr,
                            max_forget,
                            self.w.readout_logit_f32.ptr,
                            self.w.final_norm.ptr,
                            eps,
                            0,
                            0,
                            0.0,
                            m_i,
                            h,
                            self.stream,
                        )
                    })?;
                    std::mem::swap(&mut cur_streams, &mut alt_streams);
                    have_primed_read = true;
                    if let Some(ref df) = self.dflash {
                        if df.tap_active {
                            if let Some(tap_idx) = df.should_tap_layer(lidx) {
                                df.capture_tap_row(
                                    &self.k,
                                    self.sc.norm_x.ptr,
                                    m_i,
                                    h,
                                    tap_idx as i32,
                                    self.stream,
                                )?;
                            }
                        }
                    }
                    if do_cap && is_blk_end {
                        if let Ok(cfg_g) = self.cap_step_cfg.lock() {
                            if let Some(ref ccfg) = *cfg_g {
                                let w_read = stream_read_weights(&self.w.readout_logit_host);
                                let ret_ffn = retention_vec(&fc.retention_logit_host, max_forget);
                                let write_ffn = write_vec(&fc.write_logit_host);
                                let w_ro_sig: Vec<f32> = self.w.readout_logit_host.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();
                                cap_b39_alpha = Some((0..w_ro_sig.len()).map(|s| w_ro_sig[s] * write_ffn[s]).sum());
                                let af: f32 = (0..w_read.len()).map(|s| w_read[s] * write_ffn[s]).sum::<f32>().max(1e-6);
                                let post = self.read_gpu_u16_vec(cur_streams, m * (ns as usize) * (h as usize))?;
                                if let Ok(mut cs) = self.cap_state.lock() {
                                    cs.record_block_end(ccfg, lidx, m, ns as usize, h as usize, &post, &w_read, &ret_ffn, af, af, blk.moe.is_some());
                                }
                            }
                        }
                    }
                    continue;
                }

                self.k.check("wide_write_ffn", unsafe {
                    (self.k.wide_write_read_rms_norm)(
                        alt_streams,
                        self.sc.norm_x.ptr,
                        0,
                        cur_streams,
                        ffn_upd_ptr,
                        ffn_extra_ptr,
                        fc.write_logit_f32.ptr,
                        fc.retention_logit_f32.ptr,
                        max_forget,
                        fc.read_logit_f32.ptr,
                        fnm.ptr,
                        eps,
                        0,
                        0,
                        0.0,
                        m_i,
                        h,
                        self.stream,
                    )
                })?;
                std::mem::swap(&mut cur_streams, &mut alt_streams);
                have_primed_read = false;
            }
        }

        if do_cap {
            if let Ok(cfg_g) = self.cap_step_cfg.lock() {
                if let Some(ref ccfg) = *cfg_g {
                    let final_streams = if ccfg.do_heal && ccfg.heal_role == "strip" && ccfg.heal_b39 {
                        Some(self.read_gpu_u16_vec(cur_streams, m * (ns as usize) * (h as usize))?)
                    } else {
                        None
                    };
                    if let Ok(mut cs) = self.cap_state.lock() {
                        cs.end_step(ccfg, m, ns as usize, h as usize, final_streams.as_deref(), &self.w.readout_logit_host, cap_b39_alpha);
                    }
                }
            }
        }
        if !have_primed_read {
            self.k.check("wide_readout_final", unsafe {
                (self.k.wide_write_read_rms_norm)(
                    0,
                    self.sc.norm_x.ptr,
                    0,
                    cur_streams,
                    0,
                    0,
                    0,
                    0,
                    max_forget,
                    self.w.readout_logit_f32.ptr,
                    self.w.final_norm.ptr,
                    eps,
                    0,
                    0,
                    0.0,
                    m_i,
                    h,
                    self.stream,
                )
            })?;
        }

        if !run_lm_head {
            return Ok(());
        }
        let vocab = self.w.cfg.vocab_size as i32;
        if lm_head_all_rows {
            self.lm_head_batched(self.sc.norm_x.ptr, m_i, vocab, h)
        } else {
            let last_h_ptr = self.sc.norm_x.ptr + ((m - 1) as u64) * (h as u64) * 2;
            self.lm_head(last_h_ptr, vocab, h)
        }
    }

    /// Execute the single-layer `mtp_layers.0` forward pass (Megatron norm concat ->
    /// `eagle_linear` -> DSA w/ lossless BF16 KV cache -> shortcut Latent MoE ->
    /// fused `residual_add_two_rms_norm`).
    #[allow(clippy::too_many_arguments)]
    fn enqueue_mtp_body(
        &self,
        mtp: &MtpWeights,
        ids_ptr: u64,
        pos_ptr: u64,
        hidden_in_ptr: u64,
        m: usize,
        start_pos: usize,
        use_devpos_attn: bool,
    ) -> Result<(), String> {
        let m_i = m as i32;
        let h = self.w.cfg.dim as i32;
        let eps = self.w.cfg.norm_eps;
        let clamp = self.w.cfg.squared_relu_tanh_clamp_scale;
        let hq = self.w.cfg.n_heads as i32;
        let hd = self.w.cfg.head_dim as i32;
        let sm_scale = (hd as f32).powf(-0.5);
        let idx_h = self.w.cfg.dsa.n_heads as i32;
        let idx_d = self.w.cfg.dsa.head_dim as i32;
        let idx_kw_dim = idx_d + idx_h;
        let idx_topk = self.w.cfg.dsa.topk as i32;
        let idx_eps = self.w.cfg.dsa.norm_eps;
        let weights_scale = (idx_d as f32).powf(-0.5) * (idx_h as f32).powf(-0.5);
        let seq_kv = (start_pos + m) as i32;
        let mtp_kv = self.kv.mtp_kv_bf16.as_ref().expect("mtp bf16 kv").ptr;
        let mtp_ik = self.kv.mtp_idx_k.as_ref().expect("mtp idx k").ptr;
        let mqa_out = self.sc.qkv.ptr;

        self.k.check("mtp_embed_gather", unsafe {
            (self.k.embed_gather_bf16)(
                self.sc.mtp_emb.ptr,
                self.w.tok_embeddings.ptr,
                ids_ptr,
                m_i,
                h,
                self.stream,
            )
        })?;
        self.k.check("mtp_megatron_norm_concat", unsafe {
            (self.k.megatron_norm_concat)(
                self.sc.mtp_cat.ptr,
                self.sc.mtp_emb.ptr,
                hidden_in_ptr,
                mtp.norm_e.ptr,
                mtp.norm_h.ptr,
                m_i,
                h,
                0,
                2 * h,
                eps,
                self.stream,
            )
        })?;
        self.linear_mxfp8(
            self.sc.mtp_res0.ptr,
            self.sc.mtp_cat.ptr,
            &mtp.eagle_linear,
            m_i,
        )?;

        // CRITICAL FIX: `mtp.shortcut_pre_norm` reads `mtp_res0` (PRE-attention residual),
        // matching `vllm/models/mistral/mistral_large5/nvidia/mtp.py:429,443,473`!
        self.k.check("mtp_shortcut_norm", unsafe {
            (self.k.rms_norm_bf16)(
                self.sc.sc_x.ptr,
                self.sc.mtp_res0.ptr,
                mtp.shortcut_pre_norm.ptr,
                m_i,
                h,
                eps,
                self.stream,
            )
        })?;
        let mtp_moe_forked = self.moe_overlap_enabled;
        if mtp_moe_forked {
            self.moe_fork_ev.record(self.stream)?;
            self.drv
                .stream_wait_event(self.side_stream, &self.moe_fork_ev)?;
            self.enqueue_routed_moe_chain(
                mtp.gate_bf16.ptr,
                mtp.gate_c12.as_ref(),
                mtp.router_biases_f32.ptr,
                mtp.down_proj.ptr,
                mtp.down_proj_c12.as_ref(),
                mtp.up_proj.ptr,
                mtp.up_proj_c12.as_ref(),
                mtp.experts_w1_fp4.ptr,
                mtp.experts_w1_sf.ptr,
                mtp.experts_w2_fp4.ptr,
                mtp.experts_w2_sf.ptr,
                mtp.experts_sf_swizzled,
                mtp.routed_norm.ptr,
                m,
                self.moe_t1_max_m,
                self.sc.side_lt_ws.ptr,
                self.sc.side_lt_ws.bytes as u64,
                self.side_stream,
            )?;
            self.moe_join_ev.record(self.side_stream)?;
        }

        self.k.check("mtp_attn_norm", unsafe {
            (self.k.rms_norm_bf16)(
                self.sc.norm_x.ptr,
                self.sc.mtp_res0.ptr,
                mtp.attn_norm.ptr,
                m_i,
                h,
                eps,
                self.stream,
            )
        })?;
        self.linear_mxfp8(self.sc.mqa_qkv.ptr, self.sc.norm_x.ptr, &mtp.dsa.wqkv, m_i)?;
        let mtp_q_ptr = if m == 1 {
            let q = self.sc.mqa_qkv.ptr;
            let k = q + (mtp.dsa.nq as u64) * 2;
            let v = k + (mtp.dsa.nk as u64) * 2;
            self.k.check("mtp_kv_write_bf16", unsafe {
                (self.k.kv_write_bf16)(mtp_kv, k, v, pos_ptr, 1, self.stream)
            })?;
            q
        } else {
            self.k.check("mtp_split_qkv_write_bf16_kv", unsafe {
                (self.k.split_qkv_write_bf16_kv)(
                    self.sc.mqa_q.ptr,
                    mtp_kv,
                    self.sc.mqa_qkv.ptr,
                    pos_ptr,
                    m_i,
                    mtp.dsa.nq as i32,
                    self.stream,
                )
            })?;
            self.sc.mqa_q.ptr
        };
        self.linear_bf16_opt_c12(
            self.sc.idx_kw.ptr,
            self.sc.norm_x.ptr,
            mtp.dsa.indexer.wk_weights_proj.ptr,
            None,
            m_i,
            idx_kw_dim,
            h,
            false,
        )?;
        self.k.check("mtp_indexer_k_norm_cache", unsafe {
            (self.k.indexer_k_norm_cache)(
                mtp_ik,
                self.sc.idx_kw.ptr,
                mtp.dsa.indexer.k_norm_w.ptr,
                mtp.dsa.indexer.k_norm_b.ptr,
                pos_ptr,
                m_i,
                idx_kw_dim,
                idx_eps,
                1e-10,
                self.stream,
            )
        })?;
        if seq_kv <= idx_topk {
            if use_devpos_attn && m <= MAX_VERIFY_M {
                self.k.check("mtp_mqa_bf16_decode_causal", unsafe {
                    (self.k.mqa_bf16_decode_causal_devpos)(
                        mqa_out,
                        mtp_q_ptr,
                        mtp_kv,
                        pos_ptr,
                        m_i,
                        hq,
                        sm_scale,
                        self.stream,
                    )
                })?;
            } else {
                self.k.check("mtp_mqa_bf16_prefill_causal", unsafe {
                    (self.k.mqa_bf16_prefill_causal)(
                        mqa_out,
                        mtp_q_ptr,
                        mtp_kv,
                        start_pos as i32,
                        m_i,
                        hq,
                        seq_kv,
                        sm_scale,
                        self.stream,
                    )
                })?;
            }
        } else {
            self.k.check("mtp_indexer_q_ln", unsafe {
                (self.k.layer_norm_bf16)(
                    self.sc.idx_q_in.ptr,
                    self.sc.norm_x.ptr,
                    mtp.dsa.indexer.q_input_norm_w.ptr,
                    mtp.dsa.indexer.q_input_norm_b.ptr,
                    m_i,
                    h,
                    idx_eps,
                    self.stream,
                )
            })?;
            self.linear_mxfp8(
                self.sc.idx_q.ptr,
                self.sc.idx_q_in.ptr,
                &mtp.dsa.indexer.wq_b,
                m_i,
            )?;
            self.k.check("mtp_indexer_q_quant_scale", unsafe {
                (self.k.indexer_q_quant_scale)(
                    self.sc.idx_q_fp8.ptr,
                    self.sc.idx_w_f32.ptr,
                    self.sc.idx_q.ptr,
                    self.sc.idx_kw.ptr + (idx_d as u64) * 2,
                    m_i,
                    idx_h,
                    idx_kw_dim,
                    weights_scale,
                    1e-10,
                    self.stream,
                )
            })?;
            let is_sparse_devpos = use_devpos_attn && m <= MAX_VERIFY_M;
            let score_stride = if is_sparse_devpos {
                if seq_kv <= 8192 {
                    8192i32
                } else if seq_kv <= 32768 {
                    32768i32
                } else if seq_kv <= 131072 {
                    131072i32
                } else {
                    self.kv.max_seq_len as i32
                }
            } else {
                (seq_kv + 3) & !3
            };
            if is_sparse_devpos {
                self.k.check("mtp_pos_plus_one", unsafe {
                    (self.k.pos_plus_one)(self.sc.idx_row_ends.ptr, pos_ptr, m_i, self.stream)
                })?;
            }
            self.enqueue_indexer_topk_solo(
                mtp_ik,
                self.sc.idx_row_ends.ptr,
                m,
                score_stride,
                idx_topk,
            )?;
            if is_sparse_devpos {
                self.k.check("mtp_mqa_bf16_verify_sparse_devpos", unsafe {
                    (self.k.mqa_bf16_verify_sparse_devpos)(
                        mqa_out,
                        mtp_q_ptr,
                        mtp_kv,
                        pos_ptr,
                        self.sc.idx_topk_ids.ptr,
                        m_i,
                        hq,
                        idx_topk,
                        sm_scale,
                        self.stream,
                    )
                })?;
            } else {
                self.k.check("mtp_mqa_bf16_prefill_sparse", unsafe {
                    (self.k.mqa_bf16_prefill_sparse)(
                        mqa_out,
                        mtp_q_ptr,
                        mtp_kv,
                        self.sc.idx_topk_ids.ptr,
                        m_i,
                        hq,
                        seq_kv,
                        idx_topk,
                        sm_scale,
                        self.stream,
                    )
                })?;
            }
        }
        self.linear_mxfp8(self.sc.proj_out.ptr, mqa_out, &mtp.dsa.wo, m_i)?;

        self.k.check("mtp_add_rms_norm", unsafe {
            (self.k.add_rms_norm_bf16)(
                self.sc.norm_x.ptr,
                self.sc.mtp_res1.ptr,
                self.sc.mtp_res0.ptr,
                self.sc.proj_out.ptr,
                mtp.ffn_norm.ptr,
                m_i,
                h,
                eps,
                self.stream,
            )
        })?;

        if !mtp_moe_forked {
            self.enqueue_routed_moe_chain(
                mtp.gate_bf16.ptr,
                mtp.gate_c12.as_ref(),
                mtp.router_biases_f32.ptr,
                mtp.down_proj.ptr,
                mtp.down_proj_c12.as_ref(),
                mtp.up_proj.ptr,
                mtp.up_proj_c12.as_ref(),
                mtp.experts_w1_fp4.ptr,
                mtp.experts_w1_sf.ptr,
                mtp.experts_w2_fp4.ptr,
                mtp.experts_w2_sf.ptr,
                mtp.experts_sf_swizzled,
                mtp.routed_norm.ptr,
                m,
                self.moe_t1_max_m,
                self.sc.lt_ws.ptr,
                self.sc.lt_ws.bytes as u64,
                self.stream,
            )?;
        }
        self.linear_mxfp8_pair_clamped_relu2(
            self.sc.shared_out.ptr,
            self.sc.norm_x.ptr,
            &mtp.shared_w1,
            &mtp.shared_w2,
            m_i,
            clamp,
        )?;
        if mtp_moe_forked {
            self.drv.stream_wait_event(self.stream, &self.moe_join_ev)?;
        }
        self.k.check("mtp_final_res_norm", unsafe {
            (self.k.residual_add_two_rms_norm)(
                self.sc.mtp_h_out.ptr,
                self.sc.mtp_res1.ptr,
                self.sc.routed_out.ptr,
                self.sc.shared_out.ptr,
                mtp.norm.ptr,
                m_i,
                h,
                eps,
                self.stream,
            )
        })
    }

    fn read_filtered_batch(
        &mut self,
        m: usize,
    ) -> Result<Vec<Option<AikoSampleFilterOut>>, String> {
        let total_bytes = m * SAMPLE_FILTER_BYTES;
        self.drv.dtoh(
            &mut self.pin_filter.as_mut_slice()[..total_bytes],
            self.sc.filter_out_dev.ptr,
            self.stream,
        )?;
        self.done_waiter.record_and_wait(self.stream, SPIN_LIMIT_US)?;
        let mut res = Vec::with_capacity(m);
        for i in 0..m {
            let ptr = unsafe {
                self.pin_filter
                    .ptr
                    .add(i * SAMPLE_FILTER_BYTES)
                    .cast::<AikoSampleFilterOut>()
            };
            let out = unsafe { std::ptr::read_unaligned(ptr) };
            if out.overflow != 0 || out.count <= 0 {
                res.push(None);
            } else {
                res.push(Some(out));
            }
        }
        Ok(res)
    }

    pub fn has_screened_lm_head(&self) -> bool {
        self.w.screened_lm_head.is_some()
    }

    pub fn forward_mtp_prefill_screened(
        &mut self,
        prompt_tokens: &[u32],
        first_sampled_tok: u32,
        temperature: f32,
        min_p: f32,
        seed: i64,
    ) -> Result<(), String> {
        let total = prompt_tokens.len();
        let c_start = total - total.min(self.sc.max_t);
        self.forward_mtp_prefill_screened_at(
            prompt_tokens,
            c_start,
            first_sampled_tok,
            temperature,
            min_p,
            seed,
        )
    }

    pub fn forward_mtp_prefill_screened_at(
        &mut self,
        prompt_tokens: &[u32],
        start_pos: usize,
        first_sampled_tok: u32,
        temperature: f32,
        min_p: f32,
        seed: i64,
    ) -> Result<(), String> {
        self.wait_aux_copy()?;
        let Some(ref mtp_ref) = self.w.mtp else {
            return Ok(());
        };
        let Some(ref scr_ref) = self.w.screened_lm_head else {
            return Err("screened LM head not initialized".to_string());
        };
        let mtp = mtp_ref as *const MtpWeights;
        let scr = scr_ref as *const crate::loader::ScreenedLmHeadWeights;
        let out_w = self
            .w
            .output_weight
            .as_ref()
            .expect("raw output weight")
            .ptr;

        let total = prompt_tokens.len();
        let c_start = start_pos.max(total.saturating_sub(self.sc.max_t));
        let c_len = total - c_start;
        let mut shifted_ids = Vec::with_capacity(c_len);
        shifted_ids.extend_from_slice(&prompt_tokens[c_start + 1..]);
        shifted_ids.push(first_sampled_tok);

        let ids_bytes: Vec<u8> = shifted_ids
            .iter()
            .flat_map(|&t| (t as i32).to_le_bytes())
            .collect();
        let pos_bytes: Vec<u8> = (0..c_len)
            .flat_map(|i| ((c_start + i) as i32).to_le_bytes())
            .collect();
        let row_ends_bytes: Vec<u8> = (0..c_len)
            .flat_map(|i| ((c_start + i + 1) as i32).to_le_bytes())
            .collect();
        self.drv
            .htod(self.sc.ids_i32.ptr, &ids_bytes, self.stream)?;
        self.drv
            .htod(self.sc.pos_i32.ptr, &pos_bytes, self.stream)?;
        self.drv
            .htod(self.sc.idx_row_ends.ptr, &row_ends_bytes, self.stream)?;

        // Stage initial screened params in disjoint `pin_in[384..528]` (144 B + 4 B).
        let sp = &mut self.pin_in.as_mut_slice()[384..528];
        sp.fill(0);
        // idx_map_i64=0, exp_idx_i32=[0;6], idx_map_i32=0, prefill_len=0 are already 0.
        sp[SCR_OFF_CU_LOGITS_I32 as usize..SCR_OFF_CU_LOGITS_I32 as usize + 4]
            .copy_from_slice(&0i32.to_le_bytes());
        sp[SCR_OFF_CU_LOGITS_I32 as usize + 4..SCR_OFF_CU_LOGITS_I32 as usize + 8]
            .copy_from_slice(&1i32.to_le_bytes());
        let allow_sparse = u8::from(temperature > 0.0 && min_p > 0.0);
        sp[SCR_OFF_ALLOW_SPARSE_U8 as usize] = allow_sparse;
        sp[SCR_OFF_TEMP_F32 as usize..SCR_OFF_TEMP_F32 as usize + 4]
            .copy_from_slice(&temperature.to_le_bytes());
        sp[SCR_OFF_MIN_P_F32 as usize..SCR_OFF_MIN_P_F32 as usize + 4]
            .copy_from_slice(&min_p.to_le_bytes());
        sp[SCR_OFF_SEEDS_I64 as usize..SCR_OFF_SEEDS_I64 as usize + 8]
            .copy_from_slice(&seed.to_le_bytes());
        sp[SCR_OFF_DRAFT_POS_I64 as usize..SCR_OFF_DRAFT_POS_I64 as usize + 8]
            .copy_from_slice(&(total as i64).to_le_bytes());
        sp[SCR_OFF_DRAFT_STEP_I64 as usize..SCR_OFF_DRAFT_STEP_I64 as usize + 8]
            .copy_from_slice(&0i64.to_le_bytes());
        for i in 0..MAX_VERIFY_M {
            let off = SCR_OFF_VERIFY_POS_I64 as usize + i * 8;
            sp[off..off + 8].copy_from_slice(&((total + i) as i64).to_le_bytes());
        }
        self.drv.htod(
            self.sc.scr_params_dev.ptr,
            &self.pin_in.as_slice()[384..528],
            self.stream,
        )?;
        self.pin_in.as_mut_slice()[528..532].copy_from_slice(&(total as i32).to_le_bytes());
        self.drv.htod(
            self.sc.mtp_meta_dev.ptr + 24,
            &self.pin_in.as_slice()[528..532],
            self.stream,
        )?;

        unsafe {
            self.enqueue_mtp_body(
                &*mtp,
                self.sc.ids_i32.ptr,
                self.sc.pos_i32.ptr,
                self.sc.target_hidden_save.ptr,
                c_len,
                c_start,
                false,
            )?;
        }
        let h = self.w.cfg.dim;
        let vocab = self.w.cfg.vocab_size as i32;
        let last_h = self.sc.mtp_h_out.ptr + ((c_len - 1) as u64) * (h as u64) * 2;
        self.drv
            .dtod(self.sc.mtp_step_h_in.ptr, last_h, h * 2, self.stream)?;
        let sb = self.sc.scr_params_dev.ptr;
        unsafe {
            self.k.check(
                "had1bit_sparse_draft_p0",
                (self.k.had1bit_sparse_draft)(
                    self.sc.mtp_step_h_in.ptr,
                    out_w,
                    (*scr).w_had1bit.ptr,
                    (*scr).w_had1bit_alpha.ptr,
                    sb + SCR_OFF_IDX_MAP_I64,
                    sb + SCR_OFF_ALLOW_SPARSE_U8,
                    sb + SCR_OFF_TEMP_F32,
                    sb + SCR_OFF_MIN_P_F32,
                    sb + SCR_OFF_SEEDS_I64,
                    sb + SCR_OFF_DRAFT_POS_I64,
                    sb + SCR_OFF_DRAFT_STEP_I64,
                    self.sc.scr_ub.ptr,
                    self.sc.scr_meta.ptr,
                    self.sc.scr_cand_ids.ptr,
                    self.sc.scr_cand_logits.ptr,
                    self.sc.draft_cand_cnt.ptr,
                    self.sc.draft_cand_ids.ptr,
                    self.sc.draft_cand_probs.ptr,
                    sb + SCR_OFF_OUT_DRAFT_TOK_I64,
                    1,
                    vocab,
                    h as i32,
                    MAX_SPEC_K as i32,
                    1,
                    5.5,
                    2.5,
                    self.stream,
                ),
            )?;
            self.k.check(
                "mtp_advance_draft_p0",
                (self.k.mtp_advance_draft_slot)(
                    self.sc.mtp_meta_dev.ptr,
                    self.sc.mtp_meta_dev.ptr + 24,
                    self.sc.verify_meta_dev.ptr,
                    sb + SCR_OFF_DRAFT_POS_I64,
                    sb + SCR_OFF_DRAFT_STEP_I64,
                    sb + SCR_OFF_OUT_DRAFT_TOK_I64,
                    0,
                    self.stream,
                ),
            )?;
        }
        Ok(())
    }

    pub fn forward_mtp_update_screened(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        greedy: bool,
    ) -> Result<(), String> {
        self.wait_aux_copy()?;
        let Some(ref mtp_ref) = self.w.mtp else {
            return Ok(());
        };
        let Some(ref scr_ref) = self.w.screened_lm_head else {
            return Err("screened LM head not initialized".to_string());
        };
        let mtp = mtp_ref as *const MtpWeights;
        let scr = scr_ref as *const crate::loader::ScreenedLmHeadWeights;
        let out_w = self
            .w
            .output_weight
            .as_ref()
            .expect("raw output weight")
            .ptr;

        let m = tokens.len();
        if m == 0 || m > MAX_VERIFY_M || start_pos + m > self.kv.max_seq_len {
            return Err(format!("invalid mtp update start={start_pos} m={m}"));
        }
        let h = self.w.cfg.dim;
        let vocab = self.w.cfg.vocab_size as i32;
        let sb = self.sc.scr_params_dev.ptr;
        let next_pos = (start_pos + m) as i64;

        // Disjoint pinned slices: `mtp_meta` at `256..304`, `draft_pos/step` at `304..320`.
        {
            let mb = &mut self.pin_in.as_mut_slice()[256..304];
            for (i, &t) in tokens.iter().enumerate() {
                mb[i * 4..i * 4 + 4].copy_from_slice(&(t as i32).to_le_bytes());
                mb[24 + i * 4..24 + i * 4 + 4]
                    .copy_from_slice(&((start_pos + i) as i32).to_le_bytes());
            }
            let dp = &mut self.pin_in.as_mut_slice()[304..320];
            dp[0..8].copy_from_slice(&next_pos.to_le_bytes());
            dp[8..16].copy_from_slice(&0i64.to_le_bytes());
        }
        self.drv.htod(
            self.sc.mtp_meta_dev.ptr,
            &self.pin_in.as_slice()[256..304],
            self.stream,
        )?;
        self.drv.htod(
            sb + SCR_OFF_DRAFT_POS_I64,
            &self.pin_in.as_slice()[304..320],
            self.stream,
        )?;

        let ids_ptr = self.sc.mtp_meta_dev.ptr;
        let pos_ptr = self.sc.mtp_meta_dev.ptr + 24;
        let last_h = self.sc.mtp_h_out.ptr + ((m - 1) as u64) * (h as u64) * 2;
        let end_kv = start_pos + m;
        let ctx_mode: u8 = if end_kv <= 320 {
            0
        } else if end_kv <= self.w.cfg.dsa.topk {
            1
        } else if end_kv <= 8192 {
            2
        } else if end_kv <= 32768 {
            3
        } else if end_kv <= 131072 {
            4
        } else {
            5
        };
        let mqa_splits = if ctx_mode >= 2 {
            16
        } else if ctx_mode == 1 {
            8
        } else {
            1
        };
        let can_graph = !self.graph_disabled && ctx_mode <= 4;

        if can_graph {
            let key = (m, greedy, ctx_mode);
            if !self.mtp_update_graphs.contains_key(&key)
                && self.drv.begin_capture(self.stream).is_ok()
            {
                unsafe {
                    let _ = (self.k.set_mqa_splits_override)(mqa_splits);
                }
                let body_res = unsafe {
                    self.enqueue_mtp_body(
                        &*mtp,
                        ids_ptr,
                        pos_ptr,
                        self.sc.target_hidden_save.ptr,
                        m,
                        start_pos,
                        true,
                    )
                }
                .and_then(|()| {
                    self.drv
                        .dtod(self.sc.mtp_step_h_in.ptr, last_h, h * 2, self.stream)
                })
                .and_then(|()| {
                    self.k.check("had1bit_sparse_draft_u", unsafe {
                        (self.k.had1bit_sparse_draft)(
                            self.sc.mtp_step_h_in.ptr,
                            out_w,
                            (*scr).w_had1bit.ptr,
                            (*scr).w_had1bit_alpha.ptr,
                            sb + SCR_OFF_IDX_MAP_I64,
                            sb + SCR_OFF_ALLOW_SPARSE_U8,
                            sb + SCR_OFF_TEMP_F32,
                            sb + SCR_OFF_MIN_P_F32,
                            sb + SCR_OFF_SEEDS_I64,
                            sb + SCR_OFF_DRAFT_POS_I64,
                            sb + SCR_OFF_DRAFT_STEP_I64,
                            self.sc.scr_ub.ptr,
                            self.sc.scr_meta.ptr,
                            self.sc.scr_cand_ids.ptr,
                            self.sc.scr_cand_logits.ptr,
                            self.sc.draft_cand_cnt.ptr,
                            self.sc.draft_cand_ids.ptr,
                            self.sc.draft_cand_probs.ptr,
                            sb + SCR_OFF_OUT_DRAFT_TOK_I64,
                            1,
                            vocab,
                            h as i32,
                            MAX_SPEC_K as i32,
                            1,
                            5.5,
                            2.5,
                            self.stream,
                        )
                    })
                })
                .and_then(|()| {
                    self.k.check("mtp_advance_draft_u", unsafe {
                        (self.k.mtp_advance_draft_slot)(
                            ids_ptr,
                            pos_ptr,
                            self.sc.verify_meta_dev.ptr,
                            sb + SCR_OFF_DRAFT_POS_I64,
                            sb + SCR_OFF_DRAFT_STEP_I64,
                            sb + SCR_OFF_OUT_DRAFT_TOK_I64,
                            0,
                            self.stream,
                        )
                    })
                });
                let end_res = self.drv.end_capture_instantiate(self.stream);
                unsafe {
                    let _ = (self.k.set_mqa_splits_override)(0);
                }
                match (body_res, end_res) {
                    (Ok(()), Ok(exec)) => {
                        eprintln!("[aiko-infer] Captured screened MTP update CUDA graph (M={m}, greedy={greedy}, ctx_mode={ctx_mode})");
                        self.mtp_update_graphs.insert(key, exec);
                    }
                    (e1, e2) => {
                        eprintln!(
                            "[aiko-infer] MTP update graph M={m} skipped ({:?}/{:?})",
                            e1.err(),
                            e2.err()
                        );
                    }
                }
            }
            if let Some(exec) = self.mtp_update_graphs.get(&key) {
                return exec.launch(self.stream);
            }
        }

        let row_ends_bytes: Vec<u8> = (0..m)
            .flat_map(|i| ((start_pos + i + 1) as i32).to_le_bytes())
            .collect();
        self.drv
            .htod(self.sc.idx_row_ends.ptr, &row_ends_bytes, self.stream)?;
        unsafe {
            self.enqueue_mtp_body(
                &*mtp,
                ids_ptr,
                pos_ptr,
                self.sc.target_hidden_save.ptr,
                m,
                start_pos,
                true,
            )?;
        }
        self.drv
            .dtod(self.sc.mtp_step_h_in.ptr, last_h, h * 2, self.stream)?;
        unsafe {
            self.k.check(
                "had1bit_sparse_draft_u_eager",
                (self.k.had1bit_sparse_draft)(
                    self.sc.mtp_step_h_in.ptr,
                    out_w,
                    (*scr).w_had1bit.ptr,
                    (*scr).w_had1bit_alpha.ptr,
                    sb + SCR_OFF_IDX_MAP_I64,
                    sb + SCR_OFF_ALLOW_SPARSE_U8,
                    sb + SCR_OFF_TEMP_F32,
                    sb + SCR_OFF_MIN_P_F32,
                    sb + SCR_OFF_SEEDS_I64,
                    sb + SCR_OFF_DRAFT_POS_I64,
                    sb + SCR_OFF_DRAFT_STEP_I64,
                    self.sc.scr_ub.ptr,
                    self.sc.scr_meta.ptr,
                    self.sc.scr_cand_ids.ptr,
                    self.sc.scr_cand_logits.ptr,
                    self.sc.draft_cand_cnt.ptr,
                    self.sc.draft_cand_ids.ptr,
                    self.sc.draft_cand_probs.ptr,
                    sb + SCR_OFF_OUT_DRAFT_TOK_I64,
                    1,
                    vocab,
                    h as i32,
                    MAX_SPEC_K as i32,
                    1,
                    5.5,
                    2.5,
                    self.stream,
                ),
            )?;
            self.k.check(
                "mtp_advance_draft_u_eager",
                (self.k.mtp_advance_draft_slot)(
                    ids_ptr,
                    pos_ptr,
                    self.sc.verify_meta_dev.ptr,
                    sb + SCR_OFF_DRAFT_POS_I64,
                    sb + SCR_OFF_DRAFT_STEP_I64,
                    sb + SCR_OFF_OUT_DRAFT_TOK_I64,
                    0,
                    self.stream,
                ),
            )?;
        }
        Ok(())
    }

    /// Execute ALL `k - 1` remaining MTP draft steps (`s = 1..k`), 44-block target verify
    /// (`M = k + 1`, with side-stream MoE overlap), and exact lossless screened LM head
    /// verification (bit-exact argmax for greedy, Sun et al. Block Verification for non-greedy)
    /// inside ONE single CUDA graph launch + ONE 72-byte D2H readback!
    ///
    /// Returns `num_accepted` (`0..=k`) and fills `out_emitted` with `num_accepted + 1` tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_mtp_draft_and_verify_screened(
        &mut self,
        last_tok: u32,
        target_pos: usize,
        prev_commit_slot: i32,
        k: usize,
        greedy: bool,
        use_block_verif: bool,
        out_emitted: &mut Vec<u32>,
    ) -> Result<usize, String> {
        self.wait_aux_copy()?;
        let Some(ref mtp_ref) = self.w.mtp else {
            return Err("MTP not loaded".to_string());
        };
        let Some(ref scr_ref) = self.w.screened_lm_head else {
            return Err("screened LM head not initialized".to_string());
        };
        let mtp = mtp_ref as *const MtpWeights;
        let scr = scr_ref as *const crate::loader::ScreenedLmHeadWeights;
        let out_w = self
            .w
            .output_weight
            .as_ref()
            .expect("raw output weight")
            .ptr;

        let k = k.clamp(1, MAX_SPEC_K);
        let m = k + 1;
        if target_pos + m > self.kv.max_seq_len {
            return Err(format!("verify overflow target_pos={target_pos} m={m}"));
        }
        let h = self.w.cfg.dim;
        let vocab = self.w.cfg.vocab_size as i32;
        let sb = self.sc.scr_params_dev.ptr;
        let ids_ptr = self.sc.mtp_meta_dev.ptr;
        let pos_ptr = self.sc.mtp_meta_dev.ptr + 24;

        // Disjoint pinned slices:
        //   `0..4`: `verify_meta.ids[0] = last_tok` (preserves `verify_meta.ids[1] = draft_0`!)
        //   `24..96`: `verify_meta` pos/qsl/prev_slot/num_acc/sidx_6/has_init
        //   `96..100`: `mtp_meta.pos[0] = target_pos` (preserves `mtp_meta.ids[0] = draft_0`!)
        //   `144..152`: `cu_num_logits = [0, m]`
        //   `152..200`: `verify_pos_i64[0..6] = target_pos..target_pos+6`
        {
            let b = self.pin_in.as_mut_slice();
            b[0..4].copy_from_slice(&(last_tok as i32).to_le_bytes());
            for i in 0..MAX_VERIFY_M {
                b[24 + i * 4..28 + i * 4].copy_from_slice(&((target_pos + i) as i32).to_le_bytes());
            }
            b[48..52].copy_from_slice(&0i32.to_le_bytes());
            b[52..56].copy_from_slice(&(m as i32).to_le_bytes());
            b[56..60].copy_from_slice(&prev_commit_slot.to_le_bytes());
            b[60..64].copy_from_slice(&(prev_commit_slot + 1).to_le_bytes());
            for s in 0..GDP_SLOTS {
                b[64 + s * 4..68 + s * 4].copy_from_slice(&(s as i32).to_le_bytes());
            }
            b[88] = u8::from(target_pos > 0);
            b[96..100].copy_from_slice(&(target_pos as i32).to_le_bytes());
            b[144..148].copy_from_slice(&0i32.to_le_bytes());
            b[148..152].copy_from_slice(&(m as i32).to_le_bytes());
            for i in 0..MAX_VERIFY_M {
                let off = 152 + i * 8;
                b[off..off + 8].copy_from_slice(&((target_pos + i) as i64).to_le_bytes());
            }
        }
        self.drv.htod(
            self.sc.verify_meta_dev.ptr,
            &self.pin_in.as_slice()[0..4],
            self.stream,
        )?;
        self.drv.htod(
            self.sc.verify_meta_dev.ptr + 24,
            &self.pin_in.as_slice()[24..96],
            self.stream,
        )?;
        self.drv.htod(
            self.sc.mtp_meta_dev.ptr + 24,
            &self.pin_in.as_slice()[96..100],
            self.stream,
        )?;
        self.drv.htod(
            sb + SCR_OFF_CU_LOGITS_I32,
            &self.pin_in.as_slice()[144..200],
            self.stream,
        )?;

        let enqueue_fused = |this: &Self| -> Result<(), String> {
            for s in 1..k {
                unsafe {
                    this.enqueue_mtp_body(
                        &*mtp,
                        ids_ptr,
                        pos_ptr,
                        this.sc.mtp_step_h_in.ptr,
                        1,
                        target_pos + s - 1,
                        true,
                    )?;
                }
                this.drv.dtod(
                    this.sc.mtp_step_h_in.ptr,
                    this.sc.mtp_h_out.ptr,
                    h * 2,
                    this.stream,
                )?;
                unsafe {
                    this.k.check(
                        "had1bit_sparse_draft_s",
                        (this.k.had1bit_sparse_draft)(
                            this.sc.mtp_step_h_in.ptr,
                            out_w,
                            (*scr).w_had1bit.ptr,
                            (*scr).w_had1bit_alpha.ptr,
                            sb + SCR_OFF_IDX_MAP_I64,
                            sb + SCR_OFF_ALLOW_SPARSE_U8,
                            sb + SCR_OFF_TEMP_F32,
                            sb + SCR_OFF_MIN_P_F32,
                            sb + SCR_OFF_SEEDS_I64,
                            sb + SCR_OFF_DRAFT_POS_I64,
                            sb + SCR_OFF_DRAFT_STEP_I64,
                            this.sc.scr_ub.ptr,
                            this.sc.scr_meta.ptr,
                            this.sc.scr_cand_ids.ptr,
                            this.sc.scr_cand_logits.ptr,
                            this.sc.draft_cand_cnt.ptr,
                            this.sc.draft_cand_ids.ptr,
                            this.sc.draft_cand_probs.ptr,
                            sb + SCR_OFF_OUT_DRAFT_TOK_I64,
                            1,
                            vocab,
                            h as i32,
                            MAX_SPEC_K as i32,
                            1,
                            5.5,
                            2.5,
                            this.stream,
                        ),
                    )?;
                    this.k.check(
                        "mtp_advance_draft_s",
                        (this.k.mtp_advance_draft_slot)(
                            ids_ptr,
                            pos_ptr,
                            this.sc.verify_meta_dev.ptr,
                            sb + SCR_OFF_DRAFT_POS_I64,
                            sb + SCR_OFF_DRAFT_STEP_I64,
                            sb + SCR_OFF_OUT_DRAFT_TOK_I64,
                            s as i32,
                            this.stream,
                        ),
                    )?;
                }
            }
            this.enqueue_forward_body(m, target_pos, 2, false, false)?;
            this.drv.dtod(
                this.sc.target_hidden_save.ptr,
                this.sc.norm_x.ptr,
                m * h * 2,
                this.stream,
            )?;
            if greedy {
                unsafe {
                    this.k.check(
                        "screened_lm_head_argmax",
                        (this.k.screened_lm_head_argmax)(
                            this.sc.norm_x.ptr,
                            out_w,
                            (*scr).w_q8.ptr,
                            (*scr).w_scale_g32.ptr,
                            (*scr).w_res_norm_g32.ptr,
                            (*scr).w_q8_norm_g32.ptr,
                            (*scr).w_q6_lo.ptr,
                            (*scr).w_q6_hi.ptr,
                            (*scr).w_scale_g64.ptr,
                            (*scr).w_res_norm_int6.ptr,
                            this.sc.scr_ub.ptr,
                            this.sc.scr_meta.ptr,
                            this.sc.scr_cand_ids.ptr,
                            this.sc.scr_xq8.ptr,
                            this.sc.scr_xs.ptr,
                            this.sc.scr_xrn.ptr,
                            sb + SCR_OFF_OUT_SAMPLED_I64,
                            sb + SCR_OFF_OUT_ARGMAX_VALS_F32,
                            m as i32,
                            vocab,
                            h as i32,
                            this.stream,
                        ),
                    )?;
                }
            } else {
                unsafe {
                    this.k.check(
                        "screened_lm_head_minp_verify",
                        (this.k.screened_lm_head_minp_verify)(
                            this.sc.norm_x.ptr,
                            out_w,
                            (*scr).w_q8.ptr,
                            (*scr).w_scale_g32.ptr,
                            (*scr).w_res_norm_g32.ptr,
                            (*scr).w_q8_norm_g32.ptr,
                            (*scr).w_q6_lo.ptr,
                            (*scr).w_q6_hi.ptr,
                            (*scr).w_scale_g64.ptr,
                            (*scr).w_res_norm_int6.ptr,
                            sb + SCR_OFF_EXP_IDX_I32,
                            sb + SCR_OFF_TEMP_F32,
                            sb + SCR_OFF_MIN_P_F32,
                            sb + SCR_OFF_SEEDS_I64,
                            sb + SCR_OFF_VERIFY_POS_I64,
                            this.sc.verify_meta_dev.ptr,
                            sb + SCR_OFF_CU_LOGITS_I32,
                            sb + SCR_OFF_IDX_MAP_I32,
                            sb + SCR_OFF_PREFILL_LEN_I32,
                            MAX_SPEC_K as i32,
                            this.sc.draft_cand_cnt.ptr,
                            this.sc.draft_cand_ids.ptr,
                            this.sc.draft_cand_probs.ptr,
                            this.sc.scr_q_dense.ptr,
                            i32::from(use_block_verif),
                            this.sc.scr_ub.ptr,
                            this.sc.scr_meta.ptr,
                            this.sc.scr_cand_ids.ptr,
                            this.sc.scr_cand_logits.ptr,
                            this.sc.scr_xq8.ptr,
                            this.sc.scr_xs.ptr,
                            this.sc.scr_xrn.ptr,
                            sb + SCR_OFF_OUT_SAMPLED_I64,
                            sb + SCR_OFF_OUT_NUM_SAMPLED_I32,
                            m as i32,
                            1,
                            vocab,
                            h as i32,
                            this.stream,
                        ),
                    )?;
                }
            }
            Ok(())
        };

        let idx_topk = self.w.cfg.dsa.topk;
        let end_kv = target_pos + m;
        let ctx_mode: u8 = if end_kv <= 320 {
            0
        } else if end_kv <= idx_topk {
            1
        } else if end_kv <= 8192 {
            2
        } else if end_kv <= 32768 {
            3
        } else if end_kv <= 131072 {
            4
        } else {
            5
        };
        let mqa_splits = if ctx_mode >= 2 {
            16
        } else if ctx_mode == 1 {
            8
        } else {
            1
        };
        let crosses_bucket = (target_pos <= idx_topk && end_kv > idx_topk)
            || (target_pos <= 8192 && end_kv > 8192)
            || (target_pos <= 32768 && end_kv > 32768)
            || (target_pos <= 131072 && end_kv > 131072);
        let can_graph = !(self.graph_disabled || crosses_bucket || ctx_mode > 4);
        let mut launched_graph = false;
        if can_graph {
            let key = (k, greedy, use_block_verif, ctx_mode);
            if !self.mtp_draft_verify_graphs.contains_key(&key)
                && self.drv.begin_capture(self.stream).is_ok()
            {
                unsafe {
                    let _ = (self.k.set_mqa_splits_override)(mqa_splits);
                }
                let body_res = enqueue_fused(self);
                unsafe {
                    let _ = (self.k.set_mqa_splits_override)(0);
                }
                let end_res = self.drv.end_capture_instantiate(self.stream);
                match (body_res, end_res) {
                    (Ok(()), Ok(exec)) => {
                        eprintln!("[aiko-infer] Captured FUSED MTP draft+verify CUDA graph (k={k}, M={m}, greedy={greedy}, block_verif={use_block_verif}, ctx_mode={ctx_mode})");
                        self.mtp_draft_verify_graphs.insert(key, exec);
                    }
                    (e1, e2) => {
                        eprintln!(
                            "[aiko-infer] Fused draft+verify graph k={k} skipped ({:?}/{:?})",
                            e1.err(),
                            e2.err()
                        );
                    }
                }
            }
            if let Some(exec) = self.mtp_draft_verify_graphs.get(&key) {
                exec.launch(self.stream)?;
                launched_graph = true;
            }
        }
        if !launched_graph {
            let row_ends_bytes: Vec<u8> = (0..m)
                .flat_map(|i| ((target_pos + i + 1) as i32).to_le_bytes())
                .collect();
            self.drv
                .htod(self.sc.idx_row_ends.ptr, &row_ends_bytes, self.stream)?;
            unsafe {
                let _ = (self.k.set_mqa_splits_override)(mqa_splits);
            }
            let r = enqueue_fused(self);
            unsafe {
                let _ = (self.k.set_mqa_splits_override)(0);
            }
            r?;
        }

        // Single compact D2H readback (72 B total!) + ParkMode::Spin wait.
        self.drv.dtoh(
            &mut self.pin_out.as_mut_slice()[0..52],
            sb + SCR_OFF_OUT_SAMPLED_I64,
            self.stream,
        )?;
        if greedy {
            self.drv.dtoh(
                &mut self.pin_out.as_mut_slice()[52..72],
                self.sc.verify_meta_dev.ptr + 4,
                self.stream,
            )?;
        }
        self.done_waiter.record_and_wait(self.stream, SPIN_LIMIT_US)?;

        let ob = self.pin_out.as_slice();
        out_emitted.clear();
        if greedy {
            let mut acc = 0usize;
            for i in 0..k {
                let target_tok =
                    i64::from_le_bytes(ob[i * 8..i * 8 + 8].try_into().unwrap()) as u32;
                let draft_tok =
                    i32::from_le_bytes(ob[52 + i * 4..56 + i * 4].try_into().unwrap()) as u32;
                out_emitted.push(target_tok);
                if target_tok == draft_tok {
                    acc += 1;
                } else {
                    return Ok(acc);
                }
            }
            let bonus = i64::from_le_bytes(ob[k * 8..k * 8 + 8].try_into().unwrap()) as u32;
            out_emitted.push(bonus);
            Ok(acc)
        } else {
            let ns = (i32::from_le_bytes(ob[48..52].try_into().unwrap()) as usize).clamp(1, m);
            for i in 0..ns {
                let tok = i64::from_le_bytes(ob[i * 8..i * 8 + 8].try_into().unwrap()) as u32;
                out_emitted.push(tok);
            }
            Ok(ns - 1)
        }
    }

    pub fn forward_prefill_for_mtp(
        &mut self,
        tokens: &[u32],
        inv_temp: f32,
        min_p_logit_cutoff: f32,
    ) -> Result<Option<AikoSampleFilterOut>, String> {
        self.forward_prefill_for_mtp_cached(
            tokens,
            0,
            false,
            None,
            None,
            None,
            inv_temp,
            min_p_logit_cutoff,
        )
        .map(|(f, _)| f)
    }

    /// Prefill `tokens[start_pos..]` for solo BS=1 MTP mode, optionally restoring a prefix
    /// snapshot (`has_init_first = true`) and staging GDP + `last_hidden_bf16` on GPU at
    /// `save_boundary` into `stage_gdp_slot` (ZERO host sync before `lm_head` + token 0!).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn forward_prefill_for_mtp_cached(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        has_init_first: bool,
        save_boundary: Option<usize>,
        stage_gdp_slot: Option<i32>,
        cached_last_h: Option<&[u8]>,
        inv_temp: f32,
        min_p_logit_cutoff: f32,
    ) -> Result<(Option<AikoSampleFilterOut>, Option<usize>), String> {
        let m = tokens.len();
        if m == 0 || m > self.kv.max_seq_len || start_pos >= m {
            return Err(format!(
                "invalid prefill length {m} start_pos={start_pos} (max_seq_len={})",
                self.kv.max_seq_len
            ));
        }
        let h = self.w.cfg.dim;
        let vocab = self.w.cfg.vocab_size as i32;
        let chunk_cap = self.sc.max_t;
        let suffix_len = m - start_pos;
        let save_with_cached_h = cached_last_h.is_some() && suffix_len < chunk_cap;
        if save_with_cached_h {
            let lh = cached_last_h.unwrap();
            self.drv
                .htod(self.sc.target_hidden_save.ptr, lh, self.stream)?;
        }
        let tail_start = m.saturating_sub(chunk_cap).max(start_pos);
        let mut hidden_cursor = if save_with_cached_h { 1usize } else { 0usize };
        let mut staged_save_tokens: Option<usize> = None;
        let mut offset = start_pos;
        let mut last_c_len = 1usize;
        let sidx_bytes: [u8; 4] = 0i32.to_le_bytes();

        while offset < m {
            let mut c_len = (m - offset).min(chunk_cap);
            let can_inline_snap = self.k.gdp_conv1d_state_write_snap.is_some()
                && self.k.gdp_prefill_scan_snap.is_some();
            // Prefer inline GDP snapshot so prefix saving NEVER splits a tiny tail chunk!
            let mut do_save = false;
            let mut inline_snap: Option<(i32, i32)> = None;
            let mut inline_sb: Option<usize> = None;
            if let (Some(sb), Some(st_slot)) = (save_boundary, stage_gdp_slot) {
                if sb > offset && sb < offset + c_len {
                    if can_inline_snap && st_slot != 0 {
                        inline_snap = Some(((sb - offset) as i32, st_slot));
                        inline_sb = Some(sb);
                    } else {
                        c_len = sb - offset;
                        do_save = true;
                    }
                } else if sb == offset + c_len {
                    do_save = true;
                }
            }
            let is_last = offset + c_len == m;
            let chunk_toks = &tokens[offset..offset + c_len];
            self.pf_ids.clear();
            self.pf_pos.clear();
            self.pf_row_ends.clear();
            for (i, &t) in chunk_toks.iter().enumerate() {
                self.pf_ids.push(t as i32);
                self.pf_pos.push((offset + i) as i32);
                self.pf_row_ends.push((offset + i + 1) as i32);
            }
            let qsl_bytes: [u8; 8] = unsafe { std::mem::transmute([0i32, c_len as i32]) };
            let has_init: [u8; 1] = [u8::from(offset > start_pos || has_init_first)];
            self.upload_pf_solo_meta_pinned(&qsl_bytes, &sidx_bytes, &has_init)?;
            self.begin_capture_step(chunk_toks);
            let res = self.enqueue_forward_body_ex(c_len, offset, 0, false, false, inline_snap);
            self.end_capture_step();
            res?;
            last_c_len = c_len;
            let copy_tail = !save_with_cached_h && (offset + c_len > tail_start);
            let (t_dst, t_src, t_len) = if copy_tail {
                let cf = tail_start.max(offset);
                (cf - tail_start, cf - offset, (offset + c_len) - cf)
            } else {
                (0, 0, 0)
            };
            if is_last && (save_with_cached_h || copy_tail || do_save || inline_sb.is_some()) {
                // Fork `target_hidden_save` + staged GDP snapshot onto `aux_copy_stream`
                // so they overlap 100% with `sample_filter_f32` + token-0 readback!
                self.aux_copy_ev.record(self.stream)?;
                self.drv
                    .stream_wait_event(self.aux_copy_stream, &self.aux_copy_ev)?;
                if save_with_cached_h {
                    self.drv.dtod(
                        self.sc.target_hidden_save.ptr + (hidden_cursor * h * 2) as u64,
                        self.sc.norm_x.ptr,
                        c_len * h * 2,
                        self.aux_copy_stream,
                    )?;
                    hidden_cursor += c_len;
                } else if copy_tail {
                    self.drv.dtod(
                        self.sc.target_hidden_save.ptr + (t_dst * h * 2) as u64,
                        self.sc.norm_x.ptr + (t_src * h * 2) as u64,
                        t_len * h * 2,
                        self.aux_copy_stream,
                    )?;
                }
                if let Some(sb) = inline_sb {
                    let row_ptr = self.sc.norm_x.ptr + ((sb - offset - 1) as u64) * (h as u64) * 2;
                    self.drv.dtod(self.sc.last_h_stage.ptr, row_ptr, h * 2, self.aux_copy_stream)?;
                    staged_save_tokens = Some(sb);
                } else if do_save {
                    if let Some(st_slot) = stage_gdp_slot {
                        let last_row_ptr = self.sc.norm_x.ptr + ((c_len - 1) as u64) * (h as u64) * 2;
                        self.drv.dtod(
                            self.sc.last_h_stage.ptr,
                            last_row_ptr,
                            h * 2,
                            self.aux_copy_stream,
                        )?;
                        self.copy_gdp_slot_dtod_on_stream(0, st_slot, self.aux_copy_stream)?;
                        staged_save_tokens = Some(offset + c_len);
                    }
                }
                self.aux_copy_pending = true;
            } else {
                if save_with_cached_h {
                    self.drv.dtod(
                        self.sc.target_hidden_save.ptr + (hidden_cursor * h * 2) as u64,
                        self.sc.norm_x.ptr,
                        c_len * h * 2,
                        self.stream,
                    )?;
                    hidden_cursor += c_len;
                } else if copy_tail {
                    self.drv.dtod(
                        self.sc.target_hidden_save.ptr + (t_dst * h * 2) as u64,
                        self.sc.norm_x.ptr + (t_src * h * 2) as u64,
                        t_len * h * 2,
                        self.stream,
                    )?;
                }
                if let Some(sb) = inline_sb {
                    let row_ptr = self.sc.norm_x.ptr + ((sb - offset - 1) as u64) * (h as u64) * 2;
                    self.drv.dtod(self.sc.last_h_stage.ptr, row_ptr, h * 2, self.stream)?;
                    staged_save_tokens = Some(sb);
                } else if do_save {
                    if let Some(st_slot) = stage_gdp_slot {
                        let last_row_ptr = self.sc.norm_x.ptr + ((c_len - 1) as u64) * (h as u64) * 2;
                        self.drv
                            .dtod(self.sc.last_h_stage.ptr, last_row_ptr, h * 2, self.stream)?;
                        self.copy_gdp_slot_dtod(0, st_slot)?;
                        staged_save_tokens = Some(offset + c_len);
                    }
                }
            }
            offset += c_len;
        }
        let _ = vocab;
        let last_h_ptr = self.sc.norm_x.ptr + ((last_c_len - 1) as u64) * (h as u64) * 2;
        let filt = self.lm_head_and_filter_1(last_h_ptr, inv_temp, min_p_logit_cutoff)?;
        Ok((filt, staged_save_tokens))
    }

    /// Run chunked prefill computing exact teacher-forced `prompt_logprobs` for every prompt
    /// position `i in 1..tokens.len()` (index 0 is omitted / returned as `None` by caller).
    /// Also runs LM head on the final token `tokens.len() - 1` so `read_full_logits` works
    /// immediately if `max_tokens > 0`. Uses ZERO extra permanent VRAM (reuses `lm_logits_f32`).
    pub fn forward_prefill_with_prompt_logprobs(
        &mut self,
        tokens: &[u32],
        top_k: usize,
    ) -> Result<Vec<Option<PromptLogprobRow>>, String> {
        let m = tokens.len();
        if m == 0 || m > self.kv.max_seq_len {
            return Err(format!(
                "invalid prompt_logprobs length {m} (max_seq_len={})",
                self.kv.max_seq_len
            ));
        }
        let h = self.w.cfg.dim;
        let vocab = self.w.cfg.vocab_size as i32;
        let k_clamped = top_k.min(20);
        let chunk_cap = self.sc.max_t;

        let mut rows_out: Vec<Option<PromptLogprobRow>> = Vec::with_capacity(m);
        rows_out.push(None); // Position 0 has no preceding token.

        let tile_max = MAX_BATCH_M;
        let d_t_lp = self.drv.alloc(tile_max * 4)?;
        let d_t_rk = self.drv.alloc(tile_max * 4)?;
        let d_t_ids = self.drv.alloc(tile_max * 4)?;
        let d_top_ids = self.drv.alloc(tile_max * k_clamped.max(1) * 4)?;
        let d_top_lps = self.drv.alloc(tile_max * k_clamped.max(1) * 4)?;

        let mut h_t_lp = vec![0f32; tile_max];
        let mut h_t_rk = vec![0i32; tile_max];
        let mut h_top_ids = vec![0i32; tile_max * k_clamped.max(1)];
        let mut h_top_lps = vec![0f32; tile_max * k_clamped.max(1)];
        let mut t_ids_buf = vec![0i32; tile_max];

        let mut offset = 0usize;
        while offset < m {
            let c_len = (m - offset).min(chunk_cap);
            let is_last_chunk = offset + c_len == m;
            let chunk_toks = &tokens[offset..offset + c_len];
            let mut ids_bytes = Vec::with_capacity(c_len * 4);
            let mut pos_bytes = Vec::with_capacity(c_len * 4);
            let mut row_ends_bytes = Vec::with_capacity(c_len * 4);
            for (i, &t) in chunk_toks.iter().enumerate() {
                ids_bytes.extend_from_slice(&(t as i32).to_le_bytes());
                pos_bytes.extend_from_slice(&((offset + i) as i32).to_le_bytes());
                row_ends_bytes.extend_from_slice(&((offset + i + 1) as i32).to_le_bytes());
            }
            let qsl_bytes: [u8; 8] = unsafe { std::mem::transmute([0i32, c_len as i32]) };
            let sidx_bytes: [u8; 4] = 0i32.to_le_bytes();
            let has_init: [u8; 1] = [u8::from(offset > 0)];
            self.drv
                .htod(self.sc.ids_i32.ptr, &ids_bytes, self.stream)?;
            self.drv
                .htod(self.sc.pos_i32.ptr, &pos_bytes, self.stream)?;
            self.drv
                .htod(self.sc.idx_row_ends.ptr, &row_ends_bytes, self.stream)?;
            self.drv
                .htod(self.sc.qsl_i32.ptr, &qsl_bytes, self.stream)?;
            self.drv
                .htod(self.sc.state_idx_i32.ptr, &sidx_bytes, self.stream)?;
            self.drv
                .htod(self.sc.has_init_u8.ptr, &has_init, self.stream)?;
            // `run_lm_head = false` keeps `self.sc.norm_x` holding ALL `c_len` final-normed rows!
            self.begin_capture_step(chunk_toks);
            let res = self.enqueue_forward_body(c_len, offset, 0, false, false);
            self.end_capture_step();
            res?;

            // Predict `tokens[offset + r + 1]` from row `r` for all `offset + r + 1 < m`.
            let valid_rows = if is_last_chunk {
                c_len.saturating_sub(1)
            } else {
                c_len
            };
            let mut r0 = 0usize;
            while r0 < valid_rows {
                let rn = (valid_rows - r0).min(tile_max);
                for j in 0..rn {
                    t_ids_buf[j] = tokens[offset + r0 + j + 1] as i32;
                }
                let h_ptr = self.sc.norm_x.ptr + ((r0 * h * 2) as u64);
                self.lm_head_batched(h_ptr, rn as i32, vocab, h as i32)?;
                self.drv
                    .htod(d_t_ids.ptr, as_bytes(&t_ids_buf[..rn]), self.stream)?;
                self.k.check("prompt_logprobs_topk_f32", unsafe {
                    (self.k.prompt_logprobs_topk_f32)(
                        d_t_lp.ptr,
                        d_t_rk.ptr,
                        d_top_ids.ptr,
                        d_top_lps.ptr,
                        self.sc.lm_logits_f32.ptr,
                        d_t_ids.ptr,
                        rn as i32,
                        vocab,
                        k_clamped as i32,
                        self.stream,
                    )
                })?;
                self.drv.dtoh(
                    unsafe {
                        std::slice::from_raw_parts_mut(h_t_lp.as_mut_ptr().cast::<u8>(), rn * 4)
                    },
                    d_t_lp.ptr,
                    self.stream,
                )?;
                self.drv.dtoh(
                    unsafe {
                        std::slice::from_raw_parts_mut(h_t_rk.as_mut_ptr().cast::<u8>(), rn * 4)
                    },
                    d_t_rk.ptr,
                    self.stream,
                )?;
                if k_clamped > 0 {
                    self.drv.dtoh(
                        unsafe {
                            std::slice::from_raw_parts_mut(
                                h_top_ids.as_mut_ptr().cast::<u8>(),
                                rn * k_clamped * 4,
                            )
                        },
                        d_top_ids.ptr,
                        self.stream,
                    )?;
                    self.drv.dtoh(
                        unsafe {
                            std::slice::from_raw_parts_mut(
                                h_top_lps.as_mut_ptr().cast::<u8>(),
                                rn * k_clamped * 4,
                            )
                        },
                        d_top_lps.ptr,
                        self.stream,
                    )?;
                }
                self.drv.sync_stream(self.stream)?;
                for j in 0..rn {
                    let mut top = Vec::with_capacity(k_clamped);
                    for c in 0..k_clamped {
                        let id = h_top_ids[j * k_clamped + c];
                        if id >= 0 {
                            top.push((id as u32, h_top_lps[j * k_clamped + c]));
                        }
                    }
                    rows_out.push(Some(PromptLogprobRow {
                        target_logprob: h_t_lp[j],
                        target_rank: h_t_rk[j].max(1) as usize,
                        top_k: top,
                    }));
                }
                r0 += rn;
            }
            if is_last_chunk {
                // Leave last token logits in `lm_logits_f32[0..vocab]` for optional generation!
                let last_h_ptr = self.sc.norm_x.ptr + (((c_len - 1) * h * 2) as u64);
                self.lm_head(last_h_ptr, vocab, h as i32)?;
            }
            offset += c_len;
        }
        Ok(rows_out)
    }

    pub fn forward_mtp_prefill(
        &mut self,
        prompt_tokens: &[u32],
        first_sampled_tok: u32,
        inv_temp: f32,
        min_p_logit_cutoff: f32,
    ) -> Result<Option<AikoSampleFilterOut>, String> {
        self.wait_aux_copy()?;
        let Some(ref mtp_ref) = self.w.mtp else {
            return Ok(None);
        };
        let mtp = mtp_ref as *const MtpWeights;
        let total = prompt_tokens.len();
        let c_len = total.min(self.sc.max_t);
        let c_start = total - c_len;
        let mut shifted_ids = Vec::with_capacity(c_len);
        shifted_ids.extend_from_slice(&prompt_tokens[c_start + 1..]);
        shifted_ids.push(first_sampled_tok);

        let ids_bytes: Vec<u8> = shifted_ids
            .iter()
            .flat_map(|&t| (t as i32).to_le_bytes())
            .collect();
        let pos_bytes: Vec<u8> = (0..c_len)
            .flat_map(|i| ((c_start + i) as i32).to_le_bytes())
            .collect();
        let row_ends_bytes: Vec<u8> = (0..c_len)
            .flat_map(|i| ((c_start + i + 1) as i32).to_le_bytes())
            .collect();
        self.drv
            .htod(self.sc.ids_i32.ptr, &ids_bytes, self.stream)?;
        self.drv
            .htod(self.sc.pos_i32.ptr, &pos_bytes, self.stream)?;
        self.drv
            .htod(self.sc.idx_row_ends.ptr, &row_ends_bytes, self.stream)?;

        unsafe {
            self.enqueue_mtp_body(
                &*mtp,
                self.sc.ids_i32.ptr,
                self.sc.pos_i32.ptr,
                self.sc.target_hidden_save.ptr,
                c_len,
                c_start,
                false,
            )?;
        }
        let h = self.w.cfg.dim;
        let last_h = self.sc.mtp_h_out.ptr + ((c_len - 1) as u64) * (h as u64) * 2;
        self.drv
            .dtod(self.sc.mtp_step_h_in.ptr, last_h, h * 2, self.stream)?;
        self.lm_head(last_h, self.w.cfg.vocab_size as i32, h as i32)?;
        self.k.check("mtp_prefill_filter", unsafe {
            (self.k.sample_filter_f32)(
                self.sc.filter_out_dev.ptr,
                self.sc.filter_ws_max.ptr,
                self.sc.filter_ws_idx.ptr,
                self.sc.lm_logits_f32.ptr,
                self.w.cfg.vocab_size as i32,
                inv_temp,
                min_p_logit_cutoff,
                self.stream,
            )
        })?;
        Ok(self.read_filtered_batch(1)?.into_iter().next().flatten())
    }

    pub fn forward_target_verify(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        prev_commit_slot: i32,
        inv_temp: f32,
        min_p_logit_cutoff: f32,
    ) -> Result<Vec<Option<AikoSampleFilterOut>>, String> {
        let m = tokens.len();
        if m == 0 || m > MAX_VERIFY_M || start_pos + m > self.kv.max_seq_len {
            return Err(format!(
                "invalid verify range start={start_pos} m={m} (max_verify={MAX_VERIFY_M})"
            ));
        }
        let b = self.pin_in.as_mut_slice();
        b[..96].fill(0);
        for (i, &t) in tokens.iter().enumerate() {
            b[i * 4..i * 4 + 4].copy_from_slice(&(t as i32).to_le_bytes());
            b[24 + i * 4..24 + i * 4 + 4].copy_from_slice(&((start_pos + i) as i32).to_le_bytes());
        }
        b[48..52].copy_from_slice(&0i32.to_le_bytes());
        b[52..56].copy_from_slice(&(m as i32).to_le_bytes());
        b[56..60].copy_from_slice(&prev_commit_slot.to_le_bytes());
        b[60..64].copy_from_slice(&(prev_commit_slot + 1).to_le_bytes());
        for s in 0..GDP_SLOTS {
            b[64 + s * 4..64 + s * 4 + 4].copy_from_slice(&(s as i32).to_le_bytes());
        }
        b[88] = u8::from(start_pos > 0);
        self.drv.htod(
            self.sc.verify_meta_dev.ptr,
            &self.pin_in.as_slice()[..96],
            self.stream,
        )?;

        let vocab = self.w.cfg.vocab_size as i32;
        let h = self.w.cfg.dim;
        let can_graph = (start_pos + m) <= self.w.cfg.dsa.topk && !self.graph_disabled;

        if can_graph {
            let slot = m - 1;
            let key = (inv_temp.to_bits(), min_p_logit_cutoff.to_bits());
            let need_capture = self.verify_graphs[slot]
                .as_ref()
                .is_none_or(|g| g.inv_temp_bits != key.0 || g.cutoff_bits != key.1);
            if need_capture {
                self.verify_graphs[slot] = None;
                if self.drv.begin_capture(self.stream).is_ok() {
                    let body_res = self
                        .enqueue_forward_body(m, start_pos, 2, true, true)
                        .and_then(|()| {
                            self.drv.dtod(
                                self.sc.target_hidden_save.ptr,
                                self.sc.norm_x.ptr,
                                m * h * 2,
                                self.stream,
                            )
                        })
                        .and_then(|()| {
                            self.k.check("sample_filter_f32_batched", unsafe {
                                (self.k.sample_filter_f32_batched)(
                                    self.sc.filter_out_dev.ptr,
                                    self.sc.filter_ws_max.ptr,
                                    self.sc.filter_ws_idx.ptr,
                                    self.sc.lm_logits_f32.ptr,
                                    m as i32,
                                    vocab,
                                    inv_temp,
                                    min_p_logit_cutoff,
                                    self.stream,
                                )
                            })
                        });
                    let end_res = self.drv.end_capture_instantiate(self.stream);
                    match (body_res, end_res) {
                        (Ok(()), Ok(exec)) => {
                            eprintln!("[aiko-infer] Captured target verify CUDA graph (M={m})");
                            self.verify_graphs[slot] = Some(DecodeGraphCache {
                                exec,
                                inv_temp_bits: key.0,
                                cutoff_bits: key.1,
                            });
                        }
                        (e1, e2) => {
                            eprintln!(
                                "[aiko-infer] verify graph M={m} skipped ({:?}/{:?})",
                                e1.err(),
                                e2.err()
                            );
                        }
                    }
                }
            }
            if let Some(ref g) = self.verify_graphs[slot] {
                g.exec.launch(self.stream)?;
                return self.read_filtered_batch(m);
            }
        }

        let row_ends_bytes: Vec<u8> = (0..m)
            .flat_map(|i| ((start_pos + i + 1) as i32).to_le_bytes())
            .collect();
        self.drv
            .htod(self.sc.idx_row_ends.ptr, &row_ends_bytes, self.stream)?;
        self.enqueue_forward_body(m, start_pos, 2, true, true)?;
        self.drv.dtod(
            self.sc.target_hidden_save.ptr,
            self.sc.norm_x.ptr,
            m * h * 2,
            self.stream,
        )?;
        self.k.check("sample_filter_f32_batched", unsafe {
            (self.k.sample_filter_f32_batched)(
                self.sc.filter_out_dev.ptr,
                self.sc.filter_ws_max.ptr,
                self.sc.filter_ws_idx.ptr,
                self.sc.lm_logits_f32.ptr,
                m as i32,
                vocab,
                inv_temp,
                min_p_logit_cutoff,
                self.stream,
            )
        })?;
        self.read_filtered_batch(m)
    }

    pub fn forward_mtp_step(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        use_target_hidden: bool,
        inv_temp: f32,
        min_p_logit_cutoff: f32,
    ) -> Result<Option<AikoSampleFilterOut>, String> {
        self.wait_aux_copy()?;
        let Some(ref mtp_ref) = self.w.mtp else {
            return Ok(None);
        };
        let mtp = mtp_ref as *const MtpWeights;
        let m = tokens.len();
        if m == 0 || m > MAX_VERIFY_M || start_pos + m > self.kv.max_seq_len {
            return Err(format!("invalid mtp step start={start_pos} m={m}"));
        }
        let b = self.pin_in.as_mut_slice();
        for (i, &t) in tokens.iter().enumerate() {
            b[i * 4..i * 4 + 4].copy_from_slice(&(t as i32).to_le_bytes());
            b[24 + i * 4..24 + i * 4 + 4].copy_from_slice(&((start_pos + i) as i32).to_le_bytes());
        }
        self.drv.htod(
            self.sc.mtp_meta_dev.ptr,
            &self.pin_in.as_slice()[..48],
            self.stream,
        )?;
        let ids_ptr = self.sc.mtp_meta_dev.ptr;
        let pos_ptr = self.sc.mtp_meta_dev.ptr + 24;
        let hidden_ptr = if use_target_hidden {
            self.sc.target_hidden_save.ptr
        } else {
            self.sc.mtp_step_h_in.ptr
        };
        let h = self.w.cfg.dim;
        let vocab = self.w.cfg.vocab_size as i32;
        let last_h = self.sc.mtp_h_out.ptr + ((m - 1) as u64) * (h as u64) * 2;

        let can_graph = (start_pos + m) <= self.w.cfg.dsa.topk && !self.graph_disabled;
        let use_graph_slot = if use_target_hidden {
            if m >= 2 {
                Some(m - 1)
            } else {
                None
            }
        } else if m == 1 {
            Some(0)
        } else {
            None
        };

        if can_graph {
            if let Some(slot) = use_graph_slot {
                let key = (inv_temp.to_bits(), min_p_logit_cutoff.to_bits());
                let need_capture = self.mtp_graphs[slot]
                    .as_ref()
                    .is_none_or(|g| g.inv_temp_bits != key.0 || g.cutoff_bits != key.1);
                if need_capture {
                    self.mtp_graphs[slot] = None;
                    if self.drv.begin_capture(self.stream).is_ok() {
                        let body_res = unsafe {
                            self.enqueue_mtp_body(
                                &*mtp, ids_ptr, pos_ptr, hidden_ptr, m, start_pos, true,
                            )
                        }
                        .and_then(|()| {
                            self.drv
                                .dtod(self.sc.mtp_step_h_in.ptr, last_h, h * 2, self.stream)
                        })
                        .and_then(|()| self.lm_head(last_h, vocab, h as i32))
                        .and_then(|()| {
                            self.k.check("mtp_filter", unsafe {
                                (self.k.sample_filter_f32)(
                                    self.sc.filter_out_dev.ptr,
                                    self.sc.filter_ws_max.ptr,
                                    self.sc.filter_ws_idx.ptr,
                                    self.sc.lm_logits_f32.ptr,
                                    vocab,
                                    inv_temp,
                                    min_p_logit_cutoff,
                                    self.stream,
                                )
                            })
                        });
                        let end_res = self.drv.end_capture_instantiate(self.stream);
                        if let (Ok(()), Ok(exec)) = (body_res, end_res) {
                            eprintln!("[aiko-infer] Captured MTP draft CUDA graph (M={m}, target_h={use_target_hidden})");
                            self.mtp_graphs[slot] = Some(DecodeGraphCache {
                                exec,
                                inv_temp_bits: key.0,
                                cutoff_bits: key.1,
                            });
                        }
                    }
                }
                if let Some(ref g) = self.mtp_graphs[slot] {
                    g.exec.launch(self.stream)?;
                    return Ok(self.read_filtered_batch(1)?.into_iter().next().flatten());
                }
            }
        }

        let row_ends_bytes: Vec<u8> = (0..m)
            .flat_map(|i| ((start_pos + i + 1) as i32).to_le_bytes())
            .collect();
        self.drv
            .htod(self.sc.idx_row_ends.ptr, &row_ends_bytes, self.stream)?;
        unsafe {
            self.enqueue_mtp_body(&*mtp, ids_ptr, pos_ptr, hidden_ptr, m, start_pos, true)?;
        }
        self.drv
            .dtod(self.sc.mtp_step_h_in.ptr, last_h, h * 2, self.stream)?;
        self.lm_head(last_h, vocab, h as i32)?;
        self.k.check("mtp_filter", unsafe {
            (self.k.sample_filter_f32)(
                self.sc.filter_out_dev.ptr,
                self.sc.filter_ws_max.ptr,
                self.sc.filter_ws_idx.ptr,
                self.sc.lm_logits_f32.ptr,
                vocab,
                inv_temp,
                min_p_logit_cutoff,
                self.stream,
            )
        })?;
        Ok(self.read_filtered_batch(1)?.into_iter().next().flatten())
    }

    fn upload_decode_meta(&mut self, token_id: u32, pos: usize) -> Result<(), String> {
        let b = self.pin_in.as_mut_slice();
        b[0..4].copy_from_slice(&(token_id as i32).to_le_bytes());
        b[4..8].copy_from_slice(&(pos as i32).to_le_bytes());
        b[8..12].copy_from_slice(&0i32.to_le_bytes());
        b[12..16].copy_from_slice(&1i32.to_le_bytes());
        b[16..20].copy_from_slice(&0i32.to_le_bytes());
        b[20] = u8::from(pos > 0);
        b[21] = 0;
        b[22] = 0;
        b[23] = 0;
        let p = self.pin_in.as_slice();
        self.drv
            .htod(self.sc.decode_meta_dev.ptr, &p[0..24], self.stream)
    }

    /// Run prefill (with automatic chunking up to `max_seq_len`) or CUDA-graphed decode,
    /// returning the compact GPU-filtered candidates (`Ok(None)` if overflow occurred).
    pub fn forward_filtered(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        inv_temp: f32,
        min_p_logit_cutoff: f32,
    ) -> Result<Option<AikoSampleFilterOut>, String> {
        let m = tokens.len();
        if m == 0 || start_pos + m > self.kv.max_seq_len {
            return Err(format!(
                "invalid forward range start={start_pos} len={m} (max_seq_len={})",
                self.kv.max_seq_len
            ));
        }
        let vocab = self.w.cfg.vocab_size as i32;
        let is_causal_decode = m == 1 && (start_pos + 1) <= self.w.cfg.dsa.topk;

        if is_causal_decode {
            self.launch_or_capture_solo_decode_body_1(tokens[0], start_pos)?;
            let h = self.w.cfg.dim as i32;
            self.lm_head(self.sc.norm_x.ptr, vocab, h)?;
            self.k.check("sample_filter_f32", unsafe {
                (self.k.sample_filter_f32)(
                    self.sc.filter_out_dev.ptr,
                    self.sc.filter_ws_max.ptr,
                    self.sc.filter_ws_idx.ptr,
                    self.sc.lm_logits_f32.ptr,
                    vocab,
                    inv_temp,
                    min_p_logit_cutoff,
                    self.stream,
                )
            })?;
        } else {
            let chunk_cap = self.sc.max_t;
            let mut offset = 0usize;
            let sidx_bytes: [u8; 4] = 0i32.to_le_bytes();
            while offset < m {
                let c_len = (m - offset).min(chunk_cap);
                let c_start = start_pos + offset;
                let is_last = offset + c_len == m;
                let chunk_toks = &tokens[offset..offset + c_len];
                self.pf_ids.clear();
                self.pf_pos.clear();
                self.pf_row_ends.clear();
                for (i, &t) in chunk_toks.iter().enumerate() {
                    self.pf_ids.push(t as i32);
                    self.pf_pos.push((c_start + i) as i32);
                    self.pf_row_ends.push((c_start + i + 1) as i32);
                }
                let qsl_bytes: [u8; 8] = unsafe { std::mem::transmute([0i32, c_len as i32]) };
                let has_init: [u8; 1] = [u8::from(c_start > 0)];
                self.upload_pf_solo_meta_pinned(&qsl_bytes, &sidx_bytes, &has_init)?;
                self.begin_capture_step(chunk_toks);
                let res = self.enqueue_forward_body(c_len, c_start, 0, is_last, false);
                self.end_capture_step();
                res?;
                offset += c_len;
            }
            self.k.check("sample_filter_f32", unsafe {
                (self.k.sample_filter_f32)(
                    self.sc.filter_out_dev.ptr,
                    self.sc.filter_ws_max.ptr,
                    self.sc.filter_ws_idx.ptr,
                    self.sc.lm_logits_f32.ptr,
                    vocab,
                    inv_temp,
                    min_p_logit_cutoff,
                    self.stream,
                )
            })?;
        }

        // Compact 2,064 B D2H into pinned host buffer + ParkMode::Spin event wait!
        Ok(self.read_filtered_batch(1)?.into_iter().next().flatten())
    }

    fn launch_or_capture_solo_decode_body_1(&mut self, tok: u32, start_pos: usize) -> Result<(), String> {
        self.upload_decode_meta(tok, start_pos)?;
        let need_capture = !self.graph_disabled && self.decode_graph.is_none();
        if need_capture {
            match self.drv.begin_capture(self.stream) {
                Ok(()) => {
                    let body_res = self.enqueue_forward_body(1, start_pos, 1, false, false);
                    let end_res = self.drv.end_capture_instantiate(self.stream);
                    match (body_res, end_res) {
                        (Ok(()), Ok(exec)) => {
                            eprintln!(
                                "[aiko-infer] Captured 44-block M=1 body decode CUDA graph (temp-independent)"
                            );
                            self.decode_graph = Some(DecodeGraphCache {
                                exec,
                                inv_temp_bits: 0,
                                cutoff_bits: 0,
                            });
                        }
                        (e1, e2) => {
                            eprintln!(
                                "[aiko-infer] CUDA graph capture skipped ({:?} / {:?}); using eager fast path",
                                e1.err(),
                                e2.err()
                            );
                            self.graph_disabled = true;
                        }
                    }
                }
                Err(e) => {
                    eprintln!(
                        "[aiko-infer] cuStreamBeginCapture failed ({e}); using eager fast path"
                    );
                    self.graph_disabled = true;
                }
            }
        }
        if let Some(ref g) = self.decode_graph {
            g.exec.launch(self.stream)
        } else {
            self.enqueue_forward_body(1, start_pos, 1, false, false)
        }
    }

    /// 100% lossless M=1 solo decode using the pre-captured 44-block body CUDA graph + INT6-g64
    /// screened LM head (`630 MB` vs `1,610 MB` full BF16 LM head).
    pub fn forward_decode_1_screened(
        &mut self,
        tok: u32,
        start_pos: usize,
        inv_temp: f32,
        min_p_logit_cutoff: f32,
    ) -> Result<Option<AikoSampleFilterOut>, String> {
        if start_pos + 1 > self.kv.max_seq_len {
            return Err(format!(
                "invalid forward_decode_1_screened start={start_pos} (max_seq_len={})",
                self.kv.max_seq_len
            ));
        }
        if (start_pos + 1) <= self.w.cfg.dsa.topk {
            self.launch_or_capture_solo_decode_body_1(tok, start_pos)?;
        } else {
            self.pf_ids.clear();
            self.pf_pos.clear();
            self.pf_row_ends.clear();
            self.pf_ids.push(tok as i32);
            self.pf_pos.push(start_pos as i32);
            self.pf_row_ends.push((start_pos + 1) as i32);
            let qsl_bytes: [u8; 8] = unsafe { std::mem::transmute([0i32, 1i32]) };
            let sidx_bytes: [u8; 4] = 0i32.to_le_bytes();
            let has_init: [u8; 1] = [u8::from(start_pos > 0)];
            self.upload_pf_solo_meta_pinned(&qsl_bytes, &sidx_bytes, &has_init)?;
            self.begin_capture_step(&[tok]);
            let res = self.enqueue_forward_body(1, start_pos, 0, false, false);
            self.end_capture_step();
            res?;
        }
        self.lm_head_and_filter_1(self.sc.norm_x.ptr, inv_temp, min_p_logit_cutoff)
    }

    /// Fallback lossless full logits readback when GPU candidate filter overflows (> 256 candidates).
    pub fn read_full_logits(&self, out_logits: &mut [f32]) -> Result<(), String> {
        self.read_logits_row(0, out_logits)
    }

    /// Read full vocab logits row `row` (0..MAX_VERIFY_M) back to host.
    pub fn read_logits_row(&self, row: usize, out_logits: &mut [f32]) -> Result<(), String> {
        let vocab = self.w.cfg.vocab_size;
        let out_bytes = unsafe {
            std::slice::from_raw_parts_mut(
                out_logits.as_mut_ptr().cast::<u8>(),
                out_logits.len() * 4,
            )
        };
        let src = self.sc.lm_logits_f32.ptr + (row * vocab * 4) as u64;
        self.drv.dtoh(out_bytes, src, self.stream)?;
        self.done_waiter.record_and_wait(self.stream, SPIN_LIMIT_US)
    }

    /// Execute the full 44-block forward pass over `total_tokens` tokens packed across `num_seqs`
    /// sequences using paged KV/indexer block tables (`block_size = 64`).
    #[allow(clippy::too_many_arguments)]
    fn enqueue_forward_body_paged(
        &self,
        total_tokens: usize,
        num_seqs: usize,
        sidx_s0: usize,
        is_prefill: bool,
        max_seq_kv: usize,
        single_seq_bt_ptr: u64,
        meta: BatchMetaPtrs,
        mm_chunk_start: Option<usize>,
    ) -> Result<(), String> {
        self.enqueue_forward_body_paged_ex(
            total_tokens,
            num_seqs,
            sidx_s0,
            is_prefill,
            max_seq_kv,
            single_seq_bt_ptr,
            meta,
            mm_chunk_start,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_forward_body_paged_ex(
        &self,
        total_tokens: usize,
        num_seqs: usize,
        sidx_s0: usize,
        is_prefill: bool,
        max_seq_kv: usize,
        single_seq_bt_ptr: u64,
        meta: BatchMetaPtrs,
        mm_chunk_start: Option<usize>,
        inline_snap: Option<(i32, i32)>,
    ) -> Result<(), String> {
        let m = total_tokens;
        let m_i = m as i32;
        let ns_i = num_seqs as i32;
        let h = self.w.cfg.dim as i32;
        let ns = self.w.cfg.residual.wide_residual.num_residuals as i32;
        let eps = self.w.cfg.norm_eps;
        let max_forget = self.w.cfg.residual.wide_residual.retention.max_forget;
        let clamp = self.w.cfg.squared_relu_tanh_clamp_scale;
        let moe_t1_limit = if is_prefill {
            self.moe_t1_max_m
        } else {
            self.moe_decode_t1_max_m
        };
        let blocks = &self.w.blocks;
        let n_blocks = blocks.len();

        let ids_ptr = meta.ids;
        let pos_ptr = meta.pos;
        let slots_ptr = meta.slots;
        let tok_seq_ptr = meta.tok_seq;
        let row_ends_ptr = meta.row_ends;
        let bt_ptr = self.sc.batch_block_tables_i32.ptr;
        let qsl_ptr = meta.qsl;
        let prev_slot_ptr = meta.prev_slot;
        let dst_slots_ptr = meta.dst_slots;
        let has_init_ptr = meta.has_init;

        let nspan = |slot: usize, f: &mut dyn FnMut() -> Result<(), String>| -> Result<(), String> {
            if let Some(ref prof) = self.nc_prof {
                prof.span(slot, self.stream, f)
            } else {
                f()
            }
        };

        nspan(0, &mut || {
            self.k.check("paged_embed_repeat_wide", unsafe {
                (self.k.embed_repeat_wide)(
                    self.sc.streams.ptr,
                    self.w.tok_embeddings.ptr,
                    ids_ptr,
                    m_i,
                    h,
                    ns,
                    self.stream,
                )
            })
        })?;
        if let Some(cs) = mm_chunk_start {
            self.maybe_scatter_mm_embeds(cs, m)?;
        }

        let mut cur_streams = self.sc.streams.ptr;
        let mut alt_streams = self.sc.new_streams.ptr;
        let mut have_primed_read = false;
        if let Some(b0) = blocks.first() {
            if let (Some(an0), Some(ac0)) = (&b0.attn_norm, &b0.attn_conn) {
                let (sc_out, sc_rlogit, sc_w, sc_eps) = if let Some(mw) = &b0.moe {
                    (
                        self.sc.sc_x.ptr,
                        mw.shortcut_read_logit_f32.ptr,
                        mw.shortcut_pre_norm.ptr,
                        eps,
                    )
                } else {
                    (0, 0, 0, 0.0)
                };
                self.k.check("paged_wide_read_entry", unsafe {
                    (self.k.wide_write_read_rms_norm)(
                        0,
                        self.sc.norm_x.ptr,
                        sc_out,
                        cur_streams,
                        0,
                        0,
                        0,
                        0,
                        max_forget,
                        ac0.read_logit_f32.ptr,
                        an0.ptr,
                        eps,
                        sc_rlogit,
                        sc_w,
                        sc_eps,
                        m_i,
                        h,
                        self.stream,
                    )
                })?;
                have_primed_read = true;
            }
        }

        for (bi, blk) in blocks.iter().enumerate() {
            let mut moe_forked = false;
            if let (Some(an), Some(ac)) = (&blk.attn_norm, &blk.attn_conn) {
                if !have_primed_read {
                    let (sc_out, sc_rlogit, sc_w, sc_eps) = if let Some(mw) = &blk.moe {
                        (
                            self.sc.sc_x.ptr,
                            mw.shortcut_read_logit_f32.ptr,
                            mw.shortcut_pre_norm.ptr,
                            eps,
                        )
                    } else {
                        (0, 0, 0, 0.0)
                    };
                    nspan(1, &mut || {
                        self.k.check("paged_wide_read_attn", unsafe {
                            (self.k.wide_write_read_rms_norm)(
                                0,
                                self.sc.norm_x.ptr,
                                sc_out,
                                cur_streams,
                                0,
                                0,
                                0,
                                0,
                                max_forget,
                                ac.read_logit_f32.ptr,
                                an.ptr,
                                eps,
                                sc_rlogit,
                                sc_w,
                                sc_eps,
                                m_i,
                                h,
                                self.stream,
                            )
                        })
                    })?;
                }

                let defer_moe_fork = self.moe_fork_after_gdp_in
                    && m > 16
                    && matches!(blk.spec.mixer, MixerKind::Gdp);
                if self.moe_overlap_enabled
                    && self.nc_prof.is_none()
                    && blk.ffn_norm.is_some()
                    && !defer_moe_fork
                {
                    if let Some(mw) = &blk.moe {
                        self.moe_fork_ev.record(self.stream)?;
                        self.drv
                            .stream_wait_event(self.side_stream, &self.moe_fork_ev)?;
                        self.enqueue_routed_moe_chain(
                            mw.gate_bf16.ptr,
                            mw.gate_c12.as_ref(),
                            mw.router_biases_f32.ptr,
                            mw.down_proj.ptr,
                            mw.down_proj_c12.as_ref(),
                            mw.up_proj.ptr,
                            mw.up_proj_c12.as_ref(),
                            mw.experts_w1_fp4.ptr,
                            mw.experts_w1_sf.ptr,
                            mw.experts_w2_fp4.ptr,
                            mw.experts_w2_sf.ptr,
                            mw.experts_sf_swizzled,
                            mw.routed_norm.ptr,
                            m,
                            moe_t1_limit,
                            self.sc.side_lt_ws.ptr,
                            self.sc.side_lt_ws.bytes as u64,
                            self.side_stream,
                        )?;
                        self.moe_join_ev.record(self.side_stream)?;
                        moe_forked = true;
                    }
                }

                match blk.spec.mixer {
                    MixerKind::Gdp => {
                        let gw = blk.gdp.as_ref().expect("gdp weights");
                        let gi = blk.spec.gdp_idx.expect("gdp idx");
                        let nh = self.w.cfg.gdp.n_v_heads as i32;
                        let hh = self.w.cfg.gdp.num_householder as i32;
                        let vd = self.w.cfg.gdp.v_head_dim as i32;
                        let qkv_d = (self.w.cfg.gdp_q_dim()
                            + self.w.cfg.gdp_k_dim()
                            + self.w.cfg.gdp_v_dim()) as i32;

                        let mut computed_db = false;
                        if m <= 8 {
                            if let (Some(ref c_qkv), Some(ref c_g), Some(ref c_db)) =
                                (&gw.wqkv_c12, &gw.wo_gate_c12, &gw.w_decay_beta_c12)
                            {
                                self.k.check("paged_bf16_c12_triple_gdp", unsafe {
                                    (self.k.bf16_c12_triple_gemv)(
                                        self.sc.qkv.ptr,
                                        self.sc.gate_buf.ptr,
                                        self.sc.decay_beta_buf.ptr,
                                        self.sc.norm_x.ptr,
                                        c_qkv.ptr,
                                        c_g.ptr,
                                        c_db.ptr,
                                        m_i,
                                        qkv_d,
                                        nh * vd,
                                        nh * (1 + hh),
                                        h,
                                        0,
                                        0,
                                        0,
                                        self.stream,
                                    )
                                })?;
                                computed_db = true;
                            }
                        }
                        nspan(2, &mut || {
                            if !computed_db {
                                self.linear_bf16_opt_c12(
                                    self.sc.qkv.ptr,
                                    self.sc.norm_x.ptr,
                                    gw.wqkv.ptr,
                                    gw.wqkv_c12.as_ref(),
                                    m_i,
                                    qkv_d,
                                    h,
                                    false,
                                )?;
                                self.linear_bf16_opt_c12(
                                    self.sc.gate_buf.ptr,
                                    self.sc.norm_x.ptr,
                                    gw.wo_gate.ptr,
                                    gw.wo_gate_c12.as_ref(),
                                    m_i,
                                    nh * vd,
                                    h,
                                    false,
                                )?;
                                self.linear_bf16_opt_c12(
                                    self.sc.decay_beta_buf.ptr,
                                    self.sc.norm_x.ptr,
                                    gw.w_decay_beta.ptr,
                                    gw.w_decay_beta_c12.as_ref(),
                                    m_i,
                                    nh * (1 + hh),
                                    h,
                                    false,
                                )?;
                            }
                            Ok(())
                        })?;
                        let decay_ptr = self.sc.decay_beta_buf.ptr;
                        let beta_ptr = decay_ptr + (nh as u64) * 2;
                        if defer_moe_fork
                            && self.moe_overlap_enabled
                            && self.nc_prof.is_none()
                            && blk.ffn_norm.is_some()
                        {
                            if let Some(mw) = &blk.moe {
                                self.moe_fork_ev.record(self.stream)?;
                                self.drv
                                    .stream_wait_event(self.side_stream, &self.moe_fork_ev)?;
                                self.enqueue_routed_moe_chain(
                                    mw.gate_bf16.ptr,
                                    mw.gate_c12.as_ref(),
                                    mw.router_biases_f32.ptr,
                                    mw.down_proj.ptr,
                                    mw.down_proj_c12.as_ref(),
                                    mw.up_proj.ptr,
                                    mw.up_proj_c12.as_ref(),
                                    mw.experts_w1_fp4.ptr,
                                    mw.experts_w1_sf.ptr,
                                    mw.experts_w2_fp4.ptr,
                                    mw.experts_w2_sf.ptr,
                                    mw.experts_sf_swizzled,
                                    mw.routed_norm.ptr,
                                    m,
                                    moe_t1_limit,
                                    self.sc.side_lt_ws.ptr,
                                    self.sc.side_lt_ws.bytes as u64,
                                    self.side_stream,
                                )?;
                                self.moe_join_ev.record(self.side_stream)?;
                                moe_forked = true;
                            }
                        }

                        nspan(3, &mut || {
                            if is_prefill {
                                self.k.check("paged_gdp_conv1d_qkv_prep", unsafe {
                                    (self.k.gdp_conv1d_qkv_prep)(
                                        self.sc.q_norm.ptr,
                                        self.sc.k_exp.ptr,
                                        self.sc.v_exp.ptr,
                                        self.kv.gdp_conv[gi].ptr,
                                        self.sc.qkv.ptr,
                                        gw.conv_w.ptr,
                                        qsl_ptr,
                                        prev_slot_ptr,
                                        has_init_ptr,
                                        m_i,
                                        ns_i,
                                        nh,
                                        nh,
                                        128,
                                        vd,
                                        hh,
                                        4,
                                        -1,
                                        self.stream,
                                    )
                                })?;
                                if let (Some((snap_t, snap_sl)), Some(sw_snap)) =
                                    (inline_snap, self.k.gdp_conv1d_state_write_snap)
                                {
                                    self.k.check("paged_gdp_conv1d_state_write_snap", unsafe {
                                        sw_snap(
                                            self.kv.gdp_conv[gi].ptr,
                                            self.sc.qkv.ptr,
                                            qsl_ptr,
                                            prev_slot_ptr,
                                            has_init_ptr,
                                            ns_i,
                                            qkv_d,
                                            4,
                                            -1,
                                            snap_t,
                                            snap_sl,
                                            self.stream,
                                        )
                                    })?;
                                } else {
                                    self.k.check("paged_gdp_conv1d_state_write", unsafe {
                                        (self.k.gdp_conv1d_state_write)(
                                            self.kv.gdp_conv[gi].ptr,
                                            self.sc.qkv.ptr,
                                            qsl_ptr,
                                            prev_slot_ptr,
                                            has_init_ptr,
                                            ns_i,
                                            qkv_d,
                                            4,
                                            -1,
                                            self.stream,
                                        )
                                    })?;
                                }
                                self.k.check("paged_gdp_gates_expand", unsafe {
                                    (self.k.gdp_gates_expand)(
                                        self.sc.g_exp.ptr,
                                        self.sc.beta_exp.ptr,
                                        decay_ptr,
                                        beta_ptr,
                                        gw.a_log_f32.ptr,
                                        gw.dt_bias_f32.ptr,
                                        m_i,
                                        nh,
                                        hh,
                                        self.stream,
                                    )
                                })?;
                                if let (Some((snap_t, snap_sl)), Some(scan_snap)) =
                                    (inline_snap, self.k.gdp_prefill_scan_snap)
                                {
                                    self.k.check("paged_gdp_prefill_scan_snap", unsafe {
                                        scan_snap(
                                            self.sc.attn_out.ptr,
                                            self.kv.gdp_ssm[gi].ptr,
                                            self.sc.gdp_rec.ptr,
                                            self.sc.q_norm.ptr,
                                            self.sc.k_exp.ptr,
                                            self.sc.v_exp.ptr,
                                            self.sc.g_exp.ptr,
                                            self.sc.beta_exp.ptr,
                                            qsl_ptr,
                                            prev_slot_ptr,
                                            has_init_ptr,
                                            m_i,
                                            ns_i,
                                            nh,
                                            nh,
                                            vd,
                                            -1,
                                            snap_t,
                                            snap_sl,
                                            self.stream,
                                        )
                                    })?;
                                } else {
                                    self.k.check("paged_gdp_prefill_scan", unsafe {
                                        (self.k.gdp_prefill_scan)(
                                            self.sc.attn_out.ptr,
                                            self.kv.gdp_ssm[gi].ptr,
                                            self.sc.gdp_rec.ptr,
                                            self.sc.q_norm.ptr,
                                            self.sc.k_exp.ptr,
                                            self.sc.v_exp.ptr,
                                            self.sc.g_exp.ptr,
                                            self.sc.beta_exp.ptr,
                                            qsl_ptr,
                                            prev_slot_ptr,
                                            has_init_ptr,
                                            m_i,
                                            ns_i,
                                            nh,
                                            nh,
                                            vd,
                                            -1,
                                            self.stream,
                                        )
                                    })?;
                                }
                            } else {
                                self.k.check("paged_gdp_conv1d_spec_prep_write", unsafe {
                                    (self.k.gdp_conv1d_spec_qkv_prep_and_write)(
                                        self.sc.q_norm.ptr,
                                        self.sc.k_exp.ptr,
                                        self.sc.v_exp.ptr,
                                        self.kv.gdp_conv[gi].ptr,
                                        self.sc.qkv.ptr,
                                        gw.conv_w.ptr,
                                        qsl_ptr,
                                        prev_slot_ptr,
                                        dst_slots_ptr,
                                        has_init_ptr,
                                        ns_i,
                                        sidx_s0 as i32,
                                        nh,
                                        vd,
                                        hh,
                                        -1,
                                        self.stream,
                                    )
                                })?;
                                // `num_accepted_dev = 0` => init_col=0 => reads `dst_slots_2d[seq, 0] == prev_slot[seq]`
                                self.k.check("paged_gdp_spec_decode", unsafe {
                                    (self.k.gdp_spec_decode)(
                                        self.sc.attn_out.ptr,
                                        self.sc.q_norm.ptr,
                                        self.sc.k_exp.ptr,
                                        self.sc.v_exp.ptr,
                                        decay_ptr,
                                        beta_ptr,
                                        gw.a_log_f32.ptr,
                                        gw.dt_bias_f32.ptr,
                                        self.kv.gdp_ssm[gi].ptr,
                                        dst_slots_ptr,
                                        qsl_ptr,
                                        0,
                                        ns_i,
                                        nh,
                                        nh,
                                        vd,
                                        hh,
                                        sidx_s0 as i32,
                                        -1,
                                        self.stream,
                                    )
                                })?;
                            }
                            self.k.check("paged_rmsnorm_gated_silu", unsafe {
                                (self.k.rmsnorm_gated_silu)(
                                    self.sc.attn_norm_out.ptr,
                                    self.sc.attn_out.ptr,
                                    self.sc.gate_buf.ptr,
                                    gw.o_norm.ptr,
                                    m_i,
                                    nh * vd,
                                    eps,
                                    self.stream,
                                )
                            })
                        })?;
                        nspan(2, &mut || {
                            self.linear_bf16_opt_c12(
                                self.sc.proj_out.ptr,
                                self.sc.attn_norm_out.ptr,
                                gw.wo.ptr,
                                gw.wo_c12.as_ref(),
                                m_i,
                                h,
                                nh * vd,
                                false,
                            )
                        })?;
                    }
                    MixerKind::Dsa => {
                        let dw = blk.dsa.as_ref().expect("dsa weights");
                        let di = blk.spec.dsa_idx.expect("dsa idx");
                        let hq = self.w.cfg.n_heads as i32;
                        let hd = self.w.cfg.head_dim as i32;
                        let sm_scale = (hd as f32).powf(-0.5);
                        let idx_h = self.w.cfg.dsa.n_heads as i32;
                        let idx_d = self.w.cfg.dsa.head_dim as i32;
                        let idx_kw_dim = idx_d + idx_h;
                        let idx_topk = self.w.cfg.dsa.topk as i32;
                        let idx_eps = self.w.cfg.dsa.norm_eps;
                        let weights_scale = (idx_d as f32).powf(-0.5) * (idx_h as f32).powf(-0.5);
                        let seq_kv = max_seq_kv as i32;
                        let mqa_out = self.sc.qkv.ptr;

                        nspan(4, &mut || {
                            self.linear_mxfp8(self.sc.mqa_qkv.ptr, self.sc.norm_x.ptr, &dw.wqkv, m_i)
                        })?;
                        let mut q_ptr = 0u64;
                        nspan(6, &mut || {
                            q_ptr = if m == 1 {
                                let q = self.sc.mqa_qkv.ptr;
                                let k = q + (dw.nq as u64) * 2;
                                let v = k + (dw.nk as u64) * 2;
                                self.k.check("paged_kv_pack_fp8", unsafe {
                                    (self.k.kv_pack_fp8_ds_mla)(
                                        self.kv.dsa_kv[di].ptr,
                                        k,
                                        v,
                                        slots_ptr,
                                        1,
                                        self.stream,
                                    )
                                })?;
                                q
                            } else {
                                self.k.check("paged_split_qkv_pack_fp8_kv", unsafe {
                                    (self.k.split_qkv_pack_fp8_kv)(
                                        self.sc.mqa_q.ptr,
                                        self.kv.dsa_kv[di].ptr,
                                        self.sc.mqa_qkv.ptr,
                                        slots_ptr,
                                        m_i,
                                        dw.nq as i32,
                                        self.stream,
                                    )
                                })?;
                                self.sc.mqa_q.ptr
                            };
                            self.linear_bf16_opt_c12(
                                self.sc.idx_kw.ptr,
                                self.sc.norm_x.ptr,
                                dw.indexer.wk_weights_proj.ptr,
                                None,
                                m_i,
                                idx_kw_dim,
                                h,
                                false,
                            )?;
                            self.k.check("paged_indexer_k_norm", unsafe {
                                (self.k.indexer_k_norm_cache)(
                                    self.kv.dsa_idx_k[di].ptr,
                                    self.sc.idx_kw.ptr,
                                    dw.indexer.k_norm_w.ptr,
                                    dw.indexer.k_norm_b.ptr,
                                    slots_ptr,
                                    m_i,
                                    idx_kw_dim,
                                    idx_eps,
                                    1e-10,
                                    self.stream,
                                )
                            })
                        })?;

                        if is_prefill && num_seqs == 1 && m > 32 && single_seq_bt_ptr != 0 {
                            let start_pos = max_seq_kv.saturating_sub(m) as i32;
                            if seq_kv <= idx_topk {
                                self.k.check("kv_dequant_fp8_paged", unsafe {
                                    (self.k.kv_dequant_fp8_to_bf16_paged)(
                                        self.sc.kv_bf16_ws.ptr,
                                        self.kv.dsa_kv[di].ptr,
                                        single_seq_bt_ptr,
                                        seq_kv,
                                        self.stream,
                                    )
                                })?;
                                self.k.check("paged_mqa_bf16_pf_causal", unsafe {
                                    (self.k.mqa_bf16_prefill_causal)(
                                        mqa_out,
                                        q_ptr,
                                        self.sc.kv_bf16_ws.ptr,
                                        start_pos,
                                        m_i,
                                        hq,
                                        seq_kv,
                                        sm_scale,
                                        self.stream,
                                    )
                                })?;
                            } else if seq_kv <= KV_BF16_WS_MAX_TOKS as i32 {
                                let dense_rows = ((idx_topk - start_pos).max(0) as usize).min(m);
                                let sparse_rows = m - dense_rows;
                                nspan(7, &mut || {
                                    self.k.check("kv_dequant_fp8_paged_sp", unsafe {
                                        (self.k.kv_dequant_fp8_to_bf16_paged)(
                                            self.sc.kv_bf16_ws.ptr,
                                            self.kv.dsa_kv[di].ptr,
                                            single_seq_bt_ptr,
                                            seq_kv,
                                            self.stream,
                                        )
                                    })?;
                                    if dense_rows > 0 {
                                        self.k.check("paged_mqa_bf16_pf_causal_head", unsafe {
                                            (self.k.mqa_bf16_prefill_causal)(
                                                mqa_out,
                                                q_ptr,
                                                self.sc.kv_bf16_ws.ptr,
                                                start_pos,
                                                dense_rows as i32,
                                                hq,
                                                start_pos + dense_rows as i32,
                                                sm_scale,
                                                self.stream,
                                            )
                                        })?;
                                    }
                                    Ok(())
                                })?;
                                if sparse_rows > 0 {
                                    let sp_m = sparse_rows as i32;
                                    let norm_sp =
                                        self.sc.norm_x.ptr + (dense_rows * (h as usize) * 2) as u64;
                                    let kw_sp = self.sc.idx_kw.ptr
                                        + (dense_rows * (idx_kw_dim as usize) * 2) as u64;
                                    let ts_sp = tok_seq_ptr + (dense_rows * 4) as u64;
                                    let re_sp = row_ends_ptr + (dense_rows * 4) as u64;
                                    let q_row_bytes = (hq as usize) * (hd as usize) * 2;
                                    let q_sp = q_ptr + (dense_rows * q_row_bytes) as u64;
                                    let out_sp = mqa_out + (dense_rows * q_row_bytes) as u64;
                                    let sp_base_end = start_pos + dense_rows as i32 + 1;
                                    nspan(6, &mut || {
                                        self.k.check("paged_idx_q_ln", unsafe {
                                            (self.k.layer_norm_bf16)(
                                                self.sc.idx_q_in.ptr,
                                                norm_sp,
                                                dw.indexer.q_input_norm_w.ptr,
                                                dw.indexer.q_input_norm_b.ptr,
                                                sp_m,
                                                h,
                                                idx_eps,
                                                self.stream,
                                            )
                                        })?;
                                        self.linear_mxfp8(
                                            self.sc.idx_q.ptr,
                                            self.sc.idx_q_in.ptr,
                                            &dw.indexer.wq_b,
                                            sp_m,
                                        )?;
                                        self.k.check("paged_idx_q_quant", unsafe {
                                            (self.k.indexer_q_quant_scale)(
                                                self.sc.idx_q_fp8.ptr,
                                                self.sc.idx_w_f32.ptr,
                                                self.sc.idx_q.ptr,
                                                kw_sp + (idx_d as u64) * 2,
                                                sp_m,
                                                idx_h,
                                                idx_kw_dim,
                                                weights_scale,
                                                1e-10,
                                                self.stream,
                                            )
                                        })
                                    })?;
                                    nspan(5, &mut || {
                                        self.enqueue_indexer_topk_paged_causal(
                                            self.kv.dsa_idx_k[di].ptr,
                                            ts_sp,
                                            re_sp,
                                            bt_ptr,
                                            sparse_rows,
                                            seq_kv,
                                            idx_topk,
                                            Some(sp_base_end),
                                        )
                                    })?;
                                    nspan(7, &mut || {
                                        self.k.check("paged_mqa_bf16_pf_sparse", unsafe {
                                            (self.k.mqa_bf16_prefill_sparse)(
                                                out_sp,
                                                q_sp,
                                                self.sc.kv_bf16_ws.ptr,
                                                self.sc.idx_topk_ids.ptr,
                                                sp_m,
                                                hq,
                                                seq_kv,
                                                idx_topk,
                                                sm_scale,
                                                self.stream,
                                            )
                                        })
                                    })?;
                                }
                            } else {
                                nspan(6, &mut || {
                                    self.k.check("paged_idx_q_ln", unsafe {
                                        (self.k.layer_norm_bf16)(
                                            self.sc.idx_q_in.ptr,
                                            self.sc.norm_x.ptr,
                                            dw.indexer.q_input_norm_w.ptr,
                                            dw.indexer.q_input_norm_b.ptr,
                                            m_i,
                                            h,
                                            idx_eps,
                                            self.stream,
                                        )
                                    })?;
                                    self.linear_mxfp8(
                                        self.sc.idx_q.ptr,
                                        self.sc.idx_q_in.ptr,
                                        &dw.indexer.wq_b,
                                        m_i,
                                    )?;
                                    self.k.check("paged_idx_q_quant", unsafe {
                                        (self.k.indexer_q_quant_scale)(
                                            self.sc.idx_q_fp8.ptr,
                                            self.sc.idx_w_f32.ptr,
                                            self.sc.idx_q.ptr,
                                            self.sc.idx_kw.ptr + (idx_d as u64) * 2,
                                            m_i,
                                            idx_h,
                                            idx_kw_dim,
                                            weights_scale,
                                            1e-10,
                                            self.stream,
                                        )
                                    })
                                })?;
                                nspan(5, &mut || {
                                    self.enqueue_indexer_topk_paged(
                                        self.kv.dsa_idx_k[di].ptr,
                                        tok_seq_ptr,
                                        row_ends_ptr,
                                        bt_ptr,
                                        m,
                                        seq_kv,
                                        idx_topk,
                                    )
                                })?;
                                nspan(7, &mut || {
                                    self.k.check("sparse_mqa_fp8_prefill_paged", unsafe {
                                        (self.k.sparse_mqa_fp8_decode_paged)(
                                            mqa_out,
                                            q_ptr,
                                            self.kv.dsa_kv[di].ptr,
                                            tok_seq_ptr,
                                            pos_ptr,
                                            bt_ptr,
                                            MAX_BLOCKS_PER_SEQ as i32,
                                            self.sc.idx_topk_ids.ptr,
                                            idx_topk,
                                            m_i,
                                            hq,
                                            sm_scale,
                                            self.stream,
                                        )
                                    })
                                })?;
                            }
                        } else if max_seq_kv <= idx_topk as usize {
                            self.k.check("sparse_mqa_fp8_decode_paged", unsafe {
                                (self.k.sparse_mqa_fp8_decode_paged)(
                                    mqa_out,
                                    q_ptr,
                                    self.kv.dsa_kv[di].ptr,
                                    tok_seq_ptr,
                                    pos_ptr,
                                    bt_ptr,
                                    MAX_BLOCKS_PER_SEQ as i32,
                                    0,
                                    0,
                                    m_i,
                                    hq,
                                    sm_scale,
                                    self.stream,
                                )
                            })?;
                        } else {
                            self.k.check("paged_idx_q_ln_dec", unsafe {
                                (self.k.layer_norm_bf16)(
                                    self.sc.idx_q_in.ptr,
                                    self.sc.norm_x.ptr,
                                    dw.indexer.q_input_norm_w.ptr,
                                    dw.indexer.q_input_norm_b.ptr,
                                    m_i,
                                    h,
                                    idx_eps,
                                    self.stream,
                                )
                            })?;
                            self.linear_mxfp8(
                                self.sc.idx_q.ptr,
                                self.sc.idx_q_in.ptr,
                                &dw.indexer.wq_b,
                                m_i,
                            )?;
                            self.k.check("paged_idx_q_quant_dec", unsafe {
                                (self.k.indexer_q_quant_scale)(
                                    self.sc.idx_q_fp8.ptr,
                                    self.sc.idx_w_f32.ptr,
                                    self.sc.idx_q.ptr,
                                    self.sc.idx_kw.ptr + (idx_d as u64) * 2,
                                    m_i,
                                    idx_h,
                                    idx_kw_dim,
                                    weights_scale,
                                    1e-10,
                                    self.stream,
                                )
                            })?;
                            self.enqueue_indexer_topk_paged(
                                self.kv.dsa_idx_k[di].ptr,
                                tok_seq_ptr,
                                row_ends_ptr,
                                bt_ptr,
                                m,
                                seq_kv,
                                idx_topk,
                            )?;
                            self.k.check("sparse_mqa_fp8_decode_paged_sp", unsafe {
                                (self.k.sparse_mqa_fp8_decode_paged)(
                                    mqa_out,
                                    q_ptr,
                                    self.kv.dsa_kv[di].ptr,
                                    tok_seq_ptr,
                                    pos_ptr,
                                    bt_ptr,
                                    MAX_BLOCKS_PER_SEQ as i32,
                                    self.sc.idx_topk_ids.ptr,
                                    idx_topk,
                                    m_i,
                                    hq,
                                    sm_scale,
                                    self.stream,
                                )
                            })?;
                        }
                        nspan(4, &mut || {
                            self.linear_mxfp8(self.sc.proj_out.ptr, mqa_out, &dw.wo, m_i)
                        })?;
                    }
                    MixerKind::None => {}
                }

                if let (Some(fnm), Some(fc)) = (&blk.ffn_norm, &blk.ffn_conn) {
                    nspan(1, &mut || {
                        self.k.check("paged_wide_write_attn_read_ffn", unsafe {
                            (self.k.wide_write_read_rms_norm)(
                                alt_streams,
                                self.sc.norm_x.ptr,
                                0,
                                cur_streams,
                                self.sc.proj_out.ptr,
                                0,
                                ac.write_logit_f32.ptr,
                                ac.retention_logit_f32.ptr,
                                max_forget,
                                fc.read_logit_f32.ptr,
                                fnm.ptr,
                                eps,
                                0,
                                0,
                                0.0,
                                m_i,
                                h,
                                self.stream,
                            )
                        })
                    })?;
                    std::mem::swap(&mut cur_streams, &mut alt_streams);
                    have_primed_read = true;
                } else {
                    nspan(1, &mut || {
                        self.k.check("paged_wide_write_attn", unsafe {
                            (self.k.wide_write_read_rms_norm)(
                                alt_streams,
                                self.sc.norm_x.ptr,
                                0,
                                cur_streams,
                                self.sc.proj_out.ptr,
                                0,
                                ac.write_logit_f32.ptr,
                                ac.retention_logit_f32.ptr,
                                max_forget,
                                ac.read_logit_f32.ptr,
                                an.ptr,
                                eps,
                                0,
                                0,
                                0.0,
                                m_i,
                                h,
                                self.stream,
                            )
                        })
                    })?;
                    std::mem::swap(&mut cur_streams, &mut alt_streams);
                    have_primed_read = false;
                }
            }

            if let (Some(fnm), Some(fc)) = (&blk.ffn_norm, &blk.ffn_conn) {
                if !have_primed_read {
                    nspan(1, &mut || {
                        self.k.check("paged_wide_read_ffn", unsafe {
                            (self.k.wide_write_read_rms_norm)(
                                0,
                                self.sc.norm_x.ptr,
                                0,
                                cur_streams,
                                0,
                                0,
                                0,
                                0,
                                max_forget,
                                fc.read_logit_f32.ptr,
                                fnm.ptr,
                                eps,
                                0,
                                0,
                                0.0,
                                m_i,
                                h,
                                self.stream,
                            )
                        })
                    })?;
                }
                let (ffn_upd_ptr, ffn_extra_ptr) = match blk.spec.ffn {
                    FfnKind::Dense => {
                        let df = blk.dense.as_ref().expect("dense ffn");
                        nspan(10, &mut || {
                            self.linear_mxfp8_pair_clamped_relu2(
                                self.sc.proj_out.ptr,
                                self.sc.norm_x.ptr,
                                &df.w1,
                                &df.w2,
                                m_i,
                                clamp,
                            )
                        })?;
                        (self.sc.proj_out.ptr, 0u64)
                    }
                    FfnKind::Moe => {
                        let mw = blk.moe.as_ref().expect("moe ffn");
                        if !moe_forked {
                            nspan(8, &mut || {
                                self.enqueue_routed_moe_chain(
                                    mw.gate_bf16.ptr,
                                    mw.gate_c12.as_ref(),
                                    mw.router_biases_f32.ptr,
                                    mw.down_proj.ptr,
                                    mw.down_proj_c12.as_ref(),
                                    mw.up_proj.ptr,
                                    mw.up_proj_c12.as_ref(),
                                    mw.experts_w1_fp4.ptr,
                                    mw.experts_w1_sf.ptr,
                                    mw.experts_w2_fp4.ptr,
                                    mw.experts_w2_sf.ptr,
                                    mw.experts_sf_swizzled,
                                    mw.routed_norm.ptr,
                                    m,
                                    moe_t1_limit,
                                    self.sc.lt_ws.ptr,
                                    self.sc.lt_ws.bytes as u64,
                                    self.stream,
                                )
                            })?;
                        }
                        nspan(9, &mut || {
                            self.linear_mxfp8_pair_clamped_relu2(
                                self.sc.shared_out.ptr,
                                self.sc.norm_x.ptr,
                                &mw.shared_w1,
                                &mw.shared_w2,
                                m_i,
                                clamp,
                            )
                        })?;
                        if moe_forked {
                            self.drv.stream_wait_event(self.stream, &self.moe_join_ev)?;
                        }
                        (self.sc.routed_out.ptr, self.sc.shared_out.ptr)
                    }
                    FfnKind::None => (0u64, 0u64),
                };

                if bi + 1 < n_blocks {
                    let nb = &blocks[bi + 1];
                    if let (Some(nan), Some(nac)) = (&nb.attn_norm, &nb.attn_conn) {
                        let (sc_out, sc_rlogit, sc_w, sc_eps) = if let Some(mw) = &nb.moe {
                            (
                                self.sc.sc_x.ptr,
                                mw.shortcut_read_logit_f32.ptr,
                                mw.shortcut_pre_norm.ptr,
                                eps,
                            )
                        } else {
                            (0, 0, 0, 0.0)
                        };
                        nspan(1, &mut || {
                            self.k.check("paged_wide_write_ffn_read_next", unsafe {
                                (self.k.wide_write_read_rms_norm)(
                                    alt_streams,
                                    self.sc.norm_x.ptr,
                                    sc_out,
                                    cur_streams,
                                    ffn_upd_ptr,
                                    ffn_extra_ptr,
                                    fc.write_logit_f32.ptr,
                                    fc.retention_logit_f32.ptr,
                                    max_forget,
                                    nac.read_logit_f32.ptr,
                                    nan.ptr,
                                    eps,
                                    sc_rlogit,
                                    sc_w,
                                    sc_eps,
                                    m_i,
                                    h,
                                    self.stream,
                                )
                            })
                        })?;
                        std::mem::swap(&mut cur_streams, &mut alt_streams);
                        have_primed_read = true;
                        if let Some(ref df) = self.dflash {
                            if df.tap_active {
                                if let Some(tap_idx) = df.should_tap_layer(blk.spec.logical_block_idx) {
                                    df.capture_tap_row(
                                        &self.k,
                                        self.sc.norm_x.ptr,
                                        m_i,
                                        h,
                                        tap_idx as i32,
                                        self.stream,
                                    )?;
                                }
                            }
                        }
                        continue;
                    }
                } else {
                    nspan(1, &mut || {
                        self.k.check("paged_wide_write_ffn_final", unsafe {
                            (self.k.wide_write_read_rms_norm)(
                                alt_streams,
                                self.sc.norm_x.ptr,
                                0,
                                cur_streams,
                                ffn_upd_ptr,
                                ffn_extra_ptr,
                                fc.write_logit_f32.ptr,
                                fc.retention_logit_f32.ptr,
                                max_forget,
                                self.w.readout_logit_f32.ptr,
                                self.w.final_norm.ptr,
                                eps,
                                0,
                                0,
                                0.0,
                                m_i,
                                h,
                                self.stream,
                            )
                        })
                    })?;
                    std::mem::swap(&mut cur_streams, &mut alt_streams);
                    have_primed_read = true;
                    if let Some(ref df) = self.dflash {
                        if df.tap_active {
                            if let Some(tap_idx) = df.should_tap_layer(blk.spec.logical_block_idx) {
                                df.capture_tap_row(
                                    &self.k,
                                    self.sc.norm_x.ptr,
                                    m_i,
                                    h,
                                    tap_idx as i32,
                                    self.stream,
                                )?;
                            }
                        }
                    }
                    continue;
                }
            }
        }
        if !have_primed_read {
            self.k.check("paged_wide_readout_final", unsafe {
                (self.k.wide_write_read_rms_norm)(
                    0,
                    self.sc.norm_x.ptr,
                    0,
                    cur_streams,
                    0,
                    0,
                    0,
                    0,
                    max_forget,
                    self.w.readout_logit_f32.ptr,
                    self.w.final_norm.ptr,
                    eps,
                    0,
                    0,
                    0.0,
                    m_i,
                    h,
                    self.stream,
                )
            })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_mtp_body_paged(
        &self,
        mtp: &MtpWeights,
        ids_ptr: u64,
        pos_ptr: u64,
        slots_ptr: u64,
        tok_seq_ptr: u64,
        row_ends_ptr: u64,
        hidden_in_ptr: u64,
        m: usize,
        max_seq_kv: usize,
        is_prefill: bool,
        last_row_only: bool,
    ) -> Result<(), String> {
        let last_only = last_row_only && m > 1;
        let eff_m = if last_only { 1 } else { m };
        let eff_m_i = eff_m as i32;
        let moe_t1_limit = if is_prefill && !last_only {
            self.moe_t1_max_m
        } else {
            self.moe_decode_t1_max_m
        };
        let m_i = m as i32;
        let h = self.w.cfg.dim as i32;
        let h_usize = self.w.cfg.dim;
        let eps = self.w.cfg.norm_eps;
        let clamp = self.w.cfg.squared_relu_tanh_clamp_scale;
        let hq = self.w.cfg.n_heads as i32;
        let hd = self.w.cfg.head_dim as i32;
        let sm_scale = (hd as f32).powf(-0.5);
        let idx_h = self.w.cfg.dsa.n_heads as i32;
        let idx_d = self.w.cfg.dsa.head_dim as i32;
        let idx_kw_dim = idx_d + idx_h;
        let idx_topk = self.w.cfg.dsa.topk as i32;
        let idx_eps = self.w.cfg.dsa.norm_eps;
        let weights_scale = (idx_d as f32).powf(-0.5) * (idx_h as f32).powf(-0.5);
        let mtp_kv = self.kv.mtp_kv_bf16.as_ref().expect("mtp bf16 kv").ptr;
        let mtp_ik = self.kv.mtp_idx_k.as_ref().expect("mtp idx k").ptr;
        let bt_ptr = self.sc.batch_block_tables_i32.ptr;
        let mqa_out = self.sc.qkv.ptr;

        self.k.check("pmtp_embed_gather", unsafe {
            (self.k.embed_gather_bf16)(
                self.sc.mtp_emb.ptr,
                self.w.tok_embeddings.ptr,
                ids_ptr,
                m_i,
                h,
                self.stream,
            )
        })?;
        self.k.check("pmtp_megatron_norm_concat", unsafe {
            (self.k.megatron_norm_concat)(
                self.sc.mtp_cat.ptr,
                self.sc.mtp_emb.ptr,
                hidden_in_ptr,
                mtp.norm_e.ptr,
                mtp.norm_h.ptr,
                m_i,
                h,
                0,
                2 * h,
                eps,
                self.stream,
            )
        })?;
        self.linear_mxfp8(
            self.sc.mtp_res0.ptr,
            self.sc.mtp_cat.ptr,
            &mtp.eagle_linear,
            m_i,
        )?;
        let last_off = if last_only { m - 1 } else { 0 };
        let res0_eff = self.sc.mtp_res0.ptr + (last_off * h_usize * 2) as u64;
        self.k.check("pmtp_shortcut_norm", unsafe {
            (self.k.rms_norm_bf16)(
                self.sc.sc_x.ptr,
                res0_eff,
                mtp.shortcut_pre_norm.ptr,
                eff_m_i,
                h,
                eps,
                self.stream,
            )
        })?;
        let mtp_moe_forked = self.moe_overlap_enabled;
        if mtp_moe_forked {
            self.moe_fork_ev.record(self.stream)?;
            self.drv
                .stream_wait_event(self.side_stream, &self.moe_fork_ev)?;
            self.enqueue_routed_moe_chain(
                mtp.gate_bf16.ptr,
                mtp.gate_c12.as_ref(),
                mtp.router_biases_f32.ptr,
                mtp.down_proj.ptr,
                mtp.down_proj_c12.as_ref(),
                mtp.up_proj.ptr,
                mtp.up_proj_c12.as_ref(),
                mtp.experts_w1_fp4.ptr,
                mtp.experts_w1_sf.ptr,
                mtp.experts_w2_fp4.ptr,
                mtp.experts_w2_sf.ptr,
                mtp.experts_sf_swizzled,
                mtp.routed_norm.ptr,
                eff_m,
                moe_t1_limit,
                self.sc.side_lt_ws.ptr,
                self.sc.side_lt_ws.bytes as u64,
                self.side_stream,
            )?;
            self.moe_join_ev.record(self.side_stream)?;
        }
        self.k.check("pmtp_attn_norm", unsafe {
            (self.k.rms_norm_bf16)(
                self.sc.norm_x.ptr,
                self.sc.mtp_res0.ptr,
                mtp.attn_norm.ptr,
                m_i,
                h,
                eps,
                self.stream,
            )
        })?;
        self.linear_mxfp8(self.sc.mqa_qkv.ptr, self.sc.norm_x.ptr, &mtp.dsa.wqkv, m_i)?;
        let q_ptr = if m == 1 {
            let q = self.sc.mqa_qkv.ptr;
            let k = q + (mtp.dsa.nq as u64) * 2;
            let v = k + (mtp.dsa.nk as u64) * 2;
            self.k.check("pmtp_kv_write_bf16", unsafe {
                (self.k.kv_write_bf16)(mtp_kv, k, v, slots_ptr, 1, self.stream)
            })?;
            q
        } else {
            self.k.check("pmtp_split_qkv_write_bf16_kv", unsafe {
                (self.k.split_qkv_write_bf16_kv)(
                    self.sc.mqa_q.ptr,
                    mtp_kv,
                    self.sc.mqa_qkv.ptr,
                    slots_ptr,
                    m_i,
                    mtp.dsa.nq as i32,
                    self.stream,
                )
            })?;
            self.sc.mqa_q.ptr
        };
        self.linear_bf16_opt_c12(
            self.sc.idx_kw.ptr,
            self.sc.norm_x.ptr,
            mtp.dsa.indexer.wk_weights_proj.ptr,
            None,
            m_i,
            idx_kw_dim,
            h,
            false,
        )?;
        self.k.check("pmtp_indexer_k_norm", unsafe {
            (self.k.indexer_k_norm_cache)(
                mtp_ik,
                self.sc.idx_kw.ptr,
                mtp.dsa.indexer.k_norm_w.ptr,
                mtp.dsa.indexer.k_norm_b.ptr,
                slots_ptr,
                m_i,
                idx_kw_dim,
                idx_eps,
                1e-10,
                self.stream,
            )
        })?;
        let norm_eff = self.sc.norm_x.ptr + (last_off * h_usize * 2) as u64;
        let q_eff = q_ptr + (last_off * mtp.dsa.nq * 2) as u64;
        let idx_kw_eff = self.sc.idx_kw.ptr + (last_off * (idx_kw_dim as usize) * 2) as u64;
        let pos_eff = pos_ptr + (last_off * 4) as u64;
        let tok_seq_eff = tok_seq_ptr + (last_off * 4) as u64;
        let row_ends_eff = row_ends_ptr + (last_off * 4) as u64;
        if max_seq_kv <= idx_topk as usize {
            self.k.check("pmtp_mqa_bf16_paged", unsafe {
                (self.k.mqa_bf16_decode_paged)(
                    mqa_out,
                    q_eff,
                    mtp_kv,
                    tok_seq_eff,
                    pos_eff,
                    bt_ptr,
                    MAX_BLOCKS_PER_SEQ as i32,
                    0,
                    0,
                    eff_m_i,
                    hq,
                    sm_scale,
                    self.stream,
                )
            })?;
        } else {
            self.k.check("pmtp_idx_q_ln", unsafe {
                (self.k.layer_norm_bf16)(
                    self.sc.idx_q_in.ptr,
                    norm_eff,
                    mtp.dsa.indexer.q_input_norm_w.ptr,
                    mtp.dsa.indexer.q_input_norm_b.ptr,
                    eff_m_i,
                    h,
                    idx_eps,
                    self.stream,
                )
            })?;
            self.linear_mxfp8(
                self.sc.idx_q.ptr,
                self.sc.idx_q_in.ptr,
                &mtp.dsa.indexer.wq_b,
                eff_m_i,
            )?;
            self.k.check("pmtp_idx_q_quant", unsafe {
                (self.k.indexer_q_quant_scale)(
                    self.sc.idx_q_fp8.ptr,
                    self.sc.idx_w_f32.ptr,
                    self.sc.idx_q.ptr,
                    idx_kw_eff + (idx_d as u64) * 2,
                    eff_m_i,
                    idx_h,
                    idx_kw_dim,
                    weights_scale,
                    1e-10,
                    self.stream,
                )
            })?;
            self.enqueue_indexer_topk_paged(
                mtp_ik,
                tok_seq_eff,
                row_ends_eff,
                bt_ptr,
                eff_m,
                max_seq_kv as i32,
                idx_topk,
            )?;
            self.k.check("pmtp_mqa_bf16_paged_sp", unsafe {
                (self.k.mqa_bf16_decode_paged)(
                    mqa_out,
                    q_eff,
                    mtp_kv,
                    tok_seq_eff,
                    pos_eff,
                    bt_ptr,
                    MAX_BLOCKS_PER_SEQ as i32,
                    self.sc.idx_topk_ids.ptr,
                    idx_topk,
                    eff_m_i,
                    hq,
                    sm_scale,
                    self.stream,
                )
            })?;
        }
        self.linear_mxfp8(self.sc.proj_out.ptr, mqa_out, &mtp.dsa.wo, eff_m_i)?;
        self.k.check("pmtp_add_rms_norm", unsafe {
            (self.k.add_rms_norm_bf16)(
                self.sc.norm_x.ptr,
                self.sc.mtp_res1.ptr,
                res0_eff,
                self.sc.proj_out.ptr,
                mtp.ffn_norm.ptr,
                eff_m_i,
                h,
                eps,
                self.stream,
            )
        })?;
        if !mtp_moe_forked {
            self.enqueue_routed_moe_chain(
                mtp.gate_bf16.ptr,
                mtp.gate_c12.as_ref(),
                mtp.router_biases_f32.ptr,
                mtp.down_proj.ptr,
                mtp.down_proj_c12.as_ref(),
                mtp.up_proj.ptr,
                mtp.up_proj_c12.as_ref(),
                mtp.experts_w1_fp4.ptr,
                mtp.experts_w1_sf.ptr,
                mtp.experts_w2_fp4.ptr,
                mtp.experts_w2_sf.ptr,
                mtp.experts_sf_swizzled,
                mtp.routed_norm.ptr,
                eff_m,
                moe_t1_limit,
                self.sc.lt_ws.ptr,
                self.sc.lt_ws.bytes as u64,
                self.stream,
            )?;
        }
        self.linear_mxfp8_pair_clamped_relu2(
            self.sc.shared_out.ptr,
            self.sc.norm_x.ptr,
            &mtp.shared_w1,
            &mtp.shared_w2,
            eff_m_i,
            clamp,
        )?;
        if mtp_moe_forked {
            self.drv.stream_wait_event(self.stream, &self.moe_join_ev)?;
        }
        self.k.check("pmtp_final_res_norm", unsafe {
            (self.k.residual_add_two_rms_norm)(
                self.sc.mtp_h_out.ptr,
                self.sc.mtp_res1.ptr,
                self.sc.routed_out.ptr,
                self.sc.shared_out.ptr,
                mtp.norm.ptr,
                eff_m_i,
                h,
                eps,
                self.stream,
            )
        })
    }

    /// Copy solo BS=1 MTP hidden state into batch slot 0 before promoting seq 0 to continuous batching.
    pub fn promote_solo_to_batch_slot0(&self) -> Result<(), String> {
        let h = self.w.cfg.dim;
        self.drv.dtod(
            self.sc.batch_mtp_h_in.ptr,
            self.sc.mtp_step_h_in.ptr,
            h * 2,
            self.stream,
        )
    }

    fn upload_block_tables(&mut self, tables: &[&[i32]]) -> Result<(), String> {
        if tables.is_empty() {
            return Ok(());
        }
        if tables.len() == 1 {
            let bt = tables[0];
            let n = bt.len().min(MAX_BLOCKS_PER_SEQ);
            if n == 0 {
                return Ok(());
            }
            let nbytes = n * 4;
            {
                let dst = &mut self.pin_bt.as_mut_slice()[..nbytes];
                let src_bytes =
                    unsafe { std::slice::from_raw_parts(bt.as_ptr().cast::<u8>(), nbytes) };
                dst.copy_from_slice(src_bytes);
            }
            return self.drv.htod(
                self.sc.batch_block_tables_i32.ptr,
                &self.pin_bt.as_slice()[..nbytes],
                self.stream,
            );
        }
        let nbytes = tables.len() * MAX_BLOCKS_PER_SEQ * 4;
        {
            let dst = &mut self.pin_bt.as_mut_slice()[..nbytes];
            for (b, bt) in tables.iter().enumerate() {
                let row_off = b * MAX_BLOCKS_PER_SEQ * 4;
                let n = bt.len().min(MAX_BLOCKS_PER_SEQ);
                let src_bytes =
                    unsafe { std::slice::from_raw_parts(bt.as_ptr().cast::<u8>(), n * 4) };
                dst[row_off..row_off + n * 4].copy_from_slice(src_bytes);
            }
        }
        self.drv.htod(
            self.sc.batch_block_tables_i32.ptr,
            &self.pin_bt.as_slice()[..nbytes],
            self.stream,
        )
    }

    fn upload_i32_slice(&self, dst: u64, data: &[i32]) -> Result<(), String> {
        let bytes =
            unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len() * 4) };
        self.drv.htod(dst, bytes, self.stream)
    }

    /// Stage `pf_ids`, `pf_pos`, `pf_row_ends`, `qsl`, `state_idx`, and `has_init` into disjoint
    /// pinned host memory (`pin_pf_meta`) so Windows WDDM executes async pinned DMAs with zero
    /// pageable bounce-buffer stalls and zero heap allocations.
    fn upload_pf_solo_meta_pinned(
        &mut self,
        qsl_bytes: &[u8; 8],
        sidx_bytes: &[u8; 4],
        has_init: &[u8; 1],
    ) -> Result<(), String> {
        let stride_bytes = self.sc.max_t * 4;
        let off_ids = 0usize;
        let off_pos = stride_bytes;
        let off_re = stride_bytes * 2;
        let off_qsl = stride_bytes * 5;
        let off_sidx = off_qsl + 16;
        let off_hi = off_sidx + 16;
        let n_ids = self.pf_ids.len() * 4;
        let n_pos = self.pf_pos.len() * 4;
        let n_re = self.pf_row_ends.len() * 4;
        if off_hi + 16 <= self.pin_pf_meta.bytes
            && n_ids <= stride_bytes
            && n_pos <= stride_bytes
            && n_re <= stride_bytes
        {
            if self.pf_meta_pending {
                self.pf_meta_ev.spin_wait(SPIN_LIMIT_US)?;
                self.pf_meta_pending = false;
            }
            {
                let pin = self.pin_pf_meta.as_mut_slice();
                let ids_b = unsafe {
                    std::slice::from_raw_parts(self.pf_ids.as_ptr().cast::<u8>(), n_ids)
                };
                let pos_b = unsafe {
                    std::slice::from_raw_parts(self.pf_pos.as_ptr().cast::<u8>(), n_pos)
                };
                let re_b = unsafe {
                    std::slice::from_raw_parts(self.pf_row_ends.as_ptr().cast::<u8>(), n_re)
                };
                pin[off_ids..off_ids + n_ids].copy_from_slice(ids_b);
                pin[off_pos..off_pos + n_pos].copy_from_slice(pos_b);
                pin[off_re..off_re + n_re].copy_from_slice(re_b);
                pin[off_qsl..off_qsl + 8].copy_from_slice(qsl_bytes);
                pin[off_sidx..off_sidx + 4].copy_from_slice(sidx_bytes);
                pin[off_hi] = has_init[0];
            }
            let pin = self.pin_pf_meta.as_slice();
            self.drv
                .htod(self.sc.ids_i32.ptr, &pin[off_ids..off_ids + n_ids], self.stream)?;
            self.drv
                .htod(self.sc.pos_i32.ptr, &pin[off_pos..off_pos + n_pos], self.stream)?;
            self.drv.htod(
                self.sc.idx_row_ends.ptr,
                &pin[off_re..off_re + n_re],
                self.stream,
            )?;
            self.drv
                .htod(self.sc.qsl_i32.ptr, &pin[off_qsl..off_qsl + 8], self.stream)?;
            self.drv.htod(
                self.sc.state_idx_i32.ptr,
                &pin[off_sidx..off_sidx + 4],
                self.stream,
            )?;
            self.drv
                .htod(self.sc.has_init_u8.ptr, &pin[off_hi..off_hi + 1], self.stream)?;
            self.pf_meta_ev.record(self.stream)?;
            self.pf_meta_pending = true;
            return Ok(());
        }
        self.upload_i32_slice(self.sc.ids_i32.ptr, &self.pf_ids)?;
        self.upload_i32_slice(self.sc.pos_i32.ptr, &self.pf_pos)?;
        self.upload_i32_slice(self.sc.idx_row_ends.ptr, &self.pf_row_ends)?;
        self.drv.htod(self.sc.qsl_i32.ptr, qsl_bytes, self.stream)?;
        self.drv
            .htod(self.sc.state_idx_i32.ptr, sidx_bytes, self.stream)?;
        self.drv
            .htod(self.sc.has_init_u8.ptr, has_init, self.stream)
    }

    /// Stage all 5 paged prefill token arrays + scalar descriptors into disjoint pinned host memory
    /// so every prefill chunk submits async pinned DMAs with zero WDDM bounce-buffer stalls.
    fn upload_pf_paged_meta_pinned(
        &mut self,
        qsl: &[i32],
        prev_slots: &[i32],
        has_init: &[u8],
        last_idx: Option<&[i32]>,
    ) -> Result<(), String> {
        let stride_bytes = self.sc.max_t * 4;
        let off_ids = 0usize;
        let off_pos = stride_bytes;
        let off_slots = stride_bytes * 2;
        let off_tseq = stride_bytes * 3;
        let off_re = stride_bytes * 4;
        let off_qsl = stride_bytes * 5;
        let off_prev = off_qsl + (MAX_BATCH_SEQS + 1) * 4;
        let off_hi = off_prev + MAX_BATCH_SEQS * 4;
        let off_last = (off_hi + MAX_BATCH_SEQS + 15) & !15;
        let n_ids = self.pf_ids.len() * 4;
        let n_qsl = qsl.len() * 4;
        let n_prev = prev_slots.len() * 4;
        let n_hi = has_init.len();
        let n_last = last_idx.map(|s| s.len() * 4).unwrap_or(0);
        if n_ids <= stride_bytes && off_last + n_last <= self.pin_pf_meta.bytes {
            if self.pf_meta_pending {
                self.pf_meta_ev.spin_wait(SPIN_LIMIT_US)?;
                self.pf_meta_pending = false;
            }
            {
                let pin = self.pin_pf_meta.as_mut_slice();
                let copy_i32 = |pin: &mut [u8], off: usize, src: &[i32]| {
                    let nb = src.len() * 4;
                    if nb > 0 {
                        let b = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), nb) };
                        pin[off..off + nb].copy_from_slice(b);
                    }
                };
                copy_i32(pin, off_ids, &self.pf_ids);
                copy_i32(pin, off_pos, &self.pf_pos);
                copy_i32(pin, off_slots, &self.pf_slots);
                copy_i32(pin, off_tseq, &self.pf_tok_seq);
                copy_i32(pin, off_re, &self.pf_row_ends);
                copy_i32(pin, off_qsl, qsl);
                copy_i32(pin, off_prev, prev_slots);
                if n_hi > 0 {
                    pin[off_hi..off_hi + n_hi].copy_from_slice(has_init);
                }
                if let Some(li) = last_idx {
                    copy_i32(pin, off_last, li);
                }
            }
            let pin = self.pin_pf_meta.as_slice();
            self.drv
                .htod(self.sc.ids_i32.ptr, &pin[off_ids..off_ids + n_ids], self.stream)?;
            self.drv
                .htod(self.sc.pos_i32.ptr, &pin[off_pos..off_pos + n_ids], self.stream)?;
            self.drv.htod(
                self.sc.batch_slots_i32.ptr,
                &pin[off_slots..off_slots + n_ids],
                self.stream,
            )?;
            self.drv.htod(
                self.sc.batch_tok_seq_i32.ptr,
                &pin[off_tseq..off_tseq + n_ids],
                self.stream,
            )?;
            self.drv.htod(
                self.sc.idx_row_ends.ptr,
                &pin[off_re..off_re + n_ids],
                self.stream,
            )?;
            self.drv.htod(
                self.sc.batch_qsl_i32.ptr,
                &pin[off_qsl..off_qsl + n_qsl],
                self.stream,
            )?;
            self.drv.htod(
                self.sc.batch_prev_slot_i32.ptr,
                &pin[off_prev..off_prev + n_prev],
                self.stream,
            )?;
            self.drv.htod(
                self.sc.batch_has_init_u8.ptr,
                &pin[off_hi..off_hi + n_hi],
                self.stream,
            )?;
            if n_last > 0 {
                self.drv.htod(
                    self.sc.batch_gather_idx_i32.ptr,
                    &pin[off_last..off_last + n_last],
                    self.stream,
                )?;
            }
            self.pf_meta_ev.record(self.stream)?;
            self.pf_meta_pending = true;
            return Ok(());
        }
        self.upload_i32_slice(self.sc.ids_i32.ptr, &self.pf_ids)?;
        self.upload_i32_slice(self.sc.pos_i32.ptr, &self.pf_pos)?;
        self.upload_i32_slice(self.sc.batch_slots_i32.ptr, &self.pf_slots)?;
        self.upload_i32_slice(self.sc.batch_tok_seq_i32.ptr, &self.pf_tok_seq)?;
        self.upload_i32_slice(self.sc.idx_row_ends.ptr, &self.pf_row_ends)?;
        self.upload_i32_slice(self.sc.batch_qsl_i32.ptr, qsl)?;
        self.upload_i32_slice(self.sc.batch_prev_slot_i32.ptr, prev_slots)?;
        self.drv
            .htod(self.sc.batch_has_init_u8.ptr, has_init, self.stream)?;
        if let Some(li) = last_idx {
            self.upload_i32_slice(self.sc.batch_gather_idx_i32.ptr, li)?;
        }
        Ok(())
    }

    /// Prefill one or more prompts into paged KV/indexer blocks + GDP slots, returning
    /// each prompt's compact filtered logits (for exact host sampling), its hidden offset inside
    /// `target_hidden_save`, and optional staged GPU GDP snapshot token boundary when `run_mtp` is true.
    pub fn forward_prefill_paged_batch(
        &mut self,
        reqs: &[PagedPrefillReq<'_>],
        run_mtp: bool,
    ) -> Result<Vec<PagedPrefillOut>, String> {
        let b_cnt = reqs.len();
        if b_cnt == 0 {
            return Ok(Vec::new());
        }
        let h = self.w.cfg.dim;
        let vocab = self.w.cfg.vocab_size as i32;
        let mut total_toks = 0usize;
        let mut max_len = 0usize;
        for r in reqs {
            total_toks += r.prompt_tokens.len().saturating_sub(r.start_pos);
            max_len = max_len.max(r.prompt_tokens.len());
        }
        let mut staged_saves: Vec<Option<usize>> = vec![None; b_cnt];
        let mut hidden_offsets: Vec<usize> = vec![0usize; b_cnt];
        let filtered_outs: Vec<Option<AikoSampleFilterOut>> = if b_cnt == 1 {
            let r = &reqs[0];
            let m = r.prompt_tokens.len();
            let bt_refs: [&[i32]; 1] = [r.block_table];
            self.upload_block_tables(&bt_refs)?;
            let chunk_cap = self.sc.max_t;
            let tail_cap = if run_mtp {
                chunk_cap.saturating_sub(1).max(1)
            } else {
                chunk_cap
            };
            let suffix_len = m - r.start_pos;
            let save_with_cached_h =
                run_mtp && r.cached_last_h.is_some() && suffix_len < tail_cap;
            if save_with_cached_h {
                self.drv.htod(
                    self.sc.target_hidden_save.ptr,
                    r.cached_last_h.unwrap(),
                    self.stream,
                )?;
            }
            let tail_start = m.saturating_sub(tail_cap).max(r.start_pos);
            let mut hidden_cursor = if save_with_cached_h { 1usize } else { 0usize };
            let mut offset = r.start_pos;
            let mut last_chunk_len = 1usize;
            let can_inline_snap = self.k.gdp_conv1d_state_write_snap.is_some()
                && self.k.gdp_prefill_scan_snap.is_some();
            let t_pf_total = std::time::Instant::now();
            while offset < m {
                let mut c_len = (m - offset).min(chunk_cap);
                let mut do_save = false;
                let mut inline_snap: Option<(i32, i32)> = None;
                let mut inline_sb: Option<usize> = None;
                if let (Some(sb), Some(st_slot)) = (r.save_boundary, r.stage_gdp_slot) {
                    if sb > offset && sb < offset + c_len {
                        if can_inline_snap && st_slot != r.gdp_slot {
                            inline_snap = Some(((sb - offset) as i32, st_slot));
                            inline_sb = Some(sb);
                        } else {
                            c_len = sb - offset;
                            do_save = true;
                        }
                    } else if sb == offset + c_len {
                        do_save = true;
                    }
                }
                self.pf_ids.clear();
                self.pf_pos.clear();
                self.pf_slots.clear();
                self.pf_tok_seq.clear();
                self.pf_row_ends.clear();
                for (i, &t) in r.prompt_tokens[offset..offset + c_len].iter().enumerate() {
                    let p = offset + i;
                    self.pf_ids.push(t as i32);
                    self.pf_pos.push(p as i32);
                    self.pf_slots
                        .push((r.block_table[p >> 6] << 6) | ((p & 63) as i32));
                    self.pf_tok_seq.push(0i32);
                    self.pf_row_ends.push((p + 1) as i32);
                }
                self.upload_pf_paged_meta_pinned(
                    &[0i32, c_len as i32],
                    &[r.gdp_slot],
                    &[u8::from(offset > r.start_pos || r.has_init_first)],
                    None,
                )?;
                if let Some(ref prof) = self.nc_prof {
                    prof.reset();
                }
                self.enqueue_forward_body_paged_ex(
                    c_len,
                    1,
                    1,
                    true,
                    offset + c_len,
                    self.sc.batch_block_tables_i32.ptr,
                    BatchMetaPtrs {
                        ids: self.sc.ids_i32.ptr,
                        pos: self.sc.pos_i32.ptr,
                        slots: self.sc.batch_slots_i32.ptr,
                        tok_seq: self.sc.batch_tok_seq_i32.ptr,
                        row_ends: self.sc.idx_row_ends.ptr,
                        qsl: self.sc.batch_qsl_i32.ptr,
                        prev_slot: self.sc.batch_prev_slot_i32.ptr,
                        dst_slots: self.sc.batch_dst_slots_i32.ptr,
                        has_init: self.sc.batch_has_init_u8.ptr,
                    },
                    Some(offset),
                    inline_snap,
                )?;
                if let Some(ref prof) = self.nc_prof {
                    let _ = self.drv.sync_stream(self.stream);
                    prof.flush(&self.drv, &format!("pf_paged(c_len={c_len},end={})", offset + c_len));
                }
                if save_with_cached_h {
                    self.drv.dtod(
                        self.sc.target_hidden_save.ptr + (hidden_cursor * h * 2) as u64,
                        self.sc.norm_x.ptr,
                        c_len * h * 2,
                        self.stream,
                    )?;
                    hidden_cursor += c_len;
                } else if run_mtp && offset + c_len > tail_start {
                    let cf = tail_start.max(offset);
                    let dst_idx = cf - tail_start;
                    let src_idx = cf - offset;
                    let copy_len = (offset + c_len) - cf;
                    self.drv.dtod(
                        self.sc.target_hidden_save.ptr + (dst_idx * h * 2) as u64,
                        self.sc.norm_x.ptr + (src_idx * h * 2) as u64,
                        copy_len * h * 2,
                        self.stream,
                    )?;
                }
                if let Some(sb) = inline_sb {
                    let row_ptr = self.sc.norm_x.ptr + ((sb - offset - 1) as u64) * (h as u64) * 2;
                    self.drv
                        .dtod(self.sc.last_h_stage.ptr, row_ptr, h * 2, self.stream)?;
                    staged_saves[0] = Some(sb);
                } else if do_save {
                    if let Some(st_slot) = r.stage_gdp_slot {
                        let last_row_ptr =
                            self.sc.norm_x.ptr + ((c_len - 1) as u64) * (h as u64) * 2;
                        self.drv
                            .dtod(self.sc.last_h_stage.ptr, last_row_ptr, h * 2, self.stream)?;
                        self.copy_gdp_slot_dtod(r.gdp_slot, st_slot)?;
                        staged_saves[0] = Some(offset + c_len);
                    }
                }
                last_chunk_len = c_len;
                offset += c_len;
            }
            let last_h = self.sc.norm_x.ptr + ((last_chunk_len - 1) as u64) * (h as u64) * 2;
            let t_tail = std::time::Instant::now();
            self.lm_head(last_h, vocab, h as i32)?;
            self.k.check("pp_sample_filter_1", unsafe {
                (self.k.sample_filter_f32)(
                    self.sc.filter_out_dev.ptr,
                    self.sc.filter_ws_max.ptr,
                    self.sc.filter_ws_idx.ptr,
                    self.sc.lm_logits_f32.ptr,
                    vocab,
                    r.inv_temp,
                    r.min_p_cutoff,
                    self.stream,
                )
            })?;
            let out_f = self.read_filtered_batch(1)?;
            if self.nc_prof.is_some() {
                eprintln!(
                    "[NCPROF] pf_batch_total(m={m},suffix={suffix_len}) wall={:.2}ms lm_head_tail={:.2}ms",
                    t_pf_total.elapsed().as_secs_f64() * 1000.0,
                    t_tail.elapsed().as_secs_f64() * 1000.0,
                );
            }
            out_f
        } else {
            // Packed multi-sequence prefill (supports arbitrary mixed prefix-hit lengths!).
            if total_toks > self.sc.max_t {
                return Err(format!(
                    "packed prefill overflow {total_toks} > {}",
                    self.sc.max_t
                ));
            }
            let bt_refs: Vec<&[i32]> = reqs.iter().map(|r| r.block_table).collect();
            self.upload_block_tables(&bt_refs)?;
            self.pf_ids.clear();
            self.pf_pos.clear();
            self.pf_slots.clear();
            self.pf_tok_seq.clear();
            self.pf_row_ends.clear();
            let mut qsl = Vec::with_capacity(b_cnt + 1);
            let mut prev_slots = Vec::with_capacity(b_cnt);
            let mut has_init = Vec::with_capacity(b_cnt);
            let mut last_idx = Vec::with_capacity(b_cnt);
            qsl.push(0i32);
            for (b, r) in reqs.iter().enumerate() {
                for (i, &t) in r.prompt_tokens[r.start_pos..].iter().enumerate() {
                    let p = r.start_pos + i;
                    self.pf_ids.push(t as i32);
                    self.pf_pos.push(p as i32);
                    self.pf_slots
                        .push((r.block_table[p >> 6] << 6) | ((p & 63) as i32));
                    self.pf_tok_seq.push(b as i32);
                    self.pf_row_ends.push((p + 1) as i32);
                }
                qsl.push(self.pf_ids.len() as i32);
                last_idx.push((self.pf_ids.len() - 1) as i32);
                prev_slots.push(r.gdp_slot);
                has_init.push(u8::from(r.has_init_first));
            }
            self.upload_pf_paged_meta_pinned(&qsl, &prev_slots, &has_init, Some(&last_idx))?;

            self.enqueue_forward_body_paged(
                total_toks,
                b_cnt,
                1,
                true,
                max_len,
                0,
                BatchMetaPtrs {
                    ids: self.sc.ids_i32.ptr,
                    pos: self.sc.pos_i32.ptr,
                    slots: self.sc.batch_slots_i32.ptr,
                    tok_seq: self.sc.batch_tok_seq_i32.ptr,
                    row_ends: self.sc.idx_row_ends.ptr,
                    qsl: self.sc.batch_qsl_i32.ptr,
                    prev_slot: self.sc.batch_prev_slot_i32.ptr,
                    dst_slots: self.sc.batch_dst_slots_i32.ptr,
                    has_init: self.sc.batch_has_init_u8.ptr,
                },
                None,
            )?;
            if run_mtp {
                let any_cached_h = reqs
                    .iter()
                    .any(|r| r.start_pos > 0 && r.cached_last_h.is_some());
                if !any_cached_h {
                    self.drv.dtod(
                        self.sc.target_hidden_save.ptr,
                        self.sc.norm_x.ptr,
                        total_toks * h * 2,
                        self.stream,
                    )?;
                    let mut cur = 0usize;
                    for (b, r) in reqs.iter().enumerate() {
                        hidden_offsets[b] = cur;
                        cur += r.prompt_tokens.len() - r.start_pos;
                    }
                } else {
                    let mut dst_cur = 0usize;
                    let mut src_cur = 0usize;
                    let row_bytes = h * 2;
                    for (b, r) in reqs.iter().enumerate() {
                        let s_len = r.prompt_tokens.len() - r.start_pos;
                        hidden_offsets[b] = dst_cur;
                        if r.start_pos > 0 {
                            if let Some(lh) = r.cached_last_h {
                                self.drv.htod(
                                    self.sc.target_hidden_save.ptr + (dst_cur * row_bytes) as u64,
                                    lh,
                                    self.stream,
                                )?;
                                dst_cur += 1;
                            }
                        }
                        self.drv.dtod(
                            self.sc.target_hidden_save.ptr + (dst_cur * row_bytes) as u64,
                            self.sc.norm_x.ptr + (src_cur * row_bytes) as u64,
                            s_len * row_bytes,
                            self.stream,
                        )?;
                        dst_cur += s_len;
                        src_cur += s_len;
                    }
                }
            }
            // Gather last row of each prompt into `new_streams` (unused after forward body).
            self.k.check("pp_gather_last_h", unsafe {
                (self.k.gather_rows_bf16)(
                    self.sc.new_streams.ptr,
                    self.sc.norm_x.ptr,
                    self.sc.batch_gather_idx_i32.ptr,
                    b_cnt as i32,
                    h as i32,
                    self.stream,
                )
            })?;
            if b_cnt == 1 {
                vec![self.lm_head_and_filter_1(
                    self.sc.new_streams.ptr,
                    reqs[0].inv_temp,
                    reqs[0].min_p_cutoff,
                )?]
            } else {
                self.lm_head_batched(self.sc.new_streams.ptr, b_cnt as i32, vocab, h as i32)?;
                // Use the first req's temp/min_p only when uniform; engine checks exact sample if fallback.
                self.k.check("pp_sample_filter_batched", unsafe {
                    (self.k.sample_filter_f32_batched)(
                        self.sc.filter_out_dev.ptr,
                        self.sc.filter_ws_max.ptr,
                        self.sc.filter_ws_idx.ptr,
                        self.sc.lm_logits_f32.ptr,
                        b_cnt as i32,
                        vocab,
                        reqs[0].inv_temp,
                        reqs[0].min_p_cutoff,
                        self.stream,
                    )
                })?;
                self.read_filtered_batch(b_cnt)?
            }
        };

        Ok(filtered_outs
            .into_iter()
            .zip(staged_saves)
            .zip(hidden_offsets)
            .map(|((f, staged_save_tokens), hidden_offset)| PagedPrefillOut {
                filtered: f,
                draft_0: None,
                staged_save_tokens,
                hidden_offset,
            })
            .collect())
    }

    /// Copy row 0 of `sc.norm_x` into `sc.target_hidden_save[dst_row]` (used by the
    /// silent-token-0 TTFT fast-path so MTP prefill stays aligned after emitting token 1).
    pub fn save_norm_x_row_to_target_hidden(&self, dst_row: usize) -> Result<(), String> {
        let h = self.w.cfg.dim;
        self.drv.dtod(
            self.sc.target_hidden_save.ptr + (dst_row * h * 2) as u64,
            self.sc.norm_x.ptr,
            h * 2,
            self.stream,
        )
    }

    /// Run packed MTP prefill over `reqs` (each with its just-sampled `first_tok`) to populate
    /// each sequence's lossless BF16 KV cache and produce its initial `draft_0` token.
    /// Writes `batch_mtp_h_in` and `draft_cand_*` starting at `base_req_state` so existing
    /// active sequences (`0..base_req_state`) are never clobbered.
    pub fn forward_mtp_prefill_paged_batch(
        &mut self,
        reqs: &[PagedMtpPrefillReq<'_>],
        base_req_state: usize,
    ) -> Result<Vec<u32>, String> {
        self.wait_aux_copy()?;
        let Some(ref mtp_ref) = self.w.mtp else {
            return Err("MTP not loaded".to_string());
        };
        let Some(ref scr_ref) = self.w.screened_lm_head else {
            return Err("screened LM head not initialized".to_string());
        };
        let mtp = mtp_ref as *const MtpWeights;
        let scr = scr_ref as *const crate::loader::ScreenedLmHeadWeights;
        let out_w = self
            .w
            .output_weight
            .as_ref()
            .expect("raw output weight")
            .ptr;
        let b_cnt = reqs.len();
        if b_cnt == 0 {
            return Ok(Vec::new());
        }
        if base_req_state + b_cnt > MAX_BATCH_SEQS {
            return Err(format!(
                "MTP prefill overflow base={base_req_state} b_cnt={b_cnt} > {MAX_BATCH_SEQS}"
            ));
        }
        let h = self.w.cfg.dim;
        let vocab = self.w.cfg.vocab_size as i32;
        let chunk_cap = self.sc.max_t;

        let mut ids = Vec::new();
        let mut pos = Vec::new();
        let mut slots = Vec::new();
        let mut tok_seq = Vec::new();
        let mut row_ends = Vec::new();
        let mut last_idx = Vec::with_capacity(b_cnt);
        let mut gather_hid = Vec::new();
        let mut max_kv = 0usize;
        let bt_refs: Vec<&[i32]> = reqs.iter().map(|r| r.block_table).collect();
        self.upload_block_tables(&bt_refs)?;

        let mut expect_off = 0usize;
        let is_contig = reqs.iter().all(|r| {
            let ok = r.start_pos == 0 && r.hidden_offset == expect_off;
            expect_off += r.prompt_tokens.len();
            ok
        });

        let hidden_src_ptr = if b_cnt == 1 {
            let r = &reqs[0];
            let total = r.prompt_tokens.len();
            let c_start = r.start_pos.max(total.saturating_sub(chunk_cap));
            let c_len = total - c_start;
            for &t in &r.prompt_tokens[c_start + 1..] {
                ids.push(t as i32);
            }
            ids.push(r.first_tok as i32);
            for i in 0..c_len {
                let p = c_start + i;
                pos.push(p as i32);
                slots.push((r.block_table[p >> 6] << 6) | ((p & 63) as i32));
                tok_seq.push(0i32);
                row_ends.push((p + 1) as i32);
            }
            last_idx.push((c_len - 1) as i32);
            max_kv = total;
            self.sc.target_hidden_save.ptr + (r.hidden_offset * h * 2) as u64
        } else {
            for (b, r) in reqs.iter().enumerate() {
                let total = r.prompt_tokens.len();
                let c_start = r.start_pos.max(total.saturating_sub(chunk_cap));
                let c_len = total - c_start;
                for &t in &r.prompt_tokens[c_start + 1..] {
                    ids.push(t as i32);
                }
                ids.push(r.first_tok as i32);
                for i in 0..c_len {
                    let p = c_start + i;
                    pos.push(p as i32);
                    slots.push((r.block_table[p >> 6] << 6) | ((p & 63) as i32));
                    tok_seq.push(b as i32);
                    row_ends.push((p + 1) as i32);
                    if !is_contig {
                        gather_hid.push((r.hidden_offset + i) as i32);
                    }
                }
                last_idx.push((ids.len() - 1) as i32);
                max_kv = max_kv.max(total);
            }
            if is_contig {
                self.sc.target_hidden_save.ptr
            } else {
                self.upload_i32_slice(self.sc.batch_gather_idx_i32.ptr, &gather_hid)?;
                self.k.check("pmtp_pf_gather_hid", unsafe {
                    (self.k.gather_rows_bf16)(
                        self.sc.new_streams.ptr,
                        self.sc.target_hidden_save.ptr,
                        self.sc.batch_gather_idx_i32.ptr,
                        ids.len() as i32,
                        h as i32,
                        self.stream,
                    )
                })?;
                self.sc.new_streams.ptr
            }
        };
        let total_toks = ids.len();
        self.upload_i32_slice(self.sc.ids_i32.ptr, &ids)?;
        self.upload_i32_slice(self.sc.pos_i32.ptr, &pos)?;
        self.upload_i32_slice(self.sc.batch_slots_i32.ptr, &slots)?;
        self.upload_i32_slice(self.sc.batch_tok_seq_i32.ptr, &tok_seq)?;
        self.upload_i32_slice(self.sc.idx_row_ends.ptr, &row_ends)?;
        self.upload_i32_slice(self.sc.batch_gather_idx_i32.ptr, &last_idx)?;

        let last_only = b_cnt == 1 && total_toks > 1;
        unsafe {
            self.enqueue_mtp_body_paged(
                &*mtp,
                self.sc.ids_i32.ptr,
                self.sc.pos_i32.ptr,
                self.sc.batch_slots_i32.ptr,
                self.sc.batch_tok_seq_i32.ptr,
                self.sc.idx_row_ends.ptr,
                hidden_src_ptr,
                total_toks,
                max_kv,
                true,
                last_only,
            )?;
        }
        let h_in_dst = self.sc.batch_mtp_h_in.ptr + (base_req_state * h * 2) as u64;
        if last_only {
            self.drv
                .dtod(h_in_dst, self.sc.mtp_h_out.ptr, h * 2, self.stream)?;
        } else {
            self.k.check("pmtp_pf_gather_last", unsafe {
                (self.k.gather_rows_bf16)(
                    h_in_dst,
                    self.sc.mtp_h_out.ptr,
                    self.sc.batch_gather_idx_i32.ptr,
                    b_cnt as i32,
                    h as i32,
                    self.stream,
                )
            })?;
        }

        // Stage screened params for `draft_step = 0` at `req_state = base_req_state + b`.
        let mut idx_map_i64 = vec![0i64; b_cnt];
        let mut allow_sparse = vec![0u8; b_cnt];
        let mut temps = vec![0.0f32; b_cnt];
        let mut min_ps = vec![0.0f32; b_cnt];
        let mut seeds = vec![0i64; b_cnt];
        let mut dpos = vec![0i64; b_cnt];
        for (b, r) in reqs.iter().enumerate() {
            idx_map_i64[b] = (base_req_state + b) as i64;
            allow_sparse[b] = u8::from(r.temperature > 0.0 && r.min_p > 0.0);
            temps[b] = r.temperature;
            min_ps[b] = r.min_p;
            seeds[b] = r.seed;
            dpos[b] = r.prompt_tokens.len() as i64;
        }
        let sb = self.sc.batch_scr_params.ptr;
        let br = base_req_state as u64;
        self.upload_bytes(sb + BSCR_OFF_IDX_MAP_I64, as_bytes(&idx_map_i64))?;
        self.drv.htod(
            sb + BSCR_OFF_ALLOW_SPARSE_U8 + br,
            &allow_sparse,
            self.stream,
        )?;
        self.upload_bytes(sb + BSCR_OFF_TEMP_F32 + br * 4, as_bytes(&temps))?;
        self.upload_bytes(sb + BSCR_OFF_MIN_P_F32 + br * 4, as_bytes(&min_ps))?;
        self.upload_bytes(sb + BSCR_OFF_SEEDS_I64 + br * 8, as_bytes(&seeds))?;
        self.upload_bytes(sb + BSCR_OFF_DRAFT_POS_I64, as_bytes(&dpos))?;
        self.upload_bytes(sb + BSCR_OFF_DRAFT_STEP_I64, &0i64.to_le_bytes())?;

        unsafe {
            self.k.check(
                "pmtp_pf_had1bit_draft",
                (self.k.had1bit_sparse_draft)(
                    h_in_dst,
                    out_w,
                    (*scr).w_had1bit.ptr,
                    (*scr).w_had1bit_alpha.ptr,
                    sb + BSCR_OFF_IDX_MAP_I64,
                    sb + BSCR_OFF_ALLOW_SPARSE_U8,
                    sb + BSCR_OFF_TEMP_F32,
                    sb + BSCR_OFF_MIN_P_F32,
                    sb + BSCR_OFF_SEEDS_I64,
                    sb + BSCR_OFF_DRAFT_POS_I64,
                    sb + BSCR_OFF_DRAFT_STEP_I64,
                    self.sc.scr_ub.ptr,
                    self.sc.scr_meta.ptr,
                    self.sc.scr_cand_ids.ptr,
                    self.sc.scr_cand_logits.ptr,
                    self.sc.draft_cand_cnt.ptr,
                    self.sc.draft_cand_ids.ptr,
                    self.sc.draft_cand_probs.ptr,
                    sb + BSCR_OFF_OUT_DRAFT_TOK_I64,
                    b_cnt as i32,
                    vocab,
                    h as i32,
                    MAX_SPEC_K as i32,
                    1,
                    5.5,
                    2.5,
                    self.stream,
                ),
            )?;
        }
        let nbytes = b_cnt * 8;
        self.drv.dtoh(
            &mut self.pin_out.as_mut_slice()[..nbytes],
            sb + BSCR_OFF_OUT_DRAFT_TOK_I64,
            self.stream,
        )?;
        self.done_waiter.record_and_wait(self.stream, SPIN_LIMIT_US)?;
        let ob = self.pin_out.as_slice();
        Ok((0..b_cnt)
            .map(|b| i64::from_le_bytes(ob[b * 8..b * 8 + 8].try_into().unwrap()) as u32)
            .collect())
    }

    fn upload_bytes(&self, dst: u64, data: &[u8]) -> Result<(), String> {
        self.drv.htod(dst, data, self.stream)
    }

    /// Execute one batched paged decode or speculative draft+verify step across `B` sequences!
    ///
    /// Supports:
    /// - `k == 0`: pure batched decode (`M = B`, zero MTP overhead, bucket CUDA-graphed!)
    /// - `k >= 1`: `k - 1` batched MTP drafts + `M = B * (k + 1)` batched target verify +
    ///   exact lossless screened LM head verification inside ONE bucket CUDA graph launch!
    pub fn forward_decode_paged_batch(
        &mut self,
        batch: &PagedDecodeBatch<'_>,
    ) -> Result<Vec<PagedDecodeOut>, String> {
        const PIN_OFF: usize = 4096;
        const OFF_IDS: usize = PIN_OFF + BM_OFF_IDS as usize;
        const OFF_POS: usize = PIN_OFF + BM_OFF_POS as usize;
        const OFF_SLOTS: usize = PIN_OFF + BM_OFF_SLOTS as usize;
        const OFF_TOK_SEQ: usize = PIN_OFF + BM_OFF_TOK_SEQ as usize;
        const OFF_ROW_ENDS: usize = PIN_OFF + BM_OFF_ROW_ENDS as usize;
        const OFF_QSL: usize = PIN_OFF + BM_OFF_QSL as usize;
        const OFF_PREV_SLOTS: usize = PIN_OFF + BM_OFF_PREV_SLOTS as usize;
        const OFF_DST_SLOTS: usize = PIN_OFF + BM_OFF_DST_SLOTS as usize;
        const OFF_HAS_INIT: usize = PIN_OFF + BM_OFF_HAS_INIT as usize;
        const OFF_MTP_IDS: usize = PIN_OFF + BM_OFF_MTP_IDS as usize;
        const OFF_MTP_POS: usize = PIN_OFF + BM_OFF_MTP_POS as usize;
        const OFF_MTP_SLOTS: usize = PIN_OFF + BM_OFF_MTP_SLOTS as usize;
        const OFF_MTP_TOK_SEQ: usize = PIN_OFF + BM_OFF_MTP_TOK_SEQ as usize;
        const OFF_STAGE_BCNT: usize = PIN_OFF + BM_OFF_STAGE_BCNT as usize;
        const META_DMA_BYTES: usize = BM_OFF_STAGE_BCNT as usize + 4; // 3,668 B

        let b_cnt = batch.seqs.len();
        if b_cnt == 0 {
            return Ok(Vec::new());
        }
        let k = batch.k;
        let stride = k + 1;
        let m_real = b_cnt * stride;
        if b_cnt > MAX_BATCH_SEQS || m_real > MAX_BATCH_M {
            return Err(format!("batch too large B={b_cnt} k={k} M={m_real}"));
        }
        let h = self.w.cfg.dim;
        let vocab = self.w.cfg.vocab_size as i32;
        let sb = self.sc.batch_scr_params.ptr;
        let bm = self.sc.batch_meta_dev.ptr;
        let bm_ptrs = BatchMetaPtrs {
            ids: bm + BM_OFF_IDS,
            pos: bm + BM_OFF_POS,
            slots: bm + BM_OFF_SLOTS,
            tok_seq: bm + BM_OFF_TOK_SEQ,
            row_ends: bm + BM_OFF_ROW_ENDS,
            qsl: bm + BM_OFF_QSL,
            prev_slot: bm + BM_OFF_PREV_SLOTS,
            dst_slots: bm + BM_OFF_DST_SLOTS,
            has_init: bm + BM_OFF_HAS_INIT,
        };
        let mtp_ids_ptr = bm + BM_OFF_MTP_IDS;
        let mtp_pos_ptr = bm + BM_OFF_MTP_POS;
        let mtp_slots_ptr = bm + BM_OFF_MTP_SLOTS;
        let mtp_tok_seq_ptr = bm + BM_OFF_MTP_TOK_SEQ;
        let all_greedy = batch.all_greedy;
        let use_block_verif = batch.use_block_verif && !all_greedy && k >= 1;
        let use_screened = self.w.screened_lm_head.is_some() && batch.all_screened;

        let mut max_seq_kv = 0usize;
        for s in batch.seqs {
            max_seq_kv = max_seq_kv.max(s.target_pos + stride);
        }
        let idx_topk = self.w.cfg.dsa.topk;
        let ctx_bucket: u8 = if max_seq_kv <= idx_topk {
            0
        } else if max_seq_kv <= 8192 {
            1
        } else if max_seq_kv <= 32768 {
            2
        } else if max_seq_kv <= 131072 {
            3
        } else {
            4
        };
        let graph_seq_kv = match ctx_bucket {
            0 => max_seq_kv,
            1 => 8192,
            2 => 32768,
            3 => 131072,
            _ => self.kv.max_seq_len.max(max_seq_kv),
        };
        let can_graph = use_screened && !self.graph_disabled && ctx_bucket <= 3;
        let b_pad = if can_graph {
            batch_bucket(b_cnt, stride)
        } else {
            b_cnt
        };
        let m_pad = b_pad * stride;

        if batch.upload_bt {
            let bt_refs: Vec<&[i32]> = batch.seqs.iter().map(|s| s.block_table).collect();
            self.upload_block_tables(&bt_refs)?;
        }

        // Stage ALL metadata into disjoint pinned slices (zero heap Vec allocs, 1 DMA for scr params!).
        {
            let p = self.pin_in.as_mut_slice();
            write_t::<i32>(p, OFF_QSL, 0, 0);
            write_t::<i32>(p, BSCR_OFF_CU_LOGITS_I32 as usize, 0, 0);
            for (b, s) in batch.seqs.iter().enumerate() {
                let base = b * stride;
                write_t::<i32>(p, OFF_IDS, base, s.last_tok as i32);
                for t in 1..stride {
                    write_t::<i32>(
                        p,
                        OFF_IDS,
                        base + t,
                        if t == 1 { s.draft_0 as i32 } else { 0 },
                    );
                }
                for t in 0..stride {
                    let pos_t = s.target_pos + t;
                    write_t::<i32>(p, OFF_POS, base + t, pos_t as i32);
                    let slot = (s.block_table[pos_t >> 6] << 6) | ((pos_t & 63) as i32);
                    write_t::<i32>(p, OFF_SLOTS, base + t, slot);
                    write_t::<i32>(p, OFF_TOK_SEQ, base + t, b as i32);
                    write_t::<i32>(p, OFF_ROW_ENDS, base + t, (pos_t + 1) as i32);
                    write_t::<i32>(p, OFF_DST_SLOTS, base + t, s.dst_slots[t]);
                    write_t::<i32>(p, BSCR_OFF_EXP_IDX_I32 as usize, base + t, b as i32);
                    write_t::<i64>(p, BSCR_OFF_VERIFY_POS_I64 as usize, base + t, pos_t as i64);
                }
                let qend = (base + stride) as i32;
                write_t::<i32>(p, OFF_QSL, b + 1, qend);
                write_t::<i32>(p, BSCR_OFF_CU_LOGITS_I32 as usize, b + 1, qend);
                write_t::<i32>(p, OFF_PREV_SLOTS, b, s.dst_slots[0]);
                write_t::<u8>(p, OFF_HAS_INIT, b, u8::from(s.target_pos > 0));
                write_t::<i32>(p, BSCR_OFF_IDX_MAP_I32 as usize, b, b as i32);
                write_t::<i64>(p, BSCR_OFF_IDX_MAP_I64 as usize, b, b as i64);
                write_t::<i32>(p, BSCR_OFF_PREFILL_LEN_I32 as usize, b, 0);
                write_t::<u8>(
                    p,
                    BSCR_OFF_ALLOW_SPARSE_U8 as usize,
                    b,
                    u8::from(s.temperature > 0.0 && s.min_p > 0.0),
                );
                write_t::<f32>(p, BSCR_OFF_TEMP_F32 as usize, b, s.temperature);
                write_t::<f32>(p, BSCR_OFF_MIN_P_F32 as usize, b, s.min_p);
                write_t::<i64>(p, BSCR_OFF_SEEDS_I64 as usize, b, s.seed);
                let mp = s.target_pos;
                write_t::<i32>(p, OFF_MTP_IDS, b, s.draft_0 as i32);
                write_t::<i32>(p, OFF_MTP_POS, b, mp as i32);
                write_t::<i32>(
                    p,
                    OFF_MTP_SLOTS,
                    b,
                    (s.block_table[mp >> 6] << 6) | ((mp & 63) as i32),
                );
                write_t::<i32>(p, OFF_MTP_TOK_SEQ, b, b as i32);
                write_t::<i64>(p, BSCR_OFF_DRAFT_POS_I64 as usize, b, (mp + 1) as i64);
            }
            // Safe dummy padding for `b in b_cnt..b_pad` (ZERO KV/indexer/GDP/draft/verify side effects!).
            let real_qend = (b_cnt * stride) as i32;
            for b in b_cnt..b_pad {
                let base = b * stride;
                for t in 0..stride {
                    write_t::<i32>(p, OFF_IDS, base + t, 0);
                    write_t::<i32>(p, OFF_POS, base + t, -1);
                    write_t::<i32>(p, OFF_SLOTS, base + t, -1);
                    write_t::<i32>(p, OFF_TOK_SEQ, base + t, 0);
                    write_t::<i32>(p, OFF_ROW_ENDS, base + t, 0);
                    write_t::<i32>(p, OFF_DST_SLOTS, base + t, -1);
                    write_t::<i32>(p, BSCR_OFF_EXP_IDX_I32 as usize, base + t, b as i32);
                    write_t::<i64>(p, BSCR_OFF_VERIFY_POS_I64 as usize, base + t, 0);
                }
                write_t::<i32>(p, OFF_QSL, b + 1, real_qend);
                write_t::<i32>(
                    p,
                    BSCR_OFF_CU_LOGITS_I32 as usize,
                    b + 1,
                    (base + stride) as i32,
                );
                write_t::<i32>(p, OFF_PREV_SLOTS, b, -1);
                write_t::<u8>(p, OFF_HAS_INIT, b, 0);
                write_t::<i32>(p, BSCR_OFF_IDX_MAP_I32 as usize, b, b as i32);
                write_t::<i64>(p, BSCR_OFF_IDX_MAP_I64 as usize, b, -1);
                write_t::<i32>(p, BSCR_OFF_PREFILL_LEN_I32 as usize, b, 1_000_000);
                write_t::<u8>(p, BSCR_OFF_ALLOW_SPARSE_U8 as usize, b, 0);
                write_t::<f32>(p, BSCR_OFF_TEMP_F32 as usize, b, 1.0);
                write_t::<f32>(p, BSCR_OFF_MIN_P_F32 as usize, b, 0.005);
                write_t::<i64>(p, BSCR_OFF_SEEDS_I64 as usize, b, 0);
                write_t::<i32>(p, OFF_MTP_IDS, b, 0);
                write_t::<i32>(p, OFF_MTP_POS, b, -1);
                write_t::<i32>(p, OFF_MTP_SLOTS, b, -1);
                write_t::<i32>(p, OFF_MTP_TOK_SEQ, b, 0);
                write_t::<i64>(p, BSCR_OFF_DRAFT_POS_I64 as usize, b, 0);
            }
            write_t::<i64>(p, BSCR_OFF_DRAFT_STEP_I64 as usize, 0, 1);
            write_t::<i32>(
                p,
                OFF_STAGE_BCNT,
                0,
                if batch.use_dev_draft0 && k >= 1 {
                    b_cnt as i32
                } else {
                    0
                },
            );
        }

        // ONLY 2 contiguous pinned DMAs (down from 15 separate WDDM htod calls!).
        let ps = self.pin_in.as_slice();
        self.drv.htod(sb, &ps[0..3672], self.stream)?;
        self.drv
            .htod(bm, &ps[PIN_OFF..PIN_OFF + META_DMA_BYTES], self.stream)?;

        let enqueue_body = |this: &Self| -> Result<(), String> {
            // Graphed zero-host-sync GPU-resident `draft_0` staging from prior MTP update!
            if k >= 1 {
                this.k.check("stage_batch_draft0_from_dev", unsafe {
                    (this.k.stage_batch_draft0_from_dev)(
                        bm_ptrs.ids,
                        bm + BM_OFF_STAGE_BCNT,
                        if k > 1 { mtp_ids_ptr } else { 0 },
                        sb + BSCR_OFF_OUT_DRAFT_TOK_I64,
                        b_pad as i32,
                        stride as i32,
                        this.stream,
                    )
                })?;
            }
            if k > 1 {
                let mtp = this.w.mtp.as_ref().expect("mtp");
                let scr = this.w.screened_lm_head.as_ref().expect("screened");
                let out_w = this.w.output_weight.as_ref().expect("raw out w").ptr;
                for s in 1..k {
                    this.enqueue_mtp_body_paged(
                        mtp,
                        mtp_ids_ptr,
                        mtp_pos_ptr,
                        mtp_slots_ptr,
                        mtp_tok_seq_ptr,
                        bm_ptrs.row_ends,
                        this.sc.batch_mtp_h_in.ptr,
                        b_pad,
                        if can_graph {
                            graph_seq_kv
                        } else {
                            (max_seq_kv + 3) & !3
                        },
                        false,
                        false,
                    )?;
                    this.drv.dtod(
                        this.sc.batch_mtp_h_in.ptr,
                        this.sc.mtp_h_out.ptr,
                        b_pad * h * 2,
                        this.stream,
                    )?;
                    this.k.check("pbatch_had1bit_draft", unsafe {
                        (this.k.had1bit_sparse_draft)(
                            this.sc.batch_mtp_h_in.ptr,
                            out_w,
                            scr.w_had1bit.ptr,
                            scr.w_had1bit_alpha.ptr,
                            sb + BSCR_OFF_IDX_MAP_I64,
                            sb + BSCR_OFF_ALLOW_SPARSE_U8,
                            sb + BSCR_OFF_TEMP_F32,
                            sb + BSCR_OFF_MIN_P_F32,
                            sb + BSCR_OFF_SEEDS_I64,
                            sb + BSCR_OFF_DRAFT_POS_I64,
                            sb + BSCR_OFF_DRAFT_STEP_I64,
                            this.sc.scr_ub.ptr,
                            this.sc.scr_meta.ptr,
                            this.sc.scr_cand_ids.ptr,
                            this.sc.scr_cand_logits.ptr,
                            this.sc.draft_cand_cnt.ptr,
                            this.sc.draft_cand_ids.ptr,
                            this.sc.draft_cand_probs.ptr,
                            sb + BSCR_OFF_OUT_DRAFT_TOK_I64,
                            b_pad as i32,
                            vocab,
                            h as i32,
                            MAX_SPEC_K as i32,
                            1,
                            5.5,
                            2.5,
                            this.stream,
                        )
                    })?;
                    this.k.check("pbatch_mtp_advance", unsafe {
                        (this.k.mtp_advance_draft_slot_batched)(
                            mtp_ids_ptr,
                            mtp_pos_ptr,
                            mtp_slots_ptr,
                            bm_ptrs.ids,
                            sb + BSCR_OFF_DRAFT_POS_I64,
                            sb + BSCR_OFF_DRAFT_STEP_I64,
                            sb + BSCR_OFF_OUT_DRAFT_TOK_I64,
                            this.sc.batch_block_tables_i32.ptr,
                            MAX_BLOCKS_PER_SEQ as i32,
                            b_pad as i32,
                            stride as i32,
                            s as i32,
                            this.stream,
                        )
                    })?;
                }
            }
            this.enqueue_forward_body_paged(
                m_pad,
                b_pad,
                stride,
                false,
                if can_graph { graph_seq_kv } else { max_seq_kv },
                0,
                bm_ptrs,
                None,
            )?;
            if k >= 1 {
                this.drv.dtod(
                    this.sc.target_hidden_save.ptr,
                    this.sc.norm_x.ptr,
                    m_pad * h * 2,
                    this.stream,
                )?;
            }
            if use_screened {
                let scr = this.w.screened_lm_head.as_ref().expect("screened");
                let out_w = this.w.output_weight.as_ref().expect("raw out w").ptr;
                if all_greedy {
                    this.k.check("pbatch_scr_argmax", unsafe {
                        (this.k.screened_lm_head_argmax)(
                            this.sc.norm_x.ptr,
                            out_w,
                            scr.w_q8.ptr,
                            scr.w_scale_g32.ptr,
                            scr.w_res_norm_g32.ptr,
                            scr.w_q8_norm_g32.ptr,
                            scr.w_q6_lo.ptr,
                            scr.w_q6_hi.ptr,
                            scr.w_scale_g64.ptr,
                            scr.w_res_norm_int6.ptr,
                            this.sc.scr_ub.ptr,
                            this.sc.scr_meta.ptr,
                            this.sc.scr_cand_ids.ptr,
                            this.sc.scr_xq8.ptr,
                            this.sc.scr_xs.ptr,
                            this.sc.scr_xrn.ptr,
                            sb + BSCR_OFF_OUT_SAMPLED_I64,
                            sb + BSCR_OFF_OUT_ARGMAX_VALS_F32,
                            m_pad as i32,
                            vocab,
                            h as i32,
                            this.stream,
                        )
                    })?;
                } else {
                    let dc_cnt = if k >= 1 {
                        this.sc.draft_cand_cnt.ptr
                    } else {
                        0
                    };
                    let dc_ids = if k >= 1 {
                        this.sc.draft_cand_ids.ptr
                    } else {
                        0
                    };
                    let dc_pr = if k >= 1 {
                        this.sc.draft_cand_probs.ptr
                    } else {
                        0
                    };
                    let q_dense = if k >= 1 { this.sc.scr_q_dense.ptr } else { 0 };
                    this.k.check("pbatch_scr_minp_verify", unsafe {
                        (this.k.screened_lm_head_minp_verify)(
                            this.sc.norm_x.ptr,
                            out_w,
                            scr.w_q8.ptr,
                            scr.w_scale_g32.ptr,
                            scr.w_res_norm_g32.ptr,
                            scr.w_q8_norm_g32.ptr,
                            scr.w_q6_lo.ptr,
                            scr.w_q6_hi.ptr,
                            scr.w_scale_g64.ptr,
                            scr.w_res_norm_int6.ptr,
                            sb + BSCR_OFF_EXP_IDX_I32,
                            sb + BSCR_OFF_TEMP_F32,
                            sb + BSCR_OFF_MIN_P_F32,
                            sb + BSCR_OFF_SEEDS_I64,
                            sb + BSCR_OFF_VERIFY_POS_I64,
                            bm_ptrs.ids,
                            sb + BSCR_OFF_CU_LOGITS_I32,
                            sb + BSCR_OFF_IDX_MAP_I32,
                            sb + BSCR_OFF_PREFILL_LEN_I32,
                            MAX_SPEC_K as i32,
                            dc_cnt,
                            dc_ids,
                            dc_pr,
                            q_dense,
                            i32::from(use_block_verif),
                            this.sc.scr_ub.ptr,
                            this.sc.scr_meta.ptr,
                            this.sc.scr_cand_ids.ptr,
                            this.sc.scr_cand_logits.ptr,
                            this.sc.scr_xq8.ptr,
                            this.sc.scr_xs.ptr,
                            this.sc.scr_xrn.ptr,
                            sb + BSCR_OFF_OUT_SAMPLED_I64,
                            sb + BSCR_OFF_OUT_NUM_SAMPLED_I32,
                            m_pad as i32,
                            b_pad as i32,
                            vocab,
                            h as i32,
                            this.stream,
                        )
                    })?;
                }
            } else {
                this.lm_head_batched(this.sc.norm_x.ptr, m_pad as i32, vocab, h as i32)?;
                this.k.check("pbatch_sample_filter", unsafe {
                    (this.k.sample_filter_f32_batched)(
                        this.sc.filter_out_dev.ptr,
                        this.sc.filter_ws_max.ptr,
                        this.sc.filter_ws_idx.ptr,
                        this.sc.lm_logits_f32.ptr,
                        m_pad as i32,
                        vocab,
                        if batch.seqs[0].temperature <= 0.0 {
                            1.0
                        } else {
                            1.0 / batch.seqs[0].temperature
                        },
                        if batch.seqs[0].temperature <= 0.0 {
                            0.0
                        } else {
                            batch.seqs[0].min_p.max(f32::MIN_POSITIVE).ln()
                        },
                        this.stream,
                    )
                })?;
            }
            Ok(())
        };

        let long_ctx = b_pad <= 8 && max_seq_kv >= 320;
        let mqa_splits = if !long_ctx {
            1
        } else if b_pad == 1 {
            16
        } else if b_pad == 2 {
            12
        } else if b_pad <= 4 {
            8
        } else {
            4
        };
        let mut launched_graph = false;
        if can_graph {
            let key = (b_pad, k, all_greedy, use_block_verif, long_ctx, ctx_bucket);
            if !batch.skip_graph_capture
                && !self.batch_decode_graphs.contains_key(&key)
                && self.batch_decode_graphs.len() < 192
                && self.drv.begin_capture(self.stream).is_ok()
            {
                unsafe {
                    let _ = (self.k.set_mqa_splits_override)(mqa_splits);
                }
                let body_res = enqueue_body(self);
                unsafe {
                    let _ = (self.k.set_mqa_splits_override)(0);
                }
                let end_res = self.drv.end_capture_instantiate(self.stream);
                match (body_res, end_res) {
                    (Ok(()), Ok(exec)) => {
                        eprintln!("[aiko-infer] Captured BATCHED CUDA graph (B_pad={b_pad}, k={k}, M={m_pad}, greedy={all_greedy}, long_ctx={long_ctx}, ctx_b={ctx_bucket})");
                        self.batch_decode_graphs.insert(key, exec);
                    }
                    (e1, e2) => {
                        eprintln!(
                            "[aiko-infer] Batched graph B_pad={b_pad} k={k} skipped ({:?}/{:?})",
                            e1.err(),
                            e2.err()
                        );
                    }
                }
            }
            if let Some(exec) = self.batch_decode_graphs.get(&key) {
                exec.launch(self.stream)?;
                launched_graph = true;
            }
        }
        if !launched_graph {
            unsafe {
                let _ = (self.k.set_mqa_splits_override)(mqa_splits);
            }
            let r = enqueue_body(self);
            unsafe {
                let _ = (self.k.set_mqa_splits_override)(0);
            }
            r?;
        }

        if use_screened {
            if all_greedy {
                let s_bytes = m_real * 8;
                let v_bytes = if k >= 1 { m_real * 4 } else { 0 };
                self.drv.dtoh(
                    &mut self.pin_out.as_mut_slice()[..s_bytes],
                    sb + BSCR_OFF_OUT_SAMPLED_I64,
                    self.stream,
                )?;
                if v_bytes > 0 {
                    self.drv.dtoh(
                        &mut self.pin_out.as_mut_slice()[s_bytes..s_bytes + v_bytes],
                        bm_ptrs.ids,
                        self.stream,
                    )?;
                }
                self.done_waiter.record_and_wait(self.stream, SPIN_LIMIT_US)?;
                let ob = self.pin_out.as_slice();
                let mut outs = Vec::with_capacity(b_cnt);
                for b in 0..b_cnt {
                    let base = b * stride;
                    let mut emitted = Vec::with_capacity(stride);
                    let mut acc = 0usize;
                    for t in 0..k {
                        let target_tok = i64::from_le_bytes(
                            ob[(base + t) * 8..(base + t) * 8 + 8].try_into().unwrap(),
                        ) as u32;
                        let draft_tok = i32::from_le_bytes(
                            ob[s_bytes + (base + t + 1) * 4..s_bytes + (base + t + 1) * 4 + 4]
                                .try_into()
                                .unwrap(),
                        ) as u32;
                        emitted.push(target_tok);
                        if target_tok == draft_tok {
                            acc += 1;
                        } else {
                            break;
                        }
                    }
                    if acc == k {
                        let bonus = i64::from_le_bytes(
                            ob[(base + k) * 8..(base + k) * 8 + 8].try_into().unwrap(),
                        ) as u32;
                        emitted.push(bonus);
                    }
                    outs.push(PagedDecodeOut {
                        emitted,
                        num_accepted: acc,
                        filtered_fallback: None,
                    });
                }
                Ok(outs)
            } else {
                let out_stride = MAX_SPEC_K + 1;
                let total_bytes = 256 + b_cnt * out_stride * 8;
                self.drv.dtoh(
                    &mut self.pin_out.as_mut_slice()[..total_bytes],
                    sb + BSCR_OFF_OUT_NUM_SAMPLED_I32,
                    self.stream,
                )?;
                self.done_waiter.record_and_wait(self.stream, SPIN_LIMIT_US)?;
                let ob = self.pin_out.as_slice();
                let mut outs = Vec::with_capacity(b_cnt);
                for b in 0..b_cnt {
                    let ns = (i32::from_le_bytes(ob[b * 4..b * 4 + 4].try_into().unwrap())
                        as usize)
                        .clamp(1, stride);
                    let mut emitted = Vec::with_capacity(ns);
                    for t in 0..ns {
                        let off = 256 + (b * out_stride + t) * 8;
                        emitted
                            .push(i64::from_le_bytes(ob[off..off + 8].try_into().unwrap()) as u32);
                    }
                    outs.push(PagedDecodeOut {
                        emitted,
                        num_accepted: ns - 1,
                        filtered_fallback: None,
                    });
                }
                Ok(outs)
            }
        } else {
            let filters = self.read_filtered_batch(b_cnt)?;
            Ok(filters
                .into_iter()
                .map(|f| PagedDecodeOut {
                    emitted: Vec::new(),
                    num_accepted: 0,
                    filtered_fallback: f,
                })
                .collect())
        }
    }

    /// Launch bucket-graphed, 2-DMA pinned-staged packed MTP update asynchronously on `self.stream`
    /// with ZERO host sync! Next `forward_decode_paged_batch` reads `out_draft_tok_i64` directly
    /// on the GPU via `aiko_stage_batch_draft0_from_dev`.
    pub fn launch_mtp_update_paged_batch(
        &mut self,
        updates: &[PagedMtpUpdate<'_>],
        verify_stride: usize,
        upload_bt: bool,
    ) -> Result<(), String> {
        const PIN_SCR_BASE: usize = 8192;
        const PIN_OFF: usize = 12288;
        const OFF_IDS: usize = PIN_OFF + BM_OFF_IDS as usize;
        const OFF_POS: usize = PIN_OFF + BM_OFF_POS as usize;
        const OFF_SLOTS: usize = PIN_OFF + BM_OFF_SLOTS as usize;
        const OFF_TOK_SEQ: usize = PIN_OFF + BM_OFF_TOK_SEQ as usize;
        const OFF_ROW_ENDS: usize = PIN_OFF + BM_OFF_ROW_ENDS as usize;
        const OFF_GATHER_HID: usize = PIN_OFF + BM_OFF_GATHER_HID as usize;
        const OFF_LAST_IDX: usize = PIN_OFF + BM_OFF_LAST_IDX as usize;
        const META_DMA_BYTES: usize = BM_OFF_LAST_IDX as usize + 256; // 3,664 B

        self.wait_aux_copy()?;
        let Some(ref mtp_ref) = self.w.mtp else {
            return Err("MTP not loaded".to_string());
        };
        let Some(ref scr_ref) = self.w.screened_lm_head else {
            return Err("screened LM head not initialized".to_string());
        };
        let mtp = mtp_ref as *const MtpWeights;
        let scr = scr_ref as *const crate::loader::ScreenedLmHeadWeights;
        let out_w = self.w.output_weight.as_ref().expect("raw out w").ptr;
        let b_cnt = updates.len();
        if b_cnt == 0 {
            return Ok(());
        }
        let h = self.w.cfg.dim;
        let vocab = self.w.cfg.vocab_size as i32;
        let sb = self.sc.batch_scr_params.ptr;
        let bm = self.sc.batch_meta_dev.ptr;

        let mut total_real = 0usize;
        let mut max_kv = 0usize;
        for u in updates {
            total_real += u.emitted.len();
            max_kv = max_kv.max(u.start_pos + u.emitted.len());
        }
        let idx_topk = self.w.cfg.dsa.topk;
        let ctx_bucket: u8 = if max_kv <= idx_topk {
            0
        } else if max_kv <= 8192 {
            1
        } else if max_kv <= 32768 {
            2
        } else if max_kv <= 131072 {
            3
        } else {
            4
        };
        let graph_seq_kv = match ctx_bucket {
            0 => max_kv,
            1 => 8192,
            2 => 32768,
            3 => 131072,
            _ => (max_kv + 3) & !3,
        };
        let can_graph = !self.graph_disabled && ctx_bucket <= 3;
        let b_pad = if can_graph {
            batch_bucket(b_cnt, verify_stride)
        } else {
            b_cnt
        };
        let m_upd_pad = if can_graph {
            if total_real <= 6 {
                total_real
            } else {
                (b_pad * verify_stride).max(total_real)
            }
        } else {
            total_real
        };
        if m_upd_pad > MAX_BATCH_M {
            return Err(format!(
                "mtp update overflow m_upd_pad={m_upd_pad} > {MAX_BATCH_M}"
            ));
        }

        if upload_bt {
            let bt_refs: Vec<&[i32]> = updates.iter().map(|u| u.block_table).collect();
            self.upload_block_tables(&bt_refs)?;
        }

        {
            let p = self.pin_in.as_mut_slice();
            let mut row = 0usize;
            for (b, u) in updates.iter().enumerate() {
                for (j, &tok) in u.emitted.iter().enumerate() {
                    let pos_j = u.start_pos + j;
                    write_t::<i32>(p, OFF_IDS, row, tok as i32);
                    write_t::<i32>(p, OFF_POS, row, pos_j as i32);
                    let slot = (u.block_table[pos_j >> 6] << 6) | ((pos_j & 63) as i32);
                    write_t::<i32>(p, OFF_SLOTS, row, slot);
                    write_t::<i32>(p, OFF_TOK_SEQ, row, b as i32);
                    write_t::<i32>(p, OFF_ROW_ENDS, row, (pos_j + 1) as i32);
                    write_t::<i32>(
                        p,
                        OFF_GATHER_HID,
                        row,
                        (u.verify_row_idx * verify_stride + j) as i32,
                    );
                    row += 1;
                }
                write_t::<i32>(p, OFF_LAST_IDX, b, (row - 1) as i32);
                write_t::<i64>(p, PIN_SCR_BASE + BSCR_OFF_IDX_MAP_I64 as usize, b, b as i64);
                write_t::<u8>(
                    p,
                    PIN_SCR_BASE + BSCR_OFF_ALLOW_SPARSE_U8 as usize,
                    b,
                    u8::from(u.temperature > 0.0 && u.min_p > 0.0),
                );
                write_t::<f32>(
                    p,
                    PIN_SCR_BASE + BSCR_OFF_TEMP_F32 as usize,
                    b,
                    u.temperature,
                );
                write_t::<f32>(p, PIN_SCR_BASE + BSCR_OFF_MIN_P_F32 as usize, b, u.min_p);
                write_t::<i64>(p, PIN_SCR_BASE + BSCR_OFF_SEEDS_I64 as usize, b, u.seed);
                write_t::<i64>(
                    p,
                    PIN_SCR_BASE + BSCR_OFF_DRAFT_POS_I64 as usize,
                    b,
                    (u.start_pos + u.emitted.len()) as i64,
                );
            }
            for r in row..m_upd_pad {
                write_t::<i32>(p, OFF_IDS, r, 0);
                write_t::<i32>(p, OFF_POS, r, -1);
                write_t::<i32>(p, OFF_SLOTS, r, -1);
                write_t::<i32>(p, OFF_TOK_SEQ, r, 0);
                write_t::<i32>(p, OFF_ROW_ENDS, r, 0);
                write_t::<i32>(p, OFF_GATHER_HID, r, -1);
            }
            for b in b_cnt..b_pad {
                write_t::<i32>(p, OFF_LAST_IDX, b, -1);
                write_t::<i64>(p, PIN_SCR_BASE + BSCR_OFF_IDX_MAP_I64 as usize, b, -1);
                write_t::<u8>(p, PIN_SCR_BASE + BSCR_OFF_ALLOW_SPARSE_U8 as usize, b, 0);
                write_t::<f32>(p, PIN_SCR_BASE + BSCR_OFF_TEMP_F32 as usize, b, 1.0);
                write_t::<f32>(p, PIN_SCR_BASE + BSCR_OFF_MIN_P_F32 as usize, b, 0.005);
                write_t::<i64>(p, PIN_SCR_BASE + BSCR_OFF_SEEDS_I64 as usize, b, 0);
                write_t::<i64>(p, PIN_SCR_BASE + BSCR_OFF_DRAFT_POS_I64 as usize, b, 0);
            }
            write_t::<i64>(p, PIN_SCR_BASE + BSCR_OFF_DRAFT_STEP_I64 as usize, 0, 0);
        }

        // ONLY 2 contiguous pinned DMAs (down from 8 separate WDDM htod calls!).
        let ps = self.pin_in.as_slice();
        self.drv
            .htod(sb, &ps[PIN_SCR_BASE..PIN_SCR_BASE + 3160], self.stream)?;
        self.drv
            .htod(bm, &ps[PIN_OFF..PIN_OFF + META_DMA_BYTES], self.stream)?;

        let enqueue_upd = |this: &Self| -> Result<(), String> {
            this.k.check("pmtp_upd_gather_hid", unsafe {
                (this.k.gather_rows_bf16)(
                    this.sc.new_streams.ptr,
                    this.sc.target_hidden_save.ptr,
                    bm + BM_OFF_GATHER_HID,
                    m_upd_pad as i32,
                    h as i32,
                    this.stream,
                )
            })?;
            unsafe {
                this.enqueue_mtp_body_paged(
                    &*mtp,
                    bm + BM_OFF_IDS,
                    bm + BM_OFF_POS,
                    bm + BM_OFF_SLOTS,
                    bm + BM_OFF_TOK_SEQ,
                    bm + BM_OFF_ROW_ENDS,
                    this.sc.new_streams.ptr,
                    m_upd_pad,
                    if can_graph {
                        graph_seq_kv
                    } else {
                        (max_kv + 3) & !3
                    },
                    false,
                    false,
                )?;
            }
            this.k.check("pmtp_upd_gather_last", unsafe {
                (this.k.gather_rows_bf16)(
                    this.sc.batch_mtp_h_in.ptr,
                    this.sc.mtp_h_out.ptr,
                    bm + BM_OFF_LAST_IDX,
                    b_pad as i32,
                    h as i32,
                    this.stream,
                )
            })?;
            unsafe {
                this.k.check(
                    "pmtp_upd_had1bit_draft",
                    (this.k.had1bit_sparse_draft)(
                        this.sc.batch_mtp_h_in.ptr,
                        out_w,
                        (*scr).w_had1bit.ptr,
                        (*scr).w_had1bit_alpha.ptr,
                        sb + BSCR_OFF_IDX_MAP_I64,
                        sb + BSCR_OFF_ALLOW_SPARSE_U8,
                        sb + BSCR_OFF_TEMP_F32,
                        sb + BSCR_OFF_MIN_P_F32,
                        sb + BSCR_OFF_SEEDS_I64,
                        sb + BSCR_OFF_DRAFT_POS_I64,
                        sb + BSCR_OFF_DRAFT_STEP_I64,
                        this.sc.scr_ub.ptr,
                        this.sc.scr_meta.ptr,
                        this.sc.scr_cand_ids.ptr,
                        this.sc.scr_cand_logits.ptr,
                        this.sc.draft_cand_cnt.ptr,
                        this.sc.draft_cand_ids.ptr,
                        this.sc.draft_cand_probs.ptr,
                        sb + BSCR_OFF_OUT_DRAFT_TOK_I64,
                        b_pad as i32,
                        vocab,
                        h as i32,
                        MAX_SPEC_K as i32,
                        1,
                        5.5,
                        2.5,
                        this.stream,
                    ),
                )
            }
        };

        let mqa_splits = if ctx_bucket == 0 {
            if max_kv >= 320 && b_pad <= 4 { 8 } else { 1 }
        } else if b_pad == 1 {
            16
        } else if b_pad <= 4 {
            8
        } else {
            4
        };
        let mut launched_graph = false;
        if can_graph {
            let key = (b_pad, verify_stride, m_upd_pad, ctx_bucket);
            if !self.batch_mtp_update_graphs.contains_key(&key)
                && self.batch_mtp_update_graphs.len() < 128
                && self.drv.begin_capture(self.stream).is_ok()
            {
                unsafe {
                    let _ = (self.k.set_mqa_splits_override)(mqa_splits);
                }
                let body_res = enqueue_upd(self);
                unsafe {
                    let _ = (self.k.set_mqa_splits_override)(0);
                }
                let end_res = self.drv.end_capture_instantiate(self.stream);
                match (body_res, end_res) {
                    (Ok(()), Ok(exec)) => {
                        eprintln!(
                                "[aiko-infer] Captured BATCHED MTP UPDATE CUDA graph (B_pad={b_pad}, stride={verify_stride}, M_upd={m_upd_pad}, ctx_b={ctx_bucket})"
                            );
                        self.batch_mtp_update_graphs.insert(key, exec);
                    }
                    (e1, e2) => {
                        eprintln!(
                                "[aiko-infer] Batched MTP update graph B_pad={b_pad} stride={verify_stride} skipped ({:?}/{:?})",
                                e1.err(),
                                e2.err()
                            );
                    }
                }
            }
            if let Some(exec) = self.batch_mtp_update_graphs.get(&key) {
                exec.launch(self.stream)?;
                launched_graph = true;
            }
        }
        if !launched_graph {
            unsafe {
                let _ = (self.k.set_mqa_splits_override)(mqa_splits);
            }
            let r = enqueue_upd(self);
            unsafe {
                let _ = (self.k.set_mqa_splits_override)(0);
            }
            r?;
        }
        Ok(())
    }

    /// Linear BS=1 prefill capturing exact 5-layer `block_readout` taps per chunk and
    /// immediately ingesting them into DFlash-2 context KV caches (`slot == pos`).
    pub fn forward_prefill_for_dflash2(
        &mut self,
        tokens: &[u32],
        inv_temp: f32,
        min_p_logit_cutoff: f32,
    ) -> Result<Option<AikoSampleFilterOut>, String> {
        let m = tokens.len();
        if m == 0 || m > self.kv.max_seq_len {
            return Err(format!(
                "invalid DFlash-2 prefill length {m} (max_seq_len={})",
                self.kv.max_seq_len
            ));
        }
        let df_max = self
            .dflash
            .as_ref()
            .ok_or_else(|| "DFlash-2 drafter is not loaded".to_string())?
            .total_kv_slots;
        if m > df_max {
            return Err(format!(
                "DFlash-2 prefill {m} exceeds df_max_ctx={df_max}"
            ));
        }
        let vocab = self.w.cfg.vocab_size as i32;
        let chunk_cap = self.sc.max_t;
        let mut offset = 0usize;
        let sidx_bytes: [u8; 4] = 0i32.to_le_bytes();

        while offset < m {
            let c_len = (m - offset).min(chunk_cap);
            let is_last = offset + c_len == m;
            let chunk_toks = &tokens[offset..offset + c_len];
            self.pf_ids.clear();
            self.pf_pos.clear();
            self.pf_row_ends.clear();
            for (i, &t) in chunk_toks.iter().enumerate() {
                self.pf_ids.push(t as i32);
                self.pf_pos.push((offset + i) as i32);
                self.pf_row_ends.push((offset + i + 1) as i32);
            }
            let qsl_bytes: [u8; 8] = unsafe { std::mem::transmute([0i32, c_len as i32]) };
            let has_init: [u8; 1] = [u8::from(offset > 0)];
            self.upload_pf_solo_meta_pinned(&qsl_bytes, &sidx_bytes, &has_init)?;
            if let Some(ref mut df) = self.dflash {
                df.tap_active = true;
                df.tap_row_offset = 0;
            }
            let res = self.enqueue_forward_body(c_len, offset, 0, is_last, false);
            if let Some(ref mut df) = self.dflash {
                df.tap_active = false;
            }
            res?;
            if let Some(ref df) = self.dflash {
                df.ingest_context(
                    &self.k,
                    self.sc.lt_ws.ptr,
                    self.sc.lt_ws.bytes as u64,
                    c_len,
                    self.sc.pos_i32.ptr,
                    self.sc.pos_i32.ptr,
                    self.stream,
                )?;
            }
            offset += c_len;
        }
        self.k.check("df2_pf_sample_filter_f32", unsafe {
            (self.k.sample_filter_f32)(
                self.sc.filter_out_dev.ptr,
                self.sc.filter_ws_max.ptr,
                self.sc.filter_ws_idx.ptr,
                self.sc.lm_logits_f32.ptr,
                vocab,
                inv_temp,
                min_p_logit_cutoff,
                self.stream,
            )
        })?;
        self.read_filtered_batch(1)?
            .into_iter()
            .next()
            .ok_or_else(|| "missing filtered output after DFlash-2 prefill".to_string())
    }

    /// Run one BS=1 DFlash-2 parallel block draft + exact target verify step (`M = 1 + K`).
    /// Returns `num_accepted` (`0..=K`) and populates `out_emitted` (`num_accepted + 1` tokens).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_dflash2_draft_and_verify_bs1(
        &mut self,
        anchor_tok: u32,
        target_pos: usize,
        prev_commit_slot: i32,
        dst_slots: &[i32],
        block_table: &[i32],
        temp: f32,
        min_p: f32,
        seed: u64,
        out_emitted: &mut Vec<u32>,
    ) -> Result<usize, String> {
        let out_w_ptr = self
            .w
            .output_weight
            .as_ref()
            .ok_or_else(|| "DFlash-2 requires raw BF16 output_weight".to_string())?
            .ptr;
        let mut df = self
            .dflash
            .take()
            .ok_or_else(|| "DFlash-2 drafter is not loaded".to_string())?;
        let blk = df.block_size();
        let k_steps = df.num_spec_tokens();
        let m = blk; // 1 + K
        let df_total = df.total_kv_slots;
        if target_pos + m > df_total || target_pos + m > self.kv.max_seq_len {
            self.dflash = Some(df);
            return Err(format!(
                "DFlash-2 context overflow: pos={target_pos} + m={m} > df={df_total}"
            ));
        }
        if dst_slots.len() < m {
            self.dflash = Some(df);
            return Err(format!(
                "DFlash-2 need {m} GDP slots, got {}",
                dst_slots.len()
            ));
        }

        // 1. Upload linear/paged block table & DFlash-2 query metadata.
        let bt_refs: [&[i32]; 1] = [block_table];
        self.upload_block_tables(&bt_refs)?;
        let mut q_pos = Vec::with_capacity(blk);
        let q_tok_seq = vec![0i32; blk];
        for i in 0..blk {
            q_pos.push((target_pos + i) as i32);
        }
        let draft_res = (|| -> Result<(), String> {
            df.upload_draft_meta_bs1_pinned(
                &self.drv,
                anchor_tok,
                target_pos,
                temp,
                seed,
                self.stream,
            )?;
            df.draft_block_bs1_graphed(
                &self.drv,
                &self.k,
                self.w.tok_embeddings.ptr,
                out_w_ptr,
                None,
                None,
                self.sc.lt_ws.ptr,
                self.sc.lt_ws.bytes as u64,
                target_pos,
                self.stream,
            )
        })();
        if let Err(e) = draft_res {
            self.dflash = Some(df);
            return Err(e);
        }

        // 2. Stage target verify batch_meta_dev (M = 1 + K) directly on GPU with ZERO host sync!
        let bmeta = self.sc.batch_meta_dev.ptr;
        let anchor_b = (anchor_tok as i32).to_le_bytes();
        let mut t_slots = Vec::with_capacity(m);
        let mut row_ends = Vec::with_capacity(m);
        for i in 0..m {
            let p = target_pos + i;
            t_slots.push((block_table[p >> 6] << 6) | ((p & 63) as i32));
            row_ends.push((p + 1) as i32);
        }
        let qsl = [0i32, m as i32];
        let prev_sl = [prev_commit_slot];
        let has_init = [u8::from(target_pos > 0)];
        self.drv.htod(bmeta + BM_OFF_IDS, &anchor_b, self.stream)?;
        self.drv.dtod(
            bmeta + BM_OFF_IDS + 4,
            df.draft_tokens_dev.ptr,
            k_steps * 4,
            self.stream,
        )?;
        self.drv.htod(bmeta + BM_OFF_POS, as_bytes(&q_pos), self.stream)?;
        self.drv.htod(bmeta + BM_OFF_SLOTS, as_bytes(&t_slots), self.stream)?;
        self.drv.htod(bmeta + BM_OFF_TOK_SEQ, as_bytes(&q_tok_seq), self.stream)?;
        self.drv.htod(bmeta + BM_OFF_ROW_ENDS, as_bytes(&row_ends), self.stream)?;
        self.drv.htod(bmeta + BM_OFF_QSL, as_bytes(&qsl), self.stream)?;
        self.drv.htod(bmeta + BM_OFF_PREV_SLOTS, as_bytes(&prev_sl), self.stream)?;
        self.drv.htod(bmeta + BM_OFF_DST_SLOTS, as_bytes(&dst_slots[..m]), self.stream)?;
        self.drv.htod(bmeta + BM_OFF_HAS_INIT, &has_init, self.stream)?;

        // 3. Target verify forward + LM head (CUDA-graph-cached per ctx_bucket!).
        let h = self.w.cfg.dim as i32;
        let vocab = self.w.cfg.vocab_size as i32;
        let use_ver_graph = !self.graph_disabled
            && std::env::var("AIKO_DFLASH2_GRAPH")
                .ok()
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(true);
        let max_seq_kv = target_pos + m;
        let idx_topk = self.w.cfg.dsa.topk;
        let ctx_bucket: u8 = if max_seq_kv <= idx_topk {
            0
        } else if max_seq_kv <= 8192 {
            1
        } else if max_seq_kv <= 32768 {
            2
        } else if max_seq_kv <= 131072 {
            3
        } else {
            4
        };
        let graph_seq_kv = match ctx_bucket {
            0 => max_seq_kv,
            1 => 8192,
            2 => 32768,
            3 => 131072,
            _ => max_seq_kv,
        };
        let meta_ptrs = BatchMetaPtrs {
            ids: bmeta + BM_OFF_IDS,
            pos: bmeta + BM_OFF_POS,
            slots: bmeta + BM_OFF_SLOTS,
            tok_seq: bmeta + BM_OFF_TOK_SEQ,
            row_ends: bmeta + BM_OFF_ROW_ENDS,
            qsl: bmeta + BM_OFF_QSL,
            prev_slot: bmeta + BM_OFF_PREV_SLOTS,
            dst_slots: bmeta + BM_OFF_DST_SLOTS,
            has_init: bmeta + BM_OFF_HAS_INIT,
        };
        self.dflash = Some(df);
        if use_ver_graph && ctx_bucket <= 3 {
            if let Some(g) = self.dflash_verify_graphs.get(&ctx_bucket) {
                g.launch(self.stream)?;
            } else {
                // Warmup once eagerly so cuBLASLt heuristics are cached before capture.
                if let Some(ref mut d) = self.dflash {
                    d.tap_active = true;
                    d.tap_row_offset = 0;
                }
                let warm_res = self.enqueue_forward_body_paged(
                    m,
                    1,
                    m,
                    false,
                    graph_seq_kv,
                    self.sc.batch_block_tables_i32.ptr,
                    meta_ptrs,
                    None,
                );
                if let Some(ref mut d) = self.dflash {
                    d.tap_active = false;
                }
                warm_res?;
                self.lm_head_batched(self.sc.norm_x.ptr, m as i32, vocab, h)?;
                self.drv.sync_stream(self.stream)?;

                if let Some(ref mut d) = self.dflash {
                    d.tap_active = true;
                    d.tap_row_offset = 0;
                }
                self.drv.begin_capture(self.stream)?;
                let cap_body = self.enqueue_forward_body_paged(
                    m,
                    1,
                    m,
                    false,
                    graph_seq_kv,
                    self.sc.batch_block_tables_i32.ptr,
                    meta_ptrs,
                    None,
                );
                let cap_lm = if cap_body.is_ok() {
                    self.lm_head_batched(self.sc.norm_x.ptr, m as i32, vocab, h)
                } else {
                    Ok(())
                };
                if let Some(ref mut d) = self.dflash {
                    d.tap_active = false;
                }
                let g = self.drv.end_capture_instantiate(self.stream)?;
                cap_body?;
                cap_lm?;
                self.dflash_verify_graphs.insert(ctx_bucket, g);
                eprintln!(
                    "[aiko-infer][DFlash-2] Captured target verify CUDA graph (M={m}, ctx_bucket={ctx_bucket}, graph_seq_kv={graph_seq_kv})"
                );
            }
        } else {
            if let Some(ref mut d) = self.dflash {
                d.tap_active = true;
                d.tap_row_offset = 0;
            }
            let ver_res = self.enqueue_forward_body_paged(
                m,
                1,
                m,
                false,
                max_seq_kv,
                self.sc.batch_block_tables_i32.ptr,
                meta_ptrs,
                None,
            );
            if let Some(ref mut d) = self.dflash {
                d.tap_active = false;
            }
            ver_res?;
            self.lm_head_batched(self.sc.norm_x.ptr, m as i32, vocab, h)?;
        }

        // 4. Exact lossless DFlash-2 block rejection sampling over target logits [M, V].
        let df_mut = self.dflash.as_mut().unwrap();
        let n_acc = df_mut.verify_block_sample_f32_sync(
            &self.drv,
            &self.k,
            self.sc.lm_logits_f32.ptr,
            k_steps,
            if temp <= 0.0 { 0.0 } else { temp },
            if temp <= 0.0 { 0.0 } else { min_p },
            seed,
            target_pos as i64,
            self.stream,
            out_emitted,
        )?;

        // 5. Commit valid accepted+bonus context taps `0..=n_acc` into DFlash-2 KV caches (CUDA-graphed!).
        df_mut.ingest_context_graphed(
            &self.drv,
            &self.k,
            self.sc.lt_ws.ptr,
            self.sc.lt_ws.bytes as u64,
            n_acc + 1,
            bmeta + BM_OFF_POS,
            bmeta + BM_OFF_POS,
            self.stream,
        )?;
        Ok(n_acc)
    }
}

#[inline]
fn batch_bucket(b_cnt: usize, stride: usize) -> usize {
    const BUCKETS: [usize; 10] = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64];
    for &b in &BUCKETS {
        if b >= b_cnt && b * stride <= MAX_BATCH_M {
            return b;
        }
    }
    (MAX_BATCH_M / stride.max(1)).max(b_cnt).min(MAX_BATCH_SEQS)
}

#[inline]
fn write_t<T: Copy>(dst: &mut [u8], off: usize, idx: usize, val: T) {
    let sz = std::mem::size_of::<T>();
    let at = off + idx * sz;
    unsafe {
        std::ptr::copy_nonoverlapping(
            (&val as *const T).cast::<u8>(),
            dst.as_mut_ptr().add(at),
            sz,
        );
    }
}

#[inline]
fn as_bytes<T: Copy>(slice: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}

pub struct PagedPrefillReq<'a> {
    pub prompt_tokens: &'a [u32],
    pub block_table: &'a [i32],
    pub gdp_slot: i32,
    pub start_pos: usize,
    pub has_init_first: bool,
    pub save_boundary: Option<usize>,
    pub stage_gdp_slot: Option<i32>,
    pub cached_last_h: Option<&'a [u8]>,
    pub inv_temp: f32,
    pub min_p_cutoff: f32,
}

pub struct PagedPrefillOut {
    pub filtered: Option<AikoSampleFilterOut>,
    pub draft_0: Option<u32>,
    pub staged_save_tokens: Option<usize>,
    pub hidden_offset: usize,
}

pub struct PagedMtpPrefillReq<'a> {
    pub prompt_tokens: &'a [u32],
    pub block_table: &'a [i32],
    pub first_tok: u32,
    pub temperature: f32,
    pub min_p: f32,
    pub seed: i64,
    pub hidden_offset: usize,
    pub start_pos: usize,
}

pub struct PagedDecodeSeq<'a> {
    pub last_tok: u32,
    pub draft_0: u32,
    pub target_pos: usize,
    pub block_table: &'a [i32],
    pub dst_slots: &'a [i32],
    pub temperature: f32,
    pub min_p: f32,
    pub seed: i64,
}

pub struct PagedDecodeBatch<'a> {
    pub seqs: &'a [PagedDecodeSeq<'a>],
    pub k: usize,
    pub all_greedy: bool,
    pub all_screened: bool,
    pub use_block_verif: bool,
    pub upload_bt: bool,
    pub use_dev_draft0: bool,
    pub skip_graph_capture: bool,
}

pub struct PagedDecodeOut {
    pub emitted: Vec<u32>,
    pub num_accepted: usize,
    pub filtered_fallback: Option<AikoSampleFilterOut>,
}

pub struct PagedMtpUpdate<'a> {
    pub emitted: &'a [u32],
    pub start_pos: usize,
    pub verify_row_idx: usize,
    pub block_table: &'a [i32],
    pub temperature: f32,
    pub min_p: f32,
    pub seed: i64,
}
