//! Pure-Rust + CUDA `Qwen4Model` (`Qwen4-35B-A3B` NVFP4 QAT) forward pass.
//!
//! Zero Python, zero LibTorch. Optimized for SM120 (RTX PRO 6000 Blackwell):
//! - Load-time fused GEMMs (`hc_down_inject`, `gdn_in_all`, `qsa_qkv_proj`, `moe_in_all`)
//!   saving ~550 kernel launches per step
//! - Coalesced v-major GDN SSM `[slots, h_v, 128_v, 128_k]`, `[slots, 3, C]` conv, `[slots, 9, D]` PLE
//! - Vectorized `uint4`/`uint2` SM120 NVFP4 MoE decode kernels with shared-memory `x` cache
//! - Native QSA sparse indexer (`compress_ratio=4`, `budget=2048` => 512 groups) for `ctx > 2048`
//! - Full CUDA graph caching (`decode_bs1`, `dflash_verify`, `batch_decode`)
//! - Pinned-flag `StreamWaiter` (`cuStreamWriteValue32`) eliminating WDDM sync thunks
//! - Zero-sync GPU PLE history rollback for DFlash-2 speculative verify (`K=7, block=8`)
//! - GPU GDN+PLE prefix state snapshots for instant warm TTFT

use crate::dflash2::{DFlash2State, DFlash2Weights};
use crate::kernels_ffi::{
    AikoKernels, AikoSampleFilterOut, CuStream, CudaDriver, GpuBuf, PinnedBuf, StreamWaiter,
};
use crate::ple::{PLE_EMBED_DIM, PLE_NGRAM_SIZE, PLE_N_HEADS, PLE_ROW_BYTES};
use crate::qwen4_loader::{Qwen4LoadedWeights, Qwen4MixerWeights};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

pub const Q4_KV_BLOCK_SIZE: usize = 64;
pub const Q4_MAX_BLOCKS_PER_SEQ: usize = 16_384; // 1M tokens
pub const Q4_MAX_STATE_SLOTS: usize = 32;
pub const Q4_MAX_BATCH_SEQS: usize = 16;
pub const Q4_IDX_HEAD_DIM: usize = 128;
pub const Q4_IDX_N_Q_HEADS: usize = 4;
pub const Q4_IDX_BUDGET_GROUPS: usize = 512; // 512 * 4 = 2048 tokens
pub const Q4_IDX_MAX_GROUPS_CAP: usize = 32_768; // 131k ctx in sparse selector buffer
const Q4_IDX_SCORES_ROWS: usize = 256; // 256 * 32768 * 4 B = 32 MiB scratch (tiled for M > 256)
const Q4_QSA_FLASH_SPLITS: usize = 16;
const Q4_SPIN_LIMIT_US: u32 = 20_000;

#[allow(clippy::type_complexity)]
struct Q4Kernels {
    broadcast_embed: unsafe extern "C" fn(u64, u64, u64, i32, i32, i32, u64) -> i32,
    mhc_rms_norm: unsafe extern "C" fn(u64, u64, u64, i32, i32, f32, u64) -> i32,
    mhc_down_silu: unsafe extern "C" fn(u64, i64, i32, u64) -> i32,
    mhc_pre_gated: unsafe extern "C" fn(u64, u64, u64, i32, i32, i32, u64) -> i32,
    mhc_post_inject: unsafe extern "C" fn(u64, u64, u64, u64, i32, i32, i32, u64) -> i32,
    ple_postops_devslot: unsafe extern "C" fn(
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
        i32, i32, i32, i32, f32, u64,
    ) -> i32,
    ple_postops_varlen_devslot: unsafe extern "C" fn(
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
        i32, i32, i32, i32, f32, u64,
    ) -> i32,
    ple_history_rollback: unsafe extern "C" fn(u64, u64, u64, i32, i32, u64) -> i32,
    moe_prep_fused:
        unsafe extern "C" fn(u64, u64, u64, u64, u64, i32, i32, i32, i32, i32, u64) -> i32,
    nvfp4_moe: unsafe extern "C" fn(
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
        i32, i32, i32, i32, u64,
    ) -> i32,
    nvfp4_moe_grouped: unsafe extern "C" fn(
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
        i32, i32, i32, i32, i32, u64,
    ) -> i32,
    cutlass_nvfp4_group_mm: unsafe extern "C" fn(
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
        i32, i32, i32, i32, u64, u64, u64,
    ) -> i32,
    moe_nvfp4_meta_scatter_quant: unsafe extern "C" fn(
        u64, u64, u64, u64, u64, u64,
        i32, i32, i32, i32, i32, u64,
    ) -> i32,
    moe_nvfp4_silu_mul_quant: unsafe extern "C" fn(
        u64, u64, u64, u64, u64, u64,
        i32, i32, i32, i32, u64,
    ) -> i32,
    moe_nvfp4_weighted_reduce: unsafe extern "C" fn(
        u64, u64, u64, u64,
        i32, i32, i32, i32, u64,
    ) -> i32,
    add_shared_mhc_inject:
        unsafe extern "C" fn(u64, u64, u64, u64, u64, u64, i32, i32, i32, u64) -> i32,
    qsa_idx_store_k: unsafe extern "C" fn(
        u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, f32, f32, u64,
    ) -> i32,
    qsa_idx_select_topk: unsafe extern "C" fn(
        u64, u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32, i32, i32, f32, f32, u64,
    ) -> i32,
    gdn_forward_devslot_strided: unsafe extern "C" fn(
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
        i32, i32, i32, i32, i32, i32, i32, f32, u64,
    ) -> i32,
    gdn_forward_varlen_strided: unsafe extern "C" fn(
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
        i32, i32, i32, i32, i32, f32, u64,
    ) -> i32,
    gdn_forward_devslot_wy_strided: unsafe extern "C" fn(
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
        i32, i32, i32, i32, i32, f32, u64,
    ) -> i32,
    mhc_down_inject_silu_c12:
        unsafe extern "C" fn(u64, u64, u64, u64, i32, i32, i32, i32, u64) -> i32,
    mhc_up_pre_gated_c12:
        unsafe extern "C" fn(u64, u64, u64, u64, i32, i32, i32, i32, u64) -> i32,
    split_hc_down_inject: unsafe extern "C" fn(u64, u64, u64, i32, i32, i32, u64) -> i32,
    qsa_prep_qkv_strided: unsafe extern "C" fn(
        u64, u64, u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, f32, f32, u64,
    ) -> i32,
    qsa_attn_flash_gated: unsafe extern "C" fn(
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
        i32, i32, i32, i32, i32, i32, f32, u64,
    ) -> i32,
    qsa_attn_flash_gated_wmma: unsafe extern "C" fn(
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
        i32, i32, i32, i32, i32, i32, f32, u64,
    ) -> i32,
}

impl Q4Kernels {
    fn from_aiko(k: &AikoKernels) -> Result<Self, String> {
        fn req<T: Copy>(opt: Option<T>, name: &str) -> Result<T, String> {
            opt.ok_or_else(|| format!("aiko_kernels.dll missing Qwen4 export '{name}'"))
        }
        Ok(Self {
            broadcast_embed: req(k.q4_broadcast_embed_bf16, "aiko_q4_broadcast_embed_bf16")?,
            mhc_rms_norm: req(k.q4_mhc_rms_norm_bf16, "aiko_q4_mhc_rms_norm_bf16")?,
            mhc_down_silu: req(k.q4_mhc_down_silu_bf16, "aiko_q4_mhc_down_silu_bf16")?,
            mhc_pre_gated: req(k.q4_mhc_pre_gated_bf16, "aiko_q4_mhc_pre_gated_bf16")?,
            mhc_post_inject: req(k.q4_mhc_post_inject_bf16, "aiko_q4_mhc_post_inject_bf16")?,
            ple_postops_devslot: req(k.q4_ple_postops_devslot, "aiko_q4_ple_postops_devslot")?,
            ple_postops_varlen_devslot: req(
                k.q4_ple_postops_varlen_devslot,
                "aiko_q4_ple_postops_varlen_devslot",
            )?,
            ple_history_rollback: req(k.q4_ple_history_rollback, "aiko_q4_ple_history_rollback")?,
            moe_prep_fused: req(k.q4_moe_prep_fused_bf16, "aiko_q4_moe_prep_fused_bf16")?,
            nvfp4_moe: req(k.q4_nvfp4_moe_bf16, "aiko_q4_nvfp4_moe_bf16")?,
            nvfp4_moe_grouped: req(
                k.q4_nvfp4_moe_grouped_bf16,
                "aiko_q4_nvfp4_moe_grouped_bf16",
            )?,
            cutlass_nvfp4_group_mm: req(
                k.cutlass_nvfp4_group_mm_sm120,
                "aiko_cutlass_nvfp4_group_mm_sm120",
            )?,
            moe_nvfp4_meta_scatter_quant: req(
                k.q4_moe_nvfp4_meta_and_scatter_quant,
                "aiko_q4_moe_nvfp4_meta_and_scatter_quant",
            )?,
            moe_nvfp4_silu_mul_quant: req(
                k.q4_moe_nvfp4_silu_mul_quant,
                "aiko_q4_moe_nvfp4_silu_mul_quant",
            )?,
            moe_nvfp4_weighted_reduce: req(
                k.q4_moe_nvfp4_weighted_reduce_bf16,
                "aiko_q4_moe_nvfp4_weighted_reduce_bf16",
            )?,
            add_shared_mhc_inject: req(
                k.q4_add_shared_mhc_inject_bf16,
                "aiko_q4_add_shared_mhc_inject_bf16",
            )?,
            qsa_idx_store_k: req(k.q4_qsa_idx_store_k_bf16, "aiko_q4_qsa_idx_store_k_bf16")?,
            qsa_idx_select_topk: req(k.q4_qsa_idx_select_topk, "aiko_q4_qsa_idx_select_topk")?,
            gdn_forward_devslot_strided: req(
                k.q4_gdn_forward_devslot_strided,
                "aiko_q4_gdn_forward_devslot_strided",
            )?,
            gdn_forward_varlen_strided: req(
                k.q4_gdn_forward_varlen_strided,
                "aiko_q4_gdn_forward_varlen_strided",
            )?,
            gdn_forward_devslot_wy_strided: req(
                k.q4_gdn_forward_devslot_wy_strided,
                "aiko_q4_gdn_forward_devslot_wy_strided",
            )?,
            mhc_down_inject_silu_c12: req(
                k.q4_mhc_down_inject_silu_c12_bf16,
                "aiko_q4_mhc_down_inject_silu_c12_bf16",
            )?,
            mhc_up_pre_gated_c12: req(
                k.q4_mhc_up_pre_gated_c12_bf16,
                "aiko_q4_mhc_up_pre_gated_c12_bf16",
            )?,
            split_hc_down_inject: req(
                k.q4_split_hc_down_inject_bf16,
                "aiko_q4_split_hc_down_inject_bf16",
            )?,
            qsa_prep_qkv_strided: req(
                k.q4_qsa_prep_qkv_strided,
                "aiko_q4_qsa_prep_qkv_strided",
            )?,
            qsa_attn_flash_gated: req(
                k.q4_qsa_attn_flash_gated_bf16,
                "aiko_q4_qsa_attn_flash_gated_bf16",
            )?,
            qsa_attn_flash_gated_wmma: req(
                k.q4_qsa_attn_flash_gated_wmma_bf16,
                "aiko_q4_qsa_attn_flash_gated_wmma_bf16",
            )?,
        })
    }
}

#[derive(Default)]
struct Q4C12Layer {
    attn_hc_di: Option<GpuBuf>,
    attn_hc_up: Option<GpuBuf>,
    mlp_hc_di: Option<GpuBuf>,
    mlp_hc_up: Option<GpuBuf>,
    ple_key: Option<GpuBuf>,
    ple_val: Option<GpuBuf>,
    gdn_in: Option<GpuBuf>,
    gdn_out: Option<GpuBuf>,
    qsa_qkv: Option<GpuBuf>,
    qsa_o: Option<GpuBuf>,
    qsa_idx_qk: Option<GpuBuf>,
    moe_in: Option<GpuBuf>,
    sh_down: Option<GpuBuf>,
}

struct Q4C12Weights {
    lm_head: Option<GpuBuf>,
    final_hc_down: Option<GpuBuf>,
    final_hc_up: Option<GpuBuf>,
    layers: Vec<Q4C12Layer>,
}

#[allow(clippy::too_many_arguments)]
fn try_encode_c12(
    drv: &CudaDriver,
    k: &AikoKernels,
    src_ptr: u64,
    n: usize,
    kk: usize,
    flag_dev: u64,
    stream: CuStream,
    enc_cnt: &mut usize,
    saved_bytes: &mut usize,
) -> Result<Option<GpuBuf>, String> {
    if kk == 0 || (kk & 255) != 0 || ((n * kk) & 255) != 0 {
        return Ok(None);
    }
    let blocks = (n * kk) / 256;
    let c12_bytes = blocks * 400;
    let bf16_bytes = n * kk * 2;
    let buf = drv.alloc(c12_bytes)?;
    drv.memset_zero(flag_dev, 4, stream)?;
    k.check("q4_c12_encode", unsafe {
        (k.bf16_c12_encode)(buf.ptr, flag_dev, src_ptr, n as i32, kk as i32, stream)
    })?;
    let mut fb = [0u8; 4];
    drv.dtoh(&mut fb, flag_dev, stream)?;
    drv.sync_stream(stream)?;
    if i32::from_le_bytes(fb) == 0 {
        *enc_cnt += 1;
        *saved_bytes += bf16_bytes.saturating_sub(c12_bytes);
        Ok(Some(buf))
    } else {
        Ok(None)
    }
}

fn build_q4_c12(
    drv: &CudaDriver,
    k: &AikoKernels,
    w: &Qwen4LoadedWeights,
    stream: CuStream,
) -> Result<Q4C12Weights, String> {
    let enabled = std::env::var("AIKO_Q4_BF16_C12")
        .ok()
        .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("false"));
    if !enabled {
        return Ok(Q4C12Weights {
            lm_head: None,
            final_hc_down: None,
            final_hc_up: None,
            layers: (0..w.layers.len()).map(|_| Q4C12Layer::default()).collect(),
        });
    }
    let tc = &w.cfg.text_config;
    let h = tc.hidden_size;
    let hc = tc.hc_count;
    let hc_lr = tc.hc_lowrank;
    let h_d = h * hc;
    let gdn_fused_n = tc.gdn_qkv_dim() + tc.gdn_value_dim() + 2 * tc.linear_num_value_heads;
    let gdn_v = tc.gdn_value_dim();
    let q_dim = tc.num_attention_heads * tc.head_dim;
    let kv_dim = tc.num_key_value_heads * tc.head_dim;
    let idx_qk_dim = (Q4_IDX_N_Q_HEADS + 1) * Q4_IDX_HEAD_DIM;
    let inter = tc.moe_intermediate_size;
    let vocab = tc.vocab_size;

    let flag = drv.alloc(4)?;
    let mut enc_cnt = 0usize;
    let mut saved_bytes = 0usize;
    let t0 = std::time::Instant::now();
    let lm_head = try_encode_c12(drv, k, w.lm_head.ptr, vocab, h, flag.ptr, stream, &mut enc_cnt, &mut saved_bytes)?;
    let final_hc_down = try_encode_c12(drv, k, w.final_hc_down.ptr, hc_lr, h_d, flag.ptr, stream, &mut enc_cnt, &mut saved_bytes)?;
    let final_hc_up = try_encode_c12(drv, k, w.final_hc_up.ptr, h_d, hc_lr, flag.ptr, stream, &mut enc_cnt, &mut saved_bytes)?;
    let mut layers = Vec::with_capacity(w.layers.len());
    for l in &w.layers {
        let (ple_key, ple_val) = if let Some(ref pw) = l.ple {
            (
                try_encode_c12(drv, k, pw.key_proj.ptr, h_d, h, flag.ptr, stream, &mut enc_cnt, &mut saved_bytes)?,
                try_encode_c12(drv, k, pw.value_proj.ptr, h, h, flag.ptr, stream, &mut enc_cnt, &mut saved_bytes)?,
            )
        } else {
            (None, None)
        };
        let (gdn_in, gdn_out, qsa_qkv, qsa_o, qsa_idx_qk) = match &l.mixer {
            Qwen4MixerWeights::Gdn(gw) => (
                try_encode_c12(drv, k, gw.in_proj_all.ptr, gdn_fused_n, h, flag.ptr, stream, &mut enc_cnt, &mut saved_bytes)?,
                try_encode_c12(drv, k, gw.out_proj.ptr, h, gdn_v, flag.ptr, stream, &mut enc_cnt, &mut saved_bytes)?,
                None,
                None,
                None,
            ),
            Qwen4MixerWeights::Qsa(qw) => (
                None,
                None,
                try_encode_c12(drv, k, qw.qkv_proj.ptr, 2 * q_dim + 2 * kv_dim, h, flag.ptr, stream, &mut enc_cnt, &mut saved_bytes)?,
                try_encode_c12(drv, k, qw.o_proj.ptr, h, q_dim, flag.ptr, stream, &mut enc_cnt, &mut saved_bytes)?,
                try_encode_c12(drv, k, qw.idx_qk_proj.ptr, idx_qk_dim, h, flag.ptr, stream, &mut enc_cnt, &mut saved_bytes)?,
            ),
        };
        layers.push(Q4C12Layer {
            attn_hc_di: try_encode_c12(drv, k, l.attn_hc.down_inject.ptr, hc_lr + hc, h_d, flag.ptr, stream, &mut enc_cnt, &mut saved_bytes)?,
            attn_hc_up: try_encode_c12(drv, k, l.attn_hc.up.ptr, h_d, hc_lr, flag.ptr, stream, &mut enc_cnt, &mut saved_bytes)?,
            mlp_hc_di: try_encode_c12(drv, k, l.mlp_hc.down_inject.ptr, hc_lr + hc, h_d, flag.ptr, stream, &mut enc_cnt, &mut saved_bytes)?,
            mlp_hc_up: try_encode_c12(drv, k, l.mlp_hc.up.ptr, h_d, hc_lr, flag.ptr, stream, &mut enc_cnt, &mut saved_bytes)?,
            ple_key,
            ple_val,
            gdn_in,
            gdn_out,
            qsa_qkv,
            qsa_o,
            qsa_idx_qk,
            moe_in: try_encode_c12(drv, k, l.moe.in_proj_all.ptr, 1288, h, flag.ptr, stream, &mut enc_cnt, &mut saved_bytes)?,
            sh_down: try_encode_c12(drv, k, l.moe.shared_down.ptr, h, inter, flag.ptr, stream, &mut enc_cnt, &mut saved_bytes)?,
        });
    }
    eprintln!(
        "[aiko-infer][Qwen4] Lossless bf16_c12 encoded {enc_cnt} matrices in {:.2}s (saves {:.1} MiB/step bandwidth)",
        t0.elapsed().as_secs_f64(),
        (saved_bytes as f64) / (1024.0 * 1024.0),
    );
    Ok(Q4C12Weights {
        lm_head,
        final_hc_down,
        final_hc_up,
        layers,
    })
}

pub struct Q4BatchSeq<'a> {
    pub tok: u32,
    pub pos: i32,
    pub kv_slot: i32,
    pub state_slot: i32,
    pub prev_tokens: [i64; PLE_NGRAM_SIZE - 1],
    pub block_table: &'a [i32],
    pub temp: f32,
    pub min_p: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
}

pub struct Q4PrefillBatchReq<'a> {
    pub tokens: &'a [u32],
    pub start_pos: usize,
    pub block_table: &'a [i32],
    pub state_slot: i32,
    pub temp: f32,
    pub min_p: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
}

const Q4_PROF_NAMES: [&str; 15] = [
    "embed",
    "ple",
    "mhc",
    "gdn_gemm",
    "gdn_kern",
    "qsa_gemm",
    "qsa_idx",
    "qsa_attn",
    "moe_in",
    "moe_nvfp4",
    "moe_shared",
    "lm_head",
    "df2_draft",
    "df2_ingest",
    "ple_rb",
];

struct Q4Prof {
    events: Vec<crate::kernels_ffi::CuEvent>,
    spans: std::cell::RefCell<Vec<(usize, usize)>>,
    ev_cursor: std::cell::Cell<usize>,
}

impl Q4Prof {
    fn new(drv: &CudaDriver) -> Result<Self, String> {
        let mut events = Vec::with_capacity(1024);
        for _ in 0..1024 {
            events.push(drv.create_timed_event()?);
        }
        Ok(Self {
            events,
            spans: std::cell::RefCell::new(Vec::with_capacity(256)),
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
        let mut tot = [0.0_f64; Q4_PROF_NAMES.len()];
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
        for (i, &name) in Q4_PROF_NAMES.iter().enumerate() {
            if tot[i] > 0.005 {
                parts.push(format!("{name}={:.3}", tot[i]));
            }
        }
        eprintln!("[Q4PROF] {tag} total={grand:.3}ms | {}", parts.join(" "));
    }
}

pub struct Qwen4Model {
    pub drv: Arc<CudaDriver>,
    pub k: Arc<AikoKernels>,
    q4k: Q4Kernels,
    pub stream: CuStream,
    pub done_waiter: StreamWaiter,
    pub w: Qwen4LoadedWeights,
    c12: Q4C12Weights,
    max_gemv_m: i32,
    moe_grouped_min_m: i32,
    use_moe_cutlass: bool,
    moe_cutlass_min_m: i32,
    use_mhc_fused: bool,
    use_gdn_wy: bool,
    use_qsa_wmma: bool,
    pub dflash: Option<DFlash2State>,
    pub last_df_tokens: Vec<u32>,
    // State pools (allocated with `state_slots + 1` so the last slot is a safe dummy pad slot!)
    pub gdn_conv: Vec<GpuBuf>,       // [total_state_slots, 3, qkv_dim] FP32
    pub gdn_ssm: Vec<GpuBuf>,        // [total_state_slots, h_v, 128_v, 128_k] FP32
    pub qsa_k_cache: Vec<GpuBuf>,    // [total_kv_slots, n_kv, 256] BF16
    pub qsa_v_cache: Vec<GpuBuf>,    // [total_kv_slots, n_kv, 256] BF16
    pub qsa_idx_raw_k: Vec<GpuBuf>,  // [total_kv_slots, 128] BF16
    pub qsa_idx_comp_k: Vec<GpuBuf>, // [total_kv_slots / 4, 128] BF16
    pub ple_history: GpuBuf,         // [total_state_slots, 9, 4*H] FP32
    ple_hist_bak: GpuBuf,            // [9, 4*H] FP32
    pub state_slots: usize,          // usable slots (0..state_slots)
    dummy_state_slot: i32,           // == state_slots
    pub num_kv_blocks: usize,
    pub total_kv_slots: usize,
    pub max_seq_len: usize,
    pub max_t: usize,
    graph_disabled: bool,
    // CUDA graph caches
    decode_bs1_graphs: HashMap<u8, crate::kernels_ffi::CudaGraphExec>,
    dflash_verify_graphs: HashMap<u8, crate::kernels_ffi::CudaGraphExec>,
    batch_decode_graphs: HashMap<(usize, u8), crate::kernels_ffi::CudaGraphExec>,
    // Scratch buffers
    lt_ws: GpuBuf,
    r_buf: GpuBuf,
    r_norm: GpuBuf,
    hc_fused: GpuBuf, // [max_t, 260] BF16
    hc_lo: GpuBuf,
    hc_gate: GpuBuf,
    hc_inject: GpuBuf,
    mixed: GpuBuf,
    block_out: GpuBuf,
    ple_emb_dev: GpuBuf,
    ple_key: GpuBuf,
    ple_val: GpuBuf,
    ple_gate_tmp: GpuBuf,
    ple_norm_gated: GpuBuf,
    gdn_in_fused: GpuBuf, // [max_t, 12352] BF16
    gdn_qkv_silu_f32: GpuBuf,
    gdn_g_tmp: GpuBuf,
    gdn_beta_tmp: GpuBuf,
    gdn_ssm_out_f32: GpuBuf,
    gdn_wy_w: Option<GpuBuf>,
    gdn_wy_u: Option<GpuBuf>,
    gdn_wy_l: Option<GpuBuf>,
    gdn_out_bf16: GpuBuf,
    qsa_qkv_fused: GpuBuf, // [max_t, 9216] BF16
    qsa_q: GpuBuf,
    qsa_gate: GpuBuf,
    qsa_idx_qk: GpuBuf,     // [max_t, 640] BF16
    qsa_sel_groups: GpuBuf, // [Q4_MAX_BATCH_SEQS.max(max_t_cap), 512] i32
    qsa_idx_scores: GpuBuf, // [Q4_IDX_SCORES_ROWS, Q4_IDX_MAX_GROUPS_CAP] f32
    qsa_attn_out: GpuBuf,
    qsa_flash_out: GpuBuf,
    qsa_flash_ml: GpuBuf,
    moe_in_fused: GpuBuf, // [max_t, 1288] BF16
    topk_ids: GpuBuf,
    topk_w: GpuBuf,
    moe_inter: GpuBuf,
    moe_u_bf16: GpuBuf,
    moe_down_sorted: GpuBuf,
    moe_sort_meta: GpuBuf,
    moe_cutlass_meta: GpuBuf,
    moe_a_fp4: GpuBuf,
    moe_a_sf: GpuBuf,
    moe_h_fp4: GpuBuf,
    moe_h_sf: GpuBuf,
    moe_cutlass_ws: GpuBuf,
    sh_g: GpuBuf,
    sh_o: GpuBuf,
    sh_gate_logit: GpuBuf,
    logits_bf16: GpuBuf,
    logits_f32: GpuBuf,
    filter_out_dev: GpuBuf,
    filter_ws_max: GpuBuf,
    filter_ws_idx: GpuBuf,
    sample_topk_ids: GpuBuf,  // [Q4_MAX_BATCH_SEQS, 32] i32
    sample_topk_vals: GpuBuf, // [Q4_MAX_BATCH_SEQS, 32] f32
    sample_part_ids: GpuBuf,  // [Q4_MAX_BATCH_SEQS, 16 * 32] i32
    sample_part_vals: GpuBuf, // [Q4_MAX_BATCH_SEQS, 16 * 32] f32
    // Fixed device metadata buffers for CUDA graph safety
    ids_dev: GpuBuf,
    pos_dev: GpuBuf,
    slots_dev: GpuBuf,
    tok_seq_dev: GpuBuf,
    prev_slots_dev: GpuBuf,
    dst_slots_dev: GpuBuf,
    ple_slots_dev: GpuBuf,
    seq_starts_dev: GpuBuf,
    has_init_dev: GpuBuf,
    last_idx_dev: GpuBuf,
    bt_dev: GpuBuf, // [Q4_MAX_BATCH_SEQS, Q4_MAX_BLOCKS_PER_SEQ] i32
    pin_ple: PinnedBuf,
    pin_filter: PinnedBuf,
    pin_topk_ids: PinnedBuf,
    pin_topk_vals: PinnedBuf,
    gdn_repeat_interleave: i32,
    prof: Option<Q4Prof>,
}

impl Drop for Qwen4Model {
    fn drop(&mut self) {
        let _ = self.drv.ensure_current();
        if self.stream != 0 {
            let _ = self.drv.sync_stream(self.stream);
        }
        self.decode_bs1_graphs.clear();
        self.dflash_verify_graphs.clear();
        self.batch_decode_graphs.clear();
        if let Some(ref mut df) = self.dflash {
            df.clear_graphs();
        }
        self.dflash = None;
        if self.stream != 0 {
            self.drv.destroy_stream(self.stream);
            self.stream = 0;
        }
    }
}

impl Qwen4Model {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        drv: Arc<CudaDriver>,
        k: Arc<AikoKernels>,
        stream: CuStream,
        w: Qwen4LoadedWeights,
        max_seq_len: usize,
        max_t: usize,
        gpu_mem_util: f64,
        local_budget_bytes: Option<u64>,
        dflash_dir: Option<&Path>,
    ) -> Result<Self, String> {
        let q4k = Q4Kernels::from_aiko(&k)?;
        let done_waiter = drv.create_stream_waiter(stream)?;
        let tc = &w.cfg.text_config;
        let h = tc.hidden_size;
        let hc = tc.hc_count;
        let hc_lr = tc.hc_lowrank;
        let h_d = h * hc;
        let max_t = max_t.clamp(256, 8192);
        let max_df_m = 16usize;
        let gdn_qkv_dim = tc.gdn_qkv_dim();
        let gdn_v_dim = tc.gdn_value_dim();
        let h_v = tc.linear_num_value_heads;
        let n_q = tc.num_attention_heads;
        let n_kv = tc.num_key_value_heads;
        let hd = tc.head_dim;
        let inter = tc.moe_intermediate_size;
        let n_experts = tc.num_experts;
        let topk = tc.num_experts_per_tok;
        let vocab = tc.vocab_size;

        let n_gdn = (0..tc.num_hidden_layers)
            .filter(|&l| tc.is_linear_attn(l))
            .count();
        let n_qsa = tc.num_hidden_layers - n_gdn;
        let state_slots = std::env::var("AIKO_Q4_STATE_SLOTS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(24usize)
            .clamp(14, Q4_MAX_STATE_SLOTS);
        let total_state_slots = state_slots + 1; // +1 dummy pad slot for CUDA-graph batch padding
        let mut gdn_conv = Vec::with_capacity(n_gdn);
        let mut gdn_ssm = Vec::with_capacity(n_gdn);
        for _ in 0..n_gdn {
            let c = drv.alloc(total_state_slots * 3 * gdn_qkv_dim * 4)?;
            let s = drv.alloc(total_state_slots * h_v * 128 * 128 * 4)?;
            drv.memset_zero(c.ptr, c.bytes, stream)?;
            drv.memset_zero(s.ptr, s.bytes, stream)?;
            gdn_conv.push(c);
            gdn_ssm.push(s);
        }
        let ple_history = drv.alloc(total_state_slots * 9 * h_d * 4)?;
        drv.memset_zero(ple_history.ptr, ple_history.bytes, stream)?;
        let ple_hist_bak = drv.alloc(9 * h_d * 4)?;

        let dflash = if let Some(df_dir) = dflash_dir {
            let df_w = DFlash2Weights::load(df_dir, &drv, stream)?;
            let df_max_ctx: usize = std::env::var("AIKO_DFLASH2_MAX_CTX")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(65_536)
                .clamp(2048, 262_144);
            Some(DFlash2State::new(df_w, &drv, &k, df_max_ctx, 1, max_t)?)
        } else {
            None
        };

        let c12 = build_q4_c12(&drv, &k, &w, stream)?;
        let max_gemv_m: i32 = std::env::var("AIKO_Q4_GEMV_MAX_M")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1);
        let moe_grouped_min_m: i32 = std::env::var("AIKO_Q4_MOE_GROUPED_MIN_M")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16);
        let moe_cutlass_min_m: i32 = std::env::var("AIKO_Q4_MOE_CUTLASS_MIN_M")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128);
        let env_on = |name: &str| -> bool {
            std::env::var(name)
                .ok()
                .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        };
        let use_moe_cutlass = env_on("AIKO_Q4_MOE_CUTLASS_NVFP4");
        let env_opt_in = |name: &str| -> bool {
            std::env::var(name)
                .ok()
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        };
        let use_mhc_fused = env_on("AIKO_Q4_MHC_FUSED");
        let use_gdn_wy = env_opt_in("AIKO_Q4_GDN_WY");
        let use_qsa_wmma = env_opt_in("AIKO_Q4_QSA_WMMA");

        let lt_ws = drv.alloc(32 * 1024 * 1024)?;
        let (cu_free, cu_total) = drv.mem_get_info()?;
        let used_now = cu_total.saturating_sub(cu_free);
        let phys_budget = local_budget_bytes
            .map(|b| (b as usize).min(cu_total))
            .unwrap_or(cu_total);
        let util = gpu_mem_util.clamp(0.50, 0.96);
        let min_headroom = 3_758_096_384usize; // 3.50 GiB headroom for max_t=8192 + CUTLASS + graphs
        let safe_cap = ((phys_budget as f64) * util) as usize;
        let kv_budget = safe_cap
            .min(phys_budget.saturating_sub(min_headroom))
            .saturating_sub(used_now)
            .min(cu_free.saturating_sub(min_headroom));
        // Main BF16 K+V + QSA indexer raw K (128 BF16) + compressed K (128/4 BF16).
        let bytes_per_tok = n_qsa * (2 * n_kv * hd * 2 + Q4_IDX_HEAD_DIM * 2 + Q4_IDX_HEAD_DIM / 2);
        let bytes_per_blk = Q4_KV_BLOCK_SIZE * bytes_per_tok;
        let num_kv_blocks = (kv_budget / bytes_per_blk).max(256);
        let total_kv_slots = num_kv_blocks * Q4_KV_BLOCK_SIZE;
        let effective_max_seq_len = max_seq_len
            .min(total_kv_slots)
            .min(Q4_MAX_BLOCKS_PER_SEQ * Q4_KV_BLOCK_SIZE);
        eprintln!(
            "[aiko-infer][Qwen4] QSA KV+indexer pool auto-sized: {} blks ({} tokens, {:.2} GiB BF16) | max_seq_len={} | state_slots={} | sync={}",
            num_kv_blocks,
            total_kv_slots,
            (num_kv_blocks * bytes_per_blk) as f64 / (1024.0_f64.powi(3)),
            effective_max_seq_len,
            state_slots,
            done_waiter.mode_name(),
        );
        let mut qsa_k_cache = Vec::with_capacity(n_qsa);
        let mut qsa_v_cache = Vec::with_capacity(n_qsa);
        let mut qsa_idx_raw_k = Vec::with_capacity(n_qsa);
        let mut qsa_idx_comp_k = Vec::with_capacity(n_qsa);
        for _ in 0..n_qsa {
            let kc = drv.alloc(total_kv_slots * n_kv * hd * 2)?;
            let vc = drv.alloc(total_kv_slots * n_kv * hd * 2)?;
            let rk = drv.alloc(total_kv_slots * Q4_IDX_HEAD_DIM * 2)?;
            let ck = drv.alloc((total_kv_slots / 4) * Q4_IDX_HEAD_DIM * 2)?;
            drv.memset_zero(kc.ptr, kc.bytes, stream)?;
            drv.memset_zero(vc.ptr, vc.bytes, stream)?;
            drv.memset_zero(rk.ptr, rk.bytes, stream)?;
            drv.memset_zero(ck.ptr, ck.bytes, stream)?;
            qsa_k_cache.push(kc);
            qsa_v_cache.push(vc);
            qsa_idx_raw_k.push(rk);
            qsa_idx_comp_k.push(ck);
        }
        let gdn_repeat_interleave: i32 = std::env::var("AIKO_Q4_GDN_REPEAT_INTERLEAVE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1);
        let prof_enabled = std::env::var("AIKO_Q4_PROFILE")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let prof = if prof_enabled {
            Some(Q4Prof::new(&drv)?)
        } else {
            None
        };
        let graph_disabled = prof_enabled
            || std::env::var("AIKO_Q4_GRAPH")
                .ok()
                .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("false"));

        let r_buf = drv.alloc(max_t * h_d * 2)?;
        let r_norm = drv.alloc(max_t * h_d * 2)?;
        let hc_fused = drv.alloc(max_t * (hc_lr + hc) * 2)?;
        let hc_lo = drv.alloc(max_t * hc_lr * 2)?;
        let hc_gate = drv.alloc(max_t * h_d * 2)?;
        let hc_inject = drv.alloc(max_t * hc * 2)?;
        let mixed = drv.alloc(max_t * h * 2)?;
        let block_out = drv.alloc(max_t * h * 2)?;
        let ple_emb_dev = drv.alloc(max_t * h * 2)?;
        let ple_key = drv.alloc(max_t * h_d * 2)?;
        let ple_val = drv.alloc(max_t * h * 2)?;
        let ple_gate_tmp = drv.alloc(max_t * hc * 4)?;
        let ple_norm_gated = drv.alloc(max_t * h_d * 4)?;
        let gdn_in_fused = drv.alloc(max_t * (gdn_qkv_dim + gdn_v_dim + 2 * h_v) * 2)?;
        let gdn_qkv_silu_f32 = drv.alloc(max_t * gdn_qkv_dim * 4)?;
        let gdn_g_tmp = drv.alloc(max_t * h_v * 4)?;
        let gdn_beta_tmp = drv.alloc(max_t * h_v * 4)?;
        let gdn_ssm_out_f32 = drv.alloc(max_t * gdn_v_dim * 4)?;
        let (gdn_wy_w, gdn_wy_u, gdn_wy_l) = if use_gdn_wy {
            (
                Some(drv.alloc(max_t * h_v * 128 * 4)?),
                Some(drv.alloc(max_t * h_v * 128 * 4)?),
                Some(drv.alloc(max_t * h_v * 4)?),
            )
        } else {
            (None, None, None)
        };
        let gdn_out_bf16 = drv.alloc(max_t * gdn_v_dim * 2)?;
        let qsa_qkv_fused = drv.alloc(max_t * (n_q * 2 * hd + 2 * n_kv * hd) * 2)?;
        let qsa_q = drv.alloc(max_t * n_q * hd * 2)?;
        let qsa_gate = drv.alloc(max_t * n_q * hd * 2)?;
        let qsa_idx_qk = drv.alloc(max_t * (Q4_IDX_N_Q_HEADS + 1) * Q4_IDX_HEAD_DIM * 2)?;
        let qsa_sel_groups = drv.alloc(max_t * Q4_IDX_BUDGET_GROUPS * 4)?;
        let qsa_idx_scores = drv.alloc(Q4_IDX_SCORES_ROWS * Q4_IDX_MAX_GROUPS_CAP * 4)?;
        let qsa_attn_out = drv.alloc(max_t * n_q * hd * 2)?;
        let qsa_flash_out = drv.alloc(Q4_MAX_BATCH_SEQS * n_q * Q4_QSA_FLASH_SPLITS * hd * 4)?;
        let qsa_flash_ml = drv.alloc(Q4_MAX_BATCH_SEQS * n_q * Q4_QSA_FLASH_SPLITS * 2 * 4)?;
        let moe_in_fused = drv.alloc(max_t * 1288 * 2)?;
        let topk_ids = drv.alloc(max_t * topk * 4)?;
        let topk_w = drv.alloc(max_t * topk * 4)?;
        let moe_inter = drv.alloc(max_t * topk * inter * 2)?;
        let moe_u_bf16 = drv.alloc(max_t * topk * inter * 2)?;
        let moe_down_sorted = drv.alloc(max_t * topk * h * 2)?;
        let moe_total = max_t * topk;
        let moe_max_tiles = moe_total.div_ceil(16) + n_experts;
        let moe_sort_meta =
            drv.alloc(((256 + 257 + 256 + 1) + moe_max_tiles * 3 + moe_total * 3) * 4)?;
        let moe_cutlass_meta = drv.alloc((16 * n_experts + 4 * moe_total) * 4)?;
        let moe_a_fp4 = drv.alloc(moe_total * (h / 2))?;
        let moe_a_sf = drv.alloc((moe_total + n_experts * 128) * (h / 16))?;
        let moe_h_fp4 = drv.alloc(moe_total * (inter / 2))?;
        let moe_h_sf = drv.alloc((moe_total + n_experts * 128) * (inter / 16))?;
        let moe_cutlass_ws = drv.alloc(32 * 1024 * 1024)?;
        let sh_g = drv.alloc(max_t * inter * 2)?;
        let sh_o = drv.alloc(max_t * h * 2)?;
        let sh_gate_logit = drv.alloc(max_t * 2)?;
        let logits_bf16 = drv.alloc(max_df_m * vocab * 2)?;
        let logits_f32 = drv.alloc(max_df_m * vocab * 4)?;
        let filter_out_dev = drv.alloc(std::mem::size_of::<AikoSampleFilterOut>())?;
        let filter_ws_max = drv.alloc(1024 * 4)?;
        let filter_ws_idx = drv.alloc(1024 * 4)?;
        let sample_topk_ids = drv.alloc(Q4_MAX_BATCH_SEQS * 32 * 4)?;
        let sample_topk_vals = drv.alloc(Q4_MAX_BATCH_SEQS * 32 * 4)?;
        let sample_part_ids = drv.alloc(Q4_MAX_BATCH_SEQS * 16 * 32 * 4)?;
        let sample_part_vals = drv.alloc(Q4_MAX_BATCH_SEQS * 16 * 32 * 4)?;
        let ids_dev = drv.alloc(max_t * 4)?;
        let pos_dev = drv.alloc(max_t * 4)?;
        let slots_dev = drv.alloc(max_t * 4)?;
        let tok_seq_dev = drv.alloc(max_t * 4)?;
        let prev_slots_dev = drv.alloc(Q4_MAX_BATCH_SEQS * 4)?;
        let dst_slots_dev = drv.alloc(max_t * 4)?;
        let ple_slots_dev = drv.alloc(Q4_MAX_BATCH_SEQS * 4)?;
        let seq_starts_dev = drv.alloc((Q4_MAX_BATCH_SEQS + 1) * 4)?;
        let has_init_dev = drv.alloc(Q4_MAX_BATCH_SEQS * 4)?;
        let last_idx_dev = drv.alloc(Q4_MAX_BATCH_SEQS * 4)?;
        let bt_dev = drv.alloc(Q4_MAX_BATCH_SEQS * Q4_MAX_BLOCKS_PER_SEQ * 4)?;
        let pin_ple = drv.alloc_pinned(max_t * PLE_EMBED_DIM * 2)?;
        let pin_filter = drv.alloc_pinned(std::mem::size_of::<AikoSampleFilterOut>())?;
        let pin_topk_ids = drv.alloc_pinned(Q4_MAX_BATCH_SEQS * 32 * 4)?;
        let pin_topk_vals = drv.alloc_pinned(Q4_MAX_BATCH_SEQS * 32 * 4)?;

        Ok(Self {
            drv,
            k,
            q4k,
            stream,
            done_waiter,
            w,
            c12,
            max_gemv_m,
            moe_grouped_min_m,
            use_moe_cutlass,
            moe_cutlass_min_m,
            use_mhc_fused,
            use_gdn_wy,
            use_qsa_wmma,
            dflash,
            last_df_tokens: Vec::new(),
            gdn_conv,
            gdn_ssm,
            qsa_k_cache,
            qsa_v_cache,
            qsa_idx_raw_k,
            qsa_idx_comp_k,
            ple_history,
            ple_hist_bak,
            state_slots,
            dummy_state_slot: state_slots as i32,
            num_kv_blocks,
            total_kv_slots,
            max_seq_len: effective_max_seq_len,
            max_t,
            graph_disabled,
            decode_bs1_graphs: HashMap::new(),
            dflash_verify_graphs: HashMap::new(),
            batch_decode_graphs: HashMap::new(),
            lt_ws,
            r_buf,
            r_norm,
            hc_fused,
            hc_lo,
            hc_gate,
            hc_inject,
            mixed,
            block_out,
            ple_emb_dev,
            ple_key,
            ple_val,
            ple_gate_tmp,
            ple_norm_gated,
            gdn_in_fused,
            gdn_qkv_silu_f32,
            gdn_g_tmp,
            gdn_beta_tmp,
            gdn_ssm_out_f32,
            gdn_wy_w,
            gdn_wy_u,
            gdn_wy_l,
            gdn_out_bf16,
            qsa_qkv_fused,
            qsa_q,
            qsa_gate,
            qsa_idx_qk,
            qsa_sel_groups,
            qsa_idx_scores,
            qsa_attn_out,
            qsa_flash_out,
            qsa_flash_ml,
            moe_in_fused,
            topk_ids,
            topk_w,
            moe_inter,
            moe_u_bf16,
            moe_down_sorted,
            moe_sort_meta,
            moe_cutlass_meta,
            moe_a_fp4,
            moe_a_sf,
            moe_h_fp4,
            moe_h_sf,
            moe_cutlass_ws,
            sh_g,
            sh_o,
            sh_gate_logit,
            logits_bf16,
            logits_f32,
            filter_out_dev,
            filter_ws_max,
            filter_ws_idx,
            sample_topk_ids,
            sample_topk_vals,
            sample_part_ids,
            sample_part_vals,
            ids_dev,
            pos_dev,
            slots_dev,
            tok_seq_dev,
            prev_slots_dev,
            dst_slots_dev,
            ple_slots_dev,
            seq_starts_dev,
            has_init_dev,
            last_idx_dev,
            bt_dev,
            pin_ple,
            pin_filter,
            pin_topk_ids,
            pin_topk_vals,
            gdn_repeat_interleave,
            prof,
        })
    }

    #[inline]
    fn wait_stream(&self) -> Result<(), String> {
        self.done_waiter.record_and_wait(self.stream, Q4_SPIN_LIMIT_US)
    }

    /// Snapshot full GDN + PLE state from `src_slot` -> `dst_slot` (pure GPU `dtod`).
    pub fn copy_state_slot(&self, src_slot: i32, dst_slot: i32) -> Result<(), String> {
        if src_slot == dst_slot {
            return Ok(());
        }
        let tc = &self.w.cfg.text_config;
        let conv_bytes = 3 * tc.gdn_qkv_dim() * 4;
        let ssm_bytes = tc.linear_num_value_heads * 128 * 128 * 4;
        let ple_bytes = 9 * tc.hidden_size * tc.hc_count * 4;
        let ss = src_slot as u64;
        let ds = dst_slot as u64;
        for (c, s) in self.gdn_conv.iter().zip(self.gdn_ssm.iter()) {
            self.drv.dtod(c.ptr + ds * conv_bytes as u64, c.ptr + ss * conv_bytes as u64, conv_bytes, self.stream)?;
            self.drv.dtod(s.ptr + ds * ssm_bytes as u64, s.ptr + ss * ssm_bytes as u64, ssm_bytes, self.stream)?;
        }
        self.drv.dtod(
            self.ple_history.ptr + ds * ple_bytes as u64,
            self.ple_history.ptr + ss * ple_bytes as u64,
            ple_bytes,
            self.stream,
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn q4_linear(
        &self,
        label: &str,
        out_ptr: u64,
        x_ptr: u64,
        w_bf16: u64,
        w_c12: Option<&GpuBuf>,
        m: i32,
        n: i32,
        kk: i32,
        out_fp32: bool,
    ) -> Result<(), String> {
        if m <= self.max_gemv_m {
            if let Some(c12) = w_c12 {
                return self.k.check(label, unsafe {
                    (self.k.bf16_c12_gemv)(
                        out_ptr,
                        x_ptr,
                        c12.ptr,
                        m,
                        n,
                        kk,
                        i32::from(out_fp32),
                        0,
                        self.stream,
                    )
                });
            }
            return self.k.check(label, unsafe {
                (self.k.gemv_bf16)(
                    out_ptr,
                    x_ptr,
                    w_bf16,
                    m,
                    n,
                    kk,
                    i32::from(out_fp32),
                    0,
                    self.stream,
                )
            });
        }
        let dst = if out_fp32 { self.logits_bf16.ptr } else { out_ptr };
        self.k.check(label, unsafe {
            (self.k.gemm_bf16_ws)(
                dst,
                x_ptr,
                w_bf16,
                m,
                n,
                kk,
                0,
                self.lt_ws.ptr,
                self.lt_ws.bytes as u64,
                self.stream,
            )
        })?;
        if out_fp32 {
            self.k.check("q4_bf16_to_f32", unsafe {
                (self.k.bf16_to_f32)(out_ptr, dst, (m as i64) * (n as i64), self.stream)
            })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_pre_read_fused(
        &self,
        hc_norm_ptr: u64,
        down_inject_ptr: u64,
        down_inject_c12: Option<&GpuBuf>,
        up_ptr: u64,
        up_c12: Option<&GpuBuf>,
        m: i32,
    ) -> Result<(), String> {
        let tc = &self.w.cfg.text_config;
        let h = tc.hidden_size as i32;
        let hc = tc.hc_count as i32;
        let hc_lr = tc.hc_lowrank as i32;
        let h_d = h * hc;
        let eps = tc.rms_norm_eps;

        self.k.check("q4_hc_norm", unsafe {
            (self.q4k.mhc_rms_norm)(self.r_norm.ptr, self.r_buf.ptr, hc_norm_ptr, m, h_d, eps, self.stream)
        })?;
        if self.use_mhc_fused && m <= 8 && hc_lr == 256 {
            if let (Some(di_c12), Some(up_c12)) = (down_inject_c12, up_c12) {
                self.k.check("q4_mhc_di_c12", unsafe {
                    (self.q4k.mhc_down_inject_silu_c12)(
                        self.hc_lo.ptr,
                        self.hc_inject.ptr,
                        self.r_norm.ptr,
                        di_c12.ptr,
                        m,
                        hc_lr,
                        hc,
                        h_d,
                        self.stream,
                    )
                })?;
                return self.k.check("q4_mhc_up_pre_c12", unsafe {
                    (self.q4k.mhc_up_pre_gated_c12)(
                        self.mixed.ptr,
                        self.r_norm.ptr,
                        self.hc_lo.ptr,
                        up_c12.ptr,
                        m,
                        h,
                        hc,
                        hc_lr,
                        self.stream,
                    )
                });
            }
        }
        self.q4_linear(
            "q4_hc_down_inj",
            self.hc_fused.ptr,
            self.r_norm.ptr,
            down_inject_ptr,
            down_inject_c12,
            m,
            hc_lr + hc,
            h_d,
            false,
        )?;
        self.k.check("q4_split_hc_di", unsafe {
            (self.q4k.split_hc_down_inject)(self.hc_lo.ptr, self.hc_inject.ptr, self.hc_fused.ptr, m, hc_lr, hc, self.stream)
        })?;
        self.q4_linear(
            "q4_hc_up",
            self.hc_gate.ptr,
            self.hc_lo.ptr,
            up_ptr,
            up_c12,
            m,
            h_d,
            hc_lr,
            false,
        )?;
        self.k.check("q4_hc_pre_gated", unsafe {
            (self.q4k.mhc_pre_gated)(self.mixed.ptr, self.r_norm.ptr, self.hc_gate.ptr, m, h, hc, self.stream)
        })
    }

    fn hc_pre_read_final(&self, m: i32) -> Result<(), String> {
        let tc = &self.w.cfg.text_config;
        let h = tc.hidden_size as i32;
        let hc = tc.hc_count as i32;
        let hc_lr = tc.hc_lowrank as i32;
        let h_d = h * hc;
        let eps = tc.rms_norm_eps;

        self.k.check("q4_hc_norm_f", unsafe {
            (self.q4k.mhc_rms_norm)(self.r_norm.ptr, self.r_buf.ptr, self.w.final_hc_norm.ptr, m, h_d, eps, self.stream)
        })?;
        if self.use_mhc_fused && m <= 8 && hc_lr == 256 {
            if let (Some(di_c12), Some(up_c12)) =
                (self.c12.final_hc_down.as_ref(), self.c12.final_hc_up.as_ref())
            {
                self.k.check("q4_mhc_di_c12_f", unsafe {
                    (self.q4k.mhc_down_inject_silu_c12)(
                        self.hc_lo.ptr,
                        0,
                        self.r_norm.ptr,
                        di_c12.ptr,
                        m,
                        hc_lr,
                        hc,
                        h_d,
                        self.stream,
                    )
                })?;
                return self.k.check("q4_mhc_up_pre_c12_f", unsafe {
                    (self.q4k.mhc_up_pre_gated_c12)(
                        self.mixed.ptr,
                        self.r_norm.ptr,
                        self.hc_lo.ptr,
                        up_c12.ptr,
                        m,
                        h,
                        hc,
                        hc_lr,
                        self.stream,
                    )
                });
            }
        }
        self.q4_linear(
            "q4_hc_down_f",
            self.hc_lo.ptr,
            self.r_norm.ptr,
            self.w.final_hc_down.ptr,
            self.c12.final_hc_down.as_ref(),
            m,
            hc_lr,
            h_d,
            false,
        )?;
        self.k.check("q4_hc_silu_f", unsafe {
            (self.q4k.mhc_down_silu)(self.hc_lo.ptr, (m as i64) * (hc_lr as i64), hc, self.stream)
        })?;
        self.q4_linear(
            "q4_hc_up_f",
            self.hc_gate.ptr,
            self.hc_lo.ptr,
            self.w.final_hc_up.ptr,
            self.c12.final_hc_up.as_ref(),
            m,
            h_d,
            hc_lr,
            false,
        )?;
        self.k.check("q4_hc_pre_f", unsafe {
            (self.q4k.mhc_pre_gated)(self.mixed.ptr, self.r_norm.ptr, self.hc_gate.ptr, m, h, hc, self.stream)
        })
    }

    /// CUDA-graph-safe body executing all 40 layers + final readout + LM head!
    /// Assumes `ids_dev`, `pos_dev`, `slots_dev`, `tok_seq_dev`, `prev_slots_dev`,
    /// `dst_slots_dev`, `ple_slots_dev`, `bt_dev`, and `ple_emb_dev` are already uploaded.
    #[allow(clippy::too_many_arguments)]
    fn enqueue_body(
        &self,
        b_cnt: i32,
        t_per_seq: i32,
        has_init: bool,
        slot_per_tok: bool,
        lm_head_all_rows: bool,
        capture_dflash_taps: bool,
        use_sparse_qsa: bool,
        ple_inline_fn: Option<&dyn Fn() -> Result<(), String>>,
        varlen_prefill_b: Option<i32>,
    ) -> Result<(), String> {
        let tc = &self.w.cfg.text_config;
        let h = tc.hidden_size as i32;
        let hc = tc.hc_count as i32;
        let h_d = h * hc;
        let eps = tc.rms_norm_eps;
        let m_i = b_cnt * t_per_seq;
        let m_usize = m_i as usize;
        let gdn_qkv_dim = tc.gdn_qkv_dim() as i32;
        let gdn_v_dim = tc.gdn_value_dim() as i32;
        let h_k = tc.linear_num_key_heads as i32;
        let h_v = tc.linear_num_value_heads as i32;
        let n_rot = tc.rope_dim() as i32;
        let theta = tc.rope_theta();
        let n_q = tc.num_attention_heads as i32;
        let n_kv = tc.num_key_value_heads as i32;
        let hd = tc.head_dim as i32;
        let q_dim = n_q * hd;
        let kv_dim = n_kv * hd;
        let inter = tc.moe_intermediate_size as i32;
        let n_exp = tc.num_experts as i32;
        let topk = tc.num_experts_per_tok as i32;
        let idx_qk_dim = ((Q4_IDX_N_Q_HEADS + 1) * Q4_IDX_HEAD_DIM) as i32;

        let pspan = |slot: usize, f: &mut dyn FnMut() -> Result<(), String>| -> Result<(), String> {
            if let Some(ref prof) = self.prof {
                prof.span(slot, self.stream, f)
            } else {
                f()
            }
        };
        pspan(0, &mut || {
            self.k.check("q4_embed_broadcast", unsafe {
                (self.q4k.broadcast_embed)(
                    self.r_buf.ptr,
                    self.w.embed_tokens.ptr,
                    self.ids_dev.ptr,
                    m_i,
                    h,
                    hc,
                    self.stream,
                )
            })
        })?;

        let mut gdn_idx = 0usize;
        let mut qsa_idx = 0usize;

        for (l, layer) in self.w.layers.iter().enumerate() {
            let c12l = &self.c12.layers[l];
            if let Some(ref pw) = layer.ple {
                if let Some(f) = ple_inline_fn {
                    f()?;
                }
                pspan(1, &mut || {
                    self.q4_linear("q4_ple_key", self.ple_key.ptr, self.ple_emb_dev.ptr, pw.key_proj.ptr, c12l.ple_key.as_ref(), m_i, h_d, h, false)?;
                    self.q4_linear("q4_ple_val", self.ple_val.ptr, self.ple_emb_dev.ptr, pw.value_proj.ptr, c12l.ple_val.as_ref(), m_i, h, h, false)?;
                    if let Some(vb) = varlen_prefill_b {
                        self.k.check("q4_ple_postops_varlen", unsafe {
                            (self.q4k.ple_postops_varlen_devslot)(
                                self.r_buf.ptr,
                                self.ple_history.ptr,
                                self.seq_starts_dev.ptr,
                                self.ple_slots_dev.ptr,
                                self.ple_gate_tmp.ptr,
                                self.ple_norm_gated.ptr,
                                self.ple_key.ptr,
                                self.ple_val.ptr,
                                self.r_buf.ptr,
                                pw.norm_key.ptr,
                                pw.norm_query.ptr,
                                pw.norm_conv.ptr,
                                pw.conv1d.ptr,
                                vb,
                                m_i,
                                h,
                                hc,
                                eps,
                                self.stream,
                            )
                        })
                    } else {
                        self.k.check("q4_ple_postops_ds", unsafe {
                            (self.q4k.ple_postops_devslot)(
                                self.r_buf.ptr,
                                self.ple_history.ptr,
                                self.ple_slots_dev.ptr,
                                self.ple_gate_tmp.ptr,
                                self.ple_norm_gated.ptr,
                                self.ple_key.ptr,
                                self.ple_val.ptr,
                                self.r_buf.ptr,
                                pw.norm_key.ptr,
                                pw.norm_query.ptr,
                                pw.norm_conv.ptr,
                                pw.conv1d.ptr,
                                b_cnt,
                                t_per_seq,
                                h,
                                hc,
                                eps,
                                self.stream,
                            )
                        })
                    }
                })?;
            }

            // Fused Attention mHC pre-read.
            pspan(2, &mut || {
                self.hc_pre_read_fused(
                    layer.attn_hc.hc_norm.ptr,
                    layer.attn_hc.down_inject.ptr,
                    c12l.attn_hc_di.as_ref(),
                    layer.attn_hc.up.ptr,
                    c12l.attn_hc_up.as_ref(),
                    m_i,
                )
            })?;

            if capture_dflash_taps && l > 0 {
                if let Some(ref df) = self.dflash {
                    if let Some(tap_idx) = df.should_tap_layer(l - 1) {
                        df.capture_tap_row(&self.k, self.mixed.ptr, m_i, h, tap_idx as i32, self.stream)?;
                    }
                }
            }

            match &layer.mixer {
                Qwen4MixerWeights::Gdn(gw) => {
                    let fused_n = gdn_qkv_dim + gdn_v_dim + 2 * h_v;
                    pspan(3, &mut || {
                        self.q4_linear("q4_gdn_in_all", self.gdn_in_fused.ptr, self.mixed.ptr, gw.in_proj_all.ptr, c12l.gdn_in.as_ref(), m_i, fused_n, h, false)
                    })?;
                    pspan(4, &mut || {
                        if let Some(vb) = varlen_prefill_b {
                            self.k.check("q4_gdn_varlen_strided", unsafe {
                                (self.q4k.gdn_forward_varlen_strided)(
                                    self.gdn_out_bf16.ptr,
                                    self.gdn_conv[gdn_idx].ptr,
                                    self.gdn_ssm[gdn_idx].ptr,
                                    self.gdn_qkv_silu_f32.ptr,
                                    self.gdn_g_tmp.ptr,
                                    self.gdn_beta_tmp.ptr,
                                    self.gdn_ssm_out_f32.ptr,
                                    self.gdn_in_fused.ptr,
                                    gw.conv1d.ptr,
                                    gw.dt_bias.ptr,
                                    gw.a_log.ptr,
                                    gw.norm.ptr,
                                    self.seq_starts_dev.ptr,
                                    self.prev_slots_dev.ptr,
                                    self.dst_slots_dev.ptr,
                                    self.has_init_dev.ptr,
                                    vb,
                                    m_i,
                                    h_k,
                                    h_v,
                                    self.gdn_repeat_interleave,
                                    eps,
                                    self.stream,
                                )
                            })
                        } else if self.use_gdn_wy && b_cnt == 1 && !slot_per_tok && t_per_seq >= 64 {
                            let (wy_w, wy_u, wy_l) = (
                                self.gdn_wy_w.as_ref().unwrap().ptr,
                                self.gdn_wy_u.as_ref().unwrap().ptr,
                                self.gdn_wy_l.as_ref().unwrap().ptr,
                            );
                            self.k.check("q4_gdn_wy_strided", unsafe {
                                (self.q4k.gdn_forward_devslot_wy_strided)(
                                    self.gdn_out_bf16.ptr,
                                    self.gdn_conv[gdn_idx].ptr,
                                    self.gdn_ssm[gdn_idx].ptr,
                                    self.gdn_qkv_silu_f32.ptr,
                                    self.gdn_g_tmp.ptr,
                                    self.gdn_beta_tmp.ptr,
                                    self.gdn_ssm_out_f32.ptr,
                                    wy_w,
                                    wy_u,
                                    wy_l,
                                    self.gdn_in_fused.ptr,
                                    gw.conv1d.ptr,
                                    gw.dt_bias.ptr,
                                    gw.a_log.ptr,
                                    gw.norm.ptr,
                                    self.prev_slots_dev.ptr,
                                    self.dst_slots_dev.ptr,
                                    t_per_seq,
                                    h_k,
                                    h_v,
                                    i32::from(has_init),
                                    self.gdn_repeat_interleave,
                                    eps,
                                    self.stream,
                                )
                            })
                        } else {
                            self.k.check("q4_gdn_devslot_strided", unsafe {
                                (self.q4k.gdn_forward_devslot_strided)(
                                    self.gdn_out_bf16.ptr,
                                    self.gdn_conv[gdn_idx].ptr,
                                    self.gdn_ssm[gdn_idx].ptr,
                                    self.gdn_qkv_silu_f32.ptr,
                                    self.gdn_g_tmp.ptr,
                                    self.gdn_beta_tmp.ptr,
                                    self.gdn_ssm_out_f32.ptr,
                                    self.gdn_in_fused.ptr,
                                    gw.conv1d.ptr,
                                    gw.dt_bias.ptr,
                                    gw.a_log.ptr,
                                    gw.norm.ptr,
                                    self.prev_slots_dev.ptr,
                                    self.dst_slots_dev.ptr,
                                    b_cnt,
                                    t_per_seq,
                                    h_k,
                                    h_v,
                                    i32::from(has_init),
                                    i32::from(slot_per_tok),
                                    self.gdn_repeat_interleave,
                                    eps,
                                    self.stream,
                                )
                            })
                        }
                    })?;
                    pspan(3, &mut || {
                        self.q4_linear("q4_gdn_out", self.block_out.ptr, self.gdn_out_bf16.ptr, gw.out_proj.ptr, c12l.gdn_out.as_ref(), m_i, h, gdn_v_dim, false)
                    })?;
                    gdn_idx += 1;
                }
                Qwen4MixerWeights::Qsa(qw) => {
                    let qg_dim = 2 * q_dim;
                    pspan(5, &mut || {
                        self.q4_linear("q4_qsa_qkv_all", self.qsa_qkv_fused.ptr, self.mixed.ptr, qw.qkv_proj.ptr, c12l.qsa_qkv.as_ref(), m_i, qg_dim + 2 * kv_dim, h, false)?;
                        self.k.check("q4_qsa_prep_qkv", unsafe {
                            (self.q4k.qsa_prep_qkv_strided)(
                                self.qsa_q.ptr,
                                self.qsa_gate.ptr,
                                self.qsa_k_cache[qsa_idx].ptr,
                                self.qsa_v_cache[qsa_idx].ptr,
                                self.qsa_qkv_fused.ptr,
                                qw.q_norm.ptr,
                                qw.k_norm.ptr,
                                self.pos_dev.ptr,
                                self.slots_dev.ptr,
                                m_i,
                                n_q,
                                n_kv,
                                n_rot,
                                theta,
                                eps,
                                self.stream,
                            )
                        })
                    })?;
                    // Always populate QSA indexer raw+compressed K so future ctx > 2048 works seamlessly!
                    let mut sel_ptr = 0u64;
                    pspan(6, &mut || {
                        self.q4_linear("q4_qsa_idx_qk", self.qsa_idx_qk.ptr, self.mixed.ptr, qw.idx_qk_proj.ptr, c12l.qsa_idx_qk.as_ref(), m_i, idx_qk_dim, h, false)?;
                        self.k.check("q4_qsa_idx_store_k", unsafe {
                            (self.q4k.qsa_idx_store_k)(
                                self.qsa_idx_raw_k[qsa_idx].ptr,
                                self.qsa_idx_comp_k[qsa_idx].ptr,
                                self.qsa_idx_qk.ptr,
                                qw.idx_k_norm.ptr,
                                self.pos_dev.ptr,
                                self.slots_dev.ptr,
                                m_i,
                                idx_qk_dim,
                                (Q4_IDX_N_Q_HEADS * Q4_IDX_HEAD_DIM) as i32,
                                n_rot,
                                theta,
                                eps,
                                self.stream,
                            )
                        })?;
                        if use_sparse_qsa {
                            let mut row_off = 0usize;
                            while row_off < m_usize {
                                let tile = (m_usize - row_off).min(Q4_IDX_SCORES_ROWS);
                                self.k.check("q4_qsa_idx_select", unsafe {
                                    (self.q4k.qsa_idx_select_topk)(
                                        self.qsa_sel_groups.ptr
                                            + (row_off * Q4_IDX_BUDGET_GROUPS * 4) as u64,
                                        self.qsa_idx_scores.ptr,
                                        self.qsa_idx_qk.ptr
                                            + (row_off * (idx_qk_dim as usize) * 2) as u64,
                                        qw.idx_q_norm.ptr,
                                        self.qsa_idx_comp_k[qsa_idx].ptr,
                                        self.pos_dev.ptr + (row_off * 4) as u64,
                                        self.tok_seq_dev.ptr + (row_off * 4) as u64,
                                        self.bt_dev.ptr,
                                        Q4_MAX_BLOCKS_PER_SEQ as i32,
                                        Q4_IDX_MAX_GROUPS_CAP as i32,
                                        tile as i32,
                                        idx_qk_dim,
                                        Q4_IDX_N_Q_HEADS as i32,
                                        n_rot,
                                        Q4_IDX_BUDGET_GROUPS as i32,
                                        theta,
                                        eps,
                                        self.stream,
                                    )
                                })?;
                                row_off += tile;
                            }
                            sel_ptr = self.qsa_sel_groups.ptr;
                        }
                        Ok(())
                    })?;
                    pspan(7, &mut || {
                        let qsa_fn = if self.use_qsa_wmma && m_i > 16 {
                            self.q4k.qsa_attn_flash_gated_wmma
                        } else {
                            self.q4k.qsa_attn_flash_gated
                        };
                        self.k.check("q4_qsa_flash_gated", unsafe {
                            qsa_fn(
                                self.qsa_attn_out.ptr,
                                self.qsa_flash_out.ptr,
                                self.qsa_flash_ml.ptr,
                                self.qsa_q.ptr,
                                self.qsa_gate.ptr,
                                self.qsa_k_cache[qsa_idx].ptr,
                                self.qsa_v_cache[qsa_idx].ptr,
                                sel_ptr,
                                self.pos_dev.ptr,
                                self.tok_seq_dev.ptr,
                                self.bt_dev.ptr,
                                Q4_MAX_BLOCKS_PER_SEQ as i32,
                                m_i,
                                n_q,
                                n_kv,
                                Q4_IDX_BUDGET_GROUPS as i32,
                                Q4_QSA_FLASH_SPLITS as i32,
                                1.0 / (hd as f32).sqrt(),
                                self.stream,
                            )
                        })
                    })?;
                    pspan(5, &mut || {
                        self.q4_linear("q4_qsa_o", self.block_out.ptr, self.qsa_attn_out.ptr, qw.o_proj.ptr, c12l.qsa_o.as_ref(), m_i, h, q_dim, false)
                    })?;
                    qsa_idx += 1;
                }
            }

            pspan(2, &mut || {
                self.k.check("q4_attn_inject", unsafe {
                    (self.q4k.mhc_post_inject)(
                        self.r_buf.ptr,
                        self.r_buf.ptr,
                        self.block_out.ptr,
                        self.hc_inject.ptr,
                        m_i,
                        h,
                        hc,
                        self.stream,
                    )
                })?;

                // Fused MLP mHC pre-read.
                self.hc_pre_read_fused(
                    layer.mlp_hc.hc_norm.ptr,
                    layer.mlp_hc.down_inject.ptr,
                    c12l.mlp_hc_di.as_ref(),
                    layer.mlp_hc.up.ptr,
                    c12l.mlp_hc_up.as_ref(),
                    m_i,
                )
            })?;

            // Fused Router + Shared Gate/Up/GateLogit GEMM + parallel warp top-8 & shared silu*up!
            let mw = &layer.moe;
            pspan(8, &mut || {
                self.q4_linear("q4_moe_in_all", self.moe_in_fused.ptr, self.mixed.ptr, mw.in_proj_all.ptr, c12l.moe_in.as_ref(), m_i, 1288, h, false)?;
                self.k.check("q4_moe_prep_fused", unsafe {
                    (self.q4k.moe_prep_fused)(
                        self.topk_ids.ptr,
                        self.topk_w.ptr,
                        self.sh_g.ptr,
                        self.sh_gate_logit.ptr,
                        self.moe_in_fused.ptr,
                        m_i,
                        n_exp,
                        inter,
                        topk,
                        1288,
                        self.stream,
                    )
                })
            })?;
            pspan(9, &mut || {
                if self.use_moe_cutlass && m_i >= self.moe_cutlass_min_m {
                    let s_tot = m_i * topk;
                    let mb = self.moe_cutlass_meta.ptr;
                    let exp_off_p = mb + (n_exp as u64) * 4;
                    let sf_off_p = mb + ((2 * n_exp + 1) as u64) * 4;
                    let act_ids_p = mb + ((4 * n_exp + 2) as u64) * 4;
                    let prob_gu_p = mb + ((5 * n_exp + 2) as u64) * 4;
                    let prob_dn_p = mb + ((8 * n_exp + 2) as u64) * 4;
                    self.k.check("q4_moe_nvfp4_meta_sq", unsafe {
                        (self.q4k.moe_nvfp4_meta_scatter_quant)(
                            self.moe_a_fp4.ptr,
                            self.moe_a_sf.ptr,
                            mb,
                            self.mixed.ptr,
                            self.topk_ids.ptr,
                            mw.inv_in_gu.ptr,
                            m_i,
                            n_exp,
                            topk,
                            h,
                            inter,
                            self.stream,
                        )
                    })?;
                    self.k.check("q4_cutlass_nvfp4_gate", unsafe {
                        (self.q4k.cutlass_nvfp4_group_mm)(
                            self.moe_inter.ptr,
                            self.moe_a_fp4.ptr,
                            mw.w_gate.ptr,
                            self.moe_a_sf.ptr,
                            mw.s_gate_swz.ptr,
                            mw.alpha_gate.ptr,
                            prob_gu_p,
                            exp_off_p,
                            sf_off_p,
                            act_ids_p,
                            n_exp,
                            s_tot,
                            inter,
                            h,
                            self.moe_cutlass_ws.ptr,
                            self.moe_cutlass_ws.bytes as u64,
                            self.stream,
                        )
                    })?;
                    self.k.check("q4_cutlass_nvfp4_up", unsafe {
                        (self.q4k.cutlass_nvfp4_group_mm)(
                            self.moe_u_bf16.ptr,
                            self.moe_a_fp4.ptr,
                            mw.w_up.ptr,
                            self.moe_a_sf.ptr,
                            mw.s_up_swz.ptr,
                            mw.alpha_up.ptr,
                            prob_gu_p,
                            exp_off_p,
                            sf_off_p,
                            act_ids_p,
                            n_exp,
                            s_tot,
                            inter,
                            h,
                            self.moe_cutlass_ws.ptr,
                            self.moe_cutlass_ws.bytes as u64,
                            self.stream,
                        )
                    })?;
                    self.k.check("q4_moe_nvfp4_silu_mul_q", unsafe {
                        (self.q4k.moe_nvfp4_silu_mul_quant)(
                            self.moe_h_fp4.ptr,
                            self.moe_h_sf.ptr,
                            self.moe_inter.ptr,
                            self.moe_u_bf16.ptr,
                            mw.inv_in_down.ptr,
                            mb,
                            m_i,
                            n_exp,
                            topk,
                            inter,
                            self.stream,
                        )
                    })?;
                    self.k.check("q4_cutlass_nvfp4_down", unsafe {
                        (self.q4k.cutlass_nvfp4_group_mm)(
                            self.moe_down_sorted.ptr,
                            self.moe_h_fp4.ptr,
                            mw.w_down.ptr,
                            self.moe_h_sf.ptr,
                            mw.s_down_swz.ptr,
                            mw.alpha_down.ptr,
                            prob_dn_p,
                            exp_off_p,
                            sf_off_p,
                            act_ids_p,
                            n_exp,
                            s_tot,
                            h,
                            inter,
                            self.moe_cutlass_ws.ptr,
                            self.moe_cutlass_ws.bytes as u64,
                            self.stream,
                        )
                    })?;
                    self.k.check("q4_moe_nvfp4_reduce", unsafe {
                        (self.q4k.moe_nvfp4_weighted_reduce)(
                            self.block_out.ptr,
                            self.moe_down_sorted.ptr,
                            self.topk_w.ptr,
                            mb,
                            m_i,
                            n_exp,
                            topk,
                            h,
                            self.stream,
                        )
                    })
                } else if m_i >= self.moe_grouped_min_m {
                    self.k.check("q4_nvfp4_moe_grouped", unsafe {
                        (self.q4k.nvfp4_moe_grouped)(
                            self.block_out.ptr,
                            self.moe_inter.ptr,
                            self.moe_down_sorted.ptr,
                            self.moe_sort_meta.ptr,
                            self.mixed.ptr,
                            self.topk_ids.ptr,
                            self.topk_w.ptr,
                            mw.w_gate.ptr,
                            mw.s_gate.ptr,
                            mw.s2_gate.ptr,
                            mw.w_up.ptr,
                            mw.s_up.ptr,
                            mw.s2_up.ptr,
                            mw.w_down.ptr,
                            mw.s_down.ptr,
                            mw.s2_down.ptr,
                            m_i,
                            n_exp,
                            topk,
                            h,
                            inter,
                            self.stream,
                        )
                    })
                } else {
                    self.k.check("q4_nvfp4_moe", unsafe {
                        (self.q4k.nvfp4_moe)(
                            self.block_out.ptr,
                            self.moe_inter.ptr,
                            self.mixed.ptr,
                            self.topk_ids.ptr,
                            self.topk_w.ptr,
                            mw.w_gate.ptr,
                            mw.s_gate.ptr,
                            mw.s2_gate.ptr,
                            mw.w_up.ptr,
                            mw.s_up.ptr,
                            mw.s2_up.ptr,
                            mw.w_down.ptr,
                            mw.s_down.ptr,
                            mw.s2_down.ptr,
                            m_i,
                            topk,
                            h,
                            inter,
                            self.stream,
                        )
                    })
                }
            })?;
            pspan(10, &mut || {
                self.q4_linear("q4_sh_down", self.sh_o.ptr, self.sh_g.ptr, mw.shared_down.ptr, c12l.sh_down.as_ref(), m_i, h, inter, false)
            })?;
            pspan(2, &mut || {
                self.k.check("q4_add_shared_mhc_inject", unsafe {
                    (self.q4k.add_shared_mhc_inject)(
                        self.r_buf.ptr,
                        self.r_buf.ptr,
                        self.block_out.ptr,
                        self.sh_o.ptr,
                        self.sh_gate_logit.ptr,
                        self.hc_inject.ptr,
                        m_i,
                        h,
                        hc,
                        self.stream,
                    )
                })
            })?;
        }

        // Final readout mixer (NO model.norm!).
        pspan(2, &mut || self.hc_pre_read_final(m_i))?;

        let vocab = tc.vocab_size as i32;
        pspan(11, &mut || {
            if lm_head_all_rows {
                self.q4_linear("q4_lm_head_all", self.logits_f32.ptr, self.mixed.ptr, self.w.lm_head.ptr, self.c12.lm_head.as_ref(), m_i, vocab, h, true)
            } else if let Some(vb) = varlen_prefill_b {
                self.k.check("q4_gather_last", unsafe {
                    (self.k.gather_rows_bf16)(
                        self.sh_o.ptr,
                        self.mixed.ptr,
                        self.last_idx_dev.ptr,
                        vb,
                        h,
                        self.stream,
                    )
                })?;
                self.q4_linear("q4_lm_head_vbatch", self.logits_f32.ptr, self.sh_o.ptr, self.w.lm_head.ptr, self.c12.lm_head.as_ref(), vb, vocab, h, true)
            } else {
                let last_h = self.mixed.ptr + ((m_usize - 1) as u64) * (h as u64) * 2;
                self.q4_linear("q4_lm_head_last", self.logits_f32.ptr, last_h, self.w.lm_head.ptr, self.c12.lm_head.as_ref(), 1, vocab, h, true)
            }
        })?;
        Ok(())
    }

    fn upload_ple_rows(&mut self, tokens: &[u32], prev_tokens: [i64; PLE_NGRAM_SIZE - 1]) -> Result<(), String> {
        if let Some(ref ple) = self.w.ple_table {
            let mut row_ids = Vec::with_capacity(tokens.len() * PLE_N_HEADS);
            ple.consts.compute_rows(tokens, prev_tokens, &mut row_ids);
            let need = tokens.len() * PLE_EMBED_DIM * 2;
            debug_assert_eq!(row_ids.len() * PLE_ROW_BYTES, need);
            ple.gather_rows(&row_ids, &mut self.pin_ple.as_mut_slice()[..need])?;
            self.drv.htod(self.ple_emb_dev.ptr, &self.pin_ple.as_slice()[..need], self.stream)?;
        }
        Ok(())
    }

    fn upload_ple_rows_batch(&mut self, seqs: &[Q4BatchSeq<'_>], b_pad: usize) -> Result<(), String> {
        if let Some(ref ple) = self.w.ple_table {
            let b_cnt = seqs.len();
            let row_bytes = PLE_EMBED_DIM * 2;
            let total_bytes = b_pad * row_bytes;
            let dst = &mut self.pin_ple.as_mut_slice()[..total_bytes];
            let mut row_ids = Vec::with_capacity(b_cnt * PLE_N_HEADS);
            for seq in seqs {
                let mut one = Vec::with_capacity(PLE_N_HEADS);
                ple.consts.compute_rows(&[seq.tok], seq.prev_tokens, &mut one);
                row_ids.extend_from_slice(&one);
            }
            ple.gather_rows(&row_ids, &mut dst[..b_cnt * row_bytes])?;
            if b_pad > b_cnt {
                let src0 = dst[0..row_bytes].to_vec();
                for b in b_cnt..b_pad {
                    dst[b * row_bytes..(b + 1) * row_bytes].copy_from_slice(&src0);
                }
            }
            self.drv.htod(self.ple_emb_dev.ptr, &self.pin_ple.as_slice()[..total_bytes], self.stream)?;
        }
        Ok(())
    }

    /// Execute one forward chunk `[T]` for sequence 0 (prefill, solo decode, or verify).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_chunk(
        &mut self,
        tokens: &[u32],
        positions: &[i32],
        slots: &[i32],
        block_table: &[i32],
        prev_tokens: [i64; PLE_NGRAM_SIZE - 1],
        prev_slot: i32,
        dst_slots: &[i32],
        has_init: bool,
        slot_per_tok: bool,
        lm_head_all_rows: bool,
        capture_dflash_taps: bool,
    ) -> Result<(), String> {
        let m = tokens.len();
        if m == 0 || m > self.max_t {
            return Err(format!("Qwen4 invalid chunk len {m} (max_t={})", self.max_t));
        }
        let ids_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let tok_seq = vec![0i32; m];
        let max_pos = positions.iter().copied().max().unwrap_or(0);
        let use_sparse = max_pos >= (Q4_IDX_BUDGET_GROUPS as i32) * 4;
        let ple_slot = [if has_init && prev_slot >= 0 { prev_slot } else { dst_slots[0] }];
        let prev_sl = [prev_slot];
        let as_b = |s: &[i32]| unsafe {
            std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s))
        };
        self.drv.htod(self.ids_dev.ptr, as_b(&ids_i32), self.stream)?;
        self.drv.htod(self.pos_dev.ptr, as_b(positions), self.stream)?;
        self.drv.htod(self.slots_dev.ptr, as_b(slots), self.stream)?;
        self.drv.htod(self.tok_seq_dev.ptr, as_b(&tok_seq), self.stream)?;
        self.drv.htod(self.prev_slots_dev.ptr, as_b(&prev_sl), self.stream)?;
        self.drv.htod(self.dst_slots_dev.ptr, as_b(dst_slots), self.stream)?;
        self.drv.htod(self.ple_slots_dev.ptr, as_b(&ple_slot), self.stream)?;
        self.drv.htod(self.bt_dev.ptr, as_b(block_table), self.stream)?;

        // Fast CUDA-graph path for solo BS=1 decode (`m == 1`, `has_init`, `!lm_head_all_rows`, `!capture_dflash_taps`).
        let can_graph_bs1 = !self.graph_disabled && m == 1 && has_init && !slot_per_tok && !lm_head_all_rows && !capture_dflash_taps;
        if can_graph_bs1 {
            self.upload_ple_rows(tokens, prev_tokens)?;
            let bucket = u8::from(use_sparse);
            if let Some(g) = self.decode_bs1_graphs.get(&bucket) {
                return g.launch(self.stream);
            }
            self.enqueue_body(1, 1, true, false, false, false, use_sparse, None, None)?;
            self.drv.sync_stream(self.stream)?;
            self.drv.begin_capture(self.stream)?;
            let cap = self.enqueue_body(1, 1, true, false, false, false, use_sparse, None, None);
            let g = self.drv.end_capture_instantiate(self.stream)?;
            cap?;
            self.decode_bs1_graphs.insert(bucket, g);
            eprintln!("[aiko-infer][Qwen4] Captured decode_bs1 CUDA graph (sparse={use_sparse})");
            return Ok(());
        }

        self.upload_ple_rows(tokens, prev_tokens)?;
        if let Some(ref prof) = self.prof {
            prof.reset();
        }
        self.enqueue_body(
            1,
            m as i32,
            has_init,
            slot_per_tok,
            lm_head_all_rows,
            capture_dflash_taps,
            use_sparse,
            None,
            None,
        )?;
        if let Some(ref prof) = self.prof {
            let _ = self.drv.sync_stream(self.stream);
            prof.flush(&self.drv, &format!("chunk(M={m},pos0={},sp={use_sparse})", positions[0]));
        }
        Ok(())
    }

    /// True batched CUDA-graphed decode for `B` active sequences (`T=1` per sequence)!
    pub fn forward_decode_batch(
        &mut self,
        seqs: &[Q4BatchSeq<'_>],
        out_tokens: &mut Vec<u32>,
    ) -> Result<(), String> {
        let b_cnt = seqs.len();
        if b_cnt == 0 {
            out_tokens.clear();
            return Ok(());
        }
        if b_cnt > Q4_MAX_BATCH_SEQS {
            return Err(format!("Qwen4 batch size {b_cnt} > {Q4_MAX_BATCH_SEQS}"));
        }
        if b_cnt == 1 {
            let s = &seqs[0];
            self.forward_chunk(
                &[s.tok],
                &[s.pos],
                &[s.kv_slot],
                s.block_table,
                s.prev_tokens,
                s.state_slot,
                &[s.state_slot],
                true,
                false,
                false,
                false,
            )?;
            let tok = self.sample_last_full(s.temp, s.min_p, s.top_k, s.top_p, s.seed, (s.pos + 1) as i64)?;
            out_tokens.clear();
            out_tokens.push(tok);
            return Ok(());
        }

        let b_pad = match b_cnt {
            2 => 2,
            3..=4 => 4,
            5..=8 => 8,
            _ => 16,
        };
        let mut max_pos = 0i32;
        let mut ids = Vec::with_capacity(b_pad);
        let mut pos = Vec::with_capacity(b_pad);
        let mut kv_slots = Vec::with_capacity(b_pad);
        let mut tok_seq = Vec::with_capacity(b_pad);
        let mut state_slots = Vec::with_capacity(b_pad);
        let bt_row_bytes = Q4_MAX_BLOCKS_PER_SEQ * 4;
        for (i, s) in seqs.iter().enumerate() {
            max_pos = max_pos.max(s.pos);
            ids.push(s.tok as i32);
            pos.push(s.pos);
            kv_slots.push(s.kv_slot);
            tok_seq.push(i as i32);
            state_slots.push(s.state_slot);
            let copy_n = (s.block_table.len() * 4).min(bt_row_bytes);
            let row_src = unsafe {
                std::slice::from_raw_parts(s.block_table.as_ptr().cast::<u8>(), copy_n)
            };
            self.drv
                .htod(self.bt_dev.ptr + (i * bt_row_bytes) as u64, row_src, self.stream)?;
        }
        // Pad unused batch lanes safely onto dummy_state_slot and pos=-1 (QSA skips pos<0!).
        for _ in b_cnt..b_pad {
            ids.push(0);
            pos.push(-1);
            kv_slots.push(-1);
            tok_seq.push(0);
            state_slots.push(self.dummy_state_slot);
        }
        let use_sparse = max_pos >= (Q4_IDX_BUDGET_GROUPS as i32) * 4;
        let as_b = |s: &[i32]| unsafe {
            std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s))
        };
        self.drv.htod(self.ids_dev.ptr, as_b(&ids), self.stream)?;
        self.drv.htod(self.pos_dev.ptr, as_b(&pos), self.stream)?;
        self.drv.htod(self.slots_dev.ptr, as_b(&kv_slots), self.stream)?;
        self.drv.htod(self.tok_seq_dev.ptr, as_b(&tok_seq), self.stream)?;
        self.drv.htod(self.prev_slots_dev.ptr, as_b(&state_slots), self.stream)?;
        self.drv.htod(self.dst_slots_dev.ptr, as_b(&state_slots), self.stream)?;
        self.drv.htod(self.ple_slots_dev.ptr, as_b(&state_slots), self.stream)?;
        self.upload_ple_rows_batch(seqs, b_pad)?;

        let gkey = (b_pad, u8::from(use_sparse));
        if !self.graph_disabled {
            if let Some(g) = self.batch_decode_graphs.get(&gkey) {
                g.launch(self.stream)?;
            } else {
                self.enqueue_body(b_pad as i32, 1, true, false, true, false, use_sparse, None, None)?;
                self.drv.sync_stream(self.stream)?;
                self.drv.begin_capture(self.stream)?;
                let cap = self.enqueue_body(b_pad as i32, 1, true, false, true, false, use_sparse, None, None);
                let g = self.drv.end_capture_instantiate(self.stream)?;
                cap?;
                self.batch_decode_graphs.insert(gkey, g);
                eprintln!("[aiko-infer][Qwen4] Captured batch_decode CUDA graph (B_pad={b_pad}, sparse={use_sparse})");
            }
        } else {
            if let Some(ref prof) = self.prof {
                prof.reset();
            }
            self.enqueue_body(b_pad as i32, 1, true, false, true, false, use_sparse, None, None)?;
        }

        // Batched GPU Top-K sampling across all B sequences in 1 launch (<= 256 B/seq D2H!).
        let vocab = self.w.cfg.text_config.vocab_size;
        let max_k = seqs
            .iter()
            .map(|s| if s.temp <= 0.0 { 1 } else if s.top_k > 0 { s.top_k.min(32) } else { 32 })
            .max()
            .unwrap_or(1)
            .clamp(1, 32);
        let topk_ws = self
            .k
            .topk_f32_batched_ws
            .ok_or_else(|| "missing topk_f32_batched_ws".to_string())?;
        self.k.check("q4_batch_topk_ws", unsafe {
            topk_ws(
                self.sample_topk_ids.ptr,
                self.sample_topk_vals.ptr,
                self.sample_part_ids.ptr,
                self.sample_part_vals.ptr,
                self.logits_f32.ptr,
                b_cnt as i32,
                vocab as i32,
                max_k as i32,
                self.stream,
            )
        })?;
        let n_bytes = b_cnt * max_k * 4;
        self.drv.dtoh(&mut self.pin_topk_ids.as_mut_slice()[..n_bytes], self.sample_topk_ids.ptr, self.stream)?;
        self.drv.dtoh(&mut self.pin_topk_vals.as_mut_slice()[..n_bytes], self.sample_topk_vals.ptr, self.stream)?;
        self.wait_stream()?;
        if let Some(ref prof) = self.prof {
            prof.flush(&self.drv, &format!("batch(B={b_cnt},pad={b_pad},maxp={max_pos},sp={use_sparse})"));
        }

        out_tokens.clear();
        let all_ids: &[i32] = unsafe {
            std::slice::from_raw_parts(self.pin_topk_ids.as_slice().as_ptr().cast(), b_cnt * max_k)
        };
        let all_vals: &[f32] = unsafe {
            std::slice::from_raw_parts(self.pin_topk_vals.as_slice().as_ptr().cast(), b_cnt * max_k)
        };
        for (i, s) in seqs.iter().enumerate() {
            let row_i = &all_ids[i * max_k..(i + 1) * max_k];
            let row_v = &all_vals[i * max_k..(i + 1) * max_k];
            if s.temp <= 0.0 {
                out_tokens.push(row_i[0].max(0) as u32);
                continue;
            }
            let k_eff = if s.top_k > 0 { s.top_k.min(max_k) } else { max_k };
            out_tokens.push(sample_from_sorted_topk(
                &row_i[..k_eff],
                &row_v[..k_eff],
                s.temp,
                s.min_p,
                s.top_p,
                s.seed,
                (s.pos + 1) as i64,
            ));
        }
        Ok(())
    }

    pub fn read_last_logits_f32(&mut self, out: &mut [f32]) -> Result<(), String> {
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(out))
        };
        self.drv.dtoh(bytes, self.logits_f32.ptr, self.stream)?;
        self.wait_stream()
    }

    pub fn sample_last_filtered(
        &mut self,
        inv_temp: f32,
        min_p_cutoff: f32,
    ) -> Result<AikoSampleFilterOut, String> {
        let vocab = self.w.cfg.text_config.vocab_size as i32;
        self.k.check("q4_sample_filter", unsafe {
            (self.k.sample_filter_f32)(
                self.filter_out_dev.ptr,
                self.filter_ws_max.ptr,
                self.filter_ws_idx.ptr,
                self.logits_f32.ptr,
                vocab,
                inv_temp,
                min_p_cutoff,
                self.stream,
            )
        })?;
        let sz = std::mem::size_of::<AikoSampleFilterOut>();
        self.drv
            .dtoh(&mut self.pin_filter.as_mut_slice()[..sz], self.filter_out_dev.ptr, self.stream)?;
        self.wait_stream()?;
        let out = unsafe {
            std::ptr::read_unaligned(self.pin_filter.as_slice().as_ptr().cast::<AikoSampleFilterOut>())
        };
        Ok(out)
    }

    pub fn sample_last_full(
        &mut self,
        temp: f32,
        min_p: f32,
        top_k: usize,
        top_p: f32,
        seed: u64,
        pos: i64,
    ) -> Result<u32, String> {
        let vocab = self.w.cfg.text_config.vocab_size;
        if temp <= 0.0 {
            let filt = self.sample_last_filtered(1.0, -1e30)?;
            return Ok(filt.argmax.max(0) as u32);
        }
        let inv_t = 1.0 / temp;
        let min_p_cut = if min_p > 0.0 { min_p.ln() } else { -1e30 };
        if top_k == 0 && (top_p <= 0.0 || top_p >= 1.0) {
            let filt = self.sample_last_filtered(inv_t, min_p_cut)?;
            if filt.overflow == 0 && filt.count > 0 {
                let n = (filt.count as usize).min(filt.ids.len());
                let mut sum_w = 0.0_f32;
                let zmax = filt.max_logit;
                let mut probs = vec![0.0_f32; n];
                for (i, p) in probs.iter_mut().enumerate() {
                    let w = ((filt.logits[i] - zmax) * inv_t).exp();
                    *p = w;
                    sum_w += w;
                }
                let u = splitmix_u01(seed, pos);
                let mut cdf = 0.0_f64;
                if sum_w > 0.0 {
                    for (i, &w) in probs.iter().enumerate() {
                        cdf += (w / sum_w) as f64;
                        if u <= cdf {
                            return Ok(filt.ids[i].max(0) as u32);
                        }
                    }
                }
                return Ok(filt.argmax.max(0) as u32);
            }
        }
        if top_k > 0 && top_k <= 32 {
            if let Some(topk_ws) = self.k.topk_f32_batched_ws {
                self.k.check("q4_sample_topk_ws", unsafe {
                    topk_ws(
                        self.sample_topk_ids.ptr,
                        self.sample_topk_vals.ptr,
                        self.sample_part_ids.ptr,
                        self.sample_part_vals.ptr,
                        self.logits_f32.ptr,
                        1,
                        vocab as i32,
                        top_k as i32,
                        self.stream,
                    )
                })?;
                let n_b = top_k * 4;
                self.drv.dtoh(&mut self.pin_topk_ids.as_mut_slice()[..n_b], self.sample_topk_ids.ptr, self.stream)?;
                self.drv.dtoh(&mut self.pin_topk_vals.as_mut_slice()[..n_b], self.sample_topk_vals.ptr, self.stream)?;
                self.wait_stream()?;
                let ids: &[i32] = unsafe {
                    std::slice::from_raw_parts(self.pin_topk_ids.as_slice().as_ptr().cast(), top_k)
                };
                let vals: &[f32] = unsafe {
                    std::slice::from_raw_parts(self.pin_topk_vals.as_slice().as_ptr().cast(), top_k)
                };
                return Ok(sample_from_sorted_topk(ids, vals, temp, min_p, top_p, seed, pos));
            }
        }
        let mut logits = vec![0.0_f32; vocab];
        self.read_last_logits_f32(&mut logits)?;
        let k_eff = if top_k > 0 { top_k.min(vocab) } else { 128.min(vocab) };
        let mut idxs: Vec<usize> = (0..vocab).collect();
        idxs.select_nth_unstable_by(k_eff.saturating_sub(1), |&a, &b| {
            logits[b].total_cmp(&logits[a])
        });
        idxs.truncate(k_eff);
        idxs.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        let s_ids: Vec<i32> = idxs.iter().map(|&i| i as i32).collect();
        let s_vals: Vec<f32> = idxs.iter().map(|&i| logits[i]).collect();
        Ok(sample_from_sorted_topk(&s_ids, &s_vals, temp, min_p, top_p, seed, pos))
    }

    /// Chunked prefill supporting `start_pos > 0`, state snapshots, and deferred final DF2 ingest.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prefill_paged_prefix_ex(
        &mut self,
        tokens: &[u32],
        block_table: &[i32],
        state_slot: i32,
        start_pos: usize,
        save_boundary: Option<usize>,
        snap_slot: Option<i32>,
        capture_dflash_taps: bool,
        defer_last_df_ingest: bool,
    ) -> Result<usize, String> {
        let m = tokens.len();
        if m == 0 || m > self.max_seq_len {
            return Err(format!("Qwen4 prefill len {m} out of range (max={})", self.max_seq_len));
        }
        if start_pos >= m {
            return Err(format!("Qwen4 start_pos {start_pos} >= prompt_len {m}"));
        }
        if capture_dflash_taps {
            let df_max = self
                .dflash
                .as_ref()
                .ok_or_else(|| "DFlash-2 drafter is not loaded".to_string())?
                .total_kv_slots;
            if m > df_max {
                return Err(format!("Qwen4 DFlash-2 prefill {m} > df_max_ctx={df_max}"));
            }
        }
        if start_pos == 0 {
            let h_d = self.w.cfg.text_config.hidden_size * self.w.cfg.text_config.hc_count;
            let hist_bytes = 9 * h_d * 4;
            self.drv.memset_zero(
                self.ple_history.ptr + (state_slot as u64) * (hist_bytes as u64),
                hist_bytes,
                self.stream,
            )?;
        }

        let chunk_cap = self.max_t;
        let mut off = start_pos;
        let mut saved = false;
        let mut deferred_c_len = 0usize;
        while off < m {
            let mut c_len = (m - off).min(chunk_cap);
            if !saved {
                if let (Some(sb), Some(_)) = (save_boundary, snap_slot) {
                    if sb > off && sb < off + c_len {
                        c_len = sb - off;
                    }
                }
            }
            let is_last = off + c_len >= m;
            let chunk_toks = &tokens[off..off + c_len];
            let positions: Vec<i32> = (off..off + c_len).map(|p| p as i32).collect();
            let slots: Vec<i32> = (off..off + c_len)
                .map(|p| (block_table[p / Q4_KV_BLOCK_SIZE] << 6) | ((p & 63) as i32))
                .collect();
            let dst_slots = [state_slot];
            let prev = [
                if off >= 2 { tokens[off - 2] as i64 } else { -1 },
                if off >= 1 { tokens[off - 1] as i64 } else { -1 },
            ];
            self.forward_chunk(
                chunk_toks,
                &positions,
                &slots,
                block_table,
                prev,
                state_slot,
                &dst_slots,
                off > 0,
                false,
                false,
                capture_dflash_taps,
            )?;
            if capture_dflash_taps {
                if is_last && defer_last_df_ingest {
                    deferred_c_len = c_len;
                } else if let Some(ref df) = self.dflash {
                    df.ingest_context(
                        &self.k,
                        self.lt_ws.ptr,
                        self.lt_ws.bytes as u64,
                        c_len,
                        self.pos_dev.ptr,
                        self.pos_dev.ptr,
                        self.stream,
                    )?;
                }
            }
            off += c_len;
            if !saved {
                if let (Some(sb), Some(ss)) = (save_boundary, snap_slot) {
                    if off == sb {
                        self.copy_state_slot(state_slot, ss)?;
                        saved = true;
                    }
                }
            }
        }
        Ok(deferred_c_len)
    }

    pub fn finish_deferred_dflash_ingest(&mut self, last_c_len: usize) -> Result<(), String> {
        if last_c_len == 0 {
            return Ok(());
        }
        if let Some(ref df) = self.dflash {
            df.ingest_context(
                &self.k,
                self.lt_ws.ptr,
                self.lt_ws.bytes as u64,
                last_c_len,
                self.pos_dev.ptr,
                self.pos_dev.ptr,
                self.stream,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_prefill_paged_prefix(
        &mut self,
        tokens: &[u32],
        block_table: &[i32],
        state_slot: i32,
        start_pos: usize,
        save_boundary: Option<usize>,
        snap_slot: Option<i32>,
        capture_dflash_taps: bool,
    ) -> Result<(), String> {
        self.forward_prefill_paged_prefix_ex(
            tokens,
            block_table,
            state_slot,
            start_pos,
            save_boundary,
            snap_slot,
            capture_dflash_taps,
            false,
        )?;
        Ok(())
    }

    /// True batched multi-sequence prefill (varlen PLE + GDN + QSA + MoE + batched Top-K!).
    pub fn forward_prefill_paged_batch(
        &mut self,
        reqs: &[Q4PrefillBatchReq<'_>],
        out_tokens: &mut Vec<u32>,
    ) -> Result<(), String> {
        let b_cnt = reqs.len();
        if b_cnt == 0 {
            out_tokens.clear();
            return Ok(());
        }
        if b_cnt > Q4_MAX_BATCH_SEQS {
            return Err(format!("Qwen4 prefill batch {b_cnt} > {Q4_MAX_BATCH_SEQS}"));
        }
        let h_d = self.w.cfg.text_config.hidden_size * self.w.cfg.text_config.hc_count;
        let hist_bytes = 9 * h_d * 4;
        let bt_row_bytes = Q4_MAX_BLOCKS_PER_SEQ * 4;

        let mut total_t = 0usize;
        for r in reqs {
            total_t += r.tokens.len().saturating_sub(r.start_pos);
        }
        if total_t == 0 || total_t > self.max_t {
            return Err(format!("Qwen4 varlen prefill total_t={total_t} out of range (max_t={})", self.max_t));
        }

        let mut ids: Vec<i32> = Vec::with_capacity(total_t);
        let mut pos: Vec<i32> = Vec::with_capacity(total_t);
        let mut slots: Vec<i32> = Vec::with_capacity(total_t);
        let mut tok_seq: Vec<i32> = Vec::with_capacity(total_t);
        let mut seq_starts: Vec<i32> = Vec::with_capacity(b_cnt + 1);
        let mut state_slots: Vec<i32> = Vec::with_capacity(b_cnt);
        let mut has_init_v: Vec<i32> = Vec::with_capacity(b_cnt);
        let mut last_idx: Vec<i32> = Vec::with_capacity(b_cnt);
        let mut all_row_ids: Vec<u32> = Vec::with_capacity(total_t * PLE_N_HEADS);
        let mut max_pos = 0i32;

        seq_starts.push(0);
        for (i, r) in reqs.iter().enumerate() {
            if r.start_pos == 0 {
                self.drv.memset_zero(
                    self.ple_history.ptr + (r.state_slot as u64) * (hist_bytes as u64),
                    hist_bytes,
                    self.stream,
                )?;
            }
            let tail = &r.tokens[r.start_pos..];
            if let Some(ref ple) = self.w.ple_table {
                let prev = [
                    if r.start_pos >= 2 { r.tokens[r.start_pos - 2] as i64 } else { -1 },
                    if r.start_pos >= 1 { r.tokens[r.start_pos - 1] as i64 } else { -1 },
                ];
                let mut one = Vec::with_capacity(tail.len() * PLE_N_HEADS);
                ple.consts.compute_rows(tail, prev, &mut one);
                all_row_ids.extend_from_slice(&one);
            }
            for (j, &t) in tail.iter().enumerate() {
                let p = r.start_pos + j;
                max_pos = max_pos.max(p as i32);
                ids.push(t as i32);
                pos.push(p as i32);
                slots.push((r.block_table[p / Q4_KV_BLOCK_SIZE] << 6) | ((p & 63) as i32));
                tok_seq.push(i as i32);
            }
            let copy_n = (r.block_table.len() * 4).min(bt_row_bytes);
            let row_src = unsafe {
                std::slice::from_raw_parts(r.block_table.as_ptr().cast::<u8>(), copy_n)
            };
            self.drv
                .htod(self.bt_dev.ptr + (i * bt_row_bytes) as u64, row_src, self.stream)?;
            state_slots.push(r.state_slot);
            has_init_v.push(i32::from(r.start_pos > 0));
            seq_starts.push(ids.len() as i32);
            last_idx.push((ids.len() - 1) as i32);
        }

        if let Some(ref ple) = self.w.ple_table {
            let need = total_t * PLE_EMBED_DIM * 2;
            ple.gather_rows(&all_row_ids, &mut self.pin_ple.as_mut_slice()[..need])?;
            self.drv.htod(self.ple_emb_dev.ptr, &self.pin_ple.as_slice()[..need], self.stream)?;
        }
        let as_b = |s: &[i32]| unsafe {
            std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s))
        };
        self.drv.htod(self.ids_dev.ptr, as_b(&ids), self.stream)?;
        self.drv.htod(self.pos_dev.ptr, as_b(&pos), self.stream)?;
        self.drv.htod(self.slots_dev.ptr, as_b(&slots), self.stream)?;
        self.drv.htod(self.tok_seq_dev.ptr, as_b(&tok_seq), self.stream)?;
        self.drv.htod(self.seq_starts_dev.ptr, as_b(&seq_starts), self.stream)?;
        self.drv.htod(self.prev_slots_dev.ptr, as_b(&state_slots), self.stream)?;
        self.drv.htod(self.dst_slots_dev.ptr, as_b(&state_slots), self.stream)?;
        self.drv.htod(self.ple_slots_dev.ptr, as_b(&state_slots), self.stream)?;
        self.drv.htod(self.has_init_dev.ptr, as_b(&has_init_v), self.stream)?;
        self.drv.htod(self.last_idx_dev.ptr, as_b(&last_idx), self.stream)?;

        let use_sparse = max_pos >= (Q4_IDX_BUDGET_GROUPS as i32) * 4;
        if let Some(ref prof) = self.prof {
            prof.reset();
        }
        self.enqueue_body(
            1,
            total_t as i32,
            false,
            false,
            false,
            false,
            use_sparse,
            None,
            Some(b_cnt as i32),
        )?;

        let vocab = self.w.cfg.text_config.vocab_size;
        let max_k = reqs
            .iter()
            .map(|r| if r.temp <= 0.0 { 1 } else if r.top_k > 0 { r.top_k.min(32) } else { 32 })
            .max()
            .unwrap_or(1)
            .clamp(1, 32);
        let topk_ws = self
            .k
            .topk_f32_batched_ws
            .ok_or_else(|| "missing topk_f32_batched_ws".to_string())?;
        self.k.check("q4_batch_pf_topk_ws", unsafe {
            topk_ws(
                self.sample_topk_ids.ptr,
                self.sample_topk_vals.ptr,
                self.sample_part_ids.ptr,
                self.sample_part_vals.ptr,
                self.logits_f32.ptr,
                b_cnt as i32,
                vocab as i32,
                max_k as i32,
                self.stream,
            )
        })?;
        let n_bytes = b_cnt * max_k * 4;
        self.drv.dtoh(&mut self.pin_topk_ids.as_mut_slice()[..n_bytes], self.sample_topk_ids.ptr, self.stream)?;
        self.drv.dtoh(&mut self.pin_topk_vals.as_mut_slice()[..n_bytes], self.sample_topk_vals.ptr, self.stream)?;
        self.wait_stream()?;
        if let Some(ref prof) = self.prof {
            prof.flush(&self.drv, &format!("vbatch_pf(B={b_cnt},T={total_t},sp={use_sparse})"));
        }
        out_tokens.clear();
        let all_ids: &[i32] = unsafe {
            std::slice::from_raw_parts(self.pin_topk_ids.as_slice().as_ptr().cast(), b_cnt * max_k)
        };
        let all_vals: &[f32] = unsafe {
            std::slice::from_raw_parts(self.pin_topk_vals.as_slice().as_ptr().cast(), b_cnt * max_k)
        };
        for (i, r) in reqs.iter().enumerate() {
            let row_i = &all_ids[i * max_k..(i + 1) * max_k];
            let row_v = &all_vals[i * max_k..(i + 1) * max_k];
            if r.temp <= 0.0 {
                out_tokens.push(row_i[0].max(0) as u32);
                continue;
            }
            let k_eff = if r.top_k > 0 { r.top_k.min(max_k) } else { max_k };
            out_tokens.push(sample_from_sorted_topk(
                &row_i[..k_eff],
                &row_v[..k_eff],
                r.temp,
                r.min_p,
                r.top_p,
                r.seed,
                r.tokens.len() as i64,
            ));
        }
        Ok(())
    }

    pub fn forward_prefill_paged(
        &mut self,
        tokens: &[u32],
        block_table: &[i32],
        state_slot: i32,
        capture_dflash_taps: bool,
    ) -> Result<(), String> {
        self.forward_prefill_paged_prefix(tokens, block_table, state_slot, 0, None, None, capture_dflash_taps)
    }

    /// CUDA-graphed BS=1 Qwen4 DFlash-2 draft + target verify (`block_size=8, K=7`)
    /// with zero-sync GPU PLE rollback (`aiko_q4_ple_history_rollback`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_dflash2_draft_and_verify_bs1(
        &mut self,
        anchor_tok: u32,
        target_pos: usize,
        prev_tokens: [i64; PLE_NGRAM_SIZE - 1],
        prev_commit_slot: i32,
        dst_slots: &[i32],
        block_table: &[i32],
        temp: f32,
        min_p: f32,
        top_k: usize,
        top_p: f32,
        seed: u64,
        out_emitted: &mut Vec<u32>,
    ) -> Result<usize, String> {
        let mut df = self
            .dflash
            .take()
            .ok_or_else(|| "Qwen4 DFlash-2 drafter is not loaded".to_string())?;
        let blk = df.block_size();
        let k_steps = df.num_spec_tokens();
        let m = blk;
        if target_pos + m > df.total_kv_slots || target_pos + m > self.max_seq_len {
            self.dflash = Some(df);
            return Err("Qwen4 DFlash-2 context overflow".to_string());
        }
        if dst_slots.len() < m {
            self.dflash = Some(df);
            return Err("Qwen4 DFlash-2 need m state slots".to_string());
        }

        let as_b_i32 = |s: &[i32]| unsafe {
            std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s))
        };
        let as_b_f32 = |s: &[f32]| unsafe {
            std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s))
        };
        let as_b_u64 = |s: &[u64]| unsafe {
            std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s))
        };
        let mask_id = df.mask_token_id() as i32;
        let q_ids: Vec<i32> = (0..blk)
            .map(|i| if i == 0 { anchor_tok as i32 } else { mask_id })
            .collect();
        let q_pos: Vec<i32> = (0..blk).map(|i| (target_pos + i) as i32).collect();
        let q_slots: Vec<i32> = q_pos.clone();
        let q_tok_seq = vec![0i32; blk];
        let sample_pos: Vec<i32> = q_pos[1..].to_vec();
        let ctx_lens = [target_pos as i32];
        let anchors = [anchor_tok as i32];
        let temps = [if temp <= 0.0 { 0.0_f32 } else { temp }];
        let seeds = [seed];
        let draft_res = (|| -> Result<Vec<u32>, String> {
            self.drv.htod(self.bt_dev.ptr, as_b_i32(block_table), self.stream)?;
            self.drv.htod(df.q_ids_dev.ptr, as_b_i32(&q_ids), self.stream)?;
            self.drv.htod(df.q_pos_dev.ptr, as_b_i32(&q_pos), self.stream)?;
            self.drv.htod(df.q_slots_dev.ptr, as_b_i32(&q_slots), self.stream)?;
            self.drv.htod(df.q_tok_seq_dev.ptr, as_b_i32(&q_tok_seq), self.stream)?;
            self.drv.htod(df.ctx_lens_dev.ptr, as_b_i32(&ctx_lens), self.stream)?;
            self.drv.htod(df.anchors_dev.ptr, as_b_i32(&anchors), self.stream)?;
            self.drv.htod(df.sample_pos_dev.ptr, as_b_i32(&sample_pos), self.stream)?;
            self.drv.htod(df.temps_dev.ptr, as_b_f32(&temps), self.stream)?;
            self.drv.htod(df.seeds_dev.ptr, as_b_u64(&seeds), self.stream)?;
            df.draft_block_bs1_graphed(
                &self.drv,
                &self.k,
                self.w.embed_tokens.ptr,
                self.w.lm_head.ptr,
                self.c12.lm_head.as_ref().map(|b| b.ptr),
                self.lt_ws.ptr,
                self.lt_ws.bytes as u64,
                target_pos,
                self.stream,
            )?;
            let mut db = vec![0u8; k_steps * 4];
            self.drv.dtoh(&mut db, df.draft_tokens_dev.ptr, self.stream)?;
            self.wait_stream()?;
            let mut toks = Vec::with_capacity(m);
            toks.push(anchor_tok);
            for i in 0..k_steps {
                toks.push(i32::from_le_bytes(db[i * 4..i * 4 + 4].try_into().unwrap()).max(0) as u32);
            }
            Ok(toks)
        })();
        let cand_toks = match draft_res {
            Ok(t) => t,
            Err(e) => {
                self.dflash = Some(df);
                return Err(e);
            }
        };

        // 2. Snapshot PLE history row + upload verify metadata & PLE rows OUTSIDE graph capture.
        let h_d = self.w.cfg.text_config.hidden_size * self.w.cfg.text_config.hc_count;
        let hist_bytes = 9 * h_d * 4;
        let ple_slot = if target_pos > 0 && prev_commit_slot >= 0 {
            prev_commit_slot
        } else {
            dst_slots[0]
        };
        let ple_row_ptr = self.ple_history.ptr + (ple_slot as u64) * (hist_bytes as u64);
        self.drv.dtod(self.ple_hist_bak.ptr, ple_row_ptr, hist_bytes, self.stream)?;

        let ids_i32: Vec<i32> = cand_toks.iter().map(|&t| t as i32).collect();
        let t_slots: Vec<i32> = (0..m)
            .map(|i| {
                let p = target_pos + i;
                (block_table[p / Q4_KV_BLOCK_SIZE] << 6) | ((p & 63) as i32)
            })
            .collect();
        let prev_sl = [prev_commit_slot];
        let ple_sl = [ple_slot];
        self.drv.htod(self.ids_dev.ptr, as_b_i32(&ids_i32), self.stream)?;
        self.drv.htod(self.pos_dev.ptr, as_b_i32(&q_pos), self.stream)?;
        self.drv.htod(self.slots_dev.ptr, as_b_i32(&t_slots), self.stream)?;
        self.drv.htod(self.tok_seq_dev.ptr, as_b_i32(&q_tok_seq), self.stream)?;
        self.drv.htod(self.prev_slots_dev.ptr, as_b_i32(&prev_sl), self.stream)?;
        self.drv.htod(self.dst_slots_dev.ptr, as_b_i32(&dst_slots[..m]), self.stream)?;
        self.drv.htod(self.ple_slots_dev.ptr, as_b_i32(&ple_sl), self.stream)?;
        self.upload_ple_rows(&cand_toks, prev_tokens)?;

        // 3. CUDA-graphed target verify forward (`M = 8`, fused GEMMs, tap capture, LM head).
        let use_sparse = (target_pos + m - 1) >= Q4_IDX_BUDGET_GROUPS * 4;
        let has_init = target_pos > 0;
        let bucket = (u8::from(use_sparse) << 1) | u8::from(has_init);
        self.dflash = Some(df);
        if !self.graph_disabled {
            if let Some(g) = self.dflash_verify_graphs.get(&bucket) {
                g.launch(self.stream)?;
            } else {
                self.enqueue_body(1, m as i32, has_init, true, true, true, use_sparse, None, None)?;
                self.drv.sync_stream(self.stream)?;
                self.drv.begin_capture(self.stream)?;
                let cap = self.enqueue_body(1, m as i32, has_init, true, true, true, use_sparse, None, None);
                let g = self.drv.end_capture_instantiate(self.stream)?;
                cap?;
                self.dflash_verify_graphs.insert(bucket, g);
                eprintln!("[aiko-infer][Qwen4-DFlash2] Captured verify CUDA graph (M={m}, sparse={use_sparse}, init={has_init})");
            }
        } else {
            if let Some(ref prof) = self.prof {
                prof.reset();
            }
            self.enqueue_body(1, m as i32, has_init, true, true, true, use_sparse, None, None)?;
            if let Some(ref prof) = self.prof {
                let _ = self.drv.sync_stream(self.stream);
                prof.flush(&self.drv, &format!("df2_ver(M={m},pos={target_pos},sp={use_sparse})"));
            }
        }

        // 4. Exact lossless rejection sampling (temp + min_p + top_k + top_p).
        let df_ref = self.dflash.as_ref().unwrap();
        let n_acc = df_ref.verify_block_sample_f32_full_sync(
            &self.drv,
            &self.k,
            self.logits_f32.ptr,
            k_steps,
            if temp <= 0.0 { 0.0 } else { temp },
            if temp <= 0.0 { 0.0 } else { min_p },
            top_k,
            top_p,
            seed,
            target_pos as i64,
            self.stream,
            out_emitted,
        )?;

        // 5. Commit accepted+bonus taps `0..=n_acc` into DFlash-2 KV caches (CUDA-graphed!).
        let mut df_mut = self.dflash.take().unwrap();
        let ing_res = df_mut.ingest_context_graphed(
            &self.drv,
            &self.k,
            self.lt_ws.ptr,
            self.lt_ws.bytes as u64,
            n_acc + 1,
            self.pos_dev.ptr,
            self.pos_dev.ptr,
            self.stream,
        );
        self.dflash = Some(df_mut);
        ing_res?;

        // 6. Zero-sync GPU PLE history rollback (< 1 us on GPU!).
        let t_acc = n_acc + 1;
        let dst_hist_ptr = self.ple_history.ptr + (dst_slots[n_acc] as u64) * (hist_bytes as u64);
        if t_acc == m {
            if dst_hist_ptr != ple_row_ptr {
                self.drv.dtod(dst_hist_ptr, ple_row_ptr, hist_bytes, self.stream)?;
            }
        } else {
            self.k.check("q4_ple_rollback", unsafe {
                (self.q4k.ple_history_rollback)(
                    dst_hist_ptr,
                    self.ple_hist_bak.ptr,
                    self.ple_norm_gated.ptr,
                    t_acc as i32,
                    h_d as i32,
                    self.stream,
                )
            })?;
        }
        Ok(n_acc)
    }

    pub fn ple_cache_hit_rate(&self) -> Option<f64> {
        self.w.ple_table.as_ref().and_then(|t| t.cache_hit_rate())
    }
}

fn sample_from_sorted_topk(
    ids: &[i32],
    vals: &[f32],
    temp: f32,
    min_p: f32,
    top_p: f32,
    seed: u64,
    pos: i64,
) -> u32 {
    if ids.is_empty() {
        return 0;
    }
    let inv_t = 1.0 / temp;
    let zmax = vals[0];
    let cutoff = if min_p > 0.0 { zmax + min_p.ln() } else { f32::NEG_INFINITY };
    let mut probs: Vec<(u32, f32)> = Vec::with_capacity(ids.len());
    let mut sum_w = 0.0_f32;
    for (&id, &z) in ids.iter().zip(vals.iter()) {
        if z >= cutoff {
            let w = ((z - zmax) * inv_t).exp();
            probs.push((id.max(0) as u32, w));
            sum_w += w;
        }
    }
    if probs.is_empty() {
        return ids[0].max(0) as u32;
    }
    if sum_w > 0.0 {
        for (_, p) in &mut probs {
            *p /= sum_w;
        }
    }
    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0_f32;
        let mut keep = 0usize;
        for (i, &(_, p)) in probs.iter().enumerate() {
            keep = i + 1;
            cum += p;
            if cum >= top_p {
                break;
            }
        }
        probs.truncate(keep.max(1));
        let s2: f32 = probs.iter().map(|(_, p)| *p).sum();
        if s2 > 0.0 {
            for (_, p) in &mut probs {
                *p /= s2;
            }
        }
    }
    let u = splitmix_u01(seed, pos);
    let mut cdf = 0.0_f64;
    for &(id, p) in &probs {
        cdf += p as f64;
        if u <= cdf {
            return id;
        }
    }
    probs[0].0
}

#[inline]
fn splitmix_u01(seed: u64, pos: i64) -> f64 {
    let mut x = seed
        ^ ((pos as u64).wrapping_mul(0xd6e8_feb8_6659_fd93))
        ^ 0x9e37_79b9_7f4a_7c15;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    ((x >> 11) as f64 + 0.5) * (1.0 / 9_007_199_254_740_992.0)
}
