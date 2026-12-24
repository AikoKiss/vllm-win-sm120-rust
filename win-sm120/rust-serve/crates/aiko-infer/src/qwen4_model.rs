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

use crate::dflash2::{DFlash2ScreenedLmHead, DFlash2State, DFlash2Weights};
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
    moe_nvfp4_silu_mul_quant_fused: Option<
        unsafe extern "C" fn(u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, u64) -> i32,
    >,
    ple_postops_devslot_snap: Option<
        unsafe extern "C" fn(
            u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
            i32, i32, i32, i32, f32, i32, i32, u64,
        ) -> i32,
    >,
    gdn_forward_devslot_strided_snap: Option<
        unsafe extern "C" fn(
            u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
            i32, i32, i32, i32, i32, i32, i32, f32, i32, i32, u64,
        ) -> i32,
    >,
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
    mhc_down_inject_silu_mma: Option<
        unsafe extern "C" fn(u64, u64, u64, u64, u64, i32, i32, i32, i32, u64) -> i32,
    >,
    mhc_up_pre_gated_c12:
        unsafe extern "C" fn(u64, u64, u64, u64, i32, i32, i32, i32, u64) -> i32,
    mhc_up_pre_gated_mma:
        unsafe extern "C" fn(u64, u64, u64, u64, i32, i32, i32, i32, u64) -> i32,
    mhc_post_inject_rms_norm:
        unsafe extern "C" fn(u64, u64, u64, u64, u64, u64, i32, i32, i32, f32, u64) -> i32,
    add_shared_mhc_inject_rms_norm: unsafe extern "C" fn(
        u64, u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, f32, u64,
    ) -> i32,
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
            moe_nvfp4_silu_mul_quant_fused: k.q4_moe_nvfp4_silu_mul_quant_fused,
            ple_postops_devslot_snap: k.q4_ple_postops_devslot_snap,
            gdn_forward_devslot_strided_snap: k.q4_gdn_forward_devslot_strided_snap,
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
            mhc_down_inject_silu_mma: k.q4_mhc_down_inject_silu_mma_bf16,
            mhc_up_pre_gated_c12: req(
                k.q4_mhc_up_pre_gated_c12_bf16,
                "aiko_q4_mhc_up_pre_gated_c12_bf16",
            )?,
            mhc_up_pre_gated_mma: req(
                k.q4_mhc_up_pre_gated_mma_bf16,
                "aiko_q4_mhc_up_pre_gated_mma_bf16",
            )?,
            mhc_post_inject_rms_norm: req(
                k.q4_mhc_post_inject_rms_norm_bf16,
                "aiko_q4_mhc_post_inject_rms_norm_bf16",
            )?,
            add_shared_mhc_inject_rms_norm: req(
                k.q4_add_shared_mhc_inject_rms_norm_bf16,
                "aiko_q4_add_shared_mhc_inject_rms_norm_bf16",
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

impl Q4C12Weights {
    fn total_bytes(&self) -> u64 {
        let mut s = self.lm_head.as_ref().map_or(0u64, |b| b.bytes as u64)
            + self.final_hc_down.as_ref().map_or(0u64, |b| b.bytes as u64)
            + self.final_hc_up.as_ref().map_or(0u64, |b| b.bytes as u64);
        for l in &self.layers {
            for b in [
                &l.attn_hc_di,
                &l.attn_hc_up,
                &l.mlp_hc_di,
                &l.mlp_hc_up,
                &l.ple_key,
                &l.ple_val,
                &l.gdn_in,
                &l.gdn_out,
                &l.qsa_qkv,
                &l.qsa_o,
                &l.qsa_idx_qk,
                &l.moe_in,
                &l.sh_down,
            ]
            .into_iter()
            .flatten()
            {
                s += b.bytes as u64;
            }
        }
        s
    }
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

struct Q4ScreenedLmHead {
    w_q6_lo: GpuBuf,
    w_q6_hi: GpuBuf,
    w_scale_g64: GpuBuf,
    w_res_norm_int6: GpuBuf,
    ws_ub: GpuBuf,
    ws_lb: GpuBuf,
    ws_meta: GpuBuf,
    ws_cand_ids: GpuBuf,
    ws_cand_vals: GpuBuf,
}

pub struct Qwen4Model {
    pub drv: Arc<CudaDriver>,
    pub k: Arc<AikoKernels>,
    q4k: Q4Kernels,
    pub stream: CuStream,
    pub done_waiter: StreamWaiter,
    pub w: Qwen4LoadedWeights,
    c12: Q4C12Weights,
    screened_lm: Option<Q4ScreenedLmHead>,
    max_gemv_m: i32,
    moe_grouped_min_m: i32,
    use_moe_dedup_smallm: bool,
    use_moe_cutlass: bool,
    moe_cutlass_min_m: i32,
    use_mhc_fused: bool,
    mhc_fused_max_m: i32,
    use_mhc_up_mma: bool,
    use_mhc_up_mma_small: bool,
    use_mhc_di_mma: bool,
    use_gdn_wy: bool,
    use_qsa_wmma: bool,
    df2_screened_lm_head: bool,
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
    decode_bs1_body_graphs: HashMap<u8, crate::kernels_ffi::CudaGraphExec>,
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
    logits_f32: GpuBuf,
    filter_out_dev: GpuBuf,
    filter_ws_max: GpuBuf,
    filter_ws_idx: GpuBuf,
    sample_topk_dev: GpuBuf,  // [2, Q4_MAX_BATCH_SEQS, 32] (packed ids + vals for single-DMA dtoh)
    sample_part_ids: GpuBuf,  // [Q4_MAX_BATCH_SEQS, 16 * 32] i32
    sample_part_vals: GpuBuf, // [Q4_MAX_BATCH_SEQS, 16 * 32] f32
    // Fixed device metadata buffers for CUDA graph safety
    small_meta_dev: GpuBuf, // 448 B packed [ids, pos, slots, tok_seq, dst_slots, prev_slots, ple_slots] x 16
    ids_dev: GpuBuf,
    pos_dev: GpuBuf,
    slots_dev: GpuBuf,
    tok_seq_dev: GpuBuf,
    tok_seq_zero_len: usize,
    prev_slots_dev: GpuBuf,
    dst_slots_dev: GpuBuf,
    ple_slots_dev: GpuBuf,
    seq_starts_dev: GpuBuf,
    has_init_dev: GpuBuf,
    last_idx_dev: GpuBuf,
    bt_dev: GpuBuf, // [Q4_MAX_BATCH_SEQS, Q4_MAX_BLOCKS_PER_SEQ] i32
    pin_bt: PinnedBuf,
    bt_valid_len: [usize; Q4_MAX_BATCH_SEQS],
    pin_meta: [PinnedBuf; 4],
    pin_meta_idx: usize,
    pin_ple: [PinnedBuf; 4],
    pin_ple_idx: usize,
    pin_filter: PinnedBuf,
    pin_topk: PinnedBuf,
    gdn_repeat_interleave: i32,
    cur_prefill_min_pos: i32,
    cur_prefill_max_pos: i32,
    last_chunk_m: usize,
    prof: Option<Q4Prof>,
}

impl Drop for Qwen4Model {
    fn drop(&mut self) {
        let _ = self.drv.ensure_current();
        if self.stream != 0 {
            let _ = self.drv.sync_stream(self.stream);
        }
        self.decode_bs1_graphs.clear();
        self.decode_bs1_body_graphs.clear();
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
    pub fn memory_breakdown(&self, gpu_index: u32) -> crate::engine::EngineMemoryBreakdown {
        let (w_tot, w_base, routed_moe) = self.w.gpu_weight_breakdown();
        let c12_bytes = self.c12.total_bytes();
        let (scr_w_bytes, scr_ws_bytes) = self.screened_lm.as_ref().map_or((0u64, 0u64), |s| {
            let wb = (s.w_q6_lo.bytes
                + s.w_q6_hi.bytes
                + s.w_scale_g64.bytes
                + s.w_res_norm_int6.bytes) as u64;
            let wsb = (s.ws_ub.bytes
                + s.ws_lb.bytes
                + s.ws_meta.bytes
                + s.ws_cand_ids.bytes
                + s.ws_cand_vals.bytes) as u64;
            (wb, wsb)
        });
        let (df_w, df_kv, df_sc) = self
            .dflash
            .as_ref()
            .map_or((0u64, 0u64, 0u64), |d| d.memory_breakdown());

        let gpu_weight_bytes = w_tot + c12_bytes + scr_w_bytes + df_w;
        let gpu_base_weight_bytes = w_base + df_w;
        let gpu_routed_moe_bytes = routed_moe;
        let gpu_trunk_and_drafter_bytes = gpu_weight_bytes.saturating_sub(gpu_routed_moe_bytes);

        let qsa_kv_bytes: u64 = self
            .qsa_k_cache
            .iter()
            .chain(self.qsa_v_cache.iter())
            .chain(self.qsa_idx_raw_k.iter())
            .chain(self.qsa_idx_comp_k.iter())
            .map(|b| b.bytes as u64)
            .sum();
        let gdn_state_bytes: u64 = self
            .gdn_conv
            .iter()
            .chain(self.gdn_ssm.iter())
            .map(|b| b.bytes as u64)
            .sum();
        let ple_state_bytes = (self.ple_history.bytes + self.ple_hist_bak.bytes) as u64;
        let kv_cache_bytes = qsa_kv_bytes + gdn_state_bytes + ple_state_bytes + df_kv;

        let wy_bytes = self.gdn_wy_w.as_ref().map_or(0, |b| b.bytes)
            + self.gdn_wy_u.as_ref().map_or(0, |b| b.bytes)
            + self.gdn_wy_l.as_ref().map_or(0, |b| b.bytes);
        let model_sc = (self.lt_ws.bytes
            + self.r_buf.bytes
            + self.r_norm.bytes
            + self.hc_fused.bytes
            + self.hc_lo.bytes
            + self.hc_gate.bytes
            + self.hc_inject.bytes
            + self.mixed.bytes
            + self.block_out.bytes
            + self.ple_emb_dev.bytes
            + self.ple_key.bytes
            + self.ple_val.bytes
            + self.ple_gate_tmp.bytes
            + self.ple_norm_gated.bytes
            + self.gdn_in_fused.bytes
            + self.gdn_qkv_silu_f32.bytes
            + self.gdn_g_tmp.bytes
            + self.gdn_beta_tmp.bytes
            + self.gdn_ssm_out_f32.bytes
            + wy_bytes
            + self.gdn_out_bf16.bytes
            + self.qsa_qkv_fused.bytes
            + self.qsa_q.bytes
            + self.qsa_gate.bytes
            + self.qsa_idx_qk.bytes
            + self.qsa_sel_groups.bytes
            + self.qsa_idx_scores.bytes
            + self.qsa_attn_out.bytes
            + self.qsa_flash_out.bytes
            + self.qsa_flash_ml.bytes
            + self.moe_in_fused.bytes
            + self.topk_ids.bytes
            + self.topk_w.bytes
            + self.moe_inter.bytes
            + self.moe_u_bf16.bytes
            + self.moe_down_sorted.bytes
            + self.moe_sort_meta.bytes
            + self.moe_cutlass_meta.bytes
            + self.moe_a_fp4.bytes
            + self.moe_a_sf.bytes
            + self.moe_h_fp4.bytes
            + self.moe_h_sf.bytes
            + self.moe_cutlass_ws.bytes
            + self.sh_g.bytes
            + self.sh_o.bytes
            + self.sh_gate_logit.bytes
            + self.logits_f32.bytes
            + self.filter_out_dev.bytes
            + self.filter_ws_max.bytes
            + self.filter_ws_idx.bytes
            + self.sample_topk_dev.bytes
            + self.sample_part_ids.bytes
            + self.sample_part_vals.bytes
            + self.small_meta_dev.bytes
            + self.ids_dev.bytes
            + self.pos_dev.bytes
            + self.slots_dev.bytes
            + self.tok_seq_dev.bytes
            + self.prev_slots_dev.bytes
            + self.dst_slots_dev.bytes
            + self.ple_slots_dev.bytes
            + self.seq_starts_dev.bytes
            + self.has_init_dev.bytes
            + self.last_idx_dev.bytes
            + self.bt_dev.bytes) as u64;
        let gpu_scratch_bytes = model_sc + scr_ws_bytes + df_sc;

        let (host_embedding_bytes, ssd_spill_bytes, ssd_spill_items) =
            self.w.ple_table.as_ref().map_or((0, 0, 0), |pt| {
                let ssd = pt.ssd_spill_bytes();
                let items = if ssd > 0 { PLE_N_HEADS as u64 } else { 0 };
                (pt.host_ram_bytes(), ssd, items)
            });

        let tc = &self.w.cfg.text_config;
        let num_layers = tc.num_hidden_layers;
        let num_experts = tc.num_experts;
        let top_k_experts = tc.num_experts_per_tok;
        let bytes_per_kv_block = if self.num_kv_blocks > 0 {
            qsa_kv_bytes / (self.num_kv_blocks as u64)
        } else {
            0
        };
        let total_state_slots = (self.state_slots + 1).max(1) as u64;
        let bytes_per_state_slot = (gdn_state_bytes + (self.ple_history.bytes as u64)) / total_state_slots;
        let snap_count = if self.state_slots >= 20 {
            4
        } else if self.state_slots >= 14 {
            2
        } else {
            0
        };
        let max_concurrent_slots = (self.state_slots - snap_count).clamp(1, Q4_MAX_BATCH_SEQS);
        let (spec_method, spec_k) = match &self.dflash {
            Some(df) => ("DFlash-2", df.w.cfg.num_spec_tokens()),
            None => ("none", 0),
        };

        crate::engine::EngineMemoryBreakdown {
            gpu_index,
            gpu_weight_bytes,
            gpu_base_weight_bytes,
            gpu_routed_moe_bytes,
            gpu_trunk_and_drafter_bytes,
            kv_cache_bytes,
            gpu_scratch_bytes,
            host_embedding_bytes,
            host_vision_bytes: 0,
            host_weight_bytes: 0,
            ssd_spill_bytes,
            ssd_spill_items,
            bytes_per_kv_block,
            bytes_per_state_slot,
            num_layers,
            num_moe_layers: num_layers,
            num_experts,
            top_k_experts,
            total_routed_experts: num_layers * num_experts,
            max_concurrent_slots,
            spec_method,
            spec_k,
        }
    }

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
        let max_t = max_t.clamp(256, 24576);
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
            .unwrap_or(32);
        let moe_cutlass_min_m: i32 = std::env::var("AIKO_Q4_MOE_CUTLASS_MIN_M")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(32);
        let env_on = |name: &str| -> bool {
            std::env::var(name)
                .ok()
                .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        };
        let env_opt_in = |name: &str| -> bool {
            std::env::var(name)
                .ok()
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        };
        let use_moe_dedup_smallm = env_opt_in("AIKO_Q4_MOE_DEDUP_SMALLM");
        let use_moe_cutlass = env_on("AIKO_Q4_MOE_CUTLASS_NVFP4");
        let use_mhc_fused = env_on("AIKO_Q4_MHC_FUSED");
        let mhc_fused_max_m: i32 = std::env::var("AIKO_Q4_MHC_FUSED_MAX_M")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4);
        let use_mhc_up_mma = env_opt_in("AIKO_Q4_MHC_UP_MMA");
        let use_mhc_up_mma_small = env_on("AIKO_Q4_MHC_UP_MMA_SMALL");
        let use_mhc_di_mma = env_on("AIKO_Q4_MHC_DI_MMA");
        let use_gdn_wy = env_opt_in("AIKO_Q4_GDN_WY");
        let use_qsa_wmma = env_opt_in("AIKO_Q4_QSA_WMMA");
        let df2_screened_lm_head = env_opt_in("AIKO_Q4_DF2_SCREENED_LM_HEAD");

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
        let moe_u_bf16 = drv.alloc(max_t * topk * (2 * inter) * 2)?;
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
        let logits_f32 = drv.alloc(max_df_m * vocab * 4)?;
        let filter_out_dev = drv.alloc(std::mem::size_of::<AikoSampleFilterOut>())?;
        let filter_ws_max = drv.alloc(1024 * 4)?;
        let filter_ws_idx = drv.alloc(1024 * 4)?;
        let sample_topk_dev = drv.alloc(2 * Q4_MAX_BATCH_SEQS * 32 * 4)?;
        let sample_part_ids = drv.alloc(Q4_MAX_BATCH_SEQS * 16 * 32 * 4)?;
        let sample_part_vals = drv.alloc(Q4_MAX_BATCH_SEQS * 16 * 32 * 4)?;
        let small_meta_dev = drv.alloc(7 * 16 * 4)?;
        drv.memset_zero(small_meta_dev.ptr, small_meta_dev.bytes, stream)?;
        let ids_dev = drv.alloc(max_t * 4)?;
        let pos_dev = drv.alloc(max_t * 4)?;
        let slots_dev = drv.alloc(max_t * 4)?;
        let tok_seq_dev = drv.alloc(max_t * 4)?;
        drv.memset_zero(tok_seq_dev.ptr, tok_seq_dev.bytes, stream)?;
        let prev_slots_dev = drv.alloc(Q4_MAX_BATCH_SEQS * 4)?;
        let dst_slots_dev = drv.alloc(max_t * 4)?;
        let ple_slots_dev = drv.alloc(Q4_MAX_BATCH_SEQS * 4)?;
        let seq_starts_dev = drv.alloc((Q4_MAX_BATCH_SEQS + 1) * 4)?;
        let has_init_dev = drv.alloc(Q4_MAX_BATCH_SEQS * 4)?;
        let last_idx_dev = drv.alloc(Q4_MAX_BATCH_SEQS * 4)?;
        let bt_dev = drv.alloc(Q4_MAX_BATCH_SEQS * Q4_MAX_BLOCKS_PER_SEQ * 4)?;
        let pin_bt = drv.alloc_pinned(Q4_MAX_BATCH_SEQS * Q4_MAX_BLOCKS_PER_SEQ * 4)?;
        let meta_pin_bytes = 5 * max_t * 4 + 512;
        let pin_meta = [
            drv.alloc_pinned(meta_pin_bytes)?,
            drv.alloc_pinned(meta_pin_bytes)?,
            drv.alloc_pinned(meta_pin_bytes)?,
            drv.alloc_pinned(meta_pin_bytes)?,
        ];
        let ple_pin_bytes = max_t * PLE_EMBED_DIM * 2;
        let pin_ple = [
            drv.alloc_pinned(ple_pin_bytes)?,
            drv.alloc_pinned(ple_pin_bytes)?,
            drv.alloc_pinned(ple_pin_bytes)?,
            drv.alloc_pinned(ple_pin_bytes)?,
        ];
        let pin_filter = drv.alloc_pinned(std::mem::size_of::<AikoSampleFilterOut>())?;
        let pin_topk = drv.alloc_pinned(2 * Q4_MAX_BATCH_SEQS * 32 * 4)?;

        let scr_enabled = std::env::var("AIKO_Q4_SCREENED_LM_HEAD")
            .ok()
            .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("false"));
        let screened_lm = if scr_enabled
            && (h & 63) == 0
            && k.screened_lm_head_topk_f32.is_some()
            && k.screened_lm_head_minp_filter_f32.is_some()
            && k.screened_lm_head_dflash2_verify_f32.is_some()
        {
            let t_scr = std::time::Instant::now();
            let scr_m = max_df_m.max(8);
            let w_q6_lo = drv.alloc(vocab * (h / 2))?;
            let w_q6_hi = drv.alloc(vocab * (h / 4))?;
            let w_scale_g64 = drv.alloc(vocab * (h / 64) * 2)?;
            let w_res_norm_int6 = drv.alloc(vocab * 4)?;
            k.check("q4_prepare_screen_int6", unsafe {
                (k.lm_head_prepare_screen_int6)(
                    w.lm_head.ptr,
                    w_q6_lo.ptr,
                    w_q6_hi.ptr,
                    w_scale_g64.ptr,
                    w_res_norm_int6.ptr,
                    vocab as i32,
                    h as i32,
                    stream,
                )
            })?;
            drv.sync_stream(stream)?;
            let ws_ub = drv.alloc(scr_m * vocab * 4)?;
            let ws_lb = drv.alloc(scr_m * vocab * 4)?;
            let ws_meta = drv.alloc(3 * scr_m * 4)?;
            let ws_cand_ids = drv.alloc(scr_m * vocab * 4)?;
            let ws_cand_vals = drv.alloc(scr_m * vocab * 4)?;
            eprintln!(
                "[aiko-infer][Qwen4] Prepared 100% lossless INT6-g64 screened LM head ({:.1} MiB weights) in {:.2}s",
                (w_q6_lo.bytes + w_q6_hi.bytes + w_scale_g64.bytes + w_res_norm_int6.bytes) as f64
                    / (1024.0 * 1024.0),
                t_scr.elapsed().as_secs_f64()
            );
            Some(Q4ScreenedLmHead {
                w_q6_lo,
                w_q6_hi,
                w_scale_g64,
                w_res_norm_int6,
                ws_ub,
                ws_lb,
                ws_meta,
                ws_cand_ids,
                ws_cand_vals,
            })
        } else {
            None
        };

        let mut model = Self {
            drv,
            k,
            q4k,
            stream,
            done_waiter,
            w,
            c12,
            screened_lm,
            max_gemv_m,
            moe_grouped_min_m,
            use_moe_dedup_smallm,
            use_moe_cutlass,
            moe_cutlass_min_m,
            use_mhc_fused,
            mhc_fused_max_m,
            use_mhc_up_mma,
            use_mhc_up_mma_small,
            use_mhc_di_mma,
            use_gdn_wy,
            use_qsa_wmma,
            df2_screened_lm_head,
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
            decode_bs1_body_graphs: HashMap::new(),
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
            logits_f32,
            filter_out_dev,
            filter_ws_max,
            filter_ws_idx,
            sample_topk_dev,
            sample_part_ids,
            sample_part_vals,
            small_meta_dev,
            ids_dev,
            pos_dev,
            slots_dev,
            tok_seq_dev,
            tok_seq_zero_len: max_t,
            prev_slots_dev,
            dst_slots_dev,
            ple_slots_dev,
            seq_starts_dev,
            has_init_dev,
            last_idx_dev,
            bt_dev,
            pin_bt,
            bt_valid_len: [0; Q4_MAX_BATCH_SEQS],
            pin_meta,
            pin_meta_idx: 0,
            pin_ple,
            pin_ple_idx: 0,
            pin_filter,
            pin_topk,
            gdn_repeat_interleave,
            cur_prefill_min_pos: 0,
            cur_prefill_max_pos: 0,
            last_chunk_m: 1,
            prof,
        };
        model.warmup_startup_kernels();
        Ok(model)
    }

    /// Pre-warm CUTLASS NVFP4 group GEMM, cuBLASLt M-bucket heuristics, and BS=1 decode CUDA graphs
    /// on `dummy_state_slot` at engine load so the very first `/v1` request has zero cold-JIT stall.
    fn warmup_startup_kernels(&mut self) {
        if self.num_kv_blocks < 4 || self.max_t < 256 {
            return;
        }
        let saved_prof = self.prof.take();
        let ds = self.dummy_state_slot;
        let bt = [0i32; 64];
        for &wm in &[16usize, 32, 64, 128, 256, 512, 1024, 2048] {
            if wm > self.max_t {
                continue;
            }
            let toks = vec![1u32; wm];
            let pos: Vec<i32> = (0..wm as i32).collect();
            let slots: Vec<i32> = (0..wm as i32).map(|p| p & 63).collect();
            let _ = self.forward_chunk_ex(
                &toks,
                &pos,
                &slots,
                &bt,
                [-1, -1],
                ds,
                &[ds],
                false,
                false,
                false,
                false,
                true,
                None,
            );
        }
        // Pre-capture M=1 BS=1 decode CUDA graphs (both screened body-only and full LM head).
        let _ = self.forward_chunk_ex(&[1], &[1], &[1], &bt, [-1, 1], ds, &[ds], true, false, false, false, true, None);
        let _ = self.forward_chunk_ex(&[1], &[1], &[1], &bt, [-1, 1], ds, &[ds], true, false, false, false, false, None);
        let h_d = self.w.cfg.text_config.hidden_size * self.w.cfg.text_config.hc_count;
        let hist_bytes = 9 * h_d * 4;
        let _ = self.drv.memset_zero(
            self.ple_history.ptr + (ds as u64) * (hist_bytes as u64),
            hist_bytes,
            self.stream,
        );
        self.bt_valid_len = [0; Q4_MAX_BATCH_SEQS];
        self.last_chunk_m = 1;
        let _ = self.drv.sync_stream(self.stream);
        self.prof = saved_prof;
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
        if m <= self.max_gemv_m || (out_fp32 && m <= 2) {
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
            if m <= self.max_gemv_m {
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
        }
        self.k.check(label, unsafe {
            (self.k.gemm_bf16_ws)(
                out_ptr,
                x_ptr,
                w_bf16,
                m,
                n,
                kk,
                i32::from(out_fp32),
                self.lt_ws.ptr,
                self.lt_ws.bytes as u64,
                self.stream,
            )
        })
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
        norm_already_done: bool,
    ) -> Result<(), String> {
        let tc = &self.w.cfg.text_config;
        let h = tc.hidden_size as i32;
        let hc = tc.hc_count as i32;
        let hc_lr = tc.hc_lowrank as i32;
        let h_d = h * hc;
        let eps = tc.rms_norm_eps;

        if !norm_already_done {
            self.k.check("q4_hc_norm", unsafe {
                (self.q4k.mhc_rms_norm)(
                    self.r_norm.ptr,
                    self.r_buf.ptr,
                    hc_norm_ptr,
                    m,
                    h_d,
                    eps,
                    self.stream,
                )
            })?;
        }
        if self.use_mhc_fused && m <= self.mhc_fused_max_m && hc_lr == 256 {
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
        if self.use_mhc_di_mma
            && (2..=128).contains(&m)
            && (h_d & 2047) == 0
            && (8 * (m as usize) * 288 * 4) <= self.hc_fused.bytes
        {
            if let Some(di_mma) = self.q4k.mhc_down_inject_silu_mma {
                self.k.check("q4_mhc_di_mma", unsafe {
                    di_mma(
                        self.hc_lo.ptr,
                        self.hc_inject.ptr,
                        self.hc_fused.ptr,
                        self.r_norm.ptr,
                        down_inject_ptr,
                        m,
                        hc_lr,
                        hc,
                        h_d,
                        self.stream,
                    )
                })?;
            } else {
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
                    (self.q4k.split_hc_down_inject)(
                        self.hc_lo.ptr,
                        self.hc_inject.ptr,
                        self.hc_fused.ptr,
                        m,
                        hc_lr,
                        hc,
                        self.stream,
                    )
                })?;
            }
        } else {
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
                (self.q4k.split_hc_down_inject)(
                    self.hc_lo.ptr,
                    self.hc_inject.ptr,
                    self.hc_fused.ptr,
                    m,
                    hc_lr,
                    hc,
                    self.stream,
                )
            })?;
        }
        if (self.use_mhc_up_mma || (self.use_mhc_up_mma_small && m <= 128))
            && hc == 4
            && hc_lr == 256
            && (h & 63) == 0
        {
            return self.k.check("q4_mhc_up_pre_mma", unsafe {
                (self.q4k.mhc_up_pre_gated_mma)(
                    self.mixed.ptr,
                    self.r_norm.ptr,
                    self.hc_lo.ptr,
                    up_ptr,
                    m,
                    h,
                    hc,
                    hc_lr,
                    self.stream,
                )
            });
        }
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
            (self.q4k.mhc_pre_gated)(
                self.mixed.ptr,
                self.r_norm.ptr,
                self.hc_gate.ptr,
                m,
                h,
                hc,
                self.stream,
            )
        })
    }

    fn hc_pre_read_final(&self, m: i32, norm_already_done: bool) -> Result<(), String> {
        let tc = &self.w.cfg.text_config;
        let h = tc.hidden_size as i32;
        let hc = tc.hc_count as i32;
        let hc_lr = tc.hc_lowrank as i32;
        let h_d = h * hc;
        let eps = tc.rms_norm_eps;

        if !norm_already_done {
            self.k.check("q4_hc_norm_f", unsafe {
                (self.q4k.mhc_rms_norm)(
                    self.r_norm.ptr,
                    self.r_buf.ptr,
                    self.w.final_hc_norm.ptr,
                    m,
                    h_d,
                    eps,
                    self.stream,
                )
            })?;
        }
        if self.use_mhc_fused && m <= self.mhc_fused_max_m && hc_lr == 256 {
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
        if self.use_mhc_di_mma
            && (2..=128).contains(&m)
            && (h_d & 2047) == 0
            && (8 * (m as usize) * 288 * 4) <= self.hc_fused.bytes
        {
            if let Some(di_mma) = self.q4k.mhc_down_inject_silu_mma {
                self.k.check("q4_mhc_di_mma_f", unsafe {
                    di_mma(
                        self.hc_lo.ptr,
                        0,
                        self.hc_fused.ptr,
                        self.r_norm.ptr,
                        self.w.final_hc_down.ptr,
                        m,
                        hc_lr,
                        hc,
                        h_d,
                        self.stream,
                    )
                })?;
            } else {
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
            }
        } else {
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
        }
        if (self.use_mhc_up_mma || (self.use_mhc_up_mma_small && m <= 128))
            && hc == 4
            && hc_lr == 256
            && (h & 63) == 0
        {
            return self.k.check("q4_mhc_up_pre_mma_f", unsafe {
                (self.q4k.mhc_up_pre_gated_mma)(
                    self.mixed.ptr,
                    self.r_norm.ptr,
                    self.hc_lo.ptr,
                    self.w.final_hc_up.ptr,
                    m,
                    h,
                    hc,
                    hc_lr,
                    self.stream,
                )
            });
        }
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
            (self.q4k.mhc_pre_gated)(
                self.mixed.ptr,
                self.r_norm.ptr,
                self.hc_gate.ptr,
                m,
                h,
                hc,
                self.stream,
            )
        })
    }

    #[inline]
    fn screened_lm_head_ptrs(&self) -> Option<DFlash2ScreenedLmHead> {
        self.screened_lm.as_ref().map(|s| DFlash2ScreenedLmHead {
            w_q6_lo: s.w_q6_lo.ptr,
            w_q6_hi: s.w_q6_hi.ptr,
            w_scale_g64: s.w_scale_g64.ptr,
            w_res_norm_int6: s.w_res_norm_int6.ptr,
            ws_ub_f32: s.ws_ub.ptr,
            ws_lb_f32: s.ws_lb.ptr,
            ws_meta_u32: s.ws_meta.ptr,
            ws_cand_ids_i32: s.ws_cand_ids.ptr,
            ws_cand_vals_f32: s.ws_cand_vals.ptr,
        })
    }

    /// CUDA-graph-safe body executing all 40 layers + final readout + optional LM head!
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
        skip_lm_head: bool,
        inline_snap: Option<(i32, i32)>,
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
        let use_small_meta = m_usize <= 16 && varlen_prefill_b.is_none();
        let (
            ids_ptr,
            pos_ptr,
            slots_ptr,
            tok_seq_ptr,
            dst_slots_ptr,
            prev_slots_ptr,
            ple_slots_ptr,
        ) = if use_small_meta {
            let b = self.small_meta_dev.ptr;
            (b, b + 64, b + 128, b + 192, b + 256, b + 320, b + 384)
        } else {
            (
                self.ids_dev.ptr,
                self.pos_dev.ptr,
                self.slots_dev.ptr,
                self.tok_seq_dev.ptr,
                self.dst_slots_dev.ptr,
                self.prev_slots_dev.ptr,
                self.ple_slots_dev.ptr,
            )
        };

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
                    ids_ptr,
                    m_i,
                    h,
                    hc,
                    self.stream,
                )
            })
        })?;

        let mut gdn_idx = 0usize;
        let mut qsa_idx = 0usize;
        let mut r_norm_ready = false;
        let n_layers = self.w.layers.len();

        for (l, layer) in self.w.layers.iter().enumerate() {
            let c12l = &self.c12.layers[l];
            if let Some(ref pw) = layer.ple {
                r_norm_ready = false;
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
                                ple_slots_ptr,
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
                    } else if let (Some((snap_t, snap_sl)), Some(ple_snap)) =
                        (inline_snap, self.q4k.ple_postops_devslot_snap)
                    {
                        self.k.check("q4_ple_postops_ds_snap", unsafe {
                            ple_snap(
                                self.r_buf.ptr,
                                self.ple_history.ptr,
                                ple_slots_ptr,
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
                                snap_t,
                                snap_sl,
                                self.stream,
                            )
                        })
                    } else {
                        self.k.check("q4_ple_postops_ds", unsafe {
                            (self.q4k.ple_postops_devslot)(
                                self.r_buf.ptr,
                                self.ple_history.ptr,
                                ple_slots_ptr,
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
            let attn_norm_done = r_norm_ready;
            pspan(2, &mut || {
                self.hc_pre_read_fused(
                    layer.attn_hc.hc_norm.ptr,
                    layer.attn_hc.down_inject.ptr,
                    c12l.attn_hc_di.as_ref(),
                    layer.attn_hc.up.ptr,
                    c12l.attn_hc_up.as_ref(),
                    m_i,
                    attn_norm_done,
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
                                    prev_slots_ptr,
                                    dst_slots_ptr,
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
                        } else if let (Some((snap_t, snap_sl)), Some(gdn_snap)) =
                            (inline_snap, self.q4k.gdn_forward_devslot_strided_snap)
                        {
                            self.k.check("q4_gdn_devslot_strided_snap", unsafe {
                                gdn_snap(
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
                                    prev_slots_ptr,
                                    dst_slots_ptr,
                                    b_cnt,
                                    t_per_seq,
                                    h_k,
                                    h_v,
                                    i32::from(has_init),
                                    i32::from(slot_per_tok),
                                    self.gdn_repeat_interleave,
                                    eps,
                                    snap_t,
                                    snap_sl,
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
                                    prev_slots_ptr,
                                    dst_slots_ptr,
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
                                    prev_slots_ptr,
                                    dst_slots_ptr,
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
                                pos_ptr,
                                slots_ptr,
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
                                pos_ptr,
                                slots_ptr,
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
                            let (mut row_off, eff_groups_cap, tile_cap) =
                                if m_usize > 16 && self.cur_prefill_max_pos > 0 {
                                    let need_groups =
                                        (((self.cur_prefill_max_pos as usize) + 1) >> 2)
                                            .div_ceil(32)
                                            * 32;
                                    let gcap = need_groups
                                        .clamp(Q4_IDX_BUDGET_GROUPS + 32, Q4_IDX_MAX_GROUPS_CAP);
                                    let scores_floats =
                                        Q4_IDX_SCORES_ROWS * Q4_IDX_MAX_GROUPS_CAP;
                                    let tcap =
                                        ((scores_floats / gcap) & !15).max(Q4_IDX_SCORES_ROWS);
                                    let skip_dense = if varlen_prefill_b.is_none()
                                        && self.cur_prefill_min_pos >= 0
                                    {
                                        let min_sparse_pos =
                                            (Q4_IDX_BUDGET_GROUPS * 4 + 3) as i32;
                                        (((min_sparse_pos - self.cur_prefill_min_pos).max(0)
                                            as usize)
                                            & !15)
                                            .min(m_usize)
                                    } else {
                                        0usize
                                    };
                                    (skip_dense, gcap, tcap)
                                } else {
                                    (0usize, Q4_IDX_MAX_GROUPS_CAP, Q4_IDX_SCORES_ROWS)
                                };
                            while row_off < m_usize {
                                let tile = (m_usize - row_off).min(tile_cap);
                                self.k.check("q4_qsa_idx_select", unsafe {
                                    (self.q4k.qsa_idx_select_topk)(
                                        self.qsa_sel_groups.ptr
                                            + (row_off * Q4_IDX_BUDGET_GROUPS * 4) as u64,
                                        self.qsa_idx_scores.ptr,
                                        self.qsa_idx_qk.ptr
                                            + (row_off * (idx_qk_dim as usize) * 2) as u64,
                                        qw.idx_q_norm.ptr,
                                        self.qsa_idx_comp_k[qsa_idx].ptr,
                                        pos_ptr + (row_off * 4) as u64,
                                        tok_seq_ptr + (row_off * 4) as u64,
                                        self.bt_dev.ptr,
                                        Q4_MAX_BLOCKS_PER_SEQ as i32,
                                        eff_groups_cap as i32,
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
                                pos_ptr,
                                tok_seq_ptr,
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
                self.k.check("q4_attn_inject_norm", unsafe {
                    (self.q4k.mhc_post_inject_rms_norm)(
                        self.r_buf.ptr,
                        self.r_norm.ptr,
                        self.r_buf.ptr,
                        self.block_out.ptr,
                        self.hc_inject.ptr,
                        layer.mlp_hc.hc_norm.ptr,
                        m_i,
                        h,
                        hc,
                        eps,
                        self.stream,
                    )
                })?;

                // Fused MLP mHC pre-read (norm already computed in registers above!).
                self.hc_pre_read_fused(
                    layer.mlp_hc.hc_norm.ptr,
                    layer.mlp_hc.down_inject.ptr,
                    c12l.mlp_hc_di.as_ref(),
                    layer.mlp_hc.up.ptr,
                    c12l.mlp_hc_up.as_ref(),
                    m_i,
                    true,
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
                    if let Some(silu_fused) = self.q4k.moe_nvfp4_silu_mul_quant_fused {
                        self.k.check("q4_moe_nvfp4_meta_sq_fused", unsafe {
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
                                -inter,
                                self.stream,
                            )
                        })?;
                        self.k.check("q4_cutlass_nvfp4_gate_up", unsafe {
                            (self.q4k.cutlass_nvfp4_group_mm)(
                                self.moe_u_bf16.ptr,
                                self.moe_a_fp4.ptr,
                                mw.w_gate_up.ptr,
                                self.moe_a_sf.ptr,
                                mw.s_gate_up_swz.ptr,
                                mw.alpha_gate.ptr,
                                prob_gu_p,
                                exp_off_p,
                                sf_off_p,
                                act_ids_p,
                                n_exp,
                                s_tot,
                                2 * inter,
                                h,
                                self.moe_cutlass_ws.ptr,
                                self.moe_cutlass_ws.bytes as u64,
                                self.stream,
                            )
                        })?;
                        self.k.check("q4_moe_nvfp4_silu_mul_qf", unsafe {
                            silu_fused(
                                self.moe_h_fp4.ptr,
                                self.moe_h_sf.ptr,
                                self.moe_u_bf16.ptr,
                                mw.u_ratio_gu.ptr,
                                mw.inv_in_down.ptr,
                                mb,
                                m_i,
                                n_exp,
                                topk,
                                inter,
                                self.stream,
                            )
                        })?;
                    } else {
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
                    }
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
                } else if m_i >= self.moe_grouped_min_m
                    || (self.use_moe_dedup_smallm && (2..=8).contains(&m_i))
                {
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
            let next_norm_ptr = if l + 1 < n_layers {
                if self.w.layers[l + 1].ple.is_none() {
                    Some(self.w.layers[l + 1].attn_hc.hc_norm.ptr)
                } else {
                    None
                }
            } else {
                Some(self.w.final_hc_norm.ptr)
            };
            pspan(2, &mut || {
                if let Some(nw_ptr) = next_norm_ptr {
                    self.k.check("q4_add_shared_mhc_inject_norm", unsafe {
                        (self.q4k.add_shared_mhc_inject_rms_norm)(
                            self.r_buf.ptr,
                            self.r_norm.ptr,
                            self.r_buf.ptr,
                            self.block_out.ptr,
                            self.sh_o.ptr,
                            self.sh_gate_logit.ptr,
                            self.hc_inject.ptr,
                            nw_ptr,
                            m_i,
                            h,
                            hc,
                            eps,
                            self.stream,
                        )
                    })
                } else {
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
                }
            })?;
            r_norm_ready = next_norm_ptr.is_some();
        }

        // Final readout mixer (NO model.norm!).
        let final_norm_done = r_norm_ready;
        pspan(2, &mut || self.hc_pre_read_final(m_i, final_norm_done))?;

        if skip_lm_head {
            return Ok(());
        }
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

    /// Dirty-tracked pinned block-table sync for batch lane `lane` (0 bytes on 63/64 decode steps!).
    #[inline]
    fn sync_bt_lane(&mut self, lane: usize, block_table: &[i32]) -> Result<(), String> {
        let bt_len = block_table.len().min(Q4_MAX_BLOCKS_PER_SEQ);
        let lane_base = lane * Q4_MAX_BLOCKS_PER_SEQ;
        let valid = self.bt_valid_len[lane].min(bt_len);
        let diff = {
            let pin_i32: &[i32] = unsafe {
                std::slice::from_raw_parts(
                    self.pin_bt.as_slice().as_ptr().cast::<i32>(),
                    Q4_MAX_BATCH_SEQS * Q4_MAX_BLOCKS_PER_SEQ,
                )
            };
            let mirror = &pin_i32[lane_base..lane_base + valid];
            if mirror == &block_table[..valid] {
                valid
            } else {
                mirror
                    .iter()
                    .zip(&block_table[..valid])
                    .position(|(a, b)| a != b)
                    .unwrap_or(valid)
            }
        };
        if diff < bt_len {
            let pin_bytes = {
                let pin_i32_mut: &mut [i32] = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.pin_bt.as_mut_slice().as_mut_ptr().cast::<i32>(),
                        Q4_MAX_BATCH_SEQS * Q4_MAX_BLOCKS_PER_SEQ,
                    )
                };
                pin_i32_mut[lane_base + diff..lane_base + bt_len]
                    .copy_from_slice(&block_table[diff..bt_len]);
                let start_b = (lane_base + diff) * 4;
                let end_b = (lane_base + bt_len) * 4;
                start_b..end_b
            };
            self.drv.htod(
                self.bt_dev.ptr + ((lane_base + diff) * 4) as u64,
                &self.pin_bt.as_slice()[pin_bytes],
                self.stream,
            )?;
        }
        self.bt_valid_len[lane] = bt_len;
        Ok(())
    }

    fn upload_ple_rows(&mut self, tokens: &[u32], prev_tokens: [i64; PLE_NGRAM_SIZE - 1]) -> Result<(), String> {
        if let Some(ref ple) = self.w.ple_table {
            self.pin_ple_idx = (self.pin_ple_idx + 1) & 3;
            let pi = self.pin_ple_idx;
            let mut row_ids = Vec::with_capacity(tokens.len() * PLE_N_HEADS);
            ple.consts.compute_rows(tokens, prev_tokens, &mut row_ids);
            let need = tokens.len() * PLE_EMBED_DIM * 2;
            debug_assert_eq!(row_ids.len() * PLE_ROW_BYTES, need);
            ple.gather_rows(&row_ids, &mut self.pin_ple[pi].as_mut_slice()[..need])?;
            self.drv.htod(self.ple_emb_dev.ptr, &self.pin_ple[pi].as_slice()[..need], self.stream)?;
        }
        Ok(())
    }

    fn upload_ple_rows_batch(&mut self, seqs: &[Q4BatchSeq<'_>], b_pad: usize) -> Result<(), String> {
        if let Some(ref ple) = self.w.ple_table {
            self.pin_ple_idx = (self.pin_ple_idx + 1) & 3;
            let pi = self.pin_ple_idx;
            let b_cnt = seqs.len();
            let row_bytes = PLE_EMBED_DIM * 2;
            let total_bytes = b_pad * row_bytes;
            {
                let dst = &mut self.pin_ple[pi].as_mut_slice()[..total_bytes];
                let mut row_ids = Vec::with_capacity(b_cnt * PLE_N_HEADS);
                let mut one = Vec::with_capacity(PLE_N_HEADS);
                for seq in seqs {
                    one.clear();
                    ple.consts.compute_rows(&[seq.tok], seq.prev_tokens, &mut one);
                    row_ids.extend_from_slice(&one);
                }
                ple.gather_rows(&row_ids, &mut dst[..b_cnt * row_bytes])?;
                if b_pad > b_cnt {
                    for b in b_cnt..b_pad {
                        let (head, tail) = dst.split_at_mut(b * row_bytes);
                        tail[..row_bytes].copy_from_slice(&head[..row_bytes]);
                    }
                }
            }
            self.drv.htod(self.ple_emb_dev.ptr, &self.pin_ple[pi].as_slice()[..total_bytes], self.stream)?;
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
        self.forward_chunk_ex(
            tokens,
            positions,
            slots,
            block_table,
            prev_tokens,
            prev_slot,
            dst_slots,
            has_init,
            slot_per_tok,
            lm_head_all_rows,
            capture_dflash_taps,
            false,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_chunk_ex(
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
        skip_lm_head: bool,
        inline_snap: Option<(i32, i32)>,
    ) -> Result<(), String> {
        let m = tokens.len();
        if m == 0 || m > self.max_t {
            return Err(format!("Qwen4 invalid chunk len {m} (max_t={})", self.max_t));
        }
        self.last_chunk_m = m;
        let max_pos = positions.iter().copied().max().unwrap_or(0);
        let use_sparse = max_pos >= (Q4_IDX_BUDGET_GROUPS as i32) * 4;
        let ple_slot = if has_init && prev_slot >= 0 { prev_slot } else { dst_slots[0] };
        let dst_len = dst_slots.len().min(self.max_t);
        self.pin_meta_idx = (self.pin_meta_idx + 1) & 3;
        let mi = self.pin_meta_idx;
        if m <= 16 && dst_len <= 16 {
            {
                let pm: &mut [i32] = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.pin_meta[mi].as_mut_slice().as_mut_ptr().cast::<i32>(),
                        112,
                    )
                };
                for (i, &t) in tokens.iter().enumerate() {
                    pm[i] = t as i32;
                }
                pm[16..16 + m].copy_from_slice(&positions[..m]);
                pm[32..32 + m].copy_from_slice(&slots[..m]);
                pm[48..48 + m].fill(0);
                pm[64..64 + dst_len].copy_from_slice(&dst_slots[..dst_len]);
                pm[80] = prev_slot;
                pm[96] = ple_slot;
            }
            self.drv.htod(
                self.small_meta_dev.ptr,
                &self.pin_meta[mi].as_slice()[..448],
                self.stream,
            )?;
        } else {
            let mt = self.max_t;
            let need_tok_seq = self.tok_seq_zero_len < m;
            {
                let pm: &mut [i32] = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.pin_meta[mi].as_mut_slice().as_mut_ptr().cast::<i32>(),
                        5 * mt + 128,
                    )
                };
                for (i, &t) in tokens.iter().enumerate() {
                    pm[i] = t as i32;
                }
                pm[mt..mt + m].copy_from_slice(&positions[..m]);
                pm[2 * mt..2 * mt + m].copy_from_slice(&slots[..m]);
                if need_tok_seq {
                    pm[3 * mt..3 * mt + m].fill(0);
                }
                pm[4 * mt..4 * mt + dst_len].copy_from_slice(&dst_slots[..dst_len]);
                pm[5 * mt] = prev_slot;
                pm[5 * mt + 16] = ple_slot;
            }
            let pb = self.pin_meta[mi].as_slice();
            let mb = m * 4;
            let mbo = mt * 4;
            self.drv.htod(self.ids_dev.ptr, &pb[0..mb], self.stream)?;
            self.drv.htod(self.pos_dev.ptr, &pb[mbo..mbo + mb], self.stream)?;
            self.drv.htod(self.slots_dev.ptr, &pb[2 * mbo..2 * mbo + mb], self.stream)?;
            if need_tok_seq {
                self.drv.htod(self.tok_seq_dev.ptr, &pb[3 * mbo..3 * mbo + mb], self.stream)?;
                self.tok_seq_zero_len = m;
            }
            self.drv.htod(self.dst_slots_dev.ptr, &pb[4 * mbo..4 * mbo + dst_len * 4], self.stream)?;
            self.drv.htod(self.prev_slots_dev.ptr, &pb[5 * mbo..5 * mbo + 4], self.stream)?;
            self.drv.htod(self.ple_slots_dev.ptr, &pb[5 * mbo + 64..5 * mbo + 68], self.stream)?;
        }
        self.sync_bt_lane(0, block_table)?;

        // Fast CUDA-graph path for solo BS=1 decode (`m == 1`, `has_init`, `!lm_head_all_rows`, `!capture_dflash_taps`).
        let can_graph_bs1 = !self.graph_disabled
            && m == 1
            && has_init
            && !slot_per_tok
            && !lm_head_all_rows
            && !capture_dflash_taps
            && inline_snap.is_none();
        if can_graph_bs1 {
            self.upload_ple_rows(tokens, prev_tokens)?;
            let bucket = u8::from(use_sparse);
            let graphs = if skip_lm_head {
                &mut self.decode_bs1_body_graphs
            } else {
                &mut self.decode_bs1_graphs
            };
            if let Some(g) = graphs.get(&bucket) {
                return g.launch(self.stream);
            }
            self.enqueue_body(1, 1, true, false, false, false, use_sparse, None, None, skip_lm_head, None)?;
            self.drv.sync_stream(self.stream)?;
            self.drv.begin_capture(self.stream)?;
            let cap = self.enqueue_body(1, 1, true, false, false, false, use_sparse, None, None, skip_lm_head, None);
            let g = self.drv.end_capture_instantiate(self.stream)?;
            cap?;
            if skip_lm_head {
                self.decode_bs1_body_graphs.insert(bucket, g);
                eprintln!("[aiko-infer][Qwen4] Captured decode_bs1_body CUDA graph (sparse={use_sparse})");
            } else {
                self.decode_bs1_graphs.insert(bucket, g);
                eprintln!("[aiko-infer][Qwen4] Captured decode_bs1 CUDA graph (sparse={use_sparse})");
            }
            return Ok(());
        }

        self.upload_ple_rows(tokens, prev_tokens)?;
        if let Some(ref prof) = self.prof {
            prof.reset();
        }
        if m > 16 {
            let asc = positions.windows(2).all(|w| w[0] < w[1]);
            self.cur_prefill_min_pos = if asc { positions[0] } else { -1 };
            self.cur_prefill_max_pos = max_pos;
        }
        let body_res = self.enqueue_body(
            1,
            m as i32,
            has_init,
            slot_per_tok,
            lm_head_all_rows,
            capture_dflash_taps,
            use_sparse,
            None,
            None,
            skip_lm_head,
            inline_snap,
        );
        self.cur_prefill_min_pos = 0;
        self.cur_prefill_max_pos = 0;
        body_res?;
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
            let can_screen_solo = self.screened_lm.is_some()
                && (s.temp <= 0.0
                    || (s.top_k > 0 && s.top_k <= 32)
                    || (s.top_k == 0 && (s.top_p <= 0.0 || s.top_p >= 1.0) && s.min_p > 0.0));
            self.forward_chunk_ex(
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
                can_screen_solo,
                None,
            )?;
            let tok = if can_screen_solo {
                self.sample_solo_screened(s.temp, s.min_p, s.top_k, s.top_p, s.seed, (s.pos + 1) as i64)?
            } else {
                self.sample_last_full(s.temp, s.min_p, s.top_k, s.top_p, s.seed, (s.pos + 1) as i64)?
            };
            out_tokens.clear();
            out_tokens.push(tok);
            return Ok(());
        }

        let b_pad = match b_cnt {
            2 => 2,
            3..=4 => 4,
            5..=8 => 8,
            9..=12 => 12,
            _ => 16,
        };
        let mut max_pos = 0i32;
        for (i, s) in seqs.iter().enumerate() {
            max_pos = max_pos.max(s.pos);
            self.sync_bt_lane(i, s.block_table)?;
        }
        self.pin_meta_idx = (self.pin_meta_idx + 1) & 3;
        let mi = self.pin_meta_idx;
        let dummy_sl = self.dummy_state_slot;
        {
            let pm: &mut [i32] = unsafe {
                std::slice::from_raw_parts_mut(
                    self.pin_meta[mi].as_mut_slice().as_mut_ptr().cast::<i32>(),
                    112,
                )
            };
            for (i, s) in seqs.iter().enumerate() {
                pm[i] = s.tok as i32;
                pm[16 + i] = s.pos;
                pm[32 + i] = s.kv_slot;
                pm[48 + i] = i as i32;
                pm[64 + i] = s.state_slot;
                pm[80 + i] = s.state_slot;
                pm[96 + i] = s.state_slot;
            }
            // Pad unused batch lanes safely onto dummy_state_slot and pos=-1 (QSA skips pos<0!).
            for i in b_cnt..b_pad {
                pm[i] = 0;
                pm[16 + i] = -1;
                pm[32 + i] = -1;
                pm[48 + i] = 0;
                pm[64 + i] = dummy_sl;
                pm[80 + i] = dummy_sl;
                pm[96 + i] = dummy_sl;
            }
        }
        let use_sparse = max_pos >= (Q4_IDX_BUDGET_GROUPS as i32) * 4;
        self.drv.htod(
            self.small_meta_dev.ptr,
            &self.pin_meta[mi].as_slice()[..448],
            self.stream,
        )?;
        self.upload_ple_rows_batch(seqs, b_pad)?;

        let gkey = (b_pad, u8::from(use_sparse));
        if !self.graph_disabled {
            if let Some(g) = self.batch_decode_graphs.get(&gkey) {
                g.launch(self.stream)?;
            } else {
                self.enqueue_body(b_pad as i32, 1, true, false, true, false, use_sparse, None, None, false, None)?;
                self.drv.sync_stream(self.stream)?;
                self.drv.begin_capture(self.stream)?;
                let cap = self.enqueue_body(b_pad as i32, 1, true, false, true, false, use_sparse, None, None, false, None);
                let g = self.drv.end_capture_instantiate(self.stream)?;
                cap?;
                self.batch_decode_graphs.insert(gkey, g);
                eprintln!("[aiko-infer][Qwen4] Captured batch_decode CUDA graph (B_pad={b_pad}, sparse={use_sparse})");
            }
        } else {
            if let Some(ref prof) = self.prof {
                prof.reset();
            }
            self.enqueue_body(b_pad as i32, 1, true, false, true, false, use_sparse, None, None, false, None)?;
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
        let n_bytes = b_cnt * max_k * 4;
        let vals_dev_ptr = self.sample_topk_dev.ptr + n_bytes as u64;
        self.k.check("q4_batch_topk_ws", unsafe {
            topk_ws(
                self.sample_topk_dev.ptr,
                vals_dev_ptr,
                self.sample_part_ids.ptr,
                self.sample_part_vals.ptr,
                self.logits_f32.ptr,
                b_cnt as i32,
                vocab as i32,
                max_k as i32,
                self.stream,
            )
        })?;
        self.drv.dtoh(
            &mut self.pin_topk.as_mut_slice()[..2 * n_bytes],
            self.sample_topk_dev.ptr,
            self.stream,
        )?;
        self.wait_stream()?;
        if let Some(ref prof) = self.prof {
            prof.flush(&self.drv, &format!("batch(B={b_cnt},pad={b_pad},maxp={max_pos},sp={use_sparse})"));
        }

        out_tokens.clear();
        let pin_raw = self.pin_topk.as_slice();
        let all_ids: &[i32] = unsafe {
            std::slice::from_raw_parts(pin_raw.as_ptr().cast(), b_cnt * max_k)
        };
        let all_vals: &[f32] = unsafe {
            std::slice::from_raw_parts(pin_raw[n_bytes..].as_ptr().cast(), b_cnt * max_k)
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

    #[inline]
    pub fn can_screen_solo(&self, temp: f32, min_p: f32, top_k: usize, top_p: f32) -> bool {
        self.screened_lm.is_some()
            && (temp <= 0.0
                || (top_k > 0 && top_k <= 32)
                || (top_k == 0 && (top_p <= 0.0 || top_p >= 1.0) && min_p > 0.0))
    }

    /// Sample token 0 after `forward_prefill_paged_prefix_screened(..., skip_final_lm_head)`:
    /// uses the 100% lossless INT6-g64 screened LM head on `self.mixed[last_chunk_m - 1]` when
    /// `used_screened` is true, falling back to `sample_last_full` otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_last_post_prefill(
        &mut self,
        used_screened: bool,
        temp: f32,
        min_p: f32,
        top_k: usize,
        top_p: f32,
        seed: u64,
        pos: i64,
    ) -> Result<u32, String> {
        if used_screened {
            let h = self.w.cfg.text_config.hidden_size;
            let row = self.last_chunk_m.saturating_sub(1);
            let hidden_ptr = self.mixed.ptr + (row * h * 2) as u64;
            self.sample_solo_screened_at(hidden_ptr, temp, min_p, top_k, top_p, seed, pos)
        } else {
            self.sample_last_full(temp, min_p, top_k, top_p, seed, pos)
        }
    }

    /// 100% lossless INT6-g64 screened LM head sampling for solo M=1 decode (`self.mixed[0, H]`).
    fn sample_solo_screened(
        &mut self,
        temp: f32,
        min_p: f32,
        top_k: usize,
        top_p: f32,
        seed: u64,
        pos: i64,
    ) -> Result<u32, String> {
        self.sample_solo_screened_at(self.mixed.ptr, temp, min_p, top_k, top_p, seed, pos)
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_solo_screened_at(
        &mut self,
        hidden_ptr: u64,
        temp: f32,
        min_p: f32,
        top_k: usize,
        top_p: f32,
        seed: u64,
        pos: i64,
    ) -> Result<u32, String> {
        let scr = self.screened_lm_head_ptrs().expect("screened_lm");
        let vocab = self.w.cfg.text_config.vocab_size;
        let h = self.w.cfg.text_config.hidden_size as i32;
        if temp <= 0.0 || (top_k > 0 && top_k <= 32) {
            let k_eff = if temp <= 0.0 { 1 } else { top_k };
            let scr_topk = self
                .k
                .screened_lm_head_topk_f32
                .ok_or_else(|| "missing screened_lm_head_topk_f32".to_string())?;
            let n_b = k_eff * 4;
            let vals_dev = self.sample_topk_dev.ptr + n_b as u64;
            let kth_ids = self.sample_topk_dev.ptr + (Q4_MAX_BATCH_SEQS * 32 * 4) as u64;
            let kth_vals = kth_ids + 32 * 4;
            self.k.check("q4_solo_scr_topk", unsafe {
                scr_topk(
                    self.sample_topk_dev.ptr,
                    vals_dev,
                    hidden_ptr,
                    self.w.lm_head.ptr,
                    scr.w_q6_lo,
                    scr.w_q6_hi,
                    scr.w_scale_g64,
                    scr.w_res_norm_int6,
                    scr.ws_ub_f32,
                    scr.ws_lb_f32,
                    scr.ws_meta_u32,
                    self.sample_part_ids.ptr,
                    self.sample_part_vals.ptr,
                    kth_ids,
                    kth_vals,
                    scr.ws_cand_ids_i32,
                    scr.ws_cand_vals_f32,
                    1,
                    vocab as i32,
                    h,
                    k_eff as i32,
                    self.stream,
                )
            })?;
            let read_b = if temp <= 0.0 { 4 } else { 2 * n_b };
            self.drv.dtoh(
                &mut self.pin_topk.as_mut_slice()[..read_b],
                self.sample_topk_dev.ptr,
                self.stream,
            )?;
            self.wait_stream()?;
            let pin_raw = self.pin_topk.as_slice();
            if temp <= 0.0 {
                let id = i32::from_le_bytes(pin_raw[..4].try_into().unwrap());
                return Ok(id.max(0) as u32);
            }
            let ids: &[i32] = unsafe { std::slice::from_raw_parts(pin_raw.as_ptr().cast(), k_eff) };
            let vals: &[f32] =
                unsafe { std::slice::from_raw_parts(pin_raw[n_b..].as_ptr().cast(), k_eff) };
            return Ok(sample_from_sorted_topk(ids, vals, temp, min_p, top_p, seed, pos));
        }

        // Non-greedy `min_p` filter (`top_k == 0, top_p == 1.0, min_p > 0.0`)
        let scr_minp = self
            .k
            .screened_lm_head_minp_filter_f32
            .ok_or_else(|| "missing screened_lm_head_minp_filter_f32".to_string())?;
        let inv_t = 1.0 / temp;
        let min_p_cut = min_p.ln();
        self.k.check("q4_solo_scr_minp", unsafe {
            scr_minp(
                self.filter_out_dev.ptr,
                hidden_ptr,
                self.w.lm_head.ptr,
                scr.w_q6_lo,
                scr.w_q6_hi,
                scr.w_scale_g64,
                scr.w_res_norm_int6,
                scr.ws_ub_f32,
                scr.ws_meta_u32,
                scr.ws_cand_ids_i32,
                scr.ws_cand_vals_f32,
                vocab as i32,
                h,
                inv_t,
                min_p_cut,
                self.stream,
            )
        })?;
        let sz = std::mem::size_of::<AikoSampleFilterOut>();
        self.drv.dtoh(
            &mut self.pin_filter.as_mut_slice()[..sz],
            self.filter_out_dev.ptr,
            self.stream,
        )?;
        self.wait_stream()?;
        let filt = unsafe {
            std::ptr::read_unaligned(self.pin_filter.as_slice().as_ptr().cast::<AikoSampleFilterOut>())
        };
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
        // Rare >256-candidate overflow: exact full BF16 LM head fallback!
        self.q4_linear(
            "q4_lm_head_solo_fallback",
            self.logits_f32.ptr,
            hidden_ptr,
            self.w.lm_head.ptr,
            self.c12.lm_head.as_ref(),
            1,
            vocab as i32,
            h,
            true,
        )?;
        self.sample_last_full(temp, min_p, top_k, top_p, seed, pos)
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
            if let Some(topk_ws) = self.k.topk_f32_batched_ws {
                self.k.check("q4_greedy_argmax_ws", unsafe {
                    topk_ws(
                        self.sample_topk_dev.ptr,
                        self.sample_topk_dev.ptr + 4,
                        self.sample_part_ids.ptr,
                        self.sample_part_vals.ptr,
                        self.logits_f32.ptr,
                        1,
                        vocab as i32,
                        1,
                        self.stream,
                    )
                })?;
                self.drv.dtoh(
                    &mut self.pin_topk.as_mut_slice()[..4],
                    self.sample_topk_dev.ptr,
                    self.stream,
                )?;
                self.wait_stream()?;
                let id = i32::from_le_bytes(
                    self.pin_topk.as_slice()[..4].try_into().unwrap(),
                );
                return Ok(id.max(0) as u32);
            }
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
                let n_b = top_k * 4;
                self.k.check("q4_sample_topk_ws", unsafe {
                    topk_ws(
                        self.sample_topk_dev.ptr,
                        self.sample_topk_dev.ptr + n_b as u64,
                        self.sample_part_ids.ptr,
                        self.sample_part_vals.ptr,
                        self.logits_f32.ptr,
                        1,
                        vocab as i32,
                        top_k as i32,
                        self.stream,
                    )
                })?;
                self.drv.dtoh(
                    &mut self.pin_topk.as_mut_slice()[..2 * n_b],
                    self.sample_topk_dev.ptr,
                    self.stream,
                )?;
                self.wait_stream()?;
                let pin_raw = self.pin_topk.as_slice();
                let ids: &[i32] = unsafe {
                    std::slice::from_raw_parts(pin_raw.as_ptr().cast(), top_k)
                };
                let vals: &[f32] = unsafe {
                    std::slice::from_raw_parts(pin_raw[n_b..].as_ptr().cast(), top_k)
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
        self.forward_prefill_paged_prefix_screened(
            tokens,
            block_table,
            state_slot,
            start_pos,
            save_boundary,
            snap_slot,
            capture_dflash_taps,
            defer_last_df_ingest,
            false,
        )
    }

    /// Chunked prefill supporting `skip_final_lm_head` so token-0 sampling uses the 100% lossless
    /// screened INT6 LM head directly on `self.mixed[last_chunk_m - 1]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prefill_paged_prefix_screened(
        &mut self,
        tokens: &[u32],
        block_table: &[i32],
        state_slot: i32,
        start_pos: usize,
        save_boundary: Option<usize>,
        snap_slot: Option<i32>,
        capture_dflash_taps: bool,
        defer_last_df_ingest: bool,
        skip_final_lm_head: bool,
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
        let mut chunks_in_flight = 0usize;
        let first_cap = (m - start_pos).min(chunk_cap);
        let mut positions: Vec<i32> = Vec::with_capacity(first_cap);
        let mut slots: Vec<i32> = Vec::with_capacity(first_cap);
        while off < m {
            if chunks_in_flight >= 3 {
                self.wait_stream()?;
                chunks_in_flight = 0;
            }
            let mut c_len = (m - off).min(chunk_cap);
            let can_inline_snap = self.q4k.ple_postops_devslot_snap.is_some()
                && self.q4k.gdn_forward_devslot_strided_snap.is_some();
            let mut inline_snap: Option<(i32, i32)> = None;
            if !saved {
                if let (Some(sb), Some(ss)) = (save_boundary, snap_slot) {
                    if sb > off && sb < off + c_len {
                        if can_inline_snap && ss != state_slot {
                            inline_snap = Some(((sb - off - 1) as i32, ss));
                        } else {
                            c_len = sb - off;
                        }
                    }
                }
            }
            let is_last = off + c_len >= m;
            let chunk_toks = &tokens[off..off + c_len];
            positions.clear();
            positions.extend((off..off + c_len).map(|p| p as i32));
            slots.clear();
            slots.extend(
                (off..off + c_len)
                    .map(|p| (block_table[p / Q4_KV_BLOCK_SIZE] << 6) | ((p & 63) as i32)),
            );
            let dst_slots = [state_slot];
            let prev = [
                if off >= 2 { tokens[off - 2] as i64 } else { -1 },
                if off >= 1 { tokens[off - 1] as i64 } else { -1 },
            ];
            self.forward_chunk_ex(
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
                !is_last || skip_final_lm_head,
                inline_snap,
            )?;
            if inline_snap.is_some() {
                saved = true;
            }
            if capture_dflash_taps {
                if is_last && defer_last_df_ingest {
                    deferred_c_len = c_len;
                } else if let Some(ref df) = self.dflash {
                    let c_pos_ptr = if c_len <= 16 {
                        self.small_meta_dev.ptr + 64
                    } else {
                        self.pos_dev.ptr
                    };
                    df.ingest_context(
                        &self.k,
                        self.lt_ws.ptr,
                        self.lt_ws.bytes as u64,
                        c_len,
                        c_pos_ptr,
                        c_pos_ptr,
                        self.stream,
                    )?;
                }
            }
            off += c_len;
            chunks_in_flight += 1;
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
            let c_pos_ptr = if last_c_len <= 16 {
                self.small_meta_dev.ptr + 64
            } else {
                self.pos_dev.ptr
            };
            df.ingest_context(
                &self.k,
                self.lt_ws.ptr,
                self.lt_ws.bytes as u64,
                last_c_len,
                c_pos_ptr,
                c_pos_ptr,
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

        let mut total_t = 0usize;
        for r in reqs {
            total_t += r.tokens.len().saturating_sub(r.start_pos);
        }
        if total_t == 0 || total_t > self.max_t {
            return Err(format!("Qwen4 varlen prefill total_t={total_t} out of range (max_t={})", self.max_t));
        }

        let mut all_row_ids: Vec<u32> = Vec::with_capacity(total_t * PLE_N_HEADS);
        let mut max_pos = 0i32;

        for (i, r) in reqs.iter().enumerate() {
            if r.start_pos == 0 {
                self.drv.memset_zero(
                    self.ple_history.ptr + (r.state_slot as u64) * (hist_bytes as u64),
                    hist_bytes,
                    self.stream,
                )?;
            }
            self.sync_bt_lane(i, r.block_table)?;
        }

        self.pin_meta_idx = (self.pin_meta_idx + 1) & 3;
        let mi = self.pin_meta_idx;
        let mt = self.max_t;
        {
            let pm: &mut [i32] = unsafe {
                std::slice::from_raw_parts_mut(
                    self.pin_meta[mi].as_mut_slice().as_mut_ptr().cast::<i32>(),
                    5 * mt + 128,
                )
            };
            let mut cur = 0usize;
            pm[5 * mt + 32] = 0; // seq_starts[0]
            let mut one = Vec::new();
            for (i, r) in reqs.iter().enumerate() {
                let tail = &r.tokens[r.start_pos..];
                if let Some(ref ple) = self.w.ple_table {
                    let prev = [
                        if r.start_pos >= 2 { r.tokens[r.start_pos - 2] as i64 } else { -1 },
                        if r.start_pos >= 1 { r.tokens[r.start_pos - 1] as i64 } else { -1 },
                    ];
                    one.clear();
                    ple.consts.compute_rows(tail, prev, &mut one);
                    all_row_ids.extend_from_slice(&one);
                }
                for (j, &t) in tail.iter().enumerate() {
                    let p = r.start_pos + j;
                    max_pos = max_pos.max(p as i32);
                    pm[cur] = t as i32;
                    pm[mt + cur] = p as i32;
                    pm[2 * mt + cur] = (r.block_table[p / Q4_KV_BLOCK_SIZE] << 6) | ((p & 63) as i32);
                    pm[3 * mt + cur] = i as i32;
                    cur += 1;
                }
                pm[4 * mt + i] = r.state_slot;
                pm[5 * mt + i] = r.state_slot;
                pm[5 * mt + 16 + i] = r.state_slot;
                pm[5 * mt + 32 + i + 1] = cur as i32;
                pm[5 * mt + 64 + i] = i32::from(r.start_pos > 0);
                pm[5 * mt + 80 + i] = (cur - 1) as i32;
            }
        }

        if let Some(ref ple) = self.w.ple_table {
            self.pin_ple_idx = (self.pin_ple_idx + 1) & 3;
            let pi = self.pin_ple_idx;
            let need = total_t * PLE_EMBED_DIM * 2;
            ple.gather_rows(&all_row_ids, &mut self.pin_ple[pi].as_mut_slice()[..need])?;
            self.drv.htod(self.ple_emb_dev.ptr, &self.pin_ple[pi].as_slice()[..need], self.stream)?;
        }
        let pb = self.pin_meta[mi].as_slice();
        let tb = total_t * 4;
        let bb = b_cnt * 4;
        let mbo = mt * 4;
        self.drv.htod(self.ids_dev.ptr, &pb[0..tb], self.stream)?;
        self.drv.htod(self.pos_dev.ptr, &pb[mbo..mbo + tb], self.stream)?;
        self.drv.htod(self.slots_dev.ptr, &pb[2 * mbo..2 * mbo + tb], self.stream)?;
        self.drv.htod(self.tok_seq_dev.ptr, &pb[3 * mbo..3 * mbo + tb], self.stream)?;
        self.tok_seq_zero_len = reqs
            .first()
            .map(|r| r.tokens.len().saturating_sub(r.start_pos))
            .unwrap_or(0);
        self.drv.htod(self.dst_slots_dev.ptr, &pb[4 * mbo..4 * mbo + bb], self.stream)?;
        self.drv.htod(self.prev_slots_dev.ptr, &pb[5 * mbo..5 * mbo + bb], self.stream)?;
        self.drv.htod(self.ple_slots_dev.ptr, &pb[5 * mbo + 64..5 * mbo + 64 + bb], self.stream)?;
        self.drv.htod(self.seq_starts_dev.ptr, &pb[5 * mbo + 128..5 * mbo + 128 + (b_cnt + 1) * 4], self.stream)?;
        self.drv.htod(self.has_init_dev.ptr, &pb[5 * mbo + 256..5 * mbo + 256 + bb], self.stream)?;
        self.drv.htod(self.last_idx_dev.ptr, &pb[5 * mbo + 320..5 * mbo + 320 + bb], self.stream)?;

        let use_sparse = max_pos >= (Q4_IDX_BUDGET_GROUPS as i32) * 4;
        if let Some(ref prof) = self.prof {
            prof.reset();
        }
        self.cur_prefill_min_pos = -1;
        self.cur_prefill_max_pos = max_pos;
        let body_res = self.enqueue_body(
            1,
            total_t as i32,
            false,
            false,
            false,
            false,
            use_sparse,
            None,
            Some(b_cnt as i32),
            false,
            None,
        );
        self.cur_prefill_min_pos = 0;
        self.cur_prefill_max_pos = 0;
        body_res?;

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
        let n_bytes = b_cnt * max_k * 4;
        self.k.check("q4_batch_pf_topk_ws", unsafe {
            topk_ws(
                self.sample_topk_dev.ptr,
                self.sample_topk_dev.ptr + n_bytes as u64,
                self.sample_part_ids.ptr,
                self.sample_part_vals.ptr,
                self.logits_f32.ptr,
                b_cnt as i32,
                vocab as i32,
                max_k as i32,
                self.stream,
            )
        })?;
        self.drv.dtoh(
            &mut self.pin_topk.as_mut_slice()[..2 * n_bytes],
            self.sample_topk_dev.ptr,
            self.stream,
        )?;
        self.wait_stream()?;
        if let Some(ref prof) = self.prof {
            prof.flush(&self.drv, &format!("vbatch_pf(B={b_cnt},T={total_t},sp={use_sparse})"));
        }
        out_tokens.clear();
        let pin_raw = self.pin_topk.as_slice();
        let all_ids: &[i32] = unsafe {
            std::slice::from_raw_parts(pin_raw.as_ptr().cast(), b_cnt * max_k)
        };
        let all_vals: &[f32] = unsafe {
            std::slice::from_raw_parts(pin_raw[n_bytes..].as_ptr().cast(), b_cnt * max_k)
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

        let stage_prof = std::env::var("AIKO_Q4_DF2_STAGE_PROF")
            .ok()
            .is_some_and(|v| v == "1");
        let st_t0 = if stage_prof {
            let _ = self.drv.sync_stream(self.stream);
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut cand_toks = [0u32; 32];
        debug_assert!(m <= cand_toks.len());
        let scr_ptrs = if self.df2_screened_lm_head {
            self.screened_lm_head_ptrs()
        } else {
            None
        };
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
                self.w.embed_tokens.ptr,
                self.w.lm_head.ptr,
                self.c12.lm_head.as_ref().map(|b| b.ptr),
                scr_ptrs,
                self.lt_ws.ptr,
                self.lt_ws.bytes as u64,
                target_pos,
                self.stream,
            )?;
            df.read_draft_tokens_bs1_pinned(
                &self.drv,
                anchor_tok,
                &self.done_waiter,
                Q4_SPIN_LIMIT_US,
                self.stream,
                &mut cand_toks[..m],
            )
        })();
        if let Err(e) = draft_res {
            self.dflash = Some(df);
            return Err(e);
        }
        let st_t1 = st_t0.map(|_| std::time::Instant::now());

        // 2. Snapshot PLE history row + upload verify metadata & PLE rows via pinned DMA.
        let h_d = self.w.cfg.text_config.hidden_size * self.w.cfg.text_config.hc_count;
        let hist_bytes = 9 * h_d * 4;
        let ple_slot = if target_pos > 0 && prev_commit_slot >= 0 {
            prev_commit_slot
        } else {
            dst_slots[0]
        };
        let ple_row_ptr = self.ple_history.ptr + (ple_slot as u64) * (hist_bytes as u64);
        self.drv.dtod(self.ple_hist_bak.ptr, ple_row_ptr, hist_bytes, self.stream)?;
        self.sync_bt_lane(0, block_table)?;

        self.pin_meta_idx = (self.pin_meta_idx + 1) & 3;
        let mi = self.pin_meta_idx;
        let verify_pos_ptr = if m <= 16 {
            {
                let pm: &mut [i32] = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.pin_meta[mi].as_mut_slice().as_mut_ptr().cast::<i32>(),
                        112,
                    )
                };
                for i in 0..m {
                    let p = target_pos + i;
                    pm[i] = cand_toks[i] as i32;
                    pm[16 + i] = p as i32;
                    pm[32 + i] = (block_table[p / Q4_KV_BLOCK_SIZE] << 6) | ((p & 63) as i32);
                    pm[48 + i] = 0;
                    pm[64 + i] = dst_slots[i];
                }
                pm[80] = prev_commit_slot;
                pm[96] = ple_slot;
            }
            self.drv.htod(
                self.small_meta_dev.ptr,
                &self.pin_meta[mi].as_slice()[..448],
                self.stream,
            )?;
            self.small_meta_dev.ptr + 64
        } else {
            let mt = self.max_t;
            {
                let pm: &mut [i32] = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.pin_meta[mi].as_mut_slice().as_mut_ptr().cast::<i32>(),
                        5 * mt + 128,
                    )
                };
                for i in 0..m {
                    let p = target_pos + i;
                    pm[i] = cand_toks[i] as i32;
                    pm[mt + i] = p as i32;
                    pm[2 * mt + i] = (block_table[p / Q4_KV_BLOCK_SIZE] << 6) | ((p & 63) as i32);
                    pm[3 * mt + i] = 0;
                    pm[4 * mt + i] = dst_slots[i];
                }
                pm[5 * mt] = prev_commit_slot;
                pm[5 * mt + 16] = ple_slot;
            }
            let pb = self.pin_meta[mi].as_slice();
            let mb = m * 4;
            let mbo = mt * 4;
            self.drv.htod(self.ids_dev.ptr, &pb[0..mb], self.stream)?;
            self.drv.htod(self.pos_dev.ptr, &pb[mbo..mbo + mb], self.stream)?;
            self.drv.htod(self.slots_dev.ptr, &pb[2 * mbo..2 * mbo + mb], self.stream)?;
            self.drv.htod(self.tok_seq_dev.ptr, &pb[3 * mbo..3 * mbo + mb], self.stream)?;
            self.drv.htod(self.dst_slots_dev.ptr, &pb[4 * mbo..4 * mbo + mb], self.stream)?;
            self.drv.htod(self.prev_slots_dev.ptr, &pb[5 * mbo..5 * mbo + 4], self.stream)?;
            self.drv.htod(self.ple_slots_dev.ptr, &pb[5 * mbo + 64..5 * mbo + 68], self.stream)?;
            self.pos_dev.ptr
        };
        self.upload_ple_rows(&cand_toks[..m], prev_tokens)?;
        let st_t2 = st_t0.map(|_| {
            let _ = self.drv.sync_stream(self.stream);
            std::time::Instant::now()
        });

        // 3. CUDA-graphed target verify forward (`M = 8`, fused GEMMs, tap capture, optional screened LM head).
        let use_sparse = (target_pos + m - 1) >= Q4_IDX_BUDGET_GROUPS * 4;
        let has_init = target_pos > 0;
        let use_screened_ver = scr_ptrs.is_some()
            && (temp <= 0.0 || min_p > 0.0 || top_k > 0 || (top_p > 0.0 && top_p < 1.0));
        let bucket = (u8::from(use_screened_ver) << 2) | (u8::from(use_sparse) << 1) | u8::from(has_init);
        self.dflash = Some(df);
        if !self.graph_disabled {
            if let Some(g) = self.dflash_verify_graphs.get(&bucket) {
                g.launch(self.stream)?;
            } else {
                self.enqueue_body(1, m as i32, has_init, true, true, true, use_sparse, None, None, use_screened_ver, None)?;
                self.drv.sync_stream(self.stream)?;
                self.drv.begin_capture(self.stream)?;
                let cap = self.enqueue_body(1, m as i32, has_init, true, true, true, use_sparse, None, None, use_screened_ver, None);
                let g = self.drv.end_capture_instantiate(self.stream)?;
                cap?;
                self.dflash_verify_graphs.insert(bucket, g);
                eprintln!("[aiko-infer][Qwen4-DFlash2] Captured verify CUDA graph (M={m}, sparse={use_sparse}, init={has_init}, screened={use_screened_ver})");
            }
        } else {
            if let Some(ref prof) = self.prof {
                prof.reset();
            }
            self.enqueue_body(1, m as i32, has_init, true, true, true, use_sparse, None, None, use_screened_ver, None)?;
            if let Some(ref prof) = self.prof {
                let _ = self.drv.sync_stream(self.stream);
                prof.flush(&self.drv, &format!("df2_ver(M={m},pos={target_pos},sp={use_sparse})"));
            }
        }

        // 4. Exact lossless rejection sampling (100% lossless INT6 screened LM head or full BF16).
        let st_t3 = st_t0.map(|_| {
            let _ = self.drv.sync_stream(self.stream);
            std::time::Instant::now()
        });
        let df_mut = self.dflash.as_mut().unwrap();
        let n_acc = if let (true, Some(scr)) = (use_screened_ver, scr_ptrs) {
            df_mut.verify_block_sample_screened_sync(
                &self.drv,
                &self.k,
                self.mixed.ptr,
                self.w.lm_head.ptr,
                scr,
                k_steps,
                if temp <= 0.0 { 0.0 } else { temp },
                if temp <= 0.0 { 0.0 } else { min_p },
                top_k,
                top_p,
                seed,
                target_pos as i64,
                self.stream,
                out_emitted,
            )?
        } else {
            df_mut.verify_block_sample_f32_full_sync(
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
            )?
        };

        // 5. Commit accepted+bonus taps `0..=n_acc` into DFlash-2 KV caches (CUDA-graphed!).
        let st_t4 = st_t0.map(|_| std::time::Instant::now());
        df_mut.ingest_context_graphed(
            &self.drv,
            &self.k,
            self.lt_ws.ptr,
            self.lt_ws.bytes as u64,
            n_acc + 1,
            verify_pos_ptr,
            verify_pos_ptr,
            self.stream,
        )?;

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
        if let (Some(t0), Some(t1), Some(t2), Some(t3), Some(t4)) = (st_t0, st_t1, st_t2, st_t3, st_t4) {
            let _ = self.drv.sync_stream(self.stream);
            let t5 = std::time::Instant::now();
            eprintln!(
                "[Q4DF2-STAGE] pos={target_pos} sp={use_sparse} acc={n_acc} | draft={:.3}ms ple_meta={:.3}ms verify={:.3}ms sample={:.3}ms ingest_rb={:.3}ms | sum={:.3}ms",
                (t1 - t0).as_secs_f64() * 1000.0,
                (t2 - t1).as_secs_f64() * 1000.0,
                (t3 - t2).as_secs_f64() * 1000.0,
                (t4 - t3).as_secs_f64() * 1000.0,
                (t5 - t4).as_secs_f64() * 1000.0,
                (t5 - t0).as_secs_f64() * 1000.0,
            );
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
