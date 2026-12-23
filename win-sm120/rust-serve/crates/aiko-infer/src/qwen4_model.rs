//! Pure-Rust + CUDA `Qwen4Model` (`Qwen4-35B-A3B` NVFP4 QAT) forward pass.
//!
//! Zero Python, zero LibTorch. Features:
//! - 4-stream mHC hyper-connections (`1/4` scaling, `2*sigmoid` inject)
//! - Layer-1 PLE n-gram embeddings pipelined across Layer 0 GPU compute (`optane`|`ram`)
//! - 30 GDN layers (`16K/32V/128d`, `conv=4`, `sigmoid` gate) with per-slot rollback
//! - 10 QSA full-attention layers (`16Q/2KV/256d`, `n_rot=64`, packed sigmoid gate)
//! - 40×256 top-8 SM120 NVFP4 MoE + gated BF16 shared expert
//! - Final `hyper_connection_mixer` readout (no `model.norm`)
//! - Optional DFlash-2 (`block_size=8`, `K=7`) with exact target taps at `[19, 23, 27, 31, 35]`

use crate::dflash2::{DFlash2State, DFlash2Weights};
use crate::kernels_ffi::{AikoKernels, AikoSampleFilterOut, CuStream, CudaDriver, GpuBuf, PinnedBuf};
use crate::ple::{PLE_EMBED_DIM, PLE_NGRAM_SIZE, PLE_N_HEADS, PLE_ROW_BYTES};
use crate::qwen4_loader::{Qwen4HcWeights, Qwen4LoadedWeights, Qwen4MixerWeights};
use std::path::Path;
use std::sync::Arc;

pub const Q4_KV_BLOCK_SIZE: usize = 64;
pub const Q4_MAX_BLOCKS_PER_SEQ: usize = 16_384; // 1M tokens
pub const Q4_MAX_STATE_SLOTS: usize = 32;
const Q4_SPIN_LIMIT_US: u32 = 20_000;

#[allow(clippy::type_complexity)]
struct Q4Kernels {
    broadcast_embed: unsafe extern "C" fn(u64, u64, u64, i32, i32, i32, u64) -> i32,
    mhc_rms_norm: unsafe extern "C" fn(u64, u64, u64, i32, i32, f32, u64) -> i32,
    mhc_down_silu: unsafe extern "C" fn(u64, i64, i32, u64) -> i32,
    mhc_pre_gated: unsafe extern "C" fn(u64, u64, u64, i32, i32, i32, u64) -> i32,
    mhc_post_inject: unsafe extern "C" fn(u64, u64, u64, u64, i32, i32, i32, u64) -> i32,
    ple_postops: unsafe extern "C" fn(
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, f32, u64,
    ) -> i32,
    router_topk8: unsafe extern "C" fn(u64, u64, u64, i32, i32, i32, u64) -> i32,
    nvfp4_moe: unsafe extern "C" fn(
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
        i32, i32, i32, i32, u64,
    ) -> i32,
    add_gated_shared: unsafe extern "C" fn(u64, u64, u64, i32, i32, u64) -> i32,
    qsa_split_q_gate_norm_rope:
        unsafe extern "C" fn(u64, u64, u64, u64, u64, i32, i32, i32, i32, f32, f32, u64) -> i32,
    qsa_store_kv:
        unsafe extern "C" fn(u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, f32, f32, u64) -> i32,
    qsa_attn:
        unsafe extern "C" fn(u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, f32, u64) -> i32,
    sigmoid_mul: unsafe extern "C" fn(u64, u64, u64, i64, u64) -> i32,
    gdn_forward_seq: unsafe extern "C" fn(
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
        i32, u64, i32, i32, i32, i32, i32, i32, f32, u64,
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
            ple_postops: req(k.q4_ple_postops_bf16, "aiko_q4_ple_postops_bf16")?,
            router_topk8: req(k.q4_router_topk8, "aiko_q4_router_topk8")?,
            nvfp4_moe: req(k.q4_nvfp4_moe_bf16, "aiko_q4_nvfp4_moe_bf16")?,
            add_gated_shared: req(k.q4_add_gated_shared_bf16, "aiko_q4_add_gated_shared_bf16")?,
            qsa_split_q_gate_norm_rope: req(
                k.q4_qsa_split_q_gate_norm_rope,
                "aiko_q4_qsa_split_q_gate_norm_rope",
            )?,
            qsa_store_kv: req(k.q4_qsa_store_kv_bf16, "aiko_q4_qsa_store_kv_bf16")?,
            qsa_attn: req(k.q4_qsa_attn_bf16, "aiko_q4_qsa_attn_bf16")?,
            sigmoid_mul: req(k.q4_sigmoid_mul_bf16, "aiko_q4_sigmoid_mul_bf16")?,
            gdn_forward_seq: req(k.q4_gdn_forward_seq, "aiko_q4_gdn_forward_seq")?,
        })
    }
}

pub struct Qwen4Model {
    pub drv: Arc<CudaDriver>,
    pub k: Arc<AikoKernels>,
    q4k: Q4Kernels,
    pub stream: CuStream,
    pub w: Qwen4LoadedWeights,
    pub dflash: Option<DFlash2State>,
    // State pools
    pub gdn_conv: Vec<GpuBuf>,   // per GDN layer: [slots, qkv_dim, 3] FP32
    pub gdn_ssm: Vec<GpuBuf>,    // per GDN layer: [slots, h_v, 128, 128] FP32
    pub qsa_k_cache: Vec<GpuBuf>,// per QSA layer: [total_kv_slots, n_kv, 256] BF16
    pub qsa_v_cache: Vec<GpuBuf>,// per QSA layer: [total_kv_slots, n_kv, 256] BF16
    pub ple_history: GpuBuf,     // [slots, 4*H, 9] FP32
    ple_hist_bak: GpuBuf,        // [4*H, 9] FP32 rollback backup for DFlash-2
    pub state_slots: usize,
    pub num_kv_blocks: usize,
    pub total_kv_slots: usize,
    pub max_seq_len: usize,
    pub max_t: usize,
    // Scratch buffers
    lt_ws: GpuBuf,
    r_buf: GpuBuf,               // [max_t, 4*H] BF16
    r_norm: GpuBuf,              // [max_t, 4*H] BF16
    hc_lo: GpuBuf,               // [max_t, 256] BF16
    hc_gate: GpuBuf,             // [max_t, 4*H] BF16
    hc_inject: GpuBuf,           // [max_t, 4] BF16
    mixed: GpuBuf,               // [max_t, H] BF16
    block_out: GpuBuf,           // [max_t, H] BF16
    ple_emb_dev: GpuBuf,         // [max_t, H] BF16
    ple_key: GpuBuf,             // [max_t, 4*H] BF16
    ple_val: GpuBuf,             // [max_t, H] BF16
    ple_gate_tmp: GpuBuf,        // [max_t, 4] FP32
    ple_norm_gated: GpuBuf,      // [max_t, 4*H] FP32
    gdn_qkv: GpuBuf,             // [max_t, 8192] BF16
    gdn_z: GpuBuf,               // [max_t, 4096] BF16
    gdn_a: GpuBuf,               // [max_t, 32] BF16
    gdn_b: GpuBuf,               // [max_t, 32] BF16
    gdn_qkv_silu_f32: GpuBuf,    // [max_t, 8192] FP32
    gdn_g_tmp: GpuBuf,           // [max_t, 32] FP32
    gdn_beta_tmp: GpuBuf,        // [max_t, 32] FP32
    gdn_ssm_out_f32: GpuBuf,     // [max_t, 4096] FP32
    gdn_out_bf16: GpuBuf,        // [max_t, 4096] BF16
    qsa_qg: GpuBuf,              // [max_t, 8192] BF16
    qsa_q: GpuBuf,               // [max_t, 4096] BF16
    qsa_gate: GpuBuf,            // [max_t, 4096] BF16
    qsa_k: GpuBuf,               // [max_t, 512] BF16
    qsa_v: GpuBuf,               // [max_t, 512] BF16
    qsa_attn_out: GpuBuf,        // [max_t, 4096] BF16
    router_bf16: GpuBuf,         // [max_t, 256] BF16
    router_f32: GpuBuf,          // [max_t, 256] FP32
    topk_ids: GpuBuf,            // [max_t, 8] i32
    topk_w: GpuBuf,              // [max_t, 8] f32
    moe_inter: GpuBuf,           // [max_t * 8, inter] BF16
    sh_g: GpuBuf,                // [max_t, inter] BF16
    sh_u: GpuBuf,                // [max_t, inter] BF16
    sh_o: GpuBuf,                // [max_t, H] BF16
    sh_gate_logit: GpuBuf,       // [max_t] BF16
    logits_bf16: GpuBuf,         // [max_dflash_m, vocab] BF16
    logits_f32: GpuBuf,          // [max_dflash_m, vocab] FP32
    filter_out_dev: GpuBuf,
    filter_ws_max: GpuBuf,
    filter_ws_idx: GpuBuf,
    sample_topk_ids: GpuBuf,
    sample_topk_vals: GpuBuf,
    sample_part_ids: GpuBuf,
    sample_part_vals: GpuBuf,
    ids_dev: GpuBuf,
    pos_dev: GpuBuf,
    slots_dev: GpuBuf,
    tok_seq_dev: GpuBuf,
    dst_slots_dev: GpuBuf,
    bt_dev: GpuBuf,
    pin_ple: PinnedBuf,
    pin_filter: PinnedBuf,
    gdn_repeat_interleave: i32,
}

impl Drop for Qwen4Model {
    fn drop(&mut self) {
        let _ = self.drv.ensure_current();
        if self.stream != 0 {
            let _ = self.drv.sync_stream(self.stream);
        }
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
        let tc = &w.cfg.text_config;
        let h = tc.hidden_size;
        let hc = tc.hc_count;
        let hc_lr = tc.hc_lowrank;
        let h_d = h * hc;
        let max_t = max_t.clamp(256, 4096);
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
            .unwrap_or(16usize)
            .clamp(8, Q4_MAX_STATE_SLOTS);
        let mut gdn_conv = Vec::with_capacity(n_gdn);
        let mut gdn_ssm = Vec::with_capacity(n_gdn);
        for _ in 0..n_gdn {
            let c = drv.alloc(state_slots * gdn_qkv_dim * 3 * 4)?;
            let s = drv.alloc(state_slots * h_v * 128 * 128 * 4)?;
            drv.memset_zero(c.ptr, c.bytes, stream)?;
            drv.memset_zero(s.ptr, s.bytes, stream)?;
            gdn_conv.push(c);
            gdn_ssm.push(s);
        }
        let ple_history = drv.alloc(state_slots * h_d * 9 * 4)?;
        drv.memset_zero(ple_history.ptr, ple_history.bytes, stream)?;
        let ple_hist_bak = drv.alloc(h_d * 9 * 4)?;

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

        let lt_ws = drv.alloc(32 * 1024 * 1024)?;
        let (cu_free, cu_total) = drv.mem_get_info()?;
        let used_now = cu_total.saturating_sub(cu_free);
        let phys_budget = local_budget_bytes
            .map(|b| (b as usize).min(cu_total))
            .unwrap_or(cu_total);
        let util = gpu_mem_util.clamp(0.50, 0.96);
        let min_headroom = 2_684_354_560usize; // 2.5 GiB headroom
        let safe_cap = ((phys_budget as f64) * util) as usize;
        let kv_budget = safe_cap
            .min(phys_budget.saturating_sub(min_headroom))
            .saturating_sub(used_now)
            .min(cu_free.saturating_sub(min_headroom));
        let bytes_per_tok = n_qsa * 2 * n_kv * hd * 2; // K+V BF16
        let bytes_per_blk = Q4_KV_BLOCK_SIZE * bytes_per_tok;
        let num_kv_blocks = (kv_budget / bytes_per_blk).max(256);
        let total_kv_slots = num_kv_blocks * Q4_KV_BLOCK_SIZE;
        let effective_max_seq_len = max_seq_len
            .min(total_kv_slots)
            .min(Q4_MAX_BLOCKS_PER_SEQ * Q4_KV_BLOCK_SIZE);
        eprintln!(
            "[aiko-infer][Qwen4] QSA KV pool auto-sized: {} blks ({} tokens, {:.2} GiB BF16) | max_seq_len={} | state_slots={}",
            num_kv_blocks,
            total_kv_slots,
            (num_kv_blocks * bytes_per_blk) as f64 / (1024.0_f64.powi(3)),
            effective_max_seq_len,
            state_slots
        );
        let mut qsa_k_cache = Vec::with_capacity(n_qsa);
        let mut qsa_v_cache = Vec::with_capacity(n_qsa);
        for _ in 0..n_qsa {
            let kc = drv.alloc(total_kv_slots * n_kv * hd * 2)?;
            let vc = drv.alloc(total_kv_slots * n_kv * hd * 2)?;
            drv.memset_zero(kc.ptr, kc.bytes, stream)?;
            drv.memset_zero(vc.ptr, vc.bytes, stream)?;
            qsa_k_cache.push(kc);
            qsa_v_cache.push(vc);
        }
        let gdn_repeat_interleave: i32 = std::env::var("AIKO_Q4_GDN_REPEAT_INTERLEAVE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1);

        let pin_ple = drv.alloc_pinned(max_t * PLE_EMBED_DIM * 2)?;
        let pin_filter = drv.alloc_pinned(std::mem::size_of::<AikoSampleFilterOut>())?;
        let r_buf = drv.alloc(max_t * h_d * 2)?;
        let r_norm = drv.alloc(max_t * h_d * 2)?;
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
        let gdn_qkv = drv.alloc(max_t * gdn_qkv_dim * 2)?;
        let gdn_z = drv.alloc(max_t * gdn_v_dim * 2)?;
        let gdn_a = drv.alloc(max_t * h_v * 2)?;
        let gdn_b = drv.alloc(max_t * h_v * 2)?;
        let gdn_qkv_silu_f32 = drv.alloc(max_t * gdn_qkv_dim * 4)?;
        let gdn_g_tmp = drv.alloc(max_t * h_v * 4)?;
        let gdn_beta_tmp = drv.alloc(max_t * h_v * 4)?;
        let gdn_ssm_out_f32 = drv.alloc(max_t * gdn_v_dim * 4)?;
        let gdn_out_bf16 = drv.alloc(max_t * gdn_v_dim * 2)?;
        let qsa_qg = drv.alloc(max_t * n_q * 2 * hd * 2)?;
        let qsa_q = drv.alloc(max_t * n_q * hd * 2)?;
        let qsa_gate = drv.alloc(max_t * n_q * hd * 2)?;
        let qsa_k = drv.alloc(max_t * n_kv * hd * 2)?;
        let qsa_v = drv.alloc(max_t * n_kv * hd * 2)?;
        let qsa_attn_out = drv.alloc(max_t * n_q * hd * 2)?;
        let router_bf16 = drv.alloc(max_t * n_experts * 2)?;
        let router_f32 = drv.alloc(max_t * n_experts * 4)?;
        let topk_ids = drv.alloc(max_t * topk * 4)?;
        let topk_w = drv.alloc(max_t * topk * 4)?;
        let moe_inter = drv.alloc(max_t * topk * inter * 2)?;
        let sh_g = drv.alloc(max_t * inter * 2)?;
        let sh_u = drv.alloc(max_t * inter * 2)?;
        let sh_o = drv.alloc(max_t * h * 2)?;
        let sh_gate_logit = drv.alloc(max_t * 2)?;
        let logits_bf16 = drv.alloc(max_df_m * vocab * 2)?;
        let logits_f32 = drv.alloc(max_df_m * vocab * 4)?;
        let filter_out_dev = drv.alloc(std::mem::size_of::<AikoSampleFilterOut>())?;
        let filter_ws_max = drv.alloc(1024 * 4)?;
        let filter_ws_idx = drv.alloc(1024 * 4)?;
        let sample_topk_ids = drv.alloc(32 * 4)?;
        let sample_topk_vals = drv.alloc(32 * 4)?;
        let sample_part_ids = drv.alloc(16 * 32 * 4)?;
        let sample_part_vals = drv.alloc(16 * 32 * 4)?;
        let ids_dev = drv.alloc(max_t * 4)?;
        let pos_dev = drv.alloc(max_t * 4)?;
        let slots_dev = drv.alloc(max_t * 4)?;
        let tok_seq_dev = drv.alloc(max_t * 4)?;
        let dst_slots_dev = drv.alloc(max_t * 4)?;
        let bt_dev = drv.alloc(Q4_MAX_BLOCKS_PER_SEQ * 4)?;
        Ok(Self {
            drv,
            k,
            q4k,
            stream,
            w,
            dflash,
            gdn_conv,
            gdn_ssm,
            qsa_k_cache,
            qsa_v_cache,
            ple_history,
            ple_hist_bak,
            state_slots,
            num_kv_blocks,
            total_kv_slots,
            max_seq_len: effective_max_seq_len,
            max_t,
            lt_ws,
            r_buf,
            r_norm,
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
            gdn_qkv,
            gdn_z,
            gdn_a,
            gdn_b,
            gdn_qkv_silu_f32,
            gdn_g_tmp,
            gdn_beta_tmp,
            gdn_ssm_out_f32,
            gdn_out_bf16,
            qsa_qg,
            qsa_q,
            qsa_gate,
            qsa_k,
            qsa_v,
            qsa_attn_out,
            router_bf16,
            router_f32,
            topk_ids,
            topk_w,
            moe_inter,
            sh_g,
            sh_u,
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
            dst_slots_dev,
            bt_dev,
            pin_ple,
            pin_filter,
            gdn_repeat_interleave,
        })
    }

    fn hc_pre_read_ptrs(
        &self,
        hc_norm_ptr: u64,
        down_ptr: u64,
        up_ptr: u64,
        inject_ptr: u64,
        m: i32,
        with_inject: bool,
    ) -> Result<(), String> {
        let tc = &self.w.cfg.text_config;
        let h = tc.hidden_size as i32;
        let hc = tc.hc_count as i32;
        let hc_lr = tc.hc_lowrank as i32;
        let h_d = h * hc;
        let eps = tc.rms_norm_eps;
        let ws = self.lt_ws.ptr;
        let wsz = self.lt_ws.bytes as u64;

        self.k.check("q4_hc_norm", unsafe {
            (self.q4k.mhc_rms_norm)(self.r_norm.ptr, self.r_buf.ptr, hc_norm_ptr, m, h_d, eps, self.stream)
        })?;
        self.k.check("q4_hc_down", unsafe {
            (self.k.gemm_bf16_ws)(self.hc_lo.ptr, self.r_norm.ptr, down_ptr, m, hc_lr, h_d, 0, ws, wsz, self.stream)
        })?;
        self.k.check("q4_hc_silu", unsafe {
            (self.q4k.mhc_down_silu)(self.hc_lo.ptr, (m as i64) * (hc_lr as i64), hc, self.stream)
        })?;
        self.k.check("q4_hc_up", unsafe {
            (self.k.gemm_bf16_ws)(self.hc_gate.ptr, self.hc_lo.ptr, up_ptr, m, h_d, hc_lr, 0, ws, wsz, self.stream)
        })?;
        self.k.check("q4_hc_pre_gated", unsafe {
            (self.q4k.mhc_pre_gated)(self.mixed.ptr, self.r_norm.ptr, self.hc_gate.ptr, m, h, hc, self.stream)
        })?;
        if with_inject {
            self.k.check("q4_hc_inject_proj", unsafe {
                (self.k.gemm_bf16_ws)(self.hc_inject.ptr, self.r_norm.ptr, inject_ptr, m, hc, h_d, 0, ws, wsz, self.stream)
            })?;
        }
        Ok(())
    }

    #[inline]
    fn hc_pre_read(&self, hc_w: &Qwen4HcWeights, m: i32, with_inject: bool) -> Result<(), String> {
        self.hc_pre_read_ptrs(
            hc_w.hc_norm.ptr,
            hc_w.down.ptr,
            hc_w.up.ptr,
            hc_w.inject.ptr,
            m,
            with_inject,
        )
    }

    /// Execute one forward chunk `[T]` for sequence 0 (prefill, decode, or spec verify).
    /// Returns logits pointer in `self.logits_f32` (`lm_head_all_rows` ? `[T, V]` : `[1, V]`).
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
        let tc = &self.w.cfg.text_config;
        let h = tc.hidden_size as i32;
        let hc = tc.hc_count as i32;
        let h_d = h * hc;
        let eps = tc.rms_norm_eps;
        let ws = self.lt_ws.ptr;
        let wsz = self.lt_ws.bytes as u64;
        let m_i = m as i32;

        // Upload metadata.
        let ids_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let tok_seq = vec![0i32; m];
        let as_b = |s: &[i32]| unsafe {
            std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s))
        };
        self.drv.htod(self.ids_dev.ptr, as_b(&ids_i32), self.stream)?;
        self.drv.htod(self.pos_dev.ptr, as_b(positions), self.stream)?;
        self.drv.htod(self.slots_dev.ptr, as_b(slots), self.stream)?;
        self.drv.htod(self.tok_seq_dev.ptr, as_b(&tok_seq), self.stream)?;
        self.drv.htod(self.dst_slots_dev.ptr, as_b(dst_slots), self.stream)?;
        self.drv.htod(self.bt_dev.ptr, as_b(block_table), self.stream)?;

        // Embed -> broadcast 4-stream residual R.
        // PLE n-gram rows are gathered on CPU right before Layer 1 so Optane/RAM lookup
        // overlaps cleanly with asynchronous Layer 0 GPU compute!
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
        })?;

        let mut gdn_idx = 0usize;
        let mut qsa_idx = 0usize;
        let n_rot = tc.rope_dim() as i32;
        let theta = tc.rope_theta();
        let n_q = tc.num_attention_heads as i32;
        let n_kv = tc.num_key_value_heads as i32;
        let hd = tc.head_dim as i32;
        let inter = tc.moe_intermediate_size as i32;
        let n_exp = tc.num_experts as i32;
        let topk = tc.num_experts_per_tok as i32;
        let hist_stride = (h_d as u64) * 9 * 4;
        let ple_slot = (if has_init && prev_slot >= 0 { prev_slot } else { dst_slots[0] }) as u64;

        for (l, layer) in self.w.layers.iter().enumerate() {
            // Layer 1 PLE block (in-place residual add into R before attn_hc!).
            if let Some(ref pw) = layer.ple {
                if let Some(ref ple) = self.w.ple_table {
                    let mut row_ids = Vec::with_capacity(m * PLE_N_HEADS);
                    ple.consts.compute_rows(tokens, prev_tokens, &mut row_ids);
                    let need = m * PLE_EMBED_DIM * 2;
                    debug_assert_eq!(row_ids.len() * PLE_ROW_BYTES, need);
                    ple.gather_rows(&row_ids, &mut self.pin_ple.as_mut_slice()[..need])?;
                    self.drv.htod(
                        self.ple_emb_dev.ptr,
                        &self.pin_ple.as_slice()[..need],
                        self.stream,
                    )?;
                }
                self.k.check("q4_ple_key", unsafe {
                    (self.k.gemm_bf16_ws)(self.ple_key.ptr, self.ple_emb_dev.ptr, pw.key_proj.ptr, m_i, h_d, h, 0, ws, wsz, self.stream)
                })?;
                self.k.check("q4_ple_val", unsafe {
                    (self.k.gemm_bf16_ws)(self.ple_val.ptr, self.ple_emb_dev.ptr, pw.value_proj.ptr, m_i, h, h, 0, ws, wsz, self.stream)
                })?;
                self.k.check("q4_ple_postops", unsafe {
                    (self.q4k.ple_postops)(
                        self.r_buf.ptr,
                        self.ple_history.ptr + ple_slot * hist_stride,
                        self.ple_gate_tmp.ptr,
                        self.ple_norm_gated.ptr,
                        self.ple_key.ptr,
                        self.ple_val.ptr,
                        self.r_buf.ptr,
                        pw.norm_key.ptr,
                        pw.norm_query.ptr,
                        pw.norm_conv.ptr,
                        pw.conv1d.ptr,
                        m_i,
                        h,
                        hc,
                        eps,
                        self.stream,
                    )
                })?;
            }

            // Attention mHC pre-read.
            self.hc_pre_read(&layer.attn_hc, m_i, true)?;

            // DFlash-2 tap hook: basalt-ref captures `mixed` entering layer `target_id + 1`.
            if capture_dflash_taps && l > 0 {
                if let Some(ref df) = self.dflash {
                    if let Some(tap_idx) = df.should_tap_layer(l - 1) {
                        df.capture_tap_row(&self.k, self.mixed.ptr, m_i, h, tap_idx as i32, self.stream)?;
                    }
                }
            }

            // Mixer: GDN or QSA.
            match &layer.mixer {
                Qwen4MixerWeights::Gdn(gw) => {
                    let gdn_qkv_dim = tc.gdn_qkv_dim() as i32;
                    let gdn_v_dim = tc.gdn_value_dim() as i32;
                    let h_k = tc.linear_num_key_heads as i32;
                    let h_v = tc.linear_num_value_heads as i32;
                    self.k.check("q4_gdn_qkv", unsafe {
                        (self.k.gemm_bf16_ws)(self.gdn_qkv.ptr, self.mixed.ptr, gw.in_proj_qkv.ptr, m_i, gdn_qkv_dim, h, 0, ws, wsz, self.stream)
                    })?;
                    self.k.check("q4_gdn_z", unsafe {
                        (self.k.gemm_bf16_ws)(self.gdn_z.ptr, self.mixed.ptr, gw.in_proj_z.ptr, m_i, gdn_v_dim, h, 0, ws, wsz, self.stream)
                    })?;
                    self.k.check("q4_gdn_a", unsafe {
                        (self.k.gemm_bf16_ws)(self.gdn_a.ptr, self.mixed.ptr, gw.in_proj_a.ptr, m_i, h_v, h, 0, ws, wsz, self.stream)
                    })?;
                    self.k.check("q4_gdn_b", unsafe {
                        (self.k.gemm_bf16_ws)(self.gdn_b.ptr, self.mixed.ptr, gw.in_proj_b.ptr, m_i, h_v, h, 0, ws, wsz, self.stream)
                    })?;
                    self.k.check("q4_gdn_seq", unsafe {
                        (self.q4k.gdn_forward_seq)(
                            self.gdn_out_bf16.ptr,
                            self.gdn_conv[gdn_idx].ptr,
                            self.gdn_ssm[gdn_idx].ptr,
                            self.gdn_qkv_silu_f32.ptr,
                            self.gdn_g_tmp.ptr,
                            self.gdn_beta_tmp.ptr,
                            self.gdn_ssm_out_f32.ptr,
                            self.gdn_qkv.ptr,
                            self.gdn_z.ptr,
                            self.gdn_a.ptr,
                            self.gdn_b.ptr,
                            gw.conv1d.ptr,
                            gw.dt_bias.ptr,
                            gw.a_log.ptr,
                            gw.norm.ptr,
                            prev_slot,
                            self.dst_slots_dev.ptr,
                            m_i,
                            h_k,
                            h_v,
                            i32::from(has_init),
                            i32::from(slot_per_tok),
                            self.gdn_repeat_interleave,
                            eps,
                            self.stream,
                        )
                    })?;
                    self.k.check("q4_gdn_out", unsafe {
                        (self.k.gemm_bf16_ws)(self.block_out.ptr, self.gdn_out_bf16.ptr, gw.out_proj.ptr, m_i, h, gdn_v_dim, 0, ws, wsz, self.stream)
                    })?;
                    gdn_idx += 1;
                }
                Qwen4MixerWeights::Qsa(qw) => {
                    let q_dim = n_q * hd;
                    let kv_dim = n_kv * hd;
                    self.k.check("q4_qsa_qg", unsafe {
                        (self.k.gemm_bf16_ws)(self.qsa_qg.ptr, self.mixed.ptr, qw.q_proj.ptr, m_i, 2 * q_dim, h, 0, ws, wsz, self.stream)
                    })?;
                    self.k.check("q4_qsa_split_q", unsafe {
                        (self.q4k.qsa_split_q_gate_norm_rope)(
                            self.qsa_q.ptr,
                            self.qsa_gate.ptr,
                            self.qsa_qg.ptr,
                            qw.q_norm.ptr,
                            self.pos_dev.ptr,
                            m_i,
                            n_q,
                            hd,
                            n_rot,
                            theta,
                            eps,
                            self.stream,
                        )
                    })?;
                    self.k.check("q4_qsa_k", unsafe {
                        (self.k.gemm_bf16_ws)(self.qsa_k.ptr, self.mixed.ptr, qw.k_proj.ptr, m_i, kv_dim, h, 0, ws, wsz, self.stream)
                    })?;
                    self.k.check("q4_qsa_v", unsafe {
                        (self.k.gemm_bf16_ws)(self.qsa_v.ptr, self.mixed.ptr, qw.v_proj.ptr, m_i, kv_dim, h, 0, ws, wsz, self.stream)
                    })?;
                    self.k.check("q4_qsa_store_kv", unsafe {
                        (self.q4k.qsa_store_kv)(
                            self.qsa_k_cache[qsa_idx].ptr,
                            self.qsa_v_cache[qsa_idx].ptr,
                            self.qsa_k.ptr,
                            self.qsa_v.ptr,
                            qw.k_norm.ptr,
                            self.pos_dev.ptr,
                            self.slots_dev.ptr,
                            m_i,
                            n_kv,
                            n_rot,
                            theta,
                            eps,
                            self.stream,
                        )
                    })?;
                    self.k.check("q4_qsa_attn", unsafe {
                        (self.q4k.qsa_attn)(
                            self.qsa_attn_out.ptr,
                            self.qsa_q.ptr,
                            self.qsa_k_cache[qsa_idx].ptr,
                            self.qsa_v_cache[qsa_idx].ptr,
                            self.pos_dev.ptr,
                            self.tok_seq_dev.ptr,
                            self.bt_dev.ptr,
                            Q4_MAX_BLOCKS_PER_SEQ as i32,
                            m_i,
                            n_q,
                            n_kv,
                            1.0 / (hd as f32).sqrt(),
                            self.stream,
                        )
                    })?;
                    self.k.check("q4_qsa_sig_gate", unsafe {
                        (self.q4k.sigmoid_mul)(
                            self.qsa_attn_out.ptr,
                            self.qsa_attn_out.ptr,
                            self.qsa_gate.ptr,
                            (m as i64) * (q_dim as i64),
                            self.stream,
                        )
                    })?;
                    self.k.check("q4_qsa_o", unsafe {
                        (self.k.gemm_bf16_ws)(self.block_out.ptr, self.qsa_attn_out.ptr, qw.o_proj.ptr, m_i, h, q_dim, 0, ws, wsz, self.stream)
                    })?;
                    qsa_idx += 1;
                }
            }

            // Attention mHC post-inject.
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

            // MLP mHC pre-read.
            self.hc_pre_read(&layer.mlp_hc, m_i, true)?;

            // Router softmax + top-8.
            let mw = &layer.moe;
            self.k.check("q4_router", unsafe {
                (self.k.gemm_bf16_ws)(self.router_bf16.ptr, self.mixed.ptr, mw.router_gate.ptr, m_i, n_exp, h, 0, ws, wsz, self.stream)
            })?;
            self.k.check("q4_router_f32", unsafe {
                (self.k.bf16_to_f32)(self.router_f32.ptr, self.router_bf16.ptr, (m as i64) * (n_exp as i64), self.stream)
            })?;
            self.k.check("q4_router_topk8", unsafe {
                (self.q4k.router_topk8)(self.topk_ids.ptr, self.topk_w.ptr, self.router_f32.ptr, m_i, n_exp, topk, self.stream)
            })?;

            // Routed NVFP4 MoE + gated BF16 shared expert.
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
            })?;
            self.k.check("q4_sh_gate", unsafe {
                (self.k.gemm_bf16_ws)(self.sh_g.ptr, self.mixed.ptr, mw.shared_gate.ptr, m_i, inter, h, 0, ws, wsz, self.stream)
            })?;
            self.k.check("q4_sh_up", unsafe {
                (self.k.gemm_bf16_ws)(self.sh_u.ptr, self.mixed.ptr, mw.shared_up.ptr, m_i, inter, h, 0, ws, wsz, self.stream)
            })?;
            self.k.check("q4_sh_silu_mul", unsafe {
                (self.k.pixtral_silu_mul_bf16)(self.sh_g.ptr, self.sh_g.ptr, self.sh_u.ptr, (m as i64) * (inter as i64), self.stream)
            })?;
            self.k.check("q4_sh_down", unsafe {
                (self.k.gemm_bf16_ws)(self.sh_o.ptr, self.sh_g.ptr, mw.shared_down.ptr, m_i, h, inter, 0, ws, wsz, self.stream)
            })?;
            self.k.check("q4_sh_gate_logit", unsafe {
                (self.k.gemm_bf16_ws)(self.sh_gate_logit.ptr, self.mixed.ptr, mw.shared_gate_logit.ptr, m_i, 1, h, 0, ws, wsz, self.stream)
            })?;
            self.k.check("q4_add_shared", unsafe {
                (self.q4k.add_gated_shared)(self.block_out.ptr, self.sh_o.ptr, self.sh_gate_logit.ptr, m_i, h, self.stream)
            })?;

            // MLP mHC post-inject.
            self.k.check("q4_mlp_inject", unsafe {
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
        }

        // Final readout mixer (NO model.norm!).
        self.hc_pre_read_ptrs(
            self.w.final_hc_norm.ptr,
            self.w.final_hc_down.ptr,
            self.w.final_hc_up.ptr,
            self.w.final_hc_norm.ptr,
            m_i,
            false,
        )?;

        // LM head (last row or all rows).
        let vocab = tc.vocab_size as i32;
        if lm_head_all_rows {
            self.k.check("q4_lm_head_all", unsafe {
                (self.k.gemm_bf16_ws)(self.logits_bf16.ptr, self.mixed.ptr, self.w.lm_head.ptr, m_i, vocab, h, 0, ws, wsz, self.stream)
            })?;
            self.k.check("q4_logits_f32_all", unsafe {
                (self.k.bf16_to_f32)(self.logits_f32.ptr, self.logits_bf16.ptr, (m as i64) * (vocab as i64), self.stream)
            })?;
        } else {
            let last_h = self.mixed.ptr + ((m - 1) as u64) * (h as u64) * 2;
            self.k.check("q4_lm_head_last", unsafe {
                (self.k.gemm_bf16_ws)(self.logits_bf16.ptr, last_h, self.w.lm_head.ptr, 1, vocab, h, 0, ws, wsz, self.stream)
            })?;
            self.k.check("q4_logits_f32_last", unsafe {
                (self.k.bf16_to_f32)(self.logits_f32.ptr, self.logits_bf16.ptr, vocab as i64, self.stream)
            })?;
        }
        Ok(())
    }

    pub fn read_last_logits_f32(&mut self, out: &mut [f32]) -> Result<(), String> {
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(out))
        };
        self.drv.dtoh(bytes, self.logits_f32.ptr, self.stream)?;
        self.drv.sync_stream(self.stream)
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
        self.drv.sync_stream(self.stream)?;
        let out = unsafe { std::ptr::read_unaligned(self.pin_filter.as_slice().as_ptr().cast::<AikoSampleFilterOut>()) };
        let _ = Q4_SPIN_LIMIT_US;
        Ok(out)
    }

    /// Exact single-token sampler supporting `temp + min_p + top_k + top_p` on Qwen4 logits.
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
                let mut probs = vec![0.0_f32; n];
                let mut sum_w = 0.0_f32;
                let zmax = filt.max_logit;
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
        // Fast exact GPU Top-K path for top_k <= 32 (e.g. Qwen4 default top_k=20, top_p=0.95):
        // copies <= 256 B D2H instead of 993 KB full-vocab logits!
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
                let mut id_b = vec![0u8; top_k * 4];
                let mut vl_b = vec![0u8; top_k * 4];
                self.drv.dtoh(&mut id_b, self.sample_topk_ids.ptr, self.stream)?;
                self.drv.dtoh(&mut vl_b, self.sample_topk_vals.ptr, self.stream)?;
                self.drv.sync_stream(self.stream)?;
                let mut ids = Vec::with_capacity(top_k);
                let mut vals = Vec::with_capacity(top_k);
                for i in 0..top_k {
                    ids.push(i32::from_le_bytes(id_b[i * 4..i * 4 + 4].try_into().unwrap()).max(0) as u32);
                    vals.push(f32::from_le_bytes(vl_b[i * 4..i * 4 + 4].try_into().unwrap()));
                }
                let zmax = vals[0];
                let cutoff = if min_p > 0.0 { zmax + min_p.ln() } else { f32::NEG_INFINITY };
                let mut probs: Vec<(u32, f32)> = Vec::with_capacity(top_k);
                let mut sum_w = 0.0_f32;
                for (&id, &z) in ids.iter().zip(vals.iter()) {
                    if z >= cutoff {
                        let w = ((z - zmax) * inv_t).exp();
                        probs.push((id, w));
                        sum_w += w;
                    }
                }
                if probs.is_empty() {
                    return Ok(ids[0]);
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
                        return Ok(id);
                    }
                }
                return Ok(probs[0].0);
            }
        }
        // Fallback exact top-K -> min_p -> top_p nucleus sampling using CPU sort.
        let mut logits = vec![0.0_f32; vocab];
        self.read_last_logits_f32(&mut logits)?;
        let k_eff = if top_k > 0 { top_k.min(vocab) } else { 128.min(vocab) };
        let mut idxs: Vec<usize> = (0..vocab).collect();
        idxs.select_nth_unstable_by(k_eff.saturating_sub(1), |&a, &b| {
            logits[b].total_cmp(&logits[a])
        });
        idxs.truncate(k_eff);
        idxs.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        let zmax = logits[idxs[0]];
        let cutoff = if min_p > 0.0 { zmax + min_p.ln() } else { f32::NEG_INFINITY };
        let mut probs: Vec<(u32, f32)> = Vec::with_capacity(k_eff);
        let mut sum_w = 0.0_f32;
        for &id in &idxs {
            let z = logits[id];
            if z >= cutoff {
                let w = ((z - zmax) * inv_t).exp();
                probs.push((id as u32, w));
                sum_w += w;
            }
        }
        if probs.is_empty() {
            return Ok(idxs[0] as u32);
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
                return Ok(id);
            }
        }
        Ok(probs[0].0)
    }

    /// Chunked prefill for Qwen4 (`slot_idx` owns its GDN/PLE state; `block_table` holds paged QSA KV).
    pub fn forward_prefill_paged(
        &mut self,
        tokens: &[u32],
        block_table: &[i32],
        state_slot: i32,
        capture_dflash_taps: bool,
    ) -> Result<(), String> {
        let m = tokens.len();
        if m == 0 || m > self.max_seq_len {
            return Err(format!(
                "Qwen4 prefill len {m} out of range (max_seq_len={})",
                self.max_seq_len
            ));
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
        // Zero PLE history for fresh sequence before chunk 0.
        let h_d = self.w.cfg.text_config.hidden_size * self.w.cfg.text_config.hc_count;
        let hist_bytes = h_d * 9 * 4;
        self.drv.memset_zero(
            self.ple_history.ptr + (state_slot as u64) * (hist_bytes as u64),
            hist_bytes,
            self.stream,
        )?;
        let chunk_cap = self.max_t;
        let mut off = 0usize;
        while off < m {
            let c_len = (m - off).min(chunk_cap);
            let is_last = off + c_len == m;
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
                if let Some(ref df) = self.dflash {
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
            if is_last {
                break;
            }
            off += c_len;
        }
        Ok(())
    }

    /// Run one BS=1 Qwen4 DFlash-2 draft + target verify step (`block_size=8, K=7`)
    /// with exact per-token GDN rollback and bit-exact 9-token PLE history rollback.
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

        // 1. Draft K tokens with DFlash-2 (CUDA-graph cached!).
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
                self.lt_ws.ptr,
                self.lt_ws.bytes as u64,
                self.bt_dev.ptr,
                Q4_MAX_BLOCKS_PER_SEQ as i32,
                target_pos,
                self.stream,
            )?;
            // Read K drafted token IDs (~28 B) so CPU can compute exact PLE 3-gram hashes!
            let mut db = vec![0u8; k_steps * 4];
            self.drv.dtoh(&mut db, df.draft_tokens_dev.ptr, self.stream)?;
            self.drv.sync_stream(self.stream)?;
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

        // 2. Snapshot PLE history row for exact rollback if n_acc + 1 < m.
        let h_d = self.w.cfg.text_config.hidden_size * self.w.cfg.text_config.hc_count;
        let hist_bytes = h_d * 9 * 4;
        let ple_slot = (if target_pos > 0 && prev_commit_slot >= 0 {
            prev_commit_slot
        } else {
            dst_slots[0]
        }) as u64;
        let ple_row_ptr = self.ple_history.ptr + ple_slot * (hist_bytes as u64);
        self.drv.dtod(self.ple_hist_bak.ptr, ple_row_ptr, hist_bytes, self.stream)?;

        // 3. Target verify forward over [anchor, draft_0..draft_{K-1}] capturing taps & all logits.
        let t_slots: Vec<i32> = (0..m)
            .map(|i| {
                let p = target_pos + i;
                (block_table[p / Q4_KV_BLOCK_SIZE] << 6) | ((p & 63) as i32)
            })
            .collect();
        self.dflash = Some(df);
        let ver_res = self.forward_chunk(
            &cand_toks,
            &q_pos,
            &t_slots,
            block_table,
            prev_tokens,
            prev_commit_slot,
            &dst_slots[..m],
            target_pos > 0,
            true,
            true,
            true,
        );
        ver_res?;

        // 4. Exact lossless rejection sampling (supports temp + min_p + top_k + top_p!).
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

        // 5. Commit accepted+bonus taps `0..=n_acc` into DFlash-2 KV caches.
        df_ref.ingest_context(
            &self.k,
            self.lt_ws.ptr,
            self.lt_ws.bytes as u64,
            n_acc + 1,
            self.pos_dev.ptr,
            self.pos_dev.ptr,
            self.stream,
        )?;

        // 6. Exact PLE history rollback for accepted count `t_acc = n_acc + 1`.
        let t_acc = n_acc + 1;
        let dst_hist_ptr = self.ple_history.ptr + (dst_slots[n_acc] as u64) * (hist_bytes as u64);
        if t_acc == m {
            if dst_hist_ptr != ple_row_ptr {
                self.drv.dtod(dst_hist_ptr, ple_row_ptr, hist_bytes, self.stream)?;
            }
        } else {
            // Recompute exact 9-token shifted ring from backup + `ple_norm_gated[0..t_acc]`.
            let mut bak_b = vec![0u8; hist_bytes];
            let ng_bytes = t_acc * h_d * 4;
            let mut ng_b = vec![0u8; ng_bytes];
            self.drv.dtoh(&mut bak_b, self.ple_hist_bak.ptr, self.stream)?;
            self.drv.dtoh(&mut ng_b, self.ple_norm_gated.ptr, self.stream)?;
            self.drv.sync_stream(self.stream)?;
            let bak: &[f32] = unsafe { std::slice::from_raw_parts(bak_b.as_ptr().cast(), h_d * 9) };
            let ng: &[f32] = unsafe { std::slice::from_raw_parts(ng_b.as_ptr().cast(), t_acc * h_d) };
            let mut out_h = vec![0.0_f32; h_d * 9];
            for c in 0..h_d {
                for r in 0..9 {
                    let p = (t_acc as isize) - 9 + (r as isize);
                    out_h[c * 9 + r] = if p >= 0 {
                        ng[(p as usize) * h_d + c]
                    } else {
                        bak[c * 9 + (t_acc + r)]
                    };
                }
            }
            let out_b: &[u8] = unsafe {
                std::slice::from_raw_parts(out_h.as_ptr().cast(), hist_bytes)
            };
            self.drv.htod(dst_hist_ptr, out_b, self.stream)?;
        }
        Ok(n_acc)
    }

    pub fn ple_cache_hit_rate(&self) -> Option<f64> {
        self.w.ple_table.as_ref().and_then(|t| t.cache_hit_rate())
    }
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
