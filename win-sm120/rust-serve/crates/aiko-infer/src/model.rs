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

use crate::config::{FfnKind, MixerKind};
use crate::kernels_ffi::{
    AikoKernels, AikoSampleFilterOut, CuEvent, CuStream, CudaDriver, CudaGraphExec, GpuBuf,
    PinnedBuf,
};
use crate::loader::{LoadedWeights, MxFp8Linear};
use std::sync::Arc;

const SAMPLE_FILTER_BYTES: usize = std::mem::size_of::<AikoSampleFilterOut>();
const SPIN_LIMIT_US: u32 = 20_000;

pub struct KvStatePool {
    /// Per-DSA-layer FP8 528B KV rows `[max_seq_len, 528]`.
    pub dsa_kv: Vec<GpuBuf>,
    /// Per-GDP-layer conv1d state `[max_seqs, qkv_dim, 3]` BF16.
    pub gdp_conv: Vec<GpuBuf>,
    /// Per-GDP-layer recurrent state `[max_seqs, HV, V, 128]` F32.
    pub gdp_ssm: Vec<GpuBuf>,
    pub max_seq_len: usize,
    pub max_seqs: usize,
}

pub struct ModelScratch {
    pub ids_i32: GpuBuf,
    pub pos_i32: GpuBuf,
    pub qsl_i32: GpuBuf,
    pub state_idx_i32: GpuBuf,
    pub has_init_u8: GpuBuf,
    pub streams: GpuBuf,
    pub new_streams: GpuBuf,
    pub norm_x: GpuBuf,
    pub sc_x: GpuBuf,
    pub qkv: GpuBuf,
    pub gate_buf: GpuBuf,
    pub decay_buf: GpuBuf,
    pub beta_buf: GpuBuf,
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
    pub ffn_act: GpuBuf,
    pub router_logits: GpuBuf,
    pub topk_w: GpuBuf,
    pub topk_ids: GpuBuf,
    pub latent_in: GpuBuf,
    pub moe_inter: GpuBuf,
    pub latent_out: GpuBuf,
    pub routed_out: GpuBuf,
    pub shared_out: GpuBuf,
    pub mqa_q: GpuBuf,
    pub mqa_k: GpuBuf,
    pub mqa_v: GpuBuf,
    pub mqa_lse: GpuBuf,
    pub mqa_pout: GpuBuf,
    pub mqa_plse: GpuBuf,
    pub act_fp8: GpuBuf,
    pub act_sf: GpuBuf,
    pub lt_ws: GpuBuf,
    pub lm_logits_f32: GpuBuf,
    pub filter_out_dev: GpuBuf,
    pub filter_ws_max: GpuBuf,
    pub filter_ws_idx: GpuBuf,
    pub max_t: usize,
}

pub struct DecodeGraphCache {
    pub exec: CudaGraphExec,
    pub inv_temp_bits: u32,
    pub cutoff_bits: u32,
}

pub struct NemoChonkModel {
    pub drv: Arc<CudaDriver>,
    pub k: Arc<AikoKernels>,
    pub stream: CuStream,
    pub w: LoadedWeights,
    pub kv: KvStatePool,
    pub sc: ModelScratch,
    pub done_ev: CuEvent,
    pub pin_in: PinnedBuf, // [id: i32, pos: i32, qsl0: i32, qsl1: i32, sidx: i32, has_init: u8]
    pub pin_filter: PinnedBuf, // AikoSampleFilterOut (2,064 B)
    pub decode_graph: Option<DecodeGraphCache>,
    pub graph_disabled: bool,
}

impl NemoChonkModel {
    pub fn new(
        drv: Arc<CudaDriver>,
        k: Arc<AikoKernels>,
        stream: CuStream,
        w: LoadedWeights,
        max_seq_len: usize,
        max_t: usize,
    ) -> Result<Self, String> {
        let h = w.cfg.dim;
        let ns = w.cfg.residual.wide_residual.num_residuals;
        let qkv_dim = w.cfg.gdp_qkv_dim();
        let nh = w.cfg.gdp.n_v_heads;
        let hh = w.cfg.gdp.num_householder;
        let v_dim = w.cfg.gdp.v_head_dim;
        let max_seqs = 1usize;

        // Enable Blackwell L2 persistence cache window (capped automatically by device limit).
        unsafe {
            let _ = (k.l2_persist_set_limit)(0, 64 * 1024 * 1024);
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

        let mut dsa_kv = Vec::with_capacity(n_dsa);
        for _ in 0..n_dsa {
            let b = drv.alloc(max_seq_len * 528)?;
            drv.memset_zero(b.ptr, b.bytes, stream)?;
            dsa_kv.push(b);
        }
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

        let sc = ModelScratch {
            ids_i32: drv.alloc(max_t * 4)?,
            pos_i32: drv.alloc(max_t * 4)?,
            qsl_i32: drv.alloc(8)?,
            state_idx_i32: drv.alloc(4)?,
            has_init_u8: drv.alloc(4)?,
            streams: drv.alloc(max_t * h * ns * 2)?,
            new_streams: drv.alloc(max_t * h * ns * 2)?,
            norm_x: drv.alloc(max_t * h * 2)?,
            sc_x: drv.alloc(max_t * h * 2)?,
            qkv: drv.alloc(max_t * qkv_dim * 2)?,
            gate_buf: drv.alloc(max_t * nh * v_dim * 2)?,
            decay_buf: drv.alloc(max_t * nh * 2)?,
            beta_buf: drv.alloc(max_t * nh * hh * 2)?,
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
            ffn_act: drv.alloc(max_t * w.cfg.hidden_dim * 2)?,
            router_logits: drv.alloc(max_t * w.cfg.moe.num_experts * 4)?,
            topk_w: drv.alloc(max_t * w.cfg.moe.num_experts_per_tok * 4)?,
            topk_ids: drv.alloc(max_t * w.cfg.moe.num_experts_per_tok * 4)?,
            latent_in: drv.alloc(max_t * w.cfg.moe.expert_latent_dim * 2)?,
            moe_inter: drv
                .alloc(max_t * w.cfg.moe.num_experts_per_tok * w.cfg.moe.expert_hidden_dim * 2)?,
            latent_out: drv.alloc(max_t * w.cfg.moe.expert_latent_dim * 2)?,
            routed_out: drv.alloc(max_t * h * 2)?,
            shared_out: drv.alloc(max_t * h * 2)?,
            mqa_q: drv.alloc(max_t * w.cfg.n_heads * w.cfg.head_dim * 2)?,
            mqa_k: drv.alloc(max_t * w.cfg.head_dim * 2)?,
            mqa_v: drv.alloc(max_t * w.cfg.head_dim * 2)?,
            mqa_lse: drv.alloc(max_t * w.cfg.n_heads * 4)?,
            mqa_pout: drv.alloc(max_t * w.cfg.n_heads * 256 * 4)?,
            mqa_plse: drv.alloc(max_t * w.cfg.n_heads * 4)?,
            act_fp8: drv.alloc(max_t * w.cfg.hidden_dim)?,
            act_sf: drv.alloc(m_pad * max_k_tiles)?,
            lt_ws: drv.alloc(32 * 1024 * 1024)?,
            lm_logits_f32: drv.alloc(w.cfg.vocab_size * 4)?,
            filter_out_dev: drv.alloc(SAMPLE_FILTER_BYTES)?,
            filter_ws_max: drv.alloc(256 * 4)?,
            filter_ws_idx: drv.alloc(256 * 4)?,
            max_t,
        };
        let done_ev = drv.create_event()?;
        let pin_in = drv.alloc_pinned(64)?;
        let pin_filter = drv.alloc_pinned(SAMPLE_FILTER_BYTES)?;
        drv.sync_stream(stream)?;
        Ok(Self {
            drv,
            k,
            stream,
            w,
            kv: KvStatePool {
                dsa_kv,
                gdp_conv,
                gdp_ssm,
                max_seq_len,
                max_seqs,
            },
            sc,
            done_ev,
            pin_in,
            pin_filter,
            decode_graph: None,
            graph_disabled: false,
        })
    }

    pub fn reset_sequence_state(&self) -> Result<(), String> {
        for c in &self.kv.gdp_conv {
            self.drv.memset_zero(c.ptr, c.bytes, self.stream)?;
        }
        for s in &self.kv.gdp_ssm {
            self.drv.memset_zero(s.ptr, s.bytes, self.stream)?;
        }
        self.drv.sync_stream(self.stream)
    }

    fn linear_mxfp8(
        &self,
        out_ptr: u64,
        x_ptr: u64,
        lin: &MxFp8Linear,
        m: i32,
    ) -> Result<(), String> {
        if m <= 4 {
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
        self.drv
            .memset_zero(self.sc.act_sf.ptr, self.sc.act_sf.bytes, self.stream)?;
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
        if m == 1 {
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
                        self.stream,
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
                    self.stream,
                )
            });
        }
        self.k.check("gemm_bf16", unsafe {
            (self.k.gemm_bf16)(
                out_ptr,
                x_ptr,
                w_ptr,
                m,
                n,
                kk,
                i32::from(out_fp32),
                self.stream,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn lm_head(&self, last_h_ptr: u64, vocab: i32, h: i32) -> Result<(), String> {
        if let Some(ref c12) = self.w.output_c12 {
            return self.k.check("lm_head_c12_gemv", unsafe {
                (self.k.bf16_c12_gemv)(
                    self.sc.lm_logits_f32.ptr,
                    last_h_ptr,
                    c12.ptr,
                    1,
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
                last_h_ptr,
                ow.ptr,
                1,
                vocab,
                h,
                1,
                0,
                self.stream,
            )
        })
    }

    /// Enqueue the full 44-block forward pass + LM head assuming device metadata
    /// (`ids_i32`, `pos_i32`, `qsl_i32`, `state_idx_i32`, `has_init_u8`) is already populated.
    /// Uses chained fused `wide_write_read_rms_norm` to halve wide-residual passes (177 -> 89).
    fn enqueue_forward_body(&self, m: usize, start_pos: usize) -> Result<(), String> {
        let m_i = m as i32;
        let h = self.w.cfg.dim as i32;
        let ns = self.w.cfg.residual.wide_residual.num_residuals as i32;
        let eps = self.w.cfg.norm_eps;
        let max_forget = self.w.cfg.residual.wide_residual.retention.max_forget;
        let clamp = self.w.cfg.squared_relu_tanh_clamp_scale;
        let blocks = &self.w.blocks;
        let n_blocks = blocks.len();

        self.k.check("embed_repeat_wide", unsafe {
            (self.k.embed_repeat_wide)(
                self.sc.streams.ptr,
                self.w.tok_embeddings.ptr,
                self.sc.ids_i32.ptr,
                m_i,
                h,
                ns,
                self.stream,
            )
        })?;

        let mut cur_streams = self.sc.streams.ptr;
        let mut alt_streams = self.sc.new_streams.ptr;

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

                        // Single fused QKV GEMM/GEMV! (eliminates 3*M separate launches)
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
                            self.sc.decay_buf.ptr,
                            self.sc.norm_x.ptr,
                            gw.w_decay.ptr,
                            None,
                            m_i,
                            nh,
                            h,
                            false,
                        )?;
                        self.linear_bf16_opt_c12(
                            self.sc.beta_buf.ptr,
                            self.sc.norm_x.ptr,
                            gw.w_beta.ptr,
                            None,
                            m_i,
                            nh * hh,
                            h,
                            false,
                        )?;

                        self.k.check("gdp_conv1d_qkv_prep", unsafe {
                            (self.k.gdp_conv1d_qkv_prep)(
                                self.sc.q_norm.ptr,
                                self.sc.k_exp.ptr,
                                self.sc.v_exp.ptr,
                                self.kv.gdp_conv[gi].ptr,
                                self.sc.qkv.ptr,
                                gw.conv_w.ptr,
                                self.sc.qsl_i32.ptr,
                                self.sc.state_idx_i32.ptr,
                                self.sc.has_init_u8.ptr,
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
                        self.k.check("gdp_conv1d_state_write", unsafe {
                            (self.k.gdp_conv1d_state_write)(
                                self.kv.gdp_conv[gi].ptr,
                                self.sc.qkv.ptr,
                                self.sc.qsl_i32.ptr,
                                self.sc.state_idx_i32.ptr,
                                self.sc.has_init_u8.ptr,
                                1,
                                qkv_d,
                                4,
                                -1,
                                self.stream,
                            )
                        })?;
                        if m == 1 {
                            self.k.check("gdp_decode", unsafe {
                                (self.k.gdp_decode)(
                                    self.sc.attn_out.ptr,
                                    self.sc.q_norm.ptr,
                                    self.sc.k_exp.ptr,
                                    self.sc.v_exp.ptr,
                                    self.sc.decay_buf.ptr,
                                    self.sc.beta_buf.ptr,
                                    gw.a_log_f32.ptr,
                                    gw.dt_bias_f32.ptr,
                                    self.kv.gdp_ssm[gi].ptr,
                                    self.sc.state_idx_i32.ptr,
                                    self.sc.qsl_i32.ptr,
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
                                    self.sc.decay_buf.ptr,
                                    self.sc.beta_buf.ptr,
                                    gw.a_log_f32.ptr,
                                    gw.dt_bias_f32.ptr,
                                    m_i,
                                    nh,
                                    hh,
                                    self.stream,
                                )
                            })?;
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
                                    self.sc.qsl_i32.ptr,
                                    self.sc.state_idx_i32.ptr,
                                    self.sc.has_init_u8.ptr,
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
                        self.linear_mxfp8(self.sc.mqa_q.ptr, self.sc.norm_x.ptr, &dw.wq, m_i)?;
                        self.linear_mxfp8(self.sc.mqa_k.ptr, self.sc.norm_x.ptr, &dw.wk, m_i)?;
                        self.linear_mxfp8(self.sc.mqa_v.ptr, self.sc.norm_x.ptr, &dw.wv, m_i)?;
                        self.k.check("kv_pack_fp8_ds_mla", unsafe {
                            (self.k.kv_pack_fp8_ds_mla)(
                                self.kv.dsa_kv[di].ptr,
                                self.sc.mqa_k.ptr,
                                self.sc.mqa_v.ptr,
                                self.sc.pos_i32.ptr,
                                m_i,
                                self.stream,
                            )
                        })?;
                        if m == 1 {
                            self.k.check("sparse_mqa_fp8_decode_devpos", unsafe {
                                (self.k.sparse_mqa_fp8_decode_causal_devpos)(
                                    self.sc.mqa_q.ptr,
                                    self.sc.mqa_q.ptr,
                                    self.kv.dsa_kv[di].ptr,
                                    self.sc.pos_i32.ptr,
                                    hq,
                                    sm_scale,
                                    self.stream,
                                )
                            })?;
                        } else {
                            let seq_kv = (start_pos + m) as i32;
                            self.k.check("sparse_mqa_fp8_prefill_causal", unsafe {
                                (self.k.sparse_mqa_fp8_prefill_causal)(
                                    self.sc.mqa_q.ptr,
                                    self.sc.mqa_q.ptr,
                                    self.kv.dsa_kv[di].ptr,
                                    self.sc.pos_i32.ptr,
                                    m_i,
                                    hq,
                                    seq_kv,
                                    sm_scale,
                                    self.stream,
                                )
                            })?;
                        }
                        self.linear_mxfp8(self.sc.proj_out.ptr, self.sc.mqa_q.ptr, &dw.wo, m_i)?;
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
                match blk.spec.ffn {
                    FfnKind::Dense => {
                        let df = blk.dense.as_ref().expect("dense ffn");
                        let hd = self.w.cfg.hidden_dim as i32;
                        self.linear_mxfp8(self.sc.ffn_h.ptr, self.sc.norm_x.ptr, &df.w1, m_i)?;
                        self.k.check("clamped_relu2", unsafe {
                            (self.k.clamped_relu2_bf16)(
                                self.sc.ffn_act.ptr,
                                self.sc.ffn_h.ptr,
                                (m as i64) * (hd as i64),
                                clamp,
                                self.stream,
                            )
                        })?;
                        self.linear_mxfp8(self.sc.proj_out.ptr, self.sc.ffn_act.ptr, &df.w2, m_i)?;
                    }
                    FfnKind::Moe => {
                        let mw = blk.moe.as_ref().expect("moe ffn");
                        let e_cnt = self.w.cfg.moe.num_experts as i32;
                        let topk = self.w.cfg.moe.num_experts_per_tok as i32;
                        let e_h = self.w.cfg.moe.expert_hidden_dim as i32;
                        let e_l = self.w.cfg.moe.expert_latent_dim as i32;
                        self.linear_bf16_opt_c12(
                            self.sc.router_logits.ptr,
                            self.sc.sc_x.ptr,
                            mw.gate_bf16.ptr,
                            None,
                            m_i,
                            e_cnt,
                            h,
                            true,
                        )?;
                        let bias_on_logits = i32::from(self.w.cfg.moe.router_bias_space == "logit");
                        self.k.check("sigmoid_bias_topk", unsafe {
                            (self.k.sigmoid_bias_topk)(
                                self.sc.topk_w.ptr,
                                self.sc.topk_ids.ptr,
                                self.sc.router_logits.ptr,
                                mw.router_biases_f32.ptr,
                                m_i,
                                e_cnt,
                                topk,
                                self.w.cfg.moe.routed_scale,
                                bias_on_logits,
                                self.stream,
                            )
                        })?;
                        self.linear_bf16_opt_c12(
                            self.sc.latent_in.ptr,
                            self.sc.sc_x.ptr,
                            mw.down_proj.ptr,
                            mw.down_proj_c12.as_ref(),
                            m_i,
                            e_l,
                            h,
                            false,
                        )?;
                        self.k.check("mxfp4_moe", unsafe {
                            (self.k.mxfp4_w4a16_moe_clamped_relu2)(
                                self.sc.latent_out.ptr,
                                self.sc.moe_inter.ptr,
                                self.sc.latent_in.ptr,
                                mw.experts_w1_fp4.ptr,
                                mw.experts_w1_sf.ptr,
                                mw.experts_w2_fp4.ptr,
                                mw.experts_w2_sf.ptr,
                                self.sc.topk_w.ptr,
                                self.sc.topk_ids.ptr,
                                m_i,
                                e_h,
                                e_l,
                                e_cnt,
                                topk,
                                clamp,
                                0,
                                i32::from(mw.experts_sf_swizzled),
                                mw.routed_norm.ptr,
                                eps,
                                self.stream,
                            )
                        })?;
                        self.linear_bf16_opt_c12(
                            self.sc.routed_out.ptr,
                            self.sc.latent_out.ptr,
                            mw.up_proj.ptr,
                            mw.up_proj_c12.as_ref(),
                            m_i,
                            h,
                            e_l,
                            false,
                        )?;
                        self.linear_mxfp8(
                            self.sc.ffn_h.ptr,
                            self.sc.norm_x.ptr,
                            &mw.shared_w1,
                            m_i,
                        )?;
                        self.k.check("clamped_relu2_shared", unsafe {
                            (self.k.clamped_relu2_bf16)(
                                self.sc.ffn_act.ptr,
                                self.sc.ffn_h.ptr,
                                (m as i64) * (e_h as i64),
                                clamp,
                                self.stream,
                            )
                        })?;
                        self.linear_mxfp8(
                            self.sc.shared_out.ptr,
                            self.sc.ffn_act.ptr,
                            &mw.shared_w2,
                            m_i,
                        )?;
                        self.k.check("add_routed_shared", unsafe {
                            (self.k.add_bf16)(
                                self.sc.proj_out.ptr,
                                self.sc.routed_out.ptr,
                                self.sc.shared_out.ptr,
                                (m as i64) * (h as i64),
                                self.stream,
                            )
                        })?;
                    }
                    FfnKind::None => {}
                }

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
                                self.sc.proj_out.ptr,
                                0,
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
                            self.sc.proj_out.ptr,
                            0,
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
                    continue;
                }

                self.k.check("wide_write_ffn", unsafe {
                    (self.k.wide_write_read_rms_norm)(
                        alt_streams,
                        self.sc.norm_x.ptr,
                        0,
                        cur_streams,
                        self.sc.proj_out.ptr,
                        0,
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

        let last_h_ptr = self.sc.norm_x.ptr + ((m - 1) as u64) * (h as u64) * 2;
        let vocab = self.w.cfg.vocab_size as i32;
        self.lm_head(last_h_ptr, vocab, h)
    }

    fn upload_decode_meta(&mut self, token_id: u32, pos: usize) -> Result<(), String> {
        let b = self.pin_in.as_mut_slice();
        b[0..4].copy_from_slice(&(token_id as i32).to_le_bytes());
        b[4..8].copy_from_slice(&(pos as i32).to_le_bytes());
        b[8..12].copy_from_slice(&0i32.to_le_bytes());
        b[12..16].copy_from_slice(&1i32.to_le_bytes());
        b[16..20].copy_from_slice(&0i32.to_le_bytes());
        b[20] = u8::from(pos > 0);
        let p = self.pin_in.as_slice();
        self.drv.htod(self.sc.ids_i32.ptr, &p[0..4], self.stream)?;
        self.drv.htod(self.sc.pos_i32.ptr, &p[4..8], self.stream)?;
        self.drv.htod(self.sc.qsl_i32.ptr, &p[8..16], self.stream)?;
        self.drv
            .htod(self.sc.state_idx_i32.ptr, &p[16..20], self.stream)?;
        self.drv
            .htod(self.sc.has_init_u8.ptr, &p[20..21], self.stream)
    }

    /// Run prefill (or fallback decode) and return the compact GPU-filtered candidates
    /// (`Ok(None)` if overflow occurred and caller should call `read_full_logits`).
    pub fn forward_filtered(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        inv_temp: f32,
        min_p_logit_cutoff: f32,
    ) -> Result<Option<AikoSampleFilterOut>, String> {
        let m = tokens.len();
        if m == 0 || m > self.sc.max_t {
            return Err(format!(
                "invalid forward token count {m} (max {})",
                self.sc.max_t
            ));
        }
        let vocab = self.w.cfg.vocab_size as i32;

        if m == 1 {
            self.upload_decode_meta(tokens[0], start_pos)?;
            let key = (inv_temp.to_bits(), min_p_logit_cutoff.to_bits());
            let need_capture = !self.graph_disabled
                && self
                    .decode_graph
                    .as_ref()
                    .is_none_or(|g| g.inv_temp_bits != key.0 || g.cutoff_bits != key.1);
            if need_capture {
                // Drop any old graph first.
                self.decode_graph = None;
                // Warmup is already done by prefill; capture full M=1 decode + sample_filter_f32!
                match self.drv.begin_capture(self.stream) {
                    Ok(()) => {
                        let body_res = self.enqueue_forward_body(1, start_pos).and_then(|()| {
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
                            })
                        });
                        let end_res = self.drv.end_capture_instantiate(self.stream);
                        match (body_res, end_res) {
                            (Ok(()), Ok(exec)) => {
                                eprintln!(
                                    "[aiko-infer] Captured 44-block M=1 decode CUDA graph (invT={inv_temp:.3}, cutoff={min_p_logit_cutoff:.3})"
                                );
                                self.decode_graph = Some(DecodeGraphCache {
                                    exec,
                                    inv_temp_bits: key.0,
                                    cutoff_bits: key.1,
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
                g.exec.launch(self.stream)?;
            } else {
                self.enqueue_forward_body(1, start_pos)?;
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
        } else {
            let ids_bytes: Vec<u8> = tokens
                .iter()
                .flat_map(|&t| (t as i32).to_le_bytes())
                .collect();
            let pos_bytes: Vec<u8> = (0..m)
                .flat_map(|i| ((start_pos + i) as i32).to_le_bytes())
                .collect();
            let qsl_bytes: [u8; 8] = unsafe { std::mem::transmute([0i32, m as i32]) };
            let sidx_bytes: [u8; 4] = 0i32.to_le_bytes();
            let has_init: [u8; 1] = [u8::from(start_pos > 0)];
            self.drv
                .htod(self.sc.ids_i32.ptr, &ids_bytes, self.stream)?;
            self.drv
                .htod(self.sc.pos_i32.ptr, &pos_bytes, self.stream)?;
            self.drv
                .htod(self.sc.qsl_i32.ptr, &qsl_bytes, self.stream)?;
            self.drv
                .htod(self.sc.state_idx_i32.ptr, &sidx_bytes, self.stream)?;
            self.drv
                .htod(self.sc.has_init_u8.ptr, &has_init, self.stream)?;
            self.enqueue_forward_body(m, start_pos)?;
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
        self.drv.dtoh(
            self.pin_filter.as_mut_slice(),
            self.sc.filter_out_dev.ptr,
            self.stream,
        )?;
        self.done_ev.record(self.stream)?;
        self.done_ev.spin_wait(SPIN_LIMIT_US)?;
        let out: AikoSampleFilterOut =
            unsafe { std::ptr::read_unaligned(self.pin_filter.ptr.cast::<AikoSampleFilterOut>()) };
        if out.overflow != 0 || out.count <= 0 {
            return Ok(None);
        }
        Ok(Some(out))
    }

    /// Fallback lossless full logits readback when GPU candidate filter overflows (> 256 candidates).
    pub fn read_full_logits(&self, out_logits: &mut [f32]) -> Result<(), String> {
        let out_bytes = unsafe {
            std::slice::from_raw_parts_mut(
                out_logits.as_mut_ptr().cast::<u8>(),
                out_logits.len() * 4,
            )
        };
        self.drv
            .dtoh(out_bytes, self.sc.lm_logits_f32.ptr, self.stream)?;
        self.done_ev.record(self.stream)?;
        self.done_ev.spin_wait(SPIN_LIMIT_US)
    }
}
