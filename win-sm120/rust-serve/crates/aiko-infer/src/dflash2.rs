//! Native Pure-Rust DFlash-2 Block Speculative Decoding Engine.
//!
//! Shared across BOTH:
//! - `NemoChonk-Nano-95B-A7B-DFlash2-Aligned` (`block_size=16`, `K=15`, `conv=4`, `top_k=32`,
//!   `target_layer_ids=[0,10,19,29,39]`, `hidden_size=3072`, `no_rope_layers=[4]`, `is_causal=false`)
//! - `qwen4_dflash2_nchapman_v19_t1` (`block_size=8`, `K=7`, `conv=2`, `top_k=16`,
//!   `target_layer_ids=[19,23,27,31,35]`, `hidden_size=2048`, `is_causal=true`, `sliding_window=2048`)
//!
//! Zero Python, zero LibTorch. Uses `dflash2_kernels.cu` compiled into `aiko_kernels.dll`.

use crate::kernels_ffi::{AikoKernels, CudaDriver, CudaGraphExec, GpuBuf, StreamWaiter};
use safetensors::SafeTensors;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct DFlashInnerConfig {
    pub block_size: usize,
    pub target_layer_ids: Vec<usize>,
    pub mask_token_id: u32,
    #[serde(default = "default_conv_k")]
    pub conv_kernel_size: usize,
    #[serde(default = "default_conv_g")]
    pub conv_group_size: usize,
    #[serde(default = "default_sel_rank")]
    pub selector_rank: usize,
    #[serde(default = "default_sel_topk")]
    pub selector_top_k: usize,
    #[serde(default = "default_out_mult")]
    pub output_multiplier: f32,
    #[serde(default = "default_out_mult")]
    pub input_embedding_scale: f32,
    #[serde(default)]
    pub final_logit_softcapping: Option<f32>,
}

fn default_conv_k() -> usize {
    2
}
fn default_conv_g() -> usize {
    16
}
fn default_sel_rank() -> usize {
    256
}
fn default_sel_topk() -> usize {
    16
}
fn default_out_mult() -> f32 {
    1.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct DFlash2Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default)]
    pub is_causal: bool,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default)]
    pub no_rope_layers: Vec<usize>,
    #[serde(default)]
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub use_sliding_window: bool,
    pub dflash_config: DFlashInnerConfig,
}

fn default_eps() -> f32 {
    1e-6
}
fn default_rope_theta() -> f32 {
    10_000.0
}

impl DFlash2Config {
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let p = dir.join("config.json");
        let raw = fs::read_to_string(&p)
            .map_err(|e| format!("failed to read DFlash-2 config {:?}: {e}", p))?;
        serde_json::from_str(&raw).map_err(|e| format!("invalid DFlash-2 config.json: {e}"))
    }

    #[inline]
    pub fn num_spec_tokens(&self) -> usize {
        self.dflash_config.block_size.saturating_sub(1)
    }

    #[inline]
    pub fn layer_uses_rope(&self, layer_idx: usize) -> bool {
        !self.no_rope_layers.contains(&layer_idx)
    }

    #[inline]
    pub fn layer_sliding_window(&self, layer_idx: usize) -> i32 {
        let is_swa = self
            .layer_types
            .get(layer_idx)
            .is_some_and(|s| s == "sliding_attention")
            || self.use_sliding_window;
        if is_swa {
            self.sliding_window.unwrap_or(0) as i32
        } else {
            0
        }
    }
}

pub struct DFlash2ConvWeights {
    pub base_kernel: GpuBuf,       // [2, taps, H] BF16
    pub kernel_projection: GpuBuf, // [2 * taps * num_groups, H] BF16
}

pub struct DFlash2LayerWeights {
    pub input_layernorm: GpuBuf,
    pub post_attention_layernorm: GpuBuf,
    pub q_proj: GpuBuf,
    pub k_proj: GpuBuf,
    pub v_proj: GpuBuf,
    pub o_proj: GpuBuf,
    pub q_norm: GpuBuf,
    pub k_norm: GpuBuf,
    pub attention_conv: DFlash2ConvWeights,
    pub mlp_conv: DFlash2ConvWeights,
    pub gate_proj: GpuBuf,
    pub up_proj: GpuBuf,
    pub down_proj: GpuBuf,
}

pub struct DFlash2Weights {
    pub cfg: DFlash2Config,
    pub fc_weight: GpuBuf,        // [H, 5 * H] BF16
    pub hidden_norm: GpuBuf,      // [H] BF16
    pub norm: GpuBuf,             // [H] BF16
    pub sel_hidden_proj: GpuBuf,  // [rank, H] BF16
    pub sel_pred_cb: GpuBuf,      // [vocab, rank] BF16
    pub sel_succ_cb: GpuBuf,      // [vocab, rank] BF16
    pub layers: Vec<DFlash2LayerWeights>,
}

fn upload_tensor(
    drv: &CudaDriver,
    stream: u64,
    st: &SafeTensors<'_>,
    name: &str,
) -> Result<GpuBuf, String> {
    let view = st
        .tensor(name)
        .map_err(|e| format!("DFlash-2 missing tensor '{name}': {e}"))?;
    let data = view.data();
    let buf = drv.alloc(data.len())?;
    drv.htod(buf.ptr, data, stream)?;
    Ok(buf)
}

impl DFlash2Weights {
    pub fn load(
        dir: &Path,
        drv: &CudaDriver,
        stream: u64,
    ) -> Result<Self, String> {
        let cfg = DFlash2Config::from_dir(dir)?;
        let st_path = dir.join("model.safetensors");
        let bytes = fs::read(&st_path)
            .map_err(|e| format!("failed to read DFlash-2 weights {:?}: {e}", st_path))?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| format!("invalid DFlash-2 safetensors {:?}: {e}", st_path))?;

        let fc_weight = upload_tensor(drv, stream, &st, "fc.weight")?;
        let hidden_norm = upload_tensor(drv, stream, &st, "hidden_norm.weight")?;
        let norm = upload_tensor(drv, stream, &st, "norm.weight")?;
        let sel_hidden_proj =
            upload_tensor(drv, stream, &st, "candidate_selector.hidden_projection.weight")?;
        let sel_pred_cb =
            upload_tensor(drv, stream, &st, "candidate_selector.predecessor_codebook")?;
        let sel_succ_cb =
            upload_tensor(drv, stream, &st, "candidate_selector.successor_codebook")?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("layers.{i}");
            layers.push(DFlash2LayerWeights {
                input_layernorm: upload_tensor(drv, stream, &st, &format!("{p}.input_layernorm.weight"))?,
                post_attention_layernorm: upload_tensor(
                    drv,
                    stream,
                    &st,
                    &format!("{p}.post_attention_layernorm.weight"),
                )?,
                q_proj: upload_tensor(drv, stream, &st, &format!("{p}.self_attn.q_proj.weight"))?,
                k_proj: upload_tensor(drv, stream, &st, &format!("{p}.self_attn.k_proj.weight"))?,
                v_proj: upload_tensor(drv, stream, &st, &format!("{p}.self_attn.v_proj.weight"))?,
                o_proj: upload_tensor(drv, stream, &st, &format!("{p}.self_attn.o_proj.weight"))?,
                q_norm: upload_tensor(drv, stream, &st, &format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: upload_tensor(drv, stream, &st, &format!("{p}.self_attn.k_norm.weight"))?,
                attention_conv: DFlash2ConvWeights {
                    base_kernel: upload_tensor(
                        drv,
                        stream,
                        &st,
                        &format!("{p}.attention_conv.base_kernel"),
                    )?,
                    kernel_projection: upload_tensor(
                        drv,
                        stream,
                        &st,
                        &format!("{p}.attention_conv.kernel_projection.weight"),
                    )?,
                },
                mlp_conv: DFlash2ConvWeights {
                    base_kernel: upload_tensor(
                        drv,
                        stream,
                        &st,
                        &format!("{p}.mlp_conv.base_kernel"),
                    )?,
                    kernel_projection: upload_tensor(
                        drv,
                        stream,
                        &st,
                        &format!("{p}.mlp_conv.kernel_projection.weight"),
                    )?,
                },
                gate_proj: upload_tensor(drv, stream, &st, &format!("{p}.mlp.gate_proj.weight"))?,
                up_proj: upload_tensor(drv, stream, &st, &format!("{p}.mlp.up_proj.weight"))?,
                down_proj: upload_tensor(drv, stream, &st, &format!("{p}.mlp.down_proj.weight"))?,
            });
        }
        drv.sync_stream(stream)?;
        eprintln!(
            "[aiko-infer][DFlash-2] Loaded {:?} (layers={}, block={}, K={}, conv={}, top_k={}, taps={:?}, causal={})",
            dir,
            cfg.num_hidden_layers,
            cfg.dflash_config.block_size,
            cfg.num_spec_tokens(),
            cfg.dflash_config.conv_kernel_size,
            cfg.dflash_config.selector_top_k,
            cfg.dflash_config.target_layer_ids,
            cfg.is_causal,
        );
        Ok(Self {
            cfg,
            fc_weight,
            hidden_norm,
            norm,
            sel_hidden_proj,
            sel_pred_cb,
            sel_succ_cb,
            layers,
        })
    }

    pub fn estimated_vram_bytes(&self) -> usize {
        let mut total = self.fc_weight.bytes
            + self.hidden_norm.bytes
            + self.norm.bytes
            + self.sel_hidden_proj.bytes
            + self.sel_pred_cb.bytes
            + self.sel_succ_cb.bytes;
        for l in &self.layers {
            total += l.input_layernorm.bytes
                + l.post_attention_layernorm.bytes
                + l.q_proj.bytes
                + l.k_proj.bytes
                + l.v_proj.bytes
                + l.o_proj.bytes
                + l.q_norm.bytes
                + l.k_norm.bytes
                + l.attention_conv.base_kernel.bytes
                + l.attention_conv.kernel_projection.bytes
                + l.mlp_conv.base_kernel.bytes
                + l.mlp_conv.kernel_projection.bytes
                + l.gate_proj.bytes
                + l.up_proj.bytes
                + l.down_proj.bytes;
        }
        total
    }
}

/// Runtime KV cache and scratch buffers for DFlash-2 parallel block drafting.
pub struct DFlash2State {
    pub w: DFlash2Weights,
    pub k_caches: Vec<GpuBuf>,   // per layer: [total_kv_slots, n_kv_heads, head_dim] BF16
    pub v_caches: Vec<GpuBuf>,   // per layer: [total_kv_slots, n_kv_heads, head_dim] BF16
    pub tap_buf: GpuBuf,         // [max_t, 5 * H] BF16
    pub ctx_proj: GpuBuf,        // [max_t, H] BF16
    pub ctx_norm: GpuBuf,        // [max_t, H] BF16
    pub hidden: GpuBuf,          // [max_b * block_size, H] BF16
    pub residual: GpuBuf,        // [max_b * block_size, H] BF16
    pub conv_tmp: GpuBuf,        // [max_b * block_size, H] BF16
    pub conv_delta: GpuBuf,      // [max_b * block_size, 2 * taps * num_groups] BF16
    pub q_buf: GpuBuf,           // [max_b * block_size, n_q * head_dim] BF16
    pub k_buf: GpuBuf,           // [max_t, n_kv * head_dim] BF16
    pub v_buf: GpuBuf,           // [max_t, n_kv * head_dim] BF16
    pub attn_out: GpuBuf,        // [max_b * block_size, n_q * head_dim] BF16
    pub mlp_g: GpuBuf,           // [max_b * block_size, inter] BF16
    pub mlp_u: GpuBuf,           // [max_b * block_size, inter] BF16
    pub mlp_o: GpuBuf,           // [max_b * block_size, H] BF16
    pub pred_h: GpuBuf,          // [max_b * K, H] BF16 (compact rows 1..block_size)
    pub sel_h_proj: GpuBuf,      // [max_b * K, rank] BF16
    pub edge_scores: GpuBuf,     // [max_b * K, top_k, top_k] FP32
    pub cand_ids: GpuBuf,        // [max_b * K, top_k] i32
    pub unary_logits: GpuBuf,    // [max_b * K, top_k] FP32
    pub logits_bf16: GpuBuf,     // [max_b * K, vocab] BF16
    pub logits_f32: GpuBuf,      // [max_b * K, vocab] FP32
    // Device metadata + output buffers for CUDA-graph-safe BS=1..max_b drafting
    pub ctx_pos_dev: GpuBuf,     // [max_t] i32
    pub ctx_slots_dev: GpuBuf,   // [max_t] i32
    pub q_ids_dev: GpuBuf,       // [max_b * block_size] i32
    pub q_pos_dev: GpuBuf,       // [max_b * block_size] i32
    pub q_slots_dev: GpuBuf,     // [max_b * block_size] i32
    pub q_tok_seq_dev: GpuBuf,   // [max_b * block_size] i32
    pub ctx_lens_dev: GpuBuf,    // [max_b] i32
    pub anchors_dev: GpuBuf,     // [max_b] i32
    pub sample_pos_dev: GpuBuf,  // [max_b * K] i32
    pub temps_dev: GpuBuf,       // [max_b] f32
    pub seeds_dev: GpuBuf,       // [max_b] u64
    pub draft_tokens_dev: GpuBuf,     // [max_b * K] i32
    pub draft_cand_cnt_dev: GpuBuf,   // [max_b * K] i32
    pub draft_cand_ids_dev: GpuBuf,   // [max_b * K, top_k] i32
    pub draft_cand_probs_dev: GpuBuf, // [max_b * K, top_k] f32
    pub verify_emitted_dev: GpuBuf,   // [block_size] i32
    pub verify_num_acc_dev: GpuBuf,   // [1] i32
    pub verify_total_dev: GpuBuf,     // [1] i32
    pub topk_part_ids_dev: GpuBuf,    // [max_q * 16 * 32] i32
    pub topk_part_vals_dev: GpuBuf,   // [max_q * 16 * 32] f32
    pub ver_zmax_dev: GpuBuf,         // [max_q] f32
    pub ver_argmax_dev: GpuBuf,       // [max_q] i32
    pub ver_sum_p_dev: GpuBuf,        // [max_q] f32
    pub ver_topk_ids_dev: GpuBuf,     // [max_q * 32] i32
    pub ver_topk_vals_dev: GpuBuf,    // [max_q * 32] f32
    pub total_kv_slots: usize,
    pub linear_bt_dev: GpuBuf,
    pub linear_bt_len: i32,
    pub max_b: usize,
    pub max_t: usize,
    pub tap_active: bool,
    pub tap_row_offset: usize,
    pub done_waiter: StreamWaiter,
    pub draft_graphs_bs1: HashMap<u8, CudaGraphExec>,
    pub ingest_graphs: HashMap<usize, CudaGraphExec>,
}

impl DFlash2State {
    pub fn new(
        w: DFlash2Weights,
        drv: &CudaDriver,
        k: &AikoKernels,
        total_kv_slots: usize,
        max_b: usize,
        max_t: usize,
    ) -> Result<Self, String> {
        if k.dflash2_grouped_conv_bf16.is_none()
            || k.dflash2_conv_residual_norm_bf16.is_none()
            || k.dflash2_store_kv_bf16.is_none()
            || k.dflash2_gqa_attn_bf16.is_none()
            || k.dflash2_score_edges_f32.is_none()
            || k.dflash2_selector_walk.is_none()
            || k.topk_f32_batched.is_none()
        {
            return Err(
                "aiko_kernels.dll is missing DFlash-2 kernel exports; rebuild aiko_kernels.dll"
                    .to_string(),
            );
        }
        let cfg = &w.cfg;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let n_taps = cfg.dflash_config.target_layer_ids.len();
        let blk = cfg.dflash_config.block_size;
        let k_steps = cfg.num_spec_tokens().max(1);
        let top_k = cfg.dflash_config.selector_top_k;
        let rank = cfg.dflash_config.selector_rank;
        let taps = cfg.dflash_config.conv_kernel_size;
        let n_groups = h / cfg.dflash_config.conv_group_size;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let max_q = max_b * blk;
        let max_k_rows = max_b * k_steps;
        let vocab_size = cfg.vocab_size;
        let kv_bytes_per_layer = total_kv_slots * kv_dim * 2;
        let max_tok = max_t.max(max_q);

        let mut k_caches = Vec::with_capacity(cfg.num_hidden_layers);
        let mut v_caches = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            k_caches.push(drv.alloc(kv_bytes_per_layer)?);
            v_caches.push(drv.alloc(kv_bytes_per_layer)?);
        }
        let linear_bt_len = total_kv_slots.div_ceil(64).max(1);
        let linear_bt_host: Vec<i32> = (0..linear_bt_len as i32).collect();
        let linear_bt_dev = drv.alloc(linear_bt_len * 4)?;
        let linear_bt_bytes = unsafe {
            std::slice::from_raw_parts(linear_bt_host.as_ptr().cast::<u8>(), linear_bt_len * 4)
        };
        drv.htod(linear_bt_dev.ptr, linear_bt_bytes, 0)?;
        drv.sync_stream(0)?;

        Ok(Self {
            w,
            k_caches,
            v_caches,
            tap_buf: drv.alloc(max_tok * n_taps * h * 2)?,
            ctx_proj: drv.alloc(max_tok * h * 2)?,
            ctx_norm: drv.alloc(max_tok * h * 2)?,
            hidden: drv.alloc(max_q * h * 2)?,
            residual: drv.alloc(max_q * h * 2)?,
            conv_tmp: drv.alloc(max_q * h * 2)?,
            conv_delta: drv.alloc(max_q * 2 * taps * n_groups * 2)?,
            q_buf: drv.alloc(max_q * q_dim * 2)?,
            k_buf: drv.alloc(max_tok * kv_dim * 2)?,
            v_buf: drv.alloc(max_tok * kv_dim * 2)?,
            attn_out: drv.alloc(max_q * q_dim * 2)?,
            mlp_g: drv.alloc(max_q * inter * 2)?,
            mlp_u: drv.alloc(max_q * inter * 2)?,
            mlp_o: drv.alloc(max_q * h * 2)?,
            pred_h: drv.alloc(max_k_rows * h * 2)?,
            sel_h_proj: drv.alloc(max_k_rows * rank * 2)?,
            edge_scores: drv.alloc(max_k_rows * top_k * top_k * 4)?,
            cand_ids: drv.alloc(max_k_rows * top_k * 4)?,
            unary_logits: drv.alloc(max_k_rows * top_k * 4)?,
            logits_bf16: drv.alloc(max_q * vocab_size * 2)?,
            logits_f32: drv.alloc(max_q * vocab_size * 4)?,
            ctx_pos_dev: drv.alloc(max_tok * 4)?,
            ctx_slots_dev: drv.alloc(max_tok * 4)?,
            q_ids_dev: drv.alloc(max_q * 4)?,
            q_pos_dev: drv.alloc(max_q * 4)?,
            q_slots_dev: drv.alloc(max_q * 4)?,
            q_tok_seq_dev: drv.alloc(max_q * 4)?,
            ctx_lens_dev: drv.alloc(max_b * 4)?,
            anchors_dev: drv.alloc(max_b * 4)?,
            sample_pos_dev: drv.alloc(max_k_rows * 4)?,
            temps_dev: drv.alloc(max_b * 4)?,
            seeds_dev: drv.alloc(max_b * 8)?,
            draft_tokens_dev: drv.alloc(max_k_rows * 4)?,
            draft_cand_cnt_dev: drv.alloc(max_k_rows * 4)?,
            draft_cand_ids_dev: drv.alloc(max_k_rows * top_k * 4)?,
            draft_cand_probs_dev: drv.alloc(max_k_rows * top_k * 4)?,
            verify_emitted_dev: drv.alloc(blk.max(32) * 4)?,
            verify_num_acc_dev: drv.alloc(16)?,
            verify_total_dev: drv.alloc(16)?,
            topk_part_ids_dev: drv.alloc(max_q * 16 * 32 * 4)?,
            topk_part_vals_dev: drv.alloc(max_q * 16 * 32 * 4)?,
            ver_zmax_dev: drv.alloc(max_q * 4)?,
            ver_argmax_dev: drv.alloc(max_q * 4)?,
            ver_sum_p_dev: drv.alloc(max_q * 4)?,
            ver_topk_ids_dev: drv.alloc(max_q * 32 * 4)?,
            ver_topk_vals_dev: drv.alloc(max_q * 32 * 4)?,
            total_kv_slots,
            linear_bt_dev,
            linear_bt_len: linear_bt_len as i32,
            max_b,
            max_t: max_tok,
            tap_active: false,
            tap_row_offset: 0,
            done_waiter: drv.create_stream_waiter(0)?,
            draft_graphs_bs1: HashMap::new(),
            ingest_graphs: HashMap::new(),
        })
    }

    #[inline]
    pub fn should_tap_layer(&self, layer_idx: usize) -> Option<usize> {
        self.w
            .cfg
            .dflash_config
            .target_layer_ids
            .iter()
            .position(|&id| id == layer_idx)
    }

    #[inline]
    pub fn block_size(&self) -> usize {
        self.w.cfg.dflash_config.block_size
    }

    #[inline]
    pub fn num_spec_tokens(&self) -> usize {
        self.w.cfg.num_spec_tokens()
    }

    #[inline]
    pub fn mask_token_id(&self) -> u32 {
        self.w.cfg.dflash_config.mask_token_id
    }

    #[inline]
    pub fn top_k(&self) -> usize {
        self.w.cfg.dflash_config.selector_top_k
    }

    /// Clear captured CUDA graphs (must be called before drop/stream destroy).
    pub fn clear_graphs(&mut self) {
        self.draft_graphs_bs1.clear();
        self.ingest_graphs.clear();
    }

    /// Scatter one target layer's `[rows, H]` BF16 hidden states into `tap_buf`
    /// at `(tap_row_offset..tap_row_offset+rows, tap_idx, 0..H)`.
    pub fn capture_tap_row(
        &self,
        k: &AikoKernels,
        src_bf16: u64,
        rows: i32,
        h: i32,
        tap_idx: i32,
        stream: u64,
    ) -> Result<(), String> {
        let scatter = self_fn(k.dflash2_scatter_tap_bf16, "dflash2_scatter_tap_bf16")?;
        let n_taps = self.w.cfg.dflash_config.target_layer_ids.len();
        if self.tap_row_offset + (rows as usize) > self.max_t {
            return Ok(()); // ignore beyond max_t window
        }
        let byte_off = (self.tap_row_offset * n_taps * (h as usize) * 2) as u64;
        k.check("df2_scatter_tap", unsafe {
            scatter(
                self.tap_buf.ptr + byte_off,
                src_bf16,
                rows,
                h,
                n_taps as i32,
                tap_idx,
                stream,
            )
        })
    }

    /// Run exact lossless DFlash-2 block rejection sampling directly over FP32
    /// `target_logits_f32 [K+1, V]` against the drafted tokens & compact `[K, top_k]` probs.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_block_sample_f32_sync(
        &self,
        drv: &CudaDriver,
        k: &AikoKernels,
        target_logits_f32: u64,
        k_steps: usize,
        temp: f32,
        min_p: f32,
        seed: u64,
        base_pos: i64,
        stream: u64,
        out_emitted: &mut Vec<u32>,
    ) -> Result<usize, String> {
        self.verify_block_sample_f32_full_sync(
            drv,
            k,
            target_logits_f32,
            k_steps,
            temp,
            min_p,
            0,
            1.0,
            seed,
            base_pos,
            stream,
            out_emitted,
        )
    }

    /// Exact lossless DFlash-2 block rejection sampling supporting optional `top_k` / `top_p`.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_block_sample_f32_full_sync(
        &self,
        drv: &CudaDriver,
        k: &AikoKernels,
        target_logits_f32: u64,
        k_steps: usize,
        temp: f32,
        min_p: f32,
        top_k_filter: usize,
        top_p: f32,
        seed: u64,
        base_pos: i64,
        stream: u64,
        out_emitted: &mut Vec<u32>,
    ) -> Result<usize, String> {
        let vocab_i = self.w.cfg.vocab_size as i32;
        let m = k_steps + 1;
        let top_k_i = self.w.cfg.dflash_config.selector_top_k as i32;
        let use_topk_filter = temp > 0.0 && (top_k_filter > 0 || (top_p > 0.0 && top_p < 1.0));
        if use_topk_filter {
            let eff_k = if top_k_filter > 0 {
                top_k_filter.min(32) as i32
            } else {
                32
            };
            let topk_ws = self_fn(k.topk_f32_batched_ws, "topk_f32_batched_ws")?;
            let ver_tk =
                self_fn(k.dflash2_verify_topk_sample_f32, "dflash2_verify_topk_sample_f32")?;
            k.check("df2_ver_topk_ws", unsafe {
                topk_ws(
                    self.ver_topk_ids_dev.ptr,
                    self.ver_topk_vals_dev.ptr,
                    self.topk_part_ids_dev.ptr,
                    self.topk_part_vals_dev.ptr,
                    target_logits_f32,
                    m as i32,
                    vocab_i,
                    eff_k,
                    stream,
                )
            })?;
            k.check("df2_ver_topk_sample", unsafe {
                ver_tk(
                    self.verify_emitted_dev.ptr,
                    self.verify_num_acc_dev.ptr,
                    self.verify_total_dev.ptr,
                    self.ver_topk_ids_dev.ptr,
                    self.ver_topk_vals_dev.ptr,
                    self.draft_tokens_dev.ptr,
                    self.draft_cand_cnt_dev.ptr,
                    self.draft_cand_ids_dev.ptr,
                    self.draft_cand_probs_dev.ptr,
                    k_steps as i32,
                    eff_k,
                    top_k_i,
                    temp,
                    min_p,
                    top_p,
                    seed,
                    base_pos,
                    stream,
                )
            })?;
        } else if let Some(verify_ws) = k.dflash2_verify_sample_f32_ws {
            k.check("df2_verify_sample_ws", unsafe {
                verify_ws(
                    self.verify_emitted_dev.ptr,
                    self.verify_num_acc_dev.ptr,
                    self.verify_total_dev.ptr,
                    self.ver_zmax_dev.ptr,
                    self.ver_argmax_dev.ptr,
                    self.ver_sum_p_dev.ptr,
                    target_logits_f32,
                    self.draft_tokens_dev.ptr,
                    self.draft_cand_cnt_dev.ptr,
                    self.draft_cand_ids_dev.ptr,
                    self.draft_cand_probs_dev.ptr,
                    k_steps as i32,
                    top_k_i,
                    vocab_i,
                    temp,
                    min_p,
                    seed,
                    base_pos,
                    stream,
                )
            })?;
        } else {
            let verify_fn = self_fn(k.dflash2_verify_sample_f32, "dflash2_verify_sample_f32")?;
            k.check("df2_verify_sample", unsafe {
                verify_fn(
                    self.verify_emitted_dev.ptr,
                    self.verify_num_acc_dev.ptr,
                    self.verify_total_dev.ptr,
                    target_logits_f32,
                    self.draft_tokens_dev.ptr,
                    self.draft_cand_cnt_dev.ptr,
                    self.draft_cand_ids_dev.ptr,
                    self.draft_cand_probs_dev.ptr,
                    k_steps as i32,
                    top_k_i,
                    vocab_i,
                    temp,
                    min_p,
                    seed,
                    base_pos,
                    stream,
                )
            })?;
        }
        let mut emit_b = vec![0u8; m * 4];
        let mut acc_b = [0u8; 4];
        let mut tot_b = [0u8; 4];
        drv.dtoh(&mut emit_b, self.verify_emitted_dev.ptr, stream)?;
        drv.dtoh(&mut acc_b, self.verify_num_acc_dev.ptr, stream)?;
        drv.dtoh(&mut tot_b, self.verify_total_dev.ptr, stream)?;
        self.done_waiter.record_and_wait(stream, 2000)?;
        let n_acc = i32::from_le_bytes(acc_b).clamp(0, k_steps as i32) as usize;
        let n_tot = i32::from_le_bytes(tot_b).clamp(1, m as i32) as usize;
        out_emitted.clear();
        for i in 0..n_tot {
            let tid = i32::from_le_bytes(emit_b[i * 4..i * 4 + 4].try_into().unwrap()).max(0) as u32;
            out_emitted.push(tid);
        }
        Ok(n_acc)
    }

    /// Run exact lossless DFlash-2 block rejection sampling over `target_logits_bf16 [K+1, V]`
    /// against the drafted tokens & compact `[K, top_k]` proposal distributions.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_block_sample_sync(
        &self,
        drv: &CudaDriver,
        k: &AikoKernels,
        target_logits_bf16: u64,
        k_steps: usize,
        temp: f32,
        min_p: f32,
        seed: u64,
        base_pos: i64,
        stream: u64,
        out_emitted: &mut Vec<u32>,
    ) -> Result<usize, String> {
        let vocab_i = self.w.cfg.vocab_size as i32;
        let m = k_steps + 1;
        k.check("df2_verify_bf16_to_f32", unsafe {
            (k.bf16_to_f32)(
                self.logits_f32.ptr,
                target_logits_bf16,
                (m as i64) * (vocab_i as i64),
                stream,
            )
        })?;
        self.verify_block_sample_f32_sync(
            drv,
            k,
            self.logits_f32.ptr,
            k_steps,
            temp,
            min_p,
            seed,
            base_pos,
            stream,
            out_emitted,
        )
    }

    /// Project captured `[n_ctx, n_taps * H]` target hidden states into DFlash-2 KV caches
    /// for all layers at `positions_dev[..n_ctx]` / `slots_dev[..n_ctx]`.
    #[allow(clippy::too_many_arguments)]
    pub fn ingest_context(
        &self,
        k: &AikoKernels,
        ws_ptr: u64,
        ws_bytes: u64,
        n_ctx: usize,
        positions_dev: u64,
        slots_dev: u64,
        stream: u64,
    ) -> Result<(), String> {
        if n_ctx == 0 {
            return Ok(());
        }
        if n_ctx > self.max_t {
            return Err(format!("DFlash-2 ingest_context overflow: {n_ctx} > {}", self.max_t));
        }
        let cfg = &self.w.cfg;
        let h = cfg.hidden_size as i32;
        let n_taps = cfg.dflash_config.target_layer_ids.len() as i32;
        let n_kv = cfg.num_key_value_heads as i32;
        let hd = cfg.head_dim as i32;
        let kv_dim = n_kv * hd;
        let m = n_ctx as i32;
        let eps = cfg.rms_norm_eps;
        let theta = cfg.rope_theta;
        let store_kv = self_fn(k.dflash2_store_kv_bf16, "dflash2_store_kv_bf16")?;

        k.check("df2_fc", unsafe {
            (k.gemm_bf16_ws)(
                self.ctx_proj.ptr,
                self.tap_buf.ptr,
                self.w.fc_weight.ptr,
                m,
                h,
                n_taps * h,
                0,
                ws_ptr,
                ws_bytes,
                stream,
            )
        })?;
        k.check("df2_hidden_norm", unsafe {
            (k.rms_norm_bf16)(
                self.ctx_norm.ptr,
                self.ctx_proj.ptr,
                self.w.hidden_norm.ptr,
                m,
                h,
                eps,
                stream,
            )
        })?;
        for (l_idx, layer) in self.w.layers.iter().enumerate() {
            k.check("df2_ctx_k", unsafe {
                (k.gemm_bf16_ws)(
                    self.k_buf.ptr,
                    self.ctx_norm.ptr,
                    layer.k_proj.ptr,
                    m,
                    kv_dim,
                    h,
                    0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )
            })?;
            k.check("df2_ctx_v", unsafe {
                (k.gemm_bf16_ws)(
                    self.v_buf.ptr,
                    self.ctx_norm.ptr,
                    layer.v_proj.ptr,
                    m,
                    kv_dim,
                    h,
                    0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )
            })?;
            let use_rope = i32::from(cfg.layer_uses_rope(l_idx));
            k.check("df2_ctx_store_kv", unsafe {
                store_kv(
                    self.k_caches[l_idx].ptr,
                    self.v_caches[l_idx].ptr,
                    self.k_buf.ptr,
                    self.v_buf.ptr,
                    layer.k_norm.ptr,
                    positions_dev,
                    slots_dev,
                    m,
                    n_kv,
                    hd,
                    theta,
                    use_rope,
                    eps,
                    stream,
                )
            })?;
        }
        Ok(())
    }

    /// CUDA-graph-cached `ingest_context` for small verify commits (`n_ctx in 1..=8`).
    /// Assumes `positions_dev` and `slots_dev` point to fixed device addresses.
    #[allow(clippy::too_many_arguments)]
    pub fn ingest_context_graphed(
        &mut self,
        drv: &CudaDriver,
        k: &AikoKernels,
        ws_ptr: u64,
        ws_bytes: u64,
        n_ctx: usize,
        positions_dev: u64,
        slots_dev: u64,
        stream: u64,
    ) -> Result<(), String> {
        let use_graph = std::env::var("AIKO_DFLASH2_GRAPH")
            .ok()
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        if !use_graph || n_ctx == 0 || n_ctx > 8 {
            return self.ingest_context(k, ws_ptr, ws_bytes, n_ctx, positions_dev, slots_dev, stream);
        }
        if let Some(g) = self.ingest_graphs.get(&n_ctx) {
            return g.launch(stream);
        }
        self.ingest_context(k, ws_ptr, ws_bytes, n_ctx, positions_dev, slots_dev, stream)?;
        drv.sync_stream(stream)?;
        drv.begin_capture(stream)?;
        let cap = self.ingest_context(k, ws_ptr, ws_bytes, n_ctx, positions_dev, slots_dev, stream);
        let g = drv.end_capture_instantiate(stream)?;
        cap?;
        g.launch(stream)?;
        self.ingest_graphs.insert(n_ctx, g);
        Ok(())
    }

    /// Run DFlash-2 parallel block draft forward pass for `b_cnt` requests (CUDA-graph safe!).
    /// Assumes metadata buffers (`q_ids_dev`, `q_pos_dev`, `q_slots_dev`, `q_tok_seq_dev`,
    /// `ctx_lens_dev`, `anchors_dev`, `sample_pos_dev`, `temps_dev`, `seeds_dev`) and
    /// `block_tables_dev` are already uploaded on `stream`.
    /// Outputs drafted tokens + exact realized top-K proposal probabilities into
    /// `draft_tokens_dev`, `draft_cand_cnt_dev`, `draft_cand_ids_dev`, `draft_cand_probs_dev`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_body(
        &self,
        drv: &CudaDriver,
        k: &AikoKernels,
        target_embed_ptr: u64,
        target_lm_head_ptr: u64,
        target_lm_head_c12: Option<u64>,
        ws_ptr: u64,
        ws_bytes: u64,
        block_tables_dev: u64,
        max_blocks_per_seq: i32,
        b_cnt: usize,
        stream: u64,
    ) -> Result<(), String> {
        if b_cnt == 0 {
            return Ok(());
        }
        if b_cnt > self.max_b {
            return Err(format!("DFlash-2 draft_block overflow: b={b_cnt} > {}", self.max_b));
        }
        let cfg = &self.w.cfg;
        let h = cfg.hidden_size;
        let h_i = h as i32;
        let inter_i = cfg.intermediate_size as i32;
        let blk = cfg.dflash_config.block_size;
        let blk_i = blk as i32;
        let k_steps = cfg.num_spec_tokens();
        let k_steps_i = k_steps as i32;
        let taps = cfg.dflash_config.conv_kernel_size as i32;
        let grp_sz = cfg.dflash_config.conv_group_size as i32;
        let n_groups = h_i / grp_sz;
        let conv_out_dim = 2 * taps * n_groups;
        let n_q = cfg.num_attention_heads as i32;
        let n_kv = cfg.num_key_value_heads as i32;
        let hd = cfg.head_dim as i32;
        let q_dim = n_q * hd;
        let kv_dim = n_kv * hd;
        let vocab_i = cfg.vocab_size as i32;
        let top_k_i = cfg.dflash_config.selector_top_k as i32;
        let rank_i = cfg.dflash_config.selector_rank as i32;
        let eps = cfg.rms_norm_eps;
        let theta = cfg.rope_theta;
        let is_causal = i32::from(cfg.is_causal);
        let scale = 1.0_f32 / (hd as f32).sqrt();
        let total_q = (b_cnt * blk) as i32;
        let total_k = (b_cnt * k_steps) as i32;

        let gconv = self_fn(k.dflash2_grouped_conv_bf16, "dflash2_grouped_conv_bf16")?;
        let crnorm = self_fn(
            k.dflash2_conv_residual_norm_bf16,
            "dflash2_conv_residual_norm_bf16",
        )?;
        let store_kv = self_fn(k.dflash2_store_kv_bf16, "dflash2_store_kv_bf16")?;
        let gqa_attn = self_fn(k.dflash2_gqa_attn_bf16, "dflash2_gqa_attn_bf16")?;
        let score_edges = self_fn(k.dflash2_score_edges_f32, "dflash2_score_edges_f32")?;
        let sel_walk = self_fn(k.dflash2_selector_walk, "dflash2_selector_walk")?;
        let topk_fn = self_fn(k.topk_f32_batched, "topk_f32_batched")?;

        // 1. Gather embeddings for [anchor, mask, ..., mask] per request into `residual`.
        k.check("df2_embed", unsafe {
            (k.embed_gather_bf16)(
                self.residual.ptr,
                target_embed_ptr,
                self.q_ids_dev.ptr,
                total_q,
                h_i,
                stream,
            )
        })?;
        // Initial input layernorm for layer 0
        k.check("df2_in_norm_0", unsafe {
            (k.rms_norm_bf16)(
                self.hidden.ptr,
                self.residual.ptr,
                self.w.layers[0].input_layernorm.ptr,
                total_q,
                h_i,
                eps,
                stream,
            )
        })?;

        let n_layers = self.w.layers.len();
        for (l_idx, layer) in self.w.layers.iter().enumerate() {
            let use_rope = i32::from(cfg.layer_uses_rope(l_idx));
            let swa = cfg.layer_sliding_window(l_idx);

            // Attention conv prepare
            k.check("df2_aconv_proj", unsafe {
                (k.gemm_bf16_ws)(
                    self.conv_delta.ptr,
                    self.hidden.ptr,
                    layer.attention_conv.kernel_projection.ptr,
                    total_q,
                    conv_out_dim,
                    h_i,
                    0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )
            })?;
            k.check("df2_aconv_0", unsafe {
                gconv(
                    self.conv_tmp.ptr,
                    self.hidden.ptr,
                    self.conv_delta.ptr,
                    layer.attention_conv.base_kernel.ptr,
                    total_q,
                    h_i,
                    blk_i,
                    grp_sz,
                    taps,
                    0,
                    stream,
                )
            })?;
            // QKV projections on convolved hidden
            k.check("df2_q", unsafe {
                (k.gemm_bf16_ws)(
                    self.q_buf.ptr,
                    self.conv_tmp.ptr,
                    layer.q_proj.ptr,
                    total_q,
                    q_dim,
                    h_i,
                    0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )
            })?;
            k.check("df2_k", unsafe {
                (k.gemm_bf16_ws)(
                    self.k_buf.ptr,
                    self.conv_tmp.ptr,
                    layer.k_proj.ptr,
                    total_q,
                    kv_dim,
                    h_i,
                    0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )
            })?;
            k.check("df2_v", unsafe {
                (k.gemm_bf16_ws)(
                    self.v_buf.ptr,
                    self.conv_tmp.ptr,
                    layer.v_proj.ptr,
                    total_q,
                    kv_dim,
                    h_i,
                    0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )
            })?;
            // Write query K/V into paged DFlash-2 cache
            k.check("df2_q_store_kv", unsafe {
                store_kv(
                    self.k_caches[l_idx].ptr,
                    self.v_caches[l_idx].ptr,
                    self.k_buf.ptr,
                    self.v_buf.ptr,
                    layer.k_norm.ptr,
                    self.q_pos_dev.ptr,
                    self.q_slots_dev.ptr,
                    total_q,
                    n_kv,
                    hd,
                    theta,
                    use_rope,
                    eps,
                    stream,
                )
            })?;
            // Parallel block GQA attention (1-warp/head, zero __syncthreads)
            k.check("df2_gqa_attn", unsafe {
                gqa_attn(
                    self.attn_out.ptr,
                    self.q_buf.ptr,
                    layer.q_norm.ptr,
                    self.k_caches[l_idx].ptr,
                    self.v_caches[l_idx].ptr,
                    self.q_pos_dev.ptr,
                    self.q_tok_seq_dev.ptr,
                    self.ctx_lens_dev.ptr,
                    block_tables_dev,
                    max_blocks_per_seq,
                    total_q,
                    n_q,
                    n_kv,
                    hd,
                    blk_i,
                    swa,
                    is_causal,
                    theta,
                    use_rope,
                    eps,
                    scale,
                    stream,
                )
            })?;
            // O projection -> conv finish + residual add + post_attention_layernorm
            k.check("df2_o", unsafe {
                (k.gemm_bf16_ws)(
                    self.conv_tmp.ptr,
                    self.attn_out.ptr,
                    layer.o_proj.ptr,
                    total_q,
                    h_i,
                    q_dim,
                    0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )
            })?;
            k.check("df2_aconv_1_res_norm", unsafe {
                crnorm(
                    self.hidden.ptr,
                    self.residual.ptr,
                    self.conv_tmp.ptr,
                    self.conv_delta.ptr,
                    layer.attention_conv.base_kernel.ptr,
                    layer.post_attention_layernorm.ptr,
                    total_q,
                    h_i,
                    blk_i,
                    grp_sz,
                    taps,
                    1,
                    eps,
                    stream,
                )
            })?;

            // MLP conv prepare
            k.check("df2_mconv_proj", unsafe {
                (k.gemm_bf16_ws)(
                    self.conv_delta.ptr,
                    self.hidden.ptr,
                    layer.mlp_conv.kernel_projection.ptr,
                    total_q,
                    conv_out_dim,
                    h_i,
                    0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )
            })?;
            k.check("df2_mconv_0", unsafe {
                gconv(
                    self.conv_tmp.ptr,
                    self.hidden.ptr,
                    self.conv_delta.ptr,
                    layer.mlp_conv.base_kernel.ptr,
                    total_q,
                    h_i,
                    blk_i,
                    grp_sz,
                    taps,
                    0,
                    stream,
                )
            })?;
            // SwiGLU MLP
            k.check("df2_gate", unsafe {
                (k.gemm_bf16_ws)(
                    self.mlp_g.ptr,
                    self.conv_tmp.ptr,
                    layer.gate_proj.ptr,
                    total_q,
                    inter_i,
                    h_i,
                    0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )
            })?;
            k.check("df2_up", unsafe {
                (k.gemm_bf16_ws)(
                    self.mlp_u.ptr,
                    self.conv_tmp.ptr,
                    layer.up_proj.ptr,
                    total_q,
                    inter_i,
                    h_i,
                    0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )
            })?;
            k.check("df2_silu_mul", unsafe {
                (k.pixtral_silu_mul_bf16)(
                    self.mlp_g.ptr,
                    self.mlp_g.ptr,
                    self.mlp_u.ptr,
                    (total_q as i64) * (inter_i as i64),
                    stream,
                )
            })?;
            k.check("df2_down", unsafe {
                (k.gemm_bf16_ws)(
                    self.mlp_o.ptr,
                    self.mlp_g.ptr,
                    layer.down_proj.ptr,
                    total_q,
                    h_i,
                    inter_i,
                    0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )
            })?;
            let next_norm_ptr = if l_idx + 1 < n_layers {
                self.w.layers[l_idx + 1].input_layernorm.ptr
            } else {
                self.w.norm.ptr
            };
            k.check("df2_mconv_1_res_norm", unsafe {
                crnorm(
                    self.hidden.ptr,
                    self.residual.ptr,
                    self.mlp_o.ptr,
                    self.conv_delta.ptr,
                    layer.mlp_conv.base_kernel.ptr,
                    next_norm_ptr,
                    total_q,
                    h_i,
                    blk_i,
                    grp_sz,
                    taps,
                    1,
                    eps,
                    stream,
                )
            })?;
        }

        // Extract positions 1..block_size for each request into `pred_h [B * K, H]`.
        let pred_row_bytes = k_steps * h * 2;
        let blk_row_bytes = blk * h * 2;
        for b in 0..b_cnt {
            drv.dtod(
                self.pred_h.ptr + (b * pred_row_bytes) as u64,
                self.hidden.ptr + (b * blk_row_bytes + h * 2) as u64,
                pred_row_bytes,
                stream,
            )?;
        }

        // Compute target LM head unary logits [B * K, vocab] -> FP32 -> Top-K.
        if let (Some(c12_ptr), true) = (target_lm_head_c12, total_k <= 4 && h_i % 256 == 0) {
            k.check("df2_lm_head_c12", unsafe {
                (k.bf16_c12_gemv)(
                    self.logits_f32.ptr,
                    self.pred_h.ptr,
                    c12_ptr,
                    total_k,
                    vocab_i,
                    h_i,
                    1,
                    0,
                    stream,
                )
            })?;
        } else {
            k.check("df2_lm_head", unsafe {
                (k.gemm_bf16_ws)(
                    self.logits_bf16.ptr,
                    self.pred_h.ptr,
                    target_lm_head_ptr,
                    total_k,
                    vocab_i,
                    h_i,
                    0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )
            })?;
            k.check("df2_logits_f32", unsafe {
                (k.bf16_to_f32)(
                    self.logits_f32.ptr,
                    self.logits_bf16.ptr,
                    (total_k as i64) * (vocab_i as i64),
                    stream,
                )
            })?;
        }
        if let Some(topk_ws) = k.topk_f32_batched_ws {
            k.check("df2_topk_ws", unsafe {
                topk_ws(
                    self.cand_ids.ptr,
                    self.unary_logits.ptr,
                    self.topk_part_ids_dev.ptr,
                    self.topk_part_vals_dev.ptr,
                    self.logits_f32.ptr,
                    total_k,
                    vocab_i,
                    top_k_i,
                    stream,
                )
            })?;
        } else {
            k.check("df2_topk", unsafe {
                topk_fn(
                    self.cand_ids.ptr,
                    self.unary_logits.ptr,
                    self.logits_f32.ptr,
                    total_k,
                    vocab_i,
                    top_k_i,
                    stream,
                )
            })?;
        }
        // CandidateSelector hidden projection [B * K, rank]
        k.check("df2_sel_h_proj", unsafe {
            (k.gemm_bf16_ws)(
                self.sel_h_proj.ptr,
                self.pred_h.ptr,
                self.w.sel_hidden_proj.ptr,
                total_k,
                rank_i,
                h_i,
                0,
                ws_ptr,
                ws_bytes,
                stream,
            )
        })?;
        // Rank-256 bigram edge scoring [B * K, top_k, top_k]
        k.check("df2_score_edges", unsafe {
            score_edges(
                self.edge_scores.ptr,
                self.w.sel_pred_cb.ptr,
                self.w.sel_succ_cb.ptr,
                self.cand_ids.ptr,
                self.unary_logits.ptr,
                self.sel_h_proj.ptr,
                self.anchors_dev.ptr,
                b_cnt as i32,
                k_steps_i,
                top_k_i,
                rank_i,
                vocab_i,
                stream,
            )
        })?;
        // Markov selector walk (greedy or Gumbel-max) storing exact realized top_k probs
        k.check("df2_selector_walk", unsafe {
            sel_walk(
                self.draft_tokens_dev.ptr,
                self.draft_cand_cnt_dev.ptr,
                self.draft_cand_ids_dev.ptr,
                self.draft_cand_probs_dev.ptr,
                self.edge_scores.ptr,
                self.cand_ids.ptr,
                self.sample_pos_dev.ptr,
                self.temps_dev.ptr,
                self.seeds_dev.ptr,
                b_cnt as i32,
                k_steps_i,
                top_k_i,
                k_steps_i,
                top_k_i,
                stream,
            )
        })?;
        Ok(())
    }

    /// CUDA-graph-cached BS=1 parallel block draft (`B = 1 + K`).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_bs1_graphed(
        &mut self,
        drv: &CudaDriver,
        k: &AikoKernels,
        target_embed_ptr: u64,
        target_lm_head_ptr: u64,
        target_lm_head_c12: Option<u64>,
        ws_ptr: u64,
        ws_bytes: u64,
        ctx_len: usize,
        stream: u64,
    ) -> Result<(), String> {
        let use_graph = std::env::var("AIKO_DFLASH2_GRAPH")
            .ok()
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        if !use_graph {
            return self.draft_block_body(
                drv,
                k,
                target_embed_ptr,
                target_lm_head_ptr,
                target_lm_head_c12,
                ws_ptr,
                ws_bytes,
                self.linear_bt_dev.ptr,
                self.linear_bt_len,
                1,
                stream,
            );
        }
        let ctx_bucket: u8 = if ctx_len <= 2048 {
            0
        } else if ctx_len <= 8192 {
            1
        } else if ctx_len <= 32768 {
            2
        } else {
            3
        };
        if let Some(g) = self.draft_graphs_bs1.get(&ctx_bucket) {
            return g.launch(stream);
        }
        // Warmup once eagerly before capture so cuBLASLt heuristics are cached.
        self.draft_block_body(
            drv,
            k,
            target_embed_ptr,
            target_lm_head_ptr,
            target_lm_head_c12,
            ws_ptr,
            ws_bytes,
            self.linear_bt_dev.ptr,
            self.linear_bt_len,
            1,
            stream,
        )?;
        drv.sync_stream(stream)?;
        drv.begin_capture(stream)?;
        let cap_res = self.draft_block_body(
            drv,
            k,
            target_embed_ptr,
            target_lm_head_ptr,
            target_lm_head_c12,
            ws_ptr,
            ws_bytes,
            self.linear_bt_dev.ptr,
            self.linear_bt_len,
            1,
            stream,
        );
        let g = drv.end_capture_instantiate(stream)?;
        cap_res?;
        g.launch(stream)?;
        self.draft_graphs_bs1.insert(ctx_bucket, g);
        Ok(())
    }
}

#[inline]
fn self_fn<T: Copy>(opt: Option<T>, name: &str) -> Result<T, String> {
    opt.ok_or_else(|| format!("missing DFlash-2 kernel symbol '{name}' in aiko_kernels.dll"))
}
