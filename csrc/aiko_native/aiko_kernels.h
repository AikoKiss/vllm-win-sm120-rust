/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Pure C-ABI CUDA kernel library for the standalone zero-Python Rust engine
 * (`aiko-infer` / `vllm-rust-serve --mode native`).
 *
 * Zero LibTorch, zero PyTorch, zero Python dependencies. Links ONLY cudart + cublasLt.
 */
#pragma once

#include <stdint.h>

#ifdef _WIN32
#ifdef AIKO_KERNELS_EXPORTS
#define AIKO_API __declspec(dllexport)
#else
#define AIKO_API __declspec(dllimport)
#endif
#else
#define AIKO_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Lifecycle & Stream Helpers ---- */
AIKO_API int32_t aiko_init(int32_t device_id);
AIKO_API void aiko_destroy(void);
AIKO_API int32_t aiko_last_error(void);
AIKO_API const char* aiko_last_error_str(void);
AIKO_API int32_t aiko_device_sync(void);
AIKO_API int32_t aiko_l2_persist_set_limit(int32_t device_id, int64_t limit_bytes);
AIKO_API int32_t aiko_l2_persist_set_window(uint64_t stream, uint64_t base_ptr, int64_t num_bytes, int32_t enable);

/* ---- cuBLASLt BF16 & MXFP8 GEMMs (row-major: C[M,N] = A[M,K] @ B[N,K]^T) ---- */
AIKO_API int32_t aiko_gemm_bf16(
    void* out, const void* a, const void* b_nk,
    int32_t M, int32_t N, int32_t K, int32_t out_fp32, uint64_t stream);

AIKO_API int32_t aiko_gemm_bf16_ws(
    void* out, const void* a, const void* b_nk,
    int32_t M, int32_t N, int32_t K, int32_t out_fp32,
    void* workspace, uint64_t workspace_bytes, uint64_t stream);

AIKO_API int32_t aiko_gemm_mxfp8(
    void* out_bf16,
    const uint8_t* a_fp8, const uint8_t* a_sf_swizzled,
    const uint8_t* b_fp8_nk, const uint8_t* b_sf_swizzled,
    int32_t M, int32_t N, int32_t K,
    void* workspace, uint64_t workspace_bytes, uint64_t stream);

/* ---- Load-Time Quantization & Swizzling ---- */
AIKO_API int32_t aiko_quantize_bf16_to_mxfp8_swizzled(
    uint8_t* out_fp8, uint8_t* out_sf_swizzled,
    const void* x_bf16, int32_t M, int32_t K, uint64_t stream);

AIKO_API int32_t aiko_clamped_relu2_mxfp8_quant_swizzled(
    uint8_t* out_fp8, uint8_t* out_sf_swizzled,
    const void* x_bf16, int32_t M, int32_t K, float clamp_scale, uint64_t stream);

/* Quantize BF16 weight [N, K] using checkpoint F32 qscale_weight [N, K/32] -> FP8 E4M3 + swizzled UE8M0 */
AIKO_API int32_t aiko_quantize_weight_with_qscale_mxfp8(
    uint8_t* out_fp8, uint8_t* out_sf_swizzled,
    const void* w_bf16, const float* qscale_f32,
    int32_t N, int32_t K, uint64_t stream);

/* Convert BF16 tensor [N] -> F32 tensor [N] (for a_log, dt_bias, read/write logits) */
AIKO_API int32_t aiko_bf16_to_f32(float* out, const void* in_bf16, int64_t n, uint64_t stream);

AIKO_API int32_t aiko_mxfp4_swizzle_scales(
    uint8_t* out_sf, const uint8_t* in_sf,
    int32_t E, int32_t N, int32_t K_blk, uint64_t stream);

AIKO_API int32_t aiko_bf16_c12_encode(
    uint8_t* out_c12, int32_t* fail_flag, const void* w_bf16,
    int32_t N, int32_t K, uint64_t stream);

/* ---- Fast SM120 Decode GEMVs ---- */
AIKO_API int32_t aiko_gemv_bf16(
    void* out, const void* x_bf16, const void* w_bf16,
    int32_t M, int32_t N, int32_t K, int32_t out_fp32, int32_t persist_l2, uint64_t stream);

AIKO_API int32_t aiko_gemv_mxfp8(
    void* out_bf16, const void* x_bf16,
    const uint8_t* w_fp8, const uint8_t* w_sf_swizzled,
    const void* bias_bf16_or_null,
    int32_t M, int32_t N, int32_t K, float clamp_scale, uint64_t stream);

AIKO_API int32_t aiko_bf16_c12_gemv(
    void* out, const void* x_bf16, const uint8_t* w_c12,
    int32_t M, int32_t N, int32_t K, int32_t out_fp32, int32_t persist_l2, uint64_t stream);

AIKO_API int32_t aiko_bf16_c12_dual_gemv(
    void* out0, void* out1, const void* x_bf16,
    const uint8_t* w0_c12, const uint8_t* w1_c12,
    int32_t M, int32_t N0, int32_t N1, int32_t K,
    int32_t out0_fp32, int32_t out1_fp32, uint64_t stream);

AIKO_API int32_t aiko_bf16_c12_triple_gemv(
    void* out0, void* out1, void* out2, const void* x_bf16,
    const uint8_t* w0_c12, const uint8_t* w1_c12, const uint8_t* w2_c12,
    int32_t M, int32_t N0, int32_t N1, int32_t N2, int32_t K,
    int32_t out0_fp32, int32_t out1_fp32, int32_t out2_fp32, uint64_t stream);

/* ---- Embeddings, Wide Residual & Norms ---- */
AIKO_API int32_t aiko_embed_repeat_wide(
    void* out_streams_bf16, const void* tok_emb_bf16,
    const int32_t* token_ids, int32_t num_tokens, int32_t hidden, int32_t num_streams,
    uint64_t stream);

AIKO_API int32_t aiko_wide_write_read_rms_norm(
    void* new_streams_or_null, void* out1_bf16, void* out2_or_null,
    const void* streams_bf16, const void* update_or_null, const void* extra_or_null,
    const float* write_logit_or_null, const float* retention_logit_or_null, float max_forget,
    const float* read_logit1, const void* weight1_bf16, float eps1,
    const float* read_logit2_or_null, const void* weight2_or_null, float eps2,
    int32_t M, int32_t H, uint64_t stream);

AIKO_API int32_t aiko_rms_norm_bf16(
    void* out_bf16, const void* x_bf16, const void* w_bf16,
    int32_t M, int32_t D, float eps, uint64_t stream);

AIKO_API int32_t aiko_layer_norm_bf16(
    void* out_bf16, const void* x_bf16, const void* w_bf16, const void* b_bf16,
    int32_t M, int32_t D, float eps, uint64_t stream);

AIKO_API int32_t aiko_add_bf16(
    void* out_bf16, const void* a_bf16, const void* b_bf16, int64_t n, uint64_t stream);

AIKO_API int32_t aiko_clamped_relu2_bf16(
    void* out_bf16, const void* x_bf16, int64_t n, float clamp_scale, uint64_t stream);

/* ---- GDP (Gated Delta Product, 3-Householder) ---- */
AIKO_API int32_t aiko_gdp_conv1d_qkv_prep(
    void* q_norm, void* k_exp, void* v_exp,
    const void* conv_state, const void* mixed_qkv, const void* conv_w,
    const int32_t* query_start_loc, const int32_t* state_indices,
    const uint8_t* has_init_state,
    int32_t T, int32_t num_seqs, int32_t H, int32_t HV, int32_t K_dim, int32_t V_dim,
    int32_t Hh, int32_t conv_k, int32_t null_block_id, uint64_t stream);

AIKO_API int32_t aiko_gdp_conv1d_state_write(
    void* conv_state, const void* mixed_qkv,
    const int32_t* query_start_loc, const int32_t* state_indices,
    const uint8_t* has_init_state,
    int32_t num_seqs, int32_t DIM, int32_t conv_k, int32_t null_block_id, uint64_t stream);

AIKO_API int32_t aiko_gdp_gates_expand(
    float* g_exp, float* beta_exp,
    const void* decay_bf16, const void* beta_bf16,
    const float* a_log, const float* dt_bias,
    int32_t T, int32_t H, int32_t Hh, uint64_t stream);

AIKO_API int32_t aiko_gdp_decode(
    void* out_bf16, const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const void* decay_bf16, const void* beta_bf16,
    const float* a_log, const float* dt_bias,
    float* ssm_state_f32, const int32_t* state_indices, const int32_t* query_start_loc,
    int32_t num_seqs, int32_t H, int32_t HV, int32_t V_dim, int32_t Hh,
    int32_t null_block_id, uint64_t stream);

AIKO_API int32_t aiko_gdp_conv1d_state_write_snap(
    void* conv_state, const void* mixed_qkv,
    const int32_t* query_start_loc, const int32_t* state_indices,
    const uint8_t* has_init_state,
    int32_t num_seqs, int32_t DIM, int32_t conv_k, int32_t null_block_id,
    int32_t snap_tok_idx, int32_t snap_slot, uint64_t stream);

AIKO_API int32_t aiko_gdp_prefill_scan(
    void* out_bf16, float* ssm_state_f32, void* records_ws,
    const void* q_norm, const void* k_exp, const void* v_exp,
    const float* g_exp, const float* beta_exp,
    const int32_t* query_start_loc, const int32_t* state_indices,
    const uint8_t* has_init_state,
    int32_t T, int32_t num_seqs, int32_t H, int32_t HV, int32_t V_dim,
    int32_t null_block_id, uint64_t stream);

AIKO_API int32_t aiko_gdp_prefill_scan_snap(
    void* out_bf16, float* ssm_state_f32, void* records_ws,
    const void* q_norm, const void* k_exp, const void* v_exp,
    const float* g_exp, const float* beta_exp,
    const int32_t* query_start_loc, const int32_t* state_indices,
    const uint8_t* has_init_state,
    int32_t T, int32_t num_seqs, int32_t H, int32_t HV, int32_t V_dim,
    int32_t null_block_id, int32_t snap_tok_idx, int32_t snap_slot, uint64_t stream);

AIKO_API int32_t aiko_rmsnorm_gated_silu(
    void* out_bf16, const void* x_bf16, const void* gate_bf16, const void* w_bf16,
    int32_t M, int32_t D, float eps, uint64_t stream);

/* ---- DSA Indexer & SparseMQA (D=256, 528B fp8_ds_mla KV rows) ---- */
AIKO_API int32_t aiko_kv_pack_fp8_ds_mla(
    uint8_t* kv_cache_528b, const void* k_bf16, const void* v_bf16,
    const int32_t* slot_ids, int32_t num_tokens, uint64_t stream);

AIKO_API int32_t aiko_sparse_mqa_fp8_decode(
    void* out_bf16, float* lse_f32, float* partial_out, float* partial_lse,
    const void* q_bf16, const uint8_t* kv_528b, const int32_t* indices,
    const int32_t* topk_len_or_null,
    int32_t num_tokens, int32_t H, int32_t seq_kv, int32_t index_topk,
    float sm_scale, int32_t n_splits, uint64_t stream);

/* Causal dense/indexed FP8 attention for prefill over contiguous seq_kv 528B KV rows */
AIKO_API int32_t aiko_sparse_mqa_fp8_prefill_causal(
    void* out_bf16, const void* q_bf16, const uint8_t* kv_528b,
    const int32_t* q_positions, int32_t num_tokens, int32_t H,
    int32_t seq_kv, float sm_scale, uint64_t stream);

/* Fast 528B FP8 -> BF16 [seq_kv, 512] ([K(256)|V(256)]) workspace dequantizer */
AIKO_API int32_t aiko_kv_dequant_fp8_to_bf16(
    void* out_bf16_512, const uint8_t* kv_528b, int32_t seq_kv, uint64_t stream);

/* Tiled Tensor Core (mma.sync.m16n8k16) causal BF16 MQA prefill over [seq_kv, 512] */
AIKO_API int32_t aiko_mqa_bf16_prefill_causal(
    void* out_bf16, const void* q_bf16, const void* kv_bf16_512,
    int32_t start_pos, int32_t num_tokens, int32_t H,
    int32_t seq_kv, float sm_scale, uint64_t stream);

/* Tiled Tensor Core (mma.sync.m16n8k16) sparse BF16 MQA prefill over topk indices */
AIKO_API int32_t aiko_mqa_bf16_prefill_sparse(
    void* out_bf16, const void* q_bf16, const void* kv_bf16_512,
    const int32_t* topk_indices, int32_t num_tokens, int32_t H,
    int32_t seq_kv, int32_t index_topk, float sm_scale, uint64_t stream);

/* Exact DSA Lightning Indexer kernels (H=4, D=128, 132B FP8 K rows) */
AIKO_API int32_t aiko_indexer_q_quant_scale(
    uint8_t* out_q_fp8, float* out_weights,
    const void* q_bf16, const void* weights_bf16,
    int32_t num_tokens, int32_t n_heads, int32_t w_stride,
    float weights_scale, float amax_floor,
    uint64_t stream);

AIKO_API int32_t aiko_indexer_k_norm_cache(
    uint8_t* idx_k_cache_132b,
    const void* k_bf16, const void* ln_w_bf16, const void* ln_b_bf16,
    const int32_t* slot_ids, int32_t num_tokens, int32_t k_stride,
    float eps, float amax_floor,
    uint64_t stream);

AIKO_API int32_t aiko_indexer_mqa_logits_prefill(
    float* out_scores, const uint8_t* q_fp8, const float* weights_f32,
    const uint8_t* idx_k_cache_132b, const int32_t* row_ends,
    int32_t num_tokens, int32_t score_stride, uint64_t stream);

AIKO_API int32_t aiko_dsa_radix_topk(
    int32_t* out_indices, const float* scores, const int32_t* row_ends,
    int32_t num_rows, int32_t score_stride, int32_t topk, uint64_t stream);

/* ---- Latent MXFP4 MoE ---- */
AIKO_API int32_t aiko_sigmoid_bias_topk(
    float* out_weights, int32_t* out_ids,
    const float* logits_f32, const float* bias_f32,
    int32_t num_tokens, int32_t num_experts, int32_t topk,
    float routed_scale, int32_t bias_on_logits, uint64_t stream);

AIKO_API int32_t aiko_mxfp4_w4a16_moe_clamped_relu2(
    void* out_bf16, void* ws_inter_bf16, const void* a_bf16,
    const uint8_t* w1_fp4, const uint8_t* w1_sf,
    const uint8_t* w2_fp4, const uint8_t* w2_sf,
    const float* topk_weights_f32, const int32_t* topk_ids,
    int32_t M, int32_t N, int32_t K, int32_t E, int32_t topk,
    float clamp_scale, int32_t* meta_ws_or_null, int32_t sf_is_swizzled,
    const void* norm_weight_or_null, float norm_eps, uint64_t stream);

/* SM120a CUTLASS MXFP8 x MXFP4 grouped GEMM MoE prefill (zero-atomic fused gather+norm) */
AIKO_API int32_t aiko_mxfp4_moe_prefill_cutlass_sm120(
    void* out_bf16, const void* a_bf16,
    const uint8_t* w1_fp4, const uint8_t* w1_sf_swiz,
    const uint8_t* w2_fp4, const uint8_t* w2_sf_swiz,
    const float* topk_weights_f32, const int32_t* topk_ids,
    int32_t M, int32_t N, int32_t K, int32_t E, int32_t topk,
    float clamp_scale, const void* norm_weight_or_null, float norm_eps,
    void* cutlass_ws_buf, uint64_t cutlass_ws_bytes,
    int32_t* meta_i32_buf, uint8_t* a_fp8_buf, uint8_t* a_sf_buf,
    void* h_bf16_buf, uint8_t* h_fp8_buf, uint8_t* h_sf_buf,
    uint64_t stream);

/* ---- MTP Fusions & Sampling ---- */
AIKO_API int32_t aiko_megatron_norm_concat(
    void* out_bf16, const void* emb_bf16, const void* hid_bf16,
    const void* we_bf16, const void* wh_bf16,
    int32_t M, int32_t dim, int32_t col_start, int32_t col_end, float eps, uint64_t stream);

AIKO_API int32_t aiko_residual_add_two_rms_norm(
    void* out_bf16, const void* res_bf16, const void* routed_bf16,
    const void* shared_bf16, const void* w_bf16,
    int32_t M, int32_t dim, float eps, uint64_t stream);

/* Fast CUDA-graph-safe causal MQA decode reading pos directly from device memory */
AIKO_API int32_t aiko_sparse_mqa_fp8_decode_causal_devpos(
    void* out_bf16, const void* q_bf16, const uint8_t* kv_528b,
    const int32_t* dev_pos, int32_t H, float sm_scale, uint64_t stream);

/* Lossless GPU-side min_p candidate filter for vocab logits (2,064 B compact output) */
#define AIKO_SAMPLE_FILTER_MAX 256
typedef struct {
  float max_logit;
  int32_t argmax;
  int32_t count;
  int32_t overflow;
  int32_t ids[AIKO_SAMPLE_FILTER_MAX];
  float logits[AIKO_SAMPLE_FILTER_MAX];
} AikoSampleFilterOut;

AIKO_API int32_t aiko_add_rms_norm_bf16(
    void* out_norm_bf16, void* out_res_or_null,
    const void* a_bf16, const void* b_bf16, const void* w_bf16,
    int32_t M, int32_t D, float eps, uint64_t stream);

AIKO_API int32_t aiko_embed_gather_bf16(
    void* out_bf16, const void* tok_emb_bf16,
    const int32_t* token_ids, int32_t M, int32_t H, uint64_t stream);

AIKO_API int32_t aiko_kv_write_bf16(
    void* kv_bf16_512, const void* k_bf16, const void* v_bf16,
    const int32_t* slot_ids, int32_t M, uint64_t stream);

AIKO_API int32_t aiko_mqa_bf16_decode_causal_devpos(
    void* out_bf16, const void* q_bf16, const void* kv_bf16_512,
    const int32_t* dev_pos_arr, int32_t M, int32_t H, float sm_scale, uint64_t stream);

AIKO_API int32_t aiko_sparse_mqa_fp8_verify_causal_devpos(
    void* out_bf16, const void* q_bf16, const uint8_t* kv_528b,
    const int32_t* dev_pos_arr, int32_t M, int32_t H, float sm_scale, uint64_t stream);

AIKO_API int32_t aiko_gdp_conv1d_spec_state_write(
    void* conv_state_slots, const void* mixed_qkv,
    const int32_t* prev_slot_dev, const uint8_t* has_init_dev,
    int32_t M, int32_t DIM, uint64_t stream);

AIKO_API int32_t aiko_gdp_conv1d_spec_qkv_prep_and_write(
    void* q_norm, void* k_exp, void* v_exp,
    void* conv_state_slots, const void* mixed_qkv, const void* conv_w,
    const int32_t* query_start_loc, const int32_t* prev_slot_dev,
    const int32_t* dst_slots_2d, const uint8_t* has_init_dev,
    int32_t num_seqs, int32_t sidx_s0, int32_t H, int32_t V_dim, int32_t Hh,
    int32_t null_block_id, uint64_t stream);

AIKO_API int32_t aiko_gdp_spec_decode(
    void* out_bf16, const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const void* decay_bf16, const void* beta_bf16,
    const float* a_log, const float* dt_bias,
    float* ssm_state_f32, const int32_t* state_indices_2d,
    const int32_t* query_start_loc, const int32_t* num_accepted_dev,
    int32_t num_seqs, int32_t H, int32_t HV, int32_t V_dim, int32_t Hh,
    int32_t sidx_s0, int32_t null_block_id, uint64_t stream);

AIKO_API int32_t aiko_sample_filter_f32(
    AikoSampleFilterOut* out_struct, float* ws_max, int32_t* ws_idx,
    const float* logits, int32_t V, float inv_temp, float min_p_logit_cutoff,
    uint64_t stream);

AIKO_API int32_t aiko_sample_filter_f32_batched(
    AikoSampleFilterOut* out_structs, float* ws_max, int32_t* ws_idx,
    const float* logits, int32_t M, int32_t V, float inv_temp, float min_p_logit_cutoff,
    uint64_t stream);

AIKO_API int32_t aiko_argmax_f32(
    int32_t* out_idx, const float* logits, int32_t M, int32_t V, uint64_t stream);

/* ---- Screened BF16 / INT6 / INT8-g32 / Had1Bit LM Head (100% Lossless) ---- */
AIKO_API int32_t aiko_lm_head_prepare_screen_g32(
    const void* w_bf16, void* w_q8, void* w_scale_g32,
    void* w_res_norm, void* w_q8_norm, int32_t V, int32_t H, uint64_t stream);

AIKO_API int32_t aiko_lm_head_prepare_screen_int6(
    const void* w_bf16, void* w_q6_lo, void* w_q6_hi,
    void* w_scale_g64, void* w_res_norm_int6, int32_t V, int32_t H, uint64_t stream);

AIKO_API int32_t aiko_lm_head_prepare_had1bit(
    const void* w_bf16, void* w_1bit, void* w_alpha,
    int32_t V, int32_t H, uint64_t stream);

AIKO_API int32_t aiko_had1bit_sparse_draft(
    const void* x_bf16, const void* w_bf16,
    const void* w_1bit, const void* w_alpha,
    const void* idx_mapping_i64, const void* allow_sparse_u8,
    const void* temperature_f32, const void* min_p_f32,
    const void* seeds_i64, const void* pos_i64, const void* draft_step_i64,
    void* ws_ub_f32, void* ws_meta_u32,
    void* ws_cand_ids_i32, void* ws_cand_logits_f32,
    void* draft_cand_cnt_i32, void* draft_cand_ids_i32, void* draft_cand_probs_f32,
    void* out_draft_tokens_i64,
    int32_t M, int32_t V, int32_t H, int32_t num_spec,
    int32_t cache_l2, float greedy_delta, float minp_pad, uint64_t stream);

AIKO_API int32_t aiko_screened_lm_head_minp_verify(
    const void* x_bf16, const void* w_bf16,
    const void* w_q8, const void* w_scale_g32, const void* w_res_norm_g32, const void* w_q8_norm_g32,
    const void* w_q6_lo, const void* w_q6_hi, const void* w_scale_g64, const void* w_res_norm_int6,
    const void* expanded_idx_mapping_i32, const void* temperature_f32, const void* min_p_f32,
    const void* seeds_i64, const void* pos_i64, const void* draft_sampled_i32,
    const void* cu_num_logits_i32, const void* idx_mapping_i32, const void* prefill_len_i32,
    int32_t num_spec_steps,
    const void* draft_cand_cnt_i32, const void* draft_cand_ids_i32, const void* draft_cand_probs_f32,
    void* ws_q_dense_f32, int32_t use_block_verif,
    void* ws_ub_f32, void* ws_meta_u32, void* ws_cand_ids_i32, void* ws_cand_logits_f32,
    void* ws_xq8_i8, void* ws_xs_f32, void* ws_xrn_f32,
    void* out_sampled_i64, void* out_num_sampled_i32,
    int32_t M, int32_t num_reqs, int32_t V, int32_t H, uint64_t stream);

AIKO_API int32_t aiko_screened_lm_head_argmax(
    const void* x_bf16, const void* w_bf16,
    const void* w_q8, const void* w_scale_g32, const void* w_res_norm_g32, const void* w_q8_norm_g32,
    const void* w_q6_lo, const void* w_q6_hi, const void* w_scale_g64, const void* w_res_norm_int6,
    void* ws_ub_f32, void* ws_meta_u32, void* ws_cand_ids_i32,
    void* ws_xq8_i8, void* ws_xs_f32, void* ws_xrn_f32,
    void* out_ids_i64, void* out_vals_f32,
    int32_t M, int32_t V, int32_t H, uint64_t stream);

AIKO_API int32_t aiko_mtp_advance_draft_slot(
    void* mtp_ids_i32, void* mtp_pos_i32, void* verify_ids_i32,
    void* draft_pos_i64, void* draft_step_i64, const void* out_draft_tok_i64,
    int32_t step_idx, uint64_t stream);

AIKO_API int32_t aiko_split_qkv_bf16(
    void* q_out, void* k_out, void* v_out, const void* qkv_in,
    int32_t M, int32_t nq, int32_t nk, int32_t nv, uint64_t stream);

AIKO_API int32_t aiko_split_qkv_pack_fp8_kv(
    void* q_out, uint8_t* kv_cache_528b, const void* qkv_in,
    const int32_t* slot_ids, int32_t M, int32_t nq, uint64_t stream);

AIKO_API int32_t aiko_split_qkv_write_bf16_kv(
    void* q_out, void* kv_bf16_512, const void* qkv_in,
    const int32_t* slot_ids, int32_t M, int32_t nq, uint64_t stream);

/* ---- Paged Multi-Sequence Continuous Batching Kernels (block_size = 64) ---- */
AIKO_API int32_t aiko_gather_rows_bf16(
    void* out_bf16, const void* src_bf16, const int32_t* row_indices,
    int32_t num_rows, int32_t dim, uint64_t stream);

AIKO_API int32_t aiko_set_mqa_splits_override(int32_t splits);

AIKO_API int32_t aiko_sparse_mqa_fp8_decode_paged(
    void* out_bf16, const void* q_bf16, const uint8_t* kv_528b,
    const int32_t* tok_seq_ids, const int32_t* dev_pos_arr,
    const int32_t* block_tables, int32_t max_blocks_per_seq,
    const int32_t* topk_indices_or_null, int32_t index_topk,
    int32_t M, int32_t H, float sm_scale, uint64_t stream);

AIKO_API int32_t aiko_mqa_bf16_decode_paged(
    void* out_bf16, const void* q_bf16, const void* kv_bf16_512,
    const int32_t* tok_seq_ids, const int32_t* dev_pos_arr,
    const int32_t* block_tables, int32_t max_blocks_per_seq,
    const int32_t* topk_indices_or_null, int32_t index_topk,
    int32_t M, int32_t H, float sm_scale, uint64_t stream);

AIKO_API int32_t aiko_kv_dequant_fp8_to_bf16_paged(
    void* out_bf16_512, const uint8_t* kv_528b,
    const int32_t* block_table, int32_t seq_kv, uint64_t stream);

AIKO_API int32_t aiko_indexer_mqa_logits_paged(
    float* out_scores, const uint8_t* q_fp8, const float* weights_f32,
    const uint8_t* idx_k_cache_132b, const int32_t* tok_seq_ids,
    const int32_t* row_ends, const int32_t* block_tables,
    int32_t max_blocks_per_seq, int32_t num_tokens, int32_t score_stride,
    uint64_t stream);

AIKO_API int32_t aiko_mtp_advance_draft_slot_batched(
    int32_t* mtp_ids_i32, int32_t* mtp_pos_i32, int32_t* mtp_slots_i32,
    int32_t* verify_ids_i32, int64_t* draft_pos_i64, int64_t* draft_step_i64,
    const int64_t* out_draft_tok_i64, const int32_t* block_tables,
    int32_t max_blocks_per_seq, int32_t num_seqs, int32_t verify_stride,
    int32_t step_idx, uint64_t stream);

AIKO_API int32_t aiko_stage_batch_draft0_from_dev(
    int32_t* verify_ids_i32, const int32_t* dev_b_cnt_or_null, int32_t* mtp_ids_i32,
    const int64_t* out_draft_tok_i64, int32_t b_cnt, int32_t stride,
    uint64_t stream);

/* CUDA-graph-safe row_ends[i] = pos_i32[i] + 1 for sparse long-context solo verify */
AIKO_API int32_t aiko_pos_plus_one(
    int32_t* out_ends, const int32_t* pos_i32, int32_t num_tokens, uint64_t stream);

/* Direct FP8/BF16 sparse Split-KV MMA MQA verify (zero full-KV dequant, graph-safe) */
AIKO_API int32_t aiko_sparse_mqa_fp8_verify_sparse_devpos(
    void* out_bf16, const void* q_bf16, const uint8_t* kv_528b,
    const int32_t* dev_pos_arr, const int32_t* topk_indices,
    int32_t num_tokens, int32_t H, int32_t index_topk, float sm_scale, uint64_t stream);

AIKO_API int32_t aiko_mqa_bf16_verify_sparse_devpos(
    void* out_bf16, const void* q_bf16, const void* kv_bf16_512,
    const int32_t* dev_pos_arr, const int32_t* topk_indices,
    int32_t num_tokens, int32_t H, int32_t index_topk, float sm_scale, uint64_t stream);

/* Exact teacher-forced prompt_logprobs + rank + sorted top-k (k <= 20) */
AIKO_API int32_t aiko_prompt_logprobs_topk_f32(
    float* out_target_lp, int32_t* out_target_rank,
    int32_t* out_top_ids, float* out_top_lps,
    const float* logits_f32, const int32_t* target_ids,
    int32_t B, int32_t V, int32_t top_k, uint64_t stream);

/* Pixtral ViT & multimodal scatter kernels */
AIKO_API int32_t aiko_pixtral_rope_2d_bf16(
    void* q_bf16, void* k_bf16, const float* freqs_cos_sin,
    int32_t N, int32_t H, int32_t D, uint64_t stream);

AIKO_API int32_t aiko_pixtral_attn_bf16(
    void* out_bf16, const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const int32_t* cu_seqlens, int32_t num_imgs, int32_t H, int32_t D, float scale,
    uint64_t stream);

AIKO_API int32_t aiko_pixtral_silu_mul_bf16(
    void* out_bf16, const void* gate_bf16, const void* up_bf16,
    int64_t n, uint64_t stream);

AIKO_API int32_t aiko_pixtral_gelu_tanh_bf16(
    void* out_bf16, const void* in_bf16, int64_t n, uint64_t stream);

AIKO_API int32_t aiko_scatter_mm_embeds_bf16(
    void* streams_bf16, const void* mm_embeds_bf16, const int32_t* tok_indices,
    int32_t n_mm, int32_t dim, int32_t num_streams, uint64_t stream);

/* Vectorized KVBM block compaction/scatter (16B uint4 coalesced copies, 1 CTA/block) */
AIKO_API int32_t aiko_kvbm_transfer_blocks(
    void* staging_contiguous, void* kv_pool,
    const int32_t* block_ids, int32_t num_blocks,
    int64_t block_bytes, int32_t to_staging, uint64_t stream);

/* 100% Lossless INT6-g64 Cauchy-Schwarz Screened Top-K / min_p / DFlash-2 Verify LM Head */
AIKO_API int32_t aiko_screened_lm_head_topk_f32(
    void* out_ids_i32, void* out_vals_f32,
    const void* x_bf16, const void* w_bf16,
    const void* w_q6_lo, const void* w_q6_hi,
    const void* w_scale_g64, const void* w_res_norm_int6,
    void* ws_ub_f32, void* ws_lb_f32,
    void* ws_meta_u32,
    void* ws_part_ids_i32, void* ws_part_vals_f32,
    void* ws_kth_ids_i32, void* ws_kth_vals_f32,
    void* ws_cand_ids_i32, void* ws_cand_vals_f32,
    int32_t M, int32_t V, int32_t H, int32_t K, uint64_t stream);

AIKO_API int32_t aiko_screened_lm_head_minp_filter_f32(
    AikoSampleFilterOut* out_struct,
    const void* x_bf16, const void* w_bf16,
    const void* w_q6_lo, const void* w_q6_hi,
    const void* w_scale_g64, const void* w_res_norm_int6,
    void* ws_ub_f32, void* ws_meta_u32,
    void* ws_cand_ids_i32, void* ws_cand_vals_f32,
    int32_t V, int32_t H, float inv_temp, float min_p_logit_cutoff, uint64_t stream);

AIKO_API int32_t aiko_screened_lm_head_dflash2_verify_f32(
    void* out_emitted, void* out_num_accepted, void* out_total,
    const void* x_bf16, const void* w_bf16,
    const void* w_q6_lo, const void* w_q6_hi,
    const void* w_scale_g64, const void* w_res_norm_int6,
    const void* draft_tokens, const void* draft_cand_cnt,
    const void* draft_cand_ids, const void* draft_cand_probs,
    void* ws_ub_f32, void* ws_meta_u32,
    void* ws_cand_ids_i32, void* ws_cand_vals_f32,
    int32_t K, int32_t draft_stride, int32_t V, int32_t H,
    float temp, float min_p, uint64_t seed, int64_t base_pos, uint64_t stream);

#ifdef __cplusplus
}  /* extern "C" */
#endif
