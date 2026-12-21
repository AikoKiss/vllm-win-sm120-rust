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

AIKO_API int32_t aiko_gdp_prefill_scan(
    void* out_bf16, float* ssm_state_f32, void* records_ws,
    const void* q_norm, const void* k_exp, const void* v_exp,
    const float* g_exp, const float* beta_exp,
    const int32_t* query_start_loc, const int32_t* state_indices,
    const uint8_t* has_init_state,
    int32_t T, int32_t num_seqs, int32_t H, int32_t HV, int32_t V_dim,
    int32_t null_block_id, uint64_t stream);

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

AIKO_API int32_t aiko_sample_filter_f32(
    AikoSampleFilterOut* out_struct, float* ws_max, int32_t* ws_idx,
    const float* logits, int32_t V, float inv_temp, float min_p_logit_cutoff,
    uint64_t stream);

AIKO_API int32_t aiko_argmax_f32(
    int32_t* out_idx, const float* logits, int32_t M, int32_t V, uint64_t stream);

#ifdef __cplusplus
}  /* extern "C" */
#endif
