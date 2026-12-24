// Pure C-ABI SM120/SM89/SM86 CUDA kernels for DFlash-2 Block Speculative Decoding.
// Shared across BOTH NemoChonk-Nano-95B-A7B (K=15, B=16, conv=4, top_k=32, H=3072)
// and Qwen4-35B-A3B (K=7, B=8, conv=2, top_k=16, H=2048).
// ZERO LibTorch / ZERO Python dependencies.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#ifdef _WIN32
#define DFLASH_API __declspec(dllexport)
#else
#define DFLASH_API __attribute__((visibility("default")))
#endif

static inline int32_t df_check(cudaError_t err) {
  return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}

__device__ __forceinline__ float df_warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ uint64_t df_splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

__device__ __forceinline__ float df_u01(uint64_t seed, int64_t pos, int32_t step, int32_t idx) {
  uint64_t h = seed ^ (static_cast<uint64_t>(pos) * 0xd6e8feb86659fd93ULL) ^
               (static_cast<uint64_t>(step) * 0xa24baed4963ee407ULL) ^
               (static_cast<uint64_t>(idx) * 0x9fb21c651e98df25ULL);
  uint64_t r = df_splitmix64(h);
  // Open interval (0, 1) to avoid log(0)
  return (static_cast<double>(r >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

// ---------------------------------------------------------------------------
// 1. DFlash-2 Grouped Dynamic Depthwise Convolution (prepare)
//    x:     [rows, C] BF16
//    delta: [rows, 2, taps, num_groups] BF16
//    base:  [2, taps, C] BF16
//    out:   [rows, C] BF16
// ---------------------------------------------------------------------------
__global__ void k_dflash2_grouped_conv_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ base,
    int32_t rows,
    int32_t C,
    int32_t block_size,
    int32_t group_size,
    int32_t taps,
    int32_t side) {
  const int32_t row = blockIdx.y;
  const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows || c >= C) return;

  const int32_t num_groups = C / group_size;
  const int32_t g = c / group_size;
  const int32_t pos = row % block_size;
  const int64_t delta_row = (static_cast<int64_t>(row) * 2 + side) * taps * num_groups;
  const int64_t base_side = static_cast<int64_t>(side) * taps * C;

  float acc = 0.0f;
  const int32_t max_tap = (pos + 1 < taps) ? (pos + 1) : taps;
  for (int32_t t = 0; t < max_tap; ++t) {
    float coef = __bfloat162float(base[base_side + static_cast<int64_t>(t) * C + c]) +
                 __bfloat162float(delta[delta_row + static_cast<int64_t>(t) * num_groups + g]);
    float xv = __bfloat162float(x[static_cast<int64_t>(row - t) * C + c]);
    acc = fmaf(coef, xv, acc);
  }
  out[static_cast<int64_t>(row) * C + c] = __float2bfloat16(acc);
}

// ---------------------------------------------------------------------------
// 2. Fused DFlash-2 Grouped Conv (finish) + Residual Add + RMSNorm
// ---------------------------------------------------------------------------
__global__ void k_dflash2_conv_residual_norm_bf16(
    __nv_bfloat16* __restrict__ norm_out,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ base,
    const __nv_bfloat16* __restrict__ norm_w,
    int32_t C,
    int32_t block_size,
    int32_t group_size,
    int32_t taps,
    int32_t side,
    float eps) {
  const int32_t row = blockIdx.x;
  const int32_t tid = threadIdx.x;
  const int32_t num_groups = C / group_size;
  const int32_t pos = row % block_size;
  const int32_t max_tap = (pos + 1 < taps) ? (pos + 1) : taps;
  const int64_t delta_row = (static_cast<int64_t>(row) * 2 + side) * taps * num_groups;
  const int64_t base_side = static_cast<int64_t>(side) * taps * C;

  float sq_sum = 0.0f;
  for (int32_t c = tid; c < C; c += blockDim.x) {
    const int32_t g = c / group_size;
    float acc = 0.0f;
    for (int32_t t = 0; t < max_tap; ++t) {
      float coef = __bfloat162float(base[base_side + static_cast<int64_t>(t) * C + c]) +
                   __bfloat162float(delta[delta_row + static_cast<int64_t>(t) * num_groups + g]);
      float xv = __bfloat162float(x[static_cast<int64_t>(row - t) * C + c]);
      acc = fmaf(coef, xv, acc);
    }
    float conv_bf = __bfloat162float(__float2bfloat16(acc));
    float res_v = __bfloat162float(residual[static_cast<int64_t>(row) * C + c]);
    float updated = __bfloat162float(__float2bfloat16(res_v + conv_bf));
    residual[static_cast<int64_t>(row) * C + c] = __float2bfloat16(updated);
    sq_sum = fmaf(updated, updated, sq_sum);
  }
  __shared__ float smem[32];
  float wsum = df_warp_sum(sq_sum);
  if ((tid & 31) == 0) smem[tid >> 5] = wsum;
  __syncthreads();
  float tot = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0f;
  if (tid < 32) {
    tot = df_warp_sum(tot);
    if (tid == 0) smem[0] = rsqrtf(tot / static_cast<float>(C) + eps);
  }
  __syncthreads();
  const float inv_rms = smem[0];
  for (int32_t c = tid; c < C; c += blockDim.x) {
    float v = __bfloat162float(residual[static_cast<int64_t>(row) * C + c]);
    float w = __bfloat162float(norm_w[c]);
    norm_out[static_cast<int64_t>(row) * C + c] = __float2bfloat16(v * inv_rms * w);
  }
}

// ---------------------------------------------------------------------------
// 3. QK RMSNorm + Optional NeoX RoPE + Paged KV Store (head_dim == 128)
//    kv_cache_k/v: [total_slots, n_kv_heads, head_dim] BF16
// ---------------------------------------------------------------------------
__global__ void k_dflash2_store_kv_bf16(
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ slots,
    int32_t rows,
    int32_t n_kv_heads,
    int32_t head_dim,
    float rope_theta,
    int32_t use_rope,
    float eps) {
  const int32_t row = blockIdx.x;
  const int32_t h = blockIdx.y;
  if (row >= rows || h >= n_kv_heads) return;
  const int32_t slot = slots[row];
  if (slot < 0) return;
  const int32_t d = threadIdx.x; // blockDim.x == head_dim (128)
  const int64_t src_off = (static_cast<int64_t>(row) * n_kv_heads + h) * head_dim;
  const int64_t dst_off = (static_cast<int64_t>(slot) * n_kv_heads + h) * head_dim;

  // Store V verbatim
  v_cache[dst_off + d] = v_in[src_off + d];

  // RMSNorm K
  float kv = __bfloat162float(k_in[src_off + d]);
  __shared__ float smem[4];
  float sq = df_warp_sum(kv * kv);
  if ((d & 31) == 0) smem[d >> 5] = sq;
  __syncthreads();
  float tot = (d < (head_dim >> 5)) ? smem[d] : 0.0f;
  if (d < 32) {
    tot = df_warp_sum(tot);
    if (d == 0) smem[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
  }
  __syncthreads();
  float normed = __bfloat162float(__float2bfloat16(kv * smem[0] * __bfloat162float(k_norm_w[d])));

  __shared__ float kbuf[128];
  kbuf[d] = normed;
  __syncthreads();
  if (use_rope) {
    const int32_t half = head_dim >> 1;
    const int32_t pair = (d < half) ? (d + half) : (d - half);
    const int32_t rc = (d < half) ? d : (d - half);
    const float freq = powf(rope_theta, -2.0f * static_cast<float>(rc) / static_cast<float>(head_dim));
    const float ang = static_cast<float>(positions[row]) * freq;
    const float cs = cosf(ang);
    const float sn = sinf(ang);
    const float other = kbuf[pair];
    normed = (d < half) ? (normed * cs - other * sn) : (normed * cs + other * sn);
  }
  k_cache[dst_off + d] = __float2bfloat16(normed);
}

// ---------------------------------------------------------------------------
// 4. DFlash-2 Parallel Block GQA Attention (head_dim == 128, 1 warp/block)
//    Zero __syncthreads() in the KV loop: each lane owns 4 dims
//    (d0=lane, d1=lane+32, d2=lane+64, d3=lane+96) keeping both halves of each
//    NeoX RoPE pair resident in registers.
//    K/V: paged [num_blocks * 64, n_kv_heads, 128] BF16
//    block_table: [max_blocks_per_seq] per req
//    Supports `is_causal`, `sliding_window`, and `use_rope`.
// ---------------------------------------------------------------------------
__global__ void k_dflash2_gqa_attn_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ tok_seq,
    const int32_t* __restrict__ ctx_lens,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t sliding_window,
    int32_t is_causal,
    float rope_theta,
    int32_t use_rope,
    float eps,
    float scale,
    int32_t q_stride_elems) {
  (void)head_dim;
  const int32_t q_row = blockIdx.x;
  const int32_t qh = blockIdx.y;
  const int32_t lane = threadIdx.x; // 0..31 (1 warp)
  const int32_t seq_idx = tok_seq[q_row];
  const int32_t q_pos = positions[q_row];
  if (q_pos < 0 || seq_idx < 0) return;

  const int32_t kv_h = qh / (n_q_heads / n_kv_heads);
  const int64_t q_src = static_cast<int64_t>(q_row) * q_stride_elems + static_cast<int64_t>(qh) * 128;
  const int64_t q_off = (static_cast<int64_t>(q_row) * n_q_heads + qh) * 128;

  const int32_t d0 = lane << 2;
  const uint2 qr = __ldg(reinterpret_cast<const uint2*>(q_in + q_src) + lane);
  const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qr);
  const float2 qf0 = __bfloat1622float2(qp[0]);
  const float2 qf1 = __bfloat1622float2(qp[1]);
  float q0 = qf0.x, q1 = qf0.y, q2 = qf1.x, q3 = qf1.y;

  // Warp-only RMSNorm (zero shared mem, zero __syncthreads)
  float sq = df_warp_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
  const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);
  const uint2 wr = __ldg(reinterpret_cast<const uint2*>(q_norm_w) + lane);
  const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wr);
  const float2 wf0 = __bfloat1622float2(wp[0]);
  const float2 wf1 = __bfloat1622float2(wp[1]);
  q0 = __bfloat162float(__float2bfloat16(q0 * inv_rms * wf0.x));
  q1 = __bfloat162float(__float2bfloat16(q1 * inv_rms * wf0.y));
  q2 = __bfloat162float(__float2bfloat16(q2 * inv_rms * wf1.x));
  q3 = __bfloat162float(__float2bfloat16(q3 * inv_rms * wf1.y));

  // In-register NeoX RoPE via warp shuffle (lane ^ 16 holds d ^ 64!).
  if (use_rope) {
    const float p0 = __shfl_xor_sync(0xffffffffu, q0, 16);
    const float p1 = __shfl_xor_sync(0xffffffffu, q1, 16);
    const float p2 = __shfl_xor_sync(0xffffffffu, q2, 16);
    const float p3 = __shfl_xor_sync(0xffffffffu, q3, 16);
    const int32_t rc = (lane & 15) << 2;
    const float sign = (lane < 16) ? -1.0f : 1.0f;
    const float a0 = static_cast<float>(q_pos) * powf(rope_theta, -2.0f * static_cast<float>(rc + 0) * (1.0f / 128.0f));
    const float a1 = static_cast<float>(q_pos) * powf(rope_theta, -2.0f * static_cast<float>(rc + 1) * (1.0f / 128.0f));
    const float a2 = static_cast<float>(q_pos) * powf(rope_theta, -2.0f * static_cast<float>(rc + 2) * (1.0f / 128.0f));
    const float a3 = static_cast<float>(q_pos) * powf(rope_theta, -2.0f * static_cast<float>(rc + 3) * (1.0f / 128.0f));
    q0 = fmaf(sign * p0, sinf(a0), q0 * cosf(a0));
    q1 = fmaf(sign * p1, sinf(a1), q1 * cosf(a1));
    q2 = fmaf(sign * p2, sinf(a2), q2 * cosf(a2));
    q3 = fmaf(sign * p3, sinf(a3), q3 * cosf(a3));
  }

  const int32_t base_ctx = ctx_lens[seq_idx];
  const int32_t k_end = is_causal ? (q_pos + 1) : (base_ctx + block_size);
  int32_t k_start = 0;
  if (sliding_window > 0 && k_end > sliding_window) {
    int32_t sw_lo = (is_causal ? q_pos : (base_ctx + block_size - 1)) - sliding_window + 1;
    if (sw_lo > k_start) k_start = sw_lo;
  }
  const int32_t* bt = block_tables + static_cast<int64_t>(seq_idx) * max_blocks_per_seq;

  float m_i = -1e30f;
  float l_i = 0.0f;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  // Fully coalesced uint2 warp-stride loop (256 B/row = 2 cache lines, zero __syncthreads)!
  for (int32_t kp = k_start; kp < k_end; ++kp) {
    const int32_t pb = __ldg(bt + (kp >> 6));
    const int32_t slot = (pb << 6) | (kp & 63);
    const int64_t kv_off = (static_cast<int64_t>(slot) * n_kv_heads + kv_h) * 128;
    const uint2 kr = __ldg(reinterpret_cast<const uint2*>(k_cache + kv_off) + lane);
    const __nv_bfloat162* kp2 = reinterpret_cast<const __nv_bfloat162*>(&kr);
    const float2 kf0 = __bfloat1622float2(kp2[0]);
    const float2 kf1 = __bfloat1622float2(kp2[1]);
    const float dot = df_warp_sum(fmaf(q0, kf0.x, fmaf(q1, kf0.y, fmaf(q2, kf1.x, q3 * kf1.y))));
    const float score = dot * scale;
    const float new_m = fmaxf(m_i, score);
    const float p_old = expf(m_i - new_m);
    const float p_new = expf(score - new_m);
    const uint2 vr = __ldg(reinterpret_cast<const uint2*>(v_cache + kv_off) + lane);
    const __nv_bfloat162* vp2 = reinterpret_cast<const __nv_bfloat162*>(&vr);
    const float2 vf0 = __bfloat1622float2(vp2[0]);
    const float2 vf1 = __bfloat1622float2(vp2[1]);
    acc0 = fmaf(vf0.x, p_new, acc0 * p_old);
    acc1 = fmaf(vf0.y, p_new, acc1 * p_old);
    acc2 = fmaf(vf1.x, p_new, acc2 * p_old);
    acc3 = fmaf(vf1.y, p_new, acc3 * p_old);
    l_i = fmaf(l_i, p_old, p_new);
    m_i = new_m;
  }
  const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  __nv_bfloat162 op[2];
  op[0] = __floats2bfloat162_rn(acc0 * inv_l, acc1 * inv_l);
  op[1] = __floats2bfloat162_rn(acc2 * inv_l, acc3 * inv_l);
  *reinterpret_cast<uint2*>(out + q_off + d0) = *reinterpret_cast<const uint2*>(op);
}

// ---------------------------------------------------------------------------
// 4b. High-Throughput Split-K + GQA Head-Shared DFlash-2 Attention (head_dim == 128)
//     1 CTA per (q_row, kv_h, split) with `gqa` warps (`gqa <= 8`).
//     Cooperatively stages TILE_KV=8 K & V rows in SMEM via coalesced loads so all
//     `gqa` Q heads share every K/V read (8x fewer HBM/L2 loads on Qwen4, 188-SM saturation!).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_dflash2_gqa_attn_split_bf16(
    __nv_bfloat16* __restrict__ out,         // used when n_splits == 1
    float* __restrict__ split_o,             // [total_q, n_q_heads, n_splits, 128] FP32
    float* __restrict__ split_ml,            // [total_q, n_q_heads, n_splits, 2] FP32
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ tok_seq,
    const int32_t* __restrict__ ctx_lens,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t block_size,
    int32_t sliding_window,
    int32_t is_causal,
    float rope_theta,
    int32_t use_rope,
    float eps,
    float scale,
    int32_t q_stride_elems,
    int32_t n_splits) {
  const int32_t q_row = blockIdx.x;
  const int32_t kv_h = blockIdx.y;
  const int32_t sp = blockIdx.z;
  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gqa = n_q_heads / n_kv_heads;
  const int32_t qh = kv_h * gqa + warp;
  const int32_t seq_idx = tok_seq[q_row];
  const int32_t q_pos = positions[q_row];
  if (q_pos < 0 || seq_idx < 0) return;

  const int32_t base_ctx = ctx_lens[seq_idx];
  const int32_t k_end = is_causal ? (q_pos + 1) : (base_ctx + block_size);
  int32_t k_start = 0;
  if (sliding_window > 0 && k_end > sliding_window) {
    int32_t sw_lo = (is_causal ? q_pos : (base_ctx + block_size - 1)) - sliding_window + 1;
    if (sw_lo > k_start) k_start = sw_lo;
  }
  const int32_t total_kv = k_end - k_start;
  const int32_t chunk = (total_kv + n_splits - 1) / n_splits;
  const int32_t sp_start = k_start + sp * chunk;
  const int32_t sp_end = (sp_start + chunk < k_end) ? (sp_start + chunk) : k_end;

  const int64_t q_src = static_cast<int64_t>(q_row) * q_stride_elems + static_cast<int64_t>(qh) * 128;
  const int64_t q_off = (static_cast<int64_t>(q_row) * n_q_heads + qh) * 128;
  const int32_t d0 = lane << 2;

  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
  if (warp < gqa) {
    const uint2 qr = __ldg(reinterpret_cast<const uint2*>(q_in + q_src) + lane);
    const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qr);
    const float2 qf0 = __bfloat1622float2(qp[0]);
    const float2 qf1 = __bfloat1622float2(qp[1]);
    q0 = qf0.x; q1 = qf0.y; q2 = qf1.x; q3 = qf1.y;
    const float sq = df_warp_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);
    const uint2 wr = __ldg(reinterpret_cast<const uint2*>(q_norm_w) + lane);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wr);
    const float2 wf0 = __bfloat1622float2(wp[0]);
    const float2 wf1 = __bfloat1622float2(wp[1]);
    q0 = __bfloat162float(__float2bfloat16(q0 * inv_rms * wf0.x));
    q1 = __bfloat162float(__float2bfloat16(q1 * inv_rms * wf0.y));
    q2 = __bfloat162float(__float2bfloat16(q2 * inv_rms * wf1.x));
    q3 = __bfloat162float(__float2bfloat16(q3 * inv_rms * wf1.y));
    if (use_rope) {
      const float p0 = __shfl_xor_sync(0xffffffffu, q0, 16);
      const float p1 = __shfl_xor_sync(0xffffffffu, q1, 16);
      const float p2 = __shfl_xor_sync(0xffffffffu, q2, 16);
      const float p3 = __shfl_xor_sync(0xffffffffu, q3, 16);
      const int32_t rc = (lane & 15) << 2;
      const float sign = (lane < 16) ? -1.0f : 1.0f;
      const float a0 = static_cast<float>(q_pos) * powf(rope_theta, -2.0f * static_cast<float>(rc + 0) * (1.0f / 128.0f));
      const float a1 = static_cast<float>(q_pos) * powf(rope_theta, -2.0f * static_cast<float>(rc + 1) * (1.0f / 128.0f));
      const float a2 = static_cast<float>(q_pos) * powf(rope_theta, -2.0f * static_cast<float>(rc + 2) * (1.0f / 128.0f));
      const float a3 = static_cast<float>(q_pos) * powf(rope_theta, -2.0f * static_cast<float>(rc + 3) * (1.0f / 128.0f));
      q0 = fmaf(sign * p0, sinf(a0), q0 * cosf(a0));
      q1 = fmaf(sign * p1, sinf(a1), q1 * cosf(a1));
      q2 = fmaf(sign * p2, sinf(a2), q2 * cosf(a2));
      q3 = fmaf(sign * p3, sinf(a3), q3 * cosf(a3));
    }
  }

  float m_i = -1e30f;
  float l_i = 0.0f;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  constexpr int32_t TILE_KV = 8;
  __shared__ __nv_bfloat16 sK[TILE_KV][128];
  __shared__ __nv_bfloat16 sV[TILE_KV][128];
  const int32_t* bt = block_tables + static_cast<int64_t>(seq_idx) * max_blocks_per_seq;
  const int32_t n_thr = blockDim.x;

  for (int32_t kp0 = sp_start; kp0 < sp_end; kp0 += TILE_KV) {
    const int32_t t_cnt = (kp0 + TILE_KV <= sp_end) ? TILE_KV : (sp_end - kp0);
    // Cooperative uint4 loads (8 BF16/thread -> 128 loads cover 8 * 128 BF16!).
    for (int32_t idx = tid; idx < t_cnt * 16; idx += n_thr) {
      const int32_t r = idx >> 4;
      const int32_t c8 = idx & 15;
      const int32_t kp = kp0 + r;
      const int32_t pb = __ldg(bt + (kp >> 6));
      const int32_t slot = (pb << 6) | (kp & 63);
      const int64_t kv_off = (static_cast<int64_t>(slot) * n_kv_heads + kv_h) * 128;
      *reinterpret_cast<uint4*>(&sK[r][c8 << 3]) = __ldg(reinterpret_cast<const uint4*>(k_cache + kv_off) + c8);
      *reinterpret_cast<uint4*>(&sV[r][c8 << 3]) = __ldg(reinterpret_cast<const uint4*>(v_cache + kv_off) + c8);
    }
    __syncthreads();
    if (warp < gqa) {
#pragma unroll
      for (int32_t r = 0; r < TILE_KV; ++r) {
        if (r >= t_cnt) break;
        const uint2 kr = *reinterpret_cast<const uint2*>(&sK[r][d0]);
        const __nv_bfloat162* kp2 = reinterpret_cast<const __nv_bfloat162*>(&kr);
        const float2 kf0 = __bfloat1622float2(kp2[0]);
        const float2 kf1 = __bfloat1622float2(kp2[1]);
        const float dot = df_warp_sum(fmaf(q0, kf0.x, fmaf(q1, kf0.y, fmaf(q2, kf1.x, q3 * kf1.y))));
        const float score = dot * scale;
        const float new_m = fmaxf(m_i, score);
        const float p_old = expf(m_i - new_m);
        const float p_new = expf(score - new_m);
        const uint2 vr = *reinterpret_cast<const uint2*>(&sV[r][d0]);
        const __nv_bfloat162* vp2 = reinterpret_cast<const __nv_bfloat162*>(&vr);
        const float2 vf0 = __bfloat1622float2(vp2[0]);
        const float2 vf1 = __bfloat1622float2(vp2[1]);
        acc0 = fmaf(vf0.x, p_new, acc0 * p_old);
        acc1 = fmaf(vf0.y, p_new, acc1 * p_old);
        acc2 = fmaf(vf1.x, p_new, acc2 * p_old);
        acc3 = fmaf(vf1.y, p_new, acc3 * p_old);
        l_i = fmaf(l_i, p_old, p_new);
        m_i = new_m;
      }
    }
    __syncthreads();
  }

  if (warp >= gqa) return;
  if (n_splits == 1) {
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    __nv_bfloat162 op[2];
    op[0] = __floats2bfloat162_rn(acc0 * inv_l, acc1 * inv_l);
    op[1] = __floats2bfloat162_rn(acc2 * inv_l, acc3 * inv_l);
    *reinterpret_cast<uint2*>(out + q_off + d0) = *reinterpret_cast<const uint2*>(op);
  } else {
    const int64_t sp_base = ((static_cast<int64_t>(q_row) * n_q_heads + qh) * n_splits + sp);
    float* dst_o = split_o + sp_base * 128 + d0;
    *reinterpret_cast<float4*>(dst_o) = make_float4(acc0, acc1, acc2, acc3);
    if (lane == 0) {
      split_ml[sp_base * 2 + 0] = m_i;
      split_ml[sp_base * 2 + 1] = l_i;
    }
  }
}

__global__ void k_dflash2_gqa_split_reduce_bf16(
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ split_o,
    const float* __restrict__ split_ml,
    const int32_t* __restrict__ positions,
    int32_t n_q_heads,
    int32_t n_splits) {
  const int32_t q_row = blockIdx.x;
  const int32_t qh = blockIdx.y;
  const int32_t lane = threadIdx.x; // 32 threads -> 4 dims/lane = 128 dims
  if (positions[q_row] < 0) return;

  const int64_t head_base = (static_cast<int64_t>(q_row) * n_q_heads + qh) * n_splits;
  float g_max = -1e30f;
  for (int32_t sp = 0; sp < n_splits; ++sp) {
    const float l = split_ml[(head_base + sp) * 2 + 1];
    if (l > 0.0f) {
      g_max = fmaxf(g_max, split_ml[(head_base + sp) * 2 + 0]);
    }
  }
  float g_l = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  const int32_t d0 = lane << 2;
  for (int32_t sp = 0; sp < n_splits; ++sp) {
    const float m = split_ml[(head_base + sp) * 2 + 0];
    const float l = split_ml[(head_base + sp) * 2 + 1];
    if (l > 0.0f) {
      const float w = expf(m - g_max);
      const float4 v = *reinterpret_cast<const float4*>(split_o + (head_base + sp) * 128 + d0);
      a0 = fmaf(v.x, w, a0);
      a1 = fmaf(v.y, w, a1);
      a2 = fmaf(v.z, w, a2);
      a3 = fmaf(v.w, w, a3);
      g_l = fmaf(l, w, g_l);
    }
  }
  const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
  __nv_bfloat162 op[2];
  op[0] = __floats2bfloat162_rn(a0 * inv_l, a1 * inv_l);
  op[1] = __floats2bfloat162_rn(a2 * inv_l, a3 * inv_l);
  const int64_t q_off = (static_cast<int64_t>(q_row) * n_q_heads + qh) * 128;
  *reinterpret_cast<uint2*>(out + q_off + d0) = *reinterpret_cast<const uint2*>(op);
}

// ---------------------------------------------------------------------------
// 5. DFlash-2 Bigram Candidate Edge Scoring (rank <= 256, top_k <= 32)
//    edge_scores: [B * steps, top_k, top_k] FP32
// ---------------------------------------------------------------------------
__global__ void k_dflash2_score_edges_f32(
    float* __restrict__ edge_scores,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ unary_logits,
    const __nv_bfloat16* __restrict__ h_proj,
    const int32_t* __restrict__ anchors,
    int32_t steps,
    int32_t top_k,
    int32_t rank,
    int32_t vocab_size) {
  const int32_t flat = blockIdx.x; // 0 .. B * steps - 1
  const int32_t req = flat / steps;
  const int32_t step = flat % steps;
  const int32_t p = blockIdx.y; // 0 .. top_k - 1
  const int32_t c = blockIdx.z; // 0 .. top_k - 1
  if (p >= top_k || c >= top_k) return;

  int32_t prev_tok = 0;
  if (step == 0) {
    prev_tok = anchors[req];
    if (prev_tok < 0) prev_tok = 0;
    if (prev_tok >= vocab_size) prev_tok = vocab_size - 1;
  } else {
    prev_tok = cand_ids[(flat - 1) * top_k + p];
  }
  const int32_t cur_tok = cand_ids[flat * top_k + c];
  const int64_t p_off = static_cast<int64_t>(prev_tok) * rank;
  const int64_t c_off = static_cast<int64_t>(cur_tok) * rank;
  const int64_t h_off = static_cast<int64_t>(flat) * rank;

  float sum = 0.0f;
  if (rank == 256) {
    const uint4 pv = __ldg(reinterpret_cast<const uint4*>(pred_cb + p_off) + threadIdx.x);
    const uint4 hv = __ldg(reinterpret_cast<const uint4*>(h_proj + h_off) + threadIdx.x);
    const uint4 sv = __ldg(reinterpret_cast<const uint4*>(succ_cb + c_off) + threadIdx.x);
    const __nv_bfloat162* pp = reinterpret_cast<const __nv_bfloat162*>(&pv);
    const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&hv);
    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fp = __bfloat1622float2(pp[j]);
      const float2 fh = __bfloat1622float2(hp[j]);
      const float2 fs = __bfloat1622float2(sp[j]);
      sum = fmaf(fp.x * fh.x, fs.x, fmaf(fp.y * fh.y, fs.y, sum));
    }
  } else {
    for (int32_t r = threadIdx.x; r < rank; r += 32) {
      float pv = __bfloat162float(pred_cb[p_off + r]);
      float hv = __bfloat162float(h_proj[h_off + r]);
      float sv = __bfloat162float(succ_cb[c_off + r]);
      sum = fmaf(pv * hv, sv, sum);
    }
  }
  sum = df_warp_sum(sum);
  if (threadIdx.x == 0) {
    const float u = unary_logits[flat * top_k + c];
    edge_scores[(static_cast<int64_t>(flat) * top_k + p) * top_k + c] = u + sum;
  }
}

// ---------------------------------------------------------------------------
// 6. DFlash-2 Markov Selector Walk (1 warp per request)
//    Writes `draft_tokens[req * steps + s]` AND exact realized proposal probs
//    into `draft_cand_cnt/ids/probs` for lossless block rejection sampling!
// ---------------------------------------------------------------------------
__global__ void k_dflash2_selector_walk(
    int32_t* __restrict__ draft_tokens,
    int32_t* __restrict__ draft_cand_cnt,
    int32_t* __restrict__ draft_cand_ids,
    float* __restrict__ draft_cand_probs,
    const float* __restrict__ edge_scores,
    const int32_t* __restrict__ cand_ids,
    const int32_t* __restrict__ sample_pos,
    const float* __restrict__ temps,
    const uint64_t* __restrict__ seeds,
    int32_t steps,
    int32_t top_k,
    int32_t max_spec_k,
    int32_t draft_cand_stride) {
  const int32_t req = blockIdx.x;
  const int32_t lane = threadIdx.x; // 0..31
  const float temp = temps[req];
  const uint64_t seed = seeds[req];
  const bool greedy = (temp <= 0.0f);

  int32_t prev = 0;
  for (int32_t s = 0; s < steps; ++s) {
    const int32_t flat = req * steps + s;
    const int64_t s_base = (static_cast<int64_t>(flat) * top_k + prev) * top_k;
    const float raw = (lane < top_k) ? edge_scores[s_base + lane] : -1e30f;

    // Max logit across top_k for stable softmax & Gumbel-max
    float mx = raw;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));

    float noisy = raw;
    if (!greedy && lane < top_k) {
      float u = df_u01(seed, static_cast<int64_t>(sample_pos[flat]) - 1, s, lane);
      float g = -logf(-logf(u));
      noisy = raw + g * temp;
    } else if (lane >= top_k) {
      noisy = -1e30f;
    }

    // Argmax across warp
    float best_v = noisy;
    int32_t best_i = lane;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
      int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
      if (ov > best_v || (ov == best_v && oi < best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }

    // Realized proposal probabilities (exact softmax over top_k candidates)
    float ex = (!greedy && lane < top_k) ? expf((raw - mx) / temp) : (lane == best_i ? 1.0f : 0.0f);
    float sum_ex = df_warp_sum(ex);
    const int64_t dc_row = static_cast<int64_t>(req) * max_spec_k + s;
    if (lane < top_k) {
      draft_cand_ids[dc_row * draft_cand_stride + lane] = cand_ids[flat * top_k + lane];
      draft_cand_probs[dc_row * draft_cand_stride + lane] = (sum_ex > 0.0f) ? (ex / sum_ex) : 0.0f;
    }
    if (lane == 0) {
      draft_cand_cnt[dc_row] = top_k;
      draft_tokens[flat] = cand_ids[flat * top_k + best_i];
    }
    prev = best_i;
  }
}

extern "C" {

DFLASH_API int32_t aiko_dflash2_grouped_conv_bf16(
    void* out, const void* x, const void* delta, const void* base,
    int32_t rows, int32_t C, int32_t block_size, int32_t group_size,
    int32_t taps, int32_t side, uint64_t stream) {
  if (rows <= 0 || C <= 0) return 0;
  dim3 block(256);
  dim3 grid((C + 255) / 256, rows);
  k_dflash2_grouped_conv_bf16<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(out),
      static_cast<const __nv_bfloat16*>(x),
      static_cast<const __nv_bfloat16*>(delta),
      static_cast<const __nv_bfloat16*>(base),
      rows, C, block_size, group_size, taps, side);
  return df_check(cudaGetLastError());
}

DFLASH_API int32_t aiko_dflash2_conv_residual_norm_bf16(
    void* norm_out, void* residual, const void* x, const void* delta,
    const void* base, const void* norm_w,
    int32_t rows, int32_t C, int32_t block_size, int32_t group_size,
    int32_t taps, int32_t side, float eps, uint64_t stream) {
  if (rows <= 0 || C <= 0) return 0;
  k_dflash2_conv_residual_norm_bf16<<<rows, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(norm_out),
      static_cast<__nv_bfloat16*>(residual),
      static_cast<const __nv_bfloat16*>(x),
      static_cast<const __nv_bfloat16*>(delta),
      static_cast<const __nv_bfloat16*>(base),
      static_cast<const __nv_bfloat16*>(norm_w),
      C, block_size, group_size, taps, side, eps);
  return df_check(cudaGetLastError());
}

DFLASH_API int32_t aiko_dflash2_store_kv_bf16(
    void* k_cache, void* v_cache, const void* k_in, const void* v_in,
    const void* k_norm_w, const void* positions, const void* slots,
    int32_t rows, int32_t n_kv_heads, int32_t head_dim,
    float rope_theta, int32_t use_rope, float eps, uint64_t stream) {
  if (rows <= 0) return 0;
  dim3 grid(rows, n_kv_heads);
  k_dflash2_store_kv_bf16<<<grid, head_dim, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(k_cache),
      static_cast<__nv_bfloat16*>(v_cache),
      static_cast<const __nv_bfloat16*>(k_in),
      static_cast<const __nv_bfloat16*>(v_in),
      static_cast<const __nv_bfloat16*>(k_norm_w),
      static_cast<const int32_t*>(positions),
      static_cast<const int32_t*>(slots),
      rows, n_kv_heads, head_dim, rope_theta, use_rope, eps);
  return df_check(cudaGetLastError());
}

DFLASH_API int32_t aiko_dflash2_gqa_attn_bf16(
    void* out, const void* q_in, const void* q_norm_w,
    const void* k_cache, const void* v_cache,
    const void* positions, const void* tok_seq, const void* ctx_lens,
    const void* block_tables, int32_t max_blocks_per_seq,
    int32_t total_q, int32_t n_q_heads, int32_t n_kv_heads, int32_t head_dim,
    int32_t block_size, int32_t sliding_window, int32_t is_causal,
    float rope_theta, int32_t use_rope, float eps, float scale, uint64_t stream) {
  if (total_q <= 0) return 0;
  if (head_dim != 128) return static_cast<int32_t>(cudaErrorInvalidValue);
  dim3 grid(total_q, n_q_heads);
  k_dflash2_gqa_attn_bf16<<<grid, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(out),
      static_cast<const __nv_bfloat16*>(q_in),
      static_cast<const __nv_bfloat16*>(q_norm_w),
      static_cast<const __nv_bfloat16*>(k_cache),
      static_cast<const __nv_bfloat16*>(v_cache),
      static_cast<const int32_t*>(positions),
      static_cast<const int32_t*>(tok_seq),
      static_cast<const int32_t*>(ctx_lens),
      static_cast<const int32_t*>(block_tables),
      max_blocks_per_seq, n_q_heads, n_kv_heads, head_dim,
      block_size, sliding_window, is_causal, rope_theta, use_rope, eps, scale,
      n_q_heads * head_dim);
  return df_check(cudaGetLastError());
}

DFLASH_API int32_t aiko_dflash2_gqa_attn_strided_q_bf16(
    void* out, const void* q_in, int32_t q_stride_elems, const void* q_norm_w,
    const void* k_cache, const void* v_cache,
    const void* positions, const void* tok_seq, const void* ctx_lens,
    const void* block_tables, int32_t max_blocks_per_seq,
    int32_t total_q, int32_t n_q_heads, int32_t n_kv_heads, int32_t head_dim,
    int32_t block_size, int32_t sliding_window, int32_t is_causal,
    float rope_theta, int32_t use_rope, float eps, float scale, uint64_t stream) {
  if (total_q <= 0) return 0;
  if (head_dim != 128) return static_cast<int32_t>(cudaErrorInvalidValue);
  dim3 grid(total_q, n_q_heads);
  k_dflash2_gqa_attn_bf16<<<grid, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(out),
      static_cast<const __nv_bfloat16*>(q_in),
      static_cast<const __nv_bfloat16*>(q_norm_w),
      static_cast<const __nv_bfloat16*>(k_cache),
      static_cast<const __nv_bfloat16*>(v_cache),
      static_cast<const int32_t*>(positions),
      static_cast<const int32_t*>(tok_seq),
      static_cast<const int32_t*>(ctx_lens),
      static_cast<const int32_t*>(block_tables),
      max_blocks_per_seq, n_q_heads, n_kv_heads, head_dim,
      block_size, sliding_window, is_causal, rope_theta, use_rope, eps, scale,
      q_stride_elems);
  return df_check(cudaGetLastError());
}

DFLASH_API int32_t aiko_dflash2_gqa_attn_split_bf16(
    void* out, void* split_o, void* split_ml,
    const void* q_in, int32_t q_stride_elems, const void* q_norm_w,
    const void* k_cache, const void* v_cache,
    const void* positions, const void* tok_seq, const void* ctx_lens,
    const void* block_tables, int32_t max_blocks_per_seq,
    int32_t total_q, int32_t n_q_heads, int32_t n_kv_heads, int32_t head_dim,
    int32_t block_size, int32_t sliding_window, int32_t is_causal,
    float rope_theta, int32_t use_rope, float eps, float scale,
    int32_t n_splits, uint64_t stream) {
  if (total_q <= 0) return 0;
  if (head_dim != 128) return static_cast<int32_t>(cudaErrorInvalidValue);
  const int32_t gqa = n_q_heads / n_kv_heads;
  if (gqa < 1 || gqa > 8 || (n_q_heads % n_kv_heads) != 0) {
    return aiko_dflash2_gqa_attn_strided_q_bf16(
        out, q_in, q_stride_elems, q_norm_w, k_cache, v_cache,
        positions, tok_seq, ctx_lens, block_tables, max_blocks_per_seq,
        total_q, n_q_heads, n_kv_heads, head_dim, block_size, sliding_window,
        is_causal, rope_theta, use_rope, eps, scale, stream);
  }
  const int32_t splits = (n_splits <= 1 || split_o == nullptr || split_ml == nullptr) ? 1 : n_splits;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  dim3 grid(total_q, n_kv_heads, splits);
  k_dflash2_gqa_attn_split_bf16<<<grid, gqa * 32, 0, st>>>(
      static_cast<__nv_bfloat16*>(out),
      static_cast<float*>(split_o),
      static_cast<float*>(split_ml),
      static_cast<const __nv_bfloat16*>(q_in),
      static_cast<const __nv_bfloat16*>(q_norm_w),
      static_cast<const __nv_bfloat16*>(k_cache),
      static_cast<const __nv_bfloat16*>(v_cache),
      static_cast<const int32_t*>(positions),
      static_cast<const int32_t*>(tok_seq),
      static_cast<const int32_t*>(ctx_lens),
      static_cast<const int32_t*>(block_tables),
      max_blocks_per_seq, n_q_heads, n_kv_heads,
      block_size, sliding_window, is_causal, rope_theta, use_rope, eps, scale,
      q_stride_elems, splits);
  if (splits > 1) {
    dim3 rgrid(total_q, n_q_heads);
    k_dflash2_gqa_split_reduce_bf16<<<rgrid, 32, 0, st>>>(
        static_cast<__nv_bfloat16*>(out),
        static_cast<const float*>(split_o),
        static_cast<const float*>(split_ml),
        static_cast<const int32_t*>(positions),
        n_q_heads, splits);
  }
  return df_check(cudaGetLastError());
}

DFLASH_API int32_t aiko_dflash2_score_edges_f32(
    void* edge_scores, const void* pred_cb, const void* succ_cb,
    const void* cand_ids, const void* unary_logits, const void* h_proj,
    const void* anchors, int32_t B, int32_t steps, int32_t top_k,
    int32_t rank, int32_t vocab_size, uint64_t stream) {
  if (B <= 0 || steps <= 0) return 0;
  dim3 grid(B * steps, top_k, top_k);
  k_dflash2_score_edges_f32<<<grid, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<float*>(edge_scores),
      static_cast<const __nv_bfloat16*>(pred_cb),
      static_cast<const __nv_bfloat16*>(succ_cb),
      static_cast<const int32_t*>(cand_ids),
      static_cast<const float*>(unary_logits),
      static_cast<const __nv_bfloat16*>(h_proj),
      static_cast<const int32_t*>(anchors),
      steps, top_k, rank, vocab_size);
  return df_check(cudaGetLastError());
}

DFLASH_API int32_t aiko_dflash2_selector_walk(
    void* draft_tokens, void* draft_cand_cnt, void* draft_cand_ids, void* draft_cand_probs,
    const void* edge_scores, const void* cand_ids, const void* sample_pos,
    const void* temps, const void* seeds,
    int32_t B, int32_t steps, int32_t top_k, int32_t max_spec_k,
    int32_t draft_cand_stride, uint64_t stream) {
  if (B <= 0 || steps <= 0) return 0;
  k_dflash2_selector_walk<<<B, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<int32_t*>(draft_tokens),
      static_cast<int32_t*>(draft_cand_cnt),
      static_cast<int32_t*>(draft_cand_ids),
      static_cast<float*>(draft_cand_probs),
      static_cast<const float*>(edge_scores),
      static_cast<const int32_t*>(cand_ids),
      static_cast<const int32_t*>(sample_pos),
      static_cast<const float*>(temps),
      static_cast<const uint64_t*>(seeds),
      steps, top_k, max_spec_k, draft_cand_stride);
  return df_check(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 7. Fast Exact Batched Top-K Selection over FP32 Logits (top_k <= 32)
//    - `k_topk_f32_split_stage1`: 16-way Split-V (`<<<rows, 16>>>`, `BLOCK=512`).
//      When chunk_len <= 16384 (covers vocab <= 262,144!), each thread loads up
//      to 32 floats via coalesced `float4` ONCE into registers and tracks a
//      32-bit `used` mask for pure-register warp/block extraction (ZERO extra
//      VRAM/L2 reads!).
//    - `k_topk_f32_split_stage2`: 1-warp exact merge over `16 * top_k <= 512`.
// ---------------------------------------------------------------------------
constexpr int32_t DF_TOPK_SPLITS = 16;

__global__ void k_topk_f32_split_stage1(
    int32_t* __restrict__ part_ids,
    float* __restrict__ part_vals,
    const float* __restrict__ logits,
    int32_t vocab,
    int32_t top_k) {
  const int32_t row = blockIdx.x;
  const int32_t split = blockIdx.y;
  const int32_t tid = threadIdx.x;
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  constexpr int32_t BLOCK = 512;

  const int32_t chunk = ((vocab + DF_TOPK_SPLITS - 1) / DF_TOPK_SPLITS + 3) & ~3;
  const int32_t lo = split * chunk;
  const int32_t hi = (lo + chunk < vocab) ? (lo + chunk) : vocab;
  const int32_t len = hi - lo;
  const float* src = logits + static_cast<int64_t>(row) * vocab;
  int32_t* dst_i = part_ids + (static_cast<int64_t>(row) * DF_TOPK_SPLITS + split) * top_k;
  float* dst_v = part_vals + (static_cast<int64_t>(row) * DF_TOPK_SPLITS + split) * top_k;

  __shared__ float sm_val[BLOCK / 32];
  __shared__ int32_t sm_idx[BLOCK / 32];

  if (len <= 0) {
    if (tid < top_k) {
      dst_i[tid] = 0;
      dst_v[tid] = -1e30f;
    }
    return;
  }

  // Fast path: 1-pass coalesced float4 load into 32 registers per thread!
  if (len <= BLOCK * 32 && ((len & 3) == 0 || len <= BLOCK * 32 - 4)) {
    float rv[32];
    int32_t ri[32];
    int32_t n_local = 0;
    const bool aligned = ((reinterpret_cast<uintptr_t>(src + lo) & 15u) == 0u);
    if (aligned) {
      const int32_t n_vec = len >> 2;
      const float4* src4 = reinterpret_cast<const float4*>(src + lo);
      for (int32_t vi = tid; vi < n_vec; vi += BLOCK) {
        const float4 v4 = src4[vi];
        const int32_t base = lo + (vi << 2);
        rv[n_local] = v4.x; ri[n_local] = base;     ++n_local;
        rv[n_local] = v4.y; ri[n_local] = base + 1; ++n_local;
        rv[n_local] = v4.z; ri[n_local] = base + 2; ++n_local;
        rv[n_local] = v4.w; ri[n_local] = base + 3; ++n_local;
      }
      for (int32_t i = lo + (n_vec << 2) + tid; i < hi; i += BLOCK) {
        rv[n_local] = src[i]; ri[n_local] = i; ++n_local;
      }
    } else {
      for (int32_t i = lo + tid; i < hi; i += BLOCK) {
        rv[n_local] = src[i]; ri[n_local] = i; ++n_local;
      }
    }

    __shared__ int32_t s_win_i;
    for (int32_t k = 0; k < top_k; ++k) {
      float best_v = -1e30f;
      int32_t best_i = 0;
      int32_t best_slot = -1;
      for (int32_t s = 0; s < n_local; ++s) {
        const float v = rv[s];
        const int32_t idx = ri[s];
        if (v > best_v || (v == best_v && idx < best_i)) {
          best_v = v;
          best_i = idx;
          best_slot = s;
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
          best_v = ov;
          best_i = oi;
        }
      }
      if (lane == 0) {
        sm_val[warp] = best_v;
        sm_idx[warp] = best_i;
      }
      __syncthreads();
      if (tid == 0) {
        float gv = sm_val[0];
        int32_t gi = sm_idx[0];
        for (int w = 1; w < BLOCK / 32; ++w) {
          if (sm_val[w] > gv || (sm_val[w] == gv && sm_idx[w] < gi)) {
            gv = sm_val[w];
            gi = sm_idx[w];
          }
        }
        s_win_i = gi;
        dst_i[k] = gi;
        dst_v[k] = gv;
      }
      __syncthreads();
      if (best_slot >= 0 && ri[best_slot] == s_win_i) {
        rv[best_slot] = -1e31f;
      }
    }
    return;
  }

  // Generic fallback for vocab > 262,144 (exact, unrolled).
  __shared__ int32_t chosen_ids[32];
  for (int32_t k = 0; k < top_k; ++k) {
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int32_t i = lo + tid; i < hi; i += BLOCK) {
      float v = src[i];
      if (v > best_v || (v == best_v && i < best_i)) {
        bool skip = false;
        for (int32_t p = 0; p < k; ++p) {
          if (chosen_ids[p] == i) { skip = true; break; }
        }
        if (!skip) { best_v = v; best_i = i; }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
      int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
      if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { sm_val[warp] = best_v; sm_idx[warp] = best_i; }
    __syncthreads();
    if (tid == 0) {
      float gv = sm_val[0];
      int32_t gi = sm_idx[0];
      for (int w = 1; w < BLOCK / 32; ++w) {
        if (sm_val[w] > gv || (sm_val[w] == gv && sm_idx[w] < gi)) { gv = sm_val[w]; gi = sm_idx[w]; }
      }
      chosen_ids[k] = gi;
      dst_i[k] = gi;
      dst_v[k] = gv;
    }
    __syncthreads();
  }
}

__global__ void k_topk_f32_split_stage2(
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    const int32_t* __restrict__ part_ids,
    const float* __restrict__ part_vals,
    int32_t top_k) {
  const int32_t row = blockIdx.x;
  const int32_t lane = threadIdx.x; // 0..31
  const int32_t total = DF_TOPK_SPLITS * top_k; // <= 512
  const int32_t* si = part_ids + static_cast<int64_t>(row) * total;
  const float* sv = part_vals + static_cast<int64_t>(row) * total;

  // Each lane holds up to 16 candidates in registers (512 / 32 = 16).
  float rv[16];
  int32_t ri[16];
  int32_t n = 0;
  for (int32_t j = lane; j < total; j += 32) {
    rv[n] = sv[j];
    ri[n] = si[j];
    ++n;
  }
  for (int32_t k = 0; k < top_k; ++k) {
    float best_v = -1e30f;
    int32_t best_i = 0;
    int32_t best_slot = -1;
    for (int32_t s = 0; s < n; ++s) {
      const float v = rv[s];
      const int32_t idx = ri[s];
      if (v > best_v || (v == best_v && idx < best_i)) {
        best_v = v;
        best_i = idx;
        best_slot = s;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
      int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
      if (ov > best_v || (ov == best_v && oi < best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      out_ids[static_cast<int64_t>(row) * top_k + k] = best_i;
      out_vals[static_cast<int64_t>(row) * top_k + k] = best_v;
    }
    if (best_slot >= 0 && ri[best_slot] == best_i) {
      rv[best_slot] = -1e31f;
    }
  }
}

__global__ void k_topk_f32_batched(
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    const float* __restrict__ logits,
    int32_t vocab,
    int32_t top_k) {
  const int32_t row = blockIdx.x;
  const int32_t tid = threadIdx.x;
  const float* src = logits + static_cast<int64_t>(row) * vocab;

  constexpr int32_t BLOCK = 512;
  __shared__ float sm_val[BLOCK / 32];
  __shared__ int32_t sm_idx[BLOCK / 32];
  __shared__ int32_t chosen_ids[32];

  for (int32_t k = 0; k < top_k; ++k) {
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int32_t i = tid; i < vocab; i += BLOCK) {
      float v = src[i];
      if (v > best_v) {
        bool skip = false;
        for (int32_t p = 0; p < k; ++p) {
          if (chosen_ids[p] == i) { skip = true; break; }
        }
        if (!skip) {
          best_v = v;
          best_i = i;
        }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
      int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
      if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if ((tid & 31) == 0) { sm_val[tid >> 5] = best_v; sm_idx[tid >> 5] = best_i; }
    __syncthreads();
    if (tid == 0) {
      float gv = sm_val[0];
      int32_t gi = sm_idx[0];
      for (int w = 1; w < BLOCK / 32; ++w) {
        if (sm_val[w] > gv || (sm_val[w] == gv && sm_idx[w] < gi)) {
          gv = sm_val[w];
          gi = sm_idx[w];
        }
      }
      chosen_ids[k] = gi;
      out_ids[static_cast<int64_t>(row) * top_k + k] = gi;
      out_vals[static_cast<int64_t>(row) * top_k + k] = gv;
    }
    __syncthreads();
  }
}

DFLASH_API int32_t aiko_topk_f32_batched_ws(
    void* out_ids, void* out_vals, void* part_ids, void* part_vals,
    const void* logits, int32_t rows, int32_t vocab, int32_t top_k, uint64_t stream) {
  if (rows <= 0 || top_k <= 0) return 0;
  if (top_k > 32) top_k = 32;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  dim3 grid1(rows, DF_TOPK_SPLITS);
  k_topk_f32_split_stage1<<<grid1, 512, 0, st>>>(
      static_cast<int32_t*>(part_ids),
      static_cast<float*>(part_vals),
      static_cast<const float*>(logits),
      vocab, top_k);
  cudaError_t e1 = cudaGetLastError();
  if (e1 != cudaSuccess) return static_cast<int32_t>(e1);
  k_topk_f32_split_stage2<<<rows, 32, 0, st>>>(
      static_cast<int32_t*>(out_ids),
      static_cast<float*>(out_vals),
      static_cast<const int32_t*>(part_ids),
      static_cast<const float*>(part_vals),
      top_k);
  return df_check(cudaGetLastError());
}

DFLASH_API int32_t aiko_topk_f32_batched(
    void* out_ids, void* out_vals, const void* logits,
    int32_t rows, int32_t vocab, int32_t top_k, uint64_t stream) {
  if (rows <= 0 || top_k <= 0) return 0;
  if (top_k > 32) top_k = 32;
  k_topk_f32_batched<<<rows, 512, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<int32_t*>(out_ids),
      static_cast<float*>(out_vals),
      static_cast<const float*>(logits),
      vocab, top_k);
  return df_check(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 8. Exact Lossless DFlash-2 Block Rejection Sampler (PARALLEL M-block stats!)
//    - `k_dflash2_verify_stats_f32<<<M, 512>>>`: parallel vectorized float4
//      max/argmax/(sum_p) across ALL M = K + 1 rows simultaneously.
//    - `k_dflash2_verify_decide_f32<<<1, 512>>>`: exact greedy (0 extra VRAM
//      reads!) OR exact temp + min_p rejection + 1-row Gumbel-max sample.
//    - `k_dflash2_verify_topk_sample_f32<<<1, 32>>>`: exact lossless
//      temp + min_p + top_k + top_p rejection sampling over sorted [M, top_k]
//      target logits produced by `aiko_topk_f32_batched_ws`.
// ---------------------------------------------------------------------------
__global__ void k_dflash2_verify_stats_f32(
    float* __restrict__ out_zmax,
    int32_t* __restrict__ out_argmax,
    float* __restrict__ out_sum_p,
    const float* __restrict__ target_logits, // [M, V] FP32
    int32_t V,
    float inv_t,
    float min_p,
    float log_mp,
    int32_t need_sum_p) {
  constexpr int32_t BLOCK = 512;
  const int32_t s = blockIdx.x;
  const int32_t tid = threadIdx.x;
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const float* row = target_logits + static_cast<int64_t>(s) * V;

  __shared__ float sm_val[BLOCK / 32];
  __shared__ int32_t sm_idx[BLOCK / 32];
  __shared__ float s_zmax;

  float lmax = -1e30f;
  int32_t lidx = 0;
  const bool aligned = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
  if (aligned) {
    const int32_t n_vec = V >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int32_t vi = tid; vi < n_vec; vi += BLOCK) {
      const float4 v4 = row4[vi];
      const int32_t base = vi << 2;
      if (v4.x > lmax || (v4.x == lmax && base < lidx)) { lmax = v4.x; lidx = base; }
      if (v4.y > lmax || (v4.y == lmax && base + 1 < lidx)) { lmax = v4.y; lidx = base + 1; }
      if (v4.z > lmax || (v4.z == lmax && base + 2 < lidx)) { lmax = v4.z; lidx = base + 2; }
      if (v4.w > lmax || (v4.w == lmax && base + 3 < lidx)) { lmax = v4.w; lidx = base + 3; }
    }
    for (int32_t i = (n_vec << 2) + tid; i < V; i += BLOCK) {
      float z = row[i];
      if (z > lmax || (z == lmax && i < lidx)) { lmax = z; lidx = i; }
    }
  } else {
    for (int32_t i = tid; i < V; i += BLOCK) {
      float z = row[i];
      if (z > lmax || (z == lmax && i < lidx)) { lmax = z; lidx = i; }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, lmax, off);
    int32_t oi = __shfl_xor_sync(0xffffffffu, lidx, off);
    if (ov > lmax || (ov == lmax && oi < lidx)) { lmax = ov; lidx = oi; }
  }
  if (lane == 0) { sm_val[warp] = lmax; sm_idx[warp] = lidx; }
  __syncthreads();
  if (tid == 0) {
    float gv = sm_val[0];
    int32_t gi = sm_idx[0];
    for (int w = 1; w < BLOCK / 32; ++w) {
      if (sm_val[w] > gv || (sm_val[w] == gv && sm_idx[w] < gi)) { gv = sm_val[w]; gi = sm_idx[w]; }
    }
    s_zmax = gv;
    out_zmax[s] = gv;
    out_argmax[s] = gi;
  }
  if (!need_sum_p) return;
  __syncthreads();
  const float zmax = s_zmax;
  const float cutoff = (min_p > 0.0f) ? (zmax + log_mp) : -1e30f;
  float lsum = 0.0f;
  if (aligned) {
    const int32_t n_vec = V >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int32_t vi = tid; vi < n_vec; vi += BLOCK) {
      const float4 v4 = row4[vi];
      if (v4.x >= cutoff) lsum += expf((v4.x - zmax) * inv_t);
      if (v4.y >= cutoff) lsum += expf((v4.y - zmax) * inv_t);
      if (v4.z >= cutoff) lsum += expf((v4.z - zmax) * inv_t);
      if (v4.w >= cutoff) lsum += expf((v4.w - zmax) * inv_t);
    }
    for (int32_t i = (n_vec << 2) + tid; i < V; i += BLOCK) {
      float z = row[i];
      if (z >= cutoff) lsum += expf((z - zmax) * inv_t);
    }
  } else {
    for (int32_t i = tid; i < V; i += BLOCK) {
      float z = row[i];
      if (z >= cutoff) lsum += expf((z - zmax) * inv_t);
    }
  }
  lsum = df_warp_sum(lsum);
  if (lane == 0) sm_val[warp] = lsum;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
    for (int w = 0; w < BLOCK / 32; ++w) tot += sm_val[w];
    out_sum_p[s] = (tot > 0.0f) ? tot : 1.0f;
  }
}

__global__ void k_dflash2_verify_decide_f32(
    int32_t* __restrict__ out_emitted,
    int32_t* __restrict__ out_num_accepted,
    int32_t* __restrict__ out_total,
    const float* __restrict__ zmax_arr,
    const int32_t* __restrict__ argmax_arr,
    const float* __restrict__ sum_p_arr,
    const float* __restrict__ target_logits,
    const int32_t* __restrict__ draft_tokens,
    const int32_t* __restrict__ draft_cand_cnt,
    const int32_t* __restrict__ draft_cand_ids,
    const float* __restrict__ draft_cand_probs,
    int32_t K,
    int32_t draft_stride,
    int32_t V,
    float temp,
    float min_p,
    uint64_t seed,
    int64_t base_pos) {
  constexpr int32_t BLOCK = 512;
  const int32_t tid = threadIdx.x;
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const bool greedy = (temp <= 0.0f);

  if (greedy) {
    if (tid == 0) {
      int32_t acc = 0;
      for (int32_t s = 0; s <= K; ++s) {
        const int32_t gi = argmax_arr[s];
        out_emitted[s] = gi;
        if (s < K && gi == draft_tokens[s]) {
          ++acc;
        } else {
          *out_num_accepted = acc;
          *out_total = s + 1;
          return;
        }
      }
    }
    return;
  }

  const float inv_t = 1.0f / temp;
  const float log_mp = (min_p > 0.0f) ? logf(min_p) : -1e30f;

  __shared__ float sm_val[BLOCK / 32];
  __shared__ int32_t sm_idx[BLOCK / 32];
  __shared__ int32_t s_stop_s;
  __shared__ int32_t s_acc;
  __shared__ int32_t s_cand_cnt;
  __shared__ int32_t s_cand_ids[64];
  __shared__ float s_cand_probs[64];

  if (tid == 0) {
    int32_t acc = 0;
    int32_t stop_s = K;
    for (int32_t s = 0; s < K; ++s) {
      const int32_t d_tok = draft_tokens[s];
      const float zmax = zmax_arr[s];
      const float sum_p = sum_p_arr[s];
      const float cutoff = (min_p > 0.0f) ? (zmax + log_mp) : -1e30f;
      const float* row = target_logits + static_cast<int64_t>(s) * V;
      const float zd = (d_tok >= 0 && d_tok < V) ? row[d_tok] : -1e30f;
      const float pd = (zd >= cutoff) ? (expf((zd - zmax) * inv_t) / sum_p) : 0.0f;

      int32_t cnt = draft_cand_cnt[s];
      if (cnt < 0) cnt = 0;
      if (cnt > 64) cnt = 64;
      if (cnt > draft_stride) cnt = draft_stride;
      float qd = 0.0f;
      const int64_t base_c = static_cast<int64_t>(s) * draft_stride;
      for (int32_t j = 0; j < cnt; ++j) {
        if (draft_cand_ids[base_c + j] == d_tok) {
          qd = draft_cand_probs[base_c + j];
          break;
        }
      }
      const float alpha = (pd > 0.0f && qd > 0.0f) ? fminf(1.0f, pd / qd) : 0.0f;
      const float u = df_u01(seed, base_pos + s, 0, 1);
      if (u < alpha) {
        out_emitted[s] = d_tok;
        ++acc;
      } else {
        stop_s = s;
        break;
      }
    }
    s_stop_s = stop_s;
    s_acc = acc;
    if (stop_s < K) {
      int32_t cnt = draft_cand_cnt[stop_s];
      if (cnt < 0) cnt = 0;
      if (cnt > 64) cnt = 64;
      if (cnt > draft_stride) cnt = draft_stride;
      s_cand_cnt = cnt;
    } else {
      s_cand_cnt = 0;
    }
  }
  __syncthreads();

  const int32_t s = s_stop_s;
  const int32_t qcnt = s_cand_cnt;
  if (qcnt > 0) {
    const int64_t base_c = static_cast<int64_t>(s) * draft_stride;
    for (int32_t j = tid; j < qcnt; j += BLOCK) {
      s_cand_ids[j] = draft_cand_ids[base_c + j];
      s_cand_probs[j] = draft_cand_probs[base_c + j];
    }
    __syncthreads();
  }

  const float* row = target_logits + static_cast<int64_t>(s) * V;
  const float zmax = zmax_arr[s];
  const float inv_sum_p = 1.0f / sum_p_arr[s];
  const float cutoff = (min_p > 0.0f) ? (zmax + log_mp) : -1e30f;

  float best_g = -1e30f;
  int32_t best_id = 0;
  for (int32_t i = tid; i < V; i += BLOCK) {
    float z = row[i];
    if (z < cutoff) continue;
    float p = expf((z - zmax) * inv_t) * inv_sum_p;
    if (qcnt > 0) {
      float q = 0.0f;
      for (int32_t j = 0; j < qcnt; ++j) {
        if (s_cand_ids[j] == i) { q = s_cand_probs[j]; break; }
      }
      p -= q;
    }
    if (p > 0.0f) {
      float u = df_u01(seed, base_pos + s, 1, i);
      float g = logf(p) - logf(-logf(u));
      if (g > best_g) { best_g = g; best_id = i; }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, best_g, off);
    int32_t oi = __shfl_xor_sync(0xffffffffu, best_id, off);
    if (ov > best_g || (ov == best_g && oi < best_id)) { best_g = ov; best_id = oi; }
  }
  if (lane == 0) { sm_val[warp] = best_g; sm_idx[warp] = best_id; }
  __syncthreads();
  if (tid == 0) {
    float gv = sm_val[0];
    int32_t gi = sm_idx[0];
    for (int w = 1; w < BLOCK / 32; ++w) {
      if (sm_val[w] > gv || (sm_val[w] == gv && sm_idx[w] < gi)) { gv = sm_val[w]; gi = sm_idx[w]; }
    }
    if (gv <= -1e29f) gi = argmax_arr[s];
    out_emitted[s] = gi;
    *out_num_accepted = s_acc;
    *out_total = s + 1;
  }
}

// Exact lossless rejection sampler over sorted [K+1, top_k] target logits (top_k <= 32)
// supporting temp + min_p + top_k + top_p (used by Qwen4 temp=1.0, top_p=0.95, top_k=20).
__global__ void k_dflash2_verify_topk_sample_f32(
    int32_t* __restrict__ out_emitted,
    int32_t* __restrict__ out_num_accepted,
    int32_t* __restrict__ out_total,
    const int32_t* __restrict__ ver_ids,   // [K + 1, top_k] sorted desc
    const float* __restrict__ ver_vals,    // [K + 1, top_k] sorted desc
    const int32_t* __restrict__ draft_tokens,
    const int32_t* __restrict__ draft_cand_cnt,
    const int32_t* __restrict__ draft_cand_ids,
    const float* __restrict__ draft_cand_probs,
    int32_t K,
    int32_t top_k,
    int32_t draft_stride,
    float temp,
    float min_p,
    float top_p,
    uint64_t seed,
    int64_t base_pos) {
  const int32_t lane = threadIdx.x; // 0..31 (1 warp)
  const bool greedy = (temp <= 0.0f);
  const float inv_t = greedy ? 1.0f : (1.0f / temp);
  const float log_mp = (!greedy && min_p > 0.0f) ? logf(min_p) : -1e30f;

  int32_t acc = 0;
  for (int32_t s = 0; s <= K; ++s) {
    const int32_t* row_i = ver_ids + static_cast<int64_t>(s) * top_k;
    const float* row_v = ver_vals + static_cast<int64_t>(s) * top_k;
    const int32_t tok_id = (lane < top_k) ? row_i[lane] : -1;
    const float tok_z = (lane < top_k) ? row_v[lane] : -1e30f;
    const int32_t argmax_id = __shfl_sync(0xffffffffu, tok_id, 0);
    const int32_t d_tok = (s < K) ? draft_tokens[s] : -1;

    if (greedy) {
      if (lane == 0) out_emitted[s] = argmax_id;
      if (s < K && argmax_id == d_tok) {
        ++acc;
        continue;
      }
      if (lane == 0) {
        *out_num_accepted = acc;
        *out_total = s + 1;
      }
      return;
    }

    // 1. Exact softmax over min_p ∩ top_k support.
    const float zmax = __shfl_sync(0xffffffffu, tok_z, 0);
    const float cutoff = (min_p > 0.0f) ? (zmax + log_mp) : -1e30f;
    float w = (lane < top_k && tok_z >= cutoff) ? expf((tok_z - zmax) * inv_t) : 0.0f;
    float sum_w = df_warp_sum(w);
    float p = (sum_w > 0.0f) ? (w / sum_w) : 0.0f;

    // 2. Exact top_p nucleus truncation (always keep rank 0).
    if (top_p > 0.0f && top_p < 1.0f) {
      // Inclusive warp scan of p (lane 0 is highest prob since ver_vals is sorted desc).
      float inc = p;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        float prev = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= off) inc += prev;
      }
      float excl = inc - p;
      bool keep = (lane == 0) || (lane < top_k && excl < top_p);
      if (!keep) p = 0.0f;
      float sum_nuc = df_warp_sum(p);
      p = (sum_nuc > 0.0f) ? (p / sum_nuc) : 0.0f;
    }

    // 3. Look up proposal q(x) for each surviving target token (top_k <= 32, draft_cnt <= 32).
    float q_lane = 0.0f;
    float q_d = 0.0f;
    if (s < K) {
      int32_t cnt = draft_cand_cnt[s];
      if (cnt < 0) cnt = 0;
      if (cnt > draft_stride) cnt = draft_stride;
      const int64_t base_c = static_cast<int64_t>(s) * draft_stride;
      for (int32_t j = 0; j < cnt; ++j) {
        const int32_t cid = draft_cand_ids[base_c + j];
        const float cp = draft_cand_probs[base_c + j];
        if (cid == tok_id) q_lane = cp;
        if (cid == d_tok) q_d = cp;
      }
      float p_d = df_warp_sum((tok_id == d_tok) ? p : 0.0f);
      float alpha = (p_d > 0.0f && q_d > 0.0f) ? fminf(1.0f, p_d / q_d) : 0.0f;
      float u = df_u01(seed, base_pos + s, 0, 1);
      if (u < alpha) {
        if (lane == 0) out_emitted[s] = d_tok;
        ++acc;
        continue;
      }
    }

    // 4. Reject or bonus: exact Gumbel-max over max(0, p - q) (bonus has q_lane == 0).
    float res_p = (lane < top_k) ? (p - q_lane) : 0.0f;
    float g = -1e30f;
    if (res_p > 0.0f) {
      float u = df_u01(seed, base_pos + s, 1, tok_id);
      g = logf(res_p) - logf(-logf(u));
    }
    int32_t best_id = tok_id;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, g, off);
      int32_t oi = __shfl_xor_sync(0xffffffffu, best_id, off);
      if (ov > g || (ov == g && oi < best_id)) { g = ov; best_id = oi; }
    }
    if (lane == 0) {
      if (g <= -1e29f) best_id = argmax_id;
      out_emitted[s] = best_id;
      *out_num_accepted = acc;
      *out_total = s + 1;
    }
    return;
  }
}

__global__ void k_dflash2_verify_sample_f32(
    int32_t* __restrict__ out_emitted,
    int32_t* __restrict__ out_num_accepted,
    int32_t* __restrict__ out_total,
    const float* __restrict__ target_logits, // [K + 1, V] FP32
    const int32_t* __restrict__ draft_tokens, // [K]
    const int32_t* __restrict__ draft_cand_cnt, // [K]
    const int32_t* __restrict__ draft_cand_ids, // [K, draft_stride]
    const float* __restrict__ draft_cand_probs, // [K, draft_stride]
    int32_t K,
    int32_t draft_stride,
    int32_t V,
    float temp,
    float min_p,
    uint64_t seed,
    int64_t base_pos) {
  constexpr int32_t BLOCK = 256;
  const int32_t tid = threadIdx.x;
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const bool greedy = (temp <= 0.0f);
  const float inv_t = greedy ? 1.0f : (1.0f / temp);
  const float log_mp = (!greedy && min_p > 0.0f) ? logf(min_p) : -1e30f;

  __shared__ float sm_val[BLOCK / 32];
  __shared__ int32_t sm_idx[BLOCK / 32];
  __shared__ float s_zmax;
  __shared__ int32_t s_argmax;
  __shared__ float s_sum_p;
  __shared__ float s_q_d;
  __shared__ float s_p_d;
  __shared__ int32_t s_stop;
  __shared__ int32_t s_cand_cnt;
  __shared__ int32_t s_cand_ids[64];
  __shared__ float s_cand_probs[64];

  if (tid == 0) {
    s_stop = 0;
    *out_num_accepted = 0;
    *out_total = 0;
  }
  __syncthreads();

  int32_t accepted = 0;
  for (int32_t s = 0; s <= K; ++s) {
    const float* row = target_logits + static_cast<int64_t>(s) * V;
    const int32_t d_tok = (s < K) ? draft_tokens[s] : -1;

    float lmax = -1e30f;
    int32_t lidx = 0;
    for (int32_t i = tid; i < V; i += BLOCK) {
      float z = row[i];
      if (z > lmax) { lmax = z; lidx = i; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, lmax, off);
      int32_t oi = __shfl_xor_sync(0xffffffffu, lidx, off);
      if (ov > lmax || (ov == lmax && oi < lidx)) { lmax = ov; lidx = oi; }
    }
    if (lane == 0) { sm_val[warp] = lmax; sm_idx[warp] = lidx; }
    __syncthreads();
    if (tid == 0) {
      float gv = sm_val[0];
      int32_t gi = sm_idx[0];
      for (int w = 1; w < BLOCK / 32; ++w) {
        if (sm_val[w] > gv || (sm_val[w] == gv && sm_idx[w] < gi)) {
          gv = sm_val[w];
          gi = sm_idx[w];
        }
      }
      s_zmax = gv;
      s_argmax = gi;
      if (greedy) {
        out_emitted[s] = gi;
        if (s < K && gi == d_tok) {
        } else {
          *out_num_accepted = s;
          *out_total = s + 1;
          s_stop = 1;
        }
      }
    }
    __syncthreads();
    if (greedy) {
      if (s_stop) return;
      ++accepted;
      continue;
    }

    const float zmax = s_zmax;
    const float cutoff = (min_p > 0.0f) ? (zmax + log_mp) : -1e30f;
    float lsum = 0.0f;
    for (int32_t i = tid; i < V; i += BLOCK) {
      float z = row[i];
      if (z >= cutoff) lsum += expf((z - zmax) * inv_t);
    }
    lsum = df_warp_sum(lsum);
    if (lane == 0) sm_val[warp] = lsum;
    __syncthreads();
    if (tid == 0) {
      float tot = 0.0f;
      for (int w = 0; w < BLOCK / 32; ++w) tot += sm_val[w];
      s_sum_p = (tot > 0.0f) ? tot : 1.0f;
    }
    __syncthreads();

    if (s < K) {
      if (tid == 0) {
        int32_t cnt = draft_cand_cnt[s];
        if (cnt < 0) cnt = 0;
        if (cnt > 64) cnt = 64;
        if (cnt > draft_stride) cnt = draft_stride;
        s_cand_cnt = cnt;
        s_q_d = 0.0f;
        float zd = (d_tok >= 0 && d_tok < V) ? row[d_tok] : -1e30f;
        s_p_d = (zd >= cutoff) ? (expf((zd - zmax) * inv_t) / s_sum_p) : 0.0f;
      }
      __syncthreads();
      const int32_t cnt = s_cand_cnt;
      for (int32_t j = tid; j < cnt; j += BLOCK) {
        int32_t cid = draft_cand_ids[static_cast<int64_t>(s) * draft_stride + j];
        float cpr = draft_cand_probs[static_cast<int64_t>(s) * draft_stride + j];
        s_cand_ids[j] = cid;
        s_cand_probs[j] = cpr;
        if (cid == d_tok) s_q_d = cpr;
      }
      __syncthreads();
      if (tid == 0) {
        float qd = s_q_d;
        float pd = s_p_d;
        float alpha = (pd > 0.0f && qd > 0.0f) ? fminf(1.0f, pd / qd) : 0.0f;
        float u = df_u01(seed, base_pos + s, 0, 1);
        if (u < alpha) {
          out_emitted[s] = d_tok;
          s_stop = 0;
        } else {
          s_stop = 1;
        }
      }
      __syncthreads();
      if (!s_stop) {
        ++accepted;
        continue;
      }
    }

    const int32_t qcnt = (s < K) ? s_cand_cnt : 0;
    const float inv_sum_p = 1.0f / s_sum_p;
    float best_g = -1e30f;
    int32_t best_id = 0;
    for (int32_t i = tid; i < V; i += BLOCK) {
      float z = row[i];
      if (z < cutoff) continue;
      float p = expf((z - zmax) * inv_t) * inv_sum_p;
      if (qcnt > 0) {
        float q = 0.0f;
        for (int32_t j = 0; j < qcnt; ++j) {
          if (s_cand_ids[j] == i) { q = s_cand_probs[j]; break; }
        }
        p -= q;
      }
      if (p > 0.0f) {
        float u = df_u01(seed, base_pos + s, 1, i);
        float g = logf(p) - logf(-logf(u));
        if (g > best_g) { best_g = g; best_id = i; }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, best_g, off);
      int32_t oi = __shfl_xor_sync(0xffffffffu, best_id, off);
      if (ov > best_g || (ov == best_g && oi < best_id)) { best_g = ov; best_id = oi; }
    }
    if (lane == 0) { sm_val[warp] = best_g; sm_idx[warp] = best_id; }
    __syncthreads();
    if (tid == 0) {
      float gv = sm_val[0];
      int32_t gi = sm_idx[0];
      for (int w = 1; w < BLOCK / 32; ++w) {
        if (sm_val[w] > gv || (sm_val[w] == gv && sm_idx[w] < gi)) {
          gv = sm_val[w];
          gi = sm_idx[w];
        }
      }
      if (gv <= -1e29f) gi = s_argmax;
      out_emitted[s] = gi;
      *out_num_accepted = accepted;
      *out_total = s + 1;
    }
    return;
  }
}

DFLASH_API int32_t aiko_dflash2_verify_sample_f32_ws(
    void* out_emitted, void* out_num_accepted, void* out_total,
    void* ws_zmax, void* ws_argmax, void* ws_sum_p,
    const void* target_logits, const void* draft_tokens,
    const void* draft_cand_cnt, const void* draft_cand_ids, const void* draft_cand_probs,
    int32_t K, int32_t draft_stride, int32_t V,
    float temp, float min_p, uint64_t seed, int64_t base_pos, uint64_t stream) {
  if (K <= 0 || V <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  const int32_t M = K + 1;
  const int32_t greedy = (temp <= 0.0f) ? 1 : 0;
  const float inv_t = greedy ? 1.0f : (1.0f / temp);
  const float log_mp = (!greedy && min_p > 0.0f) ? logf(min_p) : -1e30f;
  k_dflash2_verify_stats_f32<<<M, 512, 0, st>>>(
      static_cast<float*>(ws_zmax),
      static_cast<int32_t*>(ws_argmax),
      static_cast<float*>(ws_sum_p),
      static_cast<const float*>(target_logits),
      V, inv_t, min_p, log_mp, 1 - greedy);
  cudaError_t e1 = cudaGetLastError();
  if (e1 != cudaSuccess) return static_cast<int32_t>(e1);
  k_dflash2_verify_decide_f32<<<1, 512, 0, st>>>(
      static_cast<int32_t*>(out_emitted),
      static_cast<int32_t*>(out_num_accepted),
      static_cast<int32_t*>(out_total),
      static_cast<const float*>(ws_zmax),
      static_cast<const int32_t*>(ws_argmax),
      static_cast<const float*>(ws_sum_p),
      static_cast<const float*>(target_logits),
      static_cast<const int32_t*>(draft_tokens),
      static_cast<const int32_t*>(draft_cand_cnt),
      static_cast<const int32_t*>(draft_cand_ids),
      static_cast<const float*>(draft_cand_probs),
      K, draft_stride, V, temp, min_p, seed, base_pos);
  return df_check(cudaGetLastError());
}

DFLASH_API int32_t aiko_dflash2_verify_topk_sample_f32(
    void* out_emitted, void* out_num_accepted, void* out_total,
    const void* ver_ids, const void* ver_vals,
    const void* draft_tokens, const void* draft_cand_cnt,
    const void* draft_cand_ids, const void* draft_cand_probs,
    int32_t K, int32_t top_k, int32_t draft_stride,
    float temp, float min_p, float top_p, uint64_t seed, int64_t base_pos, uint64_t stream) {
  if (K <= 0 || top_k <= 0) return 0;
  if (top_k > 32) top_k = 32;
  k_dflash2_verify_topk_sample_f32<<<1, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<int32_t*>(out_emitted),
      static_cast<int32_t*>(out_num_accepted),
      static_cast<int32_t*>(out_total),
      static_cast<const int32_t*>(ver_ids),
      static_cast<const float*>(ver_vals),
      static_cast<const int32_t*>(draft_tokens),
      static_cast<const int32_t*>(draft_cand_cnt),
      static_cast<const int32_t*>(draft_cand_ids),
      static_cast<const float*>(draft_cand_probs),
      K, top_k, draft_stride, temp, min_p, top_p, seed, base_pos);
  return df_check(cudaGetLastError());
}

DFLASH_API int32_t aiko_dflash2_verify_sample_f32(
    void* out_emitted, void* out_num_accepted, void* out_total,
    const void* target_logits, const void* draft_tokens,
    const void* draft_cand_cnt, const void* draft_cand_ids, const void* draft_cand_probs,
    int32_t K, int32_t draft_stride, int32_t V,
    float temp, float min_p, uint64_t seed, int64_t base_pos, uint64_t stream) {
  if (K <= 0 || V <= 0) return 0;
  k_dflash2_verify_sample_f32<<<1, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<int32_t*>(out_emitted),
      static_cast<int32_t*>(out_num_accepted),
      static_cast<int32_t*>(out_total),
      static_cast<const float*>(target_logits),
      static_cast<const int32_t*>(draft_tokens),
      static_cast<const int32_t*>(draft_cand_cnt),
      static_cast<const int32_t*>(draft_cand_ids),
      static_cast<const float*>(draft_cand_probs),
      K, draft_stride, V, temp, min_p, seed, base_pos);
  return df_check(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 9. Fast Strided Hidden-Tap Scatter: dst[r, tap_idx, :] = src[r, :]
// ---------------------------------------------------------------------------
__global__ void k_dflash2_scatter_tap_bf16(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    int32_t rows,
    int32_t H,
    int32_t n_taps,
    int32_t tap_idx) {
  const int32_t r = blockIdx.y;
  if (r >= rows) return;
  if ((H & 7) == 0) {
    const int32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t n_vec = H >> 3;
    if (vi >= n_vec) return;
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(src + static_cast<int64_t>(r) * H) + vi);
    reinterpret_cast<uint4*>(dst + (static_cast<int64_t>(r) * n_taps + tap_idx) * H)[vi] = v;
    return;
  }
  const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= H) return;
  const int64_t src_off = static_cast<int64_t>(r) * H + c;
  const int64_t dst_off = (static_cast<int64_t>(r) * n_taps + tap_idx) * H + c;
  dst[dst_off] = src[src_off];
}

__global__ void k_dflash2_store_kv_strided_bf16(
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ fused,
    int32_t stride,
    int32_t k_off,
    int32_t v_off,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ slots,
    int32_t rows,
    int32_t n_kv_heads,
    int32_t head_dim,
    float rope_theta,
    int32_t use_rope,
    float eps) {
  const int32_t row = blockIdx.x;
  const int32_t h = blockIdx.y;
  if (row >= rows || h >= n_kv_heads) return;
  const int32_t slot = slots[row];
  if (slot < 0) return;
  const int32_t d = threadIdx.x;
  const int64_t row_base = static_cast<int64_t>(row) * stride;
  const int64_t k_src = row_base + k_off + static_cast<int64_t>(h) * head_dim;
  const int64_t v_src = row_base + v_off + static_cast<int64_t>(h) * head_dim;
  const int64_t dst_off = (static_cast<int64_t>(slot) * n_kv_heads + h) * head_dim;

  v_cache[dst_off + d] = fused[v_src + d];

  float kv = __bfloat162float(fused[k_src + d]);
  __shared__ float smem[4];
  float sq = df_warp_sum(kv * kv);
  if ((d & 31) == 0) smem[d >> 5] = sq;
  __syncthreads();
  float tot = (d < (head_dim >> 5)) ? smem[d] : 0.0f;
  if (d < 32) {
    tot = df_warp_sum(tot);
    if (d == 0) smem[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
  }
  __syncthreads();
  float normed = __bfloat162float(__float2bfloat16(kv * smem[0] * __bfloat162float(k_norm_w[d])));

  __shared__ float kbuf[128];
  kbuf[d] = normed;
  __syncthreads();
  if (use_rope) {
    const int32_t half = head_dim >> 1;
    const int32_t pair = (d < half) ? (d + half) : (d - half);
    const int32_t rc = (d < half) ? d : (d - half);
    const float freq = powf(rope_theta, -2.0f * static_cast<float>(rc) / static_cast<float>(head_dim));
    const float ang = static_cast<float>(positions[row]) * freq;
    const float cs = cosf(ang);
    const float sn = sinf(ang);
    normed = (d < half) ? (normed * cs - kbuf[pair] * sn) : (normed * cs + kbuf[pair] * sn);
  }
  k_cache[dst_off + d] = __float2bfloat16(normed);
}

__global__ void k_dflash2_silu_mul_fused_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate_up,
    int32_t rows,
    int32_t inter) {
  const int32_t r = blockIdx.y;
  if (r >= rows) return;
  const int64_t g_base = static_cast<int64_t>(r) * (inter * 2);
  const int64_t u_base = g_base + inter;
  const int64_t o_base = static_cast<int64_t>(r) * inter;
  if ((inter & 7) == 0) {
    const int32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
    if (vi >= (inter >> 3)) return;
    const uint4 gr = __ldg(reinterpret_cast<const uint4*>(gate_up + g_base) + vi);
    const uint4 ur = __ldg(reinterpret_cast<const uint4*>(gate_up + u_base) + vi);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gr);
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&ur);
    __nv_bfloat162 op[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 gf = __bfloat1622float2(gp[j]);
      const float2 uf = __bfloat1622float2(up[j]);
      const float s0 = gf.x / (1.0f + expf(-gf.x)) * uf.x;
      const float s1 = gf.y / (1.0f + expf(-gf.y)) * uf.y;
      op[j] = __floats2bfloat162_rn(s0, s1);
    }
    reinterpret_cast<uint4*>(out + o_base)[vi] = *reinterpret_cast<const uint4*>(op);
    return;
  }
  const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= inter) return;
  const float gv = __bfloat162float(gate_up[g_base + c]);
  const float uv = __bfloat162float(gate_up[u_base + c]);
  out[o_base + c] = __float2bfloat16((gv / (1.0f + expf(-gv))) * uv);
}

DFLASH_API int32_t aiko_dflash2_scatter_tap_bf16(
    void* dst, const void* src, int32_t rows, int32_t H, int32_t n_taps, int32_t tap_idx,
    uint64_t stream) {
  if (rows <= 0 || H <= 0) return 0;
  const int32_t bx = ((H & 7) == 0) ? (((H >> 3) + 255) / 256) : ((H + 255) / 256);
  dim3 grid(bx, rows);
  k_dflash2_scatter_tap_bf16<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(dst),
      static_cast<const __nv_bfloat16*>(src),
      rows, H, n_taps, tap_idx);
  return df_check(cudaGetLastError());
}

DFLASH_API int32_t aiko_dflash2_store_kv_strided_bf16(
    void* k_cache, void* v_cache, const void* fused,
    int32_t stride, int32_t k_off, int32_t v_off,
    const void* k_norm_w, const void* positions, const void* slots,
    int32_t rows, int32_t n_kv_heads, int32_t head_dim,
    float rope_theta, int32_t use_rope, float eps, uint64_t stream) {
  if (rows <= 0) return 0;
  dim3 grid(rows, n_kv_heads);
  k_dflash2_store_kv_strided_bf16<<<grid, head_dim, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(k_cache),
      static_cast<__nv_bfloat16*>(v_cache),
      static_cast<const __nv_bfloat16*>(fused),
      stride, k_off, v_off,
      static_cast<const __nv_bfloat16*>(k_norm_w),
      static_cast<const int32_t*>(positions),
      static_cast<const int32_t*>(slots),
      rows, n_kv_heads, head_dim, rope_theta, use_rope, eps);
  return df_check(cudaGetLastError());
}

DFLASH_API int32_t aiko_dflash2_silu_mul_fused_bf16(
    void* out, const void* gate_up, int32_t rows, int32_t inter, uint64_t stream) {
  if (rows <= 0 || inter <= 0) return 0;
  const int32_t bx = ((inter & 7) == 0) ? (((inter >> 3) + 255) / 256) : ((inter + 255) / 256);
  dim3 grid(bx, rows);
  k_dflash2_silu_mul_fused_bf16<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(out),
      static_cast<const __nv_bfloat16*>(gate_up),
      rows, inter);
  return df_check(cudaGetLastError());
}

} // extern "C"
