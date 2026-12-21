/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Standalone pure C-ABI CUDA kernel DLL for Aiko Super Inference Engine (`aiko-infer`).
 * Reuses all existing SM120a device kernels from `mxfp4_mxfp8_sm120.cuh` and
 * `strata_sm_kernels.cuh` with ZERO LibTorch / PyTorch / Python dependencies.
 */

#ifndef AIKO_KERNELS_EXPORTS
#define AIKO_KERNELS_EXPORTS
#endif
#ifndef AIKO_NO_TORCH
#define AIKO_NO_TORCH
#endif

#include "aiko_kernels.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>

#include "../core/pdl.cuh"

/* Pure-CUDA device helpers normally compiled inside nvfp4_basalt_sm120.cu (zero LibTorch). */
namespace vllm::basalt_sm120 {

__device__ __forceinline__ void e2m1x8_to_f16x2(uint32_t w, uint32_t (&d)[4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      "  cvt.rn.f16x2.e2m1x2 %3, b3; }"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(w));
#else
  constexpr uint32_t kLo = 0x3E3C3800u;
  constexpr uint32_t kHi = 0x46444240u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t b = (w >> (i * 8)) & 0xFFu;
    uint32_t n0 = b & 7u;
    uint32_t n1 = (b >> 4) & 7u;
    uint32_t mag = __byte_perm(kLo, kHi, (n1 << 12) | (n0 << 4));
    uint32_t sgn = ((b & 0x08u) << 12) | ((b & 0x80u) << 24);
    d[i] = mag | sgn;
  }
#endif
}

__device__ __forceinline__ void e4m3x4_to_f32(uint32_t sf4, float (&s)[4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint32_t lo, hi;
  asm("{ .reg .b16 h0, h1; mov.b32 {h0, h1}, %2;\n"
      "  cvt.rn.f16x2.e4m3x2 %0, h0;\n"
      "  cvt.rn.f16x2.e4m3x2 %1, h1; }"
      : "=r"(lo), "=r"(hi)
      : "r"(sf4));
  float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&lo));
  float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hi));
  s[0] = f0.x; s[1] = f0.y; s[2] = f1.x; s[3] = f1.y;
#else
  for (int i = 0; i < 4; ++i) {
    uint8_t u = (sf4 >> (i * 8)) & 0xFFu;
    __nv_fp8_e4m3 b = *reinterpret_cast<const __nv_fp8_e4m3*>(&u);
    s[i] = float(b);
  }
#endif
}

__device__ __forceinline__ int64_t swizzled_sf4_byte_offset(int row, int k_tile, int num_k_tiles) {
  int m_tile = row >> 7;
  int outer_m = row & 31;
  int inner_m = (row >> 5) & 3;
  return (((int64_t)m_tile * num_k_tiles + k_tile) << 9) | (outer_m << 4) | (inner_m << 2);
}

template <typename ActT>
__device__ __forceinline__ float2 act2_to_float2(uint32_t raw);
template <>
__device__ __forceinline__ float2 act2_to_float2<__nv_bfloat16>(uint32_t raw) {
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
}
template <>
__device__ __forceinline__ float2 act2_to_float2<__half>(uint32_t raw) {
  return __half22float2(*reinterpret_cast<const __half2*>(&raw));
}

template <typename ActT>
__device__ __forceinline__ ActT float_to_act(float v);
template <>
__device__ __forceinline__ __nv_bfloat16 float_to_act<__nv_bfloat16>(float v) {
  return __float2bfloat16(v);
}
template <>
__device__ __forceinline__ __half float_to_act<__half>(float v) {
  return __float2half(v);
}

template <typename ActT>
__device__ __forceinline__ float act_to_float(ActT v);
template <>
__device__ __forceinline__ float act_to_float<__nv_bfloat16>(__nv_bfloat16 v) {
  return __bfloat162float(v);
}
template <>
__device__ __forceinline__ float act_to_float<__half>(__half v) {
  return __half2float(v);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float silu_f32(float x) {
  return __fdividef(x, 1.0f + __expf(-x));
}

}  // namespace vllm::basalt_sm120

#include "../quantization/fp4/mxfp4_mxfp8_sm120.cuh"
#include "../quantization/fp4/strata_sm_kernels.cuh"

namespace {

static cublasLtHandle_t g_lt = nullptr;
static int32_t g_device = 0;
static int32_t g_last_err = 0;
static char g_last_err_str[256] = "ok";

struct LtAlgoCacheEntry {
  int32_t valid;
  int32_t kind;  // 0 = bf16, 1 = mxfp8
  int32_t M, N, K;
  int32_t out_fp32;
  uint64_t ws_bytes;
  cublasLtMatmulAlgo_t algo;
};
static constexpr int kLtAlgoCacheCap = 128;
static LtAlgoCacheEntry g_lt_cache[kLtAlgoCacheCap] = {};
static int g_lt_cache_next = 0;
static std::mutex g_lt_cache_mu;

static bool lt_cache_lookup(int32_t kind, int32_t M, int32_t N, int32_t K,
                            int32_t out_fp32, uint64_t ws_bytes,
                            cublasLtMatmulAlgo_t* out_algo) {
  std::lock_guard<std::mutex> lk(g_lt_cache_mu);
  for (int i = 0; i < kLtAlgoCacheCap; ++i) {
    const auto& e = g_lt_cache[i];
    if (e.valid && e.kind == kind && e.M == M && e.N == N && e.K == K &&
        e.out_fp32 == out_fp32 && e.ws_bytes == ws_bytes) {
      *out_algo = e.algo;
      return true;
    }
  }
  return false;
}

static void lt_cache_store(int32_t kind, int32_t M, int32_t N, int32_t K,
                           int32_t out_fp32, uint64_t ws_bytes,
                           const cublasLtMatmulAlgo_t& algo) {
  std::lock_guard<std::mutex> lk(g_lt_cache_mu);
  auto& e = g_lt_cache[g_lt_cache_next];
  g_lt_cache_next = (g_lt_cache_next + 1) & (kLtAlgoCacheCap - 1);
  e.valid = 1;
  e.kind = kind;
  e.M = M;
  e.N = N;
  e.K = K;
  e.out_fp32 = out_fp32;
  e.ws_bytes = ws_bytes;
  e.algo = algo;
}

static inline int32_t set_err(int32_t code, const char* msg) {
  g_last_err = code;
  if (msg) {
    std::strncpy(g_last_err_str, msg, sizeof(g_last_err_str) - 1);
    g_last_err_str[sizeof(g_last_err_str) - 1] = '\0';
  }
  return code;
}

static inline int32_t check_cuda(cudaError_t e, const char* ctx) {
  if (e == cudaSuccess) return 0;
  char buf[256];
  std::snprintf(buf, sizeof(buf), "%s: %s", ctx, cudaGetErrorString(e));
  return set_err(static_cast<int32_t>(e), buf);
}

static inline int32_t check_lt(cublasStatus_t s, const char* ctx) {
  if (s == CUBLAS_STATUS_SUCCESS) return 0;
  char buf[256];
  std::snprintf(buf, sizeof(buf), "%s: cublasLt status %d", ctx, static_cast<int>(s));
  return set_err(10000 + static_cast<int32_t>(s), buf);
}

/* ---- Standalone auxiliary CUDA kernels ---- */

__global__ void embed_repeat_wide_kernel(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ emb,
    const int32_t* __restrict__ ids, int32_t num_tokens, int32_t H, int32_t ns) {
  int32_t tok = blockIdx.x;
  if (tok >= num_tokens) return;
  int32_t tid = ids[tok];
  const __nv_bfloat16* src = emb + static_cast<int64_t>(tid) * H;
  __nv_bfloat16* dst = out + static_cast<int64_t>(tok) * H * ns;
  for (int32_t i = threadIdx.x; i < H; i += blockDim.x) {
    __nv_bfloat16 v = src[i];
    for (int32_t s = 0; s < ns; ++s) {
      dst[s * H + i] = v;
    }
  }
}

__global__ void rms_norm_bf16_kernel(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w, int32_t D, float eps) {
  int32_t row = blockIdx.x;
  const __nv_bfloat16* xr = x + static_cast<int64_t>(row) * D;
  __nv_bfloat16* orow = out + static_cast<int64_t>(row) * D;
  float ss = 0.0f;
  for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
    float v = __bfloat162float(xr[i]);
    ss += v * v;
  }
  __shared__ float sw[8];
  int wp = threadIdx.x >> 5, ln = threadIdx.x & 31;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  if (ln == 0) sw[wp] = ss;
  __syncthreads();
  float tot = 0.0f;
  for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sw[i];
  float inv = rsqrtf(tot / static_cast<float>(D) + eps);
  for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
    orow[i] = __float2bfloat16(__bfloat162float(xr[i]) * inv * __bfloat162float(w[i]));
  }
}

__global__ void layer_norm_bf16_kernel(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ b,
    int32_t D, float eps) {
  int32_t row = blockIdx.x;
  const __nv_bfloat16* xr = x + static_cast<int64_t>(row) * D;
  __nv_bfloat16* orow = out + static_cast<int64_t>(row) * D;
  float sum = 0.0f, ss = 0.0f;
  for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
    float v = __bfloat162float(xr[i]);
    sum += v;
    ss += v * v;
  }
  __shared__ float ssum[8], sss[8];
  int wp = threadIdx.x >> 5, ln = threadIdx.x & 31;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, off);
    ss += __shfl_xor_sync(0xffffffffu, ss, off);
  }
  if (ln == 0) { ssum[wp] = sum; sss[wp] = ss; }
  __syncthreads();
  float tsum = 0.0f, tss = 0.0f;
  for (int i = 0; i < (blockDim.x >> 5); ++i) { tsum += ssum[i]; tss += sss[i]; }
  float mean = tsum / static_cast<float>(D);
  float var = fmaxf(0.0f, tss / static_cast<float>(D) - mean * mean);
  float inv = rsqrtf(var + eps);
  for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
    float bv = b ? __bfloat162float(b[i]) : 0.0f;
    orow[i] = __float2bfloat16((__bfloat162float(xr[i]) - mean) * inv * __bfloat162float(w[i]) + bv);
  }
}

__global__ void add_bf16_kernel(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b, int64_t n) {
  int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
  }
}

__global__ void bf16_to_f32_kernel(float* __restrict__ out,
                                   const __nv_bfloat16* __restrict__ in, int64_t n) {
  int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __bfloat162float(in[i]);
}

/* Pack BF16 K[M, 256] and V[M, 256] into exact fp8_ds_mla 528-byte KV rows
 * matching `sparse_mqa_fp8_cache.py`:
 *   bytes [0..255]:   K e4m3 (256B, 2 groups of 128)
 *   bytes [256..511]: V e4m3 (256B, 2 groups of 128)
 *   bytes [512..527]: 4 float32 power-of-two scales [sk0, sk1, sv0, sv1]
 */
__global__ void kv_pack_fp8_ds_mla_kernel(
    uint8_t* __restrict__ kv_528b,
    const __nv_bfloat16* __restrict__ k_bf16,
    const __nv_bfloat16* __restrict__ v_bf16,
    const int32_t* __restrict__ slot_ids, int32_t num_tokens) {
  int32_t tok = blockIdx.x;
  if (tok >= num_tokens) return;
  int32_t slot = slot_ids[tok];
  if (slot < 0) return;
  const int32_t tid = threadIdx.x;  // 0..255
  const int32_t g = tid >> 7;       // 0 or 1 (group of 128)
  const int32_t wp = tid >> 5;      // 0..7
  const int32_t ln = tid & 31;
  uint8_t* dst = kv_528b + static_cast<int64_t>(slot) * 528;
  __shared__ float smax[8];

  for (int part = 0; part < 2; ++part) {
    const __nv_bfloat16* src =
        (part == 0 ? k_bf16 : v_bf16) + static_cast<int64_t>(tok) * 256;
    float x = __bfloat162float(src[tid]);
    float a = fabsf(x);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
    }
    if (ln == 0) smax[wp] = a;
    __syncthreads();
    float gmax = (g == 0) ? fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]))
                          : fmaxf(fmaxf(smax[4], smax[5]), fmaxf(smax[6], smax[7]));
    float raw_scale = gmax / 448.0f;
    uint32_t bits = __float_as_uint(raw_scale);
    float scale = __uint_as_float((bits + 0x7FFFFFu) & 0x7F800000u);
    float qscale = (scale == 0.0f) ? 0.0f : (1.0f / scale);
    float q = fminf(fmaxf(x * qscale, -448.0f), 448.0f);
    __nv_fp8_e4m3 f8 = __nv_fp8_e4m3(q);
    dst[part * 256 + tid] = *reinterpret_cast<uint8_t*>(&f8);
    if ((tid & 127) == 0) {
      reinterpret_cast<float*>(dst + 512)[part * 2 + g] = scale;
    }
    __syncthreads();
  }
}

/* Quantize BF16 weight [N, K] using F32 qscale_weight [N, K/32] -> FP8 E4M3 + swizzled UE8M0 */
__global__ void quantize_weight_qscale_mxfp8_kernel(
    uint8_t* __restrict__ out_fp8, uint8_t* __restrict__ out_sf_swiz,
    const __nv_bfloat16* __restrict__ w_bf16, const float* __restrict__ qscale_f32,
    int32_t N, int32_t K, int32_t num_k_blocks, int32_t num_k_tiles) {
  int32_t blk = blockIdx.x * blockDim.y + threadIdx.y;
  int32_t row = blockIdx.y;
  if (row >= N) return;
  int32_t k_sf_padded = num_k_tiles * 4;
  if (blk >= k_sf_padded) return;

  uint8_t e8m0 = 0;
  if (blk < num_k_blocks) {
    float sc = qscale_f32[static_cast<int64_t>(row) * num_k_blocks + blk];
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    uint32_t bits = __float_as_uint(sc);
    uint32_t exp_u = (bits >> 23) & 0xFFu;
    if (exp_u > 254u) exp_u = 254u;
    e8m0 = (sc > 0.0f) ? static_cast<uint8_t>(exp_u) : 0u;
    int32_t col = blk * 32 + threadIdx.x;
    float v = __bfloat162float(w_bf16[static_cast<int64_t>(row) * K + col]);
    float q = fminf(fmaxf(v * inv_sc, -448.0f), 448.0f);
    __nv_fp8_e4m3 f8 = __nv_fp8_e4m3(q);
    out_fp8[static_cast<int64_t>(row) * K + col] = *reinterpret_cast<uint8_t*>(&f8);
  }
  if (threadIdx.x == 0) {
    // F8_128x4 swizzled UE8M0 offset
    int64_t sf_off = (blk & 3) + ((blk >> 2) * 512) + ((row & 31) * 16) +
                     (((row & 127) >> 5) * 4) + ((row >> 7) * 128 * num_k_tiles * 4);
    out_sf_swiz[sf_off] = e8m0;
  }
}

/* Exact causal BF16xFP8 MQA attention prefill kernel (D=256, H=16, 528B KV rows:
 * K[0..255] w/ sc[0..1], V[256..511] w/ sc[2..3], 128 elems/group). */
__global__ void sparse_mqa_fp8_prefill_causal_kernel(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ kv_528b, const int32_t* __restrict__ q_positions,
    int32_t num_tokens, int32_t H, int32_t seq_kv, float sm_scale) {
  int32_t tok = blockIdx.x;
  int32_t h = blockIdx.y;
  if (tok >= num_tokens || h >= H) return;
  int32_t max_pos = q_positions[tok];
  if (seq_kv > 0 && max_pos >= seq_kv) max_pos = seq_kv - 1;
  const __nv_bfloat16* qr = q + (static_cast<int64_t>(tok) * H + h) * 256;
  int32_t tid = threadIdx.x;  // 0..255 (1 dim per thread)
  float qv = __bfloat162float(qr[tid]);
  float m = -INFINITY;
  float l = 0.0f;
  float acc = 0.0f;
  __shared__ float s_dot[8];
  int wp = tid >> 5, ln = tid & 31;
  int32_t g = tid >> 7;  // 0 or 1 (group of 128)
  for (int32_t kv_i = 0; kv_i <= max_pos; ++kv_i) {
    const uint8_t* row = kv_528b + static_cast<int64_t>(kv_i) * 528;
    const float* sc = reinterpret_cast<const float*>(row + 512);
    __nv_fp8_e4m3 fk, fv;
    *reinterpret_cast<uint8_t*>(&fk) = row[tid];
    *reinterpret_cast<uint8_t*>(&fv) = row[256 + tid];
    float kv = static_cast<float>(fk) * sc[g];
    float vv = static_cast<float>(fv) * sc[2 + g];
    float prod = qv * kv;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xffffffffu, prod, off);
    if (ln == 0) s_dot[wp] = prod;
    __syncthreads();
    float score = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) score += s_dot[i];
    score *= sm_scale;
    float m_new = fmaxf(m, score);
    float alpha = expf(m - m_new);
    float p = expf(score - m_new);
    acc = acc * alpha + p * vv;
    l = l * alpha + p;
    m = m_new;
    __syncthreads();
  }
  __nv_bfloat16* orow = out + (static_cast<int64_t>(tok) * H + h) * 256;
  orow[tid] = __float2bfloat16(l > 0.0f ? acc / l : 0.0f);
}

/* Fast CUDA-graph-safe causal FP8 MQA decode (D=256, 528B KV row, 1 CTA per head).
 * Reads current token position from device memory `dev_pos[0]`, uses 16B uint4 loads
 * and fast base-2 online softmax. */
__global__ void __launch_bounds__(256)
sparse_mqa_fp8_decode_causal_devpos_kernel(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ kv_528b, const int32_t* __restrict__ dev_pos,
    int32_t H, float sm_scale_log2) {
  const int32_t h = blockIdx.x;
  if (h >= H) return;
  const int32_t max_pos = dev_pos[0];
  const int32_t tid = threadIdx.x;  // 0..255
  const int32_t wp = tid >> 5;      // 0..7
  const int32_t ln = tid & 31;
  const int32_t g = tid >> 7;       // 0 or 1
  const float qv = __bfloat162float(q[static_cast<int64_t>(h) * 256 + tid]) * sm_scale_log2;

  float m = -INFINITY;
  float l = 0.0f;
  float acc = 0.0f;
  __shared__ float s_dot[8];
  for (int32_t kv_i = 0; kv_i <= max_pos; ++kv_i) {
    const uint8_t* row = kv_528b + static_cast<int64_t>(kv_i) * 528;
    const float* sc = reinterpret_cast<const float*>(row + 512);
    __nv_fp8_e4m3 fk, fv;
    *reinterpret_cast<uint8_t*>(&fk) = __ldg(row + tid);
    *reinterpret_cast<uint8_t*>(&fv) = __ldg(row + 256 + tid);
    const float kv = static_cast<float>(fk) * __ldg(sc + g);
    const float vv = static_cast<float>(fv) * __ldg(sc + 2 + g);
    float prod = qv * kv;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xffffffffu, prod, off);
    if (ln == 0) s_dot[wp] = prod;
    __syncthreads();
    float score = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3] +
                  s_dot[4] + s_dot[5] + s_dot[6] + s_dot[7];
    float m_new = fmaxf(m, score);
    float alpha = exp2f(m - m_new);
    float p = exp2f(score - m_new);
    acc = fmaf(acc, alpha, p * vv);
    l = fmaf(l, alpha, p);
    m = m_new;
    __syncthreads();
  }
  out[static_cast<int64_t>(h) * 256 + tid] = __float2bfloat16(l > 0.0f ? (acc / l) : 0.0f);
}

/* 2-pass lossless GPU min_p filter for V=262,144 FP32 logits. */
__global__ void __launch_bounds__(256)
sample_filter_pass1_max_kernel(
    float* __restrict__ block_max, int32_t* __restrict__ block_idx,
    const float* __restrict__ logits, int32_t V) {
  float best = -INFINITY;
  int32_t bi = 0;
  for (int32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < V;
       i += gridDim.x * blockDim.x) {
    float v = logits[i];
    if (v > best) { best = v; bi = i; }
  }
  __shared__ float sb[8];
  __shared__ int32_t si[8];
  int wp = threadIdx.x >> 5, ln = threadIdx.x & 31;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, best, off);
    int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
    if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
  }
  if (ln == 0) { sb[wp] = best; si[wp] = bi; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float fb = sb[0];
    int32_t fi = si[0];
    for (int i = 1; i < 8; ++i) {
      if (sb[i] > fb || (sb[i] == fb && si[i] < fi)) { fb = sb[i]; fi = si[i]; }
    }
    block_max[blockIdx.x] = fb;
    block_idx[blockIdx.x] = fi;
  }
}

__global__ void __launch_bounds__(256)
sample_filter_reduce_reset_kernel(
    AikoSampleFilterOut* __restrict__ out,
    const float* __restrict__ block_max, const int32_t* __restrict__ block_idx,
    int32_t num_blocks) {
  float best = -INFINITY;
  int32_t bi = 0;
  for (int32_t i = threadIdx.x; i < num_blocks; i += blockDim.x) {
    float v = block_max[i];
    int32_t idx = block_idx[i];
    if (v > best || (v == best && idx < bi)) { best = v; bi = idx; }
  }
  __shared__ float sb[8];
  __shared__ int32_t si[8];
  int wp = threadIdx.x >> 5, ln = threadIdx.x & 31;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, best, off);
    int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
    if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
  }
  if (ln == 0) { sb[wp] = best; si[wp] = bi; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float fb = sb[0];
    int32_t fi = si[0];
    for (int i = 1; i < 8; ++i) {
      if (sb[i] > fb || (sb[i] == fb && si[i] < fi)) { fb = sb[i]; fi = si[i]; }
    }
    out->max_logit = fb;
    out->argmax = fi;
    out->count = 0;
    out->overflow = 0;
  }
}

__global__ void __launch_bounds__(256)
sample_filter_pass2_collect_kernel(
    AikoSampleFilterOut* __restrict__ out,
    const float* __restrict__ logits, int32_t V,
    float inv_temp, float min_p_cutoff) {
  const float max_l = out->max_logit;
  for (int32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < V;
       i += gridDim.x * blockDim.x) {
    float v = logits[i];
    if (!isfinite(v)) continue;
    float scaled = (v - max_l) * inv_temp;
    if (scaled >= min_p_cutoff) {
      int32_t pos = atomicAdd(&out->count, 1);
      if (pos < AIKO_SAMPLE_FILTER_MAX) {
        out->ids[pos] = i;
        out->logits[pos] = v;
      } else {
        out->overflow = 1;
      }
    }
  }
}

__global__ void argmax_f32_kernel(
    int32_t* __restrict__ out_idx, const float* __restrict__ logits, int32_t M, int32_t V) {
  int32_t row = blockIdx.x;
  if (row >= M) return;
  const float* r = logits + static_cast<int64_t>(row) * V;
  float best = -INFINITY;
  int32_t bi = 0;
  for (int32_t i = threadIdx.x; i < V; i += blockDim.x) {
    float v = r[i];
    if (v > best) { best = v; bi = i; }
  }
  __shared__ float sb[8];
  __shared__ int32_t si[8];
  int wp = threadIdx.x >> 5, ln = threadIdx.x & 31;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, best, off);
    int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
    if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
  }
  if (ln == 0) { sb[wp] = best; si[wp] = bi; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float fb = sb[0];
    int32_t fi = si[0];
    for (int i = 1; i < 8; ++i) {
      if (sb[i] > fb || (sb[i] == fb && si[i] < fi)) { fb = sb[i]; fi = si[i]; }
    }
    out_idx[row] = fi;
  }
}

}  // namespace

extern "C" {

AIKO_API int32_t aiko_init(int32_t device_id) {
  g_device = device_id;
  int32_t rc = check_cuda(cudaSetDevice(device_id), "cudaSetDevice");
  if (rc != 0) return rc;
  if (g_lt == nullptr) {
    rc = check_lt(cublasLtCreate(&g_lt), "cublasLtCreate");
    if (rc != 0) return rc;
  }
  return set_err(0, "ok");
}

AIKO_API void aiko_destroy(void) {
  if (g_lt != nullptr) {
    cublasLtDestroy(g_lt);
    g_lt = nullptr;
  }
}

AIKO_API int32_t aiko_last_error(void) { return g_last_err; }
AIKO_API const char* aiko_last_error_str(void) { return g_last_err_str; }
AIKO_API int32_t aiko_device_sync(void) { return check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize"); }

AIKO_API int32_t aiko_l2_persist_set_limit(int32_t device_id, int64_t limit_bytes) {
  int max_p = 0, max_w = 0;
  if (cudaDeviceGetAttribute(&max_p, cudaDevAttrMaxPersistingL2CacheSize, device_id) != cudaSuccess ||
      cudaDeviceGetAttribute(&max_w, cudaDevAttrMaxAccessPolicyWindowSize, device_id) != cudaSuccess) {
    return 0;
  }
  int64_t cap = static_cast<int64_t>(std::min(max_p, max_w));
  if (limit_bytes < 0) limit_bytes = 0;
  if (limit_bytes > cap) limit_bytes = cap;
  return check_cuda(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, static_cast<size_t>(limit_bytes)),
                    "cudaDeviceSetLimit(L2)");
}

AIKO_API int32_t aiko_l2_persist_set_window(uint64_t stream, uint64_t base_ptr, int64_t num_bytes, int32_t enable) {
  cudaStreamAttrValue attr{};
  if (enable && base_ptr != 0 && num_bytes > 0) {
    attr.accessPolicyWindow.base_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(base_ptr));
    attr.accessPolicyWindow.num_bytes = static_cast<size_t>(num_bytes);
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
  } else {
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
  }
  return check_cuda(cudaStreamSetAttribute(reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream)),
                                           cudaStreamAttributeAccessPolicyWindow, &attr),
                    "cudaStreamSetAttribute(L2)");
}

AIKO_API int32_t aiko_gemm_bf16(
    void* out, const void* a, const void* b_nk,
    int32_t M, int32_t N, int32_t K, int32_t out_fp32, uint64_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return 0;
  if (!g_lt) return set_err(-1, "aiko_init not called");
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
  cublasLtMatmulPreference_t pref = nullptr;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));

  int32_t rc = 0;
  rc = check_lt(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "descCreate");
  if (rc) return rc;
  cublasOperation_t transa = CUBLAS_OP_T, transb = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa));
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb));

  cudaDataType_t ctype = out_fp32 ? CUDA_R_32F : CUDA_R_16BF;
  // Column-major trick: C_col[N, M] = B_col[K, N]^T @ A_col[K, M]
  cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16BF, K, N, K);
  cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_16BF, K, M, K);
  cublasLtMatrixLayoutCreate(&c_desc, ctype, N, M, N);

  cublasLtMatmulAlgo_t algo{};
  rc = 0;
  if (!lt_cache_lookup(0, M, N, K, out_fp32, 0, &algo)) {
    cublasLtMatmulPreferenceCreate(&pref);
    size_t ws = 0;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
    cublasLtMatmulHeuristicResult_t res{};
    int returned = 0;
    rc = check_lt(cublasLtMatmulAlgoGetHeuristic(g_lt, op, a_desc, b_desc, c_desc, c_desc, pref, 1, &res, &returned),
                  "bf16 heuristic");
    cublasLtMatmulPreferenceDestroy(pref);
    if (!rc && returned > 0) {
      algo = res.algo;
      lt_cache_store(0, M, N, K, out_fp32, 0, algo);
    } else if (!rc) {
      rc = set_err(-2, "cublasLt returned 0 BF16 algos");
    }
  }
  if (!rc) {
    float alpha = 1.0f, beta = 0.0f;
    rc = check_lt(cublasLtMatmul(g_lt, op, &alpha, b_nk, a_desc, a, b_desc, &beta, out, c_desc, out, c_desc,
                                 &algo, nullptr, 0, st), "bf16 matmul");
  }
  cublasLtMatrixLayoutDestroy(c_desc);
  cublasLtMatrixLayoutDestroy(b_desc);
  cublasLtMatrixLayoutDestroy(a_desc);
  cublasLtMatmulDescDestroy(op);
  return rc;
}

AIKO_API int32_t aiko_gemm_mxfp8(
    void* out_bf16,
    const uint8_t* a_fp8, const uint8_t* a_sf_swizzled,
    const uint8_t* b_fp8_nk, const uint8_t* b_sf_swizzled,
    int32_t M, int32_t N, int32_t K,
    void* workspace, uint64_t workspace_bytes, uint64_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return 0;
  if (!g_lt) return set_err(-1, "aiko_init not called");
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
  cublasLtMatmulPreference_t pref = nullptr;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));

  int32_t rc = check_lt(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "mxfp8 desc");
  if (rc) return rc;
  cublasOperation_t transa = CUBLAS_OP_T, transb = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa));
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb));

  int32_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode));
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode));
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &b_sf_swizzled, sizeof(b_sf_swizzled));
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_sf_swizzled, sizeof(a_sf_swizzled));

  cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8F_E4M3, K, N, K);
  cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8F_E4M3, K, M, K);
  cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16BF, N, M, N);

  size_t ws = static_cast<size_t>(workspace_bytes);
  cublasLtMatmulAlgo_t algo{};
  if (!lt_cache_lookup(1, M, N, K, 0, workspace_bytes, &algo)) {
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
    cublasLtMatmulHeuristicResult_t res{};
    int returned = 0;
    rc = check_lt(cublasLtMatmulAlgoGetHeuristic(g_lt, op, a_desc, b_desc, c_desc, c_desc, pref, 1, &res, &returned),
                  "mxfp8 heuristic");
    cublasLtMatmulPreferenceDestroy(pref);
    if (!rc && returned > 0) {
      algo = res.algo;
      lt_cache_store(1, M, N, K, 0, workspace_bytes, algo);
    } else if (!rc) {
      rc = set_err(-3, "cublasLt returned 0 MXFP8 algos");
    }
  }
  if (!rc) {
    float alpha = 1.0f, beta = 0.0f;
    rc = check_lt(cublasLtMatmul(g_lt, op, &alpha, b_fp8_nk, a_desc, a_fp8, b_desc, &beta,
                                 out_bf16, c_desc, out_bf16, c_desc,
                                 &algo, workspace, ws, st), "mxfp8 matmul");
  }
  cublasLtMatrixLayoutDestroy(c_desc);
  cublasLtMatrixLayoutDestroy(b_desc);
  cublasLtMatrixLayoutDestroy(a_desc);
  cublasLtMatmulDescDestroy(op);
  return rc;
}

AIKO_API int32_t aiko_quantize_bf16_to_mxfp8_swizzled(
    uint8_t* out_fp8, uint8_t* out_sf_swizzled,
    const void* x_bf16, int32_t M, int32_t K, uint64_t stream) {
  if (M <= 0 || K <= 0) return 0;
  int num_k_blocks = K >> 5;
  int num_k_tiles = (num_k_blocks + 3) >> 2;
  int m_padded = ((M + 127) >> 7) * 128;
  dim3 grid((num_k_tiles * 4 + 31) >> 5, m_padded);
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  vllm::basalt_sm120::mxfp8_quantize_swizzled_sm120_kernel<__nv_bfloat16, false>
      <<<grid, 128, 0, st>>>(out_fp8, out_sf_swizzled,
                             static_cast<const __nv_bfloat16*>(x_bf16),
                             M, K, num_k_blocks, num_k_tiles, 0.0f, 0.0f);
  return check_cuda(cudaGetLastError(), "mxfp8_quantize_swizzled");
}

AIKO_API int32_t aiko_clamped_relu2_mxfp8_quant_swizzled(
    uint8_t* out_fp8, uint8_t* out_sf_swizzled,
    const void* x_bf16, int32_t M, int32_t K, float clamp_scale, uint64_t stream) {
  if (M <= 0 || K <= 0) return 0;
  int num_k_blocks = K >> 5;
  int num_k_tiles = (num_k_blocks + 3) >> 2;
  int m_padded = ((M + 127) >> 7) * 128;
  dim3 grid((num_k_tiles * 4 + 31) >> 5, m_padded);
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  vllm::basalt_sm120::mxfp8_quantize_swizzled_sm120_kernel<__nv_bfloat16, true>
      <<<grid, 128, 0, st>>>(out_fp8, out_sf_swizzled,
                             static_cast<const __nv_bfloat16*>(x_bf16),
                             M, K, num_k_blocks, num_k_tiles, clamp_scale, 1.0f / clamp_scale);
  return check_cuda(cudaGetLastError(), "clamped_relu2_mxfp8_quant");
}

AIKO_API int32_t aiko_quantize_weight_with_qscale_mxfp8(
    uint8_t* out_fp8, uint8_t* out_sf_swizzled,
    const void* w_bf16, const float* qscale_f32,
    int32_t N, int32_t K, uint64_t stream) {
  if (N <= 0 || K <= 0) return 0;
  int num_k_blocks = K >> 5;
  int num_k_tiles = (num_k_blocks + 3) >> 2;
  int k_sf_padded = num_k_tiles * 4;
  dim3 block(32, 4);
  dim3 grid((k_sf_padded + 3) / 4, N);
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  quantize_weight_qscale_mxfp8_kernel<<<grid, block, 0, st>>>(
      out_fp8, out_sf_swizzled, static_cast<const __nv_bfloat16*>(w_bf16),
      qscale_f32, N, K, num_k_blocks, num_k_tiles);
  return check_cuda(cudaGetLastError(), "quantize_weight_qscale_mxfp8");
}

AIKO_API int32_t aiko_bf16_to_f32(float* out, const void* in_bf16, int64_t n, uint64_t stream) {
  if (n <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  bf16_to_f32_kernel<<<(n + 255) / 256, 256, 0, st>>>(out, static_cast<const __nv_bfloat16*>(in_bf16), n);
  return check_cuda(cudaGetLastError(), "bf16_to_f32");
}

AIKO_API int32_t aiko_mxfp4_swizzle_scales(
    uint8_t* out_sf, const uint8_t* in_sf,
    int32_t E, int32_t N, int32_t K_blk, uint64_t stream) {
  int num_k_tiles = (K_blk + 3) >> 2;
  int K_blk_pad = num_k_tiles * 4;
  int N_pad = ((N + 127) >> 7) * 128;
  int64_t out_eb = static_cast<int64_t>(N_pad) * K_blk_pad;
  int64_t in_eb = static_cast<int64_t>(N) * K_blk;
  dim3 grid(static_cast<unsigned int>((out_eb + 255) / 256), E);
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  vllm::basalt_sm120::mxfp4_swizzle_scales_sm120_kernel<<<grid, 256, 0, st>>>(
      out_sf, in_sf, out_eb, in_eb, K_blk, N, K_blk, N_pad, K_blk_pad, num_k_tiles);
  return check_cuda(cudaGetLastError(), "mxfp4_swizzle_scales");
}

AIKO_API int32_t aiko_bf16_c12_encode(
    uint8_t* out_c12, int32_t* fail_flag, const void* w_bf16,
    int32_t N, int32_t K, uint64_t stream) {
  int64_t total_blocks = (static_cast<int64_t>(N) * K) / 256;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  vllm::basalt_sm120::bf16_c12_encode_sm120_kernel<<<(total_blocks + 3) / 4, 128, 0, st>>>(
      out_c12, fail_flag, static_cast<const uint16_t*>(w_bf16), total_blocks);
  return check_cuda(cudaGetLastError(), "bf16_c12_encode");
}

AIKO_API int32_t aiko_gemv_bf16(
    void* out, const void* x_bf16, const void* w_bf16,
    int32_t M, int32_t N, int32_t K, int32_t out_fp32, int32_t persist_l2, uint64_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  dim3 grid((N + 3) / 4, M);
  size_t smem_x = static_cast<size_t>(K) * sizeof(__nv_bfloat16);
  cudaError_t err;
  if (out_fp32) {
    if (persist_l2) {
      err = vllm::pdl::launch_pdl(
          vllm::basalt_sm120::bf16_w16a16_gemv_sm120_kernel<1, true, true, true>,
          grid, dim3(128), smem_x, st,
          out, static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(w_bf16),
          static_cast<int64_t>(K), static_cast<int64_t>(K), static_cast<int64_t>(N), M, N, K);
    } else {
      err = vllm::pdl::launch_pdl(
          vllm::basalt_sm120::bf16_w16a16_gemv_sm120_kernel<1, true, true, false>,
          grid, dim3(128), smem_x, st,
          out, static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(w_bf16),
          static_cast<int64_t>(K), static_cast<int64_t>(K), static_cast<int64_t>(N), M, N, K);
    }
  } else {
    if (persist_l2) {
      err = vllm::pdl::launch_pdl(
          vllm::basalt_sm120::bf16_w16a16_gemv_sm120_kernel<1, true, false, true>,
          grid, dim3(128), smem_x, st,
          out, static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(w_bf16),
          static_cast<int64_t>(K), static_cast<int64_t>(K), static_cast<int64_t>(N), M, N, K);
    } else {
      err = vllm::pdl::launch_pdl(
          vllm::basalt_sm120::bf16_w16a16_gemv_sm120_kernel<1, true, false, false>,
          grid, dim3(128), smem_x, st,
          out, static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(w_bf16),
          static_cast<int64_t>(K), static_cast<int64_t>(K), static_cast<int64_t>(N), M, N, K);
    }
  }
  return check_cuda(err, "gemv_bf16");
}

AIKO_API int32_t aiko_gemv_mxfp8(
    void* out_bf16, const void* x_bf16,
    const uint8_t* w_fp8, const uint8_t* w_sf_swizzled,
    const void* bias_bf16_or_null,
    int32_t M, int32_t N, int32_t K, float clamp_scale, uint64_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return 0;
  int num_k_tiles = ((K >> 5) + 3) >> 2;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  size_t smem_x = static_cast<size_t>(K) * sizeof(__nv_bfloat16);
  cudaError_t err;
  if (M == 1 && (K & 255) == 0 && (N & 7) == 0 && clamp_scale <= 0.0f && !bias_bf16_or_null) {
    dim3 grid((N + 7) / 8, 1);
    if (smem_x <= 49152) {
      err = vllm::pdl::launch_pdl(
          vllm::basalt_sm120::mxfp8_w8a16_gemv_coalesced_sm120_kernel<__nv_bfloat16, 1, false, true, false, false, 2>,
          grid, dim3(128), smem_x, st,
          static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(x_bf16),
          w_fp8, w_sf_swizzled, static_cast<const __nv_bfloat16*>(nullptr),
          M, N, K, num_k_tiles, 0.0f);
    } else {
      err = vllm::pdl::launch_pdl(
          vllm::basalt_sm120::mxfp8_w8a16_gemv_coalesced_sm120_kernel<__nv_bfloat16, 1, false, false, false, false, 2>,
          grid, dim3(128), 0, st,
          static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(x_bf16),
          w_fp8, w_sf_swizzled, static_cast<const __nv_bfloat16*>(nullptr),
          M, N, K, num_k_tiles, 0.0f);
    }
    return check_cuda(err, "gemv_mxfp8_coalesced");
  }
  dim3 grid((N + 3) / 4, M);
  if (clamp_scale > 0.0f) {
    if (bias_bf16_or_null) {
      err = vllm::pdl::launch_pdl(
          vllm::basalt_sm120::mxfp8_w8a16_gemv_sm120_kernel<__nv_bfloat16, 1, true, true, true, false>,
          grid, dim3(128), smem_x, st,
          static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(x_bf16),
          w_fp8, w_sf_swizzled, static_cast<const __nv_bfloat16*>(bias_bf16_or_null),
          M, N, K, num_k_tiles, clamp_scale);
    } else {
      err = vllm::pdl::launch_pdl(
          vllm::basalt_sm120::mxfp8_w8a16_gemv_sm120_kernel<__nv_bfloat16, 1, false, true, true, false>,
          grid, dim3(128), smem_x, st,
          static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(x_bf16),
          w_fp8, w_sf_swizzled, static_cast<const __nv_bfloat16*>(nullptr),
          M, N, K, num_k_tiles, clamp_scale);
    }
  } else {
    if (bias_bf16_or_null) {
      err = vllm::pdl::launch_pdl(
          vllm::basalt_sm120::mxfp8_w8a16_gemv_sm120_kernel<__nv_bfloat16, 1, true, true, false, false>,
          grid, dim3(128), smem_x, st,
          static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(x_bf16),
          w_fp8, w_sf_swizzled, static_cast<const __nv_bfloat16*>(bias_bf16_or_null),
          M, N, K, num_k_tiles, 0.0f);
    } else {
      err = vllm::pdl::launch_pdl(
          vllm::basalt_sm120::mxfp8_w8a16_gemv_sm120_kernel<__nv_bfloat16, 1, false, true, false, false>,
          grid, dim3(128), smem_x, st,
          static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(x_bf16),
          w_fp8, w_sf_swizzled, static_cast<const __nv_bfloat16*>(nullptr),
          M, N, K, num_k_tiles, 0.0f);
    }
  }
  return check_cuda(err, "gemv_mxfp8");
}

AIKO_API int32_t aiko_bf16_c12_gemv(
    void* out, const void* x_bf16, const uint8_t* w_c12,
    int32_t M, int32_t N, int32_t K, int32_t out_fp32, int32_t persist_l2, uint64_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  dim3 grid((N + 3) / 4, M);
  size_t smem_x = static_cast<size_t>(K) * sizeof(__nv_bfloat16);
  cudaError_t err;
  if (persist_l2) {
    err = vllm::pdl::launch_pdl(
        vllm::basalt_sm120::bf16_c12_gemv_sm120_kernel<1, true, true>,
        grid, dim3(128), smem_x, st,
        out, static_cast<const __nv_bfloat16*>(x_bf16),
        w_c12, static_cast<int64_t>(K), static_cast<int64_t>(N), M, N, K, out_fp32 != 0);
  } else {
    err = vllm::pdl::launch_pdl(
        vllm::basalt_sm120::bf16_c12_gemv_sm120_kernel<1, true, false>,
        grid, dim3(128), smem_x, st,
        out, static_cast<const __nv_bfloat16*>(x_bf16),
        w_c12, static_cast<int64_t>(K), static_cast<int64_t>(N), M, N, K, out_fp32 != 0);
  }
  return check_cuda(err, "bf16_c12_gemv");
}

AIKO_API int32_t aiko_embed_repeat_wide(
    void* out_streams_bf16, const void* tok_emb_bf16,
    const int32_t* token_ids, int32_t num_tokens, int32_t hidden, int32_t num_streams,
    uint64_t stream) {
  if (num_tokens <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  embed_repeat_wide_kernel<<<num_tokens, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_streams_bf16),
      static_cast<const __nv_bfloat16*>(tok_emb_bf16),
      token_ids, num_tokens, hidden, num_streams);
  return check_cuda(cudaGetLastError(), "embed_repeat_wide");
}

AIKO_API int32_t aiko_wide_write_read_rms_norm(
    void* new_streams_or_null, void* out1_bf16, void* out2_or_null,
    const void* streams_bf16, const void* update_or_null, const void* extra_or_null,
    const float* write_logit_or_null, const float* retention_logit_or_null, float max_forget,
    const float* read_logit1, const void* weight1_bf16, float eps1,
    const float* read_logit2_or_null, const void* weight2_or_null, float eps2,
    int32_t M, int32_t H, uint64_t stream) {
  if (M <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  bool dw = (update_or_null != nullptr);
  bool de = dw && (extra_or_null != nullptr);
  bool dr2 = (read_logit2_or_null != nullptr && weight2_or_null != nullptr);
#define LWR(W, E, R2) \
  vllm::pdl::launch_pdl(vllm::basalt_sm120::wide_write_read_rms_norm_sm120_kernel<W, E, R2>, \
      dim3(M), dim3(384), 0, st, \
      static_cast<__nv_bfloat16*>(new_streams_or_null), \
      static_cast<__nv_bfloat16*>(out1_bf16), \
      static_cast<__nv_bfloat16*>(out2_or_null), \
      static_cast<const __nv_bfloat16*>(streams_bf16), \
      static_cast<const __nv_bfloat16*>(update_or_null), \
      static_cast<const __nv_bfloat16*>(extra_or_null), \
      write_logit_or_null, retention_logit_or_null, max_forget, \
      read_logit1, static_cast<const __nv_bfloat16*>(weight1_bf16), eps1, \
      read_logit2_or_null, static_cast<const __nv_bfloat16*>(weight2_or_null), eps2, \
      static_cast<int64_t>(H) * 3, static_cast<int64_t>(H), static_cast<int64_t>(H), \
      static_cast<int64_t>(H), static_cast<int64_t>(H), H)
  cudaError_t err;
  if (!dw) err = dr2 ? LWR(false, false, true) : LWR(false, false, false);
  else if (!de) err = dr2 ? LWR(true, false, true) : LWR(true, false, false);
  else err = dr2 ? LWR(true, true, true) : LWR(true, true, false);
#undef LWR
  return check_cuda(err, "wide_write_read_rms_norm");
}

AIKO_API int32_t aiko_rms_norm_bf16(
    void* out_bf16, const void* x_bf16, const void* w_bf16,
    int32_t M, int32_t D, float eps, uint64_t stream) {
  if (M <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  rms_norm_bf16_kernel<<<M, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(x_bf16),
      static_cast<const __nv_bfloat16*>(w_bf16), D, eps);
  return check_cuda(cudaGetLastError(), "rms_norm_bf16");
}

AIKO_API int32_t aiko_layer_norm_bf16(
    void* out_bf16, const void* x_bf16, const void* w_bf16, const void* b_bf16,
    int32_t M, int32_t D, float eps, uint64_t stream) {
  if (M <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  layer_norm_bf16_kernel<<<M, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(x_bf16),
      static_cast<const __nv_bfloat16*>(w_bf16), static_cast<const __nv_bfloat16*>(b_bf16),
      D, eps);
  return check_cuda(cudaGetLastError(), "layer_norm_bf16");
}

AIKO_API int32_t aiko_add_bf16(
    void* out_bf16, const void* a_bf16, const void* b_bf16, int64_t n, uint64_t stream) {
  if (n <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  add_bf16_kernel<<<(n + 255) / 256, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(a_bf16),
      static_cast<const __nv_bfloat16*>(b_bf16), n);
  return check_cuda(cudaGetLastError(), "add_bf16");
}

AIKO_API int32_t aiko_clamped_relu2_bf16(
    void* out_bf16, const void* x_bf16, int64_t n, float clamp_scale, uint64_t stream) {
  if (n <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  vllm::strata_sm::clamped_relu2_cuda_kernel<__nv_bfloat16><<<(n + 1023) / 1024, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(x_bf16),
      n, clamp_scale, 1.0f / clamp_scale);
  return check_cuda(cudaGetLastError(), "clamped_relu2_bf16");
}

AIKO_API int32_t aiko_gdp_conv1d_qkv_prep(
    void* q_norm, void* k_exp, void* v_exp,
    const void* conv_state, const void* mixed_qkv, const void* conv_w,
    const int32_t* query_start_loc, const int32_t* state_indices,
    const uint8_t* has_init_state,
    int32_t T, int32_t num_seqs, int32_t H, int32_t HV, int32_t K_dim, int32_t V_dim,
    int32_t Hh, int32_t conv_k, int32_t null_block_id, uint64_t stream) {
  (void)HV; (void)K_dim; (void)conv_k;
  int32_t q_dim = H * 128;
  int32_t k_dim = H * Hh * 128;
  int32_t v_dim = H * Hh * V_dim;
  int32_t qkv_dim = q_dim + k_dim + v_dim;
  int32_t total_groups = H + 2 * H * Hh;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  dim3 grid((T + 31) >> 5, (total_groups + 3) >> 2);
  vllm::basalt_sm120::gdp_conv1d_qkv_prep_sm120_kernel<<<grid, 128, 0, st>>>(
      static_cast<__nv_bfloat16*>(q_norm), static_cast<__nv_bfloat16*>(k_exp),
      static_cast<__nv_bfloat16*>(v_exp), static_cast<const __nv_bfloat16*>(conv_state),
      static_cast<const __nv_bfloat16*>(mixed_qkv), static_cast<const __nv_bfloat16*>(conv_w),
      query_start_loc, state_indices, reinterpret_cast<const bool*>(has_init_state),
      static_cast<int64_t>(qkv_dim), static_cast<int64_t>(4), static_cast<int64_t>(1),
      static_cast<int64_t>(qkv_dim) * 3, static_cast<int64_t>(3), static_cast<int64_t>(1),
      T, num_seqs, H, Hh, null_block_id);
  return check_cuda(cudaGetLastError(), "gdp_conv1d_qkv_prep");
}

AIKO_API int32_t aiko_gdp_conv1d_state_write(
    void* conv_state, const void* mixed_qkv,
    const int32_t* query_start_loc, const int32_t* state_indices,
    const uint8_t* has_init_state,
    int32_t num_seqs, int32_t DIM, int32_t conv_k, int32_t null_block_id, uint64_t stream) {
  (void)conv_k;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  dim3 grid((DIM + 255) / 256, num_seqs);
  vllm::basalt_sm120::gdp_conv1d_state_write_sm120_kernel<<<grid, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(conv_state), static_cast<const __nv_bfloat16*>(mixed_qkv),
      query_start_loc, state_indices, reinterpret_cast<const bool*>(has_init_state),
      DIM, static_cast<int64_t>(DIM) * 3, 3, 1, DIM, num_seqs, null_block_id);
  return check_cuda(cudaGetLastError(), "gdp_conv1d_state_write");
}

AIKO_API int32_t aiko_gdp_gates_expand(
    float* g_exp, float* beta_exp,
    const void* decay_bf16, const void* beta_bf16,
    const float* a_log, const float* dt_bias,
    int32_t T, int32_t H, int32_t Hh, uint64_t stream) {
  int64_t total = static_cast<int64_t>(T) * H;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  vllm::basalt_sm120::gdp_gates_expand_sm120_kernel<<<(total + 255) / 256, 256, 0, st>>>(
      g_exp, beta_exp, static_cast<const __nv_bfloat16*>(decay_bf16),
      static_cast<const __nv_bfloat16*>(beta_bf16), a_log, dt_bias,
      H, 1, H * Hh, Hh, 1, 0.0f, false, T, H, Hh);
  return check_cuda(cudaGetLastError(), "gdp_gates_expand");
}

AIKO_API int32_t aiko_gdp_decode(
    void* out_bf16, const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const void* decay_bf16, const void* beta_bf16,
    const float* a_log, const float* dt_bias,
    float* ssm_state_f32, const int32_t* state_indices, const int32_t* query_start_loc,
    int32_t num_seqs, int32_t H, int32_t HV, int32_t V_dim, int32_t Hh,
    int32_t null_block_id, uint64_t stream) {
  if (num_seqs <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  dim3 grid(V_dim / 16, HV, num_seqs);
  cudaError_t err = vllm::pdl::launch_pdl(
      vllm::basalt_sm120::gdp_decode_warp_sm120_kernel<__nv_bfloat16, int32_t>,
      grid, dim3(128), 0, st,
      static_cast<__nv_bfloat16*>(out_bf16),
      static_cast<const __nv_bfloat16*>(q_bf16),
      static_cast<const __nv_bfloat16*>(k_bf16),
      static_cast<const __nv_bfloat16*>(v_bf16),
      static_cast<const __nv_bfloat16*>(decay_bf16),
      static_cast<const __nv_bfloat16*>(beta_bf16),
      a_log, dt_bias, ssm_state_f32, state_indices, query_start_loc,
      static_cast<const int32_t*>(nullptr),
      static_cast<int64_t>(HV) * V_dim, static_cast<int64_t>(V_dim),
      static_cast<int64_t>(H) * 128, 128,
      static_cast<int64_t>(Hh) * H * 128, 128, static_cast<int64_t>(H) * 128,
      static_cast<int64_t>(Hh) * HV * V_dim, static_cast<int64_t>(V_dim), static_cast<int64_t>(HV) * V_dim,
      static_cast<int64_t>(H), 1,
      static_cast<int64_t>(H) * Hh, static_cast<int64_t>(Hh), 1,
      static_cast<int64_t>(HV) * V_dim * 128, static_cast<int64_t>(V_dim) * 128, 128,
      1, 1, H, HV, V_dim, Hh, 0.0f, false, static_cast<int64_t>(null_block_id));
  return check_cuda(err, "gdp_decode");
}

AIKO_API int32_t aiko_gdp_prefill_scan(
    void* out_bf16, float* ssm_state_f32, void* records_ws,
    const void* q_norm, const void* k_exp, const void* v_exp,
    const float* g_exp, const float* beta_exp,
    const int32_t* query_start_loc, const int32_t* state_indices,
    const uint8_t* has_init_state,
    int32_t T, int32_t num_seqs, int32_t H, int32_t HV, int32_t V_dim,
    int32_t null_block_id, uint64_t stream) {
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  auto* rec_ptr = static_cast<vllm::basalt_sm120::GdpScanRecord*>(records_ws);
  int total_rec = T * H;
  vllm::basalt_sm120::gdp_prefill_record_sm120_kernel<<<(total_rec + 7) / 8, 256, 0, st>>>(
      rec_ptr, static_cast<const __nv_bfloat16*>(k_exp), g_exp, beta_exp, T, H);
  int32_t e1 = check_cuda(cudaGetLastError(), "gdp_prefill_record");
  if (e1 != 0) return e1;
  dim3 grid(H, V_dim / 16, num_seqs);
  vllm::basalt_sm120::gdp_prefill_scan_sm120_kernel<16>
      <<<grid, 16 * vllm::basalt_sm120::kGdpScanLanes, 0, st>>>(
          static_cast<__nv_bfloat16*>(out_bf16), ssm_state_f32,
          static_cast<const __nv_bfloat16*>(q_norm),
          static_cast<const __nv_bfloat16*>(k_exp),
          static_cast<const __nv_bfloat16*>(v_exp),
          rec_ptr, query_start_loc, state_indices,
          reinterpret_cast<const bool*>(has_init_state),
          static_cast<int64_t>(HV) * V_dim * 128,
          static_cast<int64_t>(V_dim) * 128, 128, H, null_block_id);
  return check_cuda(cudaGetLastError(), "gdp_prefill_scan");
}

AIKO_API int32_t aiko_rmsnorm_gated_silu(
    void* out_bf16, const void* x_bf16, const void* gate_bf16, const void* w_bf16,
    int32_t M, int32_t D, float eps, uint64_t stream) {
  if (M <= 0) return 0;
  int num_groups = D / 64;
  dim3 grid((M * num_groups + 3) / 4);
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  cudaError_t err = vllm::pdl::launch_pdl(
      vllm::basalt_sm120::rmsnorm_gated_silu_g64_sm120_kernel<__nv_bfloat16, __nv_bfloat16>,
      grid, dim3(128), 0, st,
      static_cast<__nv_bfloat16*>(out_bf16),
      static_cast<const __nv_bfloat16*>(x_bf16),
      static_cast<const __nv_bfloat16*>(gate_bf16),
      static_cast<const __nv_bfloat16*>(w_bf16),
      D, D, D, M, num_groups, eps);
  return check_cuda(err, "rmsnorm_gated_silu");
}

AIKO_API int32_t aiko_kv_pack_fp8_ds_mla(
    uint8_t* kv_cache_528b, const void* k_bf16, const void* v_bf16,
    const int32_t* slot_ids, int32_t num_tokens, uint64_t stream) {
  if (num_tokens <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  kv_pack_fp8_ds_mla_kernel<<<num_tokens, 256, 0, st>>>(
      kv_cache_528b, static_cast<const __nv_bfloat16*>(k_bf16),
      static_cast<const __nv_bfloat16*>(v_bf16), slot_ids, num_tokens);
  return check_cuda(cudaGetLastError(), "kv_pack_fp8_ds_mla");
}

AIKO_API int32_t aiko_sparse_mqa_fp8_decode(
    void* out_bf16, float* lse_f32, float* partial_out, float* partial_lse,
    const void* q_bf16, const uint8_t* kv_528b, const int32_t* indices,
    const int32_t* topk_len_or_null,
    int32_t num_tokens, int32_t H, int32_t seq_kv, int32_t index_topk,
    float sm_scale, int32_t n_splits, uint64_t stream) {
  if (num_tokens <= 0) return 0;
  float sm_log2 = sm_scale * 1.4426950408889634f;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  dim3 g1(num_tokens, (H + 15) / 16, n_splits);
  cudaError_t e1 = vllm::pdl::launch_pdl(
      vllm::basalt_sm120::sparse_mqa_fp8_split_sm120_kernel<__nv_bfloat16>,
      g1, dim3(256), 0, st, partial_out, partial_lse,
      static_cast<const __nv_bfloat16*>(q_bf16), kv_528b, indices, topk_len_or_null,
      static_cast<int64_t>(H) * 256, 256, 528, index_topk, seq_kv, H, index_topk,
      sm_log2, n_splits);
  if (e1 != cudaSuccess) return check_cuda(e1, "sparse_mqa_fp8_split");
  dim3 g2(num_tokens, H);
  cudaError_t e2 = vllm::pdl::launch_pdl(
      vllm::basalt_sm120::sparse_mqa_fp8_merge_sm120_kernel<__nv_bfloat16>,
      g2, dim3(256), 0, st, static_cast<__nv_bfloat16*>(out_bf16), lse_f32,
      partial_out, partial_lse,
      static_cast<int64_t>(H) * 256, 256, H, 1, H, n_splits);
  return check_cuda(e2, "sparse_mqa_fp8_merge");
}

AIKO_API int32_t aiko_sparse_mqa_fp8_prefill_causal(
    void* out_bf16, const void* q_bf16, const uint8_t* kv_528b,
    const int32_t* q_positions, int32_t num_tokens, int32_t H,
    int32_t seq_kv, float sm_scale, uint64_t stream) {
  if (num_tokens <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  dim3 grid(num_tokens, H);
  sparse_mqa_fp8_prefill_causal_kernel<<<grid, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(q_bf16),
      kv_528b, q_positions, num_tokens, H, seq_kv, sm_scale);
  return check_cuda(cudaGetLastError(), "sparse_mqa_fp8_prefill_causal");
}

AIKO_API int32_t aiko_dsa_radix_topk(
    int32_t* out_indices, const float* scores, const int32_t* row_ends,
    int32_t num_rows, int32_t score_stride, int32_t topk, uint64_t stream) {
  if (num_rows <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  vllm::strata_sm::dsa_radix_topk_prefill_kernel<<<num_rows, 1024, 0, st>>>(
      out_indices, scores, row_ends, score_stride, topk);
  return check_cuda(cudaGetLastError(), "dsa_radix_topk");
}

AIKO_API int32_t aiko_sigmoid_bias_topk(
    float* out_weights, int32_t* out_ids,
    const float* logits_f32, const float* bias_f32,
    int32_t num_tokens, int32_t num_experts, int32_t topk,
    float routed_scale, int32_t bias_on_logits, uint64_t stream) {
  if (num_tokens <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  if (bias_on_logits) {
    vllm::strata_sm::sigmoid_bias_topk_kernel<4, true, false><<<num_tokens, 128, 0, st>>>(
        out_weights, out_ids, logits_f32, bias_f32, nullptr, num_experts,
        num_experts, topk, routed_scale);
  } else {
    vllm::strata_sm::sigmoid_bias_topk_kernel<4, false, false><<<num_tokens, 128, 0, st>>>(
        out_weights, out_ids, logits_f32, bias_f32, nullptr, num_experts,
        num_experts, topk, routed_scale);
  }
  return check_cuda(cudaGetLastError(), "sigmoid_bias_topk");
}

AIKO_API int32_t aiko_mxfp4_w4a16_moe_clamped_relu2(
    void* out_bf16, void* ws_inter_bf16, const void* a_bf16,
    const uint8_t* w1_fp4, const uint8_t* w1_sf,
    const uint8_t* w2_fp4, const uint8_t* w2_sf,
    const float* topk_weights_f32, const int32_t* topk_ids,
    int32_t M, int32_t N, int32_t K, int32_t E, int32_t topk,
    float clamp_scale, int32_t* meta_ws_or_null, int32_t sf_is_swizzled,
    const void* norm_weight_or_null, float norm_eps, uint64_t stream) {
  (void)meta_ws_or_null;
  if (M <= 0) return 0;
  int64_t w1_eb = static_cast<int64_t>(N) * (K >> 1);
  int64_t w2_eb = static_cast<int64_t>(K) * (N >> 1);
  int num_k_tiles = ((K >> 5) + 3) >> 2;
  int num_n_tiles = ((N >> 5) + 3) >> 2;
  int64_t w1_sfb = sf_is_swizzled
      ? (static_cast<int64_t>(((N + 127) >> 7) * 128) * (num_k_tiles * 4))
      : (static_cast<int64_t>(N) * (K >> 5));
  int64_t w2_sfb = sf_is_swizzled
      ? (static_cast<int64_t>(((K + 127) >> 7) * 128) * (num_n_tiles * 4))
      : (static_cast<int64_t>(K) * (N >> 5));
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));

  dim3 g1((N + 15) / 16, M * topk);
  size_t smem_a = static_cast<size_t>(K) * sizeof(__nv_bfloat16);
  cudaError_t e1 = sf_is_swizzled
      ? vllm::pdl::launch_pdl(
            vllm::basalt_sm120::mxfp4_w4a16_moe_w1_clamped_relu2_kernel<__nv_bfloat16, int32_t, true, true>,
            g1, dim3(128), smem_a, st,
            static_cast<__nv_bfloat16*>(ws_inter_bf16), static_cast<const __nv_bfloat16*>(a_bf16),
            w1_fp4, w1_sf, topk_ids, M, N, K, E, topk, w1_eb, w1_sfb, num_k_tiles, clamp_scale)
      : vllm::pdl::launch_pdl(
            vllm::basalt_sm120::mxfp4_w4a16_moe_w1_clamped_relu2_kernel<__nv_bfloat16, int32_t, true, false>,
            g1, dim3(128), smem_a, st,
            static_cast<__nv_bfloat16*>(ws_inter_bf16), static_cast<const __nv_bfloat16*>(a_bf16),
            w1_fp4, w1_sf, topk_ids, M, N, K, E, topk, w1_eb, w1_sfb, num_k_tiles, clamp_scale);
  if (e1 != cudaSuccess) return check_cuda(e1, "mxfp4_moe_w1");

  dim3 g2((K + 3) / 4, M);
  cudaError_t e2 = sf_is_swizzled
      ? vllm::pdl::launch_pdl(
            vllm::basalt_sm120::mxfp4_w4a16_moe_w2_reduce_kernel<__nv_bfloat16, int32_t, true>,
            g2, dim3(128), 0, st,
            static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(ws_inter_bf16),
            w2_fp4, w2_sf, topk_ids, topk_weights_f32, M, N, K, E, topk, w2_eb, w2_sfb, num_n_tiles)
      : vllm::pdl::launch_pdl(
            vllm::basalt_sm120::mxfp4_w4a16_moe_w2_reduce_kernel<__nv_bfloat16, int32_t, false>,
            g2, dim3(128), 0, st,
            static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(ws_inter_bf16),
            w2_fp4, w2_sf, topk_ids, topk_weights_f32, M, N, K, E, topk, w2_eb, w2_sfb, num_n_tiles);
  if (e2 != cudaSuccess) return check_cuda(e2, "mxfp4_moe_w2");

  if (norm_weight_or_null != nullptr) {
    cudaError_t e3 = vllm::pdl::launch_pdl(
        vllm::basalt_sm120::mxfp4_moe_rmsnorm_inplace_kernel<__nv_bfloat16>,
        dim3(M), dim3(256), 0, st,
        static_cast<__nv_bfloat16*>(out_bf16),
        static_cast<const __nv_bfloat16*>(norm_weight_or_null), norm_eps, K);
    return check_cuda(e3, "mxfp4_moe_rmsnorm");
  }
  return 0;
}

AIKO_API int32_t aiko_megatron_norm_concat(
    void* out_bf16, const void* emb_bf16, const void* hid_bf16,
    const void* we_bf16, const void* wh_bf16,
    int32_t M, int32_t dim, int32_t col_start, int32_t col_end, float eps, uint64_t stream) {
  if (M <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  vllm::strata_sm::megatron_norm_concat_bf16_kernel<<<M, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(emb_bf16),
      static_cast<const __nv_bfloat16*>(hid_bf16), static_cast<const __nv_bfloat16*>(we_bf16),
      static_cast<const __nv_bfloat16*>(wh_bf16),
      dim, dim, col_end - col_start, dim, col_start, col_end, eps);
  return check_cuda(cudaGetLastError(), "megatron_norm_concat");
}

AIKO_API int32_t aiko_residual_add_two_rms_norm(
    void* out_bf16, const void* res_bf16, const void* routed_bf16,
    const void* shared_bf16, const void* w_bf16,
    int32_t M, int32_t dim, float eps, uint64_t stream) {
  if (M <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  vllm::strata_sm::residual_add_two_rms_norm_bf16_kernel<<<M, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(res_bf16),
      static_cast<const __nv_bfloat16*>(routed_bf16),
      static_cast<const __nv_bfloat16*>(shared_bf16),
      static_cast<const __nv_bfloat16*>(w_bf16), dim, dim, dim, dim, dim, eps);
  return check_cuda(cudaGetLastError(), "residual_add_two_rms_norm");
}

AIKO_API int32_t aiko_sparse_mqa_fp8_decode_causal_devpos(
    void* out_bf16, const void* q_bf16, const uint8_t* kv_528b,
    const int32_t* dev_pos, int32_t H, float sm_scale, uint64_t stream) {
  if (H <= 0) return 0;
  float sm_log2 = sm_scale * 1.4426950408889634f;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  sparse_mqa_fp8_decode_causal_devpos_kernel<<<H, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(q_bf16),
      kv_528b, dev_pos, H, sm_log2);
  return check_cuda(cudaGetLastError(), "sparse_mqa_fp8_decode_causal_devpos");
}

AIKO_API int32_t aiko_sample_filter_f32(
    AikoSampleFilterOut* out_struct, float* ws_max, int32_t* ws_idx,
    const float* logits, int32_t V, float inv_temp, float min_p_logit_cutoff,
    uint64_t stream) {
  if (V <= 0) return 0;
  constexpr int32_t kBlocks = 256;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  sample_filter_pass1_max_kernel<<<kBlocks, 256, 0, st>>>(ws_max, ws_idx, logits, V);
  sample_filter_reduce_reset_kernel<<<1, 256, 0, st>>>(out_struct, ws_max, ws_idx, kBlocks);
  sample_filter_pass2_collect_kernel<<<kBlocks, 256, 0, st>>>(
      out_struct, logits, V, inv_temp, min_p_logit_cutoff);
  return check_cuda(cudaGetLastError(), "sample_filter_f32");
}

AIKO_API int32_t aiko_argmax_f32(
    int32_t* out_idx, const float* logits, int32_t M, int32_t V, uint64_t stream) {
  if (M <= 0 || V <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  argmax_f32_kernel<<<M, 256, 0, st>>>(out_idx, logits, M, V);
  return check_cuda(cudaGetLastError(), "argmax_f32");
}

}  // extern "C"
