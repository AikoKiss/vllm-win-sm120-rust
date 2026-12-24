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
#include <cstdlib>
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
#include "../quantization/bf16_screened_lm_head.cu"

extern "C" {
int32_t aiko_cutlass_mxfp8_mxfp4_group_mm_sm120(
    void* out_bf16, const uint8_t* a_fp8, const uint8_t* b_fp4,
    const uint8_t* a_sf, const uint8_t* b_sf,
    const int32_t* problem_sizes, const int32_t* expert_offsets,
    const int32_t* sf_offsets, const int32_t* active_expert_ids,
    int32_t num_groups, int32_t M, int32_t N, int32_t K,
    void* workspace, uint64_t workspace_bytes, uint64_t stream);
const char* aiko_cutlass_last_error_str(void);
}

namespace {

static cublasLtHandle_t g_lt = nullptr;
static int32_t g_device = 0;
static int32_t g_sm_arch = 0;
static int32_t g_last_err = 0;
static char g_last_err_str[256] = "ok";

struct StreamLtEntry {
  cudaStream_t st;
  cublasLtHandle_t h;
};
static StreamLtEntry g_lt_pool[4] = {};

struct LtAlgoCacheEntry {
  int32_t valid;
  int32_t kind;  // 0 = bf16, 1 = mxfp8
  int32_t M, N, K;
  int32_t out_fp32;
  uint64_t ws_bytes;
  cublasLtMatmulDesc_t op;  // populated for kind == 0 (immutable BF16 desc)
  cublasLtMatrixLayout_t a_desc;
  cublasLtMatrixLayout_t b_desc;
  cublasLtMatrixLayout_t c_desc;
  cublasLtMatmulAlgo_t algo;
};
static constexpr int kLtAlgoCacheCap = 8192;
static constexpr int kLtHashCap = 16384; // power-of-2 open-addressed index (1-based into g_lt_cache)
static LtAlgoCacheEntry g_lt_cache[kLtAlgoCacheCap] = {};
static int32_t g_lt_hash[kLtHashCap] = {};
static int g_lt_cache_count = 0;
static uint32_t g_lt_cache_gen = 1;
static std::mutex g_lt_cache_mu;

struct LtBucketAlgoEntry {
  int32_t valid;
  int32_t kind;
  int32_t M_bucket, N, K;
  int32_t out_fp32;
  uint64_t ws_bytes;
  cublasLtMatmulAlgo_t algo;
};
static constexpr int kLtBucketCacheCap = 1024;
static LtBucketAlgoEntry g_lt_bucket_cache[kLtBucketCacheCap] = {};
static int g_lt_bucket_count = 0;

static inline int32_t lt_bucket_m(int32_t M) {
  if (M <= 1) return 1;
  if (M <= 2) return 2;
  if (M <= 4) return 4;
  if (M <= 8) return 8;
  if (M <= 16) return 16;
  if (M <= 32) return 32;
  if (M <= 64) return 64;
  if (M <= 128) return 128;
  if (M <= 256) return 256;
  if (M <= 512) return 512;
  if (M <= 1024) return 1024;
  if (M <= 2048) return 2048;
  if (M <= 4096) return 4096;
  if (M <= 8192) return 8192;
  if (M <= 16384) return 16384;
  return 32768;
}

static inline uint32_t lt_hash_key(int32_t kind, int32_t M, int32_t N, int32_t K,
                                   int32_t out_fp32, uint64_t ws_bytes) {
  uint32_t h = (static_cast<uint32_t>(kind) * 2654435761u) ^
               (static_cast<uint32_t>(M) * 2246822519u) ^
               (static_cast<uint32_t>(N) * 3266489917u) ^
               (static_cast<uint32_t>(K) * 668265263u) ^
               (static_cast<uint32_t>(out_fp32) * 374761393u) ^
               static_cast<uint32_t>(ws_bytes >> 12);
  h ^= h >> 16;
  h *= 0x85ebca6bu;
  h ^= h >> 13;
  return h;
}

static bool lt_bucket_algo_lookup(int32_t kind, int32_t M_bucket, int32_t N, int32_t K,
                                  int32_t out_fp32, uint64_t ws_bytes,
                                  cublasLtMatmulAlgo_t* out_algo) {
  std::lock_guard<std::mutex> lk(g_lt_cache_mu);
  for (int i = 0; i < g_lt_bucket_count; ++i) {
    const auto& e = g_lt_bucket_cache[i];
    if (e.valid && e.kind == kind && e.M_bucket == M_bucket && e.N == N && e.K == K &&
        e.out_fp32 == out_fp32 && e.ws_bytes == ws_bytes) {
      *out_algo = e.algo;
      return true;
    }
  }
  return false;
}

static void lt_bucket_algo_store(int32_t kind, int32_t M, int32_t N, int32_t K,
                                 int32_t out_fp32, uint64_t ws_bytes,
                                 const cublasLtMatmulAlgo_t& algo) {
  const int32_t mb = lt_bucket_m(M);
  std::lock_guard<std::mutex> lk(g_lt_cache_mu);
  for (int i = 0; i < g_lt_bucket_count; ++i) {
    auto& e = g_lt_bucket_cache[i];
    if (e.valid && e.kind == kind && e.M_bucket == mb && e.N == N && e.K == K &&
        e.out_fp32 == out_fp32 && e.ws_bytes == ws_bytes) {
      if (M == mb) {
        e.algo = algo;
      }
      return;
    }
  }
  if (g_lt_bucket_count < kLtBucketCacheCap) {
    auto& e = g_lt_bucket_cache[g_lt_bucket_count++];
    e.valid = 1;
    e.kind = kind;
    e.M_bucket = mb;
    e.N = N;
    e.K = K;
    e.out_fp32 = out_fp32;
    e.ws_bytes = ws_bytes;
    e.algo = algo;
  }
}

static cublasLtHandle_t get_lt_handle(cudaStream_t st) {
  for (int i = 0; i < 4; ++i) {
    if (g_lt_pool[i].h != nullptr && g_lt_pool[i].st == st) {
      return g_lt_pool[i].h;
    }
  }
  std::lock_guard<std::mutex> lk(g_lt_cache_mu);
  for (int i = 0; i < 4; ++i) {
    if (g_lt_pool[i].h != nullptr && g_lt_pool[i].st == st) {
      return g_lt_pool[i].h;
    }
  }
  for (int i = 0; i < 4; ++i) {
    if (g_lt_pool[i].h == nullptr) {
      cublasLtHandle_t h = nullptr;
      if (cublasLtCreate(&h) == CUBLAS_STATUS_SUCCESS) {
        g_lt_pool[i].st = st;
        g_lt_pool[i].h = h;
        return h;
      }
      break;
    }
  }
  return g_lt;
}

static LtAlgoCacheEntry* lt_cache_lookup(int32_t kind, int32_t M, int32_t N, int32_t K,
                                         int32_t out_fp32, uint64_t ws_bytes) {
  static constexpr int kTlsCap = 1024;
  static thread_local uint32_t tl_gen = 0;
  static thread_local LtAlgoCacheEntry* tl_entries[kTlsCap] = {};
  const uint32_t gen = g_lt_cache_gen;
  if (tl_gen != gen) {
    std::memset(tl_entries, 0, sizeof(tl_entries));
    tl_gen = gen;
  }
  const uint32_t h = lt_hash_key(kind, M, N, K, out_fp32, ws_bytes);
  const int slot = static_cast<int>(h & (kTlsCap - 1));
  LtAlgoCacheEntry* te = tl_entries[slot];
  if (te && te->valid && te->kind == kind && te->M == M && te->N == N && te->K == K &&
      te->out_fp32 == out_fp32 && te->ws_bytes == ws_bytes) {
    return te;
  }
  std::lock_guard<std::mutex> lk(g_lt_cache_mu);
  uint32_t mask = static_cast<uint32_t>(kLtHashCap - 1);
  uint32_t idx = h & mask;
  for (int probe = 0; probe < kLtHashCap; ++probe) {
    int32_t entry_plus1 = g_lt_hash[idx];
    if (entry_plus1 == 0) break;
    auto& e = g_lt_cache[entry_plus1 - 1];
    if (e.valid && e.kind == kind && e.M == M && e.N == N && e.K == K &&
        e.out_fp32 == out_fp32 && e.ws_bytes == ws_bytes) {
      tl_entries[slot] = &e;
      return &e;
    }
    idx = (idx + 1) & mask;
  }
  return nullptr;
}

static LtAlgoCacheEntry* lt_cache_store(int32_t kind, int32_t M, int32_t N, int32_t K,
                                        int32_t out_fp32, uint64_t ws_bytes,
                                        cublasLtMatmulDesc_t op,
                                        cublasLtMatrixLayout_t a_desc,
                                        cublasLtMatrixLayout_t b_desc,
                                        cublasLtMatrixLayout_t c_desc,
                                        const cublasLtMatmulAlgo_t& algo) {
  const uint32_t h = lt_hash_key(kind, M, N, K, out_fp32, ws_bytes);
  std::lock_guard<std::mutex> lk(g_lt_cache_mu);
  uint32_t mask = static_cast<uint32_t>(kLtHashCap - 1);
  uint32_t idx = h & mask;
  for (int probe = 0; probe < kLtHashCap; ++probe) {
    int32_t entry_plus1 = g_lt_hash[idx];
    if (entry_plus1 == 0) {
      if (g_lt_cache_count >= kLtAlgoCacheCap) return nullptr;
      const int new_i = g_lt_cache_count++;
      auto& e = g_lt_cache[new_i];
      e.kind = kind;
      e.M = M;
      e.N = N;
      e.K = K;
      e.out_fp32 = out_fp32;
      e.ws_bytes = ws_bytes;
      e.op = op;
      e.a_desc = a_desc;
      e.b_desc = b_desc;
      e.c_desc = c_desc;
      e.algo = algo;
      e.valid = 1;
      g_lt_hash[idx] = new_i + 1;
      return &e;
    }
    auto& e = g_lt_cache[entry_plus1 - 1];
    if (e.valid && e.kind == kind && e.M == M && e.N == N && e.K == K &&
        e.out_fp32 == out_fp32 && e.ws_bytes == ws_bytes) {
      return &e;
    }
    idx = (idx + 1) & mask;
  }
  return nullptr;
}

/* Lazy-allocated fixed scratch for Split-KV MMA MQA kernels (2.02 MB, graph-safe) */
static constexpr int32_t kMqaMaxM = 16;
static constexpr int32_t kMqaMaxSplits = 8;
static constexpr int32_t kMqaMaxH = 16;
struct MqaSplitScratch {
  float* partial_o = nullptr;  // [kMqaMaxM * kMqaMaxSplits * kMqaMaxH * 256]
  float* partial_m = nullptr;  // [kMqaMaxM * kMqaMaxSplits * kMqaMaxH]
  float* partial_l = nullptr;  // [kMqaMaxM * kMqaMaxSplits * kMqaMaxH]
};
static MqaSplitScratch g_mqa_split = {};
static std::mutex g_mqa_split_mu;

static bool ensure_mqa_split_scratch() {
  if (g_mqa_split.partial_o != nullptr) return true;
  std::lock_guard<std::mutex> lk(g_mqa_split_mu);
  if (g_mqa_split.partial_o != nullptr) return true;
  const size_t n_ml = static_cast<size_t>(kMqaMaxM) * kMqaMaxSplits * kMqaMaxH;
  const size_t n_o = n_ml * 256;
  if (cudaMalloc(&g_mqa_split.partial_o, n_o * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&g_mqa_split.partial_m, n_ml * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&g_mqa_split.partial_l, n_ml * sizeof(float)) != cudaSuccess) {
    if (g_mqa_split.partial_o) { cudaFree(g_mqa_split.partial_o); g_mqa_split.partial_o = nullptr; }
    if (g_mqa_split.partial_m) { cudaFree(g_mqa_split.partial_m); g_mqa_split.partial_m = nullptr; }
    if (g_mqa_split.partial_l) { cudaFree(g_mqa_split.partial_l); g_mqa_split.partial_l = nullptr; }
    return false;
  }
  return true;
}

static void free_mqa_split_scratch() {
  std::lock_guard<std::mutex> lk(g_mqa_split_mu);
  if (g_mqa_split.partial_o) { cudaFree(g_mqa_split.partial_o); g_mqa_split.partial_o = nullptr; }
  if (g_mqa_split.partial_m) { cudaFree(g_mqa_split.partial_m); g_mqa_split.partial_m = nullptr; }
  if (g_mqa_split.partial_l) { cudaFree(g_mqa_split.partial_l); g_mqa_split.partial_l = nullptr; }
}

/* Lazy-allocated scratch for 2-stage fused BF16-intermediate WY GDP prefill */
struct GdpWyScratch {
  int32_t cap_chunks_h = 0;  // max(max_chunks * H)
  int32_t cap_chunks = 0;
  int32_t cap_seqs = 0;
  __nv_bfloat16* W = nullptr;     // [cap_chunks_h, 48, 128]
  __nv_bfloat16* U = nullptr;     // [cap_chunks_h, 48, 64]
  __nv_bfloat16* M_qk = nullptr;  // [cap_chunks_h, 16, 48]
  float* G_chunk = nullptr;       // [cap_chunks_h, 48]
  float* decay = nullptr;         // [cap_chunks_h]
  int32_t* chunk_seq = nullptr;      // [cap_chunks]
  int32_t* chunk_tok0 = nullptr;     // [cap_chunks]
  int32_t* chunk_len = nullptr;      // [cap_chunks]
  int32_t* seq_chunk_off = nullptr;  // [cap_seqs + 1]
  int32_t* total_chunks = nullptr;   // [1]
};
static GdpWyScratch g_gdp_wy = {};
static std::mutex g_gdp_wy_mu;
static int32_t g_mqa_splits_override = 0;

static void free_gdp_wy_scratch_locked() {
  if (g_gdp_wy.W) { cudaFree(g_gdp_wy.W); g_gdp_wy.W = nullptr; }
  if (g_gdp_wy.U) { cudaFree(g_gdp_wy.U); g_gdp_wy.U = nullptr; }
  if (g_gdp_wy.M_qk) { cudaFree(g_gdp_wy.M_qk); g_gdp_wy.M_qk = nullptr; }
  if (g_gdp_wy.G_chunk) { cudaFree(g_gdp_wy.G_chunk); g_gdp_wy.G_chunk = nullptr; }
  if (g_gdp_wy.decay) { cudaFree(g_gdp_wy.decay); g_gdp_wy.decay = nullptr; }
  if (g_gdp_wy.chunk_seq) { cudaFree(g_gdp_wy.chunk_seq); g_gdp_wy.chunk_seq = nullptr; }
  if (g_gdp_wy.chunk_tok0) { cudaFree(g_gdp_wy.chunk_tok0); g_gdp_wy.chunk_tok0 = nullptr; }
  if (g_gdp_wy.chunk_len) { cudaFree(g_gdp_wy.chunk_len); g_gdp_wy.chunk_len = nullptr; }
  if (g_gdp_wy.seq_chunk_off) { cudaFree(g_gdp_wy.seq_chunk_off); g_gdp_wy.seq_chunk_off = nullptr; }
  if (g_gdp_wy.total_chunks) { cudaFree(g_gdp_wy.total_chunks); g_gdp_wy.total_chunks = nullptr; }
  g_gdp_wy.cap_chunks_h = 0;
  g_gdp_wy.cap_chunks = 0;
  g_gdp_wy.cap_seqs = 0;
}

static bool ensure_gdp_wy_scratch(int32_t need_chunks, int32_t H, int32_t need_seqs) {
  const int32_t need_ch = need_chunks * H;
  if (need_ch <= g_gdp_wy.cap_chunks_h && need_chunks <= g_gdp_wy.cap_chunks &&
      need_seqs <= g_gdp_wy.cap_seqs && g_gdp_wy.W != nullptr) {
    return true;
  }
  std::lock_guard<std::mutex> lk(g_gdp_wy_mu);
  if (need_ch <= g_gdp_wy.cap_chunks_h && need_chunks <= g_gdp_wy.cap_chunks &&
      need_seqs <= g_gdp_wy.cap_seqs && g_gdp_wy.W != nullptr) {
    return true;
  }
  if (need_ch > g_gdp_wy.cap_chunks_h || g_gdp_wy.W == nullptr) {
    const int32_t cap_ch = std::max(need_ch, g_gdp_wy.cap_chunks_h);
    if (g_gdp_wy.W) { cudaFree(g_gdp_wy.W); g_gdp_wy.W = nullptr; }
    if (g_gdp_wy.U) { cudaFree(g_gdp_wy.U); g_gdp_wy.U = nullptr; }
    if (g_gdp_wy.M_qk) { cudaFree(g_gdp_wy.M_qk); g_gdp_wy.M_qk = nullptr; }
    if (g_gdp_wy.G_chunk) { cudaFree(g_gdp_wy.G_chunk); g_gdp_wy.G_chunk = nullptr; }
    if (g_gdp_wy.decay) { cudaFree(g_gdp_wy.decay); g_gdp_wy.decay = nullptr; }
    const size_t sz_ch = static_cast<size_t>(cap_ch);
    bool ok = true;
    ok &= (cudaMalloc(&g_gdp_wy.W, sz_ch * 48 * 128 * sizeof(__nv_bfloat16)) == cudaSuccess);
    ok &= (cudaMalloc(&g_gdp_wy.U, sz_ch * 48 * 64 * sizeof(__nv_bfloat16)) == cudaSuccess);
    ok &= (cudaMalloc(&g_gdp_wy.M_qk, sz_ch * 16 * 48 * sizeof(__nv_bfloat16)) == cudaSuccess);
    ok &= (cudaMalloc(&g_gdp_wy.G_chunk, sz_ch * 48 * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&g_gdp_wy.decay, sz_ch * sizeof(float)) == cudaSuccess);
    if (!ok) {
      free_gdp_wy_scratch_locked();
      return false;
    }
    g_gdp_wy.cap_chunks_h = cap_ch;
  }
  if (need_chunks > g_gdp_wy.cap_chunks || g_gdp_wy.chunk_seq == nullptr) {
    const int32_t cap_c = std::max(need_chunks, std::max(g_gdp_wy.cap_chunks, 256));
    if (g_gdp_wy.chunk_seq) { cudaFree(g_gdp_wy.chunk_seq); g_gdp_wy.chunk_seq = nullptr; }
    if (g_gdp_wy.chunk_tok0) { cudaFree(g_gdp_wy.chunk_tok0); g_gdp_wy.chunk_tok0 = nullptr; }
    if (g_gdp_wy.chunk_len) { cudaFree(g_gdp_wy.chunk_len); g_gdp_wy.chunk_len = nullptr; }
    bool ok = true;
    ok &= (cudaMalloc(&g_gdp_wy.chunk_seq, static_cast<size_t>(cap_c) * sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMalloc(&g_gdp_wy.chunk_tok0, static_cast<size_t>(cap_c) * sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMalloc(&g_gdp_wy.chunk_len, static_cast<size_t>(cap_c) * sizeof(int32_t)) == cudaSuccess);
    if (!ok) {
      free_gdp_wy_scratch_locked();
      return false;
    }
    g_gdp_wy.cap_chunks = cap_c;
  }
  if (need_seqs > g_gdp_wy.cap_seqs || g_gdp_wy.seq_chunk_off == nullptr) {
    const int32_t cap_s = std::max(need_seqs, std::max(g_gdp_wy.cap_seqs, 64));
    if (g_gdp_wy.seq_chunk_off) { cudaFree(g_gdp_wy.seq_chunk_off); g_gdp_wy.seq_chunk_off = nullptr; }
    if (g_gdp_wy.total_chunks) { cudaFree(g_gdp_wy.total_chunks); g_gdp_wy.total_chunks = nullptr; }
    bool ok = true;
    ok &= (cudaMalloc(&g_gdp_wy.seq_chunk_off, static_cast<size_t>(cap_s + 1) * sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMalloc(&g_gdp_wy.total_chunks, sizeof(int32_t)) == cudaSuccess);
    if (!ok) {
      free_gdp_wy_scratch_locked();
      return false;
    }
    g_gdp_wy.cap_seqs = cap_s;
  }
  return true;
}

static void free_gdp_wy_scratch() {
  std::lock_guard<std::mutex> lk(g_gdp_wy_mu);
  free_gdp_wy_scratch_locked();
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
  // LPT scheduling: longest causal rows launch first to eliminate wave-tail stalls.
  int32_t tok = static_cast<int32_t>(gridDim.x - 1 - blockIdx.x);
  int32_t h = blockIdx.y;
  if (tok < 0 || tok >= num_tokens || h >= H) return;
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

/* 2-pass lossless GPU min_p filter for V=262,144 FP32 logits (supports grid.y = M). */
__global__ void __launch_bounds__(256)
sample_filter_pass1_max_kernel(
    float* __restrict__ block_max, int32_t* __restrict__ block_idx,
    const float* __restrict__ logits, int32_t V) {
  const int32_t row = blockIdx.y;
  const float* lrow = logits + static_cast<int64_t>(row) * V;
  float* bmax = block_max + static_cast<int64_t>(row) * gridDim.x;
  int32_t* bidx = block_idx + static_cast<int64_t>(row) * gridDim.x;
  float best = -INFINITY;
  int32_t bi = 0;
  for (int32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < V;
       i += gridDim.x * blockDim.x) {
    float v = lrow[i];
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
    bmax[blockIdx.x] = fb;
    bidx[blockIdx.x] = fi;
  }
}

__global__ void __launch_bounds__(256)
sample_filter_reduce_reset_kernel(
    AikoSampleFilterOut* __restrict__ out,
    const float* __restrict__ block_max, const int32_t* __restrict__ block_idx,
    int32_t num_blocks) {
  const int32_t row = blockIdx.y;
  AikoSampleFilterOut* orow = out + row;
  const float* bmax = block_max + static_cast<int64_t>(row) * num_blocks;
  const int32_t* bidx = block_idx + static_cast<int64_t>(row) * num_blocks;
  float best = -INFINITY;
  int32_t bi = 0;
  for (int32_t i = threadIdx.x; i < num_blocks; i += blockDim.x) {
    float v = bmax[i];
    int32_t idx = bidx[i];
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
    orow->max_logit = fb;
    orow->argmax = fi;
    orow->count = 0;
    orow->overflow = 0;
  }
}

__global__ void __launch_bounds__(256)
sample_filter_pass2_collect_kernel(
    AikoSampleFilterOut* __restrict__ out,
    const float* __restrict__ logits, int32_t V,
    float inv_temp, float min_p_cutoff) {
  const int32_t row = blockIdx.y;
  AikoSampleFilterOut* orow = out + row;
  const float* lrow = logits + static_cast<int64_t>(row) * V;
  const float max_l = orow->max_logit;
  for (int32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < V;
       i += gridDim.x * blockDim.x) {
    float v = lrow[i];
    if (!isfinite(v)) continue;
    float scaled = (v - max_l) * inv_temp;
    if (scaled >= min_p_cutoff) {
      int32_t pos = atomicAdd(&orow->count, 1);
      if (pos < AIKO_SAMPLE_FILTER_MAX) {
        orow->ids[pos] = i;
        orow->logits[pos] = v;
      } else {
        orow->overflow = 1;
      }
    }
  }
}

/* ---- Phase 2: Native MTP & Speculative Verify Kernels ---- */

__global__ void __launch_bounds__(256)
add_rms_norm_bf16_kernel(
    __nv_bfloat16* __restrict__ out_norm, __nv_bfloat16* __restrict__ out_res,
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ w, int32_t D, float eps) {
  const int32_t row = blockIdx.x;
  const int64_t off = static_cast<int64_t>(row) * D;
  const __nv_bfloat16* ar = a + off;
  const __nv_bfloat16* br = b + off;
  __nv_bfloat16* nr = out_norm + off;
  __nv_bfloat16* rr = out_res ? (out_res + off) : nullptr;
  float ss = 0.0f;
  for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
    __nv_bfloat16 sum_b = __float2bfloat16_rn(__bfloat162float(ar[i]) + __bfloat162float(br[i]));
    if (rr) rr[i] = sum_b;
    float v = __bfloat162float(sum_b);
    ss = fmaf(v, v, ss);
  }
  __shared__ float sw[8];
  int wp = threadIdx.x >> 5, ln = threadIdx.x & 31;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (ln == 0) sw[wp] = ss;
  __syncthreads();
  float tot = sw[0] + sw[1] + sw[2] + sw[3] + sw[4] + sw[5] + sw[6] + sw[7];
  float inv = rsqrtf(tot / static_cast<float>(D) + eps);
  for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
    float v = rr ? __bfloat162float(rr[i])
                 : __bfloat162float(__float2bfloat16_rn(__bfloat162float(ar[i]) + __bfloat162float(br[i])));
    nr[i] = __float2bfloat16_rn(v * inv * __bfloat162float(w[i]));
  }
}

__global__ void __launch_bounds__(256)
embed_gather_bf16_kernel(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ emb,
    const int32_t* __restrict__ ids, int32_t M, int32_t H) {
  int32_t tok = blockIdx.x;
  if (tok >= M) return;
  int32_t tid = ids[tok];
  const uint4* src = reinterpret_cast<const uint4*>(emb + static_cast<int64_t>(tid) * H);
  uint4* dst = reinterpret_cast<uint4*>(out + static_cast<int64_t>(tok) * H);
  int32_t hu4 = H >> 3;
  for (int32_t i = threadIdx.x; i < hu4; i += blockDim.x) dst[i] = src[i];
}

__global__ void __launch_bounds__(64)
kv_write_bf16_kernel(
    __nv_bfloat16* __restrict__ kv_512,
    const __nv_bfloat16* __restrict__ k_bf16,
    const __nv_bfloat16* __restrict__ v_bf16,
    const int32_t* __restrict__ slot_ids, int32_t M) {
  int32_t tok = blockIdx.x;
  if (tok >= M) return;
  int32_t slot = slot_ids[tok];
  if (slot < 0) return;
  int32_t tid = threadIdx.x;  // 0..63 -> 32 uint4 for K + 32 uint4 for V
  uint4* dst = reinterpret_cast<uint4*>(kv_512 + static_cast<int64_t>(slot) * 512);
  if (tid < 32) {
    dst[tid] = reinterpret_cast<const uint4*>(k_bf16 + static_cast<int64_t>(tok) * 256)[tid];
  } else {
    dst[tid] = reinterpret_cast<const uint4*>(v_bf16 + static_cast<int64_t>(tok) * 256)[tid - 32];
  }
}

/* CUDA-graph-safe causal BF16 MQA decode/verify (D=256, [seq_kv, 512], dim3(H, M)). */
__global__ void __launch_bounds__(256)
mqa_bf16_decode_causal_devpos_kernel(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ kv_512, const int32_t* __restrict__ dev_pos_arr,
    int32_t M, int32_t H, float sm_scale_log2) {
  const int32_t h = blockIdx.x;
  const int32_t tok = blockIdx.y;
  if (h >= H || tok >= M) return;
  const int32_t max_pos = dev_pos_arr[tok];
  const int32_t tid = threadIdx.x;  // 0..255
  const int32_t wp = tid >> 5;
  const int32_t ln = tid & 31;
  const float qv = __bfloat162float(q[(static_cast<int64_t>(tok) * H + h) * 256 + tid]) * sm_scale_log2;

  float m = -INFINITY;
  float l = 0.0f;
  float acc = 0.0f;
  __shared__ float s_dot[8];
  for (int32_t kv_i = 0; kv_i <= max_pos; ++kv_i) {
    const __nv_bfloat16* row = kv_512 + static_cast<int64_t>(kv_i) * 512;
    const float kv = __bfloat162float(__ldg(row + tid));
    const float vv = __bfloat162float(__ldg(row + 256 + tid));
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
  out[(static_cast<int64_t>(tok) * H + h) * 256 + tid] =
      __float2bfloat16_rn(l > 0.0f ? (acc / l) : 0.0f);
}

/* CUDA-graph-safe causal FP8 MQA verify (D=256, 528B KV rows, dim3(H, M)). */
__global__ void __launch_bounds__(256)
sparse_mqa_fp8_verify_causal_devpos_kernel(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ kv_528b, const int32_t* __restrict__ dev_pos_arr,
    int32_t M, int32_t H, float sm_scale_log2) {
  const int32_t h = blockIdx.x;
  const int32_t tok = blockIdx.y;
  if (h >= H || tok >= M) return;
  const int32_t max_pos = dev_pos_arr[tok];
  const int32_t tid = threadIdx.x;
  const int32_t wp = tid >> 5;
  const int32_t ln = tid & 31;
  const int32_t g = tid >> 7;
  const float qv = __bfloat162float(q[(static_cast<int64_t>(tok) * H + h) * 256 + tid]) * sm_scale_log2;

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
  out[(static_cast<int64_t>(tok) * H + h) * 256 + tid] =
      __float2bfloat16_rn(l > 0.0f ? (acc / l) : 0.0f);
}

/* Race-free speculative conv1d state writer:
 * Loads old 3 taps from conv_state_slots[prev_slot, c, 0..3] into registers FIRST,
 * then writes shifted taps for every verify step m=0..M-1 into slot m. */
__global__ void __launch_bounds__(256)
gdp_conv1d_spec_state_write_kernel(
    __nv_bfloat16* __restrict__ conv_slots,
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const int32_t* __restrict__ prev_slot_dev,
    const uint8_t* __restrict__ has_init_dev,
    int32_t M, int32_t DIM) {
  int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= DIM) return;
  __nv_bfloat16 t0 = __float2bfloat16_rn(0.0f);
  __nv_bfloat16 t1 = __float2bfloat16_rn(0.0f);
  __nv_bfloat16 t2 = __float2bfloat16_rn(0.0f);
  int32_t ps = prev_slot_dev[0];
  if (has_init_dev[0] != 0 && ps >= 0) {
    const __nv_bfloat16* old_ptr = conv_slots + (static_cast<int64_t>(ps) * DIM + c) * 3;
    t0 = old_ptr[0];
    t1 = old_ptr[1];
    t2 = old_ptr[2];
  }
  for (int32_t m = 0; m < M; ++m) {
    __nv_bfloat16 x = mixed_qkv[static_cast<int64_t>(m) * DIM + c];
    t0 = t1;
    t1 = t2;
    t2 = x;
    __nv_bfloat16* dst = conv_slots + (static_cast<int64_t>(m) * DIM + c) * 3;
    dst[0] = t0;
    dst[1] = t1;
    dst[2] = t2;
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

/* ---- Fast 528B FP8 -> BF16 [seq_kv, 512] ([K(256)|V(256)]) Dequantizer ---- */
__global__ void __launch_bounds__(128)
kv_dequant_fp8_to_bf16_kernel(
    __nv_bfloat16* __restrict__ out_512,
    const uint8_t* __restrict__ kv_528b, int32_t seq_kv) {
  int32_t row = blockIdx.x;
  if (row >= seq_kv) return;
  const int32_t tid = threadIdx.x;  // 0..127 -> 4 bytes each = 512B K+V
  const uint8_t* src = kv_528b + static_cast<int64_t>(row) * 528;
  const float* sc = reinterpret_cast<const float*>(src + 512);
  const float scale = sc[tid >> 5];  // 0..31 -> sc[0], 32..63 -> sc[1], 64..95 -> sc[2], 96..127 -> sc[3]
  uint32_t q4 = *reinterpret_cast<const uint32_t*>(src + tid * 4);
  float f[4];
  vllm::basalt_sm120::e4m3x4_to_f32(q4, f);
  __nv_bfloat162 b0 = __floats2bfloat162_rn(f[0] * scale, f[1] * scale);
  __nv_bfloat162 b1 = __floats2bfloat162_rn(f[2] * scale, f[3] * scale);
  uint2 pack;
  pack.x = *reinterpret_cast<uint32_t*>(&b0);
  pack.y = *reinterpret_cast<uint32_t*>(&b1);
  *reinterpret_cast<uint2*>(out_512 + static_cast<int64_t>(row) * 512 + tid * 4) = pack;
}

/* ---- Inline PTX mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 helper ---- */
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const float (&c)[4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#else
  (void)d; (void)a; (void)b; (void)c;
#endif
}

__device__ __forceinline__ void aiko_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr));
#else
  r0 = r1 = r2 = r3 = 0u;
  (void)smem_ptr;
#endif
}

/* ---- 2-stage fused BF16-intermediate WY GDP Prefill (BT=16, Ns=48, H=24, V=64, K=128) ---- */
static constexpr int32_t kGdpWyBt = 16;
static constexpr int32_t kGdpWyNs = 48;  // 3 * BT

__global__ void __launch_bounds__(32)
gdp_wy_plan_chunks_kernel(
    int32_t* __restrict__ chunk_seq,
    int32_t* __restrict__ chunk_tok0,
    int32_t* __restrict__ chunk_len,
    int32_t* __restrict__ seq_chunk_off,
    int32_t* __restrict__ total_chunks_out,
    const int32_t* __restrict__ query_start_loc,
    int32_t num_seqs) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  int32_t c = 0;
  for (int32_t s = 0; s < num_seqs; ++s) {
    seq_chunk_off[s] = c;
    const int32_t bos = query_start_loc[s];
    const int32_t eos = query_start_loc[s + 1];
    for (int32_t t = bos; t < eos; t += kGdpWyBt) {
      chunk_seq[c] = s;
      chunk_tok0[c] = t;
      chunk_len[c] = min(kGdpWyBt, eos - t);
      ++c;
    }
  }
  seq_chunk_off[num_seqs] = c;
  total_chunks_out[0] = c;
}

__global__ void __launch_bounds__(128)
gdp_wy_stage1_bf16_kernel(
    __nv_bfloat16* __restrict__ ws_W,      // [C, H, 48, 128]
    __nv_bfloat16* __restrict__ ws_U,      // [C, H, 48, 64]
    __nv_bfloat16* __restrict__ ws_M_qk,   // [C, H, 16, 48]
    float* __restrict__ ws_G_chunk,        // [C, H, 48]
    float* __restrict__ ws_decay,          // [C, H]
    const __nv_bfloat16* __restrict__ q_norm,
    const __nv_bfloat16* __restrict__ k_exp,
    const __nv_bfloat16* __restrict__ v_exp,
    const float* __restrict__ g_exp,
    const float* __restrict__ beta_exp,
    const int32_t* __restrict__ chunk_tok0,
    const int32_t* __restrict__ chunk_len,
    const int32_t* __restrict__ total_chunks_ptr,
    int32_t H) {
  const int32_t c = static_cast<int32_t>(blockIdx.y);
  if (c >= total_chunks_ptr[0]) return;
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid_g = lane & 3;
  const int32_t ld_r = lane & 15;
  const int32_t ld_c = (lane >> 4) << 3;

  const int32_t tok0 = chunk_tok0[c];
  const int32_t len = chunk_len[c];
  const int32_t ns = len * 3;
  const int64_t ch = static_cast<int64_t>(c) * H + h;

  constexpr int kAld = 49;  // bank-conflict-free stride for 48x48 FP32 matrices
  __shared__ __align__(16) __nv_bfloat16 s_K[kGdpWyNs][136];  // 13,056 B
  __shared__ __align__(16) __nv_bfloat16 s_V[kGdpWyNs][72];   //  6,912 B
  __shared__ __align__(16) __nv_bfloat16 s_Q[kGdpWyBt][136];  //  4,352 B
  __shared__ __align__(16) float s_A[kGdpWyNs][kAld];         //  9,408 B (reused for s_T_bf16[48][56])
  __shared__ __align__(16) float s_T[kGdpWyNs][kAld];         //  9,408 B
  __shared__ float s_G[kGdpWyNs];
  __shared__ float s_b[kGdpWyNs];
  __shared__ float s_bexpG[kGdpWyNs];

  // 1. Async-load K[48, 128], V[48, 64], Q[16, 128] via cp.async
  if (len == kGdpWyBt) {
    for (int idx = tid; idx < kGdpWyNs * 16; idx += 128) {
      const int row = idx >> 4;
      const int c8 = idx & 15;
      const int64_t g_row = static_cast<int64_t>(tok0) * 3 + row;
      vllm::basalt_sm120::cp_async_cg_16(
          &s_K[row][c8 * 8], k_exp + (g_row * H + h) * 128 + c8 * 8);
    }
    for (int idx = tid; idx < kGdpWyNs * 8; idx += 128) {
      const int row = idx >> 3;
      const int c8 = idx & 7;
      const int64_t g_row = static_cast<int64_t>(tok0) * 3 + row;
      vllm::basalt_sm120::cp_async_cg_16(
          &s_V[row][c8 * 8], v_exp + (g_row * H + h) * 64 + c8 * 8);
    }
    for (int idx = tid; idx < kGdpWyBt * 16; idx += 128) {
      const int row = idx >> 4;
      const int c8 = idx & 15;
      vllm::basalt_sm120::cp_async_cg_16(
          &s_Q[row][c8 * 8],
          q_norm + (static_cast<int64_t>(tok0 + row) * H + h) * 128 + c8 * 8);
    }
    vllm::basalt_sm120::cp_async_commit();
  } else {
    for (int idx = tid; idx < kGdpWyNs * 16; idx += 128) {
      const int row = idx >> 4;
      const int c8 = idx & 15;
      if (row < ns) {
        const int64_t g_row = static_cast<int64_t>(tok0) * 3 + row;
        vllm::basalt_sm120::cp_async_cg_16(
            &s_K[row][c8 * 8], k_exp + (g_row * H + h) * 128 + c8 * 8);
      } else {
        *reinterpret_cast<uint4*>(&s_K[row][c8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    for (int idx = tid; idx < kGdpWyNs * 8; idx += 128) {
      const int row = idx >> 3;
      const int c8 = idx & 7;
      if (row < ns) {
        const int64_t g_row = static_cast<int64_t>(tok0) * 3 + row;
        vllm::basalt_sm120::cp_async_cg_16(
            &s_V[row][c8 * 8], v_exp + (g_row * H + h) * 64 + c8 * 8);
      } else {
        *reinterpret_cast<uint4*>(&s_V[row][c8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    for (int idx = tid; idx < kGdpWyBt * 16; idx += 128) {
      const int row = idx >> 4;
      const int c8 = idx & 15;
      if (row < len) {
        vllm::basalt_sm120::cp_async_cg_16(
            &s_Q[row][c8 * 8],
            q_norm + (static_cast<int64_t>(tok0 + row) * H + h) * 128 + c8 * 8);
      } else {
        *reinterpret_cast<uint4*>(&s_Q[row][c8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    vllm::basalt_sm120::cp_async_commit();
  }

  // Parallel prefix sum of g_exp[0..47] in Warp 0 + parallel expf across 48 threads
  if (warp == 0) {
    const int64_t gb0 = (static_cast<int64_t>(tok0) * 3 + lane) * H + h;
    float g0 = (lane < ns) ? g_exp[gb0] : 0.0f;
    float b0 = (lane < ns) ? beta_exp[gb0] : 0.0f;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      float prev = __shfl_up_sync(0xffffffffu, g0, off);
      if (lane >= off) g0 += prev;
    }
    const float sum32 = __shfl_sync(0xffffffffu, g0, 31);
    s_G[lane] = g0;
    s_b[lane] = b0;
    s_bexpG[lane] = b0 * expf(g0);
    ws_G_chunk[ch * kGdpWyNs + lane] = g0;

    if (lane < 16) {
      const int idx1 = 32 + lane;
      const int64_t gb1 = (static_cast<int64_t>(tok0) * 3 + idx1) * H + h;
      float g1 = (idx1 < ns) ? g_exp[gb1] : 0.0f;
      float b1 = (idx1 < ns) ? beta_exp[gb1] : 0.0f;
#pragma unroll
      for (int off = 1; off < 16; off <<= 1) {
        float prev = __shfl_up_sync(0x0000ffffu, g1, off);
        if (lane >= off) g1 += prev;
      }
      g1 += sum32;
      s_G[idx1] = g1;
      s_b[idx1] = b1;
      s_bexpG[idx1] = b1 * expf(g1);
      ws_G_chunk[ch * kGdpWyNs + idx1] = g1;
      if (lane == 15) {
        ws_decay[ch] = expf(g1);
      }
    }
  }
  for (int idx = tid; idx < kGdpWyNs * kGdpWyNs; idx += 128) {
    const int r = idx / kGdpWyNs;
    const int col = idx - r * kGdpWyNs;
    s_A[r][col] = 0.0f;
    s_T[r][col] = (r == col) ? 1.0f : 0.0f;
  }
  vllm::basalt_sm120::cp_async_wait0();
  __syncthreads();

  // 2. Strictly lower-triangular A[i, j] = b[i] * exp(G[i] - G[j]) * (K[i] · K[j])
  for (int tile = warp; tile < 18; tile += 4) {
    const int mt = tile / 6;
    const int nt = tile - mt * 6;
    const int m0 = mt * 16;
    const int n0 = nt * 8;
    if (m0 + 15 <= n0) continue;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int d0 = 0; d0 < 128; d0 += 16) {
      uint32_t af[4];
      af[0] = *reinterpret_cast<const uint32_t*>(&s_K[m0 + gid][d0 + tid_g * 2]);
      af[1] = *reinterpret_cast<const uint32_t*>(&s_K[m0 + gid + 8][d0 + tid_g * 2]);
      af[2] = *reinterpret_cast<const uint32_t*>(&s_K[m0 + gid][d0 + 8 + tid_g * 2]);
      af[3] = *reinterpret_cast<const uint32_t*>(&s_K[m0 + gid + 8][d0 + 8 + tid_g * 2]);
      uint32_t bf[2];
      bf[0] = *reinterpret_cast<const uint32_t*>(&s_K[n0 + gid][d0 + tid_g * 2]);
      bf[1] = *reinterpret_cast<const uint32_t*>(&s_K[n0 + gid][d0 + 8 + tid_g * 2]);
      mma_m16n8k16_bf16(acc, af, bf, acc);
    }
    const int r0 = m0 + gid;
    const int r1 = r0 + 8;
    const int c0 = n0 + tid_g * 2;
    const int c1 = c0 + 1;
    if (r0 < ns && c0 < r0) s_A[r0][c0] = s_b[r0] * expf(s_G[r0] - s_G[c0]) * acc[0];
    if (r0 < ns && c1 < r0) s_A[r0][c1] = s_b[r0] * expf(s_G[r0] - s_G[c1]) * acc[1];
    if (r1 < ns && c0 < r1) s_A[r1][c0] = s_b[r1] * expf(s_G[r1] - s_G[c0]) * acc[2];
    if (r1 < ns && c1 < r1) s_A[r1][c1] = s_b[r1] * expf(s_G[r1] - s_G[c1]) * acc[3];
  }
  // Simultaneously compute M_qk[16, 48] = causal_decayed(Q @ K^T) using s_K before scaling
  __nv_bfloat16* M_out = ws_M_qk + ch * (kGdpWyBt * kGdpWyNs);
  for (int nt = warp; nt < 6; nt += 4) {
    const int n0 = nt * 8;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int d0 = 0; d0 < 128; d0 += 16) {
      uint32_t af[4];
      af[0] = *reinterpret_cast<const uint32_t*>(&s_Q[gid][d0 + tid_g * 2]);
      af[1] = *reinterpret_cast<const uint32_t*>(&s_Q[gid + 8][d0 + tid_g * 2]);
      af[2] = *reinterpret_cast<const uint32_t*>(&s_Q[gid][d0 + 8 + tid_g * 2]);
      af[3] = *reinterpret_cast<const uint32_t*>(&s_Q[gid + 8][d0 + 8 + tid_g * 2]);
      uint32_t bf[2];
      bf[0] = *reinterpret_cast<const uint32_t*>(&s_K[n0 + gid][d0 + tid_g * 2]);
      bf[1] = *reinterpret_cast<const uint32_t*>(&s_K[n0 + gid][d0 + 8 + tid_g * 2]);
      mma_m16n8k16_bf16(acc, af, bf, acc);
    }
    const int r0 = gid;
    const int r1 = gid + 8;
    const int c0 = n0 + tid_g * 2;
    const int c1 = c0 + 1;
    const int lim0 = r0 * 3 + 2;
    const int lim1 = r1 * 3 + 2;
    const float g0 = (r0 < len) ? s_G[lim0] : 0.0f;
    const float g1 = (r1 < len) ? s_G[lim1] : 0.0f;
    const float m00 = (r0 < len && c0 <= lim0) ? expf(g0 - s_G[c0]) * acc[0] : 0.0f;
    const float m01 = (r0 < len && c1 <= lim0) ? expf(g0 - s_G[c1]) * acc[1] : 0.0f;
    const float m10 = (r1 < len && c0 <= lim1) ? expf(g1 - s_G[c0]) * acc[2] : 0.0f;
    const float m11 = (r1 < len && c1 <= lim1) ? expf(g1 - s_G[c1]) * acc[3] : 0.0f;
    *reinterpret_cast<__nv_bfloat162*>(M_out + r0 * kGdpWyNs + c0) = __floats2bfloat162_rn(m00, m01);
    *reinterpret_cast<__nv_bfloat162*>(M_out + r1 * kGdpWyNs + c0) = __floats2bfloat162_rn(m10, m11);
  }
  __syncthreads();

  // 3. Exact FP32 3x16 block unit lower-triangular inversion: T = (I + A)^{-1}
  //    4 __syncthreads() total instead of 47!
  //    Phase 3a: 48 threads invert the 3 diagonal 16x16 blocks T00, T11, T22 directly in SMEM (0 spills!)
  if (tid < 48) {
    const int blk = tid >> 4;       // 0, 1, 2
    const int col = tid & 15;       // 0..15 within block
    const int b0 = blk * 16;
    for (int i = col + 1; i < 16; ++i) {
      float val = -s_A[b0 + i][b0 + col];
      for (int m = col + 1; m < i; ++m) {
        val = fmaf(-s_A[b0 + i][b0 + m], s_T[b0 + m][b0 + col], val);
      }
      s_T[b0 + i][b0 + col] = val;
    }
  }
  __syncthreads();

  //    Phase 3b: Compute X10 = A10 @ T00, X21 = A21 @ T11, X20 = A20 @ T00
  //    Store temporarily in unused upper-triangular blocks of s_T (01, 12, 02).
  for (int idx = tid; idx < 256; idx += 128) {
    const int r = idx >> 4;
    const int c_i = idx & 15;
    float x10 = 0.0f, x21 = 0.0f, x20 = 0.0f;
#pragma unroll
    for (int k = c_i; k < 16; ++k) {
      const float t00_kc = s_T[k][c_i];
      x10 = fmaf(s_A[16 + r][k], t00_kc, x10);
      x20 = fmaf(s_A[32 + r][k], t00_kc, x20);
      x21 = fmaf(s_A[32 + r][16 + k], s_T[16 + k][16 + c_i], x21);
    }
    s_T[r][16 + c_i] = x10;
    s_T[16 + r][32 + c_i] = x21;
    s_T[r][32 + c_i] = x20;
  }
  __syncthreads();

  //    Phase 3c: T10 = -T11 @ X10, T21 = -T22 @ X21
  for (int idx = tid; idx < 256; idx += 128) {
    const int r = idx >> 4;
    const int c_i = idx & 15;
    float t10 = 0.0f, t21 = 0.0f;
    for (int k = 0; k <= r; ++k) {
      t10 = fmaf(s_T[16 + r][16 + k], s_T[k][16 + c_i], t10);
      t21 = fmaf(s_T[32 + r][32 + k], s_T[16 + k][32 + c_i], t21);
    }
    s_T[16 + r][c_i] = -t10;
    s_T[32 + r][16 + c_i] = -t21;
  }
  __syncthreads();

  //    Phase 3d: Y20 = X20 + A21 @ T10 (overwrite upper block 02)
  for (int idx = tid; idx < 256; idx += 128) {
    const int r = idx >> 4;
    const int c_i = idx & 15;
    float y20 = s_T[r][32 + c_i];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      y20 = fmaf(s_A[32 + r][16 + k], s_T[16 + k][c_i], y20);
    }
    s_T[r][32 + c_i] = y20;
  }
  __syncthreads();

  //    Phase 3e: T20 = -T22 @ Y20
  for (int idx = tid; idx < 256; idx += 128) {
    const int r = idx >> 4;
    const int c_i = idx & 15;
    float t20 = 0.0f;
    for (int k = 0; k <= r; ++k) {
      t20 = fmaf(s_T[32 + r][32 + k], s_T[k][32 + c_i], t20);
    }
    s_T[32 + r][c_i] = -t20;
  }
  __syncthreads();

  // 4. Convert lower-triangular s_T -> s_T_bf16 (reusing s_A storage, stride 56) & scale s_K, s_V in-place
  __nv_bfloat16* s_T_bf16 = reinterpret_cast<__nv_bfloat16*>(s_A);
  constexpr int kTld = 56;
  for (int idx = tid; idx < kGdpWyNs * kGdpWyNs; idx += 128) {
    const int r = idx / kGdpWyNs;
    const int col = idx - r * kGdpWyNs;
    s_T_bf16[r * kTld + col] = __float2bfloat16_rn((col <= r) ? s_T[r][col] : 0.0f);
  }
  for (int idx = tid; idx < kGdpWyNs * 64; idx += 128) {
    const int r = idx >> 6;
    const int c2 = (idx & 63) * 2;
    const float sc = s_bexpG[r];
    __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&s_K[r][c2]);
    float2 f = __bfloat1622float2(b);
    *reinterpret_cast<__nv_bfloat162*>(&s_K[r][c2]) = __floats2bfloat162_rn(f.x * sc, f.y * sc);
  }
  for (int idx = tid; idx < kGdpWyNs * 32; idx += 128) {
    const int r = idx >> 5;
    const int c2 = (idx & 31) * 2;
    const float sc = s_b[r];
    __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&s_V[r][c2]);
    float2 f = __bfloat1622float2(b);
    *reinterpret_cast<__nv_bfloat162*>(&s_V[r][c2]) = __floats2bfloat162_rn(f.x * sc, f.y * sc);
  }
  __syncthreads();

  // 5. W_bf16[48, 128] = T_bf16[48, 48] @ K_scaled[48, 128] via ldmatrix.x4.trans + BF16 MMA
  __nv_bfloat16* W_out = ws_W + ch * (kGdpWyNs * 128);
  for (int tile = warp; tile < 24; tile += 4) {
    const int mt = tile >> 3;         // 0..2
    const int nt2 = tile & 7;         // 0..7 -> cols nt2*16 .. nt2*16+15
    const int m0 = mt * 16;
    const int n0 = nt2 * 16;
    const int r0 = m0 + gid;
    const int r1 = r0 + 8;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int kt = 0; kt < 3; ++kt) {
      const int k0 = kt * 16;
      if (k0 > m0 + 15) break;
      uint32_t af[4];
      af[0] = *reinterpret_cast<const uint32_t*>(s_T_bf16 + r0 * kTld + k0 + tid_g * 2);
      af[1] = *reinterpret_cast<const uint32_t*>(s_T_bf16 + r1 * kTld + k0 + tid_g * 2);
      af[2] = *reinterpret_cast<const uint32_t*>(s_T_bf16 + r0 * kTld + k0 + 8 + tid_g * 2);
      af[3] = *reinterpret_cast<const uint32_t*>(s_T_bf16 + r1 * kTld + k0 + 8 + tid_g * 2);
      uint32_t b0, b1, b2, b3;
      aiko_ldmatrix_x4_trans(b0, b1, b2, b3, &s_K[k0 + ld_r][n0 + ld_c]);
      uint32_t bf0[2] = {b0, b1};
      uint32_t bf1[2] = {b2, b3};
      mma_m16n8k16_bf16(acc0, af, bf0, acc0);
      mma_m16n8k16_bf16(acc1, af, bf1, acc1);
    }
    const int c0 = n0 + tid_g * 2;
    const int c1 = c0 + 8;
    *reinterpret_cast<__nv_bfloat162*>(W_out + r0 * 128 + c0) = __floats2bfloat162_rn(acc0[0], acc0[1]);
    *reinterpret_cast<__nv_bfloat162*>(W_out + r1 * 128 + c0) = __floats2bfloat162_rn(acc0[2], acc0[3]);
    *reinterpret_cast<__nv_bfloat162*>(W_out + r0 * 128 + c1) = __floats2bfloat162_rn(acc1[0], acc1[1]);
    *reinterpret_cast<__nv_bfloat162*>(W_out + r1 * 128 + c1) = __floats2bfloat162_rn(acc1[2], acc1[3]);
  }

  // 6. U_bf16[48, 64] = T_bf16[48, 48] @ V_scaled[48, 64] via ldmatrix.x4.trans + BF16 MMA
  __nv_bfloat16* U_out = ws_U + ch * (kGdpWyNs * 64);
  for (int tile = warp; tile < 12; tile += 4) {
    const int mt = tile >> 2;         // 0..2
    const int nt2 = tile & 3;         // 0..3 -> cols nt2*16 .. nt2*16+15
    const int m0 = mt * 16;
    const int n0 = nt2 * 16;
    const int r0 = m0 + gid;
    const int r1 = r0 + 8;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int kt = 0; kt < 3; ++kt) {
      const int k0 = kt * 16;
      if (k0 > m0 + 15) break;
      uint32_t af[4];
      af[0] = *reinterpret_cast<const uint32_t*>(s_T_bf16 + r0 * kTld + k0 + tid_g * 2);
      af[1] = *reinterpret_cast<const uint32_t*>(s_T_bf16 + r1 * kTld + k0 + tid_g * 2);
      af[2] = *reinterpret_cast<const uint32_t*>(s_T_bf16 + r0 * kTld + k0 + 8 + tid_g * 2);
      af[3] = *reinterpret_cast<const uint32_t*>(s_T_bf16 + r1 * kTld + k0 + 8 + tid_g * 2);
      uint32_t b0, b1, b2, b3;
      aiko_ldmatrix_x4_trans(b0, b1, b2, b3, &s_V[k0 + ld_r][n0 + ld_c]);
      uint32_t bf0[2] = {b0, b1};
      uint32_t bf1[2] = {b2, b3};
      mma_m16n8k16_bf16(acc0, af, bf0, acc0);
      mma_m16n8k16_bf16(acc1, af, bf1, acc1);
    }
    const int c0 = n0 + tid_g * 2;
    const int c1 = c0 + 8;
    *reinterpret_cast<__nv_bfloat162*>(U_out + r0 * 64 + c0) = __floats2bfloat162_rn(acc0[0], acc0[1]);
    *reinterpret_cast<__nv_bfloat162*>(U_out + r1 * 64 + c0) = __floats2bfloat162_rn(acc0[2], acc0[3]);
    *reinterpret_cast<__nv_bfloat162*>(U_out + r0 * 64 + c1) = __floats2bfloat162_rn(acc1[0], acc1[1]);
    *reinterpret_cast<__nv_bfloat162*>(U_out + r1 * 64 + c1) = __floats2bfloat162_rn(acc1[2], acc1[3]);
  }
}

__global__ void __launch_bounds__(128)
gdp_wy_stage2_fused_kernel(
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ ssm_state,
    const __nv_bfloat16* __restrict__ q_norm,
    const __nv_bfloat16* __restrict__ k_exp,
    const __nv_bfloat16* __restrict__ ws_W,      // [C, H, 48, 128]
    const __nv_bfloat16* __restrict__ ws_U,      // [C, H, 48, 64]
    const __nv_bfloat16* __restrict__ ws_M_qk,   // [C, H, 16, 48]
    const float* __restrict__ ws_G_chunk,        // [C, H, 48]
    const float* __restrict__ ws_decay,          // [C, H]
    const int32_t* __restrict__ chunk_tok0,
    const int32_t* __restrict__ chunk_len,
    const int32_t* __restrict__ seq_chunk_off,
    const int32_t* __restrict__ state_indices,
    const bool* __restrict__ has_initial_state,
    int64_t state_s0, int64_t state_s1, int64_t state_s2,
    int32_t H, int32_t null_block_id,
    int32_t snap_tok_idx, int32_t snap_slot) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t v0 = static_cast<int32_t>(blockIdx.y) * 16;
  const int32_t seq = static_cast<int32_t>(blockIdx.z);
  const int32_t slot = state_indices[seq];
  const int32_t c_beg = seq_chunk_off[seq];
  const int32_t c_end = seq_chunk_off[seq + 1];
  if (c_beg >= c_end || slot == null_block_id) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid_g = lane & 3;
  const int32_t ld_r = lane & 15;
  const int32_t ld_c = (lane >> 4) << 3;
  const int32_t r0 = gid;
  const int32_t r1 = gid + 8;
  const int32_t c0 = tid_g * 2;
  const int32_t c1 = 8 + tid_g * 2;
  constexpr float kQScale = 0.08838834764831844f;

  // Total SMEM = 44,928 B (< 48 KB -> 2 CTAs/SM), S_f32 stays 100% in 16 registers/thread!
  __shared__ __align__(16) __nv_bfloat16 s_S_bf16[16][136];   //  4,352 B
  __shared__ __align__(16) __nv_bfloat16 s_WQ[64][136];       // 17,408 B (W[0..47], Q[48..63])
  __shared__ __align__(16) __nv_bfloat16 s_K[48][136];        // 13,056 B (K[0..47], prefetched!)
  __shared__ __align__(16) __nv_bfloat16 s_U[48][16];         //  1,536 B (U tile v0..v0+15)
  __shared__ __align__(16) __nv_bfloat16 s_M[2][16][56];      //  3,584 B (ping-pong M_qk)
  __shared__ __align__(16) __nv_bfloat16 s_C[48][24];         //  2,304 B (unscaled C)
  __shared__ __align__(16) __nv_bfloat16 s_C_dec[48][24];     //  2,304 B (decayed C_dec)
  __shared__ float s_G[2][kGdpWyNs];                          //    384 B (ping-pong G)

  float* state_base = ssm_state + static_cast<int64_t>(slot) * state_s0 +
                      static_cast<int64_t>(h) * state_s1;
  const bool has_init = has_initial_state[seq];

  // Register-resident FP32 state S_reg[4][4] (16 floats/thread = exact mma_m16n8k16 layout!)
  float s_reg[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d0 = (warp * 4 + j) * 8 + tid_g * 2;
    if (has_init) {
      const float2 sv0 = *reinterpret_cast<const float2*>(
          state_base + static_cast<int64_t>(v0 + r0) * state_s2 + d0);
      const float2 sv1 = *reinterpret_cast<const float2*>(
          state_base + static_cast<int64_t>(v0 + r1) * state_s2 + d0);
      s_reg[j][0] = sv0.x; s_reg[j][1] = sv0.y;
      s_reg[j][2] = sv1.x; s_reg[j][3] = sv1.y;
    } else {
      s_reg[j][0] = 0.0f; s_reg[j][1] = 0.0f;
      s_reg[j][2] = 0.0f; s_reg[j][3] = 0.0f;
    }
    *reinterpret_cast<__nv_bfloat162*>(&s_S_bf16[r0][d0]) =
        __floats2bfloat162_rn(s_reg[j][0], s_reg[j][1]);
    *reinterpret_cast<__nv_bfloat162*>(&s_S_bf16[r1][d0]) =
        __floats2bfloat162_rn(s_reg[j][2], s_reg[j][3]);
  }

  auto prefetch_wqum = [&](int32_t ci, int buf_idx) {
    const int32_t tk0 = chunk_tok0[ci];
    const int32_t ln = chunk_len[ci];
    const int64_t chi = static_cast<int64_t>(ci) * H + h;
    const __nv_bfloat16* W_p = ws_W + chi * (kGdpWyNs * 128);
    for (int idx = tid; idx < kGdpWyNs * 16; idx += 128) {
      const int r = idx >> 4;
      const int d8 = (idx & 15) * 8;
      vllm::basalt_sm120::cp_async_cg_16(&s_WQ[r][d8], W_p + r * 128 + d8);
    }
    if (ln == kGdpWyBt) {
      for (int idx = tid; idx < kGdpWyBt * 16; idx += 128) {
        const int r = idx >> 4;
        const int d8 = (idx & 15) * 8;
        vllm::basalt_sm120::cp_async_cg_16(
            &s_WQ[48 + r][d8],
            q_norm + (static_cast<int64_t>(tk0 + r) * H + h) * 128 + d8);
      }
    } else {
      for (int idx = tid; idx < kGdpWyBt * 16; idx += 128) {
        const int r = idx >> 4;
        const int d8 = (idx & 15) * 8;
        if (r < ln) {
          vllm::basalt_sm120::cp_async_cg_16(
              &s_WQ[48 + r][d8],
              q_norm + (static_cast<int64_t>(tk0 + r) * H + h) * 128 + d8);
        } else {
          *reinterpret_cast<uint4*>(&s_WQ[48 + r][d8]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    const __nv_bfloat16* U_p = ws_U + chi * (kGdpWyNs * 64);
    if (tid < kGdpWyNs * 2) {
      const int r = tid >> 1;
      const int u8 = (tid & 1) * 8;
      vllm::basalt_sm120::cp_async_cg_16(&s_U[r][u8], U_p + r * 64 + v0 + u8);
    }
    const __nv_bfloat16* M_p = ws_M_qk + chi * (kGdpWyBt * kGdpWyNs);
    if (tid < kGdpWyBt * 6) {
      const int r = tid / 6;
      const int c8 = (tid - r * 6) * 8;
      vllm::basalt_sm120::cp_async_cg_16(&s_M[buf_idx][r][c8], M_p + r * kGdpWyNs + c8);
    }
    vllm::basalt_sm120::cp_async_commit();
    if (tid < kGdpWyNs) {
      s_G[buf_idx][tid] = ws_G_chunk[chi * kGdpWyNs + tid];
    }
  };

  // Prologue: prefetch first chunk's W, Q, U, M, G
  prefetch_wqum(c_beg, 0);
  vllm::basalt_sm120::cp_async_wait0();
  __syncthreads();

  const int32_t seq_bos = chunk_tok0[c_beg];
  for (int32_t c = c_beg; c < c_end; ++c) {
    const int cur = (c - c_beg) & 1;
    const int nxt = cur ^ 1;
    const int32_t tok0 = chunk_tok0[c];
    const int32_t len = chunk_len[c];
    const int32_t ns = len * 3;
    const int64_t ch = static_cast<int64_t>(c) * H + h;

    // 1. Async-prefetch K[c] into s_K (100% overlapped with [W; Q] @ S^T!)
    if (len == kGdpWyBt) {
      for (int idx = tid; idx < kGdpWyNs * 16; idx += 128) {
        const int r = idx >> 4;
        const int d8 = (idx & 15) * 8;
        vllm::basalt_sm120::cp_async_cg_16(
            &s_K[r][d8],
            k_exp + ((static_cast<int64_t>(tok0) * 3 + r) * H + h) * 128 + d8);
      }
    } else {
      for (int idx = tid; idx < kGdpWyNs * 16; idx += 128) {
        const int r = idx >> 4;
        const int d8 = (idx & 15) * 8;
        if (r < ns) {
          vllm::basalt_sm120::cp_async_cg_16(
              &s_K[r][d8],
              k_exp + ((static_cast<int64_t>(tok0) * 3 + r) * H + h) * 128 + d8);
        } else {
          *reinterpret_cast<uint4*>(&s_K[r][d8]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    vllm::basalt_sm120::cp_async_commit();

    // 2. All 4 warps compute [W; Q][64, 128] @ S_bf16[16, 128]^T
    const int m0 = warp * 16;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int d0 = 0; d0 < 128; d0 += 16) {
      uint32_t af[4];
      af[0] = *reinterpret_cast<const uint32_t*>(&s_WQ[m0 + r0][d0 + tid_g * 2]);
      af[1] = *reinterpret_cast<const uint32_t*>(&s_WQ[m0 + r1][d0 + tid_g * 2]);
      af[2] = *reinterpret_cast<const uint32_t*>(&s_WQ[m0 + r0][d0 + 8 + tid_g * 2]);
      af[3] = *reinterpret_cast<const uint32_t*>(&s_WQ[m0 + r1][d0 + 8 + tid_g * 2]);
      uint32_t bf0[2];
      bf0[0] = *reinterpret_cast<const uint32_t*>(&s_S_bf16[gid][d0 + tid_g * 2]);
      bf0[1] = *reinterpret_cast<const uint32_t*>(&s_S_bf16[gid][d0 + 8 + tid_g * 2]);
      mma_m16n8k16_bf16(acc0, af, bf0, acc0);
      uint32_t bf1[2];
      bf1[0] = *reinterpret_cast<const uint32_t*>(&s_S_bf16[gid + 8][d0 + tid_g * 2]);
      bf1[1] = *reinterpret_cast<const uint32_t*>(&s_S_bf16[gid + 8][d0 + 8 + tid_g * 2]);
      mma_m16n8k16_bf16(acc1, af, bf1, acc1);
    }
    if (warp < 3) {
      const float g_end = (ns > 0) ? s_G[cur][ns - 1] : 0.0f;
      const int mr0 = m0 + r0;
      const int mr1 = m0 + r1;
      const float sc0 = (mr0 < ns) ? expf(g_end - s_G[cur][mr0]) : 0.0f;
      const float sc1 = (mr1 < ns) ? expf(g_end - s_G[cur][mr1]) : 0.0f;
      const float2 u00 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_U[mr0][c0]));
      const float2 u10 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_U[mr1][c0]));
      const float2 u01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_U[mr0][c1]));
      const float2 u11 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_U[mr1][c1]));
      const float d00x = u00.x - acc0[0], d00y = u00.y - acc0[1];
      const float d10x = u10.x - acc0[2], d10y = u10.y - acc0[3];
      const float d01x = u01.x - acc1[0], d01y = u01.y - acc1[1];
      const float d11x = u11.x - acc1[2], d11y = u11.y - acc1[3];
      *reinterpret_cast<__nv_bfloat162*>(&s_C[mr0][c0]) = __floats2bfloat162_rn(d00x, d00y);
      *reinterpret_cast<__nv_bfloat162*>(&s_C[mr1][c0]) = __floats2bfloat162_rn(d10x, d10y);
      *reinterpret_cast<__nv_bfloat162*>(&s_C[mr0][c1]) = __floats2bfloat162_rn(d01x, d01y);
      *reinterpret_cast<__nv_bfloat162*>(&s_C[mr1][c1]) = __floats2bfloat162_rn(d11x, d11y);
      *reinterpret_cast<__nv_bfloat162*>(&s_C_dec[mr0][c0]) = __floats2bfloat162_rn(d00x * sc0, d00y * sc0);
      *reinterpret_cast<__nv_bfloat162*>(&s_C_dec[mr1][c0]) = __floats2bfloat162_rn(d10x * sc1, d10y * sc1);
      *reinterpret_cast<__nv_bfloat162*>(&s_C_dec[mr0][c1]) = __floats2bfloat162_rn(d01x * sc0, d01y * sc0);
      *reinterpret_cast<__nv_bfloat162*>(&s_C_dec[mr1][c1]) = __floats2bfloat162_rn(d11x * sc1, d11y * sc1);
    } else {
      const float q_sc0 = (r0 < len) ? expf(s_G[cur][r0 * 3 + 2]) : 0.0f;
      const float q_sc1 = (r1 < len) ? expf(s_G[cur][r1 * 3 + 2]) : 0.0f;
      acc0[0] *= q_sc0; acc0[1] *= q_sc0; acc0[2] *= q_sc1; acc0[3] *= q_sc1;
      acc1[0] *= q_sc0; acc1[1] *= q_sc0; acc1[2] *= q_sc1; acc1[3] *= q_sc1;
    }

    // Barrier 1: K[c], s_C, s_C_dec ready; s_WQ, s_U, s_M[nxt], s_G[nxt] free!
    vllm::basalt_sm120::cp_async_wait0();
    __syncthreads();

    // 3. Async-prefetch next chunk's W, Q, U, M, G (100% overlapped with O_final + S update!)
    if (c + 1 < c_end) {
      prefetch_wqum(c + 1, nxt);
    }

    // 4. Warp 3 finishes O_final = O_inter + M_qk[16, 48] @ C[48, 16] via ldmatrix.x4.trans
    if (warp == 3) {
#pragma unroll
      for (int kt = 0; kt < 3; ++kt) {
        const int k0 = kt * 16;
        uint32_t af[4];
        af[0] = *reinterpret_cast<const uint32_t*>(&s_M[cur][r0][k0 + tid_g * 2]);
        af[1] = *reinterpret_cast<const uint32_t*>(&s_M[cur][r1][k0 + tid_g * 2]);
        af[2] = *reinterpret_cast<const uint32_t*>(&s_M[cur][r0][k0 + 8 + tid_g * 2]);
        af[3] = *reinterpret_cast<const uint32_t*>(&s_M[cur][r1][k0 + 8 + tid_g * 2]);
        uint32_t b0, b1, b2, b3;
        aiko_ldmatrix_x4_trans(b0, b1, b2, b3, &s_C[k0 + ld_r][ld_c]);
        uint32_t bf0[2] = {b0, b1};
        uint32_t bf1[2] = {b2, b3};
        mma_m16n8k16_bf16(acc0, af, bf0, acc0);
        mma_m16n8k16_bf16(acc1, af, bf1, acc1);
      }
      if (r0 < len) {
        __nv_bfloat16* dst = out + (static_cast<int64_t>(tok0 + r0) * H + h) * 64 + v0;
        *reinterpret_cast<__nv_bfloat162*>(dst + c0) = __floats2bfloat162_rn(acc0[0] * kQScale, acc0[1] * kQScale);
        *reinterpret_cast<__nv_bfloat162*>(dst + c1) = __floats2bfloat162_rn(acc1[0] * kQScale, acc1[1] * kQScale);
      }
      if (r1 < len) {
        __nv_bfloat16* dst = out + (static_cast<int64_t>(tok0 + r1) * H + h) * 64 + v0;
        *reinterpret_cast<__nv_bfloat162*>(dst + c0) = __floats2bfloat162_rn(acc0[2] * kQScale, acc0[3] * kQScale);
        *reinterpret_cast<__nv_bfloat162*>(dst + c1) = __floats2bfloat162_rn(acc1[2] * kQScale, acc1[3] * kQScale);
      }
    }

    // 5. All 4 warps update S_reg[16, 128] = decay * S_reg + C_dec^T[16, 48] @ K[48, 128]
    const float decay = ws_decay[ch];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      s_reg[j][0] *= decay;
      s_reg[j][1] *= decay;
      s_reg[j][2] *= decay;
      s_reg[j][3] *= decay;
    }
    const int d_warp = warp * 32;
#pragma unroll
    for (int kt = 0; kt < 3; ++kt) {
      const int k0 = kt * 16;
      uint32_t ar0, ar1, ar2, ar3;
      aiko_ldmatrix_x4_trans(ar0, ar1, ar2, ar3, &s_C_dec[k0 + ld_r][ld_c]);
      uint32_t af[4] = {ar0, ar2, ar1, ar3};

      uint32_t b0, b1, b2, b3;
      aiko_ldmatrix_x4_trans(b0, b1, b2, b3, &s_K[k0 + ld_r][d_warp + ld_c]);
      uint32_t bf0[2] = {b0, b1};
      uint32_t bf1[2] = {b2, b3};
      mma_m16n8k16_bf16(s_reg[0], af, bf0, s_reg[0]);
      mma_m16n8k16_bf16(s_reg[1], af, bf1, s_reg[1]);

      aiko_ldmatrix_x4_trans(b0, b1, b2, b3, &s_K[k0 + ld_r][d_warp + 16 + ld_c]);
      uint32_t bf2[2] = {b0, b1};
      uint32_t bf3[2] = {b2, b3};
      mma_m16n8k16_bf16(s_reg[2], af, bf2, s_reg[2]);
      mma_m16n8k16_bf16(s_reg[3], af, bf3, s_reg[3]);
    }

    // Inline prefix-cache snapshot at exact chunk boundary (KV_BLOCK_SIZE=64 is 4*16!)
    if (snap_slot >= 0 && seq == 0 && (tok0 - seq_bos + len) == snap_tok_idx) {
      float* snap_base = ssm_state + static_cast<int64_t>(snap_slot) * state_s0 +
                         static_cast<int64_t>(h) * state_s1;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int d0 = d_warp + j * 8 + tid_g * 2;
        *reinterpret_cast<float2*>(
            snap_base + static_cast<int64_t>(v0 + r0) * state_s2 + d0) =
            make_float2(s_reg[j][0], s_reg[j][1]);
        *reinterpret_cast<float2*>(
            snap_base + static_cast<int64_t>(v0 + r1) * state_s2 + d0) =
            make_float2(s_reg[j][2], s_reg[j][3]);
      }
    }

    // Write updated S_reg directly into s_S_bf16 for next chunk
    if (c + 1 < c_end) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int d0 = d_warp + j * 8 + tid_g * 2;
        *reinterpret_cast<__nv_bfloat162*>(&s_S_bf16[r0][d0]) =
            __floats2bfloat162_rn(s_reg[j][0], s_reg[j][1]);
        *reinterpret_cast<__nv_bfloat162*>(&s_S_bf16[r1][d0]) =
            __floats2bfloat162_rn(s_reg[j][2], s_reg[j][3]);
      }
      // Barrier 2: next chunk's W, Q, U, M, G and new s_S_bf16 ready; s_K free!
      vllm::basalt_sm120::cp_async_wait0();
      __syncthreads();
    }
  }

  // Epilogue: store final FP32 register state to ssm_state[slot]
  const int d_warp = warp * 32;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d0 = d_warp + j * 8 + tid_g * 2;
    *reinterpret_cast<float2*>(
        state_base + static_cast<int64_t>(v0 + r0) * state_s2 + d0) =
        make_float2(s_reg[j][0], s_reg[j][1]);
    *reinterpret_cast<float2*>(
        state_base + static_cast<int64_t>(v0 + r1) * state_s2 + d0) =
        make_float2(s_reg[j][2], s_reg[j][3]);
  }
}

/* FlashAttention-2-style register-resident mma.sync.m16n8k16 causal BF16 MQA prefill.
 * Tile: BQ = 64 (4 warps x 16 rows), BK = 32, D = 256.
 * Shared memory: sK[32][264] + sV[32][264]? We reuse sKV[32][264] for K then V (16.9 KiB)!
 * sQ[64][264] (33.8 KiB) -> total ~50.7 KiB (opt-in dynamic SMEM).
 * Supports arbitrary start_pos >= 0 for chunked prefill. */
static constexpr int kMqaBq = 64;
static constexpr int kMqaBk = 32;
static constexpr int kMqaLd = 264;  // 256 + 8 padding to eliminate bank conflicts
static constexpr size_t kMqaCausalSmemBytes =
    (static_cast<size_t>(kMqaBq) * kMqaLd + static_cast<size_t>(kMqaBk) * kMqaLd) * sizeof(__nv_bfloat16);

__global__ void __launch_bounds__(128)
mqa_bf16_prefill_causal_mma_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ kv_512,
    int32_t start_pos, int32_t M, int32_t H, int32_t seq_kv, float sm_scale_log2) {
  extern __shared__ __nv_bfloat16 smem[];
  __nv_bfloat16* sQ = smem;                          // [64][264]
  __nv_bfloat16* sKV = smem + kMqaBq * kMqaLd;       // [32][264] (reused for K then V)

  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;      // 0..7
  const int32_t tid_g = lane & 3;     // 0..3
  // LPT scheduling: longest causal query tiles launch first (cutile-kernels pattern).
  const int32_t q_tile0 = static_cast<int32_t>(gridDim.x - 1 - blockIdx.x) * kMqaBq;
  const int32_t h = blockIdx.y;
  const int32_t wq0 = warp * 16;

  // Cooperatively load Q[q_tile0..+64, h, 0..255] -> sQ (uint4 = 8 bf16)
  for (int idx = tid; idx < kMqaBq * 32; idx += 128) {
    int r = idx >> 5;
    int c8 = idx & 31;
    int qt = q_tile0 + r;
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (qt < M) {
      val = *reinterpret_cast<const uint4*>(
          q + (static_cast<int64_t>(qt) * H + h) * 256 + c8 * 8);
    }
    *reinterpret_cast<uint4*>(sQ + r * kMqaLd + c8 * 8) = val;
  }
  __syncthreads();

  // Accumulator O[16, 256] held in registers: 32 N-tiles of size 8 -> 32 * 4 floats = 128 floats!
  float o_acc[32][4];
#pragma unroll
  for (int nt = 0; nt < 32; ++nt) {
    o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
  }
  float m_row0 = -INFINITY, m_row1 = -INFINITY;
  float l_row0 = 0.0f, l_row1 = 0.0f;

  const int32_t q_pos0 = start_pos + q_tile0 + wq0 + gid;
  const int32_t q_pos1 = q_pos0 + 8;
  const int32_t tile_max_pos = min(seq_kv - 1, start_pos + min(M, q_tile0 + kMqaBq) - 1);
  const int32_t kv_end = tile_max_pos + 1;
  const int32_t full_end = min(kv_end, start_pos + q_tile0);

  for (int32_t kv0 = 0; kv0 < kv_end; kv0 += kMqaBk) {
    const bool is_diag = (kv0 + kMqaBk > full_end);

    // Load K[kv0..+32, 0..255] -> sKV
    for (int idx = tid; idx < kMqaBk * 32; idx += 128) {
      int r = idx >> 5;
      int c8 = idx & 31;
      int kt = kv0 + r;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (kt < kv_end) {
        val = *reinterpret_cast<const uint4*>(
            kv_512 + static_cast<int64_t>(kt) * 512 + c8 * 8);
      }
      *reinterpret_cast<uint4*>(sKV + r * kMqaLd + c8 * 8) = val;
    }
    __syncthreads();

    // Compute S[16, 32] = Q[wq0..+16, :] @ K[kv0..+32, :]^T (4 n-tiles of 8)
    float s[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
    }
    const int r0 = wq0 + gid;
    const int r1 = r0 + 8;
    for (int d0 = 0; d0 < 256; d0 += 16) {
      uint32_t af[4];
      af[0] = *reinterpret_cast<const uint32_t*>(sQ + r0 * kMqaLd + d0 + tid_g * 2);
      af[1] = *reinterpret_cast<const uint32_t*>(sQ + r1 * kMqaLd + d0 + tid_g * 2);
      af[2] = *reinterpret_cast<const uint32_t*>(sQ + r0 * kMqaLd + d0 + 8 + tid_g * 2);
      af[3] = *reinterpret_cast<const uint32_t*>(sQ + r1 * kMqaLd + d0 + 8 + tid_g * 2);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int kn = nt * 8 + gid;
        uint32_t bf[2];
        bf[0] = *reinterpret_cast<const uint32_t*>(sKV + kn * kMqaLd + d0 + tid_g * 2);
        bf[1] = *reinterpret_cast<const uint32_t*>(sKV + kn * kMqaLd + d0 + 8 + tid_g * 2);
        mma_m16n8k16_bf16(s[nt], af, bf, s[nt]);
      }
    }

    __syncthreads();
    // Overwrite sKV with V[kv0..+32, 0..255] while warp computes softmax in registers!
    for (int idx = tid; idx < kMqaBk * 32; idx += 128) {
      int r = idx >> 5;
      int c8 = idx & 31;
      int kt = kv0 + r;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (kt < kv_end) {
        val = *reinterpret_cast<const uint4*>(
            kv_512 + static_cast<int64_t>(kt) * 512 + 256 + c8 * 8);
      }
      *reinterpret_cast<uint4*>(sKV + r * kMqaLd + c8 * 8) = val;
    }

    // Exact online softmax in registers (base-2)
    float tmax0 = -INFINITY, tmax1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      int c0 = kv0 + nt * 8 + tid_g * 2;
      int c1 = c0 + 1;
      s[nt][0] = s[nt][0] * sm_scale_log2;
      s[nt][1] = s[nt][1] * sm_scale_log2;
      s[nt][2] = s[nt][2] * sm_scale_log2;
      s[nt][3] = s[nt][3] * sm_scale_log2;
      if (is_diag) {
        if (c0 > q_pos0 || c0 >= seq_kv) s[nt][0] = -INFINITY;
        if (c1 > q_pos0 || c1 >= seq_kv) s[nt][1] = -INFINITY;
        if (c0 > q_pos1 || c0 >= seq_kv) s[nt][2] = -INFINITY;
        if (c1 > q_pos1 || c1 >= seq_kv) s[nt][3] = -INFINITY;
      }
      tmax0 = fmaxf(tmax0, fmaxf(s[nt][0], s[nt][1]));
      tmax1 = fmaxf(tmax1, fmaxf(s[nt][2], s[nt][3]));
    }
    tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1));
    tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2));
    tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 1));
    tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 2));

    float mn0 = fmaxf(m_row0, tmax0);
    float mn1 = fmaxf(m_row1, tmax1);
    float safe0 = (mn0 == -INFINITY) ? 0.0f : mn0;
    float safe1 = (mn1 == -INFINITY) ? 0.0f : mn1;
    float alpha0 = exp2f(m_row0 - safe0);
    float alpha1 = exp2f(m_row1 - safe1);
    m_row0 = mn0; m_row1 = mn1;

    float tsum0 = 0.0f, tsum1 = 0.0f;
    uint32_t pf[2][4];  // 2 k-tiles of 16 (covering BK=32)
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      int n0 = kt * 2;
      int n1 = kt * 2 + 1;
      float p00 = (s[n0][0] == -INFINITY) ? 0.0f : exp2f(s[n0][0] - safe0);
      float p01 = (s[n0][1] == -INFINITY) ? 0.0f : exp2f(s[n0][1] - safe0);
      float p10 = (s[n0][2] == -INFINITY) ? 0.0f : exp2f(s[n0][2] - safe1);
      float p11 = (s[n0][3] == -INFINITY) ? 0.0f : exp2f(s[n0][3] - safe1);
      float p02 = (s[n1][0] == -INFINITY) ? 0.0f : exp2f(s[n1][0] - safe0);
      float p03 = (s[n1][1] == -INFINITY) ? 0.0f : exp2f(s[n1][1] - safe0);
      float p12 = (s[n1][2] == -INFINITY) ? 0.0f : exp2f(s[n1][2] - safe1);
      float p13 = (s[n1][3] == -INFINITY) ? 0.0f : exp2f(s[n1][3] - safe1);
      tsum0 += (p00 + p01) + (p02 + p03);
      tsum1 += (p10 + p11) + (p12 + p13);
      __nv_bfloat162 b00 = __floats2bfloat162_rn(p00, p01);
      __nv_bfloat162 b10 = __floats2bfloat162_rn(p10, p11);
      __nv_bfloat162 b01 = __floats2bfloat162_rn(p02, p03);
      __nv_bfloat162 b11 = __floats2bfloat162_rn(p12, p13);
      pf[kt][0] = *reinterpret_cast<uint32_t*>(&b00);
      pf[kt][1] = *reinterpret_cast<uint32_t*>(&b10);
      pf[kt][2] = *reinterpret_cast<uint32_t*>(&b01);
      pf[kt][3] = *reinterpret_cast<uint32_t*>(&b11);
    }
    tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 1);
    tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 2);
    tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 1);
    tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 2);
    l_row0 = fmaf(l_row0, alpha0, tsum0);
    l_row1 = fmaf(l_row1, alpha1, tsum1);

#pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
      o_acc[nt][0] *= alpha0;
      o_acc[nt][1] *= alpha0;
      o_acc[nt][2] *= alpha1;
      o_acc[nt][3] *= alpha1;
    }

    __syncthreads();
    // O[16, 256] += P[16, 32] @ V[32, 256] using hardware ldmatrix.m8n8.x4.trans
    {
      const int ld_r = lane & 15;
      const int ld_c = (lane >> 4) << 3;
#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        const int k_base = kt * 16;
#pragma unroll
        for (int nt = 0; nt < 32; nt += 2) {
          uint32_t r0, r1, r2, r3;
          aiko_ldmatrix_x4_trans(
              r0, r1, r2, r3, sKV + (k_base + ld_r) * kMqaLd + nt * 8 + ld_c);
          uint32_t bf0[2] = {r0, r1};
          uint32_t bf1[2] = {r2, r3};
          mma_m16n8k16_bf16(o_acc[nt], pf[kt], bf0, o_acc[nt]);
          mma_m16n8k16_bf16(o_acc[nt + 1], pf[kt], bf1, o_acc[nt + 1]);
        }
      }
    }
    __syncthreads();
  }

  // Write normalized BF16 output
  const float inv0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
  const float inv1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
  const int qt0 = q_tile0 + wq0 + gid;
  const int qt1 = qt0 + 8;
  if (qt0 < M) {
    __nv_bfloat16* dst = out + (static_cast<int64_t>(qt0) * H + h) * 256;
#pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
      __nv_bfloat162 b = __floats2bfloat162_rn(o_acc[nt][0] * inv0, o_acc[nt][1] * inv0);
      *reinterpret_cast<__nv_bfloat162*>(dst + nt * 8 + tid_g * 2) = b;
    }
  }
  if (qt1 < M) {
    __nv_bfloat16* dst = out + (static_cast<int64_t>(qt1) * H + h) * 256;
#pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
      __nv_bfloat162 b = __floats2bfloat162_rn(o_acc[nt][2] * inv1, o_acc[nt][3] * inv1);
      *reinterpret_cast<__nv_bfloat162*>(dst + nt * 8 + tid_g * 2) = b;
    }
  }
}

/* Split-K within-CTA sparse MQA BF16 prefill (1 CTA per query token, H=16, D=256,
 * 4 warps split `index_topk` and merge exact LSE in SMEM). Uses mma.sync.m16n8k16! */
static constexpr int kSpBk = 16;

__global__ void __launch_bounds__(128)
mqa_bf16_prefill_sparse_mma_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ kv_512,
    const int32_t* __restrict__ topk_indices,
    int32_t num_tokens, int32_t H, int32_t seq_kv, int32_t index_topk,
    float sm_scale_log2) {
  const int32_t tok = blockIdx.x;
  if (tok >= num_tokens) return;
  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid_g = lane & 3;

  // Dynamic SMEM layout per warp (reuse for final merge after KV loop!):
  // sK[4][16][264] + sV[4][16][264]? Too big if both? No, 64*264*2 = 33 KiB for sK, wait:
  // load K then V sequentially into ONE sKV[4][16][264] (33.8 KiB) + sQ[16][264] (8.4 KiB)!
  // Total = 42.2 KiB <= 48 KiB default!
  extern __shared__ __nv_bfloat16 smem[];
  __nv_bfloat16* sQ = smem;                                       // [16][264] (8.4 KiB)
  __nv_bfloat16* sKV_w = smem + 16 * kMqaLd + warp * (kSpBk * kMqaLd); // [16][264] per warp

  // Load Q[tok, 0..H, 0..255] -> sQ
  for (int idx = tid; idx < 16 * 32; idx += 128) {
    int hh = idx >> 5;
    int c8 = idx & 31;
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (hh < H) {
      val = *reinterpret_cast<const uint4*>(
          q + (static_cast<int64_t>(tok) * H + hh) * 256 + c8 * 8);
    }
    *reinterpret_cast<uint4*>(sQ + hh * kMqaLd + c8 * 8) = val;
  }
  __syncthreads();

  float o_acc[32][4];
#pragma unroll
  for (int nt = 0; nt < 32; ++nt) {
    o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
  }
  float m_row0 = -INFINITY, m_row1 = -INFINITY;
  float l_row0 = 0.0f, l_row1 = 0.0f;

  const int32_t* idx_row = topk_indices + static_cast<int64_t>(tok) * index_topk;
  const int32_t per_warp = ((index_topk + 3) / 4 + kSpBk - 1) / kSpBk * kSpBk;
  const int32_t w_start = warp * per_warp;
  const int32_t w_end = min(index_topk, w_start + per_warp);

  for (int32_t base = w_start; base < w_end; base += kSpBk) {
    int32_t kv_ids[kSpBk];
    bool valid_any = false;
#pragma unroll
    for (int r = 0; r < kSpBk; ++r) {
      int32_t ki = (base + r < w_end) ? idx_row[base + r] : -1;
      if (ki >= 0 && ki < seq_kv) valid_any = true;
      else ki = -1;
      kv_ids[r] = ki;
    }
    if (!valid_any) continue;

    // Warp loads K[16, 256] -> sKV_w (32 lanes x 8 bf16 = 256 per row)
    for (int r = 0; r < kSpBk; ++r) {
      int32_t ki = kv_ids[r];
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (ki >= 0) {
        v = *reinterpret_cast<const uint4*>(
            kv_512 + static_cast<int64_t>(ki) * 512 + lane * 8);
      }
      *reinterpret_cast<uint4*>(sKV_w + r * kMqaLd + lane * 8) = v;
    }
    __syncwarp();

    float s[2][4];
    s[0][0] = s[0][1] = s[0][2] = s[0][3] = 0.0f;
    s[1][0] = s[1][1] = s[1][2] = s[1][3] = 0.0f;
    const int r0 = gid, r1 = gid + 8;
    for (int d0 = 0; d0 < 256; d0 += 16) {
      uint32_t af[4];
      af[0] = *reinterpret_cast<const uint32_t*>(sQ + r0 * kMqaLd + d0 + tid_g * 2);
      af[1] = *reinterpret_cast<const uint32_t*>(sQ + r1 * kMqaLd + d0 + tid_g * 2);
      af[2] = *reinterpret_cast<const uint32_t*>(sQ + r0 * kMqaLd + d0 + 8 + tid_g * 2);
      af[3] = *reinterpret_cast<const uint32_t*>(sQ + r1 * kMqaLd + d0 + 8 + tid_g * 2);
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        int kn = nt * 8 + gid;
        uint32_t bf[2];
        bf[0] = *reinterpret_cast<const uint32_t*>(sKV_w + kn * kMqaLd + d0 + tid_g * 2);
        bf[1] = *reinterpret_cast<const uint32_t*>(sKV_w + kn * kMqaLd + d0 + 8 + tid_g * 2);
        mma_m16n8k16_bf16(s[nt], af, bf, s[nt]);
      }
    }
    __syncwarp();

    // Load V[16, 256] -> sKV_w
    for (int r = 0; r < kSpBk; ++r) {
      int32_t ki = kv_ids[r];
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (ki >= 0) {
        v = *reinterpret_cast<const uint4*>(
            kv_512 + static_cast<int64_t>(ki) * 512 + 256 + lane * 8);
      }
      *reinterpret_cast<uint4*>(sKV_w + r * kMqaLd + lane * 8) = v;
    }

    float tmax0 = -INFINITY, tmax1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      int c0 = nt * 8 + tid_g * 2;
      int c1 = c0 + 1;
      s[nt][0] = (kv_ids[c0] >= 0) ? s[nt][0] * sm_scale_log2 : -INFINITY;
      s[nt][1] = (kv_ids[c1] >= 0) ? s[nt][1] * sm_scale_log2 : -INFINITY;
      s[nt][2] = (kv_ids[c0] >= 0) ? s[nt][2] * sm_scale_log2 : -INFINITY;
      s[nt][3] = (kv_ids[c1] >= 0) ? s[nt][3] * sm_scale_log2 : -INFINITY;
      tmax0 = fmaxf(tmax0, fmaxf(s[nt][0], s[nt][1]));
      tmax1 = fmaxf(tmax1, fmaxf(s[nt][2], s[nt][3]));
    }
    tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1));
    tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2));
    tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 1));
    tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 2));

    float mn0 = fmaxf(m_row0, tmax0);
    float mn1 = fmaxf(m_row1, tmax1);
    float safe0 = (mn0 == -INFINITY) ? 0.0f : mn0;
    float safe1 = (mn1 == -INFINITY) ? 0.0f : mn1;
    float alpha0 = exp2f(m_row0 - safe0);
    float alpha1 = exp2f(m_row1 - safe1);
    m_row0 = mn0; m_row1 = mn1;

    float p00 = (s[0][0] == -INFINITY) ? 0.0f : exp2f(s[0][0] - safe0);
    float p01 = (s[0][1] == -INFINITY) ? 0.0f : exp2f(s[0][1] - safe0);
    float p10 = (s[0][2] == -INFINITY) ? 0.0f : exp2f(s[0][2] - safe1);
    float p11 = (s[0][3] == -INFINITY) ? 0.0f : exp2f(s[0][3] - safe1);
    float p02 = (s[1][0] == -INFINITY) ? 0.0f : exp2f(s[1][0] - safe0);
    float p03 = (s[1][1] == -INFINITY) ? 0.0f : exp2f(s[1][1] - safe0);
    float p12 = (s[1][2] == -INFINITY) ? 0.0f : exp2f(s[1][2] - safe1);
    float p13 = (s[1][3] == -INFINITY) ? 0.0f : exp2f(s[1][3] - safe1);

    float tsum0 = (p00 + p01) + (p02 + p03);
    float tsum1 = (p10 + p11) + (p12 + p13);
    tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 1);
    tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 2);
    tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 1);
    tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 2);
    l_row0 = fmaf(l_row0, alpha0, tsum0);
    l_row1 = fmaf(l_row1, alpha1, tsum1);

    uint32_t pf[4];
    __nv_bfloat162 b00 = __floats2bfloat162_rn(p00, p01);
    __nv_bfloat162 b10 = __floats2bfloat162_rn(p10, p11);
    __nv_bfloat162 b01 = __floats2bfloat162_rn(p02, p03);
    __nv_bfloat162 b11 = __floats2bfloat162_rn(p12, p13);
    pf[0] = *reinterpret_cast<uint32_t*>(&b00);
    pf[1] = *reinterpret_cast<uint32_t*>(&b10);
    pf[2] = *reinterpret_cast<uint32_t*>(&b01);
    pf[3] = *reinterpret_cast<uint32_t*>(&b11);

#pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
      o_acc[nt][0] *= alpha0; o_acc[nt][1] *= alpha0;
      o_acc[nt][2] *= alpha1; o_acc[nt][3] *= alpha1;
    }

    __syncwarp();
    {
      const int ld_r = lane & 15;
      const int ld_c = (lane >> 4) << 3;
#pragma unroll
      for (int nt = 0; nt < 32; nt += 2) {
        uint32_t r0, r1, r2, r3;
        aiko_ldmatrix_x4_trans(r0, r1, r2, r3, sKV_w + ld_r * kMqaLd + nt * 8 + ld_c);
        uint32_t bf0[2] = {r0, r1};
        uint32_t bf1[2] = {r2, r3};
        mma_m16n8k16_bf16(o_acc[nt], pf, bf0, o_acc[nt]);
        mma_m16n8k16_bf16(o_acc[nt + 1], pf, bf1, o_acc[nt + 1]);
      }
    }
    __syncwarp();
  }

  // Merge 4 warps' exact (m, l, O) via shared memory (reuse sKV region: 4 * 16 * 256 bf16 = 32 KiB)
  __shared__ float s_m[4][16];
  __shared__ float s_l[4][16];
  __syncthreads();
  if (tid_g == 0) {
    s_m[warp][gid] = m_row0;
    s_l[warp][gid] = l_row0;
    s_m[warp][gid + 8] = m_row1;
    s_l[warp][gid + 8] = l_row1;
  }
  __syncthreads();

  // Store normalized-by-warp-max partial O in FP32? Reuse sQ+sKV (42 KiB) as FP32? No, 4*16*256*2 = 32 KiB BF16!
  // Wait: to stay 100% lossless in FP32, do 2 passes over head halves (h=0..7 and h=8..15): 4*8*256*4 = 32 KiB FP32!
  float* s_o = reinterpret_cast<float*>(smem);
  for (int hhalf = 0; hhalf < 2; ++hhalf) {
    // Store this warp's 8 rows (either gid or gid+8) into s_o[warp][8][256]
#pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
      float* p = s_o + (warp * 8 + gid) * 256 + nt * 8 + tid_g * 2;
      p[0] = (hhalf == 0) ? o_acc[nt][0] : o_acc[nt][2];
      p[1] = (hhalf == 0) ? o_acc[nt][1] : o_acc[nt][3];
    }
    __syncthreads();
    for (int idx = tid; idx < 8 * 256; idx += 128) {
      int rh = idx >> 8;
      int d = idx & 255;
      int hh = hhalf * 8 + rh;
      if (hh < H) {
        float mg = fmaxf(fmaxf(s_m[0][hh], s_m[1][hh]), fmaxf(s_m[2][hh], s_m[3][hh]));
        float num = 0.0f, den = 0.0f;
        if (mg > -INFINITY) {
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            if (s_l[w][hh] > 0.0f) {
              float sc = exp2f(s_m[w][hh] - mg);
              num = fmaf(s_o[(w * 8 + rh) * 256 + d], sc, num);
              den = fmaf(s_l[w][hh], sc, den);
            }
          }
        }
        out[(static_cast<int64_t>(tok) * H + hh) * 256 + d] =
            __float2bfloat16_rn(den > 0.0f ? (num / den) : 0.0f);
      }
    }
    __syncthreads();
  }
}

/* ---- Exact DSA Lightning Indexer kernels (H=4, D=128, 132B FP8 K rows) ---- */
__global__ void __launch_bounds__(128)
indexer_q_quant_scale_kernel(
    uint8_t* __restrict__ out_q_fp8, float* __restrict__ out_weights,
    const __nv_bfloat16* __restrict__ q_bf16,
    const __nv_bfloat16* __restrict__ weights_bf16,
    int32_t num_tokens, int32_t n_heads, int32_t w_stride,
    float weights_scale, float amax_floor) {
  int32_t tok = blockIdx.x;
  int32_t h = blockIdx.y;
  if (tok >= num_tokens || h >= n_heads) return;
  int32_t tid = threadIdx.x;  // 0..127 (1 dim per thread)
  float x = __bfloat162float(q_bf16[(static_cast<int64_t>(tok) * n_heads + h) * 128 + tid]);
  float a = fabsf(x);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
  __shared__ float sw[4];
  if ((tid & 31) == 0) sw[tid >> 5] = a;
  __syncthreads();
  float amax = fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3]));
  amax = fmaxf(amax, amax_floor);
  float raw_sc = amax / 448.0f;
  uint32_t bits = __float_as_uint(raw_sc);
  float q_sc = __uint_as_float((bits + 0x007FFFFFu) & 0x7F800000u);
  float inv_sc = (q_sc == 0.0f) ? 0.0f : (1.0f / q_sc);
  float q = fminf(fmaxf(x * inv_sc, -448.0f), 448.0f);
  __nv_fp8_e4m3 f8 = __nv_fp8_e4m3(q);
  out_q_fp8[(static_cast<int64_t>(tok) * n_heads + h) * 128 + tid] = *reinterpret_cast<uint8_t*>(&f8);
  if (tid == 0) {
    float w = __bfloat162float(weights_bf16[static_cast<int64_t>(tok) * w_stride + h]);
    out_weights[static_cast<int64_t>(tok) * n_heads + h] = w * q_sc * weights_scale;
  }
}

__global__ void __launch_bounds__(128)
indexer_k_norm_cache_kernel(
    uint8_t* __restrict__ idx_k_132b,
    const __nv_bfloat16* __restrict__ k_bf16,
    const __nv_bfloat16* __restrict__ ln_w,
    const __nv_bfloat16* __restrict__ ln_b,
    const int32_t* __restrict__ slot_ids,
    int32_t num_tokens, int32_t k_stride, float eps, float amax_floor) {
  int32_t tok = blockIdx.x;
  if (tok >= num_tokens) return;
  int32_t slot = slot_ids[tok];
  if (slot < 0) return;
  int32_t tid = threadIdx.x;  // 0..127
  float x = __bfloat162float(k_bf16[static_cast<int64_t>(tok) * k_stride + tid]);
  float sum = x, ss = x * x;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, off);
    ss += __shfl_xor_sync(0xffffffffu, ss, off);
  }
  __shared__ float ssum[4], sss[4], smax[4];
  int wp = tid >> 5, ln = tid & 31;
  if (ln == 0) { ssum[wp] = sum; sss[wp] = ss; }
  __syncthreads();
  float mean = (ssum[0] + ssum[1] + ssum[2] + ssum[3]) * (1.0f / 128.0f);
  float var = fmaxf(0.0f, (sss[0] + sss[1] + sss[2] + sss[3]) * (1.0f / 128.0f) - mean * mean);
  float rstd = rsqrtf(var + eps);
  float normed = (x - mean) * rstd * __bfloat162float(ln_w[tid]) + __bfloat162float(ln_b[tid]);
  normed = __bfloat162float(__float2bfloat16_rn(normed));
  float a = fabsf(normed);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
  if (ln == 0) smax[wp] = a;
  __syncthreads();
  float amax = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
  amax = fmaxf(amax, amax_floor);
  float raw_sc = amax / 448.0f;
  float k_sc = __uint_as_float((__float_as_uint(raw_sc) + 0x007FFFFFu) & 0x7F800000u);
  float inv_sc = (k_sc == 0.0f) ? 0.0f : (1.0f / k_sc);
  float q = fminf(fmaxf(normed * inv_sc, -448.0f), 448.0f);
  __nv_fp8_e4m3 f8 = __nv_fp8_e4m3(q);
  uint8_t* dst = idx_k_132b + static_cast<int64_t>(slot) * 132;
  dst[tid] = *reinterpret_cast<uint8_t*>(&f8);
  if (tid == 0) {
    *reinterpret_cast<float*>(dst + 128) = k_sc;
  }
}

/* Exact H=4, D=128 causal FP8 indexer MQA logits (1 CTA/token, 256 threads = 64 keys x 4 lanes) */
__global__ void __launch_bounds__(256)
indexer_mqa_logits_prefill_kernel(
    float* __restrict__ out_scores,
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ weights_f32,
    const uint8_t* __restrict__ idx_k_132b,
    const int32_t* __restrict__ row_ends,
    int32_t num_tokens, int32_t score_stride) {
  // LPT scheduling: longest causal rows launch first.
  int32_t tok = static_cast<int32_t>(gridDim.x - 1 - blockIdx.x);
  if (tok < 0 || tok >= num_tokens) return;
  int32_t end = row_ends[tok];
  if (end > score_stride) end = score_stride;
  int32_t k_start = static_cast<int32_t>(blockIdx.y) * 64;
  if (k_start >= end) return;
  int32_t tid = threadIdx.x;
  __shared__ float smem_q[4][128];
  __shared__ float smem_w[4];
  if (tid < 128) {
    int h = tid >> 5;
    int g = tid & 31;
    uint32_t q4 = *reinterpret_cast<const uint32_t*>(
        q_fp8 + (static_cast<int64_t>(tok) * 4 + h) * 128 + g * 4);
    float qf[4];
    vllm::basalt_sm120::e4m3x4_to_f32(q4, qf);
    smem_q[h][g * 4 + 0] = qf[0];
    smem_q[h][g * 4 + 1] = qf[1];
    smem_q[h][g * 4 + 2] = qf[2];
    smem_q[h][g * 4 + 3] = qf[3];
  }
  if (tid < 4) smem_w[tid] = weights_f32[static_cast<int64_t>(tok) * 4 + tid];
  __syncthreads();

  const float w0 = smem_w[0], w1 = smem_w[1], w2 = smem_w[2], w3 = smem_w[3];
  const int ki_off = tid >> 2;  // 0..63
  const int sub = tid & 3;      // 0..3
  const int d0 = sub * 32;
  float* out_row = out_scores + static_cast<int64_t>(tok) * score_stride;

  for (int base = k_start; base < end; base += static_cast<int>(gridDim.y) * 64) {
    int pos = base + ki_off;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const uint8_t* k_row = nullptr;
    if (pos < end) {
      k_row = idx_k_132b + static_cast<int64_t>(pos) * 132;
      // Row stride is 132B (4-byte aligned, NOT 16-byte aligned for pos % 4 != 0).
      const uint32_t* ku = reinterpret_cast<const uint32_t*>(k_row + d0);
      uint32_t kw[8];
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        kw[g] = __ldg(ku + g);
      }
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        float kf[4];
        vllm::basalt_sm120::e4m3x4_to_f32(kw[g], kf);
        int col = d0 + g * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float kv = kf[i];
          a0 = fmaf(kv, smem_q[0][col + i], a0);
          a1 = fmaf(kv, smem_q[1][col + i], a1);
          a2 = fmaf(kv, smem_q[2][col + i], a2);
          a3 = fmaf(kv, smem_q[3][col + i], a3);
        }
      }
    }
    a0 += __shfl_xor_sync(0xffffffffu, a0, 2); a0 += __shfl_xor_sync(0xffffffffu, a0, 1);
    a1 += __shfl_xor_sync(0xffffffffu, a1, 2); a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
    a2 += __shfl_xor_sync(0xffffffffu, a2, 2); a2 += __shfl_xor_sync(0xffffffffu, a2, 1);
    a3 += __shfl_xor_sync(0xffffffffu, a3, 2); a3 += __shfl_xor_sync(0xffffffffu, a3, 1);
    if (sub == 0 && pos < end) {
      float k_sc = *reinterpret_cast<const float*>(k_row + 128);
      out_row[pos] = (fmaxf(a0, 0.0f) * w0 + fmaxf(a1, 0.0f) * w1 +
                      fmaxf(a2, 0.0f) * w2 + fmaxf(a3, 0.0f) * w3) * k_sc;
    }
  }
}

/* SM120/SM89 FP8 Tensor-Core causal indexer MQA logits (BQ=16 tokens, 4 warps, D=128, H=4) */
__global__ void __launch_bounds__(128)
indexer_mqa_logits_prefill_mma_kernel(
    float* __restrict__ out_scores,
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ weights_f32,
    const uint8_t* __restrict__ idx_k_132b,
    const int32_t* __restrict__ row_ends,
    int32_t num_tokens, int32_t score_stride) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  __shared__ uint32_t smem_k[64][32];
  __shared__ float smem_k_scale[64];
  __shared__ int32_t smem_end_max;

  // LPT scheduling: longest causal query blocks launch first.
  const int32_t q_base = static_cast<int32_t>(gridDim.x - 1 - blockIdx.x) * 16;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid_g = lane & 3;
  const int32_t head = gid & 3;

  if (tid == 0) {
    int32_t em = 0;
    int32_t q_lim = min(q_base + 16, num_tokens);
    for (int32_t q = q_base; q < q_lim; ++q) {
      int32_t e = min(row_ends[q], score_stride);
      if (e > em) em = e;
    }
    smem_end_max = em;
  }
  __syncthreads();
  const int32_t end_max = smem_end_max;
  if (end_max <= 0) return;

  const int32_t q_tok0 = q_base + warp * 4 + (gid >> 2);
  const int32_t q_tok2 = q_base + warp * 4 + 2 + (gid >> 2);

  uint32_t qa[4][4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    if (q_tok0 < num_tokens) {
      const uint8_t* qp0 = q_fp8 + (static_cast<int64_t>(q_tok0) * 4 + head) * 128 + ks * 32;
      qa[ks][0] = *reinterpret_cast<const uint32_t*>(qp0 + tid_g * 4);
      qa[ks][2] = *reinterpret_cast<const uint32_t*>(qp0 + 16 + tid_g * 4);
    } else {
      qa[ks][0] = 0u;
      qa[ks][2] = 0u;
    }
    if (q_tok2 < num_tokens) {
      const uint8_t* qp2 = q_fp8 + (static_cast<int64_t>(q_tok2) * 4 + head) * 128 + ks * 32;
      qa[ks][1] = *reinterpret_cast<const uint32_t*>(qp2 + tid_g * 4);
      qa[ks][3] = *reinterpret_cast<const uint32_t*>(qp2 + 16 + tid_g * 4);
    } else {
      qa[ks][1] = 0u;
      qa[ks][3] = 0u;
    }
  }

  const float w_lo = (q_tok0 < num_tokens) ? weights_f32[static_cast<int64_t>(q_tok0) * 4 + head] : 0.0f;
  const float w_hi = (q_tok2 < num_tokens) ? weights_f32[static_cast<int64_t>(q_tok2) * 4 + head] : 0.0f;
  const int32_t end0 = (q_tok0 < num_tokens) ? min(row_ends[q_tok0], score_stride) : 0;
  const int32_t end2 = (q_tok2 < num_tokens) ? min(row_ends[q_tok2], score_stride) : 0;

  for (int32_t k_base = static_cast<int32_t>(blockIdx.y) * 64; k_base < end_max;
       k_base += static_cast<int32_t>(gridDim.y) * 64) {
#pragma unroll
    for (int it = 0; it < 16; ++it) {
      const int idx = tid + it * 128;
      const int ki = idx >> 5;
      const int wi = idx & 31;
      const int32_t k_pos = k_base + ki;
      if (k_pos < end_max) {
        const uint8_t* k_row = idx_k_132b + static_cast<int64_t>(k_pos) * 132;
        smem_k[ki][wi] = __ldg(reinterpret_cast<const uint32_t*>(k_row) + wi);
        if (wi == 0) {
          smem_k_scale[ki] = *reinterpret_cast<const float*>(k_row + 128);
        }
      } else {
        smem_k[ki][wi] = 0u;
        if (wi == 0) {
          smem_k_scale[ki] = 0.0f;
        }
      }
    }
    __syncthreads();

    for (int nt = 0; nt < 8; ++nt) {
      if (k_base + nt * 8 >= end_max) break;
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t b0 = smem_k[nt * 8 + gid][ks * 8 + tid_g];
        const uint32_t b1 = smem_k[nt * 8 + gid][ks * 8 + 4 + tid_g];
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(qa[ks][0]), "r"(qa[ks][1]), "r"(qa[ks][2]), "r"(qa[ks][3]),
              "r"(b0), "r"(b1));
      }
      float s0 = fmaxf(d0, 0.0f) * w_lo;
      s0 += __shfl_xor_sync(0xffffffffu, s0, 4);
      s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
      float s1 = fmaxf(d1, 0.0f) * w_lo;
      s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
      float s2 = fmaxf(d2, 0.0f) * w_hi;
      s2 += __shfl_xor_sync(0xffffffffu, s2, 4);
      s2 += __shfl_xor_sync(0xffffffffu, s2, 8);
      float s3 = fmaxf(d3, 0.0f) * w_hi;
      s3 += __shfl_xor_sync(0xffffffffu, s3, 4);
      s3 += __shfl_xor_sync(0xffffffffu, s3, 8);
      if (head == 0) {
        const int32_t c0 = nt * 8 + tid_g * 2;
        const int32_t c1 = c0 + 1;
        const int32_t kp0 = k_base + c0;
        const int32_t kp1 = k_base + c1;
        const float sc0 = smem_k_scale[c0];
        const float sc1 = smem_k_scale[c1];
        if (kp0 < end0) {
          out_scores[static_cast<int64_t>(q_tok0) * score_stride + kp0] = s0 * sc0;
        }
        if (kp1 < end0) {
          out_scores[static_cast<int64_t>(q_tok0) * score_stride + kp1] = s1 * sc1;
        }
        if (kp0 < end2) {
          out_scores[static_cast<int64_t>(q_tok2) * score_stride + kp0] = s2 * sc0;
        }
        if (kp1 < end2) {
          out_scores[static_cast<int64_t>(q_tok2) * score_stride + kp1] = s3 * sc1;
        }
      }
    }
    __syncthreads();
  }
#else
  (void)out_scores; (void)q_fp8; (void)weights_f32; (void)idx_k_132b;
  (void)row_ends; (void)num_tokens; (void)score_stride;
#endif
}

}  // namespace

extern "C" {

AIKO_API int32_t aiko_init(int32_t device_id) {
  g_device = device_id;
  int32_t rc = check_cuda(cudaSetDevice(device_id), "cudaSetDevice");
  if (rc != 0) return rc;
  int maj = 0, min = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, device_id) == cudaSuccess &&
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, device_id) == cudaSuccess) {
    g_sm_arch = maj * 10 + min;
  }
  if (g_lt == nullptr) {
    rc = check_lt(cublasLtCreate(&g_lt), "cublasLtCreate");
    if (rc != 0) return rc;
  }
  ensure_mqa_split_scratch();
  return set_err(0, "ok");
}

static cublasLtMatmulDesc_t g_mxfp8_ops[32] = {};
static int g_mxfp8_ops_count = 0;

AIKO_API void aiko_destroy(void) {
  {
    std::lock_guard<std::mutex> lk(g_lt_cache_mu);
    for (int i = 0; i < g_lt_cache_count; ++i) {
      auto& e = g_lt_cache[i];
      if (e.valid) {
        if (e.c_desc) { cublasLtMatrixLayoutDestroy(e.c_desc); e.c_desc = nullptr; }
        if (e.b_desc) { cublasLtMatrixLayoutDestroy(e.b_desc); e.b_desc = nullptr; }
        if (e.a_desc) { cublasLtMatrixLayoutDestroy(e.a_desc); e.a_desc = nullptr; }
        if (e.op) { cublasLtMatmulDescDestroy(e.op); e.op = nullptr; }
        e.valid = 0;
      }
    }
    g_lt_cache_count = 0;
    std::memset(g_lt_hash, 0, sizeof(g_lt_hash));
    g_lt_bucket_count = 0;
    for (int i = 0; i < g_mxfp8_ops_count; ++i) {
      if (g_mxfp8_ops[i] != nullptr) {
        cublasLtMatmulDescDestroy(g_mxfp8_ops[i]);
        g_mxfp8_ops[i] = nullptr;
      }
    }
    g_mxfp8_ops_count = 0;
    ++g_lt_cache_gen;
    for (int i = 0; i < 4; ++i) {
      if (g_lt_pool[i].h != nullptr) {
        cublasLtDestroy(g_lt_pool[i].h);
        g_lt_pool[i].h = nullptr;
        g_lt_pool[i].st = nullptr;
      }
    }
    if (g_lt != nullptr) {
      cublasLtDestroy(g_lt);
      g_lt = nullptr;
    }
  }
  free_mqa_split_scratch();
  free_gdp_wy_scratch();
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

AIKO_API int32_t aiko_gemm_bf16_ws(
    void* out, const void* a, const void* b_nk,
    int32_t M, int32_t N, int32_t K, int32_t out_fp32,
    void* workspace, uint64_t workspace_bytes, uint64_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return 0;
  if (!g_lt) return set_err(-1, "aiko_init not called");
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  cublasLtHandle_t lt = get_lt_handle(st);
  size_t ws = workspace ? static_cast<size_t>(workspace_bytes) : 0;

  if (LtAlgoCacheEntry* ce = lt_cache_lookup(0, M, N, K, out_fp32, ws)) {
    float alpha = 1.0f, beta = 0.0f;
    return check_lt(cublasLtMatmul(lt, ce->op, &alpha, b_nk, ce->a_desc, a, ce->b_desc, &beta,
                                   out, ce->c_desc, out, ce->c_desc,
                                   &ce->algo, workspace, ws, st), "bf16 matmul");
  }

  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
  int32_t rc = check_lt(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "descCreate");
  if (rc) return rc;
  cublasOperation_t transa = CUBLAS_OP_T, transb = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa));
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb));

  cudaDataType_t ctype = out_fp32 ? CUDA_R_32F : CUDA_R_16BF;
  cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16BF, K, N, K);
  cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_16BF, K, M, K);
  cublasLtMatrixLayoutCreate(&c_desc, ctype, N, M, N);

  cublasLtMatmulAlgo_t chosen_algo{};
  bool have_algo = false;
  if (lt_bucket_algo_lookup(0, lt_bucket_m(M), N, K, out_fp32, ws, &chosen_algo)) {
    cublasLtMatmulHeuristicResult_t chk{};
    if (cublasLtMatmulAlgoCheck(lt, op, a_desc, b_desc, c_desc, c_desc, &chosen_algo, &chk) ==
            CUBLAS_STATUS_SUCCESS &&
        chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= ws) {
      have_algo = true;
    }
  }
  if (!have_algo) {
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
    cublasLtMatmulHeuristicResult_t res{};
    int returned = 0;
    rc = check_lt(cublasLtMatmulAlgoGetHeuristic(lt, op, a_desc, b_desc, c_desc, c_desc, pref, 1, &res, &returned),
                  "bf16 heuristic");
    cublasLtMatmulPreferenceDestroy(pref);
    if (!rc && returned == 0) {
      rc = set_err(-2, "cublasLt returned 0 BF16 algos");
    }
    if (rc) {
      cublasLtMatrixLayoutDestroy(c_desc);
      cublasLtMatrixLayoutDestroy(b_desc);
      cublasLtMatrixLayoutDestroy(a_desc);
      cublasLtMatmulDescDestroy(op);
      return rc;
    }
    chosen_algo = res.algo;
    lt_bucket_algo_store(0, M, N, K, out_fp32, ws, chosen_algo);
  }
  float alpha = 1.0f, beta = 0.0f;
  rc = check_lt(cublasLtMatmul(lt, op, &alpha, b_nk, a_desc, a, b_desc, &beta,
                               out, c_desc, out, c_desc,
                               &chosen_algo, workspace, ws, st), "bf16 matmul");
  LtAlgoCacheEntry* stored = lt_cache_store(0, M, N, K, out_fp32, ws, op, a_desc, b_desc, c_desc, chosen_algo);
  if (!stored) {
    cublasLtMatrixLayoutDestroy(c_desc);
    cublasLtMatrixLayoutDestroy(b_desc);
    cublasLtMatrixLayoutDestroy(a_desc);
    cublasLtMatmulDescDestroy(op);
  }
  return rc;
}

AIKO_API int32_t aiko_gemm_bf16(
    void* out, const void* a, const void* b_nk,
    int32_t M, int32_t N, int32_t K, int32_t out_fp32, uint64_t stream) {
  return aiko_gemm_bf16_ws(out, a, b_nk, M, N, K, out_fp32, nullptr, 0, stream);
}

AIKO_API int32_t aiko_gemm_mxfp8(
    void* out_bf16,
    const uint8_t* a_fp8, const uint8_t* a_sf_swizzled,
    const uint8_t* b_fp8_nk, const uint8_t* b_sf_swizzled,
    int32_t M, int32_t N, int32_t K,
    void* workspace, uint64_t workspace_bytes, uint64_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return 0;
  if (!g_lt) return set_err(-1, "aiko_init not called");
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  cublasLtHandle_t lt = get_lt_handle(st);
  size_t ws = static_cast<size_t>(workspace_bytes);

  static thread_local uint32_t tl_op_gen = 0;
  static thread_local cublasLtMatmulDesc_t tl_mxfp8_op = nullptr;
  if (tl_op_gen != g_lt_cache_gen || tl_mxfp8_op == nullptr) {
    tl_mxfp8_op = nullptr;
    int32_t rc = check_lt(cublasLtMatmulDescCreate(&tl_mxfp8_op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "mxfp8 desc");
    if (rc) return rc;
    cublasOperation_t transa = CUBLAS_OP_T, transb = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(tl_mxfp8_op, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa));
    cublasLtMatmulDescSetAttribute(tl_mxfp8_op, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb));
    int32_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    cublasLtMatmulDescSetAttribute(tl_mxfp8_op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode));
    cublasLtMatmulDescSetAttribute(tl_mxfp8_op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode));
    {
      std::lock_guard<std::mutex> lk(g_lt_cache_mu);
      if (g_mxfp8_ops_count < 32) {
        g_mxfp8_ops[g_mxfp8_ops_count++] = tl_mxfp8_op;
      }
    }
    tl_op_gen = g_lt_cache_gen;
  }
  cublasLtMatmulDescSetAttribute(tl_mxfp8_op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &b_sf_swizzled, sizeof(b_sf_swizzled));
  cublasLtMatmulDescSetAttribute(tl_mxfp8_op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_sf_swizzled, sizeof(a_sf_swizzled));

  if (LtAlgoCacheEntry* ce = lt_cache_lookup(1, M, N, K, 0, workspace_bytes)) {
    float alpha = 1.0f, beta = 0.0f;
    return check_lt(cublasLtMatmul(lt, tl_mxfp8_op, &alpha, b_fp8_nk, ce->a_desc, a_fp8, ce->b_desc, &beta,
                                   out_bf16, ce->c_desc, out_bf16, ce->c_desc,
                                   &ce->algo, workspace, ws, st), "mxfp8 matmul");
  }

  cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
  cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8F_E4M3, K, N, K);
  cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8F_E4M3, K, M, K);
  cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16BF, N, M, N);

  cublasLtMatmulAlgo_t chosen_algo{};
  bool have_algo = false;
  int32_t rc = 0;
  if (lt_bucket_algo_lookup(1, lt_bucket_m(M), N, K, 0, workspace_bytes, &chosen_algo)) {
    cublasLtMatmulHeuristicResult_t chk{};
    if (cublasLtMatmulAlgoCheck(lt, tl_mxfp8_op, a_desc, b_desc, c_desc, c_desc, &chosen_algo, &chk) ==
            CUBLAS_STATUS_SUCCESS &&
        chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= ws) {
      have_algo = true;
    }
  }
  if (!have_algo) {
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
    cublasLtMatmulHeuristicResult_t res{};
    int returned = 0;
    rc = check_lt(cublasLtMatmulAlgoGetHeuristic(lt, tl_mxfp8_op, a_desc, b_desc, c_desc, c_desc, pref, 1, &res, &returned),
                  "mxfp8 heuristic");
    cublasLtMatmulPreferenceDestroy(pref);
    if (!rc && returned == 0) {
      rc = set_err(-3, "cublasLt returned 0 MXFP8 algos");
    }
    if (rc) {
      cublasLtMatrixLayoutDestroy(c_desc);
      cublasLtMatrixLayoutDestroy(b_desc);
      cublasLtMatrixLayoutDestroy(a_desc);
      return rc;
    }
    chosen_algo = res.algo;
    lt_bucket_algo_store(1, M, N, K, 0, workspace_bytes, chosen_algo);
  }
  float alpha = 1.0f, beta = 0.0f;
  rc = check_lt(cublasLtMatmul(lt, tl_mxfp8_op, &alpha, b_fp8_nk, a_desc, a_fp8, b_desc, &beta,
                               out_bf16, c_desc, out_bf16, c_desc,
                               &chosen_algo, workspace, ws, st), "mxfp8 matmul");
  LtAlgoCacheEntry* stored = lt_cache_store(1, M, N, K, 0, workspace_bytes, nullptr, a_desc, b_desc, c_desc, chosen_algo);
  if (!stored) {
    cublasLtMatrixLayoutDestroy(c_desc);
    cublasLtMatrixLayoutDestroy(b_desc);
    cublasLtMatrixLayoutDestroy(a_desc);
  }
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
  cudaError_t err;
#define LAUNCH_BF16_GEMV(TM) do { \
    dim3 g((N + 3) / 4, (M + (TM) - 1) / (TM)); \
    size_t smem_x = static_cast<size_t>(TM) * static_cast<size_t>(K) * sizeof(__nv_bfloat16); \
    bool use_sm = (smem_x <= 24576); \
    size_t sm = use_sm ? smem_x : 0; \
    if (out_fp32) { \
      if (use_sm) err = persist_l2 \
          ? vllm::pdl::launch_pdl(vllm::basalt_sm120::bf16_w16a16_gemv_sm120_kernel<TM, true, true, true>, g, dim3(128), sm, st, out, static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(w_bf16), (int64_t)K, (int64_t)K, (int64_t)N, M, N, K) \
          : vllm::pdl::launch_pdl(vllm::basalt_sm120::bf16_w16a16_gemv_sm120_kernel<TM, true, true, false>, g, dim3(128), sm, st, out, static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(w_bf16), (int64_t)K, (int64_t)K, (int64_t)N, M, N, K); \
      else err = persist_l2 \
          ? vllm::pdl::launch_pdl(vllm::basalt_sm120::bf16_w16a16_gemv_sm120_kernel<TM, false, true, true>, g, dim3(128), 0, st, out, static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(w_bf16), (int64_t)K, (int64_t)K, (int64_t)N, M, N, K) \
          : vllm::pdl::launch_pdl(vllm::basalt_sm120::bf16_w16a16_gemv_sm120_kernel<TM, false, true, false>, g, dim3(128), 0, st, out, static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(w_bf16), (int64_t)K, (int64_t)K, (int64_t)N, M, N, K); \
    } else { \
      if (use_sm) err = persist_l2 \
          ? vllm::pdl::launch_pdl(vllm::basalt_sm120::bf16_w16a16_gemv_sm120_kernel<TM, true, false, true>, g, dim3(128), sm, st, out, static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(w_bf16), (int64_t)K, (int64_t)K, (int64_t)N, M, N, K) \
          : vllm::pdl::launch_pdl(vllm::basalt_sm120::bf16_w16a16_gemv_sm120_kernel<TM, true, false, false>, g, dim3(128), sm, st, out, static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(w_bf16), (int64_t)K, (int64_t)K, (int64_t)N, M, N, K); \
      else err = persist_l2 \
          ? vllm::pdl::launch_pdl(vllm::basalt_sm120::bf16_w16a16_gemv_sm120_kernel<TM, false, false, true>, g, dim3(128), 0, st, out, static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(w_bf16), (int64_t)K, (int64_t)K, (int64_t)N, M, N, K) \
          : vllm::pdl::launch_pdl(vllm::basalt_sm120::bf16_w16a16_gemv_sm120_kernel<TM, false, false, false>, g, dim3(128), 0, st, out, static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(w_bf16), (int64_t)K, (int64_t)K, (int64_t)N, M, N, K); \
    } \
  } while (0)
  if (M <= 1) LAUNCH_BF16_GEMV(1);
  else if (M == 2) LAUNCH_BF16_GEMV(2);
  else if (M == 3) LAUNCH_BF16_GEMV(3);
  else if (M <= 4) LAUNCH_BF16_GEMV(4);
  else if (M <= 6) LAUNCH_BF16_GEMV(6);
  else LAUNCH_BF16_GEMV(8);
#undef LAUNCH_BF16_GEMV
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
  cudaError_t err;
  if ((K & 255) == 0 && (N & 7) == 0 && !bias_bf16_or_null) {
#define LAUNCH_MXFP8_COAL(TM, KR, FUSE) do { \
      constexpr int RPC = 4 * (KR); \
      dim3 g((N + RPC - 1) / RPC, (M + (TM) - 1) / (TM)); \
      size_t smem_x = static_cast<size_t>(TM) * static_cast<size_t>(K) * sizeof(__nv_bfloat16); \
      bool use_sm = ((TM) >= 6) ? (smem_x <= 24576) : (smem_x <= 49152); \
      if (use_sm) { \
        err = vllm::pdl::launch_pdl( \
            vllm::basalt_sm120::mxfp8_w8a16_gemv_coalesced_sm120_kernel<__nv_bfloat16, TM, false, true, FUSE, false, KR>, \
            g, dim3(128), smem_x, st, \
            static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(x_bf16), \
            w_fp8, w_sf_swizzled, static_cast<const __nv_bfloat16*>(nullptr), \
            M, N, K, num_k_tiles, clamp_scale); \
      } else { \
        err = vllm::pdl::launch_pdl( \
            vllm::basalt_sm120::mxfp8_w8a16_gemv_coalesced_sm120_kernel<__nv_bfloat16, TM, false, false, FUSE, false, KR>, \
            g, dim3(128), 0, st, \
            static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(x_bf16), \
            w_fp8, w_sf_swizzled, static_cast<const __nv_bfloat16*>(nullptr), \
            M, N, K, num_k_tiles, clamp_scale); \
      } \
    } while (0)
    if (clamp_scale > 0.0f) {
      if (M <= 1) LAUNCH_MXFP8_COAL(1, 2, true);
      else if (M == 2) LAUNCH_MXFP8_COAL(2, 2, true);
      else if (M == 3) LAUNCH_MXFP8_COAL(3, 2, true);
      else if (M <= 4) LAUNCH_MXFP8_COAL(4, 2, true);
      else if (M <= 6) LAUNCH_MXFP8_COAL(6, 1, true);
      else LAUNCH_MXFP8_COAL(8, 1, true);
    } else {
      if (M <= 1) LAUNCH_MXFP8_COAL(1, 2, false);
      else if (M == 2) LAUNCH_MXFP8_COAL(2, 2, false);
      else if (M == 3) LAUNCH_MXFP8_COAL(3, 2, false);
      else if (M <= 4) LAUNCH_MXFP8_COAL(4, 2, false);
      else if (M <= 6) LAUNCH_MXFP8_COAL(6, 1, false);
      else LAUNCH_MXFP8_COAL(8, 1, false);
    }
#undef LAUNCH_MXFP8_COAL
    return check_cuda(err, "gemv_mxfp8_coalesced");
  }
  size_t smem_x = static_cast<size_t>(K) * sizeof(__nv_bfloat16);
  dim3 grid((N + 3) / 4, M);
  if (clamp_scale > 0.0f) {
    err = bias_bf16_or_null
        ? vllm::pdl::launch_pdl(vllm::basalt_sm120::mxfp8_w8a16_gemv_sm120_kernel<__nv_bfloat16, 1, true, true, true, false>,
            grid, dim3(128), smem_x, st, static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(x_bf16),
            w_fp8, w_sf_swizzled, static_cast<const __nv_bfloat16*>(bias_bf16_or_null), M, N, K, num_k_tiles, clamp_scale)
        : vllm::pdl::launch_pdl(vllm::basalt_sm120::mxfp8_w8a16_gemv_sm120_kernel<__nv_bfloat16, 1, false, true, true, false>,
            grid, dim3(128), smem_x, st, static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(x_bf16),
            w_fp8, w_sf_swizzled, static_cast<const __nv_bfloat16*>(nullptr), M, N, K, num_k_tiles, clamp_scale);
  } else {
    err = bias_bf16_or_null
        ? vllm::pdl::launch_pdl(vllm::basalt_sm120::mxfp8_w8a16_gemv_sm120_kernel<__nv_bfloat16, 1, true, true, false, false>,
            grid, dim3(128), smem_x, st, static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(x_bf16),
            w_fp8, w_sf_swizzled, static_cast<const __nv_bfloat16*>(bias_bf16_or_null), M, N, K, num_k_tiles, 0.0f)
        : vllm::pdl::launch_pdl(vllm::basalt_sm120::mxfp8_w8a16_gemv_sm120_kernel<__nv_bfloat16, 1, false, true, false, false>,
            grid, dim3(128), smem_x, st, static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(x_bf16),
            w_fp8, w_sf_swizzled, static_cast<const __nv_bfloat16*>(nullptr), M, N, K, num_k_tiles, 0.0f);
  }
  return check_cuda(err, "gemv_mxfp8");
}

AIKO_API int32_t aiko_bf16_c12_gemv(
    void* out, const void* x_bf16, const uint8_t* w_c12,
    int32_t M, int32_t N, int32_t K, int32_t out_fp32, int32_t persist_l2, uint64_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  cudaError_t err;
#define LAUNCH_C12_GEMV(TM) do { \
    dim3 g((N + 7) / 8, (M + (TM) - 1) / (TM)); \
    size_t smem_x = static_cast<size_t>(TM) * static_cast<size_t>(K) * sizeof(__nv_bfloat16); \
    if (smem_x <= 24576) { \
      err = persist_l2 \
          ? vllm::pdl::launch_pdl(vllm::basalt_sm120::bf16_c12_gemv_sm120_kernel<TM, true, true>, g, dim3(128), smem_x, st, out, static_cast<const __nv_bfloat16*>(x_bf16), w_c12, (int64_t)K, (int64_t)N, M, N, K, out_fp32 != 0) \
          : vllm::pdl::launch_pdl(vllm::basalt_sm120::bf16_c12_gemv_sm120_kernel<TM, true, false>, g, dim3(128), smem_x, st, out, static_cast<const __nv_bfloat16*>(x_bf16), w_c12, (int64_t)K, (int64_t)N, M, N, K, out_fp32 != 0); \
    } else { \
      err = persist_l2 \
          ? vllm::pdl::launch_pdl(vllm::basalt_sm120::bf16_c12_gemv_sm120_kernel<TM, false, true>, g, dim3(128), 0, st, out, static_cast<const __nv_bfloat16*>(x_bf16), w_c12, (int64_t)K, (int64_t)N, M, N, K, out_fp32 != 0) \
          : vllm::pdl::launch_pdl(vllm::basalt_sm120::bf16_c12_gemv_sm120_kernel<TM, false, false>, g, dim3(128), 0, st, out, static_cast<const __nv_bfloat16*>(x_bf16), w_c12, (int64_t)K, (int64_t)N, M, N, K, out_fp32 != 0); \
    } \
  } while (0)
  if (M == 1) LAUNCH_C12_GEMV(1);
  else if (M == 2) LAUNCH_C12_GEMV(2);
  else if (M == 3) LAUNCH_C12_GEMV(3);
  else if (M <= 4) LAUNCH_C12_GEMV(4);
  else if (M <= 6) LAUNCH_C12_GEMV(6);
  else if (M <= 8) LAUNCH_C12_GEMV(8);
  else if (M <= 12) LAUNCH_C12_GEMV(12);
  else LAUNCH_C12_GEMV(16);
#undef LAUNCH_C12_GEMV
  return check_cuda(err, "bf16_c12_gemv");
}

AIKO_API int32_t aiko_bf16_c12_dual_gemv(
    void* out0, void* out1, const void* x_bf16,
    const uint8_t* w0_c12, const uint8_t* w1_c12,
    int32_t M, int32_t N0, int32_t N1, int32_t K,
    int32_t out0_fp32, int32_t out1_fp32, uint64_t stream) {
  if (M <= 0 || K <= 0 || (N0 <= 0 && N1 <= 0)) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  int32_t blocks0 = (N0 + 7) / 8;
  int32_t blocks1 = (N1 + 7) / 8;
  cudaError_t err;
#define LAUNCH_C12_DUAL(TM) do { \
    dim3 g(blocks0 + blocks1, (M + (TM) - 1) / (TM)); \
    size_t smem_x = static_cast<size_t>(TM) * static_cast<size_t>(K) * sizeof(__nv_bfloat16); \
    if (smem_x <= 24576) { \
      err = vllm::pdl::launch_pdl(vllm::basalt_sm120::bf16_c12_dual_gemv_sm120_kernel<TM, true>, g, dim3(128), smem_x, st, out0, out1, static_cast<const __nv_bfloat16*>(x_bf16), w0_c12, w1_c12, (int64_t)K, (int64_t)N0, (int64_t)N1, M, N0, N1, K, blocks0, out0_fp32 != 0, out1_fp32 != 0); \
    } else { \
      err = vllm::pdl::launch_pdl(vllm::basalt_sm120::bf16_c12_dual_gemv_sm120_kernel<TM, false>, g, dim3(128), 0, st, out0, out1, static_cast<const __nv_bfloat16*>(x_bf16), w0_c12, w1_c12, (int64_t)K, (int64_t)N0, (int64_t)N1, M, N0, N1, K, blocks0, out0_fp32 != 0, out1_fp32 != 0); \
    } \
  } while (0)
  if (M == 1) LAUNCH_C12_DUAL(1);
  else if (M == 2) LAUNCH_C12_DUAL(2);
  else if (M == 3) LAUNCH_C12_DUAL(3);
  else if (M <= 4) LAUNCH_C12_DUAL(4);
  else if (M <= 6) LAUNCH_C12_DUAL(6);
  else if (M <= 8) LAUNCH_C12_DUAL(8);
  else if (M <= 12) LAUNCH_C12_DUAL(12);
  else LAUNCH_C12_DUAL(16);
#undef LAUNCH_C12_DUAL
  return check_cuda(err, "bf16_c12_dual_gemv");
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

AIKO_API int32_t aiko_gdp_conv1d_state_write_snap(
    void* conv_state, const void* mixed_qkv,
    const int32_t* query_start_loc, const int32_t* state_indices,
    const uint8_t* has_init_state,
    int32_t num_seqs, int32_t DIM, int32_t conv_k, int32_t null_block_id,
    int32_t snap_tok_idx, int32_t snap_slot, uint64_t stream) {
  (void)conv_k;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  dim3 grid((DIM + 255) / 256, num_seqs);
  vllm::basalt_sm120::gdp_conv1d_state_write_sm120_kernel<<<grid, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(conv_state), static_cast<const __nv_bfloat16*>(mixed_qkv),
      query_start_loc, state_indices, reinterpret_cast<const bool*>(has_init_state),
      DIM, static_cast<int64_t>(DIM) * 3, 3, 1, DIM, num_seqs, null_block_id,
      snap_tok_idx, snap_slot);
  return check_cuda(cudaGetLastError(), "gdp_conv1d_state_write_snap");
}

AIKO_API int32_t aiko_gdp_conv1d_state_write(
    void* conv_state, const void* mixed_qkv,
    const int32_t* query_start_loc, const int32_t* state_indices,
    const uint8_t* has_init_state,
    int32_t num_seqs, int32_t DIM, int32_t conv_k, int32_t null_block_id, uint64_t stream) {
  return aiko_gdp_conv1d_state_write_snap(
      conv_state, mixed_qkv, query_start_loc, state_indices, has_init_state,
      num_seqs, DIM, conv_k, null_block_id, -1, -1, stream);
}

AIKO_API int32_t aiko_gdp_gates_expand(
    float* g_exp, float* beta_exp,
    const void* decay_bf16, const void* beta_bf16,
    const float* a_log, const float* dt_bias,
    int32_t T, int32_t H, int32_t Hh, uint64_t stream) {
  int64_t total = static_cast<int64_t>(T) * H;
  const bool packed = (static_cast<const __nv_bfloat16*>(beta_bf16) ==
                       static_cast<const __nv_bfloat16*>(decay_bf16) + H);
  const int64_t decay_s0 = packed ? static_cast<int64_t>(H) * (1 + Hh) : static_cast<int64_t>(H);
  const int64_t beta_s0 = packed ? static_cast<int64_t>(H) * (1 + Hh) : static_cast<int64_t>(H) * Hh;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  vllm::basalt_sm120::gdp_gates_expand_sm120_kernel<<<(total + 255) / 256, 256, 0, st>>>(
      g_exp, beta_exp, static_cast<const __nv_bfloat16*>(decay_bf16),
      static_cast<const __nv_bfloat16*>(beta_bf16), a_log, dt_bias,
      decay_s0, 1, beta_s0, Hh, 1, 0.0f, false, T, H, Hh);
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
  const bool packed = (static_cast<const __nv_bfloat16*>(beta_bf16) ==
                       static_cast<const __nv_bfloat16*>(decay_bf16) + H);
  const int64_t decay_s0 = packed ? static_cast<int64_t>(H) * (1 + Hh) : static_cast<int64_t>(H);
  const int64_t beta_s0 = packed ? static_cast<int64_t>(H) * (1 + Hh) : static_cast<int64_t>(H) * Hh;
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
      decay_s0, 1,
      beta_s0, static_cast<int64_t>(Hh), 1,
      static_cast<int64_t>(HV) * V_dim * 128, static_cast<int64_t>(V_dim) * 128, 128,
      1, 1, H, HV, V_dim, Hh, 0.0f, false, static_cast<int64_t>(null_block_id));
  return check_cuda(err, "gdp_decode");
}

AIKO_API int32_t aiko_gdp_prefill_scan_snap(
    void* out_bf16, float* ssm_state_f32, void* records_ws,
    const void* q_norm, const void* k_exp, const void* v_exp,
    const float* g_exp, const float* beta_exp,
    const int32_t* query_start_loc, const int32_t* state_indices,
    const uint8_t* has_init_state,
    int32_t T, int32_t num_seqs, int32_t H, int32_t HV, int32_t V_dim,
    int32_t null_block_id, int32_t snap_tok_idx, int32_t snap_slot, uint64_t stream) {
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  static int enable_wy = -1;
  if (enable_wy < 0) {
    const char* env = std::getenv("AIKO_GDP_WY");
    enable_wy = (env != nullptr && env[0] == '0') ? 0 : 1;
  }
  const bool wy_snap_ok = (snap_slot < 0) || (snap_tok_idx > 0 && (snap_tok_idx % kGdpWyBt) == 0);
  if (enable_wy && wy_snap_ok && g_sm_arch >= 80 && T >= 128 && num_seqs > 0 &&
      H == 24 && HV == 24 && V_dim == 64) {
    const int32_t max_chunks = (T + kGdpWyBt - 1) / kGdpWyBt + num_seqs;
    if (ensure_gdp_wy_scratch(max_chunks, H, num_seqs)) {
      gdp_wy_plan_chunks_kernel<<<1, 32, 0, st>>>(
          g_gdp_wy.chunk_seq, g_gdp_wy.chunk_tok0, g_gdp_wy.chunk_len,
          g_gdp_wy.seq_chunk_off, g_gdp_wy.total_chunks, query_start_loc, num_seqs);
      dim3 g_ch(H, max_chunks);
      gdp_wy_stage1_bf16_kernel<<<g_ch, 128, 0, st>>>(
          g_gdp_wy.W, g_gdp_wy.U, g_gdp_wy.M_qk, g_gdp_wy.G_chunk, g_gdp_wy.decay,
          static_cast<const __nv_bfloat16*>(q_norm),
          static_cast<const __nv_bfloat16*>(k_exp),
          static_cast<const __nv_bfloat16*>(v_exp),
          g_exp, beta_exp, g_gdp_wy.chunk_tok0, g_gdp_wy.chunk_len,
          g_gdp_wy.total_chunks, H);
      dim3 g_s2(H, 4, num_seqs);
      gdp_wy_stage2_fused_kernel<<<g_s2, 128, 0, st>>>(
          static_cast<__nv_bfloat16*>(out_bf16), ssm_state_f32,
          static_cast<const __nv_bfloat16*>(q_norm),
          static_cast<const __nv_bfloat16*>(k_exp),
          g_gdp_wy.W, g_gdp_wy.U, g_gdp_wy.M_qk, g_gdp_wy.G_chunk, g_gdp_wy.decay,
          g_gdp_wy.chunk_tok0, g_gdp_wy.chunk_len, g_gdp_wy.seq_chunk_off,
          state_indices, reinterpret_cast<const bool*>(has_init_state),
          static_cast<int64_t>(HV) * V_dim * 128,
          static_cast<int64_t>(V_dim) * 128, 128, H, null_block_id,
          snap_tok_idx, snap_slot);
      return check_cuda(cudaGetLastError(), "gdp_prefill_wy_fused");
    }
  }
  auto* rec_ptr = static_cast<vllm::basalt_sm120::GdpScanRecord*>(records_ws);
  int total_rec = T * H;
  vllm::basalt_sm120::gdp_prefill_record_sm120_kernel<<<(total_rec + 7) / 8, 256, 0, st>>>(
      rec_ptr, static_cast<const __nv_bfloat16*>(k_exp), g_exp, beta_exp, T, H);
  int32_t e1 = check_cuda(cudaGetLastError(), "gdp_prefill_record");
  if (e1 != 0) return e1;
  static int scan_mode = -1;
  if (scan_mode < 0) {
    const char* env = std::getenv("AIKO_GDP_SCAN_MODE");
    scan_mode = env ? std::atoi(env) : 1; // 1=16x8 (fastest on SM120), 2=8x8
  }
  if (scan_mode == 2 && (V_dim & 7) == 0) {
    dim3 grid(H, V_dim / 8, num_seqs);
    vllm::basalt_sm120::gdp_prefill_scan_sm120_kernel<8>
        <<<grid, 8 * vllm::basalt_sm120::kGdpScanLanes, 0, st>>>(
            static_cast<__nv_bfloat16*>(out_bf16), ssm_state_f32,
            static_cast<const __nv_bfloat16*>(q_norm),
            static_cast<const __nv_bfloat16*>(k_exp),
            static_cast<const __nv_bfloat16*>(v_exp),
            rec_ptr, query_start_loc, state_indices,
            reinterpret_cast<const bool*>(has_init_state),
            static_cast<int64_t>(HV) * V_dim * 128,
            static_cast<int64_t>(V_dim) * 128, 128, H, null_block_id,
            snap_tok_idx, snap_slot);
  } else {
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
            static_cast<int64_t>(V_dim) * 128, 128, H, null_block_id,
            snap_tok_idx, snap_slot);
  }
  return check_cuda(cudaGetLastError(), "gdp_prefill_scan");
}

AIKO_API int32_t aiko_gdp_prefill_scan(
    void* out_bf16, float* ssm_state_f32, void* records_ws,
    const void* q_norm, const void* k_exp, const void* v_exp,
    const float* g_exp, const float* beta_exp,
    const int32_t* query_start_loc, const int32_t* state_indices,
    const uint8_t* has_init_state,
    int32_t T, int32_t num_seqs, int32_t H, int32_t HV, int32_t V_dim,
    int32_t null_block_id, uint64_t stream) {
  return aiko_gdp_prefill_scan_snap(
      out_bf16, ssm_state_f32, records_ws, q_norm, k_exp, v_exp, g_exp, beta_exp,
      query_start_loc, state_indices, has_init_state,
      T, num_seqs, H, HV, V_dim, null_block_id, -1, -1, stream);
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

AIKO_API int32_t aiko_kv_dequant_fp8_to_bf16(
    void* out_bf16_512, const uint8_t* kv_528b, int32_t seq_kv, uint64_t stream) {
  if (seq_kv <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  kv_dequant_fp8_to_bf16_kernel<<<seq_kv, 128, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_bf16_512), kv_528b, seq_kv);
  return check_cuda(cudaGetLastError(), "kv_dequant_fp8_to_bf16");
}

AIKO_API int32_t aiko_mqa_bf16_prefill_causal(
    void* out_bf16, const void* q_bf16, const void* kv_bf16_512,
    int32_t start_pos, int32_t num_tokens, int32_t H,
    int32_t seq_kv, float sm_scale, uint64_t stream) {
  if (num_tokens <= 0 || H <= 0) return 0;
  static bool smem_set = false;
  if (!smem_set) {
    cudaFuncSetAttribute(mqa_bf16_prefill_causal_mma_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kMqaCausalSmemBytes));
    smem_set = true;
  }
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  dim3 grid((num_tokens + kMqaBq - 1) / kMqaBq, H);
  float sm_log2 = sm_scale * 1.4426950408889634f;
  mqa_bf16_prefill_causal_mma_kernel<<<grid, 128, kMqaCausalSmemBytes, st>>>(
      static_cast<__nv_bfloat16*>(out_bf16),
      static_cast<const __nv_bfloat16*>(q_bf16),
      static_cast<const __nv_bfloat16*>(kv_bf16_512),
      start_pos, num_tokens, H, seq_kv, sm_log2);
  return check_cuda(cudaGetLastError(), "mqa_bf16_prefill_causal");
}

AIKO_API int32_t aiko_mqa_bf16_prefill_sparse(
    void* out_bf16, const void* q_bf16, const void* kv_bf16_512,
    const int32_t* topk_indices, int32_t num_tokens, int32_t H,
    int32_t seq_kv, int32_t index_topk, float sm_scale, uint64_t stream) {
  if (num_tokens <= 0 || H <= 0 || index_topk <= 0) return 0;
  constexpr size_t kSmem = (16 + 4 * kSpBk) * static_cast<size_t>(kMqaLd) * sizeof(__nv_bfloat16);
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  float sm_log2 = sm_scale * 1.4426950408889634f;
  mqa_bf16_prefill_sparse_mma_kernel<<<num_tokens, 128, kSmem, st>>>(
      static_cast<__nv_bfloat16*>(out_bf16),
      static_cast<const __nv_bfloat16*>(q_bf16),
      static_cast<const __nv_bfloat16*>(kv_bf16_512),
      topk_indices, num_tokens, H, seq_kv, index_topk, sm_log2);
  return check_cuda(cudaGetLastError(), "mqa_bf16_prefill_sparse");
}

AIKO_API int32_t aiko_indexer_q_quant_scale(
    uint8_t* out_q_fp8, float* out_weights,
    const void* q_bf16, const void* weights_bf16,
    int32_t num_tokens, int32_t n_heads, int32_t w_stride,
    float weights_scale, float amax_floor,
    uint64_t stream) {
  if (num_tokens <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  dim3 grid(num_tokens, n_heads);
  indexer_q_quant_scale_kernel<<<grid, 128, 0, st>>>(
      out_q_fp8, out_weights,
      static_cast<const __nv_bfloat16*>(q_bf16),
      static_cast<const __nv_bfloat16*>(weights_bf16),
      num_tokens, n_heads, w_stride, weights_scale, amax_floor);
  return check_cuda(cudaGetLastError(), "indexer_q_quant_scale");
}

AIKO_API int32_t aiko_indexer_k_norm_cache(
    uint8_t* idx_k_cache_132b,
    const void* k_bf16, const void* ln_w_bf16, const void* ln_b_bf16,
    const int32_t* slot_ids, int32_t num_tokens, int32_t k_stride,
    float eps, float amax_floor,
    uint64_t stream) {
  if (num_tokens <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  indexer_k_norm_cache_kernel<<<num_tokens, 128, 0, st>>>(
      idx_k_cache_132b,
      static_cast<const __nv_bfloat16*>(k_bf16),
      static_cast<const __nv_bfloat16*>(ln_w_bf16),
      static_cast<const __nv_bfloat16*>(ln_b_bf16),
      slot_ids, num_tokens, k_stride, eps, amax_floor);
  return check_cuda(cudaGetLastError(), "indexer_k_norm_cache");
}

AIKO_API int32_t aiko_indexer_mqa_logits_prefill(
    float* out_scores, const uint8_t* q_fp8, const float* weights_f32,
    const uint8_t* idx_k_cache_132b, const int32_t* row_ends,
    int32_t num_tokens, int32_t score_stride, uint64_t stream) {
  if (num_tokens <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  static int force_scalar = -1;
  if (force_scalar < 0) {
    const char* env = std::getenv("AIKO_INDEXER_SCALAR");
    force_scalar = (env != nullptr && env[0] == '1') ? 1 : 0;
  }
  if (!force_scalar && g_sm_arch >= 89) {
    const int32_t q_blocks = (num_tokens + 15) / 16;
    const int32_t k_splits = (score_stride >= 512 && q_blocks < 192)
        ? std::min<int32_t>(64, std::max<int32_t>(1, 192 / q_blocks))
        : 1;
    indexer_mqa_logits_prefill_mma_kernel<<<dim3(q_blocks, k_splits), 128, 0, st>>>(
        out_scores, q_fp8, weights_f32, idx_k_cache_132b, row_ends,
        num_tokens, score_stride);
    return check_cuda(cudaGetLastError(), "indexer_mqa_logits_prefill_mma");
  }
  int32_t k_splits = (num_tokens < 16 && score_stride >= 1024)
      ? std::min<int32_t>(64, std::max<int32_t>(1, 160 / num_tokens))
      : 1;
  indexer_mqa_logits_prefill_kernel<<<dim3(num_tokens, k_splits), 256, 0, st>>>(
      out_scores, q_fp8, weights_f32, idx_k_cache_132b, row_ends,
      num_tokens, score_stride);
  return check_cuda(cudaGetLastError(), "indexer_mqa_logits_prefill");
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
  int S = M * topk;

  // Tier 2: Expert-deduplicated grouped W4A16 MoE (2 <= M <= 64, S <= 1024, CUDA-graph safe!)
  if (M >= 2 && meta_ws_or_null != nullptr && S <= 1024 && K <= 4096) {
    int meta_header_ints = ((3 * S + 4) + 3) & ~3;
    int32_t* meta_i32 = meta_ws_or_null;
    float* out_f32 = reinterpret_cast<float*>(meta_i32 + meta_header_ints);
    int P = 1;
    while (P < S) P <<= 1;
    cudaError_t e0 = vllm::pdl::launch_pdl(
        vllm::basalt_sm120::mxfp4_moe_group_experts_kernel<int32_t>, dim3(1),
        dim3(128), 0, st, meta_i32, out_f32, topk_ids, S, P, E, M * K);
    if (e0 != cudaSuccess) return check_cuda(e0, "mxfp4_moe_group_experts");

    int max_u = (S < E) ? S : E;
    dim3 g1((N + 15) / 16, max_u);
    size_t sm1 = static_cast<size_t>(4 * K) * sizeof(__nv_bfloat16);
    cudaError_t e1 = sf_is_swizzled
        ? vllm::pdl::launch_pdl(
              vllm::basalt_sm120::mxfp4_w4a16_moe_w1_grouped_kernel<__nv_bfloat16, true>,
              g1, dim3(128), sm1, st,
              static_cast<__nv_bfloat16*>(ws_inter_bf16), static_cast<const __nv_bfloat16*>(a_bf16),
              w1_fp4, w1_sf, meta_i32, S, N, K, topk, w1_eb, w1_sfb, num_k_tiles, clamp_scale)
        : vllm::pdl::launch_pdl(
              vllm::basalt_sm120::mxfp4_w4a16_moe_w1_grouped_kernel<__nv_bfloat16, false>,
              g1, dim3(128), sm1, st,
              static_cast<__nv_bfloat16*>(ws_inter_bf16), static_cast<const __nv_bfloat16*>(a_bf16),
              w1_fp4, w1_sf, meta_i32, S, N, K, topk, w1_eb, w1_sfb, num_k_tiles, clamp_scale);
    if (e1 != cudaSuccess) return check_cuda(e1, "mxfp4_moe_w1_grouped");

    dim3 g2((K + 7) / 8, max_u);
    size_t sm2 = static_cast<size_t>(4 * N) * sizeof(__nv_bfloat16);
    cudaError_t e2;
    if (sm2 <= 16384) {
      e2 = sf_is_swizzled
          ? vllm::pdl::launch_pdl(
                vllm::basalt_sm120::mxfp4_w4a16_moe_w2_grouped_kernel<__nv_bfloat16, true, true>,
                g2, dim3(128), sm2, st, out_f32, static_cast<const __nv_bfloat16*>(ws_inter_bf16),
                w2_fp4, w2_sf, topk_weights_f32, meta_i32, S, N, K, topk, w2_eb, w2_sfb, num_n_tiles)
          : vllm::pdl::launch_pdl(
                vllm::basalt_sm120::mxfp4_w4a16_moe_w2_grouped_kernel<__nv_bfloat16, false, true>,
                g2, dim3(128), sm2, st, out_f32, static_cast<const __nv_bfloat16*>(ws_inter_bf16),
                w2_fp4, w2_sf, topk_weights_f32, meta_i32, S, N, K, topk, w2_eb, w2_sfb, num_n_tiles);
    } else {
      e2 = sf_is_swizzled
          ? vllm::pdl::launch_pdl(
                vllm::basalt_sm120::mxfp4_w4a16_moe_w2_grouped_kernel<__nv_bfloat16, true, false>,
                g2, dim3(128), 0, st, out_f32, static_cast<const __nv_bfloat16*>(ws_inter_bf16),
                w2_fp4, w2_sf, topk_weights_f32, meta_i32, S, N, K, topk, w2_eb, w2_sfb, num_n_tiles)
          : vllm::pdl::launch_pdl(
                vllm::basalt_sm120::mxfp4_w4a16_moe_w2_grouped_kernel<__nv_bfloat16, false, false>,
                g2, dim3(128), 0, st, out_f32, static_cast<const __nv_bfloat16*>(ws_inter_bf16),
                w2_fp4, w2_sf, topk_weights_f32, meta_i32, S, N, K, topk, w2_eb, w2_sfb, num_n_tiles);
    }
    if (e2 != cudaSuccess) return check_cuda(e2, "mxfp4_moe_w2_grouped");

    if (norm_weight_or_null != nullptr && K <= 4096) {
      cudaError_t e3 = vllm::pdl::launch_pdl(
          vllm::basalt_sm120::mxfp4_moe_f32_to_rmsnorm_act_kernel<__nv_bfloat16>,
          dim3(M), dim3(256), 0, st,
          static_cast<__nv_bfloat16*>(out_bf16), out_f32,
          static_cast<const __nv_bfloat16*>(norm_weight_or_null), norm_eps, K);
      return check_cuda(e3, "mxfp4_moe_f32_to_rmsnorm_act");
    }
    cudaError_t e3 = vllm::pdl::launch_pdl(
        vllm::basalt_sm120::mxfp4_moe_f32_to_act_kernel<__nv_bfloat16>,
        dim3((M * K + 255) / 256), dim3(256), 0, st,
        static_cast<__nv_bfloat16*>(out_bf16), out_f32, M * K);
    return check_cuda(e3, "mxfp4_moe_f32_to_act");
  }

  // Tier 1: Zero-atomic PDL-chained W4A16 decode GEMV
  dim3 g1((N + 15) / 16, S);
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

/* Tier 3: SM120a CUTLASS MXFP8 x MXFP4 grouped GEMM MoE prefill */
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
    uint64_t stream) {
  if (M <= 0) return 0;
  const int32_t S = M * topk;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));

  // Partition caller-supplied meta_i32_buf cleanly (all 16B-aligned slices):
  //   e_off[E], sf_off[E], ps1[3*E], ps2[3*E], act_ids[E],
  //   block_hist[32*E], sorted_e[S], sorted_tok[S], sorted_wts[S], tok_to_sorted[S]
  int32_t* p = meta_i32_buf;
  int32_t* e_off = p; p += E;
  int32_t* sf_off = p; p += E;
  int32_t* ps1 = p; p += 3 * E;
  int32_t* ps2 = p; p += 3 * E;
  int32_t* act_ids = p; p += E;
  int32_t* block_hist = p; p += 32 * E;
  int32_t* sorted_e = p; p += S;
  int32_t* sorted_tok = p; p += S;
  float* sorted_wts = reinterpret_cast<float*>(p); p += S;
  int32_t* tok_to_sorted = p;

  const int chunk_size = (S + vllm::basalt_sm120::kMoeSortBlocks - 1) / vllm::basalt_sm120::kMoeSortBlocks;
  vllm::basalt_sm120::moe_count_hist_sm120_kernel<int32_t>
      <<<vllm::basalt_sm120::kMoeSortBlocks, 256, 0, st>>>(block_hist, topk_ids, S, E, chunk_size);
  vllm::basalt_sm120::moe_count_prefix_meta_sm120_kernel<<<1, 512, 0, st>>>(
      block_hist, e_off, sf_off, ps1, ps2, act_ids, E, N, K);
  vllm::basalt_sm120::moe_count_scatter_sm120_kernel<int32_t>
      <<<vllm::basalt_sm120::kMoeSortBlocks, 256, 0, st>>>(
          sorted_e, sorted_tok, sorted_wts, tok_to_sorted, block_hist,
          topk_ids, topk_weights_f32, S, E, topk, chunk_size);
  int32_t rc = check_cuda(cudaGetLastError(), "moe_count_sort");
  if (rc) return rc;

  const int num_k_blocks = K >> 5;
  const int num_k_tiles = (num_k_blocks + 3) >> 2;
  const int num_n_blocks = N >> 5;
  const int num_n_tiles = (num_n_blocks + 3) >> 2;
  const int y_grid = (S < 65535) ? S : 65535;

  // 1. Fused gather + MXFP8 quant + swizzled scales for A[M, K] -> a_fp8[S, K]
  vllm::basalt_sm120::mxfp8_moe_quant_swizzled_sm120_kernel<int32_t, false, true>
      <<<dim3((num_k_tiles * 4 + 31) >> 5, y_grid), 128, 0, st>>>(
          a_fp8_buf, a_sf_buf, static_cast<const __nv_bfloat16*>(a_bf16),
          sorted_tok, e_off, sf_off, ps1, sorted_e, S, K, num_k_blocks, num_k_tiles, 0.0f, 0.0f);
  rc = check_cuda(cudaGetLastError(), "mxfp8_moe_gather_quant");
  if (rc) return rc;

  // 2. CUTLASS SM120a W1: [S, K] x [E, N, K]^T -> h_bf16[S, N]
  rc = aiko_cutlass_mxfp8_mxfp4_group_mm_sm120(
      h_bf16_buf, a_fp8_buf, w1_fp4, a_sf_buf, w1_sf_swiz,
      ps1, e_off, sf_off, act_ids, E, S, N, K, cutlass_ws_buf, cutlass_ws_bytes, stream);
  if (rc) return set_err(rc, aiko_cutlass_last_error_str());

  // 3. Fused clamped_relu2 + MXFP8 quant + swizzled scales for h_bf16[S, N] -> h_fp8[S, N]
  vllm::basalt_sm120::mxfp8_moe_quant_swizzled_sm120_kernel<int32_t, true, false>
      <<<dim3((num_n_tiles * 4 + 31) >> 5, y_grid), 128, 0, st>>>(
          h_fp8_buf, h_sf_buf, static_cast<const __nv_bfloat16*>(h_bf16_buf),
          sorted_tok, e_off, sf_off, ps2, sorted_e, S, N, num_n_blocks, num_n_tiles,
          clamp_scale, 1.0f / clamp_scale);
  rc = check_cuda(cudaGetLastError(), "clamped_relu2_mxfp8_moe_quant");
  if (rc) return rc;

  // 4. CUTLASS SM120a W2: [S, N] x [E, K, N]^T -> y_bf16[S, K] (aliases h_bf16_buf!)
  rc = aiko_cutlass_mxfp8_mxfp4_group_mm_sm120(
      h_bf16_buf, h_fp8_buf, w2_fp4, h_sf_buf, w2_sf_swiz,
      ps2, e_off, sf_off, act_ids, E, S, K, N, cutlass_ws_buf, cutlass_ws_bytes, stream);
  if (rc) return set_err(rc, aiko_cutlass_last_error_str());

  // 5. Zero-atomic fused weighted gather + RMSNorm!
  if (K == 768) {
    if (norm_weight_or_null != nullptr) {
      vllm::basalt_sm120::moe_weighted_gather_rmsnorm_k768_kernel<true, 768>
          <<<M, 96, 0, st>>>(
              static_cast<__nv_bfloat16*>(out_bf16),
              static_cast<const __nv_bfloat16*>(h_bf16_buf),
              tok_to_sorted, topk_weights_f32,
              static_cast<const __nv_bfloat16*>(norm_weight_or_null), norm_eps, M, topk);
    } else {
      vllm::basalt_sm120::moe_weighted_gather_rmsnorm_k768_kernel<false, 768>
          <<<M, 96, 0, st>>>(
              static_cast<__nv_bfloat16*>(out_bf16),
              static_cast<const __nv_bfloat16*>(h_bf16_buf),
              tok_to_sorted, topk_weights_f32, nullptr, norm_eps, M, topk);
    }
    return check_cuda(cudaGetLastError(), "moe_weighted_gather_rmsnorm_k768");
  }
  return set_err(-20, "cutlass moe prefill currently expects K=768");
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

}  // extern "C"

namespace {
static inline int32_t mqa_force_scalar();
template <bool FP8, bool PAGED, bool SPARSE>
static int32_t launch_mqa_mma_dispatch(
    void* out_bf16, const void* q_bf16,
    const uint8_t* kv_528b, const void* kv_bf16_512,
    const int32_t* tok_seq_ids, const int32_t* dev_pos_arr,
    const int32_t* block_tables, int32_t max_blocks_per_seq,
    const int32_t* topk_indices, int32_t index_topk,
    int32_t M, int32_t H, float sm_scale, cudaStream_t st);
}  // namespace

extern "C" {

AIKO_API int32_t aiko_sparse_mqa_fp8_decode_causal_devpos(
    void* out_bf16, const void* q_bf16, const uint8_t* kv_528b,
    const int32_t* dev_pos, int32_t H, float sm_scale, uint64_t stream) {
  if (H <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  if (!mqa_force_scalar() && H <= 16) {
    return launch_mqa_mma_dispatch<true, false, false>(
        out_bf16, q_bf16, kv_528b, nullptr, nullptr, dev_pos, nullptr, 0, nullptr, 0,
        1, H, sm_scale, st);
  }
  float sm_log2 = sm_scale * 1.4426950408889634f;
  sparse_mqa_fp8_decode_causal_devpos_kernel<<<H, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(q_bf16),
      kv_528b, dev_pos, H, sm_log2);
  return check_cuda(cudaGetLastError(), "sparse_mqa_fp8_decode_causal_devpos");
}

AIKO_API int32_t aiko_add_rms_norm_bf16(
    void* out_norm_bf16, void* out_res_or_null,
    const void* a_bf16, const void* b_bf16, const void* w_bf16,
    int32_t M, int32_t D, float eps, uint64_t stream) {
  if (M <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  add_rms_norm_bf16_kernel<<<M, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_norm_bf16),
      static_cast<__nv_bfloat16*>(out_res_or_null),
      static_cast<const __nv_bfloat16*>(a_bf16),
      static_cast<const __nv_bfloat16*>(b_bf16),
      static_cast<const __nv_bfloat16*>(w_bf16), D, eps);
  return check_cuda(cudaGetLastError(), "add_rms_norm_bf16");
}

AIKO_API int32_t aiko_embed_gather_bf16(
    void* out_bf16, const void* tok_emb_bf16,
    const int32_t* token_ids, int32_t M, int32_t H, uint64_t stream) {
  if (M <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  embed_gather_bf16_kernel<<<M, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_bf16),
      static_cast<const __nv_bfloat16*>(tok_emb_bf16), token_ids, M, H);
  return check_cuda(cudaGetLastError(), "embed_gather_bf16");
}

AIKO_API int32_t aiko_kv_write_bf16(
    void* kv_bf16_512, const void* k_bf16, const void* v_bf16,
    const int32_t* slot_ids, int32_t M, uint64_t stream) {
  if (M <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  kv_write_bf16_kernel<<<M, 64, 0, st>>>(
      static_cast<__nv_bfloat16*>(kv_bf16_512),
      static_cast<const __nv_bfloat16*>(k_bf16),
      static_cast<const __nv_bfloat16*>(v_bf16), slot_ids, M);
  return check_cuda(cudaGetLastError(), "kv_write_bf16");
}

AIKO_API int32_t aiko_mqa_bf16_decode_causal_devpos(
    void* out_bf16, const void* q_bf16, const void* kv_bf16_512,
    const int32_t* dev_pos_arr, int32_t M, int32_t H, float sm_scale, uint64_t stream) {
  if (M <= 0 || H <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  if (!mqa_force_scalar() && H <= 16) {
    return launch_mqa_mma_dispatch<false, false, false>(
        out_bf16, q_bf16, nullptr, kv_bf16_512, nullptr, dev_pos_arr, nullptr, 0, nullptr, 0,
        M, H, sm_scale, st);
  }
  float sm_log2 = sm_scale * 1.4426950408889634f;
  dim3 grid(H, M);
  mqa_bf16_decode_causal_devpos_kernel<<<grid, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_bf16),
      static_cast<const __nv_bfloat16*>(q_bf16),
      static_cast<const __nv_bfloat16*>(kv_bf16_512),
      dev_pos_arr, M, H, sm_log2);
  return check_cuda(cudaGetLastError(), "mqa_bf16_decode_causal_devpos");
}

AIKO_API int32_t aiko_sparse_mqa_fp8_verify_causal_devpos(
    void* out_bf16, const void* q_bf16, const uint8_t* kv_528b,
    const int32_t* dev_pos_arr, int32_t M, int32_t H, float sm_scale, uint64_t stream) {
  if (M <= 0 || H <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  if (!mqa_force_scalar() && H <= 16) {
    return launch_mqa_mma_dispatch<true, false, false>(
        out_bf16, q_bf16, kv_528b, nullptr, nullptr, dev_pos_arr, nullptr, 0, nullptr, 0,
        M, H, sm_scale, st);
  }
  float sm_log2 = sm_scale * 1.4426950408889634f;
  dim3 grid(H, M);
  sparse_mqa_fp8_verify_causal_devpos_kernel<<<grid, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_bf16),
      static_cast<const __nv_bfloat16*>(q_bf16),
      kv_528b, dev_pos_arr, M, H, sm_log2);
  return check_cuda(cudaGetLastError(), "sparse_mqa_fp8_verify_causal_devpos");
}

__global__ void pos_plus_one_kernel(
    int32_t* __restrict__ out_ends,
    const int32_t* __restrict__ pos_i32,
    int32_t num_tokens) {
  int32_t i = static_cast<int32_t>(threadIdx.x);
  if (i < num_tokens) out_ends[i] = pos_i32[i] + 1;
}

AIKO_API int32_t aiko_pos_plus_one(
    int32_t* out_ends, const int32_t* pos_i32, int32_t num_tokens, uint64_t stream) {
  if (num_tokens <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  int32_t threads = (num_tokens < 32) ? 32 : ((num_tokens + 31) & ~31);
  if (threads > 1024) threads = 1024;
  pos_plus_one_kernel<<<1, threads, 0, st>>>(out_ends, pos_i32, num_tokens);
  return check_cuda(cudaGetLastError(), "pos_plus_one");
}

AIKO_API int32_t aiko_sparse_mqa_fp8_verify_sparse_devpos(
    void* out_bf16, const void* q_bf16, const uint8_t* kv_528b,
    const int32_t* dev_pos_arr, const int32_t* topk_indices,
    int32_t num_tokens, int32_t H, int32_t index_topk, float sm_scale, uint64_t stream) {
  if (num_tokens <= 0 || H <= 0 || index_topk <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  return launch_mqa_mma_dispatch<true, false, true>(
      out_bf16, q_bf16, kv_528b, nullptr, nullptr, dev_pos_arr, nullptr, 0,
      topk_indices, index_topk, num_tokens, H, sm_scale, st);
}

AIKO_API int32_t aiko_mqa_bf16_verify_sparse_devpos(
    void* out_bf16, const void* q_bf16, const void* kv_bf16_512,
    const int32_t* dev_pos_arr, const int32_t* topk_indices,
    int32_t num_tokens, int32_t H, int32_t index_topk, float sm_scale, uint64_t stream) {
  if (num_tokens <= 0 || H <= 0 || index_topk <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  return launch_mqa_mma_dispatch<false, false, true>(
      out_bf16, q_bf16, nullptr, kv_bf16_512, nullptr, dev_pos_arr, nullptr, 0,
      topk_indices, index_topk, num_tokens, H, sm_scale, st);
}

AIKO_API int32_t aiko_gdp_conv1d_spec_state_write(
    void* conv_state_slots, const void* mixed_qkv,
    const int32_t* prev_slot_dev, const uint8_t* has_init_dev,
    int32_t M, int32_t DIM, uint64_t stream) {
  if (M <= 0 || DIM <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  gdp_conv1d_spec_state_write_kernel<<<(DIM + 255) / 256, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(conv_state_slots),
      static_cast<const __nv_bfloat16*>(mixed_qkv),
      prev_slot_dev, has_init_dev, M, DIM);
  return check_cuda(cudaGetLastError(), "gdp_conv1d_spec_state_write");
}

AIKO_API int32_t aiko_gdp_spec_decode(
    void* out_bf16, const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const void* decay_bf16, const void* beta_bf16,
    const float* a_log, const float* dt_bias,
    float* ssm_state_f32, const int32_t* state_indices_2d,
    const int32_t* query_start_loc, const int32_t* num_accepted_dev,
    int32_t num_seqs, int32_t H, int32_t HV, int32_t V_dim, int32_t Hh,
    int32_t sidx_s0, int32_t null_block_id, uint64_t stream) {
  if (num_seqs <= 0) return 0;
  const bool packed = (static_cast<const __nv_bfloat16*>(beta_bf16) ==
                       static_cast<const __nv_bfloat16*>(decay_bf16) + H);
  const int64_t decay_s0 = packed ? static_cast<int64_t>(H) * (1 + Hh) : static_cast<int64_t>(H);
  const int64_t beta_s0 = packed ? static_cast<int64_t>(H) * (1 + Hh) : static_cast<int64_t>(H) * Hh;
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
      a_log, dt_bias, ssm_state_f32, state_indices_2d, query_start_loc,
      num_accepted_dev,
      static_cast<int64_t>(HV) * V_dim, static_cast<int64_t>(V_dim),
      static_cast<int64_t>(H) * 128, 128,
      static_cast<int64_t>(Hh) * H * 128, 128, static_cast<int64_t>(H) * 128,
      static_cast<int64_t>(Hh) * HV * V_dim, static_cast<int64_t>(V_dim), static_cast<int64_t>(HV) * V_dim,
      decay_s0, 1,
      beta_s0, static_cast<int64_t>(Hh), 1,
      static_cast<int64_t>(HV) * V_dim * 128, static_cast<int64_t>(V_dim) * 128, 128,
      static_cast<int64_t>(sidx_s0), 1, H, HV, V_dim, Hh, 0.0f, false, static_cast<int64_t>(null_block_id));
  return check_cuda(err, "gdp_spec_decode");
}

AIKO_API int32_t aiko_sample_filter_f32_batched(
    AikoSampleFilterOut* out_structs, float* ws_max, int32_t* ws_idx,
    const float* logits, int32_t M, int32_t V, float inv_temp, float min_p_logit_cutoff,
    uint64_t stream) {
  if (M <= 0 || V <= 0) return 0;
  constexpr int32_t kBlocks = 256;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  sample_filter_pass1_max_kernel<<<dim3(kBlocks, M), 256, 0, st>>>(ws_max, ws_idx, logits, V);
  sample_filter_reduce_reset_kernel<<<dim3(1, M), 256, 0, st>>>(out_structs, ws_max, ws_idx, kBlocks);
  sample_filter_pass2_collect_kernel<<<dim3(kBlocks, M), 256, 0, st>>>(
      out_structs, logits, V, inv_temp, min_p_logit_cutoff);
  return check_cuda(cudaGetLastError(), "sample_filter_f32_batched");
}

AIKO_API int32_t aiko_sample_filter_f32(
    AikoSampleFilterOut* out_struct, float* ws_max, int32_t* ws_idx,
    const float* logits, int32_t V, float inv_temp, float min_p_logit_cutoff,
    uint64_t stream) {
  return aiko_sample_filter_f32_batched(
      out_struct, ws_max, ws_idx, logits, 1, V, inv_temp, min_p_logit_cutoff, stream);
}

AIKO_API int32_t aiko_argmax_f32(
    int32_t* out_idx, const float* logits, int32_t M, int32_t V, uint64_t stream) {
  if (M <= 0 || V <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  argmax_f32_kernel<<<M, 256, 0, st>>>(out_idx, logits, M, V);
  return check_cuda(cudaGetLastError(), "argmax_f32");
}

/* ---- Screened BF16 / INT6 / INT8-g32 / Had1Bit LM Head (100% Lossless) ---- */

}  // extern "C"

namespace {

template <int TILE_M>
static inline void aiko_launch_screen_int6_tile(
    const __nv_bfloat16* x_p, const uint8_t* lo_p, const uint8_t* hi_p,
    const __half* ws_p, const float* wr_p, const float* x_norm_ptr,
    uint32_t* max_lb_ptr, float* ub_p, int grid_x, int M, int V, int H,
    cudaStream_t stream) {
  const size_t smem = static_cast<size_t>(TILE_M) * H * sizeof(__nv_bfloat16);
  const int grid_y = (M + TILE_M - 1) / TILE_M;
  if (TILE_M <= 4 && smem <= 32768) {
    vllm::basalt_lmhead::screen_int6_pass1_tiled_kernel<TILE_M, true>
        <<<dim3(grid_x, grid_y), 256, smem, stream>>>(
            x_p, lo_p, hi_p, ws_p, wr_p, x_norm_ptr, max_lb_ptr, ub_p, M, V, H,
            nullptr, nullptr, 0);
  } else {
    vllm::basalt_lmhead::screen_int6_pass1_tiled_kernel<TILE_M, false>
        <<<dim3(grid_x, grid_y), 256, 0, stream>>>(
            x_p, lo_p, hi_p, ws_p, wr_p, x_norm_ptr, max_lb_ptr, ub_p, M, V, H,
            nullptr, nullptr, 0);
  }
}

static inline void aiko_launch_screen_pass1(
    const __nv_bfloat16* x_p,
    const int8_t* wq_p, const __half* ws32_p, const float* wr32_p, const float* wqn_p,
    const uint8_t* lo_p, const uint8_t* hi_p, const __half* ws64_p, const float* wr6_p,
    int8_t* xq_p, float* xs_p, float* xrn_p,
    float* x_norm_ptr, uint32_t* max_lb_ptr, uint32_t* cand_cnt_ptr, float* ub_p,
    int M, int V, int H, cudaStream_t stream) {
  static int int6_max_m = -1;
  if (int6_max_m < 0) {
    const char* env = std::getenv("AIKO_LMHEAD_INT6_MAX_M");
    int v = env ? std::atoi(env) : 3;
    int6_max_m = std::max(0, std::min(v, 4));
  }
  if (M <= int6_max_m && lo_p != nullptr && hi_p != nullptr && ws64_p != nullptr && wr6_p != nullptr &&
      (H % 64 == 0)) {
    vllm::basalt_lmhead::compute_x_norm_and_init_kernel<<<M, 256, 0, stream>>>(
        x_p, x_norm_ptr, max_lb_ptr, cand_cnt_ptr, M, H);
    const int grid_x = std::min((V + 7) / 8, 564);
    if (M == 1) {
      aiko_launch_screen_int6_tile<1>(x_p, lo_p, hi_p, ws64_p, wr6_p, x_norm_ptr,
                                      max_lb_ptr, ub_p, grid_x, M, V, H, stream);
    } else if (M == 2) {
      aiko_launch_screen_int6_tile<2>(x_p, lo_p, hi_p, ws64_p, wr6_p, x_norm_ptr,
                                      max_lb_ptr, ub_p, grid_x, M, V, H, stream);
    } else if (M == 3) {
      aiko_launch_screen_int6_tile<3>(x_p, lo_p, hi_p, ws64_p, wr6_p, x_norm_ptr,
                                      max_lb_ptr, ub_p, grid_x, M, V, H, stream);
    } else {
      aiko_launch_screen_int6_tile<4>(x_p, lo_p, hi_p, ws64_p, wr6_p, x_norm_ptr,
                                      max_lb_ptr, ub_p, grid_x, M, V, H, stream);
    }
    return;
  }

  const int grid_x = std::min((V + 7) / 8, 512);
  const bool use_dp4a = (M >= 2 && wqn_p != nullptr && xq_p != nullptr &&
                         xs_p != nullptr && xrn_p != nullptr && H <= 4096);
  if (use_dp4a) {
    vllm::basalt_lmhead::quantize_x_g32_and_init_kernel<<<M, 256, 0, stream>>>(
        x_p, xq_p, xs_p, x_norm_ptr, xrn_p, max_lb_ptr, cand_cnt_ptr, M, H);
    const int num_g = H >> 5;
    auto smem_for = [&](int tile_m) -> size_t {
      return static_cast<size_t>(tile_m) * (H + num_g * sizeof(float));
    };
    if (M <= 2) {
      vllm::basalt_lmhead::screen_q8_g32_dp4a_pass1_tiled_kernel<2>
          <<<dim3(grid_x, (M + 1) / 2), 256, smem_for(2), stream>>>(
              xq_p, xs_p, wq_p, ws32_p, wr32_p, wqn_p, x_norm_ptr, xrn_p,
              max_lb_ptr, ub_p, M, V, H, nullptr, nullptr, 0);
    } else if (M <= 4) {
      vllm::basalt_lmhead::screen_q8_g32_dp4a_pass1_tiled_kernel<4>
          <<<dim3(grid_x, (M + 3) / 4), 256, smem_for(4), stream>>>(
              xq_p, xs_p, wq_p, ws32_p, wr32_p, wqn_p, x_norm_ptr, xrn_p,
              max_lb_ptr, ub_p, M, V, H, nullptr, nullptr, 0);
    } else if (M <= 6) {
      vllm::basalt_lmhead::screen_q8_g32_dp4a_pass1_tiled_kernel<6>
          <<<dim3(grid_x, (M + 5) / 6), 256, smem_for(6), stream>>>(
              xq_p, xs_p, wq_p, ws32_p, wr32_p, wqn_p, x_norm_ptr, xrn_p,
              max_lb_ptr, ub_p, M, V, H, nullptr, nullptr, 0);
    } else if (M <= 8) {
      vllm::basalt_lmhead::screen_q8_g32_dp4a_pass1_tiled_kernel<8>
          <<<dim3(grid_x, (M + 7) / 8), 256, smem_for(8), stream>>>(
              xq_p, xs_p, wq_p, ws32_p, wr32_p, wqn_p, x_norm_ptr, xrn_p,
              max_lb_ptr, ub_p, M, V, H, nullptr, nullptr, 0);
    } else {
      vllm::basalt_lmhead::screen_q8_g32_dp4a_pass1_tiled_kernel<8>
          <<<dim3(grid_x, (M + 7) / 8), 256, smem_for(8), stream>>>(
              xq_p, xs_p, wq_p, ws32_p, wr32_p, wqn_p, x_norm_ptr, xrn_p,
              max_lb_ptr, ub_p, M, V, H, nullptr, nullptr, 0);
    }
    return;
  }

  vllm::basalt_lmhead::compute_x_norm_and_init_kernel<<<M, 256, 0, stream>>>(
      x_p, x_norm_ptr, max_lb_ptr, cand_cnt_ptr, M, H);
  if (M == 1 || H > 4096) {
    vllm::basalt_lmhead::screen_q8_g32_pass1_kernel<<<dim3(grid_x, M), 256, 0, stream>>>(
        x_p, wq_p, ws32_p, wr32_p, x_norm_ptr, max_lb_ptr, ub_p, M, V, H,
        nullptr, nullptr, 0);
  } else if (M <= 2) {
    size_t smem = static_cast<size_t>(2) * H * sizeof(__nv_bfloat16);
    vllm::basalt_lmhead::screen_q8_g32_pass1_tiled_kernel<2>
        <<<dim3(grid_x, (M + 1) / 2), 256, smem, stream>>>(
            x_p, wq_p, ws32_p, wr32_p, x_norm_ptr, max_lb_ptr, ub_p, M, V, H,
            nullptr, nullptr, 0);
  } else if (M <= 4 || H > 2048) {
    size_t smem = static_cast<size_t>(4) * H * sizeof(__nv_bfloat16);
    vllm::basalt_lmhead::screen_q8_g32_pass1_tiled_kernel<4>
        <<<dim3(grid_x, (M + 3) / 4), 256, smem, stream>>>(
            x_p, wq_p, ws32_p, wr32_p, x_norm_ptr, max_lb_ptr, ub_p, M, V, H,
            nullptr, nullptr, 0);
  } else {
    size_t smem = static_cast<size_t>(8) * H * sizeof(__nv_bfloat16);
    vllm::basalt_lmhead::screen_q8_g32_pass1_tiled_kernel<8>
        <<<dim3(grid_x, (M + 7) / 8), 256, smem, stream>>>(
            x_p, wq_p, ws32_p, wr32_p, x_norm_ptr, max_lb_ptr, ub_p, M, V, H,
            nullptr, nullptr, 0);
  }
}

template <int TILE_M, int NUM_P, bool CACHE_L2>
static inline void aiko_launch_had1bit_popc_np(
    const __nv_bfloat16* x_p, const int32_t* w1_p, const __half* wa_p,
    uint32_t* max_z_ptr, float* ub_p, int grid_x, int M, int V,
    cudaStream_t stream) {
  dim3 grid(grid_x, (M + TILE_M - 1) / TILE_M);
  vllm::basalt_lmhead::had1bit_draft_screen_popc_kernel<TILE_M, NUM_P, CACHE_L2>
      <<<grid, 256, 0, stream>>>(x_p, w1_p, wa_p, max_z_ptr, ub_p, M, V);
}

template <int TILE_M, bool CACHE_L2>
static inline int32_t aiko_launch_had1bit_popc(
    const __nv_bfloat16* x_p, const int32_t* w1_p, const __half* wa_p,
    uint32_t* max_z_ptr, float* ub_p, int grid_x, int M, int V, int num_p,
    cudaStream_t stream) {
  if (num_p == 2) {
    aiko_launch_had1bit_popc_np<TILE_M, 2, CACHE_L2>(
        x_p, w1_p, wa_p, max_z_ptr, ub_p, grid_x, M, V, stream);
  } else if (num_p == 3) {
    aiko_launch_had1bit_popc_np<TILE_M, 3, CACHE_L2>(
        x_p, w1_p, wa_p, max_z_ptr, ub_p, grid_x, M, V, stream);
  } else if (num_p == 4) {
    aiko_launch_had1bit_popc_np<TILE_M, 4, CACHE_L2>(
        x_p, w1_p, wa_p, max_z_ptr, ub_p, grid_x, M, V, stream);
  } else {
    return set_err(1, "had1bit_sparse_draft: unsupported H (need 2048/3072/4096)");
  }
  return 0;
}

__global__ void mtp_advance_draft_slot_kernel(
    int32_t* __restrict__ mtp_ids_i32,
    int32_t* __restrict__ mtp_pos_i32,
    int32_t* __restrict__ verify_ids_i32,
    int64_t* __restrict__ draft_pos_i64,
    int64_t* __restrict__ draft_step_i64,
    const int64_t* __restrict__ out_draft_tok_i64,
    int32_t step_idx) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const int32_t tok = static_cast<int32_t>(out_draft_tok_i64[0]);
    verify_ids_i32[step_idx + 1] = tok;
    mtp_ids_i32[0] = tok;
    mtp_pos_i32[0] += 1;
    draft_pos_i64[0] += 1;
    draft_step_i64[0] = static_cast<int64_t>(step_idx + 1);
  }
}

__global__ void split_qkv_bf16_vec8_kernel(
    uint4* __restrict__ q_out, uint4* __restrict__ k_out, uint4* __restrict__ v_out,
    const uint4* __restrict__ qkv_in, int32_t nq8, int32_t nk8, int32_t nv8) {
  const int32_t m = blockIdx.y;
  const int32_t col8 = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t tot8 = nq8 + nk8 + nv8;
  if (col8 >= tot8) return;
  const uint4 val = qkv_in[static_cast<int64_t>(m) * tot8 + col8];
  if (col8 < nq8) {
    q_out[static_cast<int64_t>(m) * nq8 + col8] = val;
  } else if (col8 < nq8 + nk8) {
    k_out[static_cast<int64_t>(m) * nk8 + (col8 - nq8)] = val;
  } else {
    v_out[static_cast<int64_t>(m) * nv8 + (col8 - nq8 - nk8)] = val;
  }
}

__global__ void split_qkv_bf16_scalar_kernel(
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out, const __nv_bfloat16* __restrict__ qkv_in,
    int32_t nq, int32_t nk, int32_t nv) {
  const int32_t m = blockIdx.y;
  const int32_t col = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t tot = nq + nk + nv;
  if (col >= tot) return;
  const __nv_bfloat16 val = qkv_in[static_cast<int64_t>(m) * tot + col];
  if (col < nq) {
    q_out[static_cast<int64_t>(m) * nq + col] = val;
  } else if (col < nq + nk) {
    k_out[static_cast<int64_t>(m) * nk + (col - nq)] = val;
  } else {
    v_out[static_cast<int64_t>(m) * nv + (col - nq - nk)] = val;
  }
}

template <int TILE_M, bool USE_SMEM_X>
__global__ void __launch_bounds__(128)
    bf16_c12_triple_gemv_sm120_kernel(
        void* __restrict__ out0, void* __restrict__ out1, void* __restrict__ out2,
        const __nv_bfloat16* __restrict__ x,
        const uint8_t* __restrict__ w0_c12, const uint8_t* __restrict__ w1_c12,
        const uint8_t* __restrict__ w2_c12,
        int64_t x_s0, int64_t out0_s0, int64_t out1_s0, int64_t out2_s0,
        int M, int N0, int N1, int N2, int K,
        int blocks0, int blocks1,
        bool out0_fp32, bool out1_fp32, bool out2_fp32) {
  const int bid = static_cast<int>(blockIdx.x);
  const int m0 = static_cast<int>(blockIdx.y) * TILE_M;
  if (bid < blocks0) {
    vllm::basalt_sm120::bf16_c12_gemv_body<TILE_M, USE_SMEM_X, false>(
        out0, x, w0_c12, x_s0, out0_s0, M, N0, K, bid, m0, out0_fp32);
  } else if (bid < blocks0 + blocks1) {
    vllm::basalt_sm120::bf16_c12_gemv_body<TILE_M, USE_SMEM_X, false>(
        out1, x, w1_c12, x_s0, out1_s0, M, N1, K, bid - blocks0, m0, out1_fp32);
  } else {
    vllm::basalt_sm120::bf16_c12_gemv_body<TILE_M, USE_SMEM_X, false>(
        out2, x, w2_c12, x_s0, out2_s0, M, N2, K, bid - blocks0 - blocks1, m0, out2_fp32);
  }
}

__global__ void __launch_bounds__(128)
    gdp_conv1d_spec_qkv_prep_and_write_kernel(
        __nv_bfloat16* __restrict__ q_norm,
        __nv_bfloat16* __restrict__ k_exp,
        __nv_bfloat16* __restrict__ v_exp,
        __nv_bfloat16* __restrict__ conv_state_slots,
        const __nv_bfloat16* __restrict__ mixed_qkv,
        const __nv_bfloat16* __restrict__ conv_w,
        const int32_t* __restrict__ query_start_loc,
        const int32_t* __restrict__ prev_slot_dev,
        const int32_t* __restrict__ dst_slots_2d,
        const uint8_t* __restrict__ has_init_dev,
        int num_seqs, int sidx_s0, int H, int V_dim, int Hh, int null_block_id) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int total_k_groups = H * Hh;
  const int total_groups = H + 2 * total_k_groups;
  const int g = blockIdx.y * 4 + warp;
  const int seq = blockIdx.x;

  vllm::pdl::pdl_wait();

  if (g >= total_groups || seq >= num_seqs) {
    vllm::pdl::pdl_launch_dependents();
    return;
  }

  const int bos = query_start_loc[seq];
  const int eos = query_start_loc[seq + 1];
  const int seq_len = eos - bos;
  if (seq_len <= 0) {
    vllm::pdl::pdl_launch_dependents();
    return;
  }

  const int q_dim = H * 128;
  const int k_dim = total_k_groups * 128;
  const int v_dim = total_k_groups * V_dim;
  const int qkv_dim = q_dim + k_dim + v_dim;

  const bool is_q = (g < H);
  const bool is_k = (!is_q && g < H + total_k_groups);
  const int n_elems = (is_q || is_k) ? 4 : 2;
  int h, hh, col_base;
  if (is_q) {
    h = g;
    hh = 0;
    col_base = h * 128;
  } else if (is_k) {
    const int idx = g - H;
    h = idx / Hh;
    hh = idx - h * Hh;
    col_base = q_dim + idx * 128;
  } else {
    const int idx = g - H - total_k_groups;
    h = idx / Hh;
    hh = idx - h * Hh;
    col_base = q_dim + k_dim + idx * 64;
  }
  const int c0 = col_base + lane * n_elems;

  float w0[4], w1[4], w2[4], w3[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j < n_elems) {
      const __nv_bfloat16* cw = conv_w + static_cast<int64_t>(c0 + j) * 4;
      w0[j] = __bfloat162float(cw[0]);
      w1[j] = __bfloat162float(cw[1]);
      w2[j] = __bfloat162float(cw[2]);
      w3[j] = __bfloat162float(cw[3]);
    } else {
      w0[j] = w1[j] = w2[j] = w3[j] = 0.0f;
    }
  }

  const int prev_slot = prev_slot_dev[seq];
  const bool has_is = (has_init_dev[seq] != 0) && (prev_slot != null_block_id);
  const __nv_bfloat16 zero_bf = __float2bfloat16_rn(0.0f);

  // Load initial 3 taps into registers BEFORE any writes so dst_slot == prev_slot is race-free.
  __nv_bfloat16 r_m3[4], r_m2[4], r_m1[4];
  float x_m3[4], x_m2[4], x_m1[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j < n_elems && has_is) {
      const __nv_bfloat16* cs =
          conv_state_slots + (static_cast<int64_t>(prev_slot) * qkv_dim + (c0 + j)) * 3;
      r_m3[j] = cs[0];
      r_m2[j] = cs[1];
      r_m1[j] = cs[2];
    } else {
      r_m3[j] = r_m2[j] = r_m1[j] = zero_bf;
    }
    x_m3[j] = __bfloat162float(r_m3[j]);
    x_m2[j] = __bfloat162float(r_m2[j]);
    x_m1[j] = __bfloat162float(r_m1[j]);
  }

  for (int t = 0; t < seq_len; ++t) {
    const int tok = bos + t;
    const __nv_bfloat16* x_row =
        mixed_qkv + static_cast<int64_t>(tok) * qkv_dim + c0;
    __nv_bfloat16 raw_cur[4];
    float x_cur[4];
    float y_val[4];
    if (is_q || is_k) {
      const uint2 raw_u2 = *reinterpret_cast<const uint2*>(x_row);
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw_u2);
      raw_cur[0] = b2[0].x;
      raw_cur[1] = b2[0].y;
      raw_cur[2] = b2[1].x;
      raw_cur[3] = b2[1].y;
      float2 f0 = __bfloat1622float2(b2[0]);
      float2 f1 = __bfloat1622float2(b2[1]);
      x_cur[0] = f0.x;
      x_cur[1] = f0.y;
      x_cur[2] = f1.x;
      x_cur[3] = f1.y;
      float sq_sum = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float acc = fmaf(w3[j], x_cur[j],
                         fmaf(w2[j], x_m1[j],
                              fmaf(w1[j], x_m2[j], w0[j] * x_m3[j])));
        float s = acc / (1.0f + expf(-acc));
        float v = __bfloat162float(__float2bfloat16(s));
        y_val[j] = v;
        sq_sum = fmaf(v, v, sq_sum);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sq_sum += __shfl_xor_sync(0xffffffffu, sq_sum, off);
      }
      const float rstd = rsqrtf(sq_sum + 1e-6f);
      __nv_bfloat162 out_b2[2];
      out_b2[0] = __floats2bfloat162_rn(y_val[0] * rstd, y_val[1] * rstd);
      out_b2[1] = __floats2bfloat162_rn(y_val[2] * rstd, y_val[3] * rstd);
      const uint2 out_u2 = *reinterpret_cast<const uint2*>(out_b2);
      if (is_q) {
        const int64_t o_off =
            (static_cast<int64_t>(tok) * H + h) * 128 + lane * 4;
        *reinterpret_cast<uint2*>(q_norm + o_off) = out_u2;
      } else {
        const int64_t o_off =
            (static_cast<int64_t>(tok * Hh + hh) * H + h) * 128 + lane * 4;
        *reinterpret_cast<uint2*>(k_exp + o_off) = out_u2;
      }
    } else {
      const __nv_bfloat162 raw_b2 = *reinterpret_cast<const __nv_bfloat162*>(x_row);
      raw_cur[0] = raw_b2.x;
      raw_cur[1] = raw_b2.y;
      raw_cur[2] = zero_bf;
      raw_cur[3] = zero_bf;
      float2 f0 = __bfloat1622float2(raw_b2);
      x_cur[0] = f0.x;
      x_cur[1] = f0.y;
      x_cur[2] = 0.0f;
      x_cur[3] = 0.0f;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        float acc = fmaf(w3[j], x_cur[j],
                         fmaf(w2[j], x_m1[j],
                              fmaf(w1[j], x_m2[j], w0[j] * x_m3[j])));
        y_val[j] = acc / (1.0f + expf(-acc));
      }
      const __nv_bfloat162 out_b2 = __floats2bfloat162_rn(y_val[0], y_val[1]);
      const int64_t o_off =
          (static_cast<int64_t>(tok * Hh + hh) * H + h) * 64 + lane * 2;
      *reinterpret_cast<__nv_bfloat162*>(v_exp + o_off) = out_b2;
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      r_m3[j] = r_m2[j];
      r_m2[j] = r_m1[j];
      r_m1[j] = raw_cur[j];
      x_m3[j] = x_m2[j];
      x_m2[j] = x_m1[j];
      x_m1[j] = x_cur[j];
    }

    const int dst_slot = dst_slots_2d[seq * sidx_s0 + t];
    if (dst_slot != null_block_id) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (j < n_elems) {
          __nv_bfloat16* dst =
              conv_state_slots + (static_cast<int64_t>(dst_slot) * qkv_dim + (c0 + j)) * 3;
          dst[0] = r_m3[j];
          dst[1] = r_m2[j];
          dst[2] = r_m1[j];
        }
      }
    }
  }

  vllm::pdl::pdl_launch_dependents();
}

__global__ void full_logits_init_any_m_kernel(
    uint32_t* __restrict__ max_u32, uint32_t* __restrict__ cand_cnt, int32_t M) {
  const int32_t m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m < M) {
    max_u32[m] = vllm::basalt_lmhead::float_to_ordered_u32(-FLT_MAX);
    cand_cnt[m] = 0u;
  }
}

__global__ void __launch_bounds__(256)
full_logits_row_max_kernel(
    const float* __restrict__ logits, uint32_t* __restrict__ max_u32,
    int32_t M, int32_t V) {
  const int32_t m = blockIdx.y;
  if (m >= M) return;
  const float* row = logits + static_cast<int64_t>(m) * V;
  const int32_t tid = threadIdx.x;
  const int32_t idx = blockIdx.x * blockDim.x + tid;
  const int32_t stride = gridDim.x * blockDim.x;
  float mx = -FLT_MAX;
  for (int32_t v = idx; v < V; v += stride) {
    float z = row[v];
    if (z > mx) mx = z;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  }
  __shared__ float s_mx[8];
  if ((tid & 31) == 0) s_mx[tid >> 5] = mx;
  __syncthreads();
  if (tid == 0) {
    float best = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < 8; ++w) best = fmaxf(best, s_mx[w]);
    atomicMax(&max_u32[m], vllm::basalt_lmhead::float_to_ordered_u32(best));
  }
}

__global__ void __launch_bounds__(256)
full_logits_filter_minp_kernel(
    const float* __restrict__ logits,
    const uint32_t* __restrict__ max_u32,
    const int32_t* __restrict__ expanded_idx_map,
    const float* __restrict__ temperature,
    const float* __restrict__ min_p,
    const int32_t* __restrict__ draft_sampled,
    uint32_t* __restrict__ cand_count,
    int32_t* __restrict__ cand_ids,
    float* __restrict__ cand_logits,
    int32_t M, int32_t V) {
  const int32_t m = blockIdx.y;
  if (m >= M) return;
  const int32_t req_idx = expanded_idx_map[m];
  const float T = temperature[req_idx];
  const float mp = min_p[req_idx];
  const float thr =
      vllm::basalt_lmhead::ordered_u32_to_float(max_u32[m]) + T * logf(mp) - 1e-4f;
  const float* row = logits + static_cast<int64_t>(m) * V;
  int32_t* out_ids = cand_ids + static_cast<int64_t>(m) * vllm::basalt_lmhead::kMaxCandPerRow;
  float* out_l = cand_logits + static_cast<int64_t>(m) * vllm::basalt_lmhead::kMaxCandPerRow;
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t stride = gridDim.x * blockDim.x;
  for (int32_t v = idx; v < V; v += stride) {
    float z = row[v];
    if (z >= thr) {
      uint32_t pos = atomicAdd(&cand_count[m], 1u);
      if (pos < vllm::basalt_lmhead::kMaxCandPerRow) {
        out_ids[pos] = v;
        out_l[pos] = z;
      }
    }
  }
  if (idx == 0 && draft_sampled != nullptr && (m + 1) < M) {
    const int32_t d = draft_sampled[m + 1];
    if (d >= 0 && d < V && row[d] < thr) {
      uint32_t pos = atomicAdd(&cand_count[m], 1u);
      if (pos < vllm::basalt_lmhead::kMaxCandPerRow) {
        out_ids[pos] = d;
        out_l[pos] = row[d];
      }
    }
  }
}

__global__ void __launch_bounds__(256)
full_logits_argmax_pass1_kernel(
    const float* __restrict__ logits,
    float* __restrict__ ws_val, int32_t* __restrict__ ws_idx,
    int32_t M, int32_t V, int32_t n_blocks) {
  const int32_t m = blockIdx.y;
  if (m >= M) return;
  const float* row = logits + static_cast<int64_t>(m) * V;
  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t stride = n_blocks * 256;
  float bv = -FLT_MAX;
  int32_t bi = -1;
  for (int32_t v = blockIdx.x * 256 + tid; v < V; v += stride) {
    float z = row[v];
    if (bi < 0 || z > bv || (z == bv && v < bi)) {
      bv = z;
      bi = v;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bv, off);
    int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
    if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
      bv = ov;
      bi = oi;
    }
  }
  __shared__ float s_v[8];
  __shared__ int32_t s_i[8];
  if (lane == 0) {
    s_v[warp] = bv;
    s_i[warp] = bi;
  }
  __syncthreads();
  if (tid == 0) {
    float fv = -FLT_MAX;
    int32_t fi = -1;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (s_i[w] >= 0 && (fi < 0 || s_v[w] > fv || (s_v[w] == fv && s_i[w] < fi))) {
        fv = s_v[w];
        fi = s_i[w];
      }
    }
    const int64_t dst = static_cast<int64_t>(m) * n_blocks + blockIdx.x;
    ws_val[dst] = fv;
    ws_idx[dst] = fi;
  }
}

__global__ void __launch_bounds__(256)
full_logits_argmax_pass2_kernel(
    const float* __restrict__ ws_val, const int32_t* __restrict__ ws_idx,
    int64_t* __restrict__ out_ids, float* __restrict__ out_vals,
    int32_t M, int32_t n_blocks) {
  const int32_t m = blockIdx.x;
  if (m >= M) return;
  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int64_t base = static_cast<int64_t>(m) * n_blocks;
  float bv = -FLT_MAX;
  int32_t bi = -1;
  for (int32_t k = tid; k < n_blocks; k += 256) {
    float z = ws_val[base + k];
    int32_t vi = ws_idx[base + k];
    if (vi >= 0 && (bi < 0 || z > bv || (z == bv && vi < bi))) {
      bv = z;
      bi = vi;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bv, off);
    int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
    if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
      bv = ov;
      bi = oi;
    }
  }
  __shared__ float s_v[8];
  __shared__ int32_t s_i[8];
  if (lane == 0) {
    s_v[warp] = bv;
    s_i[warp] = bi;
  }
  __syncthreads();
  if (tid == 0) {
    float fv = -FLT_MAX;
    int32_t fi = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (s_i[w] >= 0 && (w == 0 || s_v[w] > fv || (s_v[w] == fv && s_i[w] < fi))) {
        fv = s_v[w];
        fi = s_i[w];
      }
    }
    out_ids[m] = static_cast<int64_t>(fi);
    out_vals[m] = fv;
  }
}

}  // namespace

extern "C" {

AIKO_API int32_t aiko_lm_head_prepare_screen_g32(
    const void* w_bf16, void* w_q8, void* w_scale_g32,
    void* w_res_norm, void* w_q8_norm, int32_t V, int32_t H, uint64_t stream) {
  if (V <= 0 || H <= 0 || (H % 32) != 0) {
    return set_err(1, "aiko_lm_head_prepare_screen_g32: invalid V/H");
  }
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  dim3 grid((V + 7) / 8);
  vllm::basalt_lmhead::bf16_lm_head_prepare_screen_g32_kernel<<<grid, 256, 0, st>>>(
      static_cast<const __nv_bfloat16*>(w_bf16),
      static_cast<int8_t*>(w_q8),
      static_cast<__half*>(w_scale_g32),
      static_cast<float*>(w_res_norm),
      static_cast<float*>(w_q8_norm), V, H);
  return check_cuda(cudaGetLastError(), "lm_head_prepare_screen_g32");
}

AIKO_API int32_t aiko_lm_head_prepare_screen_int6(
    const void* w_bf16, void* w_q6_lo, void* w_q6_hi,
    void* w_scale_g64, void* w_res_norm_int6, int32_t V, int32_t H, uint64_t stream) {
  if (V <= 0 || H <= 0 || (H % 64) != 0) {
    return set_err(1, "aiko_lm_head_prepare_screen_int6: invalid V/H");
  }
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  dim3 grid((V + 7) / 8);
  vllm::basalt_lmhead::bf16_lm_head_prepare_screen_int6_kernel<<<grid, 256, 0, st>>>(
      static_cast<const __nv_bfloat16*>(w_bf16),
      static_cast<uint8_t*>(w_q6_lo),
      static_cast<uint8_t*>(w_q6_hi),
      static_cast<__half*>(w_scale_g64),
      static_cast<float*>(w_res_norm_int6), V, H);
  return check_cuda(cudaGetLastError(), "lm_head_prepare_screen_int6");
}

AIKO_API int32_t aiko_lm_head_prepare_had1bit(
    const void* w_bf16, void* w_1bit, void* w_alpha,
    int32_t V, int32_t H, uint64_t stream) {
  if (V <= 0 || H <= 0 || (H % 1024) != 0) {
    return set_err(1, "aiko_lm_head_prepare_had1bit: invalid V/H");
  }
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  dim3 grid((V + 7) / 8);
  vllm::basalt_lmhead::bf16_lm_head_prepare_had1bit_kernel<<<grid, 256, 0, st>>>(
      static_cast<const __nv_bfloat16*>(w_bf16),
      static_cast<int32_t*>(w_1bit),
      static_cast<__half*>(w_alpha), V, H);
  return check_cuda(cudaGetLastError(), "lm_head_prepare_had1bit");
}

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
    int32_t cache_l2, float greedy_delta, float minp_pad, uint64_t stream) {
  if (M <= 0) return 0;
  if (H != 2048 && H != 3072 && H != 4096) {
    return set_err(1, "aiko_had1bit_sparse_draft: unsupported H (need 2048/3072/4096)");
  }
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  uint32_t* max_z_ptr = static_cast<uint32_t*>(ws_meta_u32) + M;
  uint32_t* cand_cnt_ptr = static_cast<uint32_t*>(ws_meta_u32) + 2 * M;
  vllm::basalt_lmhead::init_max_and_cnt_kernel<<<1, 32, 0, st>>>(max_z_ptr, cand_cnt_ptr, M);

  const int num_p = H >> 10;
  const int grid_x = std::min((V + 7) / 8, 752);
  const __nv_bfloat16* x_p = static_cast<const __nv_bfloat16*>(x_bf16);
  const int32_t* w1_p = static_cast<const int32_t*>(w_1bit);
  const __half* wa_p = static_cast<const __half*>(w_alpha);
  float* ub_p = static_cast<float*>(ws_ub_f32);

  int32_t rc = 0;
  if (M == 1) {
    rc = cache_l2 ? aiko_launch_had1bit_popc<1, true>(x_p, w1_p, wa_p, max_z_ptr, ub_p, grid_x, M, V, num_p, st)
                  : aiko_launch_had1bit_popc<1, false>(x_p, w1_p, wa_p, max_z_ptr, ub_p, grid_x, M, V, num_p, st);
  } else if (M <= 2) {
    rc = cache_l2 ? aiko_launch_had1bit_popc<2, true>(x_p, w1_p, wa_p, max_z_ptr, ub_p, grid_x, M, V, num_p, st)
                  : aiko_launch_had1bit_popc<2, false>(x_p, w1_p, wa_p, max_z_ptr, ub_p, grid_x, M, V, num_p, st);
  } else {
    rc = cache_l2 ? aiko_launch_had1bit_popc<4, true>(x_p, w1_p, wa_p, max_z_ptr, ub_p, grid_x, M, V, num_p, st)
                  : aiko_launch_had1bit_popc<4, false>(x_p, w1_p, wa_p, max_z_ptr, ub_p, grid_x, M, V, num_p, st);
  }
  if (rc != 0) return rc;

  const int filter_grid = std::min((V + 255) / 256, 256);
  vllm::basalt_lmhead::had1bit_draft_filter_kernel<<<dim3(filter_grid, M), 256, 0, st>>>(
      ub_p, max_z_ptr,
      static_cast<const int64_t*>(idx_mapping_i64),
      static_cast<const uint8_t*>(allow_sparse_u8),
      static_cast<const float*>(temperature_f32),
      static_cast<const float*>(min_p_f32),
      cand_cnt_ptr, static_cast<int32_t*>(ws_cand_ids_i32),
      M, V, greedy_delta, minp_pad);

  const int refine_grid = std::min(64, std::max(1, V / 2));
  vllm::basalt_lmhead::refine_exact_bf16_minp_kernel<<<dim3(refine_grid, M), 256, 0, st>>>(
      x_p, static_cast<const __nv_bfloat16*>(w_bf16),
      cand_cnt_ptr, static_cast<const int32_t*>(ws_cand_ids_i32),
      static_cast<float*>(ws_cand_logits_f32), ub_p, M, V, H);

  vllm::basalt_lmhead::sparse_draft_finalize_kernel<<<M, 256, 0, st>>>(
      cand_cnt_ptr, static_cast<const int32_t*>(ws_cand_ids_i32),
      static_cast<const float*>(ws_cand_logits_f32), ub_p,
      static_cast<const int64_t*>(idx_mapping_i64),
      static_cast<const uint8_t*>(allow_sparse_u8),
      static_cast<const float*>(temperature_f32),
      static_cast<const float*>(min_p_f32),
      static_cast<const int64_t*>(seeds_i64),
      static_cast<const int64_t*>(pos_i64),
      static_cast<const int64_t*>(draft_step_i64),
      static_cast<int32_t*>(draft_cand_cnt_i32),
      static_cast<int32_t*>(draft_cand_ids_i32),
      static_cast<float*>(draft_cand_probs_f32),
      static_cast<int64_t*>(out_draft_tokens_i64),
      M, V, num_spec, nullptr);
  return check_cuda(cudaGetLastError(), "had1bit_sparse_draft");
}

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
    int32_t M, int32_t num_reqs, int32_t V, int32_t H, uint64_t stream) {
  if (M <= 0 || num_reqs <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  float* x_norm_ptr = static_cast<float*>(ws_meta_u32);
  uint32_t* max_lb_ptr = static_cast<uint32_t*>(ws_meta_u32) + M;
  uint32_t* cand_cnt_ptr = static_cast<uint32_t*>(ws_meta_u32) + 2 * M;
  const __nv_bfloat16* x_p = static_cast<const __nv_bfloat16*>(x_bf16);
  float* ub_p = static_cast<float*>(ws_ub_f32);

  if (M > 8) {
    // 100% lossless cuBLASLt BF16 -> FP32 LM head fast path for M > 8
    // (1.61 GB read once vs ceil(M/8) DP4A scans of 805 MB INT8 LM head!).
    int32_t rc = aiko_gemm_bf16_ws(
        ub_p, x_bf16, w_bf16, M, V, H, 1,
        ws_cand_ids_i32, 8ULL * 1024 * 1024, stream);
    if (rc != 0) return rc;
    full_logits_init_any_m_kernel<<<(M + 63) / 64, 64, 0, st>>>(max_lb_ptr, cand_cnt_ptr, M);
    const int grid_x = std::min((V + 255) / 256, 256);
    full_logits_row_max_kernel<<<dim3(grid_x, M), 256, 0, st>>>(ub_p, max_lb_ptr, M, V);
    full_logits_filter_minp_kernel<<<dim3(grid_x, M), 256, 0, st>>>(
        ub_p, max_lb_ptr,
        static_cast<const int32_t*>(expanded_idx_mapping_i32),
        static_cast<const float*>(temperature_f32),
        static_cast<const float*>(min_p_f32),
        static_cast<const int32_t*>(draft_sampled_i32),
        cand_cnt_ptr,
        static_cast<int32_t*>(ws_cand_ids_i32),
        static_cast<float*>(ws_cand_logits_f32),
        M, V);
  } else {
    aiko_launch_screen_pass1(
        x_p,
        static_cast<const int8_t*>(w_q8),
        static_cast<const __half*>(w_scale_g32),
        static_cast<const float*>(w_res_norm_g32),
        static_cast<const float*>(w_q8_norm_g32),
        static_cast<const uint8_t*>(w_q6_lo),
        static_cast<const uint8_t*>(w_q6_hi),
        static_cast<const __half*>(w_scale_g64),
        static_cast<const float*>(w_res_norm_int6),
        static_cast<int8_t*>(ws_xq8_i8),
        static_cast<float*>(ws_xs_f32),
        static_cast<float*>(ws_xrn_f32),
        x_norm_ptr, max_lb_ptr, cand_cnt_ptr, ub_p, M, V, H, st);

    const int filter_grid = std::min((V + 255) / 256, 256);
    vllm::basalt_lmhead::filter_minp_candidates_kernel<<<dim3(filter_grid, M), 256, 0, st>>>(
        ub_p, max_lb_ptr,
        static_cast<const int32_t*>(expanded_idx_mapping_i32),
        static_cast<const float*>(temperature_f32),
        static_cast<const float*>(min_p_f32),
        draft_sampled_i32, 1, cand_cnt_ptr,
        static_cast<int32_t*>(ws_cand_ids_i32), M, V);

    const int refine_ctas = std::min(256, std::max(1, V / 2));
    vllm::basalt_lmhead::refine_exact_bf16_minp_kernel<<<dim3(refine_ctas, M), 256, 0, st>>>(
        x_p, static_cast<const __nv_bfloat16*>(w_bf16),
        cand_cnt_ptr, static_cast<const int32_t*>(ws_cand_ids_i32),
        static_cast<float*>(ws_cand_logits_f32), ub_p, M, V, H);
  }

  vllm::basalt_lmhead::sparse_minp_rejection_sample_kernel<<<num_reqs, 256, 0, st>>>(
      cand_cnt_ptr, static_cast<const int32_t*>(ws_cand_ids_i32),
      static_cast<const float*>(ws_cand_logits_f32), ub_p,
      draft_sampled_i32, 1,
      static_cast<const int32_t*>(cu_num_logits_i32),
      static_cast<const int32_t*>(idx_mapping_i32),
      static_cast<const int32_t*>(prefill_len_i32),
      static_cast<const float*>(temperature_f32),
      static_cast<const float*>(min_p_f32),
      static_cast<const int64_t*>(seeds_i64),
      static_cast<const int64_t*>(pos_i64),
      static_cast<const int32_t*>(draft_cand_cnt_i32),
      static_cast<const int32_t*>(draft_cand_ids_i32),
      static_cast<const float*>(draft_cand_probs_f32),
      static_cast<float*>(ws_q_dense_f32),
      use_block_verif ? 1 : 0,
      static_cast<int64_t*>(out_sampled_i64),
      static_cast<int32_t*>(out_num_sampled_i32),
      num_reqs, V, num_spec_steps);
  return check_cuda(cudaGetLastError(), "screened_lm_head_minp_verify");
}

AIKO_API int32_t aiko_screened_lm_head_argmax(
    const void* x_bf16, const void* w_bf16,
    const void* w_q8, const void* w_scale_g32, const void* w_res_norm_g32, const void* w_q8_norm_g32,
    const void* w_q6_lo, const void* w_q6_hi, const void* w_scale_g64, const void* w_res_norm_int6,
    void* ws_ub_f32, void* ws_meta_u32, void* ws_cand_ids_i32,
    void* ws_xq8_i8, void* ws_xs_f32, void* ws_xrn_f32,
    void* out_ids_i64, void* out_vals_f32,
    int32_t M, int32_t V, int32_t H, uint64_t stream) {
  if (M <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  float* x_norm_ptr = static_cast<float*>(ws_meta_u32);
  uint32_t* max_lb_ptr = static_cast<uint32_t*>(ws_meta_u32) + M;
  uint32_t* cand_cnt_ptr = static_cast<uint32_t*>(ws_meta_u32) + 2 * M;
  const __nv_bfloat16* x_p = static_cast<const __nv_bfloat16*>(x_bf16);
  float* ub_p = static_cast<float*>(ws_ub_f32);

  if (M > 8) {
    int32_t rc = aiko_gemm_bf16_ws(
        ub_p, x_bf16, w_bf16, M, V, H, 1,
        ws_cand_ids_i32, 8ULL * 1024 * 1024, stream);
    if (rc != 0) return rc;
    const int n_blocks = std::min((V + 255) / 256, 256);
    float* ws_val = reinterpret_cast<float*>(ws_cand_ids_i32);
    int32_t* ws_idx = reinterpret_cast<int32_t*>(ws_val + static_cast<size_t>(M) * n_blocks);
    full_logits_argmax_pass1_kernel<<<dim3(n_blocks, M), 256, 0, st>>>(
        ub_p, ws_val, ws_idx, M, V, n_blocks);
    full_logits_argmax_pass2_kernel<<<M, 256, 0, st>>>(
        ws_val, ws_idx,
        static_cast<int64_t*>(out_ids_i64),
        static_cast<float*>(out_vals_f32),
        M, n_blocks);
    return check_cuda(cudaGetLastError(), "full_logits_argmax");
  }

  aiko_launch_screen_pass1(
      x_p,
      static_cast<const int8_t*>(w_q8),
      static_cast<const __half*>(w_scale_g32),
      static_cast<const float*>(w_res_norm_g32),
      static_cast<const float*>(w_q8_norm_g32),
      static_cast<const uint8_t*>(w_q6_lo),
      static_cast<const uint8_t*>(w_q6_hi),
      static_cast<const __half*>(w_scale_g64),
      static_cast<const float*>(w_res_norm_int6),
      static_cast<int8_t*>(ws_xq8_i8),
      static_cast<float*>(ws_xs_f32),
      static_cast<float*>(ws_xrn_f32),
      x_norm_ptr, max_lb_ptr, cand_cnt_ptr, ub_p, M, V, H, st);

  const int filter_grid = std::min((V + 255) / 256, 256);
  vllm::basalt_lmhead::filter_candidates_kernel<<<dim3(filter_grid, M), 256, 0, st>>>(
      ub_p, max_lb_ptr, cand_cnt_ptr,
      static_cast<int32_t*>(ws_cand_ids_i32), M, V);

  const int refine_ctas = std::min(64, std::max(1, V / 2));
  vllm::basalt_lmhead::refine_exact_bf16_argmax_parallel_kernel<<<dim3(refine_ctas, M), 256, 0, st>>>(
      x_p, static_cast<const __nv_bfloat16*>(w_bf16),
      cand_cnt_ptr, static_cast<const int32_t*>(ws_cand_ids_i32),
      ub_p, M, V, H, nullptr, nullptr, 0);

  vllm::basalt_lmhead::refine_exact_bf16_argmax_reduce_kernel<<<M, 64, 0, st>>>(
      ub_p, static_cast<int64_t*>(out_ids_i64),
      static_cast<float*>(out_vals_f32), M, V, refine_ctas);
  return check_cuda(cudaGetLastError(), "screened_lm_head_argmax");
}

AIKO_API int32_t aiko_mtp_advance_draft_slot(
    void* mtp_ids_i32, void* mtp_pos_i32, void* verify_ids_i32,
    void* draft_pos_i64, void* draft_step_i64, const void* out_draft_tok_i64,
    int32_t step_idx, uint64_t stream) {
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  mtp_advance_draft_slot_kernel<<<1, 1, 0, st>>>(
      static_cast<int32_t*>(mtp_ids_i32),
      static_cast<int32_t*>(mtp_pos_i32),
      static_cast<int32_t*>(verify_ids_i32),
      static_cast<int64_t*>(draft_pos_i64),
      static_cast<int64_t*>(draft_step_i64),
      static_cast<const int64_t*>(out_draft_tok_i64),
      step_idx);
  return check_cuda(cudaGetLastError(), "mtp_advance_draft_slot");
}

__global__ void __launch_bounds__(256)
split_qkv_pack_fp8_kv_vec8_kernel(
    uint4* __restrict__ q_out, uint8_t* __restrict__ kv_528b,
    const uint4* __restrict__ qkv_in, const int32_t* __restrict__ slot_ids,
    int32_t nq8) {
  const int32_t tok = blockIdx.x;
  const int32_t tid = threadIdx.x;
  const int32_t tot8 = nq8 + 64;
  const uint4* row_in = qkv_in + static_cast<int64_t>(tok) * tot8;
  uint4* row_q = q_out + static_cast<int64_t>(tok) * nq8;
  for (int32_t i = tid; i < nq8; i += 256) {
    row_q[i] = row_in[i];
  }
  const int32_t slot = slot_ids[tok];
  if (slot < 0) return;

  const __nv_bfloat16* kv_bf16 = reinterpret_cast<const __nv_bfloat16*>(row_in + nq8);
  uint8_t* dst = kv_528b + static_cast<int64_t>(slot) * 528;
  const int32_t g = tid >> 7;
  const int32_t wp = tid >> 5;
  const int32_t ln = tid & 31;
  __shared__ float smax[8];

  for (int part = 0; part < 2; ++part) {
    float x = __bfloat162float(kv_bf16[part * 256 + tid]);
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

__global__ void __launch_bounds__(256)
split_qkv_pack_fp8_kv_scalar_kernel(
    __nv_bfloat16* __restrict__ q_out, uint8_t* __restrict__ kv_528b,
    const __nv_bfloat16* __restrict__ qkv_in, const int32_t* __restrict__ slot_ids,
    int32_t nq) {
  const int32_t tok = blockIdx.x;
  const int32_t tid = threadIdx.x;
  const int32_t tot = nq + 512;
  const __nv_bfloat16* row_in = qkv_in + static_cast<int64_t>(tok) * tot;
  __nv_bfloat16* row_q = q_out + static_cast<int64_t>(tok) * nq;
  for (int32_t i = tid; i < nq; i += 256) {
    row_q[i] = row_in[i];
  }
  const int32_t slot = slot_ids[tok];
  if (slot < 0) return;

  const __nv_bfloat16* kv_bf16 = row_in + nq;
  uint8_t* dst = kv_528b + static_cast<int64_t>(slot) * 528;
  const int32_t g = tid >> 7;
  const int32_t wp = tid >> 5;
  const int32_t ln = tid & 31;
  __shared__ float smax[8];

  for (int part = 0; part < 2; ++part) {
    float x = __bfloat162float(kv_bf16[part * 256 + tid]);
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

__global__ void __launch_bounds__(256)
split_qkv_write_bf16_kv_vec8_kernel(
    uint4* __restrict__ q_out, uint4* __restrict__ kv_512,
    const uint4* __restrict__ qkv_in, const int32_t* __restrict__ slot_ids,
    int32_t nq8) {
  const int32_t tok = blockIdx.x;
  const int32_t tid = threadIdx.x;
  const int32_t tot8 = nq8 + 64;
  const uint4* row_in = qkv_in + static_cast<int64_t>(tok) * tot8;
  uint4* row_q = q_out + static_cast<int64_t>(tok) * nq8;
  for (int32_t i = tid; i < nq8; i += 256) {
    row_q[i] = row_in[i];
  }
  const int32_t slot = slot_ids[tok];
  if (slot >= 0 && tid < 64) {
    kv_512[static_cast<int64_t>(slot) * 64 + tid] = row_in[nq8 + tid];
  }
}

__global__ void __launch_bounds__(256)
split_qkv_write_bf16_kv_scalar_kernel(
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ kv_512,
    const __nv_bfloat16* __restrict__ qkv_in, const int32_t* __restrict__ slot_ids,
    int32_t nq) {
  const int32_t tok = blockIdx.x;
  const int32_t tid = threadIdx.x;
  const int32_t tot = nq + 512;
  const __nv_bfloat16* row_in = qkv_in + static_cast<int64_t>(tok) * tot;
  __nv_bfloat16* row_q = q_out + static_cast<int64_t>(tok) * nq;
  for (int32_t i = tid; i < nq; i += 256) {
    row_q[i] = row_in[i];
  }
  const int32_t slot = slot_ids[tok];
  if (slot >= 0) {
    __nv_bfloat16* dst = kv_512 + static_cast<int64_t>(slot) * 512;
    for (int32_t i = tid; i < 512; i += 256) {
      dst[i] = row_in[nq + i];
    }
  }
}

AIKO_API int32_t aiko_split_qkv_pack_fp8_kv(
    void* q_out, uint8_t* kv_cache_528b, const void* qkv_in,
    const int32_t* slot_ids, int32_t M, int32_t nq, uint64_t stream) {
  if (M <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  if ((nq & 7) == 0) {
    split_qkv_pack_fp8_kv_vec8_kernel<<<M, 256, 0, st>>>(
        static_cast<uint4*>(q_out), kv_cache_528b,
        static_cast<const uint4*>(qkv_in), slot_ids, nq >> 3);
  } else {
    split_qkv_pack_fp8_kv_scalar_kernel<<<M, 256, 0, st>>>(
        static_cast<__nv_bfloat16*>(q_out), kv_cache_528b,
        static_cast<const __nv_bfloat16*>(qkv_in), slot_ids, nq);
  }
  return check_cuda(cudaGetLastError(), "split_qkv_pack_fp8_kv");
}

AIKO_API int32_t aiko_split_qkv_write_bf16_kv(
    void* q_out, void* kv_bf16_512, const void* qkv_in,
    const int32_t* slot_ids, int32_t M, int32_t nq, uint64_t stream) {
  if (M <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  if ((nq & 7) == 0) {
    split_qkv_write_bf16_kv_vec8_kernel<<<M, 256, 0, st>>>(
        static_cast<uint4*>(q_out), static_cast<uint4*>(kv_bf16_512),
        static_cast<const uint4*>(qkv_in), slot_ids, nq >> 3);
  } else {
    split_qkv_write_bf16_kv_scalar_kernel<<<M, 256, 0, st>>>(
        static_cast<__nv_bfloat16*>(q_out), static_cast<__nv_bfloat16*>(kv_bf16_512),
        static_cast<const __nv_bfloat16*>(qkv_in), slot_ids, nq);
  }
  return check_cuda(cudaGetLastError(), "split_qkv_write_bf16_kv");
}

AIKO_API int32_t aiko_split_qkv_bf16(
    void* q_out, void* k_out, void* v_out, const void* qkv_in,
    int32_t M, int32_t nq, int32_t nk, int32_t nv, uint64_t stream) {
  if (M <= 0 || (nq + nk + nv) <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  if (((nq | nk | nv) & 7) == 0) {
    const int32_t nq8 = nq >> 3;
    const int32_t nk8 = nk >> 3;
    const int32_t nv8 = nv >> 3;
    const int32_t tot8 = nq8 + nk8 + nv8;
    dim3 grid((tot8 + 255) / 256, M);
    split_qkv_bf16_vec8_kernel<<<grid, 256, 0, st>>>(
        static_cast<uint4*>(q_out), static_cast<uint4*>(k_out), static_cast<uint4*>(v_out),
        static_cast<const uint4*>(qkv_in), nq8, nk8, nv8);
  } else {
    const int32_t tot = nq + nk + nv;
    dim3 grid((tot + 255) / 256, M);
    split_qkv_bf16_scalar_kernel<<<grid, 256, 0, st>>>(
        static_cast<__nv_bfloat16*>(q_out), static_cast<__nv_bfloat16*>(k_out),
        static_cast<__nv_bfloat16*>(v_out), static_cast<const __nv_bfloat16*>(qkv_in),
        nq, nk, nv);
  }
  return check_cuda(cudaGetLastError(), "split_qkv_bf16");
}

AIKO_API int32_t aiko_bf16_c12_triple_gemv(
    void* out0, void* out1, void* out2, const void* x_bf16,
    const uint8_t* w0_c12, const uint8_t* w1_c12, const uint8_t* w2_c12,
    int32_t M, int32_t N0, int32_t N1, int32_t N2, int32_t K,
    int32_t out0_fp32, int32_t out1_fp32, int32_t out2_fp32, uint64_t stream) {
  if (M <= 0 || K <= 0 || (N0 <= 0 && N1 <= 0 && N2 <= 0)) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  int32_t blocks0 = (N0 + 7) / 8;
  int32_t blocks1 = (N1 + 7) / 8;
  int32_t blocks2 = (N2 + 7) / 8;
  cudaError_t err;
#define LAUNCH_C12_TRIPLE(TM) do { \
    dim3 g(blocks0 + blocks1 + blocks2, (M + (TM) - 1) / (TM)); \
    size_t smem_x = static_cast<size_t>(TM) * static_cast<size_t>(K) * sizeof(__nv_bfloat16); \
    if (smem_x <= 24576) { \
      err = vllm::pdl::launch_pdl(bf16_c12_triple_gemv_sm120_kernel<TM, true>, g, dim3(128), smem_x, st, out0, out1, out2, static_cast<const __nv_bfloat16*>(x_bf16), w0_c12, w1_c12, w2_c12, (int64_t)K, (int64_t)N0, (int64_t)N1, (int64_t)N2, M, N0, N1, N2, K, blocks0, blocks1, out0_fp32 != 0, out1_fp32 != 0, out2_fp32 != 0); \
    } else { \
      err = vllm::pdl::launch_pdl(bf16_c12_triple_gemv_sm120_kernel<TM, false>, g, dim3(128), 0, st, out0, out1, out2, static_cast<const __nv_bfloat16*>(x_bf16), w0_c12, w1_c12, w2_c12, (int64_t)K, (int64_t)N0, (int64_t)N1, (int64_t)N2, M, N0, N1, N2, K, blocks0, blocks1, out0_fp32 != 0, out1_fp32 != 0, out2_fp32 != 0); \
    } \
  } while (0)
  if (M == 1) LAUNCH_C12_TRIPLE(1);
  else if (M == 2) LAUNCH_C12_TRIPLE(2);
  else if (M == 3) LAUNCH_C12_TRIPLE(3);
  else if (M <= 4) LAUNCH_C12_TRIPLE(4);
  else if (M <= 6) LAUNCH_C12_TRIPLE(6);
  else if (M <= 8) LAUNCH_C12_TRIPLE(8);
  else if (M <= 12) LAUNCH_C12_TRIPLE(12);
  else LAUNCH_C12_TRIPLE(16);
#undef LAUNCH_C12_TRIPLE
  return check_cuda(err, "bf16_c12_triple_gemv");
}

AIKO_API int32_t aiko_gdp_conv1d_spec_qkv_prep_and_write(
    void* q_norm, void* k_exp, void* v_exp,
    void* conv_state_slots, const void* mixed_qkv, const void* conv_w,
    const int32_t* query_start_loc, const int32_t* prev_slot_dev,
    const int32_t* dst_slots_2d, const uint8_t* has_init_dev,
    int32_t num_seqs, int32_t sidx_s0, int32_t H, int32_t V_dim, int32_t Hh,
    int32_t null_block_id, uint64_t stream) {
  if (num_seqs <= 0) return 0;
  if (V_dim != 64) {
    return set_err(1, "aiko_gdp_conv1d_spec_qkv_prep_and_write: requires V_dim==64");
  }
  const int32_t total_groups = H + 2 * H * Hh;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  dim3 grid(num_seqs, (total_groups + 3) >> 2);
  cudaError_t err = vllm::pdl::launch_pdl(
      gdp_conv1d_spec_qkv_prep_and_write_kernel,
      grid, dim3(128), 0, st,
      static_cast<__nv_bfloat16*>(q_norm),
      static_cast<__nv_bfloat16*>(k_exp),
      static_cast<__nv_bfloat16*>(v_exp),
      static_cast<__nv_bfloat16*>(conv_state_slots),
      static_cast<const __nv_bfloat16*>(mixed_qkv),
      static_cast<const __nv_bfloat16*>(conv_w),
      query_start_loc, prev_slot_dev, dst_slots_2d, has_init_dev,
      num_seqs, sidx_s0, H, V_dim, Hh, null_block_id);
  return check_cuda(err, "gdp_conv1d_spec_qkv_prep_and_write");
}

}  // extern "C"

namespace {

__global__ void __launch_bounds__(256)
gather_rows_bf16_vec8_kernel(
    uint4* __restrict__ out, const uint4* __restrict__ src,
    const int32_t* __restrict__ row_indices, int32_t dim8) {
  const int32_t r = blockIdx.x;
  const int32_t src_r = row_indices[r];
  if (src_r < 0) return;
  const uint4* sp = src + static_cast<int64_t>(src_r) * dim8;
  uint4* dp = out + static_cast<int64_t>(r) * dim8;
  for (int32_t i = threadIdx.x; i < dim8; i += blockDim.x) {
    dp[i] = sp[i];
  }
}

__global__ void __launch_bounds__(256)
gather_rows_bf16_scalar_kernel(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ row_indices, int32_t dim) {
  const int32_t r = blockIdx.x;
  const int32_t src_r = row_indices[r];
  if (src_r < 0) return;
  const __nv_bfloat16* sp = src + static_cast<int64_t>(src_r) * dim;
  __nv_bfloat16* dp = out + static_cast<int64_t>(r) * dim;
  for (int32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    dp[i] = sp[i];
  }
}

template <bool SPARSE>
__global__ void __launch_bounds__(256)
sparse_mqa_fp8_decode_paged_kernel(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ kv_528b,
    const int32_t* __restrict__ tok_seq_ids,
    const int32_t* __restrict__ dev_pos_arr,
    const int32_t* __restrict__ block_tables, int32_t max_blocks_per_seq,
    const int32_t* __restrict__ topk_indices, int32_t index_topk,
    int32_t M, int32_t H, float sm_scale_log2) {
  const int32_t h = blockIdx.x;
  const int32_t tok = blockIdx.y;
  if (h >= H || tok >= M) return;
  const int32_t seq = tok_seq_ids[tok];
  const int32_t max_pos = dev_pos_arr[tok];
  const int32_t* bt = block_tables + static_cast<int64_t>(seq) * max_blocks_per_seq;
  const int32_t tid = threadIdx.x;
  const int32_t wp = tid >> 5;
  const int32_t ln = tid & 31;
  const int32_t g = tid >> 7;
  const float qv = __bfloat162float(q[(static_cast<int64_t>(tok) * H + h) * 256 + tid]) * sm_scale_log2;

  float m = -INFINITY;
  float l = 0.0f;
  float acc = 0.0f;
  __shared__ float s_dot[8];
  const int32_t lim = SPARSE ? index_topk : (max_pos + 1);
  const int32_t* row_idx = SPARSE ? (topk_indices + static_cast<int64_t>(tok) * index_topk) : nullptr;
  for (int32_t j = 0; j < lim; ++j) {
    const int32_t kv_i = SPARSE ? row_idx[j] : j;
    if (SPARSE && (kv_i < 0 || kv_i > max_pos)) continue;
    const int32_t phys = (bt[kv_i >> 6] << 6) | (kv_i & 63);
    const uint8_t* row = kv_528b + static_cast<int64_t>(phys) * 528;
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
  out[(static_cast<int64_t>(tok) * H + h) * 256 + tid] =
      __float2bfloat16_rn(l > 0.0f ? (acc / l) : 0.0f);
}

template <bool SPARSE>
__global__ void __launch_bounds__(256)
mqa_bf16_decode_paged_kernel(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ kv_512,
    const int32_t* __restrict__ tok_seq_ids,
    const int32_t* __restrict__ dev_pos_arr,
    const int32_t* __restrict__ block_tables, int32_t max_blocks_per_seq,
    const int32_t* __restrict__ topk_indices, int32_t index_topk,
    int32_t M, int32_t H, float sm_scale_log2) {
  const int32_t h = blockIdx.x;
  const int32_t tok = blockIdx.y;
  if (h >= H || tok >= M) return;
  const int32_t seq = tok_seq_ids[tok];
  const int32_t max_pos = dev_pos_arr[tok];
  const int32_t* bt = block_tables + static_cast<int64_t>(seq) * max_blocks_per_seq;
  const int32_t tid = threadIdx.x;
  const int32_t wp = tid >> 5;
  const int32_t ln = tid & 31;
  const float qv = __bfloat162float(q[(static_cast<int64_t>(tok) * H + h) * 256 + tid]) * sm_scale_log2;

  float m = -INFINITY;
  float l = 0.0f;
  float acc = 0.0f;
  __shared__ float s_dot[8];
  const int32_t lim = SPARSE ? index_topk : (max_pos + 1);
  const int32_t* row_idx = SPARSE ? (topk_indices + static_cast<int64_t>(tok) * index_topk) : nullptr;
  for (int32_t j = 0; j < lim; ++j) {
    const int32_t kv_i = SPARSE ? row_idx[j] : j;
    if (SPARSE && (kv_i < 0 || kv_i > max_pos)) continue;
    const int32_t phys = (bt[kv_i >> 6] << 6) | (kv_i & 63);
    const __nv_bfloat16* row = kv_512 + static_cast<int64_t>(phys) * 512;
    const float kv = __bfloat162float(__ldg(row + tid));
    const float vv = __bfloat162float(__ldg(row + 256 + tid));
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
  out[(static_cast<int64_t>(tok) * H + h) * 256 + tid] =
      __float2bfloat16_rn(l > 0.0f ? (acc / l) : 0.0f);
}

__global__ void __launch_bounds__(128)
kv_dequant_fp8_to_bf16_paged_kernel(
    __nv_bfloat16* __restrict__ out_512,
    const uint8_t* __restrict__ kv_528b,
    const int32_t* __restrict__ block_table, int32_t seq_kv) {
  const int32_t tok = blockIdx.x;
  if (tok >= seq_kv) return;
  const int32_t phys = (block_table[tok >> 6] << 6) | (tok & 63);
  const int32_t tid = threadIdx.x;
  const uint8_t* src = kv_528b + static_cast<int64_t>(phys) * 528;
  const float* sc = reinterpret_cast<const float*>(src + 512);
  const float scale = sc[tid >> 5];
  uint32_t q4 = *reinterpret_cast<const uint32_t*>(src + tid * 4);
  float f[4];
  vllm::basalt_sm120::e4m3x4_to_f32(q4, f);
  __nv_bfloat162 b0 = __floats2bfloat162_rn(f[0] * scale, f[1] * scale);
  __nv_bfloat162 b1 = __floats2bfloat162_rn(f[2] * scale, f[3] * scale);
  uint2 pack;
  pack.x = *reinterpret_cast<uint32_t*>(&b0);
  pack.y = *reinterpret_cast<uint32_t*>(&b1);
  *reinterpret_cast<uint2*>(out_512 + static_cast<int64_t>(tok) * 512 + tid * 4) = pack;
}

__global__ void __launch_bounds__(128)
indexer_mqa_logits_paged_mma_kernel(
    float* __restrict__ out_scores,
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ weights_f32,
    const uint8_t* __restrict__ idx_k_132b,
    const int32_t* __restrict__ tok_seq_ids,
    const int32_t* __restrict__ row_ends,
    const int32_t* __restrict__ block_tables, int32_t max_blocks_per_seq,
    int32_t num_tokens, int32_t score_stride) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  __shared__ uint32_t smem_k[64][32];
  __shared__ float smem_k_scale[64];
  __shared__ int32_t smem_end_max;
  __shared__ int32_t smem_same_seq;
  __shared__ int32_t smem_seq0;

  // LPT scheduling: longest causal query blocks launch first.
  const int32_t q_base = static_cast<int32_t>(gridDim.x - 1 - blockIdx.x) * 16;
  const int32_t q_lim = min(q_base + 16, num_tokens);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid_g = lane & 3;
  const int32_t head = gid & 3;

  if (tid == 0) {
    int32_t em = 0;
    int32_t seq0 = tok_seq_ids[q_base];
    int32_t same = 1;
    for (int32_t q = q_base; q < q_lim; ++q) {
      int32_t e = min(row_ends[q], score_stride);
      if (e > em) em = e;
      if (tok_seq_ids[q] != seq0) same = 0;
    }
    smem_end_max = em;
    smem_same_seq = same;
    smem_seq0 = seq0;
  }
  __syncthreads();

  const int32_t end_max = smem_end_max;
  if (end_max <= 0) return;

  if (!smem_same_seq) {
    // Mixed-sequence tile fallback: 100% CUDA-graph safe, zero extra SMEM
    float* sq_w = reinterpret_cast<float*>(smem_k) + warp * 512;  // [4][128]
    const int32_t ki_off = lane >> 2;
    const int32_t sub = lane & 3;
    const int32_t d0 = sub * 32;
    for (int32_t tok = q_base + warp; tok < q_lim; tok += 4) {
      const int32_t seq = tok_seq_ids[tok];
      const int32_t* bt = block_tables + static_cast<int64_t>(seq) * max_blocks_per_seq;
      const int32_t end = min(row_ends[tok], score_stride);
      for (int i = lane; i < 128; i += 32) {
        int h = i >> 5;
        int g = i & 31;
        uint32_t q4 = *reinterpret_cast<const uint32_t*>(
            q_fp8 + (static_cast<int64_t>(tok) * 4 + h) * 128 + g * 4);
        float qf[4];
        vllm::basalt_sm120::e4m3x4_to_f32(q4, qf);
        sq_w[h * 128 + g * 4 + 0] = qf[0];
        sq_w[h * 128 + g * 4 + 1] = qf[1];
        sq_w[h * 128 + g * 4 + 2] = qf[2];
        sq_w[h * 128 + g * 4 + 3] = qf[3];
      }
      __syncwarp();
      const float w0 = weights_f32[static_cast<int64_t>(tok) * 4 + 0];
      const float w1 = weights_f32[static_cast<int64_t>(tok) * 4 + 1];
      const float w2 = weights_f32[static_cast<int64_t>(tok) * 4 + 2];
      const float w3 = weights_f32[static_cast<int64_t>(tok) * 4 + 3];
      float* out_row = out_scores + static_cast<int64_t>(tok) * score_stride;
      for (int k_base = static_cast<int>(blockIdx.y) * 64; k_base < end;
           k_base += static_cast<int>(gridDim.y) * 64) {
        for (int sub_k = 0; sub_k < 64; sub_k += 8) {
          const int pos = k_base + sub_k + ki_off;
          float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
          const uint8_t* k_row = nullptr;
          if (pos < end) {
            const int32_t phys = (bt[pos >> 6] << 6) | (pos & 63);
            k_row = idx_k_132b + static_cast<int64_t>(phys) * 132;
            const uint32_t* ku = reinterpret_cast<const uint32_t*>(k_row + d0);
            uint32_t kw[8];
#pragma unroll
            for (int g = 0; g < 8; ++g) kw[g] = __ldg(ku + g);
#pragma unroll
            for (int g = 0; g < 8; ++g) {
              float kf[4];
              vllm::basalt_sm120::e4m3x4_to_f32(kw[g], kf);
              const int col = d0 + g * 4;
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                const float kv = kf[i];
                a0 = fmaf(kv, sq_w[0 * 128 + col + i], a0);
                a1 = fmaf(kv, sq_w[1 * 128 + col + i], a1);
                a2 = fmaf(kv, sq_w[2 * 128 + col + i], a2);
                a3 = fmaf(kv, sq_w[3 * 128 + col + i], a3);
              }
            }
          }
          a0 += __shfl_xor_sync(0xffffffffu, a0, 2); a0 += __shfl_xor_sync(0xffffffffu, a0, 1);
          a1 += __shfl_xor_sync(0xffffffffu, a1, 2); a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
          a2 += __shfl_xor_sync(0xffffffffu, a2, 2); a2 += __shfl_xor_sync(0xffffffffu, a2, 1);
          a3 += __shfl_xor_sync(0xffffffffu, a3, 2); a3 += __shfl_xor_sync(0xffffffffu, a3, 1);
          if (sub == 0 && pos < end) {
            const float k_sc = *reinterpret_cast<const float*>(k_row + 128);
            out_row[pos] = (fmaxf(a0, 0.0f) * w0 + fmaxf(a1, 0.0f) * w1 +
                            fmaxf(a2, 0.0f) * w2 + fmaxf(a3, 0.0f) * w3) * k_sc;
          }
        }
      }
      __syncwarp();
    }
    return;
  }

  // Homogeneous fast path: FP8 Tensor-Core mma.sync.aligned.m16n8k32
  const int32_t* bt = block_tables + static_cast<int64_t>(smem_seq0) * max_blocks_per_seq;
  const int32_t q_tok0 = q_base + warp * 4 + (gid >> 2);
  const int32_t q_tok2 = q_base + warp * 4 + 2 + (gid >> 2);

  uint32_t qa[4][4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    if (q_tok0 < num_tokens) {
      const uint8_t* qp0 = q_fp8 + (static_cast<int64_t>(q_tok0) * 4 + head) * 128 + ks * 32;
      qa[ks][0] = *reinterpret_cast<const uint32_t*>(qp0 + tid_g * 4);
      qa[ks][2] = *reinterpret_cast<const uint32_t*>(qp0 + 16 + tid_g * 4);
    } else {
      qa[ks][0] = 0u; qa[ks][2] = 0u;
    }
    if (q_tok2 < num_tokens) {
      const uint8_t* qp2 = q_fp8 + (static_cast<int64_t>(q_tok2) * 4 + head) * 128 + ks * 32;
      qa[ks][1] = *reinterpret_cast<const uint32_t*>(qp2 + tid_g * 4);
      qa[ks][3] = *reinterpret_cast<const uint32_t*>(qp2 + 16 + tid_g * 4);
    } else {
      qa[ks][1] = 0u; qa[ks][3] = 0u;
    }
  }

  const float w_lo = (q_tok0 < num_tokens) ? weights_f32[static_cast<int64_t>(q_tok0) * 4 + head] : 0.0f;
  const float w_hi = (q_tok2 < num_tokens) ? weights_f32[static_cast<int64_t>(q_tok2) * 4 + head] : 0.0f;
  const int32_t end0 = (q_tok0 < num_tokens) ? min(row_ends[q_tok0], score_stride) : 0;
  const int32_t end2 = (q_tok2 < num_tokens) ? min(row_ends[q_tok2], score_stride) : 0;

  for (int32_t k_base = static_cast<int32_t>(blockIdx.y) * 64; k_base < end_max;
       k_base += static_cast<int32_t>(gridDim.y) * 64) {
    const int32_t phys_page = bt[k_base >> 6] << 6;
#pragma unroll
    for (int it = 0; it < 16; ++it) {
      const int idx = tid + it * 128;
      const int ki = idx >> 5;
      const int wi = idx & 31;
      const int32_t k_pos = k_base + ki;
      if (k_pos < end_max) {
        const uint8_t* k_row = idx_k_132b + static_cast<int64_t>(phys_page | ki) * 132;
        smem_k[ki][wi] = __ldg(reinterpret_cast<const uint32_t*>(k_row) + wi);
        if (wi == 0) {
          smem_k_scale[ki] = *reinterpret_cast<const float*>(k_row + 128);
        }
      } else {
        smem_k[ki][wi] = 0u;
        if (wi == 0) smem_k_scale[ki] = 0.0f;
      }
    }
    __syncthreads();

    for (int nt = 0; nt < 8; ++nt) {
      if (k_base + nt * 8 >= end_max) break;
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t b0 = smem_k[nt * 8 + gid][ks * 8 + tid_g];
        const uint32_t b1 = smem_k[nt * 8 + gid][ks * 8 + 4 + tid_g];
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(qa[ks][0]), "r"(qa[ks][1]), "r"(qa[ks][2]), "r"(qa[ks][3]),
              "r"(b0), "r"(b1));
      }
      float s0 = fmaxf(d0, 0.0f) * w_lo;
      s0 += __shfl_xor_sync(0xffffffffu, s0, 4);
      s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
      float s1 = fmaxf(d1, 0.0f) * w_lo;
      s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
      float s2 = fmaxf(d2, 0.0f) * w_hi;
      s2 += __shfl_xor_sync(0xffffffffu, s2, 4);
      s2 += __shfl_xor_sync(0xffffffffu, s2, 8);
      float s3 = fmaxf(d3, 0.0f) * w_hi;
      s3 += __shfl_xor_sync(0xffffffffu, s3, 4);
      s3 += __shfl_xor_sync(0xffffffffu, s3, 8);
      if (head == 0) {
        const int32_t c0 = nt * 8 + tid_g * 2;
        const int32_t c1 = c0 + 1;
        const int32_t kp0 = k_base + c0;
        const int32_t kp1 = k_base + c1;
        const float sc0 = smem_k_scale[c0];
        const float sc1 = smem_k_scale[c1];
        if (kp0 < end0) out_scores[static_cast<int64_t>(q_tok0) * score_stride + kp0] = s0 * sc0;
        if (kp1 < end0) out_scores[static_cast<int64_t>(q_tok0) * score_stride + kp1] = s1 * sc1;
        if (kp0 < end2) out_scores[static_cast<int64_t>(q_tok2) * score_stride + kp0] = s2 * sc0;
        if (kp1 < end2) out_scores[static_cast<int64_t>(q_tok2) * score_stride + kp1] = s3 * sc1;
      }
    }
    __syncthreads();
  }
#else
  (void)out_scores; (void)q_fp8; (void)weights_f32; (void)idx_k_132b;
  (void)tok_seq_ids; (void)row_ends; (void)block_tables;
  (void)max_blocks_per_seq; (void)num_tokens; (void)score_stride;
#endif
}

template <bool FP8, bool PAGED, bool SPARSE, bool SPLIT>
__global__ void __launch_bounds__(128)
mqa_decode_mma_unified_kernel(
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ kv_528b,
    const __nv_bfloat16* __restrict__ kv_512,
    const int32_t* __restrict__ tok_seq_ids,
    const int32_t* __restrict__ dev_pos_arr,
    const int32_t* __restrict__ block_tables, int32_t max_blocks_per_seq,
    const int32_t* __restrict__ topk_indices, int32_t index_topk,
    int32_t M, int32_t H, float sm_scale_log2, int32_t n_splits) {
  const int32_t split = SPLIT ? static_cast<int32_t>(blockIdx.x) : 0;
  const int32_t tok = SPLIT ? static_cast<int32_t>(blockIdx.y) : static_cast<int32_t>(blockIdx.x);
  if (tok >= M) return;
  const int32_t tid = threadIdx.x;
  const int32_t max_pos = dev_pos_arr[tok];
  if (max_pos < 0) {
    if constexpr (SPLIT) {
      const int64_t ml_base = (static_cast<int64_t>(tok) * n_splits + split) * H;
      if (tid < H) {
        partial_m[ml_base + tid] = -INFINITY;
        partial_l[ml_base + tid] = 0.0f;
      }
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      for (int32_t idx = tid; idx < H * 32; idx += 128) {
        reinterpret_cast<uint4*>(out + static_cast<int64_t>(tok) * H * 256)[idx] = z;
      }
    }
    return;
  }

  const int32_t lim = SPARSE ? index_topk : (max_pos + 1);
  int32_t s_start = 0;
  int32_t s_end = lim;
  if constexpr (SPLIT) {
    const int32_t total_chunks = (lim + kSpBk - 1) / kSpBk;
    const int32_t chunks_per_split = (total_chunks + n_splits - 1) / n_splits;
    s_start = split * chunks_per_split * kSpBk;
    s_end = min(lim, (split + 1) * chunks_per_split * kSpBk);
    if (s_start >= lim) {
      const int64_t ml_base = (static_cast<int64_t>(tok) * n_splits + split) * H;
      if (tid < H) {
        partial_m[ml_base + tid] = -INFINITY;
        partial_l[ml_base + tid] = 0.0f;
      }
      return;
    }
  }

  const int32_t* bt = PAGED
      ? (block_tables + static_cast<int64_t>(tok_seq_ids[tok]) * max_blocks_per_seq)
      : nullptr;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid_g = lane & 3;
  const int32_t sc_off_k = lane >> 4;
  const int32_t sc_off_v = 2 + (lane >> 4);

  extern __shared__ __nv_bfloat16 smem[];
  __nv_bfloat16* sQ = smem;
  __nv_bfloat16* sKV_w = smem + 16 * kMqaLd + warp * (kSpBk * kMqaLd);

  for (int32_t idx = tid; idx < 16 * 32; idx += 128) {
    const int32_t hh = idx >> 5;
    const int32_t c8 = idx & 31;
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (hh < H) {
      val = *reinterpret_cast<const uint4*>(
          q + (static_cast<int64_t>(tok) * H + hh) * 256 + c8 * 8);
    }
    *reinterpret_cast<uint4*>(sQ + hh * kMqaLd + c8 * 8) = val;
  }
  __syncthreads();

  float o_acc[32][4];
#pragma unroll
  for (int nt = 0; nt < 32; ++nt) {
    o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
  }
  float m_row0 = -INFINITY, m_row1 = -INFINITY;
  float l_row0 = 0.0f, l_row1 = 0.0f;

  const int32_t* idx_row = SPARSE ? (topk_indices + static_cast<int64_t>(tok) * index_topk) : nullptr;
  const int32_t s_chunks = (s_end - s_start + kSpBk - 1) / kSpBk;
  const int32_t c_per_warp = (s_chunks + 3) / 4;
  const int32_t w_start = s_start + warp * c_per_warp * kSpBk;
  const int32_t w_end = min(s_end, w_start + c_per_warp * kSpBk);

  for (int32_t base = w_start; base < w_end; base += kSpBk) {
    int32_t phys_ids[kSpBk];
    bool valid_any = false;
#pragma unroll
    for (int r = 0; r < kSpBk; ++r) {
      int32_t phys = -1;
      if (base + r < w_end) {
        const int32_t kv_i = SPARSE ? idx_row[base + r] : (base + r);
        if (kv_i >= 0 && kv_i <= max_pos) {
          phys = PAGED ? ((bt[kv_i >> 6] << 6) | (kv_i & 63)) : kv_i;
          valid_any = true;
        }
      }
      phys_ids[r] = phys;
    }
    if (!valid_any) continue;

    for (int r = 0; r < kSpBk; ++r) {
      const int32_t phys = phys_ids[r];
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (phys >= 0) {
        if constexpr (FP8) {
          const uint8_t* row = kv_528b + static_cast<int64_t>(phys) * 528;
          const float sc = __ldg(reinterpret_cast<const float*>(row + 512) + sc_off_k);
          const uint2 q8 = *reinterpret_cast<const uint2*>(row + lane * 8);
          float f0[4], f1[4];
          vllm::basalt_sm120::e4m3x4_to_f32(q8.x, f0);
          vllm::basalt_sm120::e4m3x4_to_f32(q8.y, f1);
          __nv_bfloat162 b0 = __floats2bfloat162_rn(f0[0] * sc, f0[1] * sc);
          __nv_bfloat162 b1 = __floats2bfloat162_rn(f0[2] * sc, f0[3] * sc);
          __nv_bfloat162 b2 = __floats2bfloat162_rn(f1[0] * sc, f1[1] * sc);
          __nv_bfloat162 b3 = __floats2bfloat162_rn(f1[2] * sc, f1[3] * sc);
          v.x = *reinterpret_cast<uint32_t*>(&b0);
          v.y = *reinterpret_cast<uint32_t*>(&b1);
          v.z = *reinterpret_cast<uint32_t*>(&b2);
          v.w = *reinterpret_cast<uint32_t*>(&b3);
        } else {
          v = *reinterpret_cast<const uint4*>(
              kv_512 + static_cast<int64_t>(phys) * 512 + lane * 8);
        }
      }
      *reinterpret_cast<uint4*>(sKV_w + r * kMqaLd + lane * 8) = v;
    }
    __syncwarp();

    float s[2][4];
    s[0][0] = s[0][1] = s[0][2] = s[0][3] = 0.0f;
    s[1][0] = s[1][1] = s[1][2] = s[1][3] = 0.0f;
    const int r0 = gid, r1 = gid + 8;
    for (int d0 = 0; d0 < 256; d0 += 16) {
      uint32_t af[4];
      af[0] = *reinterpret_cast<const uint32_t*>(sQ + r0 * kMqaLd + d0 + tid_g * 2);
      af[1] = *reinterpret_cast<const uint32_t*>(sQ + r1 * kMqaLd + d0 + tid_g * 2);
      af[2] = *reinterpret_cast<const uint32_t*>(sQ + r0 * kMqaLd + d0 + 8 + tid_g * 2);
      af[3] = *reinterpret_cast<const uint32_t*>(sQ + r1 * kMqaLd + d0 + 8 + tid_g * 2);
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int kn = nt * 8 + gid;
        uint32_t bf[2];
        bf[0] = *reinterpret_cast<const uint32_t*>(sKV_w + kn * kMqaLd + d0 + tid_g * 2);
        bf[1] = *reinterpret_cast<const uint32_t*>(sKV_w + kn * kMqaLd + d0 + 8 + tid_g * 2);
        mma_m16n8k16_bf16(s[nt], af, bf, s[nt]);
      }
    }
    __syncwarp();

    for (int r = 0; r < kSpBk; ++r) {
      const int32_t phys = phys_ids[r];
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (phys >= 0) {
        if constexpr (FP8) {
          const uint8_t* row = kv_528b + static_cast<int64_t>(phys) * 528;
          const float sc = __ldg(reinterpret_cast<const float*>(row + 512) + sc_off_v);
          const uint2 q8 = *reinterpret_cast<const uint2*>(row + 256 + lane * 8);
          float f0[4], f1[4];
          vllm::basalt_sm120::e4m3x4_to_f32(q8.x, f0);
          vllm::basalt_sm120::e4m3x4_to_f32(q8.y, f1);
          __nv_bfloat162 b0 = __floats2bfloat162_rn(f0[0] * sc, f0[1] * sc);
          __nv_bfloat162 b1 = __floats2bfloat162_rn(f0[2] * sc, f0[3] * sc);
          __nv_bfloat162 b2 = __floats2bfloat162_rn(f1[0] * sc, f1[1] * sc);
          __nv_bfloat162 b3 = __floats2bfloat162_rn(f1[2] * sc, f1[3] * sc);
          v.x = *reinterpret_cast<uint32_t*>(&b0);
          v.y = *reinterpret_cast<uint32_t*>(&b1);
          v.z = *reinterpret_cast<uint32_t*>(&b2);
          v.w = *reinterpret_cast<uint32_t*>(&b3);
        } else {
          v = *reinterpret_cast<const uint4*>(
              kv_512 + static_cast<int64_t>(phys) * 512 + 256 + lane * 8);
        }
      }
      *reinterpret_cast<uint4*>(sKV_w + r * kMqaLd + lane * 8) = v;
    }

    float tmax0 = -INFINITY, tmax1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int c0 = nt * 8 + tid_g * 2;
      const int c1 = c0 + 1;
      s[nt][0] = (phys_ids[c0] >= 0) ? s[nt][0] * sm_scale_log2 : -INFINITY;
      s[nt][1] = (phys_ids[c1] >= 0) ? s[nt][1] * sm_scale_log2 : -INFINITY;
      s[nt][2] = (phys_ids[c0] >= 0) ? s[nt][2] * sm_scale_log2 : -INFINITY;
      s[nt][3] = (phys_ids[c1] >= 0) ? s[nt][3] * sm_scale_log2 : -INFINITY;
      tmax0 = fmaxf(tmax0, fmaxf(s[nt][0], s[nt][1]));
      tmax1 = fmaxf(tmax1, fmaxf(s[nt][2], s[nt][3]));
    }
    tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1));
    tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2));
    tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 1));
    tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 2));

    const float mn0 = fmaxf(m_row0, tmax0);
    const float mn1 = fmaxf(m_row1, tmax1);
    const float safe0 = (mn0 == -INFINITY) ? 0.0f : mn0;
    const float safe1 = (mn1 == -INFINITY) ? 0.0f : mn1;
    const float alpha0 = exp2f(m_row0 - safe0);
    const float alpha1 = exp2f(m_row1 - safe1);
    m_row0 = mn0; m_row1 = mn1;

    const float p00 = (s[0][0] == -INFINITY) ? 0.0f : exp2f(s[0][0] - safe0);
    const float p01 = (s[0][1] == -INFINITY) ? 0.0f : exp2f(s[0][1] - safe0);
    const float p10 = (s[0][2] == -INFINITY) ? 0.0f : exp2f(s[0][2] - safe1);
    const float p11 = (s[0][3] == -INFINITY) ? 0.0f : exp2f(s[0][3] - safe1);
    const float p02 = (s[1][0] == -INFINITY) ? 0.0f : exp2f(s[1][0] - safe0);
    const float p03 = (s[1][1] == -INFINITY) ? 0.0f : exp2f(s[1][1] - safe0);
    const float p12 = (s[1][2] == -INFINITY) ? 0.0f : exp2f(s[1][2] - safe1);
    const float p13 = (s[1][3] == -INFINITY) ? 0.0f : exp2f(s[1][3] - safe1);

    float tsum0 = (p00 + p01) + (p02 + p03);
    float tsum1 = (p10 + p11) + (p12 + p13);
    tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 1);
    tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 2);
    tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 1);
    tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 2);
    l_row0 = fmaf(l_row0, alpha0, tsum0);
    l_row1 = fmaf(l_row1, alpha1, tsum1);

    uint32_t pf[4];
    __nv_bfloat162 b00 = __floats2bfloat162_rn(p00, p01);
    __nv_bfloat162 b10 = __floats2bfloat162_rn(p10, p11);
    __nv_bfloat162 b01 = __floats2bfloat162_rn(p02, p03);
    __nv_bfloat162 b11 = __floats2bfloat162_rn(p12, p13);
    pf[0] = *reinterpret_cast<uint32_t*>(&b00);
    pf[1] = *reinterpret_cast<uint32_t*>(&b10);
    pf[2] = *reinterpret_cast<uint32_t*>(&b01);
    pf[3] = *reinterpret_cast<uint32_t*>(&b11);

#pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
      o_acc[nt][0] *= alpha0; o_acc[nt][1] *= alpha0;
      o_acc[nt][2] *= alpha1; o_acc[nt][3] *= alpha1;
    }

    __syncwarp();
    {
      const int ld_r = lane & 15;
      const int ld_c = (lane >> 4) << 3;
#pragma unroll
      for (int nt = 0; nt < 32; nt += 2) {
        uint32_t r0, r1, r2, r3;
        aiko_ldmatrix_x4_trans(r0, r1, r2, r3, sKV_w + ld_r * kMqaLd + nt * 8 + ld_c);
        uint32_t bf0[2] = {r0, r1};
        uint32_t bf1[2] = {r2, r3};
        mma_m16n8k16_bf16(o_acc[nt], pf, bf0, o_acc[nt]);
        mma_m16n8k16_bf16(o_acc[nt + 1], pf, bf1, o_acc[nt + 1]);
      }
    }
    __syncwarp();
  }

  __shared__ float s_m[4][16];
  __shared__ float s_l[4][16];
  __syncthreads();
  if (tid_g == 0) {
    s_m[warp][gid] = m_row0;
    s_l[warp][gid] = l_row0;
    s_m[warp][gid + 8] = m_row1;
    s_l[warp][gid + 8] = l_row1;
  }
  __syncthreads();

  float* s_o = reinterpret_cast<float*>(smem);
  const int64_t split_ml_base = (static_cast<int64_t>(tok) * n_splits + split) * H;
  for (int hhalf = 0; hhalf < 2; ++hhalf) {
#pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
      float* p = s_o + (warp * 8 + gid) * 256 + nt * 8 + tid_g * 2;
      p[0] = (hhalf == 0) ? o_acc[nt][0] : o_acc[nt][2];
      p[1] = (hhalf == 0) ? o_acc[nt][1] : o_acc[nt][3];
    }
    __syncthreads();
    for (int idx = tid; idx < 8 * 256; idx += 128) {
      const int rh = idx >> 8;
      const int d = idx & 255;
      const int hh = hhalf * 8 + rh;
      if (hh < H) {
        const float mg = fmaxf(fmaxf(s_m[0][hh], s_m[1][hh]), fmaxf(s_m[2][hh], s_m[3][hh]));
        float num = 0.0f, den = 0.0f;
        if (mg > -INFINITY) {
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            if (s_l[w][hh] > 0.0f) {
              const float sc = exp2f(s_m[w][hh] - mg);
              num = fmaf(s_o[(w * 8 + rh) * 256 + d], sc, num);
              den = fmaf(s_l[w][hh], sc, den);
            }
          }
        }
        if constexpr (SPLIT) {
          partial_o[(split_ml_base + hh) * 256 + d] = num;
          if (d == 0) {
            partial_m[split_ml_base + hh] = mg;
            partial_l[split_ml_base + hh] = den;
          }
        } else {
          out[(static_cast<int64_t>(tok) * H + hh) * 256 + d] =
              __float2bfloat16_rn(den > 0.0f ? (num / den) : 0.0f);
        }
      }
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(256)
mqa_split_kv_merge_kernel(
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const int32_t* __restrict__ dev_pos_arr,
    int32_t M, int32_t H, int32_t n_splits) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  if (h >= H || tok >= M) return;
  if (dev_pos_arr[tok] < 0) {
    out[(static_cast<int64_t>(tok) * H + h) * 256 + d] = __float2bfloat16_rn(0.0f);
    return;
  }
  const int64_t base_t = static_cast<int64_t>(tok) * n_splits;
  float mg = -INFINITY;
  for (int32_t s = 0; s < n_splits; ++s) {
    const float ms = partial_m[(base_t + s) * H + h];
    if (ms > mg) mg = ms;
  }
  float num = 0.0f, den = 0.0f;
  if (mg > -INFINITY) {
    for (int32_t s = 0; s < n_splits; ++s) {
      const int64_t idx = (base_t + s) * H + h;
      const float ls = partial_l[idx];
      if (ls > 0.0f) {
        const float sc = exp2f(partial_m[idx] - mg);
        num = fmaf(partial_o[idx * 256 + d], sc, num);
        den = fmaf(ls, sc, den);
      }
    }
  }
  out[(static_cast<int64_t>(tok) * H + h) * 256 + d] =
      __float2bfloat16_rn(den > 0.0f ? (num / den) : 0.0f);
}

static inline int32_t mqa_force_scalar() {
  static int v = -1;
  if (v < 0) {
    const char* env = std::getenv("AIKO_MQA_SCALAR");
    v = (env != nullptr && env[0] == '1') ? 1 : 0;
  }
  return v;
}

static inline int32_t choose_mqa_splits(int32_t M, int32_t H) {
  static int env_splits = -2;
  if (env_splits == -2) {
    const char* env = std::getenv("AIKO_MQA_SPLITS");
    env_splits = env ? std::atoi(env) : -1;
  }
  if (M > kMqaMaxM || H > kMqaMaxH) return 1;
  if (env_splits >= 1) return std::min(env_splits, kMqaMaxSplits);
  if (g_mqa_splits_override >= 1) return std::min(g_mqa_splits_override, kMqaMaxSplits);
  if (M <= 4) return 8;
  if (M <= 8) return 4;
  return 1;
}

template <bool FP8, bool PAGED, bool SPARSE>
static int32_t launch_mqa_mma_dispatch(
    void* out_bf16, const void* q_bf16,
    const uint8_t* kv_528b, const void* kv_bf16_512,
    const int32_t* tok_seq_ids, const int32_t* dev_pos_arr,
    const int32_t* block_tables, int32_t max_blocks_per_seq,
    const int32_t* topk_indices, int32_t index_topk,
    int32_t M, int32_t H, float sm_scale, cudaStream_t st) {
  const float sm_log2 = sm_scale * 1.4426950408889634f;
  const size_t smem = static_cast<size_t>(16 + 4 * kSpBk) * kMqaLd * sizeof(__nv_bfloat16);
  const int32_t n_splits = choose_mqa_splits(M, H);
  if (n_splits > 1 && ensure_mqa_split_scratch()) {
    mqa_decode_mma_unified_kernel<FP8, PAGED, SPARSE, true>
        <<<dim3(n_splits, M), 128, smem, st>>>(
            nullptr, g_mqa_split.partial_o, g_mqa_split.partial_m, g_mqa_split.partial_l,
            static_cast<const __nv_bfloat16*>(q_bf16), kv_528b,
            static_cast<const __nv_bfloat16*>(kv_bf16_512), tok_seq_ids, dev_pos_arr,
            block_tables, max_blocks_per_seq, topk_indices, index_topk,
            M, H, sm_log2, n_splits);
    mqa_split_kv_merge_kernel<<<dim3(H, M), 256, 0, st>>>(
        static_cast<__nv_bfloat16*>(out_bf16),
        g_mqa_split.partial_o, g_mqa_split.partial_m, g_mqa_split.partial_l,
        dev_pos_arr, M, H, n_splits);
    return check_cuda(cudaGetLastError(), "mqa_decode_mma_split");
  }
  mqa_decode_mma_unified_kernel<FP8, PAGED, SPARSE, false>
      <<<M, 128, smem, st>>>(
          static_cast<__nv_bfloat16*>(out_bf16), nullptr, nullptr, nullptr,
          static_cast<const __nv_bfloat16*>(q_bf16), kv_528b,
          static_cast<const __nv_bfloat16*>(kv_bf16_512), tok_seq_ids, dev_pos_arr,
          block_tables, max_blocks_per_seq, topk_indices, index_topk,
          M, H, sm_log2, 1);
  return check_cuda(cudaGetLastError(), "mqa_decode_mma");
}

__global__ void __launch_bounds__(256)
indexer_mqa_logits_paged_kernel(
    float* __restrict__ out_scores,
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ weights_f32,
    const uint8_t* __restrict__ idx_k_132b,
    const int32_t* __restrict__ tok_seq_ids,
    const int32_t* __restrict__ row_ends,
    const int32_t* __restrict__ block_tables, int32_t max_blocks_per_seq,
    int32_t num_tokens, int32_t score_stride) {
  int32_t tok = blockIdx.x;
  if (tok >= num_tokens) return;
  int32_t seq = tok_seq_ids[tok];
  const int32_t* bt = block_tables + static_cast<int64_t>(seq) * max_blocks_per_seq;
  int32_t end = row_ends[tok];
  if (end > score_stride) end = score_stride;
  int32_t k_start = static_cast<int32_t>(blockIdx.y) * 64;
  if (k_start >= end) return;
  int32_t tid = threadIdx.x;
  __shared__ float smem_q[4][128];
  __shared__ float smem_w[4];
  if (tid < 128) {
    int h = tid >> 5;
    int g = tid & 31;
    uint32_t q4 = *reinterpret_cast<const uint32_t*>(
        q_fp8 + (static_cast<int64_t>(tok) * 4 + h) * 128 + g * 4);
    float qf[4];
    vllm::basalt_sm120::e4m3x4_to_f32(q4, qf);
    smem_q[h][g * 4 + 0] = qf[0];
    smem_q[h][g * 4 + 1] = qf[1];
    smem_q[h][g * 4 + 2] = qf[2];
    smem_q[h][g * 4 + 3] = qf[3];
  }
  if (tid < 4) smem_w[tid] = weights_f32[static_cast<int64_t>(tok) * 4 + tid];
  __syncthreads();

  const float w0 = smem_w[0], w1 = smem_w[1], w2 = smem_w[2], w3 = smem_w[3];
  const int ki_off = tid >> 2;
  const int sub = tid & 3;
  const int d0 = sub * 32;
  float* out_row = out_scores + static_cast<int64_t>(tok) * score_stride;

  for (int base = k_start; base < end; base += static_cast<int>(gridDim.y) * 64) {
    int pos = base + ki_off;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const uint8_t* k_row = nullptr;
    if (pos < end) {
      const int32_t phys = (bt[pos >> 6] << 6) | (pos & 63);
      k_row = idx_k_132b + static_cast<int64_t>(phys) * 132;
      const uint32_t* ku = reinterpret_cast<const uint32_t*>(k_row + d0);
      uint32_t kw[8];
#pragma unroll
      for (int g = 0; g < 8; ++g) kw[g] = __ldg(ku + g);
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        float kf[4];
        vllm::basalt_sm120::e4m3x4_to_f32(kw[g], kf);
        int col = d0 + g * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float kv = kf[i];
          a0 = fmaf(kv, smem_q[0][col + i], a0);
          a1 = fmaf(kv, smem_q[1][col + i], a1);
          a2 = fmaf(kv, smem_q[2][col + i], a2);
          a3 = fmaf(kv, smem_q[3][col + i], a3);
        }
      }
    }
    a0 += __shfl_xor_sync(0xffffffffu, a0, 2); a0 += __shfl_xor_sync(0xffffffffu, a0, 1);
    a1 += __shfl_xor_sync(0xffffffffu, a1, 2); a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
    a2 += __shfl_xor_sync(0xffffffffu, a2, 2); a2 += __shfl_xor_sync(0xffffffffu, a2, 1);
    a3 += __shfl_xor_sync(0xffffffffu, a3, 2); a3 += __shfl_xor_sync(0xffffffffu, a3, 1);
    if (sub == 0 && pos < end) {
      float k_sc = *reinterpret_cast<const float*>(k_row + 128);
      out_row[pos] = (fmaxf(a0, 0.0f) * w0 + fmaxf(a1, 0.0f) * w1 +
                      fmaxf(a2, 0.0f) * w2 + fmaxf(a3, 0.0f) * w3) * k_sc;
    }
  }
}

__global__ void mtp_advance_draft_slot_batched_kernel(
    int32_t* __restrict__ mtp_ids_i32,
    int32_t* __restrict__ mtp_pos_i32,
    int32_t* __restrict__ mtp_slots_i32,
    int32_t* __restrict__ verify_ids_i32,
    int64_t* __restrict__ draft_pos_i64,
    int64_t* __restrict__ draft_step_i64,
    const int64_t* __restrict__ out_draft_tok_i64,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t num_seqs,
    int32_t verify_stride,
    int32_t step_idx) {
  const int32_t b = threadIdx.x;
  if (b >= num_seqs) return;
  const int32_t cur_pos = mtp_pos_i32[b];
  if (cur_pos < 0) {
    mtp_slots_i32[b] = -1;
    if (b == 0) draft_step_i64[0] = static_cast<int64_t>(step_idx + 1);
    return;
  }
  const int32_t tok = static_cast<int32_t>(out_draft_tok_i64[b]);
  verify_ids_i32[b * verify_stride + step_idx + 1] = tok;
  mtp_ids_i32[b] = tok;
  const int32_t new_pos = cur_pos + 1;
  mtp_pos_i32[b] = new_pos;
  const int32_t pblk = block_tables[static_cast<int64_t>(b) * max_blocks_per_seq + (new_pos >> 6)];
  mtp_slots_i32[b] = (pblk << 6) | (new_pos & 63);
  draft_pos_i64[b] += 1;
  if (b == 0) draft_step_i64[0] = static_cast<int64_t>(step_idx + 1);
}

template <bool SPARSE>
__global__ void __launch_bounds__(128)
sparse_mqa_fp8_decode_paged_mma_kernel(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ kv_528b,
    const int32_t* __restrict__ tok_seq_ids,
    const int32_t* __restrict__ dev_pos_arr,
    const int32_t* __restrict__ block_tables, int32_t max_blocks_per_seq,
    const int32_t* __restrict__ topk_indices, int32_t index_topk,
    int32_t M, int32_t H, float sm_scale_log2) {
  const int32_t tok = blockIdx.x;
  if (tok >= M) return;
  const int32_t tid = threadIdx.x;
  const int32_t max_pos = dev_pos_arr[tok];
  if (max_pos < 0) {
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    for (int32_t idx = tid; idx < H * 32; idx += 128) {
      reinterpret_cast<uint4*>(out + static_cast<int64_t>(tok) * H * 256)[idx] = z;
    }
    return;
  }
  const int32_t seq = tok_seq_ids[tok];
  const int32_t* bt = block_tables + static_cast<int64_t>(seq) * max_blocks_per_seq;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid_g = lane & 3;
  const int32_t sc_off_k = lane >> 4;
  const int32_t sc_off_v = 2 + sc_off_k;

  extern __shared__ __nv_bfloat16 smem[];
  __nv_bfloat16* sQ = smem;                                            // [16][264]
  __nv_bfloat16* sKV_w = smem + 16 * kMqaLd + warp * (kSpBk * kMqaLd); // [16][264] per warp

  for (int32_t idx = tid; idx < 16 * 32; idx += 128) {
    const int32_t hh = idx >> 5;
    const int32_t c8 = idx & 31;
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (hh < H) {
      val = *reinterpret_cast<const uint4*>(
          q + (static_cast<int64_t>(tok) * H + hh) * 256 + c8 * 8);
    }
    *reinterpret_cast<uint4*>(sQ + hh * kMqaLd + c8 * 8) = val;
  }
  __syncthreads();

  float o_acc[32][4];
#pragma unroll
  for (int nt = 0; nt < 32; ++nt) {
    o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
  }
  float m_row0 = -INFINITY, m_row1 = -INFINITY;
  float l_row0 = 0.0f, l_row1 = 0.0f;

  const int32_t lim = SPARSE ? index_topk : (max_pos + 1);
  const int32_t* idx_row = SPARSE ? (topk_indices + static_cast<int64_t>(tok) * index_topk) : nullptr;
  const int32_t per_warp = ((lim + 3) / 4 + kSpBk - 1) / kSpBk * kSpBk;
  const int32_t w_start = warp * per_warp;
  const int32_t w_end = min(lim, w_start + per_warp);

  for (int32_t base = w_start; base < w_end; base += kSpBk) {
    int32_t phys_ids[kSpBk];
    bool valid_any = false;
#pragma unroll
    for (int r = 0; r < kSpBk; ++r) {
      int32_t phys = -1;
      if (base + r < w_end) {
        const int32_t kv_i = SPARSE ? idx_row[base + r] : (base + r);
        if (kv_i >= 0 && kv_i <= max_pos) {
          phys = (bt[kv_i >> 6] << 6) | (kv_i & 63);
          valid_any = true;
        }
      }
      phys_ids[r] = phys;
    }
    if (!valid_any) continue;

    for (int r = 0; r < kSpBk; ++r) {
      const int32_t phys = phys_ids[r];
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (phys >= 0) {
        const uint8_t* row = kv_528b + static_cast<int64_t>(phys) * 528;
        const float sc = __ldg(reinterpret_cast<const float*>(row + 512) + sc_off_k);
        const uint2 q8 = *reinterpret_cast<const uint2*>(row + lane * 8);
        float f0[4], f1[4];
        vllm::basalt_sm120::e4m3x4_to_f32(q8.x, f0);
        vllm::basalt_sm120::e4m3x4_to_f32(q8.y, f1);
        __nv_bfloat162 b0 = __floats2bfloat162_rn(f0[0] * sc, f0[1] * sc);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(f0[2] * sc, f0[3] * sc);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(f1[0] * sc, f1[1] * sc);
        __nv_bfloat162 b3 = __floats2bfloat162_rn(f1[2] * sc, f1[3] * sc);
        v.x = *reinterpret_cast<uint32_t*>(&b0);
        v.y = *reinterpret_cast<uint32_t*>(&b1);
        v.z = *reinterpret_cast<uint32_t*>(&b2);
        v.w = *reinterpret_cast<uint32_t*>(&b3);
      }
      *reinterpret_cast<uint4*>(sKV_w + r * kMqaLd + lane * 8) = v;
    }
    __syncwarp();

    float s[2][4];
    s[0][0] = s[0][1] = s[0][2] = s[0][3] = 0.0f;
    s[1][0] = s[1][1] = s[1][2] = s[1][3] = 0.0f;
    const int r0 = gid, r1 = gid + 8;
    for (int d0 = 0; d0 < 256; d0 += 16) {
      uint32_t af[4];
      af[0] = *reinterpret_cast<const uint32_t*>(sQ + r0 * kMqaLd + d0 + tid_g * 2);
      af[1] = *reinterpret_cast<const uint32_t*>(sQ + r1 * kMqaLd + d0 + tid_g * 2);
      af[2] = *reinterpret_cast<const uint32_t*>(sQ + r0 * kMqaLd + d0 + 8 + tid_g * 2);
      af[3] = *reinterpret_cast<const uint32_t*>(sQ + r1 * kMqaLd + d0 + 8 + tid_g * 2);
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int kn = nt * 8 + gid;
        uint32_t bf[2];
        bf[0] = *reinterpret_cast<const uint32_t*>(sKV_w + kn * kMqaLd + d0 + tid_g * 2);
        bf[1] = *reinterpret_cast<const uint32_t*>(sKV_w + kn * kMqaLd + d0 + 8 + tid_g * 2);
        mma_m16n8k16_bf16(s[nt], af, bf, s[nt]);
      }
    }
    __syncwarp();

    for (int r = 0; r < kSpBk; ++r) {
      const int32_t phys = phys_ids[r];
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (phys >= 0) {
        const uint8_t* row = kv_528b + static_cast<int64_t>(phys) * 528;
        const float sc = __ldg(reinterpret_cast<const float*>(row + 512) + sc_off_v);
        const uint2 q8 = *reinterpret_cast<const uint2*>(row + 256 + lane * 8);
        float f0[4], f1[4];
        vllm::basalt_sm120::e4m3x4_to_f32(q8.x, f0);
        vllm::basalt_sm120::e4m3x4_to_f32(q8.y, f1);
        __nv_bfloat162 b0 = __floats2bfloat162_rn(f0[0] * sc, f0[1] * sc);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(f0[2] * sc, f0[3] * sc);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(f1[0] * sc, f1[1] * sc);
        __nv_bfloat162 b3 = __floats2bfloat162_rn(f1[2] * sc, f1[3] * sc);
        v.x = *reinterpret_cast<uint32_t*>(&b0);
        v.y = *reinterpret_cast<uint32_t*>(&b1);
        v.z = *reinterpret_cast<uint32_t*>(&b2);
        v.w = *reinterpret_cast<uint32_t*>(&b3);
      }
      *reinterpret_cast<uint4*>(sKV_w + r * kMqaLd + lane * 8) = v;
    }

    float tmax0 = -INFINITY, tmax1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int c0 = nt * 8 + tid_g * 2;
      const int c1 = c0 + 1;
      s[nt][0] = (phys_ids[c0] >= 0) ? s[nt][0] * sm_scale_log2 : -INFINITY;
      s[nt][1] = (phys_ids[c1] >= 0) ? s[nt][1] * sm_scale_log2 : -INFINITY;
      s[nt][2] = (phys_ids[c0] >= 0) ? s[nt][2] * sm_scale_log2 : -INFINITY;
      s[nt][3] = (phys_ids[c1] >= 0) ? s[nt][3] * sm_scale_log2 : -INFINITY;
      tmax0 = fmaxf(tmax0, fmaxf(s[nt][0], s[nt][1]));
      tmax1 = fmaxf(tmax1, fmaxf(s[nt][2], s[nt][3]));
    }
    tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1));
    tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2));
    tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 1));
    tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 2));

    const float mn0 = fmaxf(m_row0, tmax0);
    const float mn1 = fmaxf(m_row1, tmax1);
    const float safe0 = (mn0 == -INFINITY) ? 0.0f : mn0;
    const float safe1 = (mn1 == -INFINITY) ? 0.0f : mn1;
    const float alpha0 = exp2f(m_row0 - safe0);
    const float alpha1 = exp2f(m_row1 - safe1);
    m_row0 = mn0; m_row1 = mn1;

    const float p00 = (s[0][0] == -INFINITY) ? 0.0f : exp2f(s[0][0] - safe0);
    const float p01 = (s[0][1] == -INFINITY) ? 0.0f : exp2f(s[0][1] - safe0);
    const float p10 = (s[0][2] == -INFINITY) ? 0.0f : exp2f(s[0][2] - safe1);
    const float p11 = (s[0][3] == -INFINITY) ? 0.0f : exp2f(s[0][3] - safe1);
    const float p02 = (s[1][0] == -INFINITY) ? 0.0f : exp2f(s[1][0] - safe0);
    const float p03 = (s[1][1] == -INFINITY) ? 0.0f : exp2f(s[1][1] - safe0);
    const float p12 = (s[1][2] == -INFINITY) ? 0.0f : exp2f(s[1][2] - safe1);
    const float p13 = (s[1][3] == -INFINITY) ? 0.0f : exp2f(s[1][3] - safe1);

    float tsum0 = (p00 + p01) + (p02 + p03);
    float tsum1 = (p10 + p11) + (p12 + p13);
    tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 1);
    tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 2);
    tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 1);
    tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 2);
    l_row0 = fmaf(l_row0, alpha0, tsum0);
    l_row1 = fmaf(l_row1, alpha1, tsum1);

    uint32_t pf[4];
    __nv_bfloat162 b00 = __floats2bfloat162_rn(p00, p01);
    __nv_bfloat162 b10 = __floats2bfloat162_rn(p10, p11);
    __nv_bfloat162 b01 = __floats2bfloat162_rn(p02, p03);
    __nv_bfloat162 b11 = __floats2bfloat162_rn(p12, p13);
    pf[0] = *reinterpret_cast<uint32_t*>(&b00);
    pf[1] = *reinterpret_cast<uint32_t*>(&b10);
    pf[2] = *reinterpret_cast<uint32_t*>(&b01);
    pf[3] = *reinterpret_cast<uint32_t*>(&b11);

#pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
      o_acc[nt][0] *= alpha0; o_acc[nt][1] *= alpha0;
      o_acc[nt][2] *= alpha1; o_acc[nt][3] *= alpha1;
    }

    __syncwarp();
    {
      const int ld_r = lane & 15;
      const int ld_c = (lane >> 4) << 3;
#pragma unroll
      for (int nt = 0; nt < 32; nt += 2) {
        uint32_t r0, r1, r2, r3;
        aiko_ldmatrix_x4_trans(r0, r1, r2, r3, sKV_w + ld_r * kMqaLd + nt * 8 + ld_c);
        uint32_t bf0[2] = {r0, r1};
        uint32_t bf1[2] = {r2, r3};
        mma_m16n8k16_bf16(o_acc[nt], pf, bf0, o_acc[nt]);
        mma_m16n8k16_bf16(o_acc[nt + 1], pf, bf1, o_acc[nt + 1]);
      }
    }
    __syncwarp();
  }

  __shared__ float s_m[4][16];
  __shared__ float s_l[4][16];
  __syncthreads();
  if (tid_g == 0) {
    s_m[warp][gid] = m_row0;
    s_l[warp][gid] = l_row0;
    s_m[warp][gid + 8] = m_row1;
    s_l[warp][gid + 8] = l_row1;
  }
  __syncthreads();

  float* s_o = reinterpret_cast<float*>(smem);
  for (int hhalf = 0; hhalf < 2; ++hhalf) {
#pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
      float* p = s_o + (warp * 8 + gid) * 256 + nt * 8 + tid_g * 2;
      p[0] = (hhalf == 0) ? o_acc[nt][0] : o_acc[nt][2];
      p[1] = (hhalf == 0) ? o_acc[nt][1] : o_acc[nt][3];
    }
    __syncthreads();
    for (int idx = tid; idx < 8 * 256; idx += 128) {
      const int rh = idx >> 8;
      const int d = idx & 255;
      const int hh = hhalf * 8 + rh;
      if (hh < H) {
        const float mg = fmaxf(fmaxf(s_m[0][hh], s_m[1][hh]), fmaxf(s_m[2][hh], s_m[3][hh]));
        float num = 0.0f, den = 0.0f;
        if (mg > -INFINITY) {
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            if (s_l[w][hh] > 0.0f) {
              const float sc = exp2f(s_m[w][hh] - mg);
              num = fmaf(s_o[(w * 8 + rh) * 256 + d], sc, num);
              den = fmaf(s_l[w][hh], sc, den);
            }
          }
        }
        out[(static_cast<int64_t>(tok) * H + hh) * 256 + d] =
            __float2bfloat16_rn(den > 0.0f ? (num / den) : 0.0f);
      }
    }
    __syncthreads();
  }
}

template <bool SPARSE>
__global__ void __launch_bounds__(128)
mqa_bf16_decode_paged_mma_kernel(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ kv_512,
    const int32_t* __restrict__ tok_seq_ids,
    const int32_t* __restrict__ dev_pos_arr,
    const int32_t* __restrict__ block_tables, int32_t max_blocks_per_seq,
    const int32_t* __restrict__ topk_indices, int32_t index_topk,
    int32_t M, int32_t H, float sm_scale_log2) {
  const int32_t tok = blockIdx.x;
  if (tok >= M) return;
  const int32_t tid = threadIdx.x;
  const int32_t max_pos = dev_pos_arr[tok];
  if (max_pos < 0) {
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    for (int32_t idx = tid; idx < H * 32; idx += 128) {
      reinterpret_cast<uint4*>(out + static_cast<int64_t>(tok) * H * 256)[idx] = z;
    }
    return;
  }
  const int32_t seq = tok_seq_ids[tok];
  const int32_t* bt = block_tables + static_cast<int64_t>(seq) * max_blocks_per_seq;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid_g = lane & 3;

  extern __shared__ __nv_bfloat16 smem[];
  __nv_bfloat16* sQ = smem;
  __nv_bfloat16* sKV_w = smem + 16 * kMqaLd + warp * (kSpBk * kMqaLd);

  for (int32_t idx = tid; idx < 16 * 32; idx += 128) {
    const int32_t hh = idx >> 5;
    const int32_t c8 = idx & 31;
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (hh < H) {
      val = *reinterpret_cast<const uint4*>(
          q + (static_cast<int64_t>(tok) * H + hh) * 256 + c8 * 8);
    }
    *reinterpret_cast<uint4*>(sQ + hh * kMqaLd + c8 * 8) = val;
  }
  __syncthreads();

  float o_acc[32][4];
#pragma unroll
  for (int nt = 0; nt < 32; ++nt) {
    o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
  }
  float m_row0 = -INFINITY, m_row1 = -INFINITY;
  float l_row0 = 0.0f, l_row1 = 0.0f;

  const int32_t lim = SPARSE ? index_topk : (max_pos + 1);
  const int32_t* idx_row = SPARSE ? (topk_indices + static_cast<int64_t>(tok) * index_topk) : nullptr;
  const int32_t per_warp = ((lim + 3) / 4 + kSpBk - 1) / kSpBk * kSpBk;
  const int32_t w_start = warp * per_warp;
  const int32_t w_end = min(lim, w_start + per_warp);

  for (int32_t base = w_start; base < w_end; base += kSpBk) {
    int32_t phys_ids[kSpBk];
    bool valid_any = false;
#pragma unroll
    for (int r = 0; r < kSpBk; ++r) {
      int32_t phys = -1;
      if (base + r < w_end) {
        const int32_t kv_i = SPARSE ? idx_row[base + r] : (base + r);
        if (kv_i >= 0 && kv_i <= max_pos) {
          phys = (bt[kv_i >> 6] << 6) | (kv_i & 63);
          valid_any = true;
        }
      }
      phys_ids[r] = phys;
    }
    if (!valid_any) continue;

    for (int r = 0; r < kSpBk; ++r) {
      const int32_t phys = phys_ids[r];
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (phys >= 0) {
        v = *reinterpret_cast<const uint4*>(
            kv_512 + static_cast<int64_t>(phys) * 512 + lane * 8);
      }
      *reinterpret_cast<uint4*>(sKV_w + r * kMqaLd + lane * 8) = v;
    }
    __syncwarp();

    float s[2][4];
    s[0][0] = s[0][1] = s[0][2] = s[0][3] = 0.0f;
    s[1][0] = s[1][1] = s[1][2] = s[1][3] = 0.0f;
    const int r0 = gid, r1 = gid + 8;
    for (int d0 = 0; d0 < 256; d0 += 16) {
      uint32_t af[4];
      af[0] = *reinterpret_cast<const uint32_t*>(sQ + r0 * kMqaLd + d0 + tid_g * 2);
      af[1] = *reinterpret_cast<const uint32_t*>(sQ + r1 * kMqaLd + d0 + tid_g * 2);
      af[2] = *reinterpret_cast<const uint32_t*>(sQ + r0 * kMqaLd + d0 + 8 + tid_g * 2);
      af[3] = *reinterpret_cast<const uint32_t*>(sQ + r1 * kMqaLd + d0 + 8 + tid_g * 2);
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int kn = nt * 8 + gid;
        uint32_t bf[2];
        bf[0] = *reinterpret_cast<const uint32_t*>(sKV_w + kn * kMqaLd + d0 + tid_g * 2);
        bf[1] = *reinterpret_cast<const uint32_t*>(sKV_w + kn * kMqaLd + d0 + 8 + tid_g * 2);
        mma_m16n8k16_bf16(s[nt], af, bf, s[nt]);
      }
    }
    __syncwarp();

    for (int r = 0; r < kSpBk; ++r) {
      const int32_t phys = phys_ids[r];
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (phys >= 0) {
        v = *reinterpret_cast<const uint4*>(
            kv_512 + static_cast<int64_t>(phys) * 512 + 256 + lane * 8);
      }
      *reinterpret_cast<uint4*>(sKV_w + r * kMqaLd + lane * 8) = v;
    }

    float tmax0 = -INFINITY, tmax1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int c0 = nt * 8 + tid_g * 2;
      const int c1 = c0 + 1;
      s[nt][0] = (phys_ids[c0] >= 0) ? s[nt][0] * sm_scale_log2 : -INFINITY;
      s[nt][1] = (phys_ids[c1] >= 0) ? s[nt][1] * sm_scale_log2 : -INFINITY;
      s[nt][2] = (phys_ids[c0] >= 0) ? s[nt][2] * sm_scale_log2 : -INFINITY;
      s[nt][3] = (phys_ids[c1] >= 0) ? s[nt][3] * sm_scale_log2 : -INFINITY;
      tmax0 = fmaxf(tmax0, fmaxf(s[nt][0], s[nt][1]));
      tmax1 = fmaxf(tmax1, fmaxf(s[nt][2], s[nt][3]));
    }
    tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1));
    tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2));
    tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 1));
    tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 2));

    const float mn0 = fmaxf(m_row0, tmax0);
    const float mn1 = fmaxf(m_row1, tmax1);
    const float safe0 = (mn0 == -INFINITY) ? 0.0f : mn0;
    const float safe1 = (mn1 == -INFINITY) ? 0.0f : mn1;
    const float alpha0 = exp2f(m_row0 - safe0);
    const float alpha1 = exp2f(m_row1 - safe1);
    m_row0 = mn0; m_row1 = mn1;

    const float p00 = (s[0][0] == -INFINITY) ? 0.0f : exp2f(s[0][0] - safe0);
    const float p01 = (s[0][1] == -INFINITY) ? 0.0f : exp2f(s[0][1] - safe0);
    const float p10 = (s[0][2] == -INFINITY) ? 0.0f : exp2f(s[0][2] - safe1);
    const float p11 = (s[0][3] == -INFINITY) ? 0.0f : exp2f(s[0][3] - safe1);
    const float p02 = (s[1][0] == -INFINITY) ? 0.0f : exp2f(s[1][0] - safe0);
    const float p03 = (s[1][1] == -INFINITY) ? 0.0f : exp2f(s[1][1] - safe0);
    const float p12 = (s[1][2] == -INFINITY) ? 0.0f : exp2f(s[1][2] - safe1);
    const float p13 = (s[1][3] == -INFINITY) ? 0.0f : exp2f(s[1][3] - safe1);

    float tsum0 = (p00 + p01) + (p02 + p03);
    float tsum1 = (p10 + p11) + (p12 + p13);
    tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 1);
    tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 2);
    tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 1);
    tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 2);
    l_row0 = fmaf(l_row0, alpha0, tsum0);
    l_row1 = fmaf(l_row1, alpha1, tsum1);

    uint32_t pf[4];
    __nv_bfloat162 b00 = __floats2bfloat162_rn(p00, p01);
    __nv_bfloat162 b10 = __floats2bfloat162_rn(p10, p11);
    __nv_bfloat162 b01 = __floats2bfloat162_rn(p02, p03);
    __nv_bfloat162 b11 = __floats2bfloat162_rn(p12, p13);
    pf[0] = *reinterpret_cast<uint32_t*>(&b00);
    pf[1] = *reinterpret_cast<uint32_t*>(&b10);
    pf[2] = *reinterpret_cast<uint32_t*>(&b01);
    pf[3] = *reinterpret_cast<uint32_t*>(&b11);

#pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
      o_acc[nt][0] *= alpha0; o_acc[nt][1] *= alpha0;
      o_acc[nt][2] *= alpha1; o_acc[nt][3] *= alpha1;
    }

    __syncwarp();
    {
      const int ld_r = lane & 15;
      const int ld_c = (lane >> 4) << 3;
#pragma unroll
      for (int nt = 0; nt < 32; nt += 2) {
        uint32_t r0, r1, r2, r3;
        aiko_ldmatrix_x4_trans(r0, r1, r2, r3, sKV_w + ld_r * kMqaLd + nt * 8 + ld_c);
        uint32_t bf0[2] = {r0, r1};
        uint32_t bf1[2] = {r2, r3};
        mma_m16n8k16_bf16(o_acc[nt], pf, bf0, o_acc[nt]);
        mma_m16n8k16_bf16(o_acc[nt + 1], pf, bf1, o_acc[nt + 1]);
      }
    }
    __syncwarp();
  }

  __shared__ float s_m[4][16];
  __shared__ float s_l[4][16];
  __syncthreads();
  if (tid_g == 0) {
    s_m[warp][gid] = m_row0;
    s_l[warp][gid] = l_row0;
    s_m[warp][gid + 8] = m_row1;
    s_l[warp][gid + 8] = l_row1;
  }
  __syncthreads();

  float* s_o = reinterpret_cast<float*>(smem);
  for (int hhalf = 0; hhalf < 2; ++hhalf) {
#pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
      float* p = s_o + (warp * 8 + gid) * 256 + nt * 8 + tid_g * 2;
      p[0] = (hhalf == 0) ? o_acc[nt][0] : o_acc[nt][2];
      p[1] = (hhalf == 0) ? o_acc[nt][1] : o_acc[nt][3];
    }
    __syncthreads();
    for (int idx = tid; idx < 8 * 256; idx += 128) {
      const int rh = idx >> 8;
      const int d = idx & 255;
      const int hh = hhalf * 8 + rh;
      if (hh < H) {
        const float mg = fmaxf(fmaxf(s_m[0][hh], s_m[1][hh]), fmaxf(s_m[2][hh], s_m[3][hh]));
        float num = 0.0f, den = 0.0f;
        if (mg > -INFINITY) {
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            if (s_l[w][hh] > 0.0f) {
              const float sc = exp2f(s_m[w][hh] - mg);
              num = fmaf(s_o[(w * 8 + rh) * 256 + d], sc, num);
              den = fmaf(s_l[w][hh], sc, den);
            }
          }
        }
        out[(static_cast<int64_t>(tok) * H + hh) * 256 + d] =
            __float2bfloat16_rn(den > 0.0f ? (num / den) : 0.0f);
      }
    }
    __syncthreads();
  }
}

__global__ void stage_batch_draft0_from_dev_kernel(
    int32_t* __restrict__ verify_ids_i32,
    const int32_t* __restrict__ dev_b_cnt_or_null,
    int32_t* __restrict__ mtp_ids_i32,
    const int64_t* __restrict__ out_draft_tok_i64,
    int32_t b_cnt, int32_t stride) {
  const int32_t b = threadIdx.x;
  const int32_t n = (dev_b_cnt_or_null != nullptr) ? *dev_b_cnt_or_null : b_cnt;
  if (b >= n) return;
  const int32_t tok = static_cast<int32_t>(out_draft_tok_i64[b]);
  if (verify_ids_i32 != nullptr) verify_ids_i32[b * stride + 1] = tok;
  if (mtp_ids_i32 != nullptr) mtp_ids_i32[b] = tok;
}

}  // namespace

extern "C" {

AIKO_API int32_t aiko_gather_rows_bf16(
    void* out_bf16, const void* src_bf16, const int32_t* row_indices,
    int32_t num_rows, int32_t dim, uint64_t stream) {
  if (num_rows <= 0 || dim <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  if ((dim & 7) == 0) {
    gather_rows_bf16_vec8_kernel<<<num_rows, 256, 0, st>>>(
        static_cast<uint4*>(out_bf16), static_cast<const uint4*>(src_bf16),
        row_indices, dim >> 3);
  } else {
    gather_rows_bf16_scalar_kernel<<<num_rows, 256, 0, st>>>(
        static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(src_bf16),
        row_indices, dim);
  }
  return check_cuda(cudaGetLastError(), "gather_rows_bf16");
}

AIKO_API int32_t aiko_set_mqa_splits_override(int32_t splits) {
  g_mqa_splits_override = (splits <= 0) ? 0 : std::min(splits, kMqaMaxSplits);
  return 0;
}

AIKO_API int32_t aiko_sparse_mqa_fp8_decode_paged(
    void* out_bf16, const void* q_bf16, const uint8_t* kv_528b,
    const int32_t* tok_seq_ids, const int32_t* dev_pos_arr,
    const int32_t* block_tables, int32_t max_blocks_per_seq,
    const int32_t* topk_indices_or_null, int32_t index_topk,
    int32_t M, int32_t H, float sm_scale, uint64_t stream) {
  if (M <= 0 || H <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  const bool sparse = (topk_indices_or_null != nullptr && index_topk > 0);
  if (!mqa_force_scalar() && H <= 16) {
    if (sparse) {
      return launch_mqa_mma_dispatch<true, true, true>(
          out_bf16, q_bf16, kv_528b, nullptr, tok_seq_ids, dev_pos_arr,
          block_tables, max_blocks_per_seq, topk_indices_or_null, index_topk,
          M, H, sm_scale, st);
    } else {
      return launch_mqa_mma_dispatch<true, true, false>(
          out_bf16, q_bf16, kv_528b, nullptr, tok_seq_ids, dev_pos_arr,
          block_tables, max_blocks_per_seq, nullptr, 0,
          M, H, sm_scale, st);
    }
  }
  float sm_log2 = sm_scale * 1.4426950408889634f;
  dim3 grid(H, M);
  if (sparse) {
    sparse_mqa_fp8_decode_paged_kernel<true><<<grid, 256, 0, st>>>(
        static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(q_bf16),
        kv_528b, tok_seq_ids, dev_pos_arr, block_tables, max_blocks_per_seq,
        topk_indices_or_null, index_topk, M, H, sm_log2);
  } else {
    sparse_mqa_fp8_decode_paged_kernel<false><<<grid, 256, 0, st>>>(
        static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(q_bf16),
        kv_528b, tok_seq_ids, dev_pos_arr, block_tables, max_blocks_per_seq,
        nullptr, 0, M, H, sm_log2);
  }
  return check_cuda(cudaGetLastError(), "sparse_mqa_fp8_decode_paged");
}

AIKO_API int32_t aiko_mqa_bf16_decode_paged(
    void* out_bf16, const void* q_bf16, const void* kv_bf16_512,
    const int32_t* tok_seq_ids, const int32_t* dev_pos_arr,
    const int32_t* block_tables, int32_t max_blocks_per_seq,
    const int32_t* topk_indices_or_null, int32_t index_topk,
    int32_t M, int32_t H, float sm_scale, uint64_t stream) {
  if (M <= 0 || H <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  const bool sparse = (topk_indices_or_null != nullptr && index_topk > 0);
  if (!mqa_force_scalar() && H <= 16) {
    if (sparse) {
      return launch_mqa_mma_dispatch<false, true, true>(
          out_bf16, q_bf16, nullptr, kv_bf16_512, tok_seq_ids, dev_pos_arr,
          block_tables, max_blocks_per_seq, topk_indices_or_null, index_topk,
          M, H, sm_scale, st);
    } else {
      return launch_mqa_mma_dispatch<false, true, false>(
          out_bf16, q_bf16, nullptr, kv_bf16_512, tok_seq_ids, dev_pos_arr,
          block_tables, max_blocks_per_seq, nullptr, 0,
          M, H, sm_scale, st);
    }
  }
  float sm_log2 = sm_scale * 1.4426950408889634f;
  dim3 grid(H, M);
  if (sparse) {
    mqa_bf16_decode_paged_kernel<true><<<grid, 256, 0, st>>>(
        static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(q_bf16),
        static_cast<const __nv_bfloat16*>(kv_bf16_512), tok_seq_ids, dev_pos_arr,
        block_tables, max_blocks_per_seq, topk_indices_or_null, index_topk, M, H, sm_log2);
  } else {
    mqa_bf16_decode_paged_kernel<false><<<grid, 256, 0, st>>>(
        static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(q_bf16),
        static_cast<const __nv_bfloat16*>(kv_bf16_512), tok_seq_ids, dev_pos_arr,
        block_tables, max_blocks_per_seq, nullptr, 0, M, H, sm_log2);
  }
  return check_cuda(cudaGetLastError(), "mqa_bf16_decode_paged");
}

AIKO_API int32_t aiko_kv_dequant_fp8_to_bf16_paged(
    void* out_bf16_512, const uint8_t* kv_528b,
    const int32_t* block_table, int32_t seq_kv, uint64_t stream) {
  if (seq_kv <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  kv_dequant_fp8_to_bf16_paged_kernel<<<seq_kv, 128, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_bf16_512), kv_528b, block_table, seq_kv);
  return check_cuda(cudaGetLastError(), "kv_dequant_fp8_to_bf16_paged");
}

AIKO_API int32_t aiko_indexer_mqa_logits_paged(
    float* out_scores, const uint8_t* q_fp8, const float* weights_f32,
    const uint8_t* idx_k_cache_132b, const int32_t* tok_seq_ids,
    const int32_t* row_ends, const int32_t* block_tables,
    int32_t max_blocks_per_seq, int32_t num_tokens, int32_t score_stride,
    uint64_t stream) {
  if (num_tokens <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  static int force_scalar = -1;
  if (force_scalar < 0) {
    const char* env = std::getenv("AIKO_INDEXER_SCALAR");
    force_scalar = (env != nullptr && env[0] == '1') ? 1 : 0;
  }
  if (!force_scalar && g_sm_arch >= 89) {
    const int32_t q_blocks = (num_tokens + 15) / 16;
    const int32_t k_splits = (score_stride >= 512 && q_blocks < 192)
        ? std::min<int32_t>(64, std::max<int32_t>(1, 192 / q_blocks))
        : 1;
    indexer_mqa_logits_paged_mma_kernel<<<dim3(q_blocks, k_splits), 128, 0, st>>>(
        out_scores, q_fp8, weights_f32, idx_k_cache_132b, tok_seq_ids,
        row_ends, block_tables, max_blocks_per_seq, num_tokens, score_stride);
    return check_cuda(cudaGetLastError(), "indexer_mqa_logits_paged_mma");
  }
  int32_t k_splits = (num_tokens < 16 && score_stride >= 1024)
      ? std::min<int32_t>(64, std::max<int32_t>(1, 160 / num_tokens))
      : 1;
  indexer_mqa_logits_paged_kernel<<<dim3(num_tokens, k_splits), 256, 0, st>>>(
      out_scores, q_fp8, weights_f32, idx_k_cache_132b, tok_seq_ids,
      row_ends, block_tables, max_blocks_per_seq, num_tokens, score_stride);
  return check_cuda(cudaGetLastError(), "indexer_mqa_logits_paged");
}

AIKO_API int32_t aiko_mtp_advance_draft_slot_batched(
    int32_t* mtp_ids_i32, int32_t* mtp_pos_i32, int32_t* mtp_slots_i32,
    int32_t* verify_ids_i32, int64_t* draft_pos_i64, int64_t* draft_step_i64,
    const int64_t* out_draft_tok_i64, const int32_t* block_tables,
    int32_t max_blocks_per_seq, int32_t num_seqs, int32_t verify_stride,
    int32_t step_idx, uint64_t stream) {
  if (num_seqs <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  int32_t threads = (num_seqs < 32) ? 32 : ((num_seqs + 31) & ~31);
  if (threads > 1024) threads = 1024;
  mtp_advance_draft_slot_batched_kernel<<<1, threads, 0, st>>>(
      mtp_ids_i32, mtp_pos_i32, mtp_slots_i32, verify_ids_i32,
      draft_pos_i64, draft_step_i64, out_draft_tok_i64, block_tables,
      max_blocks_per_seq, num_seqs, verify_stride, step_idx);
  return check_cuda(cudaGetLastError(), "mtp_advance_draft_slot_batched");
}

AIKO_API int32_t aiko_stage_batch_draft0_from_dev(
    int32_t* verify_ids_i32, const int32_t* dev_b_cnt_or_null, int32_t* mtp_ids_i32,
    const int64_t* out_draft_tok_i64, int32_t b_cnt, int32_t stride,
    uint64_t stream) {
  if (b_cnt <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  int32_t threads = (b_cnt < 32) ? 32 : ((b_cnt + 31) & ~31);
  if (threads > 1024) threads = 1024;
  stage_batch_draft0_from_dev_kernel<<<1, threads, 0, st>>>(
      verify_ids_i32, dev_b_cnt_or_null, mtp_ids_i32, out_draft_tok_i64, b_cnt, stride);
  return check_cuda(cudaGetLastError(), "stage_batch_draft0_from_dev");
}

}  // extern "C"

namespace {

__global__ void __launch_bounds__(256)
prompt_logprobs_topk_f32_kernel(
    float* __restrict__ out_target_lp,
    int32_t* __restrict__ out_target_rank,
    int32_t* __restrict__ out_top_ids,
    float* __restrict__ out_top_lps,
    const float* __restrict__ logits_f32,
    const int32_t* __restrict__ target_ids,
    int32_t V, int32_t top_k) {
  const int32_t r = blockIdx.x;
  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const float* row = logits_f32 + static_cast<int64_t>(r) * V;
  const int32_t tv = target_ids[r];
  const float t_logit = (tv >= 0 && tv < V) ? row[tv] : -FLT_MAX;

  // Pass 1: exact row max.
  float mx = -FLT_MAX;
  for (int32_t v = tid; v < V; v += 256) {
    float z = row[v];
    if (z > mx) mx = z;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  }
  __shared__ float s_f[8];
  __shared__ double s_d[8];
  __shared__ int32_t s_i[8];
  __shared__ int32_t s_t[8];
  if (lane == 0) s_f[warp] = mx;
  __syncthreads();
  float row_max = s_f[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) row_max = fmaxf(row_max, s_f[w]);

  // Pass 2: FP64 sum_exp + exact target rank (ties broken by lower token id).
  double sum_exp = 0.0;
  int32_t greater = 0;
  for (int32_t v = tid; v < V; v += 256) {
    float z = row[v];
    if (isfinite(z)) {
      sum_exp += exp(static_cast<double>(z - row_max));
    }
    if (z > t_logit || (z == t_logit && v < tv)) {
      greater += 1;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum_exp += __shfl_xor_sync(0xffffffffu, sum_exp, off);
    greater += __shfl_xor_sync(0xffffffffu, greater, off);
  }
  if (lane == 0) {
    s_d[warp] = sum_exp;
    s_i[warp] = greater;
  }
  __syncthreads();
  double total_exp = 0.0;
  int32_t total_greater = 0;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    total_exp += s_d[w];
    total_greater += s_i[w];
  }
  const float lse = row_max + static_cast<float>(log(fmax(total_exp, 1e-300)));
  if (tid == 0) {
    out_target_lp[r] = t_logit - lse;
    out_target_rank[r] = 1 + total_greater;
  }

  // Pass 3: thread-local top-K (K <= 20) + K-round exact block argmax merge.
  if (top_k <= 0) return;
  const int32_t k = (top_k > 20) ? 20 : top_k;
  float lv[20];
  int32_t li[20];
  int32_t cnt = 0;
  for (int32_t j = 0; j < k; ++j) {
    lv[j] = -FLT_MAX;
    li[j] = -1;
  }
  for (int32_t v = tid; v < V; v += 256) {
    float z = row[v];
    if (cnt < k || z > lv[k - 1] || (z == lv[k - 1] && v < li[k - 1])) {
      int32_t pos = (cnt < k) ? cnt++ : (k - 1);
      while (pos > 0 && (z > lv[pos - 1] || (z == lv[pos - 1] && v < li[pos - 1]))) {
        lv[pos] = lv[pos - 1];
        li[pos] = li[pos - 1];
        --pos;
      }
      lv[pos] = z;
      li[pos] = v;
    }
  }
  int32_t ptr = 0;
  for (int32_t out_j = 0; out_j < k; ++out_j) {
    float bv = (ptr < cnt) ? lv[ptr] : -FLT_MAX;
    int32_t bi = (ptr < cnt) ? li[ptr] : -1;
    int32_t bt = tid;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
      int32_t ot = __shfl_xor_sync(0xffffffffu, bt, off);
      if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
        bv = ov;
        bi = oi;
        bt = ot;
      }
    }
    if (lane == 0) {
      s_f[warp] = bv;
      s_i[warp] = bi;
      s_t[warp] = bt;
    }
    __syncthreads();
    float fv = s_f[0];
    int32_t fi = s_i[0];
    int32_t ft = s_t[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      int32_t oi = s_i[w];
      float ov = s_f[w];
      if (oi >= 0 && (fi < 0 || ov > fv || (ov == fv && oi < fi))) {
        fv = ov;
        fi = oi;
        ft = s_t[w];
      }
    }
    if (tid == ft && ptr < cnt) {
      ptr += 1;
    }
    if (tid == 0) {
      out_top_ids[static_cast<int64_t>(r) * k + out_j] = fi;
      out_top_lps[static_cast<int64_t>(r) * k + out_j] = fv - lse;
    }
    __syncthreads();
  }
}

__global__ void pixtral_rope_2d_bf16_kernel(
    __nv_bfloat16* __restrict__ q_bf16,
    __nv_bfloat16* __restrict__ k_bf16,
    const float* __restrict__ freqs_cos_sin,
    int32_t N, int32_t H, int32_t D) {
  const int32_t half_d = D >> 1;
  const int64_t total = static_cast<int64_t>(N) * H * half_d;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int32_t d = static_cast<int32_t>(idx % half_d);
  const int32_t n = static_cast<int32_t>(idx / (static_cast<int64_t>(H) * half_d));
  const int64_t f_off = (static_cast<int64_t>(n) * half_d + d) * 2;
  const float cos_v = freqs_cos_sin[f_off];
  const float sin_v = freqs_cos_sin[f_off + 1];
  const int64_t base = idx * 2;
  float qr = __bfloat162float(q_bf16[base]);
  float qi = __bfloat162float(q_bf16[base + 1]);
  q_bf16[base] = __float2bfloat16(qr * cos_v - qi * sin_v);
  q_bf16[base + 1] = __float2bfloat16(qr * sin_v + qi * cos_v);
  float kr = __bfloat162float(k_bf16[base]);
  float ki = __bfloat162float(k_bf16[base + 1]);
  k_bf16[base] = __float2bfloat16(kr * cos_v - ki * sin_v);
  k_bf16[base + 1] = __float2bfloat16(kr * sin_v + ki * cos_v);
}

__global__ void __launch_bounds__(128)
pixtral_attn_bf16_kernel(
    __nv_bfloat16* __restrict__ out_bf16,
    const __nv_bfloat16* __restrict__ q_bf16,
    const __nv_bfloat16* __restrict__ k_bf16,
    const __nv_bfloat16* __restrict__ v_bf16,
    const int32_t* __restrict__ cu_seqlens,
    int32_t num_imgs, int32_t H, int32_t D, float scale) {
  const int32_t row = blockIdx.x;
  const int32_t head = blockIdx.y;
  const int32_t d = threadIdx.x;
  if (d >= D) return;
  int32_t start = 0;
  int32_t end = 0;
  for (int32_t img = 0; img < num_imgs; ++img) {
    int32_t s = cu_seqlens[img];
    int32_t e = cu_seqlens[img + 1];
    if (row >= s && row < e) {
      start = s;
      end = e;
      break;
    }
  }
  const int64_t row_stride = static_cast<int64_t>(H) * D;
  const float q_d = __bfloat162float(q_bf16[static_cast<int64_t>(row) * row_stride + head * D + d]);
  float m_val = -FLT_MAX;
  float l_val = 0.0f;
  float acc = 0.0f;
  const int32_t warp = d >> 5;
  const int32_t lane = d & 31;
  const int32_t n_warps = (D + 31) >> 5;
  __shared__ float s_dot[8];
  for (int32_t j = start; j < end; ++j) {
    const int64_t kv_base = static_cast<int64_t>(j) * row_stride + head * D;
    float p = q_d * __bfloat162float(k_bf16[kv_base + d]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      p += __shfl_xor_sync(0xffffffffu, p, off);
    }
    if (lane == 0) s_dot[warp] = p;
    __syncthreads();
    float dot = 0.0f;
    for (int w = 0; w < n_warps; ++w) dot += s_dot[w];
    const float sc = dot * scale;
    const float m_new = fmaxf(m_val, sc);
    const float alpha = __expf(m_val - m_new);
    const float beta = __expf(sc - m_new);
    l_val = l_val * alpha + beta;
    acc = acc * alpha + beta * __bfloat162float(v_bf16[kv_base + d]);
    m_val = m_new;
    __syncthreads();
  }
  out_bf16[static_cast<int64_t>(row) * row_stride + head * D + d] =
      __float2bfloat16(acc / fmaxf(l_val, 1e-12f));
}

__global__ void pixtral_silu_mul_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    int64_t n) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  float g = __bfloat162float(gate[idx]);
  float u = __bfloat162float(up[idx]);
  out[idx] = __float2bfloat16((g / (1.0f + __expf(-g))) * u);
}

__global__ void pixtral_gelu_tanh_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ in_p,
    int64_t n) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const float x = __bfloat162float(in_p[idx]);
  const float k_sqrt_2_pi = 0.7978845608f;
  const float t = tanhf(k_sqrt_2_pi * (x + 0.044715f * x * x * x));
  out[idx] = __float2bfloat16(0.5f * x * (1.0f + t));
}

__global__ void scatter_mm_embeds_bf16_kernel(
    __nv_bfloat16* __restrict__ streams_bf16,
    const __nv_bfloat16* __restrict__ mm_embeds_bf16,
    const int32_t* __restrict__ tok_indices,
    int32_t n_mm, int32_t dim, int32_t num_streams) {
  const int32_t i = blockIdx.x;
  if (i >= n_mm) return;
  const int32_t tok = tok_indices[i];
  const __nv_bfloat16* src = mm_embeds_bf16 + static_cast<int64_t>(i) * dim;
  __nv_bfloat16* dst = streams_bf16 + static_cast<int64_t>(tok) * dim * num_streams;
  for (int32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    const __nv_bfloat16 v = src[d];
    for (int32_t s = 0; s < num_streams; ++s) {
      dst[s * dim + d] = v;
    }
  }
}

}  // namespace

extern "C" {

AIKO_API int32_t aiko_prompt_logprobs_topk_f32(
    float* out_target_lp, int32_t* out_target_rank,
    int32_t* out_top_ids, float* out_top_lps,
    const float* logits_f32, const int32_t* target_ids,
    int32_t B, int32_t V, int32_t top_k, uint64_t stream) {
  if (B <= 0 || V <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  prompt_logprobs_topk_f32_kernel<<<B, 256, 0, st>>>(
      out_target_lp, out_target_rank, out_top_ids, out_top_lps,
      logits_f32, target_ids, V, top_k);
  return check_cuda(cudaGetLastError(), "prompt_logprobs_topk_f32");
}

AIKO_API int32_t aiko_pixtral_rope_2d_bf16(
    void* q_bf16, void* k_bf16, const float* freqs_cos_sin,
    int32_t N, int32_t H, int32_t D, uint64_t stream) {
  if (N <= 0 || H <= 0 || D <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  int64_t total = static_cast<int64_t>(N) * H * (D >> 1);
  int32_t blocks = static_cast<int32_t>((total + 255) / 256);
  pixtral_rope_2d_bf16_kernel<<<blocks, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(q_bf16),
      static_cast<__nv_bfloat16*>(k_bf16),
      freqs_cos_sin, N, H, D);
  return check_cuda(cudaGetLastError(), "pixtral_rope_2d_bf16");
}

AIKO_API int32_t aiko_pixtral_attn_bf16(
    void* out_bf16, const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const int32_t* cu_seqlens, int32_t num_imgs, int32_t H, int32_t D, float scale,
    uint64_t stream) {
  if (num_imgs <= 0 || H <= 0 || D <= 0 || D > 128) return set_err(1, "pixtral_attn_bf16: bad dims");
  int32_t n_total = 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  // Caller provides total rows via grid launch helper? Read cu_seqlens[num_imgs] safely on host if needed:
  cudaError_t ce = cudaMemcpyAsync(&n_total, cu_seqlens + num_imgs, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
  if (ce != cudaSuccess) return check_cuda(ce, "pixtral_attn_bf16_len");
  ce = cudaStreamSynchronize(st);
  if (ce != cudaSuccess) return check_cuda(ce, "pixtral_attn_bf16_sync");
  if (n_total <= 0) return 0;
  dim3 grid(n_total, H);
  pixtral_attn_bf16_kernel<<<grid, D, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_bf16),
      static_cast<const __nv_bfloat16*>(q_bf16),
      static_cast<const __nv_bfloat16*>(k_bf16),
      static_cast<const __nv_bfloat16*>(v_bf16),
      cu_seqlens, num_imgs, H, D, scale);
  return check_cuda(cudaGetLastError(), "pixtral_attn_bf16");
}

AIKO_API int32_t aiko_pixtral_silu_mul_bf16(
    void* out_bf16, const void* gate_bf16, const void* up_bf16,
    int64_t n, uint64_t stream) {
  if (n <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  int32_t blocks = static_cast<int32_t>((n + 255) / 256);
  pixtral_silu_mul_bf16_kernel<<<blocks, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_bf16),
      static_cast<const __nv_bfloat16*>(gate_bf16),
      static_cast<const __nv_bfloat16*>(up_bf16), n);
  return check_cuda(cudaGetLastError(), "pixtral_silu_mul_bf16");
}

AIKO_API int32_t aiko_pixtral_gelu_tanh_bf16(
    void* out_bf16, const void* in_bf16, int64_t n, uint64_t stream) {
  if (n <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  int32_t blocks = static_cast<int32_t>((n + 255) / 256);
  pixtral_gelu_tanh_bf16_kernel<<<blocks, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_bf16),
      static_cast<const __nv_bfloat16*>(in_bf16), n);
  return check_cuda(cudaGetLastError(), "pixtral_gelu_tanh_bf16");
}

AIKO_API int32_t aiko_scatter_mm_embeds_bf16(
    void* streams_bf16, const void* mm_embeds_bf16, const int32_t* tok_indices,
    int32_t n_mm, int32_t dim, int32_t num_streams, uint64_t stream) {
  if (n_mm <= 0 || dim <= 0 || num_streams <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  scatter_mm_embeds_bf16_kernel<<<n_mm, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(streams_bf16),
      static_cast<const __nv_bfloat16*>(mm_embeds_bf16),
      tok_indices, n_mm, dim, num_streams);
  return check_cuda(cudaGetLastError(), "scatter_mm_embeds_bf16");
}

/* Vectorized KVBM block gather/scatter (cutile-kernels/tileir/kvbm.rs pattern).
 * Compacts scattered paged KV blocks into a contiguous DMA buffer (or vice versa)
 * in a single kernel launch using 16B uint4 coalesced loads/stores. */
__global__ void __launch_bounds__(256)
kvbm_transfer_blocks_kernel(
    uint8_t* __restrict__ staging_contiguous,
    uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ block_ids,
    int32_t num_blocks,
    int64_t block_bytes,
    int32_t to_staging) {
  const int32_t bi = static_cast<int32_t>(blockIdx.x);
  if (bi >= num_blocks) return;
  const int32_t phys = block_ids[bi];
  if (phys < 0) return;
  uint8_t* stage_blk = staging_contiguous + static_cast<int64_t>(bi) * block_bytes;
  uint8_t* pool_blk = kv_pool + static_cast<int64_t>(phys) * block_bytes;
  const uint8_t* src = to_staging ? pool_blk : stage_blk;
  uint8_t* dst = to_staging ? stage_blk : pool_blk;

  if ((block_bytes & 15) == 0 &&
      ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15) == 0) {
    const int64_t n_vec = block_bytes >> 4;
    const uint4* __restrict__ src_v = reinterpret_cast<const uint4*>(src);
    uint4* __restrict__ dst_v = reinterpret_cast<uint4*>(dst);
    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < n_vec; i += 256) {
      dst_v[i] = src_v[i];
    }
  } else {
    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < block_bytes; i += 256) {
      dst[i] = src[i];
    }
  }
}

AIKO_API int32_t aiko_kvbm_transfer_blocks(
    void* staging_contiguous, void* kv_pool,
    const int32_t* block_ids, int32_t num_blocks,
    int64_t block_bytes, int32_t to_staging, uint64_t stream) {
  if (num_blocks <= 0 || block_bytes <= 0) return 0;
  if (staging_contiguous == nullptr || kv_pool == nullptr || block_ids == nullptr) {
    return set_err(1, "kvbm_transfer_blocks: null pointer");
  }
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  kvbm_transfer_blocks_kernel<<<num_blocks, 256, 0, st>>>(
      static_cast<uint8_t*>(staging_contiguous),
      static_cast<uint8_t*>(kv_pool),
      block_ids, num_blocks, block_bytes, to_staging);
  return check_cuda(cudaGetLastError(), "kvbm_transfer_blocks");
}

}  // extern "C"

/* ============================================================================
 * 100% Lossless INT6-g64 Cauchy-Schwarz Screened LM Head for Top-K, min_p,
 * and DFlash-2 Block Verify (Qwen4 V=248320 H=2048 & NemoChonk V=131072 H=3072)
 * ============================================================================ */
extern "C" int32_t aiko_topk_f32_batched_ws(
    void* out_ids, void* out_vals,
    void* ws_part_ids, void* ws_part_vals,
    const void* logits, int32_t rows, int32_t vocab, int32_t top_k, uint64_t stream);

namespace {

__device__ __forceinline__ uint64_t scr_splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

__device__ __forceinline__ float scr_df_u01(uint64_t seed, int64_t pos, int32_t step, int32_t idx) {
  uint64_t h = seed ^ (static_cast<uint64_t>(pos) * 0xd6e8feb86659fd93ULL) ^
               (static_cast<uint64_t>(step) * 0xa24baed4963ee407ULL) ^
               (static_cast<uint64_t>(idx) * 0x9fb21c651e98df25ULL);
  uint64_t r = scr_splitmix64(h);
  return static_cast<float>((static_cast<double>(r >> 11) + 0.5) * (1.0 / 9007199254740992.0));
}

__global__ void __launch_bounds__(256)
screen_int6_prep_rows_kernel(
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ x_norm_out,
    uint32_t* __restrict__ max_lb_u32,
    uint32_t* __restrict__ cand_cnt,
    int32_t M, int32_t H) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const __nv_bfloat16* row = x + static_cast<int64_t>(m) * H;
  float sq = 0.0f;
  const int32_t h_u4 = H >> 3;
  const uint4* r4 = reinterpret_cast<const uint4*>(row);
  for (int32_t i = tid; i < h_u4; i += 256) {
    uint4 v = r4[i];
    float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    sq = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, sq));
    sq = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, sq));
    sq = fmaf(a2.x, a2.x, fmaf(a2.y, a2.y, sq));
    sq = fmaf(a3.x, a3.x, fmaf(a3.y, a3.y, sq));
  }
  sq = vllm::basalt_sm120::warp_reduce_sum(sq);
  __shared__ float sm[8];
  if ((tid & 31) == 0) sm[tid >> 5] = sq;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += sm[w];
    x_norm_out[m] = sqrtf(tot);
    max_lb_u32[m] = vllm::basalt_lmhead::float_to_ordered_u32(-FLT_MAX);
    cand_cnt[m] = 0u;
  }
}

template <int TILE_M, bool WRITE_LB, bool USE_SMEM_X>
__global__ void __launch_bounds__(256)
screen_int6_pass1_topk_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_q6_lo,
    const uint8_t* __restrict__ w_q6_hi,
    const __half* __restrict__ w_scale_g64,
    const float* __restrict__ w_res_norm,
    const float* __restrict__ x_norm_ptr,
    uint32_t* __restrict__ max_lb_u32,
    float* __restrict__ ub_buf,
    float* __restrict__ lb_buf,
    int32_t M, int32_t V, int32_t H) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int m0 = static_cast<int>(blockIdx.y) * TILE_M;
  if (m0 >= M) return;

  const int num_g = H >> 6;
  const int half_h = H >> 1;
  const int qtr_h = H >> 2;
  const int h_u4 = H >> 3;
  extern __shared__ uint4 smem_x_topk[];
  if constexpr (USE_SMEM_X) {
#pragma unroll
    for (int tm = 0; tm < TILE_M; ++tm) {
      if (m0 + tm < M) {
        const uint4* src = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m0 + tm) * H);
        uint4* dst = smem_x_topk + tm * h_u4;
        for (int idx = threadIdx.x; idx < h_u4; idx += 256) {
          dst[idx] = src[idx];
        }
      }
    }
    __syncthreads();
  }

  float xn[TILE_M];
  float local_max_lb[TILE_M];
#pragma unroll
  for (int tm = 0; tm < TILE_M; ++tm) {
    xn[tm] = (m0 + tm < M) ? x_norm_ptr[m0 + tm] : 0.0f;
    local_max_lb[tm] = -FLT_MAX;
  }

  const int total_warps = static_cast<int>(gridDim.x) * 8;
  const int global_warp = static_cast<int>(blockIdx.x) * 8 + warp;

  for (int v = global_warp; v < V; v += total_warps) {
    const uint8_t* lo_row = w_q6_lo + static_cast<int64_t>(v) * half_h;
    const uint8_t* hi_row = w_q6_hi + static_cast<int64_t>(v) * qtr_h;
    const __half* s_row = w_scale_g64 + static_cast<int64_t>(v) * num_g;
    float est[TILE_M];
#pragma unroll
    for (int tm = 0; tm < TILE_M; ++tm) est[tm] = 0.0f;

    for (int k = lane * 32; k < H; k += 1024) {
      uint4 lo_v = vllm::pdl::ld_global_cs_u4(reinterpret_cast<const uint4*>(lo_row + (k >> 1)));
      uint2 hi_v = vllm::basalt_lmhead::ld_global_cs_u2_lmh(
          reinterpret_cast<const uint2*>(hi_row + (k >> 2)));
      const float sc = __half2float(__ldg(s_row + (k >> 6)));
      const uint8_t* lo_b = reinterpret_cast<const uint8_t*>(&lo_v);
      const uint8_t* hi_b = reinterpret_cast<const uint8_t*>(&hi_v);
      const int u4_off = k >> 3;

      float dot0[TILE_M];
      float dot1[TILE_M];
#pragma unroll
      for (int tm = 0; tm < TILE_M; ++tm) {
        dot0[tm] = 0.0f;
        dot1[tm] = 0.0f;
      }

#pragma unroll
      for (int q_idx = 0; q_idx < 4; ++q_idx) {
        const int b0 = lo_b[q_idx * 4 + 0];
        const int b1 = lo_b[q_idx * 4 + 1];
        const int b2 = lo_b[q_idx * 4 + 2];
        const int b3 = lo_b[q_idx * 4 + 3];
        const int h0 = hi_b[q_idx * 2 + 0];
        const int h1 = hi_b[q_idx * 2 + 1];
        const float w0 = static_cast<float>(((b0 & 0xF) | ((h0 & 0x3) << 4)) - 32);
        const float w1 = static_cast<float>(((b0 >> 4) | (((h0 >> 2) & 0x3) << 4)) - 32);
        const float w2 = static_cast<float>(((b1 & 0xF) | (((h0 >> 4) & 0x3) << 4)) - 32);
        const float w3 = static_cast<float>(((b1 >> 4) | (((h0 >> 6) & 0x3) << 4)) - 32);
        const float w4 = static_cast<float>(((b2 & 0xF) | ((h1 & 0x3) << 4)) - 32);
        const float w5 = static_cast<float>(((b2 >> 4) | (((h1 >> 2) & 0x3) << 4)) - 32);
        const float w6 = static_cast<float>(((b3 & 0xF) | (((h1 >> 4) & 0x3) << 4)) - 32);
        const float w7 = static_cast<float>(((b3 >> 4) | (((h1 >> 6) & 0x3) << 4)) - 32);
#pragma unroll
        for (int tm = 0; tm < TILE_M; ++tm) {
          if (m0 + tm < M) {
            uint4 xv;
            if constexpr (USE_SMEM_X) {
              xv = smem_x_topk[tm * h_u4 + u4_off + q_idx];
            } else {
              const uint4* x_row_u4 = reinterpret_cast<const uint4*>(
                  x + static_cast<int64_t>(m0 + tm) * H);
              xv = __ldg(x_row_u4 + u4_off + q_idx);
            }
            float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
            float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
            dot0[tm] = fmaf(w0, a0.x, fmaf(w1, a0.y, dot0[tm]));
            dot1[tm] = fmaf(w2, a1.x, fmaf(w3, a1.y, dot1[tm]));
            dot0[tm] = fmaf(w4, a2.x, fmaf(w5, a2.y, dot0[tm]));
            dot1[tm] = fmaf(w6, a3.x, fmaf(w7, a3.y, dot1[tm]));
          }
        }
      }
#pragma unroll
      for (int tm = 0; tm < TILE_M; ++tm) {
        est[tm] = fmaf(dot0[tm] + dot1[tm], sc, est[tm]);
      }
    }

    const float rn = w_res_norm[v];
#pragma unroll
    for (int tm = 0; tm < TILE_M; ++tm) {
      float d = vllm::basalt_sm120::warp_reduce_sum(est[tm]);
      if (lane == 0 && (m0 + tm < M)) {
        const float margin = xn[tm] * rn;
        const float lb = d - margin;
        const float ub = d + margin;
        const int64_t idx = static_cast<int64_t>(m0 + tm) * V + v;
        ub_buf[idx] = ub;
        if constexpr (WRITE_LB) {
          lb_buf[idx] = lb;
        } else {
          if (lb > local_max_lb[tm]) local_max_lb[tm] = lb;
        }
      }
    }
  }

  if constexpr (!WRITE_LB) {
    __shared__ float cta_lb[8][TILE_M];
    if (lane == 0) {
#pragma unroll
      for (int tm = 0; tm < TILE_M; ++tm) cta_lb[warp][tm] = local_max_lb[tm];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
      for (int tm = 0; tm < TILE_M; ++tm) {
        if (m0 + tm < M) {
          float best = -FLT_MAX;
#pragma unroll
          for (int i = 0; i < 8; ++i) best = fmaxf(best, cta_lb[i][tm]);
          atomicMax(&max_lb_u32[m0 + tm], vllm::basalt_lmhead::float_to_ordered_u32(best));
        }
      }
    }
  }
}

template <bool WRITE_LB>
static int32_t launch_screen_int6_pass1_topk(
    const __nv_bfloat16* x, const uint8_t* w_q6_lo, const uint8_t* w_q6_hi,
    const __half* w_scale_g64, const float* w_res_norm, const float* x_norm,
    uint32_t* max_lb_u32, float* ub_buf, float* lb_buf,
    int32_t M, int32_t V, int32_t H, cudaStream_t st) {
  const int grid_x = std::min((V + 7) / 8, 752);
#define LAUNCH_SI6_P1(TM) do { \
    dim3 g(grid_x, (M + (TM) - 1) / (TM)); \
    size_t sm = static_cast<size_t>(TM) * static_cast<size_t>(H) * sizeof(__nv_bfloat16); \
    if (sm <= 36864) { \
      screen_int6_pass1_topk_kernel<TM, WRITE_LB, true><<<g, 256, sm, st>>>( \
          x, w_q6_lo, w_q6_hi, w_scale_g64, w_res_norm, x_norm, max_lb_u32, ub_buf, lb_buf, M, V, H); \
    } else { \
      screen_int6_pass1_topk_kernel<TM, WRITE_LB, false><<<g, 256, 0, st>>>( \
          x, w_q6_lo, w_q6_hi, w_scale_g64, w_res_norm, x_norm, max_lb_u32, ub_buf, lb_buf, M, V, H); \
    } \
  } while (0)
  if (M == 1) LAUNCH_SI6_P1(1);
  else if (M == 2) LAUNCH_SI6_P1(2);
  else if (M <= 4) LAUNCH_SI6_P1(4);
  else LAUNCH_SI6_P1(8);
#undef LAUNCH_SI6_P1
  return check_cuda(cudaGetLastError(), "screen_int6_pass1_topk");
}

__global__ void __launch_bounds__(256)
screen_filter_stride_v_kernel(
    const float* __restrict__ ub_buf,
    const uint32_t* __restrict__ max_lb_u32,
    const float* __restrict__ kth_lb_vals_or_null,
    const int32_t* __restrict__ force_tok_or_null,
    uint32_t* __restrict__ cand_cnt,
    int32_t* __restrict__ cand_ids,
    int32_t M, int32_t V, int32_t K, float delta_thr, int32_t force_rows) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M) return;
  const float base_lb = (kth_lb_vals_or_null != nullptr && K > 1)
      ? kth_lb_vals_or_null[static_cast<int64_t>(m) * K + (K - 1)]
      : vllm::basalt_lmhead::ordered_u32_to_float(max_lb_u32[m]);
  const float thr = base_lb + delta_thr;
  const float* ub_row = ub_buf + static_cast<int64_t>(m) * V;
  int32_t* out_ids = cand_ids + static_cast<int64_t>(m) * V;
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t stride = static_cast<int32_t>(gridDim.x) * 256;
  for (int32_t v = idx; v < V; v += stride) {
    if (ub_row[v] >= thr) {
      uint32_t pos = atomicAdd(&cand_cnt[m], 1u);
      if (pos < static_cast<uint32_t>(V)) out_ids[pos] = v;
    }
  }
  if (idx == 0 && force_tok_or_null != nullptr && m < force_rows) {
    const int32_t ft = force_tok_or_null[m];
    if (ft >= 0 && ft < V && ub_row[ft] < thr) {
      uint32_t pos = atomicAdd(&cand_cnt[m], 1u);
      if (pos < static_cast<uint32_t>(V)) out_ids[pos] = ft;
    }
  }
}

__global__ void __launch_bounds__(256)
screen_refine_bf16_stride_v_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_bf16,
    const uint32_t* __restrict__ cand_cnt,
    const int32_t* __restrict__ cand_ids,
    float* __restrict__ cand_vals,
    int32_t M, int32_t V, int32_t H) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M) return;
  const uint32_t cnt = min(cand_cnt[m], static_cast<uint32_t>(V));
  if (cnt == 0u) return;
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t global_warp = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  const int32_t total_warps = static_cast<int32_t>(gridDim.x) * 8;
  const int32_t h_u4 = H >> 3;
  const uint4* x_row = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * H);
  const int32_t* ids_row = cand_ids + static_cast<int64_t>(m) * V;
  float* vals_row = cand_vals + static_cast<int64_t>(m) * V;

  for (uint32_t ci = static_cast<uint32_t>(global_warp); ci < cnt; ci += static_cast<uint32_t>(total_warps)) {
    const int32_t v = ids_row[ci];
    const uint4* w_row = reinterpret_cast<const uint4*>(w_bf16 + static_cast<int64_t>(v) * H);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int32_t i = lane; i < h_u4; i += 32) {
      uint4 xv = __ldg(x_row + i);
      uint4 wv = __ldg(w_row + i);
      float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
      float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
      float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
      float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
      float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
      float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
      float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
      float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
      acc0 = fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, acc0));
      acc1 = fmaf(a1.x, b1.x, fmaf(a1.y, b1.y, acc1));
      acc0 = fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, acc0));
      acc1 = fmaf(a3.x, b3.x, fmaf(a3.y, b3.y, acc1));
    }
    float dot = vllm::basalt_sm120::warp_reduce_sum(acc0 + acc1);
    if (lane == 0) vals_row[ci] = dot;
  }
}

__global__ void __launch_bounds__(256)
screen_extract_topk_kernel(
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    const uint32_t* __restrict__ cand_cnt,
    const int32_t* __restrict__ cand_ids,
    float* __restrict__ cand_vals,
    int32_t M, int32_t V, int32_t K) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const uint32_t cnt = min(cand_cnt[m], static_cast<uint32_t>(V));
  const int32_t* ids_row = cand_ids + static_cast<int64_t>(m) * V;
  float* vals_row = cand_vals + static_cast<int64_t>(m) * V;
  int32_t* dst_ids = out_ids + static_cast<int64_t>(m) * K;
  float* dst_vals = out_vals + static_cast<int64_t>(m) * K;

  __shared__ float s_v[8];
  __shared__ int32_t s_id[8];
  __shared__ int32_t s_ci[8];

  for (int32_t k = 0; k < K; ++k) {
    float bv = -FLT_MAX;
    int32_t bid = INT32_MAX;
    int32_t bci = -1;
    for (uint32_t ci = static_cast<uint32_t>(tid); ci < cnt; ci += 256u) {
      float v = vals_row[ci];
      if (v > -INFINITY) {
        int32_t id = ids_row[ci];
        if (bci < 0 || v > bv || (v == bv && id < bid)) {
          bv = v;
          bid = id;
          bci = static_cast<int32_t>(ci);
        }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      int32_t oid = __shfl_xor_sync(0xffffffffu, bid, off);
      int32_t oci = __shfl_xor_sync(0xffffffffu, bci, off);
      if (oci >= 0 && (bci < 0 || ov > bv || (ov == bv && oid < bid))) {
        bv = ov; bid = oid; bci = oci;
      }
    }
    if (lane == 0) {
      s_v[warp] = bv;
      s_id[warp] = bid;
      s_ci[warp] = bci;
    }
    __syncthreads();
    if (tid == 0) {
      float fv = -FLT_MAX;
      int32_t fid = 0;
      int32_t fci = -1;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        if (s_ci[w] >= 0 && (fci < 0 || s_v[w] > fv || (s_v[w] == fv && s_id[w] < fid))) {
          fv = s_v[w]; fid = s_id[w]; fci = s_ci[w];
        }
      }
      if (fci >= 0) {
        dst_ids[k] = fid;
        dst_vals[k] = fv;
        vals_row[fci] = -INFINITY;
      } else {
        dst_ids[k] = 0;
        dst_vals[k] = -1e30f;
      }
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(256)
screen_minp_to_filter_out_kernel(
    AikoSampleFilterOut* __restrict__ out_struct,
    const uint32_t* __restrict__ cand_cnt,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_vals,
    int32_t V, float inv_temp, float min_p_logit_cutoff) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const uint32_t cnt = min(cand_cnt[0], static_cast<uint32_t>(V));

  float bv = -FLT_MAX;
  int32_t bid = INT32_MAX;
  for (uint32_t ci = static_cast<uint32_t>(tid); ci < cnt; ci += 256u) {
    float v = cand_vals[ci];
    int32_t id = cand_ids[ci];
    if (v > bv || (v == bv && id < bid)) {
      bv = v;
      bid = id;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bv, off);
    int32_t oid = __shfl_xor_sync(0xffffffffu, bid, off);
    if (ov > bv || (ov == bv && oid < bid)) {
      bv = ov; bid = oid;
    }
  }
  __shared__ float s_v[8];
  __shared__ int32_t s_id[8];
  __shared__ float s_zmax;
  __shared__ uint32_t s_out_cnt;
  if (lane == 0) { s_v[warp] = bv; s_id[warp] = bid; }
  __syncthreads();
  if (tid == 0) {
    float fv = -FLT_MAX;
    int32_t fi = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w == 0 || s_v[w] > fv || (s_v[w] == fv && s_id[w] < fi)) {
        fv = s_v[w]; fi = s_id[w];
      }
    }
    s_zmax = fv;
    s_out_cnt = 0u;
    out_struct->max_logit = fv;
    out_struct->argmax = (cnt > 0u) ? fi : 0;
  }
  __syncthreads();

  const float zmax = s_zmax;
  for (uint32_t ci = static_cast<uint32_t>(tid); ci < cnt; ci += 256u) {
    float v = cand_vals[ci];
    if ((v - zmax) * inv_temp >= min_p_logit_cutoff) {
      uint32_t pos = atomicAdd(&s_out_cnt, 1u);
      if (pos < AIKO_SAMPLE_FILTER_MAX) {
        out_struct->ids[pos] = cand_ids[ci];
        out_struct->logits[pos] = v;
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
    uint32_t total = s_out_cnt;
    out_struct->count = (total > AIKO_SAMPLE_FILTER_MAX) ? AIKO_SAMPLE_FILTER_MAX : static_cast<int32_t>(total);
    out_struct->overflow = (total > AIKO_SAMPLE_FILTER_MAX) ? 1 : 0;
  }
}

__global__ void __launch_bounds__(256)
screen_dflash2_verify_cands_kernel(
    int32_t* __restrict__ out_emitted,
    int32_t* __restrict__ out_num_accepted,
    int32_t* __restrict__ out_total,
    const uint32_t* __restrict__ cand_cnt,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_vals,
    const int32_t* __restrict__ draft_tokens,
    const int32_t* __restrict__ draft_cand_cnt,
    const int32_t* __restrict__ draft_cand_ids,
    const float* __restrict__ draft_cand_probs,
    int32_t K, int32_t draft_stride, int32_t V,
    float temp, float min_p, uint64_t seed, int64_t base_pos) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const bool greedy = (temp <= 0.0f);
  const float inv_t = greedy ? 1.0f : (1.0f / temp);
  const float log_mp_t = (!greedy && min_p > 0.0f) ? (temp * logf(min_p)) : -1e30f;

  __shared__ float s_v[8];
  __shared__ int32_t s_id[8];
  __shared__ float s_zmax;
  __shared__ int32_t s_argmax;
  __shared__ float s_sum_p;
  __shared__ int32_t s_stop;
  __shared__ int32_t s_qcnt;
  __shared__ float s_zd;
  __shared__ float s_qd;
  __shared__ int32_t s_qids[64];
  __shared__ float s_qprobs[64];

  int32_t accepted = 0;
  for (int32_t s = 0; s <= K; ++s) {
    const uint32_t cnt = min(cand_cnt[s], static_cast<uint32_t>(V));
    const int32_t* ids_row = cand_ids + static_cast<int64_t>(s) * V;
    const float* vals_row = cand_vals + static_cast<int64_t>(s) * V;
    const int32_t d_tok = (s < K) ? draft_tokens[s] : -1;

    float bv = -FLT_MAX;
    int32_t bid = INT32_MAX;
    for (uint32_t ci = static_cast<uint32_t>(tid); ci < cnt; ci += 256u) {
      float z = vals_row[ci];
      int32_t id = ids_row[ci];
      if (z > bv || (z == bv && id < bid)) { bv = z; bid = id; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      int32_t oid = __shfl_xor_sync(0xffffffffu, bid, off);
      if (ov > bv || (ov == bv && oid < bid)) { bv = ov; bid = oid; }
    }
    if (lane == 0) { s_v[warp] = bv; s_id[warp] = bid; }
    __syncthreads();
    if (tid == 0) {
      float fv = -FLT_MAX;
      int32_t fi = 0;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        if (w == 0 || s_v[w] > fv || (s_v[w] == fv && s_id[w] < fi)) { fv = s_v[w]; fi = s_id[w]; }
      }
      s_zmax = fv;
      s_argmax = (cnt > 0u) ? fi : 0;
      s_stop = 0;
      if (greedy) {
        out_emitted[s] = s_argmax;
        if (!(s < K && s_argmax == d_tok)) {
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
    const float cutoff = (min_p > 0.0f) ? (zmax + log_mp_t) : -1e30f;
    if (tid == 0) s_zd = -1e30f;
    __syncthreads();
    float lsum = 0.0f;
    for (uint32_t ci = static_cast<uint32_t>(tid); ci < cnt; ci += 256u) {
      float z = vals_row[ci];
      int32_t id = ids_row[ci];
      if (id == d_tok) s_zd = z;
      if (z >= cutoff) lsum += expf((z - zmax) * inv_t);
    }
    lsum = vllm::basalt_sm120::warp_reduce_sum(lsum);
    if (lane == 0) s_v[warp] = lsum;
    __syncthreads();
    if (tid == 0) {
      float tot = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) tot += s_v[w];
      s_sum_p = (tot > 0.0f) ? tot : 1.0f;
    }
    __syncthreads();

    if (s < K) {
      if (tid == 0) {
        int32_t qc = draft_cand_cnt[s];
        if (qc < 0) qc = 0;
        if (qc > 64) qc = 64;
        if (qc > draft_stride) qc = draft_stride;
        s_qcnt = qc;
        s_qd = 0.0f;
      }
      __syncthreads();
      const int32_t qc = s_qcnt;
      for (int32_t j = tid; j < qc; j += 256) {
        int32_t cid = draft_cand_ids[static_cast<int64_t>(s) * draft_stride + j];
        float cpr = draft_cand_probs[static_cast<int64_t>(s) * draft_stride + j];
        s_qids[j] = cid;
        s_qprobs[j] = cpr;
        if (cid == d_tok) s_qd = cpr;
      }
      __syncthreads();
      if (tid == 0) {
        float pd = (s_zd >= cutoff) ? (expf((s_zd - zmax) * inv_t) / s_sum_p) : 0.0f;
        float qd = s_qd;
        float alpha = (pd > 0.0f && qd > 0.0f) ? fminf(1.0f, pd / qd) : 0.0f;
        float u = scr_df_u01(seed, base_pos + s, 0, 1);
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

    const int32_t qcnt = (s < K) ? s_qcnt : 0;
    const float inv_sum_p = 1.0f / s_sum_p;
    float best_g = -1e30f;
    int32_t best_id = 0;
    for (uint32_t ci = static_cast<uint32_t>(tid); ci < cnt; ci += 256u) {
      float z = vals_row[ci];
      if (z < cutoff) continue;
      int32_t id = ids_row[ci];
      float p = expf((z - zmax) * inv_t) * inv_sum_p;
      if (qcnt > 0) {
        float q = 0.0f;
        for (int32_t j = 0; j < qcnt; ++j) {
          if (s_qids[j] == id) { q = s_qprobs[j]; break; }
        }
        p -= q;
      }
      if (p > 0.0f) {
        float u = scr_df_u01(seed, base_pos + s, 1, id);
        float g = logf(p) - logf(-logf(u));
        if (g > best_g || (g == best_g && id < best_id)) { best_g = g; best_id = id; }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, best_g, off);
      int32_t oid = __shfl_xor_sync(0xffffffffu, best_id, off);
      if (ov > best_g || (ov == best_g && oid < best_id)) { best_g = ov; best_id = oid; }
    }
    if (lane == 0) { s_v[warp] = best_g; s_id[warp] = best_id; }
    __syncthreads();
    if (tid == 0) {
      float gv = s_v[0];
      int32_t gi = s_id[0];
#pragma unroll
      for (int w = 1; w < 8; ++w) {
        if (s_v[w] > gv || (s_v[w] == gv && s_id[w] < gi)) { gv = s_v[w]; gi = s_id[w]; }
      }
      if (gv <= -1e29f) gi = s_argmax;
      out_emitted[s] = gi;
      *out_num_accepted = accepted;
      *out_total = s + 1;
    }
    return;
  }
}

}  // namespace

extern "C" {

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
    int32_t M, int32_t V, int32_t H, int32_t K, uint64_t stream) {
  if (M <= 0 || V <= 0 || K <= 0) return 0;
  if (K > 32) K = 32;
  if ((H & 63) != 0) return set_err(1, "screened_lm_head_topk_f32: H must be multiple of 64");
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  float* x_norm_p = reinterpret_cast<float*>(ws_meta_u32);
  uint32_t* max_lb_p = static_cast<uint32_t*>(ws_meta_u32) + M;
  uint32_t* cand_cnt_p = static_cast<uint32_t*>(ws_meta_u32) + 2 * M;
  const __nv_bfloat16* x_p = static_cast<const __nv_bfloat16*>(x_bf16);
  const __nv_bfloat16* w_p = static_cast<const __nv_bfloat16*>(w_bf16);

  screen_int6_prep_rows_kernel<<<M, 256, 0, st>>>(x_p, x_norm_p, max_lb_p, cand_cnt_p, M, H);
  int32_t rc = 0;
  if (K > 1) {
    rc = launch_screen_int6_pass1_topk<true>(
        x_p, static_cast<const uint8_t*>(w_q6_lo), static_cast<const uint8_t*>(w_q6_hi),
        static_cast<const __half*>(w_scale_g64), static_cast<const float*>(w_res_norm_int6),
        x_norm_p, max_lb_p, static_cast<float*>(ws_ub_f32), static_cast<float*>(ws_lb_f32),
        M, V, H, st);
    if (rc != 0) return rc;
    rc = aiko_topk_f32_batched_ws(
        ws_kth_ids_i32, ws_kth_vals_f32, ws_part_ids_i32, ws_part_vals_f32,
        ws_lb_f32, M, V, K, stream);
    if (rc != 0) return rc;
  } else {
    rc = launch_screen_int6_pass1_topk<false>(
        x_p, static_cast<const uint8_t*>(w_q6_lo), static_cast<const uint8_t*>(w_q6_hi),
        static_cast<const __half*>(w_scale_g64), static_cast<const float*>(w_res_norm_int6),
        x_norm_p, max_lb_p, static_cast<float*>(ws_ub_f32), nullptr,
        M, V, H, st);
    if (rc != 0) return rc;
  }

  const int filter_grid = std::min((V + 255) / 256, 256);
  screen_filter_stride_v_kernel<<<dim3(filter_grid, M), 256, 0, st>>>(
      static_cast<const float*>(ws_ub_f32), max_lb_p,
      (K > 1) ? static_cast<const float*>(ws_kth_vals_f32) : nullptr,
      nullptr, cand_cnt_p, static_cast<int32_t*>(ws_cand_ids_i32),
      M, V, K, -1e-4f, 0);

  const int refine_grid = std::min(64, std::max(1, V / 8));
  screen_refine_bf16_stride_v_kernel<<<dim3(refine_grid, M), 256, 0, st>>>(
      x_p, w_p, cand_cnt_p, static_cast<const int32_t*>(ws_cand_ids_i32),
      static_cast<float*>(ws_cand_vals_f32), M, V, H);

  screen_extract_topk_kernel<<<M, 256, 0, st>>>(
      static_cast<int32_t*>(out_ids_i32), static_cast<float*>(out_vals_f32),
      cand_cnt_p, static_cast<const int32_t*>(ws_cand_ids_i32),
      static_cast<float*>(ws_cand_vals_f32), M, V, K);
  return check_cuda(cudaGetLastError(), "screened_lm_head_topk_f32");
}

AIKO_API int32_t aiko_screened_lm_head_minp_filter_f32(
    AikoSampleFilterOut* out_struct,
    const void* x_bf16, const void* w_bf16,
    const void* w_q6_lo, const void* w_q6_hi,
    const void* w_scale_g64, const void* w_res_norm_int6,
    void* ws_ub_f32, void* ws_meta_u32,
    void* ws_cand_ids_i32, void* ws_cand_vals_f32,
    int32_t V, int32_t H, float inv_temp, float min_p_logit_cutoff, uint64_t stream) {
  if (V <= 0) return 0;
  if ((H & 63) != 0) return set_err(1, "screened_lm_head_minp_filter_f32: H must be multiple of 64");
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  float* x_norm_p = reinterpret_cast<float*>(ws_meta_u32);
  uint32_t* max_lb_p = static_cast<uint32_t*>(ws_meta_u32) + 1;
  uint32_t* cand_cnt_p = static_cast<uint32_t*>(ws_meta_u32) + 2;
  const __nv_bfloat16* x_p = static_cast<const __nv_bfloat16*>(x_bf16);
  const __nv_bfloat16* w_p = static_cast<const __nv_bfloat16*>(w_bf16);

  screen_int6_prep_rows_kernel<<<1, 256, 0, st>>>(x_p, x_norm_p, max_lb_p, cand_cnt_p, 1, H);
  int32_t rc = launch_screen_int6_pass1_topk<false>(
      x_p, static_cast<const uint8_t*>(w_q6_lo), static_cast<const uint8_t*>(w_q6_hi),
      static_cast<const __half*>(w_scale_g64), static_cast<const float*>(w_res_norm_int6),
      x_norm_p, max_lb_p, static_cast<float*>(ws_ub_f32), nullptr,
      1, V, H, st);
  if (rc != 0) return rc;

  const float temp = (inv_temp > 0.0f) ? (1.0f / inv_temp) : 0.0f;
  const float delta_thr = (min_p_logit_cutoff > -1e20f && temp > 0.0f)
      ? (temp * min_p_logit_cutoff - 1e-4f)
      : -1e30f;
  const int filter_grid = std::min((V + 255) / 256, 256);
  screen_filter_stride_v_kernel<<<dim3(filter_grid, 1), 256, 0, st>>>(
      static_cast<const float*>(ws_ub_f32), max_lb_p, nullptr, nullptr,
      cand_cnt_p, static_cast<int32_t*>(ws_cand_ids_i32),
      1, V, 1, delta_thr, 0);

  const int refine_grid = std::min(64, std::max(1, V / 8));
  screen_refine_bf16_stride_v_kernel<<<dim3(refine_grid, 1), 256, 0, st>>>(
      x_p, w_p, cand_cnt_p, static_cast<const int32_t*>(ws_cand_ids_i32),
      static_cast<float*>(ws_cand_vals_f32), 1, V, H);

  screen_minp_to_filter_out_kernel<<<1, 256, 0, st>>>(
      out_struct, cand_cnt_p, static_cast<const int32_t*>(ws_cand_ids_i32),
      static_cast<const float*>(ws_cand_vals_f32), V, inv_temp, min_p_logit_cutoff);
  return check_cuda(cudaGetLastError(), "screened_lm_head_minp_filter_f32");
}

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
    float temp, float min_p, uint64_t seed, int64_t base_pos, uint64_t stream) {
  if (K <= 0 || V <= 0) return 0;
  if ((H & 63) != 0) return set_err(1, "screened_lm_head_dflash2_verify_f32: H must be multiple of 64");
  const int32_t M = K + 1;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  float* x_norm_p = reinterpret_cast<float*>(ws_meta_u32);
  uint32_t* max_lb_p = static_cast<uint32_t*>(ws_meta_u32) + M;
  uint32_t* cand_cnt_p = static_cast<uint32_t*>(ws_meta_u32) + 2 * M;
  const __nv_bfloat16* x_p = static_cast<const __nv_bfloat16*>(x_bf16);
  const __nv_bfloat16* w_p = static_cast<const __nv_bfloat16*>(w_bf16);

  screen_int6_prep_rows_kernel<<<M, 256, 0, st>>>(x_p, x_norm_p, max_lb_p, cand_cnt_p, M, H);
  int32_t rc = launch_screen_int6_pass1_topk<false>(
      x_p, static_cast<const uint8_t*>(w_q6_lo), static_cast<const uint8_t*>(w_q6_hi),
      static_cast<const __half*>(w_scale_g64), static_cast<const float*>(w_res_norm_int6),
      x_norm_p, max_lb_p, static_cast<float*>(ws_ub_f32), nullptr,
      M, V, H, st);
  if (rc != 0) return rc;

  const bool greedy = (temp <= 0.0f);
  const float delta_thr = greedy
      ? -1e-4f
      : ((min_p > 0.0f) ? (temp * logf(min_p) - 1e-4f) : -1e30f);
  const int filter_grid = std::min((V + 255) / 256, 256);
  screen_filter_stride_v_kernel<<<dim3(filter_grid, M), 256, 0, st>>>(
      static_cast<const float*>(ws_ub_f32), max_lb_p, nullptr,
      greedy ? nullptr : static_cast<const int32_t*>(draft_tokens),
      cand_cnt_p, static_cast<int32_t*>(ws_cand_ids_i32),
      M, V, 1, delta_thr, K);

  const int refine_grid = std::min(64, std::max(1, V / 8));
  screen_refine_bf16_stride_v_kernel<<<dim3(refine_grid, M), 256, 0, st>>>(
      x_p, w_p, cand_cnt_p, static_cast<const int32_t*>(ws_cand_ids_i32),
      static_cast<float*>(ws_cand_vals_f32), M, V, H);

  screen_dflash2_verify_cands_kernel<<<1, 256, 0, st>>>(
      static_cast<int32_t*>(out_emitted),
      static_cast<int32_t*>(out_num_accepted),
      static_cast<int32_t*>(out_total),
      cand_cnt_p,
      static_cast<const int32_t*>(ws_cand_ids_i32),
      static_cast<const float*>(ws_cand_vals_f32),
      static_cast<const int32_t*>(draft_tokens),
      static_cast<const int32_t*>(draft_cand_cnt),
      static_cast<const int32_t*>(draft_cand_ids),
      static_cast<const float*>(draft_cand_probs),
      K, draft_stride, V, temp, min_p, seed, base_pos);
  return check_cuda(cudaGetLastError(), "screened_lm_head_dflash2_verify_f32");
}

}  // extern "C"
