// Pure C-ABI SM120/SM89/SM86 CUDA kernels for Qwen4-35B-A3B (NVFP4 QAT).
// Exact math parity with basalt-ref/src/models/qwen4exp/kernels/:
//   - mHC 4-stream hyper-connections (1/hc scaling, 2*sigmoid inject)
//   - Layer-1 PLE signed-sqrt-sigmoid gate + dilated conv1d (k=4, stride 3, 9-tok history)
//   - SM120 NVFP4 (FP4 E2M1 + FP8 E4M3 group-16 + FP32 scale2) 256xtop-8 MoE
//   - QSA head_dim=256 QK RMSNorm + partial RoPE (n_rot=64) + packed sigmoid gate
//   - GDN 16K/32V/128d (2:1 K->V broadcast) + conv1d (k=4) + sigmoid output gate
// ZERO LibTorch / ZERO Python dependencies.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include "../core/pdl.cuh"

#ifdef _WIN32
#define Q4_API __declspec(dllexport)
#else
#define Q4_API __attribute__((visibility("default")))
#endif

static inline int32_t q4_check(cudaError_t err) {
  return (err == cudaSuccess) ? 0 : static_cast<int32_t>(err);
}

__device__ __forceinline__ float q4_warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float q4_sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float q4_silu(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float q4_softplus(float x) {
  return (x > 20.0f) ? x : log1pf(expf(x));
}

// Exact FP4 E2M1 decode LUT (sign bit 3, exp bits 2..1, mant bit 0).
__device__ __forceinline__ float q4_e2m1_to_f32(uint8_t nibble) {
  static constexpr float kLut[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  return kLut[nibble & 0x0Fu];
}

// Hardware SM120a E2M1x8 -> 4x FP16x2 (bit-exact branchless prmt fallback on SM86/SM89).
__device__ __forceinline__ void q4_e2m1x8_to_f16x2(uint32_t w, uint32_t (&d)[4]) {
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

__device__ __forceinline__ float q4_e4m3_to_f32(uint8_t bits) {
  __nv_fp8_e4m3 x;
  *reinterpret_cast<uint8_t*>(&x) = bits;
  return static_cast<float>(x);
}

// ---------------------------------------------------------------------------
// 1. mHC 4-Stream Hyper-Connections (exact basalt-ref native_gr_postops.cu)
// ---------------------------------------------------------------------------
__global__ void k_q4_mhc_rms_norm_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    int32_t C,
    int32_t hc,
    float eps) {
  const int32_t gsz = C / hc;
  const int32_t row = blockIdx.x / hc;
  const int32_t s = blockIdx.x % hc;
  const int32_t tid = threadIdx.x;
  const int64_t off = static_cast<int64_t>(row) * C + static_cast<int64_t>(s) * gsz;
  const int64_t woff = static_cast<int64_t>(s) * gsz;
  __shared__ float smem[32];
  if (gsz == 2048 && blockDim.x == 256) {
    // Single-pass register-cached fast path: 1 uint4 (8 BF16) per thread!
    const uint4 xr = __ldg(reinterpret_cast<const uint4*>(x + off) + tid);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xr);
    float fx[8];
    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(xp[j]);
      fx[j * 2 + 0] = f.x;
      fx[j * 2 + 1] = f.y;
      sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
    }
    const float ws = q4_warp_sum(sq);
    if ((tid & 31) == 0) smem[tid >> 5] = ws;
    __syncthreads();
    float tot = (tid < 8) ? smem[tid] : 0.0f;
    if (tid < 32) {
      tot = q4_warp_sum(tot);
      if (tid == 0) smem[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    const uint4 wr = __ldg(reinterpret_cast<const uint4*>(w + woff) + tid);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wr);
    __nv_bfloat162 op[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fw = __bfloat1622float2(wp[j]);
      op[j] = __floats2bfloat162_rn(
          fx[j * 2 + 0] * inv * (1.0f + fw.x),
          fx[j * 2 + 1] * inv * (1.0f + fw.y));
    }
    reinterpret_cast<uint4*>(out + off)[tid] = *reinterpret_cast<const uint4*>(op);
    return;
  }
  const bool vec = ((gsz & 7) == 0);
  float sq = 0.0f;
  if (vec) {
    const int32_t n_vec = gsz >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x + off);
    for (int32_t vi = tid; vi < n_vec; vi += blockDim.x) {
      const uint4 raw = __ldg(xv + vi);
      const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(p[j]);
        sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
      }
    }
  } else {
    for (int32_t c = tid; c < gsz; c += blockDim.x) {
      float v = __bfloat162float(x[off + c]);
      sq = fmaf(v, v, sq);
    }
  }
  float ws = q4_warp_sum(sq);
  if ((tid & 31) == 0) smem[tid >> 5] = ws;
  __syncthreads();
  float tot = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0f;
  if (tid < 32) {
    tot = q4_warp_sum(tot);
    if (tid == 0) smem[0] = rsqrtf(tot / static_cast<float>(gsz) + eps);
  }
  __syncthreads();
  const float inv = smem[0];
  if (vec) {
    const int32_t n_vec = gsz >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x + off);
    const uint4* wv = reinterpret_cast<const uint4*>(w + woff);
    uint4* ov = reinterpret_cast<uint4*>(out + off);
    for (int32_t vi = tid; vi < n_vec; vi += blockDim.x) {
      const uint4 xr = __ldg(xv + vi);
      const uint4 wr = __ldg(wv + vi);
      const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xr);
      const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wr);
      __nv_bfloat162 op[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fx = __bfloat1622float2(xp[j]);
        const float2 fw = __bfloat1622float2(wp[j]);
        op[j] = __floats2bfloat162_rn(fx.x * inv * (1.0f + fw.x), fx.y * inv * (1.0f + fw.y));
      }
      ov[vi] = *reinterpret_cast<const uint4*>(op);
    }
  } else {
    for (int32_t c = tid; c < gsz; c += blockDim.x) {
      out[off + c] = __float2bfloat16(
          __bfloat162float(x[off + c]) * inv * (1.0f + __bfloat162float(w[woff + c])));
    }
  }
}

__global__ void k_q4_mhc_down_silu_bf16(
    __nv_bfloat16* __restrict__ lo, int64_t n, float inv_hc) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = __bfloat162float(lo[i]) * inv_hc;
  lo[i] = __float2bfloat16(q4_silu(v));
}

__global__ void k_q4_mhc_pre_gated_bf16(
    __nv_bfloat16* __restrict__ mixed,
    const __nv_bfloat16* __restrict__ xn,
    const __nv_bfloat16* __restrict__ gate,
    int32_t rows,
    int32_t n_embd,
    int32_t hc,
    float inv_hc) {
  const int32_t row = blockIdx.y;
  if (row >= rows) return;
  const int64_t rbase = static_cast<int64_t>(row) * hc * n_embd;
  if ((n_embd & 7) == 0) {
    const int32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t n_vec = n_embd >> 3;
    if (vi >= n_vec) return;
    float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int32_t c = 0; c < hc; ++c) {
      const int64_t idx = rbase + static_cast<int64_t>(c) * n_embd;
      const uint4 xr = __ldg(reinterpret_cast<const uint4*>(xn + idx) + vi);
      const uint4 gr = __ldg(reinterpret_cast<const uint4*>(gate + idx) + vi);
      const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xr);
      const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gr);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fx = __bfloat1622float2(xp[j]);
        const float2 fg = __bfloat1622float2(gp[j]);
        sum[j * 2 + 0] = fmaf(fx.x, q4_sigmoid(fg.x), sum[j * 2 + 0]);
        sum[j * 2 + 1] = fmaf(fx.y, q4_sigmoid(fg.y), sum[j * 2 + 1]);
      }
    }
    __nv_bfloat162 op[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      op[j] = __floats2bfloat162_rn(sum[j * 2 + 0] * inv_hc, sum[j * 2 + 1] * inv_hc);
    }
    reinterpret_cast<uint4*>(mixed + static_cast<int64_t>(row) * n_embd)[vi] =
        *reinterpret_cast<const uint4*>(op);
    return;
  }
  const int32_t d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= n_embd) return;
  float sum = 0.0f;
  for (int32_t c = 0; c < hc; ++c) {
    const int64_t idx = rbase + static_cast<int64_t>(c) * n_embd + d;
    sum = fmaf(__bfloat162float(xn[idx]), q4_sigmoid(__bfloat162float(gate[idx])), sum);
  }
  mixed[static_cast<int64_t>(row) * n_embd + d] = __float2bfloat16(sum * inv_hc);
}

__global__ void k_q4_mhc_post_inject_bf16(
    __nv_bfloat16* __restrict__ r_out,
    const __nv_bfloat16* __restrict__ r_in,
    const __nv_bfloat16* __restrict__ block_out,
    const __nv_bfloat16* __restrict__ inject,
    int32_t rows,
    int32_t n_embd,
    int32_t hc,
    float inv_hc) {
  const int32_t row = blockIdx.y;
  if (row >= rows) return;
  if ((n_embd & 7) == 0) {
    const int32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t n_vec = n_embd >> 3;
    if (vi >= n_vec) return;
    const uint4 br = __ldg(reinterpret_cast<const uint4*>(block_out + static_cast<int64_t>(row) * n_embd) + vi);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&br);
    float b[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fb = __bfloat1622float2(bp[j]);
      b[j * 2 + 0] = fb.x;
      b[j * 2 + 1] = fb.y;
    }
    const int64_t rbase = static_cast<int64_t>(row) * hc * n_embd;
    for (int32_t c = 0; c < hc; ++c) {
      const float w = 2.0f * q4_sigmoid(__bfloat162float(inject[static_cast<int64_t>(row) * hc + c]) * inv_hc);
      const int64_t off = rbase + static_cast<int64_t>(c) * n_embd;
      const uint4 ir = reinterpret_cast<const uint4*>(r_in + off)[vi];
      const __nv_bfloat162* ip = reinterpret_cast<const __nv_bfloat162*>(&ir);
      __nv_bfloat162 op[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fi = __bfloat1622float2(ip[j]);
        op[j] = __floats2bfloat162_rn(fmaf(b[j * 2 + 0], w, fi.x), fmaf(b[j * 2 + 1], w, fi.y));
      }
      reinterpret_cast<uint4*>(r_out + off)[vi] = *reinterpret_cast<const uint4*>(op);
    }
    return;
  }
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t total = n_embd * hc;
  if (i >= total) return;
  const int32_t c = i / n_embd;
  const int32_t d = i % n_embd;
  const float w = 2.0f * q4_sigmoid(__bfloat162float(inject[static_cast<int64_t>(row) * hc + c]) * inv_hc);
  const float b = __bfloat162float(block_out[static_cast<int64_t>(row) * n_embd + d]);
  const int64_t idx = static_cast<int64_t>(row) * total + i;
  r_out[idx] = __float2bfloat16(fmaf(b, w, __bfloat162float(r_in[idx])));
}

// ---------------------------------------------------------------------------
// 2. Layer-1 PLE Postops (exact basalt-ref native_ple_postops_body.inc)
//    key_proj: [T, 4*N], value_proj: [T, N], hidden: [T, N] (residual stream mixed)
//    history:  [4*N, 9] FP32 (dilated taps at -9, -6, -3, 0)
// ---------------------------------------------------------------------------
__global__ void k_q4_ple_gate_bf16(
    float* __restrict__ gate,
    const __nv_bfloat16* __restrict__ key_p,
    const __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ nk_w,
    const __nv_bfloat16* __restrict__ nq_w,
    int32_t T,
    int32_t N,
    int32_t H,
    float eps) {
  const int32_t idx = blockIdx.x; // 0 .. T*H - 1
  const int32_t t = idx / H;
  const int32_t h = idx % H;
  if (t >= T) return;
  const int32_t tid = threadIdx.x;
  const int64_t koff = (static_cast<int64_t>(t) * H + h) * N;
  const int64_t qoff = (static_cast<int64_t>(t) * H + h) * N;
  const int64_t woff = static_cast<int64_t>(h) * N;

  __shared__ float sk[32], sq[32];
  float ksum = 0.0f, qsum = 0.0f;
  for (int32_t c = tid; c < N; c += blockDim.x) {
    float kv = __bfloat162float(key_p[koff + c]);
    float qv = __bfloat162float(hidden[qoff + c]);
    ksum = fmaf(kv, kv, ksum);
    qsum = fmaf(qv, qv, qsum);
  }
  ksum = q4_warp_sum(ksum);
  qsum = q4_warp_sum(qsum);
  if ((tid & 31) == 0) { sk[tid >> 5] = ksum; sq[tid >> 5] = qsum; }
  __syncthreads();
  float tk = (tid < (blockDim.x >> 5)) ? sk[tid] : 0.0f;
  float tq = (tid < (blockDim.x >> 5)) ? sq[tid] : 0.0f;
  if (tid < 32) {
    tk = q4_warp_sum(tk);
    tq = q4_warp_sum(tq);
    if (tid == 0) {
      sk[0] = rsqrtf(tk / static_cast<float>(N) + eps);
      sq[0] = rsqrtf(tq / static_cast<float>(N) + eps);
    }
  }
  __syncthreads();
  const float ik = sk[0], iq = sq[0];
  float dot = 0.0f;
  for (int32_t c = tid; c < N; c += blockDim.x) {
    float kn = __bfloat162float(key_p[koff + c]) * ik * (1.0f + __bfloat162float(nk_w[woff + c]));
    float qn = __bfloat162float(hidden[qoff + c]) * iq * (1.0f + __bfloat162float(nq_w[woff + c]));
    dot = fmaf(kn, qn, dot);
  }
  dot = q4_warp_sum(dot);
  if ((tid & 31) == 0) sk[tid >> 5] = dot;
  __syncthreads();
  float td = (tid < (blockDim.x >> 5)) ? sk[tid] : 0.0f;
  if (tid < 32) {
    td = q4_warp_sum(td);
    if (tid == 0) {
      const float s = td * rsqrtf(static_cast<float>(N));
      const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
      const float sign = static_cast<float>((s > 0.0f) - (s < 0.0f));
      gate[idx] = q4_sigmoid(sign * mag);
    }
  }
}

__global__ void k_q4_ple_conv_residual_bf16(
    __nv_bfloat16* __restrict__ out_h,
    float* __restrict__ history,         // [4*N, 9] FP32
    float* __restrict__ norm_gated,      // [T, 4*N] FP32
    const __nv_bfloat16* __restrict__ value_p,
    const float* __restrict__ gate,      // [T, H]
    const __nv_bfloat16* __restrict__ norm_conv_w,
    const __nv_bfloat16* __restrict__ conv_w, // [4*N, 4]
    int32_t T,
    int32_t N,
    int32_t H,
    float eps) {
  const int32_t D = N * H;
  // Pass 1: RMSNorm gated per (t, h) row -> store in norm_gated
  // Launch with grid = (T*H) for norm, then separate kernel for conv+history.
  const int32_t idx = blockIdx.x;
  const int32_t t = idx / H;
  const int32_t h = idx % H;
  if (t >= T) return;
  const int32_t tid = threadIdx.x;
  const float g = gate[idx];
  const int64_t voff = static_cast<int64_t>(t) * N;
  const int64_t woff = static_cast<int64_t>(h) * N;
  const int64_t ooff = static_cast<int64_t>(t) * D + static_cast<int64_t>(h) * N;

  __shared__ float smem[32];
  float sq = 0.0f;
  for (int32_t c = tid; c < N; c += blockDim.x) {
    float gv = __bfloat162float(value_p[voff + c]) * g;
    sq = fmaf(gv, gv, sq);
  }
  float ws = q4_warp_sum(sq);
  if ((tid & 31) == 0) smem[tid >> 5] = ws;
  __syncthreads();
  float tot = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0f;
  if (tid < 32) {
    tot = q4_warp_sum(tot);
    if (tid == 0) smem[0] = rsqrtf(tot / static_cast<float>(N) + eps);
  }
  __syncthreads();
  const float inv = smem[0];
  for (int32_t c = tid; c < N; c += blockDim.x) {
    norm_gated[ooff + c] = (__bfloat162float(value_p[voff + c]) * g) * inv * (1.0f + __bfloat162float(norm_conv_w[woff + c]));
  }
  (void)out_h; (void)history; (void)conv_w;
}

__global__ void k_q4_ple_conv_apply_bf16(
    __nv_bfloat16* __restrict__ out_h,        // [T, D] BF16 (accumulates gated + silu(conv))
    const float* __restrict__ history,        // [9, D] FP32 (coalesced across D!)
    const float* __restrict__ norm_gated,     // [T, D] FP32
    const __nv_bfloat16* __restrict__ value_p,// [T, N] BF16
    const float* __restrict__ gate,           // [T, H] FP32
    const __nv_bfloat16* __restrict__ conv_w, // [D, 4] BF16
    int32_t T,
    int32_t N,
    int32_t H) {
  const int32_t D = N * H;
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<int64_t>(T) * D) return;
  const int32_t t = static_cast<int32_t>(i / D);
  const int32_t c = static_cast<int32_t>(i % D);
  const float gated = __bfloat162float(value_p[static_cast<int64_t>(t) * N + (c % N)]) *
                      gate[static_cast<int64_t>(t) * H + (c / N)];
  float sum = 0.0f;
#pragma unroll
  for (int32_t k = 0; k < 4; ++k) {
    const int32_t p = t - 9 + 3 * k;
    const float xv = (p >= 0) ? norm_gated[static_cast<int64_t>(p) * D + c]
                              : history[static_cast<int64_t>(9 + p) * D + c];
    sum = fmaf(xv, __bfloat162float(conv_w[static_cast<int64_t>(c) * 4 + k]), sum);
  }
  out_h[i] = __float2bfloat16(__bfloat162float(out_h[i]) + gated + q4_silu(sum));
}

__global__ void k_q4_ple_history_update(
    float* __restrict__ history, // [9, D] FP32 (coalesced!)
    const float* __restrict__ norm_gated,
    int32_t T,
    int32_t D) {
  const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= D) return;
  float h[9];
#pragma unroll
  for (int32_t r = 0; r < 9; ++r) {
    const int32_t p = T - 9 + r;
    h[r] = (p >= 0) ? norm_gated[static_cast<int64_t>(p) * D + c]
                    : history[static_cast<int64_t>(T + r) * D + c];
  }
#pragma unroll
  for (int32_t r = 0; r < 9; ++r) {
    history[static_cast<int64_t>(r) * D + c] = h[r];
  }
}

__global__ void k_q4_ple_conv_apply_devslot_b(
    __nv_bfloat16* __restrict__ out_h,        // [B, D] BF16 (T=1 per seq)
    const float* __restrict__ history_base,   // [slots, 9, D] FP32
    const int32_t* __restrict__ slots_dev,    // [B]
    const float* __restrict__ norm_gated,     // [B, D] FP32
    const __nv_bfloat16* __restrict__ value_p,// [B, N] BF16
    const float* __restrict__ gate,           // [B, H] FP32
    const __nv_bfloat16* __restrict__ conv_w, // [D, 4] BF16
    int32_t B,
    int32_t N,
    int32_t H) {
  const int32_t D = N * H;
  const int32_t b = blockIdx.y;
  const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= B || c >= D) return;
  const float* history = history_base + static_cast<int64_t>(slots_dev[b]) * 9 * D;
  const float gated = __bfloat162float(value_p[static_cast<int64_t>(b) * N + (c % N)]) *
                      gate[static_cast<int64_t>(b) * H + (c / N)];
  float sum = 0.0f;
#pragma unroll
  for (int32_t k = 0; k < 4; ++k) {
    const float xv = (k == 3) ? norm_gated[static_cast<int64_t>(b) * D + c]
                              : history[static_cast<int64_t>(3 * k) * D + c];
    sum = fmaf(xv, __bfloat162float(conv_w[static_cast<int64_t>(c) * 4 + k]), sum);
  }
  const int64_t idx = static_cast<int64_t>(b) * D + c;
  out_h[idx] = __float2bfloat16(__bfloat162float(out_h[idx]) + gated + q4_silu(sum));
}

__global__ void k_q4_ple_history_update_devslot_b(
    float* __restrict__ history_base,      // [slots, 9, D] FP32
    const int32_t* __restrict__ slots_dev, // [B]
    const float* __restrict__ norm_gated,  // [B, D] FP32
    int32_t B,
    int32_t D) {
  const int32_t b = blockIdx.y;
  const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= B || c >= D) return;
  float* history = history_base + static_cast<int64_t>(slots_dev[b]) * 9 * D;
#pragma unroll
  for (int32_t r = 0; r < 8; ++r) {
    history[static_cast<int64_t>(r) * D + c] = history[static_cast<int64_t>(r + 1) * D + c];
  }
  history[8LL * D + c] = norm_gated[static_cast<int64_t>(b) * D + c];
}

__global__ void k_q4_ple_conv_apply_devslot_solo(
    __nv_bfloat16* __restrict__ out_h,
    const float* __restrict__ history_base,
    const int32_t* __restrict__ slot_dev,
    const float* __restrict__ norm_gated,
    const __nv_bfloat16* __restrict__ value_p,
    const float* __restrict__ gate,
    const __nv_bfloat16* __restrict__ conv_w,
    int32_t T,
    int32_t N,
    int32_t H) {
  const int32_t D = N * H;
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<int64_t>(T) * D) return;
  const int32_t t = static_cast<int32_t>(i / D);
  const int32_t c = static_cast<int32_t>(i % D);
  const float* history = history_base + static_cast<int64_t>(slot_dev[0]) * 9 * D;
  const float gated = __bfloat162float(value_p[static_cast<int64_t>(t) * N + (c % N)]) *
                      gate[static_cast<int64_t>(t) * H + (c / N)];
  float sum = 0.0f;
#pragma unroll
  for (int32_t k = 0; k < 4; ++k) {
    const int32_t p = t - 9 + 3 * k;
    const float xv = (p >= 0) ? norm_gated[static_cast<int64_t>(p) * D + c]
                              : history[static_cast<int64_t>(9 + p) * D + c];
    sum = fmaf(xv, __bfloat162float(conv_w[static_cast<int64_t>(c) * 4 + k]), sum);
  }
  out_h[i] = __float2bfloat16(__bfloat162float(out_h[i]) + gated + q4_silu(sum));
}

__global__ void k_q4_ple_history_update_devslot_solo(
    float* __restrict__ history_base,
    const int32_t* __restrict__ slot_dev,
    const float* __restrict__ norm_gated,
    int32_t T,
    int32_t D,
    int32_t snap_tok_idx = -1,
    int32_t snap_slot = -1) {
  const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= D) return;
  float* history = history_base + static_cast<int64_t>(slot_dev[0]) * 9 * D;
  if (snap_tok_idx > 0 && snap_tok_idx <= T && snap_slot >= 0) {
    float* shist = history_base + static_cast<int64_t>(snap_slot) * 9 * D;
#pragma unroll
    for (int32_t r = 0; r < 9; ++r) {
      const int32_t p = snap_tok_idx - 9 + r;
      shist[static_cast<int64_t>(r) * D + c] = (p >= 0)
          ? norm_gated[static_cast<int64_t>(p) * D + c]
          : history[static_cast<int64_t>(snap_tok_idx + r) * D + c];
    }
  }
  float h[9];
#pragma unroll
  for (int32_t r = 0; r < 9; ++r) {
    const int32_t p = T - 9 + r;
    h[r] = (p >= 0) ? norm_gated[static_cast<int64_t>(p) * D + c]
                    : history[static_cast<int64_t>(T + r) * D + c];
  }
#pragma unroll
  for (int32_t r = 0; r < 9; ++r) {
    history[static_cast<int64_t>(r) * D + c] = h[r];
  }
}

__global__ void k_q4_ple_history_rollback(
    float* __restrict__ dst_history,      // [9, D] FP32
    const float* __restrict__ bak_history,// [9, D] FP32
    const float* __restrict__ norm_gated, // [t_acc, D] FP32
    int32_t t_acc,
    int32_t D) {
  const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= D) return;
#pragma unroll
  for (int32_t r = 0; r < 9; ++r) {
    const int32_t p = t_acc - 9 + r;
    dst_history[static_cast<int64_t>(r) * D + c] = (p >= 0)
        ? norm_gated[static_cast<int64_t>(p) * D + c]
        : bak_history[static_cast<int64_t>(t_acc + r) * D + c];
  }
}

// ---------------------------------------------------------------------------
// 3. Router Softmax + Top-8 (256 experts)
// ---------------------------------------------------------------------------
__global__ void k_q4_router_topk8(
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_w,
    const float* __restrict__ logits,
    int32_t num_experts,
    int32_t top_k) {
  const int32_t row = blockIdx.x;
  const int32_t tid = threadIdx.x; // 256
  const float* src = logits + static_cast<int64_t>(row) * num_experts;
  __shared__ float vals[256];
  float v = (tid < num_experts) ? src[tid] : -1e30f;
  vals[tid] = v;
  __syncthreads();

  // Compute max + softmax denominator
  float mx = v;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  __shared__ float sm[8];
  if ((tid & 31) == 0) sm[tid >> 5] = mx;
  __syncthreads();
  float gmax = sm[0];
  for (int i = 1; i < 8; ++i) gmax = fmaxf(gmax, sm[i]);

  float ex = (tid < num_experts) ? expf(v - gmax) : 0.0f;
  float wsum = q4_warp_sum(ex);
  if ((tid & 31) == 0) sm[tid >> 5] = wsum;
  __syncthreads();
  float tot = 0.0f;
  for (int i = 0; i < 8; ++i) tot += sm[i];
  float prob = (tot > 0.0f) ? (ex / tot) : 0.0f;
  vals[tid] = prob;
  __syncthreads();

  if (tid == 0) {
    float selected_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      float bv = -1.0f;
      int32_t bi = 0;
      for (int e = 0; e < num_experts; ++e) {
        if (vals[e] > bv) { bv = vals[e]; bi = e; }
      }
      topk_ids[static_cast<int64_t>(row) * top_k + k] = bi;
      topk_w[static_cast<int64_t>(row) * top_k + k] = bv;
      selected_sum += bv;
      vals[bi] = -2.0f;
    }
    if (selected_sum > 0.0f) {
      for (int k = 0; k < top_k; ++k) {
        topk_w[static_cast<int64_t>(row) * top_k + k] /= selected_sum;
      }
    }
  }
}

// Vectorized SM120 NVFP4 MoE Gate+Up+SiLU (lean low-register BF16 SMEM, max occupancy!)
__global__ void k_q4_nvfp4_moe_gate_up_silu(
    __nv_bfloat16* __restrict__ inter_out,  // [M * top_k, inter] BF16
    const __nv_bfloat16* __restrict__ x,    // [M, H] BF16
    const int32_t* __restrict__ topk_ids,   // [M, top_k]
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ s_gate,
    const float* __restrict__ s2_gate,
    const uint8_t* __restrict__ w_up,
    const uint8_t* __restrict__ s_up,
    const float* __restrict__ s2_up,
    int32_t M,
    int32_t top_k,
    int32_t H,
    int32_t inter) {
  const int32_t slot = blockIdx.y; // 0 .. M*top_k - 1
  const int32_t tid = threadIdx.x; // 256 (8 warps)
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t n = blockIdx.x * 8 + warp;
  if (slot >= M * top_k) return;
  const int32_t m = slot / top_k;
  const __nv_bfloat16* x_row = x + static_cast<int64_t>(m) * H;

  const bool cache_x = (H <= 2048) && ((H & 7) == 0);
  __shared__ __nv_bfloat16 sx[2048];
  if (cache_x) {
    const int32_t n_vec = H >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x_row);
    uint4* sv = reinterpret_cast<uint4*>(sx);
    for (int32_t vi = tid; vi < n_vec; vi += 256) {
      sv[vi] = __ldg(xv + vi);
    }
    __syncthreads();
  }
  if (n >= inter) return;

  const int32_t e = __ldg(topk_ids + slot);
  const int32_t kh = H >> 1;
  const int32_t sg = H >> 4;
  const uint8_t* wg_row = w_gate + (static_cast<int64_t>(e) * inter + n) * kh;
  const uint8_t* sg_row = s_gate + (static_cast<int64_t>(e) * inter + n) * sg;
  const uint8_t* wu_row = w_up + (static_cast<int64_t>(e) * inter + n) * kh;
  const uint8_t* su_row = s_up + (static_cast<int64_t>(e) * inter + n) * sg;

  float ag = 0.0f, au = 0.0f;
  for (int32_t g = lane; g < sg; g += 32) {
    const float g_sc = q4_e4m3_to_f32(__ldg(sg_row + g));
    const float u_sc = q4_e4m3_to_f32(__ldg(su_row + g));
    const uint2 vg = __ldg(reinterpret_cast<const uint2*>(wg_row) + g);
    const uint2 vu = __ldg(reinterpret_cast<const uint2*>(wu_row) + g);
    uint32_t gh0[4], gh1[4], uh0[4], uh1[4];
    q4_e2m1x8_to_f16x2(vg.x, gh0);
    q4_e2m1x8_to_f16x2(vg.y, gh1);
    q4_e2m1x8_to_f16x2(vu.x, uh0);
    q4_e2m1x8_to_f16x2(vu.y, uh1);
    const uint4 xv0 = cache_x ? reinterpret_cast<const uint4*>(sx)[g * 2]
                              : __ldg(reinterpret_cast<const uint4*>(x_row) + g * 2);
    const uint4 xv1 = cache_x ? reinterpret_cast<const uint4*>(sx)[g * 2 + 1]
                              : __ldg(reinterpret_cast<const uint4*>(x_row) + g * 2 + 1);
    const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
    float dg = 0.0f, du = 0.0f;
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      const float2 fx = __bfloat1622float2(xp0[j]);
      const float2 fg = __half22float2(*reinterpret_cast<const __half2*>(&gh0[j]));
      const float2 fu = __half22float2(*reinterpret_cast<const __half2*>(&uh0[j]));
      dg = fmaf(fg.x, fx.x, fmaf(fg.y, fx.y, dg));
      du = fmaf(fu.x, fx.x, fmaf(fu.y, fx.y, du));
    }
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      const float2 fx = __bfloat1622float2(xp1[j]);
      const float2 fg = __half22float2(*reinterpret_cast<const __half2*>(&gh1[j]));
      const float2 fu = __half22float2(*reinterpret_cast<const __half2*>(&uh1[j]));
      dg = fmaf(fg.x, fx.x, fmaf(fg.y, fx.y, dg));
      du = fmaf(fu.x, fx.x, fmaf(fu.y, fx.y, du));
    }
    ag = fmaf(dg, g_sc, ag);
    au = fmaf(du, u_sc, au);
  }
  ag = q4_warp_sum(ag);
  au = q4_warp_sum(au);
  if (lane == 0) {
    const float gv = ag * __ldg(s2_gate + e);
    const float uv = au * __ldg(s2_up + e);
    inter_out[static_cast<int64_t>(slot) * inter + n] = __float2bfloat16(q4_silu(gv) * uv);
  }
}

__global__ void k_q4_nvfp4_moe_down_accum(
    __nv_bfloat16* __restrict__ out,        // [M, H] BF16
    const __nv_bfloat16* __restrict__ inter_in, // [M * top_k, inter] BF16
    const int32_t* __restrict__ topk_ids,   // [M, top_k]
    const float* __restrict__ topk_w,       // [M, top_k]
    const uint8_t* __restrict__ w_down,
    const uint8_t* __restrict__ s_down,
    const float* __restrict__ s2_down,
    int32_t M,
    int32_t top_k,
    int32_t H,
    int32_t inter) {
  const int32_t m = blockIdx.y;
  const int32_t tid = threadIdx.x; // 128 (4 warps)
  const int32_t n = blockIdx.x * 4 + (tid >> 5);
  const int32_t lane = tid & 31;
  if (m >= M) return;

  // Stage all top_k * inter activations (8 * 512 BF16 = 8 KB) + expert meta ONCE per CTA!
  const bool cache_i = (top_k <= 8) && (inter <= 512) && ((inter & 7) == 0);
  __shared__ __nv_bfloat16 s_inter[8 * 512];
  __shared__ int32_t s_e[8];
  __shared__ float s_rw[8];
  if (tid < top_k && tid < 8) {
    const int32_t slot = m * top_k + tid;
    const int32_t e = __ldg(topk_ids + slot);
    s_e[tid] = e;
    s_rw[tid] = __ldg(topk_w + slot) * __ldg(s2_down + e);
  }
  if (cache_i) {
    const int32_t n_vec = (top_k * inter) >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(
        inter_in + static_cast<int64_t>(m * top_k) * inter);
    uint4* dst = reinterpret_cast<uint4*>(s_inter);
    for (int32_t vi = tid; vi < n_vec; vi += 128) {
      dst[vi] = __ldg(src + vi);
    }
  }
  __syncthreads();
  if (n >= H) return;

  const int32_t ki = inter >> 1;
  const int32_t si = inter >> 4;
  // Single warp reduction across all top_k experts via linearity (8x fewer shuffles, zero register bloat!).
  float total_lane = 0.0f;
  for (int32_t k = 0; k < top_k; ++k) {
    const int32_t slot = m * top_k + k;
    const int32_t e = (k < 8) ? s_e[k] : __ldg(topk_ids + slot);
    const float rw = (k < 8) ? s_rw[k] : (__ldg(topk_w + slot) * __ldg(s2_down + e));
    const uint8_t* wd_row = w_down + (static_cast<int64_t>(e) * H + n) * ki;
    const uint8_t* sd_row = s_down + (static_cast<int64_t>(e) * H + n) * si;
    const __nv_bfloat16* x_row = cache_i ? (s_inter + k * inter)
                                         : (inter_in + static_cast<int64_t>(slot) * inter);
    for (int32_t g = lane; g < si; g += 32) {
      const float sc_rw = q4_e4m3_to_f32(__ldg(sd_row + g)) * rw;
      const uint2 vd = __ldg(reinterpret_cast<const uint2*>(wd_row) + g);
      uint32_t dh0[4], dh1[4];
      q4_e2m1x8_to_f16x2(vd.x, dh0);
      q4_e2m1x8_to_f16x2(vd.y, dh1);
      const uint4 xv0 = cache_i ? reinterpret_cast<const uint4*>(x_row)[g * 2]
                                : __ldg(reinterpret_cast<const uint4*>(x_row) + g * 2);
      const uint4 xv1 = cache_i ? reinterpret_cast<const uint4*>(x_row)[g * 2 + 1]
                                : __ldg(reinterpret_cast<const uint4*>(x_row) + g * 2 + 1);
      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
      float d = 0.0f;
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        const float2 fx = __bfloat1622float2(p0[j]);
        const float2 fd = __half22float2(*reinterpret_cast<const __half2*>(&dh0[j]));
        d = fmaf(fd.x, fx.x, fmaf(fd.y, fx.y, d));
      }
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        const float2 fx = __bfloat1622float2(p1[j]);
        const float2 fd = __half22float2(*reinterpret_cast<const __half2*>(&dh1[j]));
        d = fmaf(fd.x, fx.x, fmaf(fd.y, fx.y, d));
      }
      total_lane = fmaf(d, sc_rw, total_lane);
    }
  }
  const float total = q4_warp_sum(total_lane);
  if (lane == 0) {
    out[static_cast<int64_t>(m) * H + n] = __float2bfloat16(total);
  }
}

__global__ void k_q4_add_gated_shared_bf16(
    __nv_bfloat16* __restrict__ routed,
    const __nv_bfloat16* __restrict__ shared,
    const __nv_bfloat16* __restrict__ gate_logit, // [M] BF16
    int32_t M,
    int32_t H) {
  const int32_t m = blockIdx.y;
  const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M || c >= H) return;
  const float g = q4_sigmoid(__bfloat162float(gate_logit[m]));
  const int64_t idx = static_cast<int64_t>(m) * H + c;
  routed[idx] = __float2bfloat16(fmaf(__bfloat162float(shared[idx]), g, __bfloat162float(routed[idx])));
}

// ---------------------------------------------------------------------------
// 5. QSA Partial-RoPE (head_dim=256, n_rot=64) + Packed Sigmoid Gate
// ---------------------------------------------------------------------------
__global__ void k_q4_qsa_split_q_gate_norm_rope(
    __nv_bfloat16* __restrict__ q_out,     // [M, n_q, 256]
    __nv_bfloat16* __restrict__ gate_out,  // [M, n_q, 256]
    const __nv_bfloat16* __restrict__ qg_in, // [M, n_q * 2 * 256]
    const __nv_bfloat16* __restrict__ q_norm_w,
    const int32_t* __restrict__ positions,
    int32_t M,
    int32_t n_q,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps) {
  const int32_t m = blockIdx.x;
  const int32_t h = blockIdx.y;
  if (m >= M || h >= n_q) return;
  const int32_t d = threadIdx.x; // 256
  const int64_t src_q = (static_cast<int64_t>(m) * n_q + h) * (2 * head_dim);
  const int64_t dst = (static_cast<int64_t>(m) * n_q + h) * head_dim;
  gate_out[dst + d] = qg_in[src_q + head_dim + d];

  float v = __bfloat162float(qg_in[src_q + d]);
  __shared__ float smem[8];
  float ws = q4_warp_sum(v * v);
  if ((d & 31) == 0) smem[d >> 5] = ws;
  __syncthreads();
  float tot = (d < (head_dim >> 5)) ? smem[d] : 0.0f;
  if (d < 32) {
    tot = q4_warp_sum(tot);
    if (d == 0) smem[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
  }
  __syncthreads();
  float normed = v * smem[0] * (1.0f + __bfloat162float(q_norm_w[d]));
  __shared__ float qbuf[256];
  qbuf[d] = normed;
  __syncthreads();
  if (d < n_rot) {
    const int32_t half = n_rot >> 1;
    const int32_t pair = (d < half) ? (d + half) : (d - half);
    const int32_t rc = (d < half) ? d : (d - half);
    const float freq = powf(rope_theta, -2.0f * static_cast<float>(rc) / static_cast<float>(n_rot));
    const float ang = static_cast<float>(positions[m]) * freq;
    const float cs = cosf(ang), sn = sinf(ang);
    normed = (d < half) ? (normed * cs - qbuf[pair] * sn) : (normed * cs + qbuf[pair] * sn);
  }
  q_out[dst + d] = __float2bfloat16(normed);
}

__global__ void k_q4_sigmoid_mul_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ g,
    int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = __float2bfloat16(__bfloat162float(x[i]) * q4_sigmoid(__bfloat162float(g[i])));
}

extern "C" {

Q4_API int32_t aiko_q4_mhc_rms_norm_bf16(
    void* out, const void* x, const void* w, int32_t rows, int32_t C, float eps, uint64_t stream) {
  if (rows <= 0) return 0;
  constexpr int32_t HC = 4;
  k_q4_mhc_rms_norm_bf16<<<rows * HC, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(out), static_cast<const __nv_bfloat16*>(x),
      static_cast<const __nv_bfloat16*>(w), C, HC, eps);
  return q4_check(cudaGetLastError());
}

Q4_API int32_t aiko_q4_mhc_down_silu_bf16(void* lo, int64_t n, int32_t hc, uint64_t stream) {
  if (n <= 0) return 0;
  k_q4_mhc_down_silu_bf16<<<static_cast<int32_t>((n + 255) / 256), 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(lo), n, 1.0f / static_cast<float>(hc));
  return q4_check(cudaGetLastError());
}

Q4_API int32_t aiko_q4_mhc_pre_gated_bf16(
    void* mixed, const void* xn, const void* gate, int32_t rows, int32_t n_embd, int32_t hc, uint64_t stream) {
  if (rows <= 0) return 0;
  const int32_t bx = ((n_embd & 7) == 0) ? (((n_embd >> 3) + 255) / 256)
                                         : ((n_embd + 255) / 256);
  dim3 grid(bx, rows);
  k_q4_mhc_pre_gated_bf16<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(mixed), static_cast<const __nv_bfloat16*>(xn),
      static_cast<const __nv_bfloat16*>(gate), rows, n_embd, hc, 1.0f / static_cast<float>(hc));
  return q4_check(cudaGetLastError());
}

Q4_API int32_t aiko_q4_mhc_post_inject_bf16(
    void* r_out, const void* r_in, const void* block_out, const void* inject,
    int32_t rows, int32_t n_embd, int32_t hc, uint64_t stream) {
  if (rows <= 0) return 0;
  const int32_t bx = ((n_embd & 7) == 0) ? (((n_embd >> 3) + 255) / 256)
                                         : ((n_embd * hc + 255) / 256);
  dim3 grid(bx, rows);
  k_q4_mhc_post_inject_bf16<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(r_out), static_cast<const __nv_bfloat16*>(r_in),
      static_cast<const __nv_bfloat16*>(block_out), static_cast<const __nv_bfloat16*>(inject),
      rows, n_embd, hc, 1.0f / static_cast<float>(hc));
  return q4_check(cudaGetLastError());
}

Q4_API int32_t aiko_q4_ple_postops_devslot_snap(
    void* out_h, void* history_base, const void* slots_dev, void* gate_tmp, void* norm_gated_tmp,
    const void* key_p, const void* value_p, const void* hidden_in,
    const void* nk_w, const void* nq_w, const void* norm_conv_w, const void* conv_w,
    int32_t B, int32_t T, int32_t N, int32_t H, float eps,
    int32_t snap_tok_idx, int32_t snap_slot, uint64_t stream) {
  if (B <= 0 || T <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  const int32_t rows = B * T;
  k_q4_ple_gate_bf16<<<rows * H, 256, 0, st>>>(
      static_cast<float*>(gate_tmp), static_cast<const __nv_bfloat16*>(key_p),
      static_cast<const __nv_bfloat16*>(hidden_in), static_cast<const __nv_bfloat16*>(nk_w),
      static_cast<const __nv_bfloat16*>(nq_w), rows, N, H, eps);
  k_q4_ple_conv_residual_bf16<<<rows * H, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_h), static_cast<float*>(history_base),
      static_cast<float*>(norm_gated_tmp), static_cast<const __nv_bfloat16*>(value_p),
      static_cast<const float*>(gate_tmp), static_cast<const __nv_bfloat16*>(norm_conv_w),
      static_cast<const __nv_bfloat16*>(conv_w), rows, N, H, eps);
  const int32_t D = N * H;
  if (B > 1) {
    dim3 g((D + 255) / 256, B);
    k_q4_ple_conv_apply_devslot_b<<<g, 256, 0, st>>>(
        static_cast<__nv_bfloat16*>(out_h), static_cast<const float*>(history_base),
        static_cast<const int32_t*>(slots_dev), static_cast<const float*>(norm_gated_tmp),
        static_cast<const __nv_bfloat16*>(value_p), static_cast<const float*>(gate_tmp),
        static_cast<const __nv_bfloat16*>(conv_w), B, N, H);
    k_q4_ple_history_update_devslot_b<<<g, 256, 0, st>>>(
        static_cast<float*>(history_base), static_cast<const int32_t*>(slots_dev),
        static_cast<const float*>(norm_gated_tmp), B, D);
  } else {
    int64_t tot = static_cast<int64_t>(T) * D;
    k_q4_ple_conv_apply_devslot_solo<<<static_cast<int32_t>((tot + 255) / 256), 256, 0, st>>>(
        static_cast<__nv_bfloat16*>(out_h), static_cast<const float*>(history_base),
        static_cast<const int32_t*>(slots_dev), static_cast<const float*>(norm_gated_tmp),
        static_cast<const __nv_bfloat16*>(value_p), static_cast<const float*>(gate_tmp),
        static_cast<const __nv_bfloat16*>(conv_w), T, N, H);
    k_q4_ple_history_update_devslot_solo<<<(D + 255) / 256, 256, 0, st>>>(
        static_cast<float*>(history_base), static_cast<const int32_t*>(slots_dev),
        static_cast<const float*>(norm_gated_tmp), T, D, snap_tok_idx, snap_slot);
  }
  return q4_check(cudaGetLastError());
}

Q4_API int32_t aiko_q4_ple_postops_devslot(
    void* out_h, void* history_base, const void* slots_dev, void* gate_tmp, void* norm_gated_tmp,
    const void* key_p, const void* value_p, const void* hidden_in,
    const void* nk_w, const void* nq_w, const void* norm_conv_w, const void* conv_w,
    int32_t B, int32_t T, int32_t N, int32_t H, float eps, uint64_t stream) {
  return aiko_q4_ple_postops_devslot_snap(
      out_h, history_base, slots_dev, gate_tmp, norm_gated_tmp,
      key_p, value_p, hidden_in, nk_w, nq_w, norm_conv_w, conv_w,
      B, T, N, H, eps, -1, -1, stream);
}

Q4_API int32_t aiko_q4_ple_history_rollback(
    void* dst_history, const void* bak_history, const void* norm_gated,
    int32_t t_acc, int32_t D, uint64_t stream) {
  if (D <= 0) return 0;
  k_q4_ple_history_rollback<<<(D + 255) / 256, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<float*>(dst_history), static_cast<const float*>(bak_history),
      static_cast<const float*>(norm_gated), t_acc, D);
  return q4_check(cudaGetLastError());
}

Q4_API int32_t aiko_q4_ple_postops_bf16(
    void* out_h, void* history, void* gate_tmp, void* norm_gated_tmp,
    const void* key_p, const void* value_p, const void* hidden_in,
    const void* nk_w, const void* nq_w, const void* norm_conv_w, const void* conv_w,
    int32_t T, int32_t N, int32_t H, float eps, uint64_t stream) {
  if (T <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  k_q4_ple_gate_bf16<<<T * H, 256, 0, st>>>(
      static_cast<float*>(gate_tmp), static_cast<const __nv_bfloat16*>(key_p),
      static_cast<const __nv_bfloat16*>(hidden_in), static_cast<const __nv_bfloat16*>(nk_w),
      static_cast<const __nv_bfloat16*>(nq_w), T, N, H, eps);
  k_q4_ple_conv_residual_bf16<<<T * H, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_h), static_cast<float*>(history),
      static_cast<float*>(norm_gated_tmp), static_cast<const __nv_bfloat16*>(value_p),
      static_cast<const float*>(gate_tmp), static_cast<const __nv_bfloat16*>(norm_conv_w),
      static_cast<const __nv_bfloat16*>(conv_w), T, N, H, eps);
  int32_t D = N * H;
  int64_t tot = static_cast<int64_t>(T) * D;
  k_q4_ple_conv_apply_bf16<<<static_cast<int32_t>((tot + 255) / 256), 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_h), static_cast<const float*>(history),
      static_cast<const float*>(norm_gated_tmp), static_cast<const __nv_bfloat16*>(value_p),
      static_cast<const float*>(gate_tmp), static_cast<const __nv_bfloat16*>(conv_w), T, N, H);
  k_q4_ple_history_update<<<(D + 255) / 256, 256, 0, st>>>(
      static_cast<float*>(history), static_cast<const float*>(norm_gated_tmp), T, D);
  return q4_check(cudaGetLastError());
}

Q4_API int32_t aiko_q4_router_topk8(
    void* topk_ids, void* topk_w, const void* logits,
    int32_t M, int32_t num_experts, int32_t top_k, uint64_t stream) {
  if (M <= 0) return 0;
  k_q4_router_topk8<<<M, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<int32_t*>(topk_ids), static_cast<float*>(topk_w),
      static_cast<const float*>(logits), num_experts, top_k);
  return q4_check(cudaGetLastError());
}

Q4_API int32_t aiko_q4_nvfp4_moe_bf16(
    void* out, void* inter_tmp, const void* x,
    const void* topk_ids, const void* topk_w,
    const void* w_gate, const void* s_gate, const void* s2_gate,
    const void* w_up, const void* s_up, const void* s2_up,
    const void* w_down, const void* s_down, const void* s2_down,
    int32_t M, int32_t top_k, int32_t H, int32_t inter, uint64_t stream) {
  if (M <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  dim3 g1((inter + 7) / 8, M * top_k);
  k_q4_nvfp4_moe_gate_up_silu<<<g1, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(inter_tmp), static_cast<const __nv_bfloat16*>(x),
      static_cast<const int32_t*>(topk_ids),
      static_cast<const uint8_t*>(w_gate), static_cast<const uint8_t*>(s_gate), static_cast<const float*>(s2_gate),
      static_cast<const uint8_t*>(w_up), static_cast<const uint8_t*>(s_up), static_cast<const float*>(s2_up),
      M, top_k, H, inter);
  dim3 g2((H + 3) / 4, M);
  k_q4_nvfp4_moe_down_accum<<<g2, 128, 0, st>>>(
      static_cast<__nv_bfloat16*>(out), static_cast<const __nv_bfloat16*>(inter_tmp),
      static_cast<const int32_t*>(topk_ids), static_cast<const float*>(topk_w),
      static_cast<const uint8_t*>(w_down), static_cast<const uint8_t*>(s_down), static_cast<const float*>(s2_down),
      M, top_k, H, inter);
  return q4_check(cudaGetLastError());
}

Q4_API int32_t aiko_q4_add_gated_shared_bf16(
    void* routed, const void* shared, const void* gate_logit, int32_t M, int32_t H, uint64_t stream) {
  if (M <= 0) return 0;
  dim3 grid((H + 255) / 256, M);
  k_q4_add_gated_shared_bf16<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(routed), static_cast<const __nv_bfloat16*>(shared),
      static_cast<const __nv_bfloat16*>(gate_logit), M, H);
  return q4_check(cudaGetLastError());
}

Q4_API int32_t aiko_q4_qsa_split_q_gate_norm_rope(
    void* q_out, void* gate_out, const void* qg_in, const void* q_norm_w,
    const void* positions, int32_t M, int32_t n_q, int32_t head_dim, int32_t n_rot,
    float rope_theta, float eps, uint64_t stream) {
  if (M <= 0) return 0;
  dim3 grid(M, n_q);
  k_q4_qsa_split_q_gate_norm_rope<<<grid, head_dim, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(q_out), static_cast<__nv_bfloat16*>(gate_out),
      static_cast<const __nv_bfloat16*>(qg_in), static_cast<const __nv_bfloat16*>(q_norm_w),
      static_cast<const int32_t*>(positions), M, n_q, head_dim, n_rot, rope_theta, eps);
  return q4_check(cudaGetLastError());
}

Q4_API int32_t aiko_q4_sigmoid_mul_bf16(
    void* out, const void* x, const void* g, int64_t n, uint64_t stream) {
  if (n <= 0) return 0;
  k_q4_sigmoid_mul_bf16<<<static_cast<int32_t>((n + 255) / 256), 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(out), static_cast<const __nv_bfloat16*>(x),
      static_cast<const __nv_bfloat16*>(g), n);
  return q4_check(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 6. Broadcast Embed -> 4-stream Residual R [T, hc * H]
// ---------------------------------------------------------------------------
__global__ void k_q4_broadcast_embed_bf16(
    __nv_bfloat16* __restrict__ r_out,
    const __nv_bfloat16* __restrict__ emb_table,
    const int32_t* __restrict__ ids,
    int32_t T,
    int32_t H,
    int32_t hc) {
  const int32_t t = blockIdx.y;
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t total = H * hc;
  if (t >= T || i >= total) return;
  const int32_t tok = ids[t];
  const int32_t d = i % H;
  r_out[static_cast<int64_t>(t) * total + i] =
      emb_table[static_cast<int64_t>(tok) * H + d];
}

Q4_API int32_t aiko_q4_broadcast_embed_bf16(
    void* r_out, const void* emb_table, const void* ids,
    int32_t T, int32_t H, int32_t hc, uint64_t stream) {
  if (T <= 0) return 0;
  dim3 grid((H * hc + 255) / 256, T);
  k_q4_broadcast_embed_bf16<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(r_out),
      static_cast<const __nv_bfloat16*>(emb_table),
      static_cast<const int32_t*>(ids),
      T, H, hc);
  return q4_check(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 7. GDN (16K/32V/128d, conv=4, sigmoid output gate)
//    Matches basalt-ref/src/models/qwen4exp/kernels/native_gdn*.cu
// ---------------------------------------------------------------------------
// Coalesced [slots, 3, C] conv_state layout + coalesced [slots, h_v, 128_v, 128_k] ssm_state!
__global__ void k_q4_gdn_conv_silu_seq(
    float* __restrict__ qkv_silu_f32,          // [T, C] FP32
    float* __restrict__ conv_state,            // [slots, 3, C] FP32
    const __nv_bfloat16* __restrict__ qkv_in,  // [T, C] BF16
    const __nv_bfloat16* __restrict__ conv_w,  // [C, 4] BF16
    const int32_t* __restrict__ prev_slot_ptr, // non-null => read from device
    int32_t prev_slot_imm,
    const int32_t* __restrict__ dst_slots,     // [T] if per_tok else [1]
    int32_t T,
    int32_t C,
    int32_t has_init,
    int32_t slot_per_tok) {
  const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const int32_t prev_slot = prev_slot_ptr ? prev_slot_ptr[0] : prev_slot_imm;
  float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
  if (has_init && prev_slot >= 0) {
    const int64_t sbase = static_cast<int64_t>(prev_slot) * 3 * C;
    h0 = conv_state[sbase + 0LL * C + c];
    h1 = conv_state[sbase + 1LL * C + c];
    h2 = conv_state[sbase + 2LL * C + c];
  }
  const float w0 = __bfloat162float(conv_w[static_cast<int64_t>(c) * 4 + 0]);
  const float w1 = __bfloat162float(conv_w[static_cast<int64_t>(c) * 4 + 1]);
  const float w2 = __bfloat162float(conv_w[static_cast<int64_t>(c) * 4 + 2]);
  const float w3 = __bfloat162float(conv_w[static_cast<int64_t>(c) * 4 + 3]);

  for (int32_t t = 0; t < T; ++t) {
    const float x = __bfloat162float(qkv_in[static_cast<int64_t>(t) * C + c]);
    const float s = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3)));
    qkv_silu_f32[static_cast<int64_t>(t) * C + c] = q4_silu(s);
    h0 = h1;
    h1 = h2;
    h2 = x;
    if (slot_per_tok) {
      const int64_t dbase = static_cast<int64_t>(dst_slots[t]) * 3 * C;
      conv_state[dbase + 0LL * C + c] = h0;
      conv_state[dbase + 1LL * C + c] = h1;
      conv_state[dbase + 2LL * C + c] = h2;
    }
  }
  if (!slot_per_tok) {
    const int64_t dbase = static_cast<int64_t>(dst_slots[0]) * 3 * C;
    conv_state[dbase + 0LL * C + c] = h0;
    conv_state[dbase + 1LL * C + c] = h1;
    conv_state[dbase + 2LL * C + c] = h2;
  }
}

__global__ void k_q4_gdn_conv_silu_batch(
    float* __restrict__ qkv_silu_f32,          // [B, C] FP32
    float* __restrict__ conv_state,            // [slots, 3, C] FP32
    const __nv_bfloat16* __restrict__ qkv_in,  // [B, C] BF16
    const __nv_bfloat16* __restrict__ conv_w,  // [C, 4] BF16
    const int32_t* __restrict__ prev_slots,    // [B]
    const int32_t* __restrict__ dst_slots,     // [B]
    int32_t B,
    int32_t C) {
  const int32_t b = blockIdx.y;
  const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= B || c >= C) return;
  const int64_t sbase = static_cast<int64_t>(prev_slots[b]) * 3 * C;
  const float h0 = conv_state[sbase + 0LL * C + c];
  const float h1 = conv_state[sbase + 1LL * C + c];
  const float h2 = conv_state[sbase + 2LL * C + c];
  const float x = __bfloat162float(qkv_in[static_cast<int64_t>(b) * C + c]);
  const float w0 = __bfloat162float(conv_w[static_cast<int64_t>(c) * 4 + 0]);
  const float w1 = __bfloat162float(conv_w[static_cast<int64_t>(c) * 4 + 1]);
  const float w2 = __bfloat162float(conv_w[static_cast<int64_t>(c) * 4 + 2]);
  const float w3 = __bfloat162float(conv_w[static_cast<int64_t>(c) * 4 + 3]);
  qkv_silu_f32[static_cast<int64_t>(b) * C + c] = q4_silu(fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3))));
  const int64_t dbase = static_cast<int64_t>(dst_slots[b]) * 3 * C;
  conv_state[dbase + 0LL * C + c] = h1;
  conv_state[dbase + 1LL * C + c] = h2;
  conv_state[dbase + 2LL * C + c] = x;
}

__global__ void k_q4_gdn_l2_norm_qk(
    float* __restrict__ qkv_silu_f32, // [T, C] (first 2*h_k*128 elems are Q, K)
    int32_t T,
    int32_t C,
    int32_t n_qk_heads, // 2 * h_k (32)
    float eps) {
  const int32_t t = blockIdx.y;
  const int32_t hd = blockIdx.x; // 0 .. 2*h_k - 1
  if (t >= T || hd >= n_qk_heads) return;
  const int32_t lane = threadIdx.x; // 32 threads, 4 dims/lane (128 dims)
  float* row = qkv_silu_f32 + static_cast<int64_t>(t) * C + static_cast<int64_t>(hd) * 128;
  float v0 = row[lane];
  float v1 = row[lane + 32];
  float v2 = row[lane + 64];
  float v3 = row[lane + 96];
  float sq = q4_warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
  const float inv = rsqrtf(sq + eps);
  row[lane] = v0 * inv;
  row[lane + 32] = v1 * inv;
  row[lane + 64] = v2 * inv;
  row[lane + 96] = v3 * inv;
}

__global__ void k_q4_gdn_gates(
    float* __restrict__ g_out,                // [T, h_v] FP32
    float* __restrict__ beta_out,             // [T, h_v] FP32
    const __nv_bfloat16* __restrict__ a_in,   // [T, h_v] BF16
    const __nv_bfloat16* __restrict__ b_in,   // [T, h_v] BF16
    const __nv_bfloat16* __restrict__ dt_bias,// [h_v] BF16
    const __nv_bfloat16* __restrict__ a_log,  // [h_v] BF16
    int32_t T,
    int32_t h_v) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= T * h_v) return;
  const int32_t hv = idx % h_v;
  const float av = __bfloat162float(a_in[idx]) + __bfloat162float(dt_bias[hv]);
  const float al = -expf(__bfloat162float(a_log[hv]));
  g_out[idx] = q4_softplus(av) * al;
  beta_out[idx] = q4_sigmoid(__bfloat162float(b_in[idx]));
}


} // extern "C"

__device__ __forceinline__ void q4_cp_async_cg_16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :
               : "r"(smem_addr), "l"(gmem_src)
               : "memory");
#else
  *static_cast<uint4*>(smem_dst) = *static_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void q4_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void q4_cp_async_wait0() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void q4_cp_async_wait1() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
}

constexpr int Q4_GDN_LANES = 8;
constexpr int Q4_GDN_STAGE = 8;
constexpr int Q4_GDN_KEYS = 128 / Q4_GDN_LANES; // 16 k-dims/thread

template <int Rows>
struct __align__(16) Q4GdnStage {
  float q[Q4_GDN_STAGE][128];
  float k[Q4_GDN_STAGE][128];
  float v[Q4_GDN_STAGE][Rows];
  float g_exp[Q4_GDN_STAGE];
  float beta[Q4_GDN_STAGE];
};

// NemoChonk-style 8-lane/row, double-buffered cp.async SMEM GDN scan (100% FP32-exact).
// Shares 1 Q/K/g/beta load across `Rows` v-rows, precomputes expf(g) once/token,
// and pipelines `o` (prev output) + `kv` into a single 3-hop shuffle loop (10 -> 3 hops/tok).
template <int Rows>
__global__ void __launch_bounds__(Rows * Q4_GDN_LANES) k_q4_gdn_ssm_seq_smem(
    float* __restrict__ out_f32,              // [T, h_v * 128] FP32
    float* __restrict__ ssm_state,            // [slots, h_v, 128_v, 128_k] FP32
    const float* __restrict__ qkv_silu_f32,   // [T, C] FP32
    const float* __restrict__ g_in,           // [T, h_v] FP32
    const float* __restrict__ beta_in,        // [T, h_v] FP32
    const int32_t* __restrict__ prev_slot_ptr,
    int32_t prev_slot_imm,
    const int32_t* __restrict__ dst_slots,
    int32_t T,
    int32_t C,
    int32_t h_k,
    int32_t h_v,
    int32_t has_init,
    int32_t repeat_interleave,
    float q_scale,
    int32_t snap_tok_idx = -1,
    int32_t snap_slot = -1) {
  constexpr int kThreads = Rows * Q4_GDN_LANES;
  constexpr int kVUnits = Rows / 4;          // 2 for Rows=8, 4 for Rows=16
  constexpr int kUnitsPerTok = 64 + kVUnits; // 32 q + 32 k + kVUnits v (16B each)
  constexpr int kTotalUnits = Q4_GDN_STAGE * kUnitsPerTok;
  constexpr int kLoads = (kTotalUnits + kThreads - 1) / kThreads;

  __shared__ __align__(16) Q4GdnStage<Rows> stages[2];

  const int32_t hv = blockIdx.x;
  const int32_t first = blockIdx.y * Rows;
  if (hv >= h_v || first >= 128 || T <= 0) return;

  const int32_t tid = threadIdx.x;
  const int32_t l = tid & (Q4_GDN_LANES - 1);
  const int32_t at = tid / Q4_GDN_LANES;
  const int32_t row = first + at;
  const int32_t prev_slot = prev_slot_ptr ? prev_slot_ptr[0] : prev_slot_imm;
  const int32_t qh = repeat_interleave ? (hv / (h_v / h_k)) : (hv % h_k);
  const int64_t slot_stride = static_cast<int64_t>(h_v) * 128 * 128;
  const int64_t head_stride = 128 * 128;
  const int64_t row_off = static_cast<int64_t>(row) * 128;

  const int32_t q_base = qh * 128;
  const int32_t k_base = (h_k + qh) * 128;
  const int32_t v_base = (2 * h_k + hv) * 128 + first;

  float s[Q4_GDN_KEYS];
  if (has_init && prev_slot >= 0) {
    const float4* st4 = reinterpret_cast<const float4*>(
        ssm_state + static_cast<int64_t>(prev_slot) * slot_stride +
        static_cast<int64_t>(hv) * head_stride + row_off);
#pragma unroll
    for (int j = 0; j < Q4_GDN_KEYS / 4; ++j) {
      const float4 f = st4[l + Q4_GDN_LANES * j];
      s[4 * j + 0] = f.x; s[4 * j + 1] = f.y; s[4 * j + 2] = f.z; s[4 * j + 3] = f.w;
    }
  } else {
#pragma unroll
    for (int j = 0; j < Q4_GDN_KEYS; ++j) s[j] = 0.0f;
  }

  const auto fetch = [&](int32_t st_idx, Q4GdnStage<Rows>& dst) {
    const int32_t t0 = st_idx * Q4_GDN_STAGE;
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const int unit = i * kThreads + tid;
      if (unit >= kTotalUnits) continue;
      const int j = unit / kUnitsPerTok;
      const int u = unit - j * kUnitsPerTok;
      const int t = t0 + j;
      if (t >= T) continue;
      const float* trow = qkv_silu_f32 + static_cast<int64_t>(t) * C;
      void* smem_p;
      const void* gmem_p;
      if (u < 32) {
        smem_p = reinterpret_cast<uint4*>(dst.q[j]) + u;
        gmem_p = reinterpret_cast<const uint4*>(trow + q_base) + u;
      } else if (u < 64) {
        const int uk = u - 32;
        smem_p = reinterpret_cast<uint4*>(dst.k[j]) + uk;
        gmem_p = reinterpret_cast<const uint4*>(trow + k_base) + uk;
      } else {
        const int uv = u - 64;
        smem_p = reinterpret_cast<uint4*>(dst.v[j]) + uv;
        gmem_p = reinterpret_cast<const uint4*>(trow + v_base) + uv;
      }
      q4_cp_async_cg_16(smem_p, gmem_p);
    }
    if (tid < Q4_GDN_STAGE) {
      const int t = t0 + tid;
      if (t < T) {
        dst.g_exp[tid] = expf(__ldg(g_in + static_cast<int64_t>(t) * h_v + hv));
        dst.beta[tid] = __ldg(beta_in + static_cast<int64_t>(t) * h_v + hv);
      }
    }
    q4_cp_async_commit();
  };

  fetch(0, stages[0]);
  q4_cp_async_wait0();
  __syncthreads();

  float o = 0.0f;
  const int32_t n_stages = (T + Q4_GDN_STAGE - 1) / Q4_GDN_STAGE;
  for (int32_t st_idx = 0; st_idx < n_stages; ++st_idx) {
    const int32_t cur = st_idx & 1;
    const bool has_nxt = (st_idx + 1 < n_stages);
    if (has_nxt) {
      fetch(st_idx + 1, stages[cur ^ 1]);
    }
    const Q4GdnStage<Rows>& z = stages[cur];
    const int32_t t0 = st_idx * Q4_GDN_STAGE;
    const int32_t c_len = (T - t0 < Q4_GDN_STAGE) ? (T - t0) : Q4_GDN_STAGE;
#pragma unroll 1
    for (int32_t j = 0; j < c_len; ++j) {
      const int32_t t = t0 + j;
      float kv = 0.0f;
      float k_reg[Q4_GDN_KEYS];
      const float4* k4 = reinterpret_cast<const float4*>(z.k[j]);
#pragma unroll
      for (int i = 0; i < Q4_GDN_KEYS / 4; ++i) {
        const float4 f = k4[l + Q4_GDN_LANES * i];
        k_reg[4 * i + 0] = f.x; k_reg[4 * i + 1] = f.y;
        k_reg[4 * i + 2] = f.z; k_reg[4 * i + 3] = f.w;
        kv = fmaf(f.x, s[4 * i + 0], fmaf(f.y, s[4 * i + 1],
             fmaf(f.z, s[4 * i + 2], fmaf(f.w, s[4 * i + 3], kv))));
      }
      // Single 3-hop warp reduction for BOTH current `kv` and previous token `o`!
#pragma unroll
      for (int m = 1; m < Q4_GDN_LANES; m <<= 1) {
        kv += __shfl_xor_sync(0xffffffffu, kv, m);
        o  += __shfl_xor_sync(0xffffffffu, o,  m);
      }
      if (t > 0 && l == 0) {
        out_f32[(static_cast<int64_t>(t - 1) * h_v + hv) * 128 + row] = o * q_scale;
      }
      const float gv = z.g_exp[j];
      const float bv = z.beta[j];
      const float vv = z.v[j][at];
      const float delta = (vv - gv * kv) * bv;
      const float4* q4 = reinterpret_cast<const float4*>(z.q[j]);
      o = 0.0f;
#pragma unroll
      for (int i = 0; i < Q4_GDN_KEYS / 4; ++i) {
        s[4 * i + 0] = fmaf(k_reg[4 * i + 0], delta, gv * s[4 * i + 0]);
        s[4 * i + 1] = fmaf(k_reg[4 * i + 1], delta, gv * s[4 * i + 1]);
        s[4 * i + 2] = fmaf(k_reg[4 * i + 2], delta, gv * s[4 * i + 2]);
        s[4 * i + 3] = fmaf(k_reg[4 * i + 3], delta, gv * s[4 * i + 3]);
        const float4 qf = q4[l + Q4_GDN_LANES * i];
        o = fmaf(qf.x, s[4 * i + 0], fmaf(qf.y, s[4 * i + 1],
            fmaf(qf.z, s[4 * i + 2], fmaf(qf.w, s[4 * i + 3], o))));
      }
      if (snap_tok_idx > 0 && t + 1 == snap_tok_idx && snap_slot >= 0) {
        float4* snap4 = reinterpret_cast<float4*>(
            ssm_state + static_cast<int64_t>(snap_slot) * slot_stride +
            static_cast<int64_t>(hv) * head_stride + row_off);
#pragma unroll
        for (int i = 0; i < Q4_GDN_KEYS / 4; ++i) {
          snap4[l + Q4_GDN_LANES * i] = make_float4(s[4 * i + 0], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]);
        }
      }
    }
    if (has_nxt) q4_cp_async_wait0();
    __syncthreads();
  }

#pragma unroll
  for (int m = 1; m < Q4_GDN_LANES; m <<= 1) {
    o += __shfl_xor_sync(0xffffffffu, o, m);
  }
  if (l == 0) {
    out_f32[(static_cast<int64_t>(T - 1) * h_v + hv) * 128 + row] = o * q_scale;
  }

  float4* dst4 = reinterpret_cast<float4*>(
      ssm_state + static_cast<int64_t>(dst_slots[0]) * slot_stride +
      static_cast<int64_t>(hv) * head_stride + row_off);
#pragma unroll
  for (int j = 0; j < Q4_GDN_KEYS / 4; ++j) {
    dst4[l + Q4_GDN_LANES * j] = make_float4(s[4 * j + 0], s[4 * j + 1], s[4 * j + 2], s[4 * j + 3]);
  }
}

extern "C" {

// 1 warp per (hv, col), 4 k-dims/lane in registers, COALESCED v-major [slots, h_v, 128_v, 128_k]!
__global__ void k_q4_gdn_ssm_seq(
    float* __restrict__ out_f32,              // [T, h_v * 128] FP32
    float* __restrict__ ssm_state,            // [slots, h_v, 128_v, 128_k] FP32 (coalesced!)
    const float* __restrict__ qkv_silu_f32,
    const float* __restrict__ g_in,
    const float* __restrict__ beta_in,
    const int32_t* __restrict__ prev_slot_ptr,
    int32_t prev_slot_imm,
    const int32_t* __restrict__ dst_slots,
    int32_t T,
    int32_t C,
    int32_t h_k,
    int32_t h_v,
    int32_t has_init,
    int32_t slot_per_tok,
    int32_t repeat_interleave,
    float q_scale) {
  const int32_t hv = blockIdx.x;
  const int32_t col = blockIdx.y; // 0..127 (v dim)
  const int32_t lane = threadIdx.x; // 0..31 (k dims, coalesced!)
  if (hv >= h_v || col >= 128) return;
  const int32_t prev_slot = prev_slot_ptr ? prev_slot_ptr[0] : prev_slot_imm;
  const int32_t qh = repeat_interleave ? (hv / (h_v / h_k)) : (hv % h_k);
  const int64_t slot_stride = static_cast<int64_t>(h_v) * 128 * 128;
  const int64_t head_stride = 128 * 128;
  const int64_t row_off = static_cast<int64_t>(col) * 128;

  float4 s_vec = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (has_init && prev_slot >= 0) {
    const float4* st4 = reinterpret_cast<const float4*>(
        ssm_state + static_cast<int64_t>(prev_slot) * slot_stride +
        static_cast<int64_t>(hv) * head_stride + row_off);
    s_vec = st4[lane];
  }
  float s0 = s_vec.x, s1 = s_vec.y, s2 = s_vec.z, s3 = s_vec.w;
  const int32_t q_base = qh * 128;
  const int32_t k_base = (h_k + qh) * 128;
  const int32_t v_base = (2 * h_k + hv) * 128;

  const int32_t k0 = lane << 2;
  for (int32_t t = 0; t < T; ++t) {
    const float* row = qkv_silu_f32 + static_cast<int64_t>(t) * C;
    const float4 kf = *reinterpret_cast<const float4*>(row + k_base + k0);
    const float4 qf = *reinterpret_cast<const float4*>(row + q_base + k0);
    const float gv = expf(__ldg(g_in + static_cast<int64_t>(t) * h_v + hv));
    const float bv = __ldg(beta_in + static_cast<int64_t>(t) * h_v + hv);
    const float vv = row[v_base + col];

    const float kv = q4_warp_sum(fmaf(s0, kf.x, fmaf(s1, kf.y, fmaf(s2, kf.z, s3 * kf.w))));
    const float delta = (vv - gv * kv) * bv;
    s0 = fmaf(kf.x, delta, gv * s0);
    s1 = fmaf(kf.y, delta, gv * s1);
    s2 = fmaf(kf.z, delta, gv * s2);
    s3 = fmaf(kf.w, delta, gv * s3);
    const float att = q4_warp_sum(fmaf(s0, qf.x, fmaf(s1, qf.y, fmaf(s2, qf.z, s3 * qf.w))));
    if (lane == 0) {
      out_f32[(static_cast<int64_t>(t) * h_v + hv) * 128 + col] = att * q_scale;
    }
    if (slot_per_tok) {
      float4* dst4 = reinterpret_cast<float4*>(
          ssm_state + static_cast<int64_t>(dst_slots[t]) * slot_stride +
          static_cast<int64_t>(hv) * head_stride + row_off);
      dst4[lane] = make_float4(s0, s1, s2, s3);
    }
  }
  if (!slot_per_tok) {
    float4* dst4 = reinterpret_cast<float4*>(
        ssm_state + static_cast<int64_t>(dst_slots[0]) * slot_stride +
        static_cast<int64_t>(hv) * head_stride + row_off);
    dst4[lane] = make_float4(s0, s1, s2, s3);
  }
}

__global__ void k_q4_gdn_ssm_batch(
    float* __restrict__ out_f32,              // [B, h_v * 128] FP32
    float* __restrict__ ssm_state,            // [slots, h_v, 128_v, 128_k] FP32
    const float* __restrict__ qkv_silu_f32,   // [B, C]
    const float* __restrict__ g_in,           // [B, h_v]
    const float* __restrict__ beta_in,        // [B, h_v]
    const int32_t* __restrict__ prev_slots,   // [B]
    const int32_t* __restrict__ dst_slots,    // [B]
    int32_t B,
    int32_t C,
    int32_t h_k,
    int32_t h_v,
    int32_t repeat_interleave,
    float q_scale) {
  const int32_t hv = blockIdx.x;
  const int32_t col = blockIdx.y;
  const int32_t b = blockIdx.z;
  const int32_t lane = threadIdx.x;
  if (hv >= h_v || col >= 128 || b >= B) return;
  const int32_t qh = repeat_interleave ? (hv / (h_v / h_k)) : (hv % h_k);
  const int64_t slot_stride = static_cast<int64_t>(h_v) * 128 * 128;
  const int64_t head_stride = 128 * 128;
  const int64_t row_off = static_cast<int64_t>(col) * 128;

  const float4 sv = reinterpret_cast<const float4*>(
      ssm_state + static_cast<int64_t>(prev_slots[b]) * slot_stride +
      static_cast<int64_t>(hv) * head_stride + row_off)[lane];
  float s0 = sv.x, s1 = sv.y, s2 = sv.z, s3 = sv.w;

  const float* row = qkv_silu_f32 + static_cast<int64_t>(b) * C;
  const int32_t q_base = qh * 128;
  const int32_t k_base = (h_k + qh) * 128;
  const int32_t v_base = (2 * h_k + hv) * 128;
  const int32_t k0 = lane << 2;
  const float4 kf = *reinterpret_cast<const float4*>(row + k_base + k0);
  const float4 qf = *reinterpret_cast<const float4*>(row + q_base + k0);
  const float gv = expf(g_in[static_cast<int64_t>(b) * h_v + hv]);
  const float bv = beta_in[static_cast<int64_t>(b) * h_v + hv];
  const float vv = row[v_base + col];

  const float kv = q4_warp_sum(fmaf(s0, kf.x, fmaf(s1, kf.y, fmaf(s2, kf.z, s3 * kf.w))));
  const float delta = (vv - gv * kv) * bv;
  s0 = fmaf(kf.x, delta, gv * s0);
  s1 = fmaf(kf.y, delta, gv * s1);
  s2 = fmaf(kf.z, delta, gv * s2);
  s3 = fmaf(kf.w, delta, gv * s3);
  const float att = q4_warp_sum(fmaf(s0, qf.x, fmaf(s1, qf.y, fmaf(s2, qf.z, s3 * qf.w))));
  if (lane == 0) {
    out_f32[(static_cast<int64_t>(b) * h_v + hv) * 128 + col] = att * q_scale;
  }
  reinterpret_cast<float4*>(
      ssm_state + static_cast<int64_t>(dst_slots[b]) * slot_stride +
      static_cast<int64_t>(hv) * head_stride + row_off)[lane] = make_float4(s0, s1, s2, s3);
}

__global__ void k_q4_gdn_out_norm_sigmoid_bf16(
    __nv_bfloat16* __restrict__ out_bf16,    // [T, h_v * 128] BF16
    const float* __restrict__ ssm_out_f32,   // [T, h_v * 128] FP32
    const __nv_bfloat16* __restrict__ z_bf16,// [T, h_v * 128] BF16
    const __nv_bfloat16* __restrict__ norm_w,// [128] BF16
    int32_t T,
    int32_t h_v,
    float eps) {
  const int32_t t = blockIdx.y;
  const int32_t hv = blockIdx.x;
  if (t >= T || hv >= h_v) return;
  const int32_t lane = threadIdx.x; // 32 threads, 4 dims/lane
  const int64_t off = (static_cast<int64_t>(t) * h_v + hv) * 128;
  float v0 = ssm_out_f32[off + lane];
  float v1 = ssm_out_f32[off + lane + 32];
  float v2 = ssm_out_f32[off + lane + 64];
  float v3 = ssm_out_f32[off + lane + 96];
  float sq = q4_warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
  const float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
  out_bf16[off + lane] = __float2bfloat16(
      v0 * inv * __bfloat162float(norm_w[lane]) * q4_sigmoid(__bfloat162float(z_bf16[off + lane])));
  out_bf16[off + lane + 32] = __float2bfloat16(
      v1 * inv * __bfloat162float(norm_w[lane + 32]) * q4_sigmoid(__bfloat162float(z_bf16[off + lane + 32])));
  out_bf16[off + lane + 64] = __float2bfloat16(
      v2 * inv * __bfloat162float(norm_w[lane + 64]) * q4_sigmoid(__bfloat162float(z_bf16[off + lane + 64])));
  out_bf16[off + lane + 96] = __float2bfloat16(
      v3 * inv * __bfloat162float(norm_w[lane + 96]) * q4_sigmoid(__bfloat162float(z_bf16[off + lane + 96])));
}

Q4_API int32_t aiko_q4_gdn_forward_devslot(
    void* out_bf16,
    void* conv_state,
    void* ssm_state,
    void* qkv_silu_f32,
    void* g_tmp,
    void* beta_tmp,
    void* ssm_out_f32,
    const void* qkv_bf16,
    const void* z_bf16,
    const void* a_bf16,
    const void* b_bf16,
    const void* conv_w,
    const void* dt_bias,
    const void* a_log,
    const void* norm_w,
    const void* prev_slots_dev,
    const void* dst_slots_dev,
    int32_t B,
    int32_t T,
    int32_t h_k,
    int32_t h_v,
    int32_t has_init,
    int32_t slot_per_tok,
    int32_t repeat_interleave,
    float eps,
    uint64_t stream) {
  if (B <= 0 || T <= 0) return 0;
  const int32_t C = (2 * h_k + h_v) * 128;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  if (B > 1) {
    dim3 gc((C + 255) / 256, B);
    k_q4_gdn_conv_silu_batch<<<gc, 256, 0, st>>>(
        static_cast<float*>(qkv_silu_f32), static_cast<float*>(conv_state),
        static_cast<const __nv_bfloat16*>(qkv_bf16), static_cast<const __nv_bfloat16*>(conv_w),
        static_cast<const int32_t*>(prev_slots_dev), static_cast<const int32_t*>(dst_slots_dev),
        B, C);
    k_q4_gdn_l2_norm_qk<<<dim3(2 * h_k, B), 32, 0, st>>>(
        static_cast<float*>(qkv_silu_f32), B, C, 2 * h_k, eps);
    k_q4_gdn_gates<<<(B * h_v + 255) / 256, 256, 0, st>>>(
        static_cast<float*>(g_tmp), static_cast<float*>(beta_tmp),
        static_cast<const __nv_bfloat16*>(a_bf16), static_cast<const __nv_bfloat16*>(b_bf16),
        static_cast<const __nv_bfloat16*>(dt_bias), static_cast<const __nv_bfloat16*>(a_log),
        B, h_v);
    k_q4_gdn_ssm_batch<<<dim3(h_v, 128, B), 32, 0, st>>>(
        static_cast<float*>(ssm_out_f32), static_cast<float*>(ssm_state),
        static_cast<const float*>(qkv_silu_f32),
        static_cast<const float*>(g_tmp), static_cast<const float*>(beta_tmp),
        static_cast<const int32_t*>(prev_slots_dev), static_cast<const int32_t*>(dst_slots_dev),
        B, C, h_k, h_v, repeat_interleave, 1.0f / sqrtf(128.0f));
    k_q4_gdn_out_norm_sigmoid_bf16<<<dim3(h_v, B), 32, 0, st>>>(
        static_cast<__nv_bfloat16*>(out_bf16), static_cast<const float*>(ssm_out_f32),
        static_cast<const __nv_bfloat16*>(z_bf16), static_cast<const __nv_bfloat16*>(norm_w),
        B, h_v, eps);
    return q4_check(cudaGetLastError());
  }
  k_q4_gdn_conv_silu_seq<<<(C + 255) / 256, 256, 0, st>>>(
      static_cast<float*>(qkv_silu_f32), static_cast<float*>(conv_state),
      static_cast<const __nv_bfloat16*>(qkv_bf16), static_cast<const __nv_bfloat16*>(conv_w),
      static_cast<const int32_t*>(prev_slots_dev), 0, static_cast<const int32_t*>(dst_slots_dev),
      T, C, has_init, slot_per_tok);
  k_q4_gdn_l2_norm_qk<<<dim3(2 * h_k, T), 32, 0, st>>>(
      static_cast<float*>(qkv_silu_f32), T, C, 2 * h_k, eps);
  k_q4_gdn_gates<<<(T * h_v + 255) / 256, 256, 0, st>>>(
      static_cast<float*>(g_tmp), static_cast<float*>(beta_tmp),
      static_cast<const __nv_bfloat16*>(a_bf16), static_cast<const __nv_bfloat16*>(b_bf16),
      static_cast<const __nv_bfloat16*>(dt_bias), static_cast<const __nv_bfloat16*>(a_log),
      T, h_v);
  if (T >= 64 && !slot_per_tok) {
    k_q4_gdn_ssm_seq_smem<16><<<dim3(h_v, 128 / 16), 16 * Q4_GDN_LANES, 0, st>>>(
        static_cast<float*>(ssm_out_f32), static_cast<float*>(ssm_state),
        static_cast<const float*>(qkv_silu_f32),
        static_cast<const float*>(g_tmp), static_cast<const float*>(beta_tmp),
        static_cast<const int32_t*>(prev_slots_dev), 0, static_cast<const int32_t*>(dst_slots_dev),
        T, C, h_k, h_v, has_init, repeat_interleave,
        1.0f / sqrtf(128.0f));
  } else {
    k_q4_gdn_ssm_seq<<<dim3(h_v, 128), 32, 0, st>>>(
        static_cast<float*>(ssm_out_f32), static_cast<float*>(ssm_state),
        static_cast<const float*>(qkv_silu_f32),
        static_cast<const float*>(g_tmp), static_cast<const float*>(beta_tmp),
        static_cast<const int32_t*>(prev_slots_dev), 0, static_cast<const int32_t*>(dst_slots_dev),
        T, C, h_k, h_v, has_init, slot_per_tok, repeat_interleave,
        1.0f / sqrtf(128.0f));
  }
  k_q4_gdn_out_norm_sigmoid_bf16<<<dim3(h_v, T), 32, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_bf16), static_cast<const float*>(ssm_out_f32),
      static_cast<const __nv_bfloat16*>(z_bf16), static_cast<const __nv_bfloat16*>(norm_w),
      T, h_v, eps);
  return q4_check(cudaGetLastError());
}

Q4_API int32_t aiko_q4_gdn_forward_seq(
    void* out_bf16,
    void* conv_state,
    void* ssm_state,
    void* qkv_silu_f32,
    void* g_tmp,
    void* beta_tmp,
    void* ssm_out_f32,
    const void* qkv_bf16,
    const void* z_bf16,
    const void* a_bf16,
    const void* b_bf16,
    const void* conv_w,
    const void* dt_bias,
    const void* a_log,
    const void* norm_w,
    int32_t prev_slot,
    const void* dst_slots,
    int32_t T,
    int32_t h_k,
    int32_t h_v,
    int32_t has_init,
    int32_t slot_per_tok,
    int32_t repeat_interleave,
    float eps,
    uint64_t stream) {
  if (T <= 0) return 0;
  const int32_t C = (2 * h_k + h_v) * 128;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  k_q4_gdn_conv_silu_seq<<<(C + 255) / 256, 256, 0, st>>>(
      static_cast<float*>(qkv_silu_f32), static_cast<float*>(conv_state),
      static_cast<const __nv_bfloat16*>(qkv_bf16), static_cast<const __nv_bfloat16*>(conv_w),
      nullptr, prev_slot, static_cast<const int32_t*>(dst_slots), T, C, has_init, slot_per_tok);
  k_q4_gdn_l2_norm_qk<<<dim3(2 * h_k, T), 32, 0, st>>>(
      static_cast<float*>(qkv_silu_f32), T, C, 2 * h_k, eps);
  k_q4_gdn_gates<<<(T * h_v + 255) / 256, 256, 0, st>>>(
      static_cast<float*>(g_tmp), static_cast<float*>(beta_tmp),
      static_cast<const __nv_bfloat16*>(a_bf16), static_cast<const __nv_bfloat16*>(b_bf16),
      static_cast<const __nv_bfloat16*>(dt_bias), static_cast<const __nv_bfloat16*>(a_log),
      T, h_v);
  if (T >= 64 && !slot_per_tok) {
    k_q4_gdn_ssm_seq_smem<16><<<dim3(h_v, 128 / 16), 16 * Q4_GDN_LANES, 0, st>>>(
        static_cast<float*>(ssm_out_f32), static_cast<float*>(ssm_state),
        static_cast<const float*>(qkv_silu_f32),
        static_cast<const float*>(g_tmp), static_cast<const float*>(beta_tmp),
        nullptr, prev_slot, static_cast<const int32_t*>(dst_slots),
        T, C, h_k, h_v, has_init, repeat_interleave,
        1.0f / sqrtf(128.0f));
  } else {
    k_q4_gdn_ssm_seq<<<dim3(h_v, 128), 32, 0, st>>>(
        static_cast<float*>(ssm_out_f32), static_cast<float*>(ssm_state),
        static_cast<const float*>(qkv_silu_f32),
        static_cast<const float*>(g_tmp), static_cast<const float*>(beta_tmp),
        nullptr, prev_slot, static_cast<const int32_t*>(dst_slots),
        T, C, h_k, h_v, has_init, slot_per_tok, repeat_interleave,
        1.0f / sqrtf(128.0f));
  }
  k_q4_gdn_out_norm_sigmoid_bf16<<<dim3(h_v, T), 32, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_bf16),
      static_cast<const float*>(ssm_out_f32),
      static_cast<const __nv_bfloat16*>(z_bf16),
      static_cast<const __nv_bfloat16*>(norm_w),
      T, h_v, eps);
  return q4_check(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 8. QSA Paged KV Store (head_dim=256, n_rot=64) & 1-Warp Causal/Sparse Attn
// ---------------------------------------------------------------------------
__global__ void k_q4_qsa_store_kv_bf16(
    __nv_bfloat16* __restrict__ k_cache,    // [total_slots, n_kv, 256] BF16
    __nv_bfloat16* __restrict__ v_cache,    // [total_slots, n_kv, 256] BF16
    const __nv_bfloat16* __restrict__ k_in, // [M, n_kv, 256] BF16
    const __nv_bfloat16* __restrict__ v_in, // [M, n_kv, 256] BF16
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ slots,
    int32_t M,
    int32_t n_kv,
    int32_t n_rot,
    float rope_theta,
    float eps) {
  const int32_t m = blockIdx.x;
  const int32_t h = blockIdx.y;
  if (m >= M || h >= n_kv) return;
  const int32_t slot = slots[m];
  if (slot < 0) return;
  const int32_t d = threadIdx.x; // 256
  const int64_t src = (static_cast<int64_t>(m) * n_kv + h) * 256;
  const int64_t dst = (static_cast<int64_t>(slot) * n_kv + h) * 256;
  v_cache[dst + d] = v_in[src + d];

  float v = __bfloat162float(k_in[src + d]);
  __shared__ float smem[8];
  float ws = q4_warp_sum(v * v);
  if ((d & 31) == 0) smem[d >> 5] = ws;
  __syncthreads();
  float tot = (d < 8) ? smem[d] : 0.0f;
  if (d < 32) {
    tot = q4_warp_sum(tot);
    if (d == 0) smem[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
  }
  __syncthreads();
  float normed = v * smem[0] * (1.0f + __bfloat162float(k_norm_w[d]));
  __shared__ float kbuf[256];
  kbuf[d] = normed;
  __syncthreads();
  if (d < n_rot) {
    const int32_t half = n_rot >> 1;
    const int32_t pair = (d < half) ? (d + half) : (d - half);
    const int32_t rc = (d < half) ? d : (d - half);
    const float freq = powf(rope_theta, -2.0f * static_cast<float>(rc) / static_cast<float>(n_rot));
    const float ang = static_cast<float>(positions[m]) * freq;
    const float cs = cosf(ang), sn = sinf(ang);
    normed = (d < half) ? (normed * cs - kbuf[pair] * sn) : (normed * cs + kbuf[pair] * sn);
  }
  k_cache[dst + d] = __float2bfloat16(normed);
}

// 1-warp (32 threads, 8 dims/lane) causal GQA attention (head_dim=256), zero __syncthreads()!
__global__ void k_q4_qsa_attn_bf16(
    __nv_bfloat16* __restrict__ out,        // [M, n_q, 256] BF16
    const __nv_bfloat16* __restrict__ q_in, // [M, n_q, 256] BF16 (already normed+RoPE'd)
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ tok_seq,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t n_q,
    int32_t n_kv,
    float scale) {
  const int32_t q_row = blockIdx.x;
  const int32_t qh = blockIdx.y;
  const int32_t lane = threadIdx.x; // 0..31
  const int32_t seq_idx = tok_seq[q_row];
  const int32_t q_pos = positions[q_row];
  if (q_pos < 0 || seq_idx < 0) return;
  const int32_t kv_h = qh / (n_q / n_kv);
  const int64_t q_off = (static_cast<int64_t>(q_row) * n_q + qh) * 256;

  float q[8], acc[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    q[j] = __bfloat162float(q_in[q_off + lane + j * 32]);
    acc[j] = 0.0f;
  }
  const int32_t* bt = block_tables + static_cast<int64_t>(seq_idx) * max_blocks_per_seq;
  float m_i = -1e30f;
  float l_i = 0.0f;

  for (int32_t kp = 0; kp <= q_pos; ++kp) {
    const int32_t pb = __ldg(bt + (kp >> 6));
    const int32_t slot = (pb << 6) | (kp & 63);
    const int64_t kv_off = (static_cast<int64_t>(slot) * n_kv + kv_h) * 256;
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      dot = fmaf(q[j], __bfloat162float(__ldg(k_cache + kv_off + lane + j * 32)), dot);
    }
    const float score = q4_warp_sum(dot) * scale;
    const float new_m = fmaxf(m_i, score);
    const float p_old = expf(m_i - new_m);
    const float p_new = expf(score - new_m);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[j] = fmaf(__bfloat162float(__ldg(v_cache + kv_off + lane + j * 32)), p_new, acc[j] * p_old);
    }
    l_i = fmaf(l_i, p_old, p_new);
    m_i = new_m;
  }
  const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    out[q_off + lane + j * 32] = __float2bfloat16(acc[j] * inv_l);
  }
}

Q4_API int32_t aiko_q4_qsa_store_kv_bf16(
    void* k_cache, void* v_cache, const void* k_in, const void* v_in,
    const void* k_norm_w, const void* positions, const void* slots,
    int32_t M, int32_t n_kv, int32_t n_rot, float rope_theta, float eps, uint64_t stream) {
  if (M <= 0) return 0;
  dim3 grid(M, n_kv);
  k_q4_qsa_store_kv_bf16<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(k_cache), static_cast<__nv_bfloat16*>(v_cache),
      static_cast<const __nv_bfloat16*>(k_in), static_cast<const __nv_bfloat16*>(v_in),
      static_cast<const __nv_bfloat16*>(k_norm_w),
      static_cast<const int32_t*>(positions), static_cast<const int32_t*>(slots),
      M, n_kv, n_rot, rope_theta, eps);
  return q4_check(cudaGetLastError());
}

Q4_API int32_t aiko_q4_qsa_attn_bf16(
    void* out, const void* q_in, const void* k_cache, const void* v_cache,
    const void* positions, const void* tok_seq, const void* block_tables,
    int32_t max_blocks_per_seq, int32_t M, int32_t n_q, int32_t n_kv, float scale, uint64_t stream) {
  if (M <= 0) return 0;
  dim3 grid(M, n_q);
  k_q4_qsa_attn_bf16<<<grid, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(out), static_cast<const __nv_bfloat16*>(q_in),
      static_cast<const __nv_bfloat16*>(k_cache), static_cast<const __nv_bfloat16*>(v_cache),
      static_cast<const int32_t*>(positions), static_cast<const int32_t*>(tok_seq),
      static_cast<const int32_t*>(block_tables), max_blocks_per_seq, n_q, n_kv, scale);
  return q4_check(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 9. Fused Load-Time GEMM Unpack Kernels (eliminates ~550 launches/step!)
// ---------------------------------------------------------------------------
__global__ void k_q4_split_hc_down_inject_bf16(
    __nv_bfloat16* __restrict__ hc_lo,       // [M, hc_lr] (fused silu(x / hc))
    __nv_bfloat16* __restrict__ hc_inject,   // [M, hc]
    const __nv_bfloat16* __restrict__ fused, // [M, hc_lr + hc]
    int32_t M,
    int32_t hc_lr,
    int32_t hc,
    float inv_hc) {
  if (hc_lr == 256 && hc == 4 && gridDim.y == 1) {
    // Vectorized uint2 (8-byte aligned for stride=260*2=520B!): 4 rows per 256-thread CTA!
    const int32_t tid = threadIdx.x;
    const int32_t m = blockIdx.x * 4 + (tid >> 6);
    const int32_t lane64 = tid & 63;
    if (m >= M) return;
    const uint2* src = reinterpret_cast<const uint2*>(fused + static_cast<int64_t>(m) * 260);
    const uint2 raw = __ldg(src + lane64);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(p[0]);
    const float2 f1 = __bfloat1622float2(p[1]);
    __nv_bfloat162 out2[2];
    out2[0] = __floats2bfloat162_rn(q4_silu(f0.x * inv_hc), q4_silu(f0.y * inv_hc));
    out2[1] = __floats2bfloat162_rn(q4_silu(f1.x * inv_hc), q4_silu(f1.y * inv_hc));
    reinterpret_cast<uint2*>(hc_lo + static_cast<int64_t>(m) * 256)[lane64] =
        *reinterpret_cast<const uint2*>(out2);
    if (lane64 == 0) {
      *reinterpret_cast<uint2*>(hc_inject + static_cast<int64_t>(m) * 4) = __ldg(src + 64);
    }
    return;
  }
  const int32_t m = blockIdx.y;
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t stride = hc_lr + hc;
  if (m >= M || i >= stride) return;
  const __nv_bfloat16 v = fused[static_cast<int64_t>(m) * stride + i];
  if (i < hc_lr) {
    hc_lo[static_cast<int64_t>(m) * hc_lr + i] = __float2bfloat16(q4_silu(__bfloat162float(v) * inv_hc));
  } else {
    hc_inject[static_cast<int64_t>(m) * hc + (i - hc_lr)] = v;
  }
}

__global__ void k_q4_split_gdn_in_bf16(
    __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ z,
    __nv_bfloat16* __restrict__ a,
    __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ fused,
    int32_t M,
    int32_t qkv_dim,
    int32_t z_dim,
    int32_t hv) {
  const int32_t m = blockIdx.y;
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t stride = qkv_dim + z_dim + hv + hv;
  if (m >= M || i >= stride) return;
  const __nv_bfloat16 v = fused[static_cast<int64_t>(m) * stride + i];
  if (i < qkv_dim) {
    qkv[static_cast<int64_t>(m) * qkv_dim + i] = v;
  } else if (i < qkv_dim + z_dim) {
    z[static_cast<int64_t>(m) * z_dim + (i - qkv_dim)] = v;
  } else if (i < qkv_dim + z_dim + hv) {
    a[static_cast<int64_t>(m) * hv + (i - qkv_dim - z_dim)] = v;
  } else {
    b[static_cast<int64_t>(m) * hv + (i - qkv_dim - z_dim - hv)] = v;
  }
}

__global__ void k_q4_split_qsa_qkv_bf16(
    __nv_bfloat16* __restrict__ qg,
    __nv_bfloat16* __restrict__ k,
    __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ fused,
    int32_t M,
    int32_t qg_dim,
    int32_t kv_dim) {
  const int32_t m = blockIdx.y;
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t stride = qg_dim + kv_dim + kv_dim;
  if (m >= M || i >= stride) return;
  const __nv_bfloat16 val = fused[static_cast<int64_t>(m) * stride + i];
  if (i < qg_dim) {
    qg[static_cast<int64_t>(m) * qg_dim + i] = val;
  } else if (i < qg_dim + kv_dim) {
    k[static_cast<int64_t>(m) * kv_dim + (i - qg_dim)] = val;
  } else {
    v[static_cast<int64_t>(m) * kv_dim + (i - qg_dim - kv_dim)] = val;
  }
}

__global__ void k_q4_split_moe_in_bf16(
    float* __restrict__ router_f32,
    __nv_bfloat16* __restrict__ sh_g,
    __nv_bfloat16* __restrict__ sh_u,
    __nv_bfloat16* __restrict__ sh_gate_logit,
    const __nv_bfloat16* __restrict__ fused, // [M, n_exp + inter + inter + 1 + pad]
    int32_t M,
    int32_t n_exp,
    int32_t inter,
    int32_t stride) {
  const int32_t m = blockIdx.y;
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t active = n_exp + inter + inter + 1;
  if (m >= M || i >= active) return;
  const __nv_bfloat16 val = fused[static_cast<int64_t>(m) * stride + i];
  if (i < n_exp) {
    router_f32[static_cast<int64_t>(m) * n_exp + i] = __bfloat162float(val);
  } else if (i < n_exp + inter) {
    sh_g[static_cast<int64_t>(m) * inter + (i - n_exp)] = val;
  } else if (i < n_exp + inter + inter) {
    sh_u[static_cast<int64_t>(m) * inter + (i - n_exp - inter)] = val;
  } else {
    sh_gate_logit[m] = val;
  }
}

// ---------------------------------------------------------------------------
// 10. Native QSA Sparse Indexer (compress_ratio=4, budget=2048 => 512 groups)
//     Exact match to modeling_qwen4_moe.py Qwen4MoeTextQSAIndexer:
//       - q/k layernorm (zero-centered 1.0 + w)
//       - partial RoPE (n_rot=64) at group-start position (pos & ~3)
//       - ReLU sum over 4 index Q heads divided by sqrt(128)
// ---------------------------------------------------------------------------
__global__ void k_q4_qsa_idx_store_k_bf16(
    __nv_bfloat16* __restrict__ raw_k_cache,  // [total_slots, 128] BF16
    __nv_bfloat16* __restrict__ comp_k_cache, // [total_slots / 4, 128] BF16
    const __nv_bfloat16* __restrict__ idx_qk, // [M, 640] BF16 (last 128 = K)
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ slots,
    int32_t M,
    int32_t qk_stride,
    int32_t k_off,
    int32_t n_rot,
    float rope_theta,
    float eps) {
  const int32_t m = blockIdx.x;
  const int32_t d = threadIdx.x; // 128
  if (m >= M) return;
  const int32_t slot = slots[m];
  const int32_t pos = positions[m];
  if (slot < 0 || pos < 0) return;

  raw_k_cache[static_cast<int64_t>(slot) * 128 + d] =
      idx_qk[static_cast<int64_t>(m) * qk_stride + k_off + d];

  // Wait for sibling threads' raw writes across same group within a block when T>1:
  // note: for multi-token prefill, caller ensures raw store finishes before group mean via
  // a second tiny kernel or only computing completed groups in a separate launch.
  (void)comp_k_cache; (void)k_norm_w; (void)n_rot; (void)rope_theta; (void)eps;
}

__global__ void k_q4_qsa_idx_compress_k_bf16(
    __nv_bfloat16* __restrict__ comp_k_cache,   // [total_slots / 4, 128] BF16
    const __nv_bfloat16* __restrict__ raw_k_cache, // [total_slots, 128] BF16
    const __nv_bfloat16* __restrict__ k_norm_w, // [128] BF16
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ slots,
    int32_t M,
    int32_t n_rot,
    float rope_theta,
    float eps) {
  const int32_t m = blockIdx.x;
  const int32_t d = threadIdx.x; // 128
  if (m >= M) return;
  const int32_t pos = positions[m];
  const int32_t slot = slots[m];
  if (slot < 0 || pos < 0 || (pos & 3) != 3) return;
  // All 4 tokens of a group lie inside the same 64-token KV block!
  const int32_t g_base_slot = slot - 3;
  float mean_v = 0.0f;
#pragma unroll
  for (int32_t r = 0; r < 4; ++r) {
    mean_v += __bfloat162float(raw_k_cache[static_cast<int64_t>(g_base_slot + r) * 128 + d]);
  }
  mean_v = __bfloat162float(__float2bfloat16(mean_v * 0.25f));

  __shared__ float smem[4];
  float ws = q4_warp_sum(mean_v * mean_v);
  if ((d & 31) == 0) smem[d >> 5] = ws;
  __syncthreads();
  float tot = (d < 4) ? smem[d] : 0.0f;
  if (d < 32) {
    tot = q4_warp_sum(tot);
    if (d == 0) smem[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
  }
  __syncthreads();
  float normed = mean_v * smem[0] * (1.0f + __bfloat162float(k_norm_w[d]));
  __shared__ float kbuf[128];
  kbuf[d] = normed;
  __syncthreads();
  if (d < n_rot) {
    const int32_t half = n_rot >> 1;
    const int32_t pair = (d < half) ? (d + half) : (d - half);
    const int32_t rc = (d < half) ? d : (d - half);
    const float freq = powf(rope_theta, -2.0f * static_cast<float>(rc) / static_cast<float>(n_rot));
    const float ang = static_cast<float>(pos & ~3) * freq;
    const float cs = cosf(ang), sn = sinf(ang);
    normed = (d < half) ? (normed * cs - kbuf[pair] * sn) : (normed * cs + kbuf[pair] * sn);
  }
  comp_k_cache[static_cast<int64_t>(slot >> 2) * 128 + d] = __float2bfloat16(normed);
}

// Fast exact top-512 compressed-group selector (256-bin histogram cutoff, O(n_groups)).
__global__ void k_q4_qsa_idx_select_topk(
    int32_t* __restrict__ sel_groups,            // [M, 512]
    float* __restrict__ scores_buf,              // [M, max_groups]
    const __nv_bfloat16* __restrict__ idx_qk,    // [M, 640] BF16 (first 4*128 = Q)
    const __nv_bfloat16* __restrict__ q_norm_w,  // [128]
    const __nv_bfloat16* __restrict__ comp_k_cache, // [total_slots / 4, 128]
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ tok_seq,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t max_groups_cap,
    int32_t qk_stride,
    int32_t n_idx_q,
    int32_t n_rot,
    int32_t budget_groups,
    float rope_theta,
    float eps,
    float scale) {
  const int32_t m = blockIdx.x;
  const int32_t tid = threadIdx.x; // 256
  const int32_t q_pos = positions[m];
  const int32_t n_groups = (q_pos + 1) >> 2;
  if (n_groups <= budget_groups || q_pos < budget_groups * 4) return;
  const int32_t capped_groups = (n_groups < max_groups_cap) ? n_groups : max_groups_cap;
  const int32_t seq_idx = tok_seq[m];
  const int32_t* bt = block_tables + static_cast<int64_t>(seq_idx) * max_blocks_per_seq;

  // 1. Load, RMSNorm (1 + w), and partial-RoPE all 4 index Q heads into shared memory.
  __shared__ float sq[4][128];
  __shared__ float sm[8];
  for (int32_t h = 0; h < n_idx_q; ++h) {
    const int64_t base = static_cast<int64_t>(m) * qk_stride + static_cast<int64_t>(h) * 128;
    float v = (tid < 128) ? __bfloat162float(idx_qk[base + tid]) : 0.0f;
    float ws = q4_warp_sum(v * v);
    if ((tid & 31) == 0) sm[tid >> 5] = ws;
    __syncthreads();
    if (tid == 0) {
      float tot = sm[0] + sm[1] + sm[2] + sm[3];
      sm[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    if (tid < 128) {
      sq[h][tid] = v * sm[0] * (1.0f + __bfloat162float(q_norm_w[tid]));
    }
    __syncthreads();
    float rot_v = 0.0f;
    if (tid < n_rot) {
      const int32_t half = n_rot >> 1;
      const int32_t pair = (tid < half) ? (tid + half) : (tid - half);
      const int32_t rc = (tid < half) ? tid : (tid - half);
      const float freq = powf(rope_theta, -2.0f * static_cast<float>(rc) / static_cast<float>(n_rot));
      const float ang = static_cast<float>(q_pos) * freq;
      const float cs = cosf(ang), sn = sinf(ang);
      const float a = sq[h][tid], b = sq[h][pair];
      rot_v = (tid < half) ? (a * cs - b * sn) : (a * cs + b * sn);
    }
    __syncthreads();
    if (tid < n_rot) {
      sq[h][tid] = rot_v;
    }
    __syncthreads();
  }

  // 2. Vectorized multi-warp group scoring: 16 lanes/group x uint4 (8 BF16) = 128 dims/load!
  float* s_row = scores_buf + static_cast<int64_t>(m) * max_groups_cap;
  float lmax = 0.0f;
  const int32_t hwarp = tid >> 4;   // 0 .. 15 (16 groups scored in parallel!)
  const int32_t hlane = tid & 15;   // 0 .. 15 (8 BF16 dims per lane -> 128 dims)
  const int32_t d0 = hlane << 3;
  // Preload all 4 query heads for this lane's 8 dims into registers (zero SMEM bank conflicts inside loop!).
  float rq[4][8];
#pragma unroll
  for (int32_t h = 0; h < 4; ++h) {
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) {
      rq[h][j] = sq[h][d0 + j];
    }
  }
  const uint32_t hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
  for (int32_t g = hwarp; g < capped_groups; g += 16) {
    const int32_t pb = __ldg(bt + (g >> 4));
    const int32_t gslot = (pb << 4) | (g & 15);
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
        comp_k_cache + static_cast<int64_t>(gslot) * 128) + hlane);
    const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float kv[8];
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      const float2 f2 = __bfloat1622float2(kp[j]);
      kv[j * 2 + 0] = f2.x;
      kv[j * 2 + 1] = f2.y;
    }
    float d0s = 0.0f, d1s = 0.0f, d2s = 0.0f, d3s = 0.0f;
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) {
      d0s = fmaf(rq[0][j], kv[j], d0s);
      d1s = fmaf(rq[1][j], kv[j], d1s);
      d2s = fmaf(rq[2][j], kv[j], d2s);
      d3s = fmaf(rq[3][j], kv[j], d3s);
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      d0s += __shfl_xor_sync(hmask, d0s, off);
      d1s += __shfl_xor_sync(hmask, d1s, off);
      d2s += __shfl_xor_sync(hmask, d2s, off);
      d3s += __shfl_xor_sync(hmask, d3s, off);
    }
    if (hlane == 0) {
      const float sc = (fmaxf(d0s, 0.0f) + fmaxf(d1s, 0.0f) + fmaxf(d2s, 0.0f) + fmaxf(d3s, 0.0f)) * scale;
      s_row[g] = sc;
      if (sc > lmax) lmax = sc;
    }
  }
  float wm = lmax;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));
  if ((tid & 31) == 0) sm[tid >> 5] = wm;
  __syncthreads();
  __shared__ float s_max;
  __shared__ int32_t hist[256];
  __shared__ int32_t s_cut_bin;
  __shared__ int32_t s_emit_cnt;
  if (tid == 0) {
    float gm = sm[0];
    for (int i = 1; i < 8; ++i) gm = fmaxf(gm, sm[i]);
    s_max = gm;
  }
  hist[tid] = 0;
  __syncthreads();

  const float inv_max = (s_max > 0.0f) ? (255.0f / s_max) : 0.0f;
  for (int32_t g = tid; g < capped_groups; g += 256) {
    int32_t bin = static_cast<int32_t>(s_row[g] * inv_max);
    if (bin < 0) bin = 0;
    if (bin > 255) bin = 255;
    atomicAdd(&hist[bin], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int32_t cum = 0;
    int32_t cb = 0;
    for (int32_t b = 255; b >= 0; --b) {
      cum += hist[b];
      if (cum >= budget_groups) {
        cb = b;
        break;
      }
    }
    s_cut_bin = cb;
    s_emit_cnt = 0;
  }
  __syncthreads();

  int32_t* dst = sel_groups + static_cast<int64_t>(m) * budget_groups;
  const int32_t cb = s_cut_bin;
  // Pass 1: emit all groups strictly above cutoff bin.
  for (int32_t g = tid; g < capped_groups; g += 256) {
    int32_t bin = static_cast<int32_t>(s_row[g] * inv_max);
    if (bin > 255) bin = 255;
    if (bin > cb) {
      int32_t pos = atomicAdd(&s_emit_cnt, 1);
      if (pos < budget_groups) dst[pos] = g;
    }
  }
  __syncthreads();
  // Pass 2: fill remaining slots from cutoff bin (descending index tie-break not critical; deterministic order).
  for (int32_t g = tid; g < capped_groups; g += 256) {
    if (s_emit_cnt >= budget_groups) break;
    int32_t bin = static_cast<int32_t>(s_row[g] * inv_max);
    if (bin > 255) bin = 255;
    if (bin == cb) {
      int32_t pos = atomicAdd(&s_emit_cnt, 1);
      if (pos < budget_groups) dst[pos] = g;
    }
  }
}

// 1-warp causal GQA attention (head_dim=256) with automatic sparse QSA for q_pos >= 2048!
__global__ void k_q4_qsa_attn_sparse_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ sel_groups, // [M, budget_groups]
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ tok_seq,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t n_q,
    int32_t n_kv,
    int32_t budget_groups,
    float scale) {
  const int32_t q_row = blockIdx.x;
  const int32_t qh = blockIdx.y;
  const int32_t lane = threadIdx.x;
  const int32_t seq_idx = tok_seq[q_row];
  const int32_t q_pos = positions[q_row];
  if (q_pos < 0 || seq_idx < 0) return;
  const int32_t kv_h = qh / (n_q / n_kv);
  const int64_t q_off = (static_cast<int64_t>(q_row) * n_q + qh) * 256;

  float q[8], acc[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    q[j] = __bfloat162float(q_in[q_off + lane + j * 32]);
    acc[j] = 0.0f;
  }
  const int32_t* bt = block_tables + static_cast<int64_t>(seq_idx) * max_blocks_per_seq;
  float m_i = -1e30f;
  float l_i = 0.0f;

  const int32_t n_complete = (q_pos + 1) >> 2;
  if (n_complete <= budget_groups || sel_groups == nullptr) {
    for (int32_t kp = 0; kp <= q_pos; ++kp) {
      const int32_t pb = __ldg(bt + (kp >> 6));
      const int32_t slot = (pb << 6) | (kp & 63);
      const int64_t kv_off = (static_cast<int64_t>(slot) * n_kv + kv_h) * 256;
      float dot = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        dot = fmaf(q[j], __bfloat162float(__ldg(k_cache + kv_off + lane + j * 32)), dot);
      }
      const float score = q4_warp_sum(dot) * scale;
      const float new_m = fmaxf(m_i, score);
      const float p_old = expf(m_i - new_m);
      const float p_new = expf(score - new_m);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc[j] = fmaf(__bfloat162float(__ldg(v_cache + kv_off + lane + j * 32)), p_new, acc[j] * p_old);
      }
      l_i = fmaf(l_i, p_old, p_new);
      m_i = new_m;
    }
  } else {
    const int32_t* g_list = sel_groups + static_cast<int64_t>(q_row) * budget_groups;
    for (int32_t gi = 0; gi < budget_groups; ++gi) {
      const int32_t g = __ldg(g_list + gi);
      if (g < 0 || g >= n_complete) continue;
      const int32_t base_kp = g << 2;
#pragma unroll
      for (int32_t r = 0; r < 4; ++r) {
        const int32_t kp = base_kp + r;
        const int32_t pb = __ldg(bt + (kp >> 6));
        const int32_t slot = (pb << 6) | (kp & 63);
        const int64_t kv_off = (static_cast<int64_t>(slot) * n_kv + kv_h) * 256;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          dot = fmaf(q[j], __bfloat162float(__ldg(k_cache + kv_off + lane + j * 32)), dot);
        }
        const float score = q4_warp_sum(dot) * scale;
        const float new_m = fmaxf(m_i, score);
        const float p_old = expf(m_i - new_m);
        const float p_new = expf(score - new_m);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          acc[j] = fmaf(__bfloat162float(__ldg(v_cache + kv_off + lane + j * 32)), p_new, acc[j] * p_old);
        }
        l_i = fmaf(l_i, p_old, p_new);
        m_i = new_m;
      }
    }
    // Always attend to the incomplete tail (0..3 tokens).
    for (int32_t kp = (n_complete << 2); kp <= q_pos; ++kp) {
      const int32_t pb = __ldg(bt + (kp >> 6));
      const int32_t slot = (pb << 6) | (kp & 63);
      const int64_t kv_off = (static_cast<int64_t>(slot) * n_kv + kv_h) * 256;
      float dot = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        dot = fmaf(q[j], __bfloat162float(__ldg(k_cache + kv_off + lane + j * 32)), dot);
      }
      const float score = q4_warp_sum(dot) * scale;
      const float new_m = fmaxf(m_i, score);
      const float p_old = expf(m_i - new_m);
      const float p_new = expf(score - new_m);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc[j] = fmaf(__bfloat162float(__ldg(v_cache + kv_off + lane + j * 32)), p_new, acc[j] * p_old);
      }
      l_i = fmaf(l_i, p_old, p_new);
      m_i = new_m;
    }
  }
  const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    out[q_off + lane + j * 32] = __float2bfloat16(acc[j] * inv_l);
  }
}

Q4_API int32_t aiko_q4_split_hc_down_inject_bf16(
    void* hc_lo, void* hc_inject, const void* fused,
    int32_t M, int32_t hc_lr, int32_t hc, uint64_t stream) {
  if (M <= 0) return 0;
  if (hc_lr == 256 && hc == 4) {
    k_q4_split_hc_down_inject_bf16<<<(M + 3) / 4, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(hc_lo), static_cast<__nv_bfloat16*>(hc_inject),
        static_cast<const __nv_bfloat16*>(fused), M, hc_lr, hc, 0.25f);
    return q4_check(cudaGetLastError());
  }
  dim3 g((hc_lr + hc + 255) / 256, M);
  k_q4_split_hc_down_inject_bf16<<<g, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(hc_lo), static_cast<__nv_bfloat16*>(hc_inject),
      static_cast<const __nv_bfloat16*>(fused), M, hc_lr, hc, 1.0f / static_cast<float>(hc));
  return q4_check(cudaGetLastError());
}

Q4_API int32_t aiko_q4_split_gdn_in_bf16(
    void* qkv, void* z, void* a, void* b, const void* fused,
    int32_t M, int32_t qkv_dim, int32_t z_dim, int32_t hv, uint64_t stream) {
  if (M <= 0) return 0;
  dim3 g((qkv_dim + z_dim + hv + hv + 255) / 256, M);
  k_q4_split_gdn_in_bf16<<<g, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(qkv), static_cast<__nv_bfloat16*>(z),
      static_cast<__nv_bfloat16*>(a), static_cast<__nv_bfloat16*>(b),
      static_cast<const __nv_bfloat16*>(fused), M, qkv_dim, z_dim, hv);
  return q4_check(cudaGetLastError());
}

Q4_API int32_t aiko_q4_split_qsa_qkv_bf16(
    void* qg, void* k, void* v, const void* fused,
    int32_t M, int32_t qg_dim, int32_t kv_dim, uint64_t stream) {
  if (M <= 0) return 0;
  dim3 g((qg_dim + kv_dim + kv_dim + 255) / 256, M);
  k_q4_split_qsa_qkv_bf16<<<g, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(qg), static_cast<__nv_bfloat16*>(k),
      static_cast<__nv_bfloat16*>(v), static_cast<const __nv_bfloat16*>(fused),
      M, qg_dim, kv_dim);
  return q4_check(cudaGetLastError());
}

Q4_API int32_t aiko_q4_split_moe_in_bf16(
    void* router_f32, void* sh_g, void* sh_u, void* sh_gate_logit, const void* fused,
    int32_t M, int32_t n_exp, int32_t inter, int32_t stride, uint64_t stream) {
  if (M <= 0) return 0;
  dim3 g((n_exp + inter + inter + 1 + 255) / 256, M);
  k_q4_split_moe_in_bf16<<<g, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<float*>(router_f32), static_cast<__nv_bfloat16*>(sh_g),
      static_cast<__nv_bfloat16*>(sh_u), static_cast<__nv_bfloat16*>(sh_gate_logit),
      static_cast<const __nv_bfloat16*>(fused), M, n_exp, inter, stride);
  return q4_check(cudaGetLastError());
}

Q4_API int32_t aiko_q4_qsa_idx_store_k_bf16(
    void* raw_k_cache, void* comp_k_cache, const void* idx_qk, const void* k_norm_w,
    const void* positions, const void* slots, int32_t M, int32_t qk_stride, int32_t k_off,
    int32_t n_rot, float rope_theta, float eps, uint64_t stream) {
  if (M <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  k_q4_qsa_idx_store_k_bf16<<<M, 128, 0, st>>>(
      static_cast<__nv_bfloat16*>(raw_k_cache), static_cast<__nv_bfloat16*>(comp_k_cache),
      static_cast<const __nv_bfloat16*>(idx_qk), static_cast<const __nv_bfloat16*>(k_norm_w),
      static_cast<const int32_t*>(positions), static_cast<const int32_t*>(slots),
      M, qk_stride, k_off, n_rot, rope_theta, eps);
  k_q4_qsa_idx_compress_k_bf16<<<M, 128, 0, st>>>(
      static_cast<__nv_bfloat16*>(comp_k_cache), static_cast<const __nv_bfloat16*>(raw_k_cache),
      static_cast<const __nv_bfloat16*>(k_norm_w),
      static_cast<const int32_t*>(positions), static_cast<const int32_t*>(slots),
      M, n_rot, rope_theta, eps);
  return q4_check(cudaGetLastError());
}

// Multi-CTA split group scoring for small M (e.g. M=1..16 decode/DF2 verify at long context!)
__global__ void __launch_bounds__(256) k_q4_qsa_idx_score_split(
    float* __restrict__ scores_buf,
    const __nv_bfloat16* __restrict__ idx_qk,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ comp_k_cache,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ tok_seq,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t max_groups_cap,
    int32_t qk_stride,
    int32_t n_idx_q,
    int32_t n_rot,
    int32_t budget_groups,
    float rope_theta,
    float eps,
    float scale) {
  const int32_t m = blockIdx.x;
  const int32_t sp = blockIdx.y;
  const int32_t n_splits = gridDim.y;
  const int32_t tid = threadIdx.x;
  const int32_t q_pos = positions[m];
  const int32_t n_groups = (q_pos + 1) >> 2;
  if (n_groups <= budget_groups || q_pos < budget_groups * 4) return;
  const int32_t capped_groups = (n_groups < max_groups_cap) ? n_groups : max_groups_cap;
  const int32_t seq_idx = tok_seq[m];
  const int32_t* bt = block_tables + static_cast<int64_t>(seq_idx) * max_blocks_per_seq;

  __shared__ float sq[4][128];
  __shared__ float sm[8];
  for (int32_t h = 0; h < n_idx_q; ++h) {
    const int64_t base = static_cast<int64_t>(m) * qk_stride + static_cast<int64_t>(h) * 128;
    float v = (tid < 128) ? __bfloat162float(idx_qk[base + tid]) : 0.0f;
    float ws = q4_warp_sum(v * v);
    if ((tid & 31) == 0) sm[tid >> 5] = ws;
    __syncthreads();
    if (tid == 0) {
      float tot = sm[0] + sm[1] + sm[2] + sm[3];
      sm[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    if (tid < 128) {
      sq[h][tid] = v * sm[0] * (1.0f + __bfloat162float(q_norm_w[tid]));
    }
    __syncthreads();
    float rot_v = 0.0f;
    if (tid < n_rot) {
      const int32_t half = n_rot >> 1;
      const int32_t pair = (tid < half) ? (tid + half) : (tid - half);
      const int32_t rc = (tid < half) ? tid : (tid - half);
      const float freq = powf(rope_theta, -2.0f * static_cast<float>(rc) / static_cast<float>(n_rot));
      const float ang = static_cast<float>(q_pos) * freq;
      const float cs = cosf(ang), sn = sinf(ang);
      const float a = sq[h][tid], b = sq[h][pair];
      rot_v = (tid < half) ? (a * cs - b * sn) : (a * cs + b * sn);
    }
    __syncthreads();
    if (tid < n_rot) sq[h][tid] = rot_v;
    __syncthreads();
  }

  float* s_row = scores_buf + static_cast<int64_t>(m) * max_groups_cap;
  const int32_t hwarp = tid >> 4;
  const int32_t hlane = tid & 15;
  const int32_t d0 = hlane << 3;
  float rq[4][8];
#pragma unroll
  for (int32_t h = 0; h < 4; ++h) {
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) rq[h][j] = sq[h][d0 + j];
  }
  const uint32_t hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
  const int32_t stride_g = n_splits * 16;
  for (int32_t g = sp * 16 + hwarp; g < capped_groups; g += stride_g) {
    const int32_t pb = __ldg(bt + (g >> 4));
    const int32_t gslot = (pb << 4) | (g & 15);
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
        comp_k_cache + static_cast<int64_t>(gslot) * 128) + hlane);
    const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float kv[8];
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      const float2 f2 = __bfloat1622float2(kp[j]);
      kv[j * 2 + 0] = f2.x;
      kv[j * 2 + 1] = f2.y;
    }
    float d0s = 0.0f, d1s = 0.0f, d2s = 0.0f, d3s = 0.0f;
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) {
      d0s = fmaf(rq[0][j], kv[j], d0s);
      d1s = fmaf(rq[1][j], kv[j], d1s);
      d2s = fmaf(rq[2][j], kv[j], d2s);
      d3s = fmaf(rq[3][j], kv[j], d3s);
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      d0s += __shfl_xor_sync(hmask, d0s, off);
      d1s += __shfl_xor_sync(hmask, d1s, off);
      d2s += __shfl_xor_sync(hmask, d2s, off);
      d3s += __shfl_xor_sync(hmask, d3s, off);
    }
    if (hlane == 0) {
      s_row[g] = (fmaxf(d0s, 0.0f) + fmaxf(d1s, 0.0f) + fmaxf(d2s, 0.0f) + fmaxf(d3s, 0.0f)) * scale;
    }
  }
}

__global__ void __launch_bounds__(256) k_q4_qsa_idx_topk_only(
    int32_t* __restrict__ sel_groups,
    const float* __restrict__ scores_buf,
    const int32_t* __restrict__ positions,
    int32_t max_groups_cap,
    int32_t budget_groups) {
  const int32_t m = blockIdx.x;
  const int32_t tid = threadIdx.x;
  const int32_t q_pos = positions[m];
  const int32_t n_groups = (q_pos + 1) >> 2;
  if (n_groups <= budget_groups || q_pos < budget_groups * 4) return;
  const int32_t capped_groups = (n_groups < max_groups_cap) ? n_groups : max_groups_cap;
  const float* s_row = scores_buf + static_cast<int64_t>(m) * max_groups_cap;

  float lmax = 0.0f;
  for (int32_t g = tid; g < capped_groups; g += 256) {
    const float sc = s_row[g];
    if (sc > lmax) lmax = sc;
  }
  float wm = lmax;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));
  __shared__ float sm[8];
  __shared__ float s_max;
  __shared__ int32_t hist[256];
  __shared__ int32_t s_cut_bin;
  __shared__ int32_t s_emit_cnt;
  if ((tid & 31) == 0) sm[tid >> 5] = wm;
  hist[tid] = 0;
  __syncthreads();
  if (tid == 0) {
    float gm = sm[0];
    for (int i = 1; i < 8; ++i) gm = fmaxf(gm, sm[i]);
    s_max = gm;
  }
  __syncthreads();

  const float inv_max = (s_max > 0.0f) ? (255.0f / s_max) : 0.0f;
  for (int32_t g = tid; g < capped_groups; g += 256) {
    int32_t bin = static_cast<int32_t>(s_row[g] * inv_max);
    if (bin < 0) bin = 0;
    if (bin > 255) bin = 255;
    atomicAdd(&hist[bin], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int32_t cum = 0;
    int32_t cb = 0;
    for (int32_t b = 255; b >= 0; --b) {
      cum += hist[b];
      if (cum >= budget_groups) {
        cb = b;
        break;
      }
    }
    s_cut_bin = cb;
    s_emit_cnt = 0;
  }
  __syncthreads();

  int32_t* dst = sel_groups + static_cast<int64_t>(m) * budget_groups;
  const int32_t cb = s_cut_bin;
  for (int32_t g = tid; g < capped_groups; g += 256) {
    int32_t bin = static_cast<int32_t>(s_row[g] * inv_max);
    if (bin > 255) bin = 255;
    if (bin > cb) {
      int32_t pos = atomicAdd(&s_emit_cnt, 1);
      if (pos < budget_groups) dst[pos] = g;
    }
  }
  __syncthreads();
  for (int32_t g = tid; g < capped_groups; g += 256) {
    if (s_emit_cnt >= budget_groups) break;
    int32_t bin = static_cast<int32_t>(s_row[g] * inv_max);
    if (bin > 255) bin = 255;
    if (bin == cb) {
      int32_t pos = atomicAdd(&s_emit_cnt, 1);
      if (pos < budget_groups) dst[pos] = g;
    }
  }
}

__device__ __forceinline__ void q4_idx_mma_m16n8k16_bf16(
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
  (void)a; (void)b;
  d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

// Tensor-Core BM=16 QSA sparse group scorer for prefill (16x fewer comp_k_cache reads,
// permanent register-resident Q fragments, 1-shuffle 4-head ReLU reduction!).
__global__ void __launch_bounds__(256) k_q4_qsa_idx_score_tiled_mma_bf16(
    float* __restrict__ scores_buf,
    const __nv_bfloat16* __restrict__ idx_qk,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ comp_k_cache,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ tok_seq,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t max_groups_cap,
    int32_t M,
    int32_t qk_stride,
    int32_t budget_groups,
    float rope_theta,
    float eps,
    float scale) {
  const int32_t m0 = static_cast<int32_t>(blockIdx.x) * 16;
  if (m0 >= M) return;
  const int32_t valid_m = (m0 + 16 <= M) ? 16 : (M - m0);
  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid_g = lane & 3;

  __shared__ int32_t s_pos[16];
  __shared__ int32_t s_seq[16];
  __shared__ int32_t s_max_groups;
  __shared__ int32_t s_any_sparse;
  __shared__ int32_t s_same_seq;
  __shared__ int32_t s_seq0;

  if (tid < 16) {
    s_pos[tid] = (tid < valid_m) ? positions[m0 + tid] : -1;
    s_seq[tid] = (tid < valid_m) ? tok_seq[m0 + tid] : -1;
  }
  __syncthreads();
  if (tid == 0) {
    int32_t mg = 0;
    int32_t any = 0;
    int32_t seq0 = -1;
    int32_t same = 1;
    for (int32_t r = 0; r < valid_m; ++r) {
      const int32_t qp = s_pos[r];
      const int32_t ng = (qp + 1) >> 2;
      if (ng > budget_groups && qp >= budget_groups * 4 && s_seq[r] >= 0) {
        any = 1;
        const int32_t cg = (ng < max_groups_cap) ? ng : max_groups_cap;
        if (cg > mg) mg = cg;
        if (seq0 < 0) seq0 = s_seq[r];
        else if (s_seq[r] != seq0) same = 0;
      }
    }
    s_max_groups = mg;
    s_any_sparse = any;
    s_same_seq = same;
    s_seq0 = (seq0 >= 0) ? seq0 : 0;
  }
  __syncthreads();
  if (!s_any_sparse) return;

  __shared__ __align__(16) __nv_bfloat16 sQ[16][4][128];
  __shared__ __align__(16) __nv_bfloat16 sK[32][136];

  const float nw0 = 1.0f + __bfloat162float(__ldg(q_norm_w + lane));
  const float nw1 = 1.0f + __bfloat162float(__ldg(q_norm_w + lane + 32));
  const float nw2 = 1.0f + __bfloat162float(__ldg(q_norm_w + lane + 64));
  const float nw3 = 1.0f + __bfloat162float(__ldg(q_norm_w + lane + 96));
  const float freq = powf(rope_theta, -2.0f * static_cast<float>(lane) * (1.0f / 64.0f));

  for (int32_t idx = warp; idx < valid_m * 4; idx += 8) {
    const int32_t r = idx >> 2;
    const int32_t h = idx & 3;
    const int32_t qp = s_pos[r];
    const int64_t base = static_cast<int64_t>(m0 + r) * qk_stride + static_cast<int64_t>(h) * 128;
    float v0 = __bfloat162float(__ldg(idx_qk + base + lane));
    float v1 = __bfloat162float(__ldg(idx_qk + base + lane + 32));
    float v2 = __bfloat162float(__ldg(idx_qk + base + lane + 64));
    float v3 = __bfloat162float(__ldg(idx_qk + base + lane + 96));
    const float sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
    const float inv = rsqrtf(q4_warp_sum(sq) * (1.0f / 128.0f) + eps);
    v0 *= inv * nw0;
    v1 *= inv * nw1;
    v2 *= inv * nw2;
    v3 *= inv * nw3;
    const float ang = static_cast<float>(qp) * freq;
    const float cs = cosf(ang), sn = sinf(ang);
    const float r0 = v0 * cs - v1 * sn;
    const float r1 = v1 * cs + v0 * sn;
    sQ[r][h][lane] = __float2bfloat16_rn(r0);
    sQ[r][h][lane + 32] = __float2bfloat16_rn(r1);
    sQ[r][h][lane + 64] = __float2bfloat16_rn(v2);
    sQ[r][h][lane + 96] = __float2bfloat16_rn(v3);
  }
  __syncthreads();

  if (!s_same_seq) {
    const int32_t hwarp = tid >> 4;
    const int32_t hlane = tid & 15;
    const int32_t d0 = hlane << 3;
    const uint32_t hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const int32_t stride_g = static_cast<int32_t>(gridDim.y) * 16;
    for (int32_t r = 0; r < valid_m; ++r) {
      const int32_t qp = s_pos[r];
      const int32_t ng = (qp + 1) >> 2;
      if (ng <= budget_groups || qp < budget_groups * 4 || s_seq[r] < 0) continue;
      const int32_t cg = (ng < max_groups_cap) ? ng : max_groups_cap;
      const int32_t* bt_r = block_tables + static_cast<int64_t>(s_seq[r]) * max_blocks_per_seq;
      float rq[4][8];
#pragma unroll
      for (int32_t h = 0; h < 4; ++h) {
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
          rq[h][j] = __bfloat162float(sQ[r][h][d0 + j]);
        }
      }
      float* s_row = scores_buf + static_cast<int64_t>(m0 + r) * max_groups_cap;
      for (int32_t g = static_cast<int32_t>(blockIdx.y) * 16 + hwarp; g < cg; g += stride_g) {
        const int32_t pb = __ldg(bt_r + (g >> 4));
        const int32_t gslot = (pb << 4) | (g & 15);
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
            comp_k_cache + static_cast<int64_t>(gslot) * 128) + hlane);
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float kv[8];
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
          const float2 f2 = __bfloat1622float2(kp[j]);
          kv[j * 2 + 0] = f2.x;
          kv[j * 2 + 1] = f2.y;
        }
        float d0s = 0.0f, d1s = 0.0f, d2s = 0.0f, d3s = 0.0f;
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
          d0s = fmaf(rq[0][j], kv[j], d0s);
          d1s = fmaf(rq[1][j], kv[j], d1s);
          d2s = fmaf(rq[2][j], kv[j], d2s);
          d3s = fmaf(rq[3][j], kv[j], d3s);
        }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          d0s += __shfl_xor_sync(hmask, d0s, off);
          d1s += __shfl_xor_sync(hmask, d1s, off);
          d2s += __shfl_xor_sync(hmask, d2s, off);
          d3s += __shfl_xor_sync(hmask, d3s, off);
        }
        if (hlane == 0) {
          s_row[g] = (fmaxf(d0s, 0.0f) + fmaxf(d1s, 0.0f) + fmaxf(d2s, 0.0f) + fmaxf(d3s, 0.0f)) * scale;
        }
      }
    }
    return;
  }

  const int32_t* bt = block_tables + static_cast<int64_t>(s_seq0) * max_blocks_per_seq;
  const int32_t q_base_w = (warp & 3) * 4;
  const int32_t k_half = warp >> 2;
  const int32_t q_idx = q_base_w + (gid & 3);
  const int32_t h0 = gid >> 2;
  const int32_t h1 = h0 + 2;

  uint32_t qa[8][4];
#pragma unroll
  for (int32_t ks = 0; ks < 8; ++ks) {
    if (q_idx < valid_m) {
      const int32_t d_off = ks * 16 + tid_g * 2;
      qa[ks][0] = *reinterpret_cast<const uint32_t*>(&sQ[q_idx][h0][d_off]);
      qa[ks][1] = *reinterpret_cast<const uint32_t*>(&sQ[q_idx][h1][d_off]);
      qa[ks][2] = *reinterpret_cast<const uint32_t*>(&sQ[q_idx][h0][d_off + 8]);
      qa[ks][3] = *reinterpret_cast<const uint32_t*>(&sQ[q_idx][h1][d_off + 8]);
    } else {
      qa[ks][0] = 0u; qa[ks][1] = 0u; qa[ks][2] = 0u; qa[ks][3] = 0u;
    }
  }

  const int32_t max_g = s_max_groups;
  const int32_t n_gtiles = (max_g + 31) >> 5;
  for (int32_t gt = static_cast<int32_t>(blockIdx.y); gt < n_gtiles;
       gt += static_cast<int32_t>(gridDim.y)) {
    const int32_t g0 = gt << 5;
#pragma unroll
    for (int32_t it = 0; it < 2; ++it) {
      const int32_t idx = it * 256 + tid;
      const int32_t gr = idx >> 4;
      const int32_t c8 = idx & 15;
      const int32_t g = g0 + gr;
      uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
      if (g < max_g) {
        const int32_t pb = __ldg(bt + (g >> 4));
        const int32_t gslot = (pb << 4) | (g & 15);
        kv4 = __ldg(reinterpret_cast<const uint4*>(
            comp_k_cache + static_cast<int64_t>(gslot) * 128) + c8);
      }
      *reinterpret_cast<uint4*>(&sK[gr][c8 * 8]) = kv4;
    }
    __syncthreads();

#pragma unroll
    for (int32_t nt = 0; nt < 2; ++nt) {
      const int32_t k_sub = k_half * 16 + nt * 8;
      if (g0 + k_sub < max_g) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int32_t ks = 0; ks < 8; ++ks) {
          const int32_t d_off = ks * 16 + tid_g * 2;
          uint32_t bf[2];
          bf[0] = *reinterpret_cast<const uint32_t*>(&sK[k_sub + gid][d_off]);
          bf[1] = *reinterpret_cast<const uint32_t*>(&sK[k_sub + gid][d_off + 8]);
          q4_idx_mma_m16n8k16_bf16(acc, qa[ks], bf, acc);
        }
        float p0 = fmaxf(acc[0], 0.0f) + fmaxf(acc[2], 0.0f);
        float p1 = fmaxf(acc[1], 0.0f) + fmaxf(acc[3], 0.0f);
        p0 += __shfl_xor_sync(0xffffffffu, p0, 16);
        p1 += __shfl_xor_sync(0xffffffffu, p1, 16);
        if (gid < 4 && q_idx < valid_m) {
          const int32_t qp = s_pos[q_idx];
          const int32_t q_ng_raw = (qp + 1) >> 2;
          if (q_ng_raw > budget_groups && qp >= budget_groups * 4) {
            const int32_t q_ng = (q_ng_raw < max_groups_cap) ? q_ng_raw : max_groups_cap;
            const int32_t gc0 = g0 + k_sub + tid_g * 2;
            float* s_row = scores_buf + static_cast<int64_t>(m0 + q_idx) * max_groups_cap;
            if (gc0 < q_ng) s_row[gc0] = p0 * scale;
            if (gc0 + 1 < q_ng) s_row[gc0 + 1] = p1 * scale;
          }
        }
      }
    }
    __syncthreads();
  }
}

Q4_API int32_t aiko_q4_qsa_idx_select_topk(
    void* sel_groups, void* scores_buf, const void* idx_qk, const void* q_norm_w,
    const void* comp_k_cache, const void* positions, const void* tok_seq,
    const void* block_tables, int32_t max_blocks_per_seq, int32_t max_groups_cap,
    int32_t M, int32_t qk_stride, int32_t n_idx_q, int32_t n_rot, int32_t budget_groups,
    float rope_theta, float eps, uint64_t stream) {
  if (M <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  if (M <= 16) {
    const int32_t n_splits = (M <= 2) ? 32 : ((M <= 8) ? 16 : 8);
    k_q4_qsa_idx_score_split<<<dim3(M, n_splits), 256, 0, st>>>(
        static_cast<float*>(scores_buf),
        static_cast<const __nv_bfloat16*>(idx_qk), static_cast<const __nv_bfloat16*>(q_norm_w),
        static_cast<const __nv_bfloat16*>(comp_k_cache),
        static_cast<const int32_t*>(positions), static_cast<const int32_t*>(tok_seq),
        static_cast<const int32_t*>(block_tables), max_blocks_per_seq, max_groups_cap,
        qk_stride, n_idx_q, n_rot, budget_groups, rope_theta, eps, 1.0f / sqrtf(128.0f));
    k_q4_qsa_idx_topk_only<<<M, 256, 0, st>>>(
        static_cast<int32_t*>(sel_groups), static_cast<const float*>(scores_buf),
        static_cast<const int32_t*>(positions), max_groups_cap, budget_groups);
    return q4_check(cudaGetLastError());
  }
  static int s_idx_scalar = []() {
    const char* e = getenv("AIKO_Q4_IDX_SCALAR");
    return (e != nullptr && e[0] == '1') ? 1 : 0;
  }();
  if (!s_idx_scalar && n_idx_q == 4 && n_rot == 64) {
    const int32_t q_blocks = (M + 15) / 16;
    const int32_t n_splits = (q_blocks < 96)
        ? ((192 / q_blocks > 8) ? 8 : ((192 / q_blocks < 1) ? 1 : (192 / q_blocks)))
        : 1;
    k_q4_qsa_idx_score_tiled_mma_bf16<<<dim3(q_blocks, n_splits), 256, 0, st>>>(
        static_cast<float*>(scores_buf),
        static_cast<const __nv_bfloat16*>(idx_qk), static_cast<const __nv_bfloat16*>(q_norm_w),
        static_cast<const __nv_bfloat16*>(comp_k_cache),
        static_cast<const int32_t*>(positions), static_cast<const int32_t*>(tok_seq),
        static_cast<const int32_t*>(block_tables), max_blocks_per_seq, max_groups_cap,
        M, qk_stride, budget_groups, rope_theta, eps, 1.0f / sqrtf(128.0f));
    k_q4_qsa_idx_topk_only<<<M, 256, 0, st>>>(
        static_cast<int32_t*>(sel_groups), static_cast<const float*>(scores_buf),
        static_cast<const int32_t*>(positions), max_groups_cap, budget_groups);
    return q4_check(cudaGetLastError());
  }
  k_q4_qsa_idx_select_topk<<<M, 256, 0, st>>>(
      static_cast<int32_t*>(sel_groups), static_cast<float*>(scores_buf),
      static_cast<const __nv_bfloat16*>(idx_qk), static_cast<const __nv_bfloat16*>(q_norm_w),
      static_cast<const __nv_bfloat16*>(comp_k_cache),
      static_cast<const int32_t*>(positions), static_cast<const int32_t*>(tok_seq),
      static_cast<const int32_t*>(block_tables), max_blocks_per_seq, max_groups_cap,
      qk_stride, n_idx_q, n_rot, budget_groups, rope_theta, eps, 1.0f / sqrtf(128.0f));
  return q4_check(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 11. GQA-8 FlashDecoding Split-K QSA Attention (uint4 vectorized SMEM tile=4)
//     + Zero-Copy Strided QSA QKV Unpack + Fused Output Sigmoid Gate
// ---------------------------------------------------------------------------
__device__ __forceinline__ void q4_flash_step_vec(
    const float q[8],
    const __nv_bfloat16* sk_row,
    const __nv_bfloat16* sv_row,
    int32_t lane,
    float scale,
    float& m_i,
    float& l_i,
    float acc[8]) {
  const uint4 kr = *reinterpret_cast<const uint4*>(sk_row + (lane << 3));
  const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kr);
  float dot = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 kf = __bfloat1622float2(kp[j]);
    dot = fmaf(q[j * 2 + 0], kf.x, fmaf(q[j * 2 + 1], kf.y, dot));
  }
  const float score = q4_warp_sum(dot) * scale;
  const float new_m = fmaxf(m_i, score);
  const float p_old = expf(m_i - new_m);
  const float p_new = expf(score - new_m);
  const uint4 vr = *reinterpret_cast<const uint4*>(sv_row + (lane << 3));
  const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vr);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 vf = __bfloat1622float2(vp[j]);
    acc[j * 2 + 0] = fmaf(vf.x, p_new, acc[j * 2 + 0] * p_old);
    acc[j * 2 + 1] = fmaf(vf.y, p_new, acc[j * 2 + 1] * p_old);
  }
  l_i = fmaf(l_i, p_old, p_new);
  m_i = new_m;
}

__global__ void k_q4_qsa_flash_splitk_bf16(
    float* __restrict__ partial_out,   // [M, n_q, n_splits, 256] FP32
    float* __restrict__ partial_ml,    // [M, n_q, n_splits, 2] FP32 (m_i, l_i)
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ sel_groups,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ tok_seq,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t n_q,
    int32_t n_kv,
    int32_t budget_groups,
    int32_t n_splits,
    float scale) {
  const int32_t q_row = blockIdx.x;
  const int32_t kv_h = blockIdx.y;
  const int32_t sp = blockIdx.z;
  const int32_t tid = threadIdx.x; // 0..255
  const int32_t warp = tid >> 5;   // 0..7 (Q head inside GQA group)
  const int32_t lane = tid & 31;   // 0..31 (8 contiguous BF16s per lane)
  const int32_t gqa = n_q / n_kv;
  const int32_t q_pos = positions[q_row];
  const int32_t seq_idx = tok_seq[q_row];
  if (q_pos < 0 || seq_idx < 0 || warp >= gqa) return;

  const int32_t qh = kv_h * gqa + warp;
  const int64_t q_off = (static_cast<int64_t>(q_row) * n_q + qh) * 256;
  const uint4 qr = __ldg(reinterpret_cast<const uint4*>(q_in + q_off) + lane);
  const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qr);
  float q[8], acc[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 qf = __bfloat1622float2(qp[j]);
    q[j * 2 + 0] = qf.x;
    q[j * 2 + 1] = qf.y;
    acc[j * 2 + 0] = 0.0f;
    acc[j * 2 + 1] = 0.0f;
  }

  __shared__ __nv_bfloat16 sk[4][256];
  __shared__ __nv_bfloat16 sv[4][256];
  const int32_t* bt = block_tables + static_cast<int64_t>(seq_idx) * max_blocks_per_seq;
  float m_i = -1e30f;
  float l_i = 0.0f;

  const int32_t n_complete = (q_pos + 1) >> 2;
  const bool use_sparse = (n_complete > budget_groups && sel_groups != nullptr);
  const int32_t n_groups_total = use_sparse ? budget_groups : n_complete;
  const int32_t g_per_sp = (n_groups_total + n_splits - 1) / n_splits;
  const int32_t g_lo = sp * g_per_sp;
  const int32_t g_hi = (g_lo + g_per_sp < n_groups_total) ? (g_lo + g_per_sp) : n_groups_total;
  const int32_t* g_list = use_sparse ? (sel_groups + static_cast<int64_t>(q_row) * budget_groups) : nullptr;

  for (int32_t gi = g_lo; gi < g_hi; ++gi) {
    const int32_t g = use_sparse ? __ldg(g_list + gi) : gi;
    if (g >= 0 && g < n_complete) {
      const int32_t pb = __ldg(bt + (g >> 4));
      const int32_t slot0 = (pb << 6) | ((g & 15) << 2);
      const int32_t r = warp & 3;
      const int64_t kv_off = (static_cast<int64_t>(slot0 + r) * n_kv + kv_h) * 256;
      if (warp < 4) {
        *reinterpret_cast<uint4*>(&sk[r][lane << 3]) =
            __ldg(reinterpret_cast<const uint4*>(k_cache + kv_off) + lane);
      } else {
        *reinterpret_cast<uint4*>(&sv[r][lane << 3]) =
            __ldg(reinterpret_cast<const uint4*>(v_cache + kv_off) + lane);
      }
    }
    __syncthreads();
    if (g >= 0 && g < n_complete) {
#pragma unroll
      for (int32_t r = 0; r < 4; ++r) {
        q4_flash_step_vec(q, sk[r], sv[r], lane, scale, m_i, l_i, acc);
      }
    }
    __syncthreads();
  }

  if (sp == n_splits - 1) {
    const int32_t tail_base = n_complete << 2;
    const int32_t tail_cnt = (q_pos + 1) - tail_base;
    if (tail_cnt > 0) {
      const int32_t r = warp & 3;
      if (r < tail_cnt) {
        const int32_t kp = tail_base + r;
        const int32_t pb = __ldg(bt + (kp >> 6));
        const int32_t slot = (pb << 6) | (kp & 63);
        const int64_t kv_off = (static_cast<int64_t>(slot) * n_kv + kv_h) * 256;
        if (warp < 4) {
          *reinterpret_cast<uint4*>(&sk[r][lane << 3]) =
              __ldg(reinterpret_cast<const uint4*>(k_cache + kv_off) + lane);
        } else {
          *reinterpret_cast<uint4*>(&sv[r][lane << 3]) =
              __ldg(reinterpret_cast<const uint4*>(v_cache + kv_off) + lane);
        }
      }
      __syncthreads();
      for (int32_t r2 = 0; r2 < tail_cnt; ++r2) {
        q4_flash_step_vec(q, sk[r2], sv[r2], lane, scale, m_i, l_i, acc);
      }
    }
  }

  const int64_t sp_idx = (static_cast<int64_t>(q_row) * n_q + qh) * n_splits + sp;
  if (lane == 0) {
    partial_ml[sp_idx * 2 + 0] = m_i;
    partial_ml[sp_idx * 2 + 1] = l_i;
  }
  float4* dst4 = reinterpret_cast<float4*>(partial_out + sp_idx * 256);
  dst4[lane * 2 + 0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  dst4[lane * 2 + 1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

__global__ void k_q4_qsa_flash_combine_gated_bf16(
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_ml,
    const __nv_bfloat16* __restrict__ gate,
    const int32_t* __restrict__ positions,
    int32_t n_q,
    int32_t n_splits) {
  const int32_t q_row = blockIdx.x;
  const int32_t qh = blockIdx.y;
  const int32_t lane = threadIdx.x;
  if (positions[q_row] < 0) return;
  const int64_t base_sp = (static_cast<int64_t>(q_row) * n_q + qh) * n_splits;
  float gm = -1e30f;
  for (int32_t s = 0; s < n_splits; ++s) {
    const float ls = partial_ml[(base_sp + s) * 2 + 1];
    if (ls > 0.0f) gm = fmaxf(gm, partial_ml[(base_sp + s) * 2 + 0]);
  }
  float gl = 0.0f;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int32_t s = 0; s < n_splits; ++s) {
    const float ls = partial_ml[(base_sp + s) * 2 + 1];
    if (ls <= 0.0f) continue;
    const float ms = partial_ml[(base_sp + s) * 2 + 0];
    const float w = expf(ms - gm);
    gl = fmaf(ls, w, gl);
    const float4* src4 = reinterpret_cast<const float4*>(partial_out + (base_sp + s) * 256);
    const float4 v0 = src4[lane * 2 + 0];
    const float4 v1 = src4[lane * 2 + 1];
    acc[0] = fmaf(v0.x, w, acc[0]); acc[1] = fmaf(v0.y, w, acc[1]);
    acc[2] = fmaf(v0.z, w, acc[2]); acc[3] = fmaf(v0.w, w, acc[3]);
    acc[4] = fmaf(v1.x, w, acc[4]); acc[5] = fmaf(v1.y, w, acc[5]);
    acc[6] = fmaf(v1.z, w, acc[6]); acc[7] = fmaf(v1.w, w, acc[7]);
  }
  const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
  const int64_t q_off = (static_cast<int64_t>(q_row) * n_q + qh) * 256;
  const uint4 gr = __ldg(reinterpret_cast<const uint4*>(gate + q_off) + lane);
  const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gr);
  __nv_bfloat162 op[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 gf = __bfloat1622float2(gp[j]);
    op[j] = __floats2bfloat162_rn(
        acc[j * 2 + 0] * inv_l * q4_sigmoid(gf.x),
        acc[j * 2 + 1] * inv_l * q4_sigmoid(gf.y));
  }
  *reinterpret_cast<uint4*>(out + q_off + (lane << 3)) = *reinterpret_cast<const uint4*>(op);
}

__global__ void k_q4_qsa_flash_prefill_gated_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ sel_groups,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ tok_seq,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t n_q,
    int32_t n_kv,
    int32_t budget_groups,
    float scale) {
  const int32_t q_row = blockIdx.x;
  const int32_t kv_h = blockIdx.y;
  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gqa = n_q / n_kv;
  const int32_t q_pos = positions[q_row];
  const int32_t seq_idx = tok_seq[q_row];
  if (q_pos < 0 || seq_idx < 0 || warp >= gqa) return;

  const int32_t qh = kv_h * gqa + warp;
  const int64_t q_off = (static_cast<int64_t>(q_row) * n_q + qh) * 256;
  const uint4 qr = __ldg(reinterpret_cast<const uint4*>(q_in + q_off) + lane);
  const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qr);
  float q[8], acc[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 qf = __bfloat1622float2(qp[j]);
    q[j * 2 + 0] = qf.x;
    q[j * 2 + 1] = qf.y;
    acc[j * 2 + 0] = 0.0f;
    acc[j * 2 + 1] = 0.0f;
  }

  __shared__ __nv_bfloat16 sk[2][8][256];
  __shared__ __nv_bfloat16 sv[2][8][256];
  const int32_t* bt = block_tables + static_cast<int64_t>(seq_idx) * max_blocks_per_seq;
  float m_i = -1e30f;
  float l_i = 0.0f;
  const int32_t n_complete = (q_pos + 1) >> 2;
  const bool use_sparse = (n_complete > budget_groups && sel_groups != nullptr);
  const int32_t n_groups_total = use_sparse ? budget_groups : n_complete;
  const int32_t* g_list = use_sparse ? (sel_groups + static_cast<int64_t>(q_row) * budget_groups) : nullptr;
  const int32_t r_grp = warp & 3;
  const int32_t w_half = warp >> 2; // 0 -> group gi, 1 -> group gi+1

  if (n_groups_total > 0) {
    const int32_t gi0 = w_half;
    if (gi0 < n_groups_total) {
      const int32_t g = use_sparse ? __ldg(g_list + gi0) : gi0;
      if (g >= 0 && g < n_complete) {
        const int32_t pb = __ldg(bt + (g >> 4));
        const int32_t slot = (pb << 6) | ((g & 15) << 2) | r_grp;
        const int64_t kv_off = (static_cast<int64_t>(slot) * n_kv + kv_h) * 256;
        *reinterpret_cast<uint4*>(&sk[0][warp][lane << 3]) =
            __ldg(reinterpret_cast<const uint4*>(k_cache + kv_off) + lane);
        *reinterpret_cast<uint4*>(&sv[0][warp][lane << 3]) =
            __ldg(reinterpret_cast<const uint4*>(v_cache + kv_off) + lane);
      }
    }
    __syncthreads();
  }

  for (int32_t gi = 0; gi < n_groups_total; gi += 2) {
    const int32_t cur = (gi >> 1) & 1;
    const int32_t nxt = cur ^ 1;
    const int32_t gi_nxt = gi + 2 + w_half;
    bool load_nxt = false;
    uint4 kn = make_uint4(0, 0, 0, 0);
    uint4 vn = make_uint4(0, 0, 0, 0);
    if (gi_nxt < n_groups_total) {
      const int32_t gn = use_sparse ? __ldg(g_list + gi_nxt) : gi_nxt;
      if (gn >= 0 && gn < n_complete) {
        const int32_t pb = __ldg(bt + (gn >> 4));
        const int32_t slot = (pb << 6) | ((gn & 15) << 2) | r_grp;
        const int64_t kv_off = (static_cast<int64_t>(slot) * n_kv + kv_h) * 256;
        kn = __ldg(reinterpret_cast<const uint4*>(k_cache + kv_off) + lane);
        vn = __ldg(reinterpret_cast<const uint4*>(v_cache + kv_off) + lane);
        load_nxt = true;
      }
    }

    const int32_t g0 = use_sparse ? __ldg(g_list + gi) : gi;
    if (g0 >= 0 && g0 < n_complete) {
#pragma unroll
      for (int32_t r = 0; r < 4; ++r) {
        q4_flash_step_vec(q, sk[cur][r], sv[cur][r], lane, scale, m_i, l_i, acc);
      }
    }
    if (gi + 1 < n_groups_total) {
      const int32_t g1 = use_sparse ? __ldg(g_list + gi + 1) : (gi + 1);
      if (g1 >= 0 && g1 < n_complete) {
#pragma unroll
        for (int32_t r = 4; r < 8; ++r) {
          q4_flash_step_vec(q, sk[cur][r], sv[cur][r], lane, scale, m_i, l_i, acc);
        }
      }
    }
    if (load_nxt) {
      *reinterpret_cast<uint4*>(&sk[nxt][warp][lane << 3]) = kn;
      *reinterpret_cast<uint4*>(&sv[nxt][warp][lane << 3]) = vn;
    }
    __syncthreads();
  }
  const int32_t tail_base = n_complete << 2;
  const int32_t tail_cnt = (q_pos + 1) - tail_base;
  if (tail_cnt > 0) {
    const int32_t r = warp & 3;
    if (r < tail_cnt) {
      const int32_t kp = tail_base + r;
      const int32_t pb = __ldg(bt + (kp >> 6));
      const int32_t slot = (pb << 6) | (kp & 63);
      const int64_t kv_off = (static_cast<int64_t>(slot) * n_kv + kv_h) * 256;
      if (warp < 4) {
        *reinterpret_cast<uint4*>(&sk[0][r][lane << 3]) =
            __ldg(reinterpret_cast<const uint4*>(k_cache + kv_off) + lane);
      } else {
        *reinterpret_cast<uint4*>(&sv[0][r][lane << 3]) =
            __ldg(reinterpret_cast<const uint4*>(v_cache + kv_off) + lane);
      }
    }
    __syncthreads();
    for (int32_t r2 = 0; r2 < tail_cnt; ++r2) {
      q4_flash_step_vec(q, sk[0][r2], sv[0][r2], lane, scale, m_i, l_i, acc);
    }
  }
  const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  const uint4 gr = __ldg(reinterpret_cast<const uint4*>(gate + q_off) + lane);
  const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gr);
  __nv_bfloat162 op[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 gf = __bfloat1622float2(gp[j]);
    op[j] = __floats2bfloat162_rn(
        acc[j * 2 + 0] * inv_l * q4_sigmoid(gf.x),
        acc[j * 2 + 1] * inv_l * q4_sigmoid(gf.y));
  }
  *reinterpret_cast<uint4*>(out + q_off + (lane << 3)) = *reinterpret_cast<const uint4*>(op);
}

__global__ void k_q4_qsa_prep_qkv_strided(
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ fused,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ slots,
    int32_t M,
    int32_t n_q,
    int32_t n_kv,
    int32_t n_rot,
    float rope_theta,
    float eps) {
  const int32_t m = blockIdx.x;
  const int32_t h = blockIdx.y; // 0 .. n_q + n_kv - 1
  const int32_t d = threadIdx.x; // 256
  if (m >= M) return;
  const int32_t qg_dim = n_q * 512;
  const int32_t kv_dim = n_kv * 256;
  const int32_t stride = qg_dim + 2 * kv_dim;
  const int64_t row = static_cast<int64_t>(m) * stride;
  const int32_t pos = positions[m];

  __shared__ float smem[8];
  __shared__ float buf[256];
  if (h < n_q) {
    const int64_t src = row + static_cast<int64_t>(h) * 512;
    const int64_t dst = (static_cast<int64_t>(m) * n_q + h) * 256;
    gate_out[dst + d] = fused[src + 256 + d];
    float v = __bfloat162float(fused[src + d]);
    float ws = q4_warp_sum(v * v);
    if ((d & 31) == 0) smem[d >> 5] = ws;
    __syncthreads();
    float tot = (d < 8) ? smem[d] : 0.0f;
    if (d < 32) {
      tot = q4_warp_sum(tot);
      if (d == 0) smem[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
    }
    __syncthreads();
    float normed = v * smem[0] * (1.0f + __bfloat162float(q_norm_w[d]));
    buf[d] = normed;
    __syncthreads();
    if (d < n_rot) {
      const int32_t half = n_rot >> 1;
      const int32_t pair = (d < half) ? (d + half) : (d - half);
      const int32_t rc = (d < half) ? d : (d - half);
      const float freq = powf(rope_theta, -2.0f * static_cast<float>(rc) / static_cast<float>(n_rot));
      const float ang = static_cast<float>(pos) * freq;
      const float cs = cosf(ang), sn = sinf(ang);
      normed = (d < half) ? (normed * cs - buf[pair] * sn) : (normed * cs + buf[pair] * sn);
    }
    q_out[dst + d] = __float2bfloat16(normed);
  } else {
    const int32_t kh = h - n_q;
    const int32_t slot = slots[m];
    if (slot < 0) return;
    const int64_t k_src = row + qg_dim + static_cast<int64_t>(kh) * 256;
    const int64_t v_src = k_src + kv_dim;
    const int64_t dst = (static_cast<int64_t>(slot) * n_kv + kh) * 256;
    v_cache[dst + d] = fused[v_src + d];
    float v = __bfloat162float(fused[k_src + d]);
    float ws = q4_warp_sum(v * v);
    if ((d & 31) == 0) smem[d >> 5] = ws;
    __syncthreads();
    float tot = (d < 8) ? smem[d] : 0.0f;
    if (d < 32) {
      tot = q4_warp_sum(tot);
      if (d == 0) smem[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
    }
    __syncthreads();
    float normed = v * smem[0] * (1.0f + __bfloat162float(k_norm_w[d]));
    buf[d] = normed;
    __syncthreads();
    if (d < n_rot) {
      const int32_t half = n_rot >> 1;
      const int32_t pair = (d < half) ? (d + half) : (d - half);
      const int32_t rc = (d < half) ? d : (d - half);
      const float freq = powf(rope_theta, -2.0f * static_cast<float>(rc) / static_cast<float>(n_rot));
      const float ang = static_cast<float>(pos) * freq;
      const float cs = cosf(ang), sn = sinf(ang);
      normed = (d < half) ? (normed * cs - buf[pair] * sn) : (normed * cs + buf[pair] * sn);
    }
    k_cache[dst + d] = __float2bfloat16(normed);
  }
}

Q4_API int32_t aiko_q4_qsa_prep_qkv_strided(
    void* q_out, void* gate_out, void* k_cache, void* v_cache,
    const void* fused, const void* q_norm_w, const void* k_norm_w,
    const void* positions, const void* slots,
    int32_t M, int32_t n_q, int32_t n_kv, int32_t n_rot,
    float rope_theta, float eps, uint64_t stream) {
  if (M <= 0) return 0;
  dim3 grid(M, n_q + n_kv);
  k_q4_qsa_prep_qkv_strided<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(q_out), static_cast<__nv_bfloat16*>(gate_out),
      static_cast<__nv_bfloat16*>(k_cache), static_cast<__nv_bfloat16*>(v_cache),
      static_cast<const __nv_bfloat16*>(fused),
      static_cast<const __nv_bfloat16*>(q_norm_w), static_cast<const __nv_bfloat16*>(k_norm_w),
      static_cast<const int32_t*>(positions), static_cast<const int32_t*>(slots),
      M, n_q, n_kv, n_rot, rope_theta, eps);
  return q4_check(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 11b. Stage 2: QSA PTX mma.sync.m16n8k16 FlashAttention-2 Prefill
//      - Dense causal tiles: 64 Q rows x 32 KV rows (4 warps x 16 Q), 16x less KV HBM!
//      - Sparse / varlen tiles: 4 warps split 512 groups in parallel, 1-pass FP32 merge
// ---------------------------------------------------------------------------
__device__ __forceinline__ void q4_mma_m16n8k16_bf16(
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
  (void)a; (void)b;
  d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

// Top-8-rows variant (discards rows 8..15 -> cuts live accumulator registers in HALF!).
__device__ __forceinline__ void q4_mma_m16n8k16_top8_bf16(
    float (&d)[2], const uint32_t (&a)[4], const uint32_t (&b)[2], const float (&c)[2]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "{\n\t"
      ".reg .f32 tmp_d2, tmp_d3;\n\t"
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, tmp_d2, tmp_d3}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9, 0f00000000, 0f00000000};\n\t"
      "}\n"
      : "=f"(d[0]), "=f"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]),
        "f"(c[0]), "f"(c[1]));
#else
  (void)a; (void)b;
  d[0] = c[0]; d[1] = c[1];
#endif
}

__device__ __forceinline__ void q4_ldmatrix_x4_trans(
    uint32_t (&dst)[4], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
      : "r"(addr));
#else
  (void)smem_ptr;
  dst[0] = dst[1] = dst[2] = dst[3] = 0u;
#endif
}

static constexpr int32_t Q4_MQA_BQ = 64;
static constexpr int32_t Q4_MQA_BK = 32;
static constexpr int32_t Q4_MQA_LD = 264;
static constexpr size_t Q4_QSA_CAUSAL_SMEM =
    (static_cast<size_t>(Q4_MQA_BQ) * Q4_MQA_LD + static_cast<size_t>(Q4_MQA_BK) * Q4_MQA_LD) *
    sizeof(__nv_bfloat16); // 50,688 B
static constexpr size_t Q4_QSA_SPARSE_SMEM =
    (static_cast<size_t>(8) * Q4_MQA_LD + static_cast<size_t>(4 * 16) * Q4_MQA_LD) *
    sizeof(__nv_bfloat16); // 38,016 B (2 CTAs/SM = 8 warps/SM + half-reg o_acc[32][2]!)
static constexpr float Q4_LOG2E = 1.4426950408889634f;

__device__ __forceinline__ bool q4_is_dense_qtile_t0(
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ tok_seq,
    const int32_t* __restrict__ sel_groups,
    int32_t q_tile0,
    int32_t M,
    int32_t budget_groups) {
  const int32_t q_end = min(M, q_tile0 + Q4_MQA_BQ);
  if (q_tile0 >= q_end) return false;
  const int32_t s0 = __ldg(tok_seq + q_tile0);
  const int32_t p0 = __ldg(positions + q_tile0);
  if (s0 < 0 || p0 < 0) return false;
  if (sel_groups != nullptr && __ldg(positions + q_end - 1) >= budget_groups * 4) return false;
  for (int32_t r = 1; r < (q_end - q_tile0); ++r) {
    if (__ldg(tok_seq + q_tile0 + r) != s0 || __ldg(positions + q_tile0 + r) != p0 + r) {
      return false;
    }
  }
  return true;
}

__global__ void __launch_bounds__(128) k_q4_qsa_flash_causal_qtiled_mma_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ sel_groups,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ tok_seq,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t M,
    int32_t n_q,
    int32_t n_kv,
    int32_t budget_groups,
    float scale_log2) {
  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid_g = lane & 3;
  // LPT scheduling: longest causal query tiles launch first!
  const int32_t q_tile0 = static_cast<int32_t>(gridDim.x - 1 - blockIdx.x) * Q4_MQA_BQ;
  const int32_t qh = blockIdx.y;
  const int32_t gqa = n_q / n_kv;
  const int32_t kv_h = qh / gqa;

  __shared__ int32_t s_dense;
  if (tid == 0) {
    s_dense = q4_is_dense_qtile_t0(positions, tok_seq, sel_groups, q_tile0, M, budget_groups) ? 1 : 0;
  }
  __syncthreads();
  if (!s_dense) return;

  extern __shared__ __nv_bfloat16 smem[];
  __nv_bfloat16* sQ = smem;                                 // [64][264]
  __nv_bfloat16* sKV = smem + Q4_MQA_BQ * Q4_MQA_LD;        // [32][264]

  const int32_t p_base = __ldg(positions + q_tile0);
  const int32_t seq_idx = __ldg(tok_seq + q_tile0);
  const int32_t* bt = block_tables + static_cast<int64_t>(seq_idx) * max_blocks_per_seq;
  const int32_t q_valid = min(Q4_MQA_BQ, M - q_tile0);
  const int32_t wq0 = warp * 16;

  // Cooperatively load Q[q_tile0..+64, qh, 0..255] -> sQ
  for (int idx = tid; idx < Q4_MQA_BQ * 32; idx += 128) {
    const int r = idx >> 5;
    const int c8 = idx & 31;
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (r < q_valid) {
      val = __ldg(reinterpret_cast<const uint4*>(
          q_in + (static_cast<int64_t>(q_tile0 + r) * n_q + qh) * 256) + c8);
    }
    *reinterpret_cast<uint4*>(sQ + r * Q4_MQA_LD + c8 * 8) = val;
  }
  __syncthreads();

  float o_acc[32][4];
#pragma unroll
  for (int nt = 0; nt < 32; ++nt) {
    o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
  }
  float m_row0 = -INFINITY, m_row1 = -INFINITY;
  float l_row0 = 0.0f, l_row1 = 0.0f;

  const int32_t q_pos0 = p_base + wq0 + gid;
  const int32_t q_pos1 = q_pos0 + 8;
  const int32_t kv_end = p_base + q_valid;
  const int32_t full_end = p_base;

  for (int32_t kv0 = 0; kv0 < kv_end; kv0 += Q4_MQA_BK) {
    const bool is_diag = (kv0 + Q4_MQA_BK > full_end);

    // Load K[kv0..+32, 0..255] -> sKV from paged k_cache
    for (int idx = tid; idx < Q4_MQA_BK * 32; idx += 128) {
      const int r = idx >> 5;
      const int c8 = idx & 31;
      const int kt = kv0 + r;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (kt < kv_end) {
        const int32_t pb = __ldg(bt + (kt >> 6));
        const int32_t slot = (pb << 6) | (kt & 63);
        val = __ldg(reinterpret_cast<const uint4*>(
            k_cache + (static_cast<int64_t>(slot) * n_kv + kv_h) * 256) + c8);
      }
      *reinterpret_cast<uint4*>(sKV + r * Q4_MQA_LD + c8 * 8) = val;
    }
    __syncthreads();

    float s[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
    }
    const int r0 = wq0 + gid;
    const int r1 = r0 + 8;
    for (int d0 = 0; d0 < 256; d0 += 16) {
      uint32_t af[4];
      af[0] = *reinterpret_cast<const uint32_t*>(sQ + r0 * Q4_MQA_LD + d0 + tid_g * 2);
      af[1] = *reinterpret_cast<const uint32_t*>(sQ + r1 * Q4_MQA_LD + d0 + tid_g * 2);
      af[2] = *reinterpret_cast<const uint32_t*>(sQ + r0 * Q4_MQA_LD + d0 + 8 + tid_g * 2);
      af[3] = *reinterpret_cast<const uint32_t*>(sQ + r1 * Q4_MQA_LD + d0 + 8 + tid_g * 2);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int kn = nt * 8 + gid;
        uint32_t bf[2];
        bf[0] = *reinterpret_cast<const uint32_t*>(sKV + kn * Q4_MQA_LD + d0 + tid_g * 2);
        bf[1] = *reinterpret_cast<const uint32_t*>(sKV + kn * Q4_MQA_LD + d0 + 8 + tid_g * 2);
        q4_mma_m16n8k16_bf16(s[nt], af, bf, s[nt]);
      }
    }

    __syncthreads();
    // Overwrite sKV with V[kv0..+32, 0..255] while computing softmax in registers!
    for (int idx = tid; idx < Q4_MQA_BK * 32; idx += 128) {
      const int r = idx >> 5;
      const int c8 = idx & 31;
      const int kt = kv0 + r;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (kt < kv_end) {
        const int32_t pb = __ldg(bt + (kt >> 6));
        const int32_t slot = (pb << 6) | (kt & 63);
        val = __ldg(reinterpret_cast<const uint4*>(
            v_cache + (static_cast<int64_t>(slot) * n_kv + kv_h) * 256) + c8);
      }
      *reinterpret_cast<uint4*>(sKV + r * Q4_MQA_LD + c8 * 8) = val;
    }

    float tmax0 = -INFINITY, tmax1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c0 = kv0 + nt * 8 + tid_g * 2;
      const int c1 = c0 + 1;
      s[nt][0] *= scale_log2; s[nt][1] *= scale_log2;
      s[nt][2] *= scale_log2; s[nt][3] *= scale_log2;
      if (is_diag) {
        if (c0 > q_pos0 || c0 >= kv_end) s[nt][0] = -INFINITY;
        if (c1 > q_pos0 || c1 >= kv_end) s[nt][1] = -INFINITY;
        if (c0 > q_pos1 || c0 >= kv_end) s[nt][2] = -INFINITY;
        if (c1 > q_pos1 || c1 >= kv_end) s[nt][3] = -INFINITY;
      }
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

    float tsum0 = 0.0f, tsum1 = 0.0f;
    uint32_t pf[2][4];
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int n0 = kt * 2;
      const int n1 = kt * 2 + 1;
      const float p00 = (s[n0][0] == -INFINITY) ? 0.0f : exp2f(s[n0][0] - safe0);
      const float p01 = (s[n0][1] == -INFINITY) ? 0.0f : exp2f(s[n0][1] - safe0);
      const float p10 = (s[n0][2] == -INFINITY) ? 0.0f : exp2f(s[n0][2] - safe1);
      const float p11 = (s[n0][3] == -INFINITY) ? 0.0f : exp2f(s[n0][3] - safe1);
      const float p02 = (s[n1][0] == -INFINITY) ? 0.0f : exp2f(s[n1][0] - safe0);
      const float p03 = (s[n1][1] == -INFINITY) ? 0.0f : exp2f(s[n1][1] - safe0);
      const float p12 = (s[n1][2] == -INFINITY) ? 0.0f : exp2f(s[n1][2] - safe1);
      const float p13 = (s[n1][3] == -INFINITY) ? 0.0f : exp2f(s[n1][3] - safe1);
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
      o_acc[nt][0] *= alpha0; o_acc[nt][1] *= alpha0;
      o_acc[nt][2] *= alpha1; o_acc[nt][3] *= alpha1;
    }

    __syncthreads();
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int v_row = kt * 16 + (lane & 15);
      const int v_col_off = (lane >= 16) ? 8 : 0;
#pragma unroll
      for (int nt = 0; nt < 32; nt += 2) {
        uint32_t bv[4];
        q4_ldmatrix_x4_trans(bv, sKV + v_row * Q4_MQA_LD + nt * 8 + v_col_off);
        uint32_t bf0[2] = {bv[0], bv[1]};
        uint32_t bf1[2] = {bv[2], bv[3]};
        q4_mma_m16n8k16_bf16(o_acc[nt], pf[kt], bf0, o_acc[nt]);
        q4_mma_m16n8k16_bf16(o_acc[nt + 1], pf[kt], bf1, o_acc[nt + 1]);
      }
    }
    __syncthreads();
  }

  // Fused sigmoid-gated BF16 writeback
  const float inv0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
  const float inv1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
  const int qt0 = q_tile0 + wq0 + gid;
  const int qt1 = qt0 + 8;
  if (qt0 < M) {
    const int64_t off = (static_cast<int64_t>(qt0) * n_q + qh) * 256;
    __nv_bfloat16* dst = out + off;
    const __nv_bfloat16* gp = gate + off;
#pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
      const int col = nt * 8 + tid_g * 2;
      const float2 gf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(gp + col)));
      *reinterpret_cast<__nv_bfloat162*>(dst + col) = __floats2bfloat162_rn(
          o_acc[nt][0] * inv0 * q4_sigmoid(gf.x),
          o_acc[nt][1] * inv0 * q4_sigmoid(gf.y));
    }
  }
  if (qt1 < M) {
    const int64_t off = (static_cast<int64_t>(qt1) * n_q + qh) * 256;
    __nv_bfloat16* dst = out + off;
    const __nv_bfloat16* gp = gate + off;
#pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
      const int col = nt * 8 + tid_g * 2;
      const float2 gf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(gp + col)));
      *reinterpret_cast<__nv_bfloat162*>(dst + col) = __floats2bfloat162_rn(
          o_acc[nt][2] * inv1 * q4_sigmoid(gf.x),
          o_acc[nt][3] * inv1 * q4_sigmoid(gf.y));
    }
  }
}

__global__ void __launch_bounds__(128) k_q4_qsa_flash_prefill_mma_4warp_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ sel_groups,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ tok_seq,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t M,
    int32_t n_q,
    int32_t n_kv,
    int32_t budget_groups,
    float scale_log2) {
  const int32_t q_row = blockIdx.x;
  const int32_t kv_h = blockIdx.y;
  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid_g = lane & 3;
  const int32_t gqa = 8; // n_q / n_kv == 8
  const int32_t q_pos = __ldg(positions + q_row);
  const int32_t seq_idx = __ldg(tok_seq + q_row);
  if (q_pos < 0 || seq_idx < 0) return;

  // Skip tiles already computed by the Q-tiled causal PTX MMA kernel!
  __shared__ int32_t s_skip;
  if (tid == 0) {
    const int32_t q_tile0 = (q_row / Q4_MQA_BQ) * Q4_MQA_BQ;
    s_skip = q4_is_dense_qtile_t0(positions, tok_seq, sel_groups, q_tile0, M, budget_groups) ? 1 : 0;
  }
  __syncthreads();
  if (s_skip) return;

  extern __shared__ __nv_bfloat16 smem[];
  __nv_bfloat16* sQ = smem;                                            // [8][264] (4,224 B)
  __nv_bfloat16* sKV_w = smem + 8 * Q4_MQA_LD + warp * (16 * Q4_MQA_LD); // [16][264] (8,448 B)

  // Load 8 GQA query heads into sQ[0..7] (half the SMEM vs 16-row padded sQ!).
  for (int idx = tid; idx < 8 * 32; idx += 128) {
    const int hh = idx >> 5;
    const int c8 = idx & 31;
    uint4 val = __ldg(reinterpret_cast<const uint4*>(
        q_in + (static_cast<int64_t>(q_row) * n_q + kv_h * gqa + hh) * 256) + c8);
    *reinterpret_cast<uint4*>(sQ + hh * Q4_MQA_LD + c8 * 8) = val;
  }
  __syncthreads();

  // Half-register accumulators (64 live regs instead of 128 -> zero local-mem spills!).
  float o_acc[32][2];
#pragma unroll
  for (int nt = 0; nt < 32; ++nt) {
    o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f;
  }
  float m_row0 = -INFINITY;
  float l_row0 = 0.0f;

  const int32_t* bt = block_tables + static_cast<int64_t>(seq_idx) * max_blocks_per_seq;
  const int32_t n_complete = (q_pos + 1) >> 2;
  const bool use_sparse = (n_complete > budget_groups && sel_groups != nullptr);
  const int32_t n_groups_total = use_sparse ? budget_groups : n_complete;
  const int32_t* g_list = use_sparse ? (sel_groups + static_cast<int64_t>(q_row) * budget_groups) : nullptr;

  const auto run_tile16 = [&](const int32_t kv_slots[16]) {
    // Load K[16, 256] -> sKV_w via cp.async!
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int32_t sl = kv_slots[r];
      void* sp = sKV_w + r * Q4_MQA_LD + lane * 8;
      if (sl >= 0) {
        const void* gp = reinterpret_cast<const uint4*>(
            k_cache + (static_cast<int64_t>(sl) * n_kv + kv_h) * 256) + lane;
        q4_cp_async_cg_16(sp, gp);
      } else {
        *static_cast<uint4*>(sp) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    q4_cp_async_commit();
    q4_cp_async_wait0();
    __syncwarp();

    float s[2][2];
    s[0][0] = s[0][1] = 0.0f;
    s[1][0] = s[1][1] = 0.0f;
    const int r0 = gid;
    for (int d0 = 0; d0 < 256; d0 += 16) {
      uint32_t af[4];
      af[0] = *reinterpret_cast<const uint32_t*>(sQ + r0 * Q4_MQA_LD + d0 + tid_g * 2);
      af[1] = 0u;
      af[2] = *reinterpret_cast<const uint32_t*>(sQ + r0 * Q4_MQA_LD + d0 + 8 + tid_g * 2);
      af[3] = 0u;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int kn = nt * 8 + gid;
        uint32_t bf[2];
        bf[0] = *reinterpret_cast<const uint32_t*>(sKV_w + kn * Q4_MQA_LD + d0 + tid_g * 2);
        bf[1] = *reinterpret_cast<const uint32_t*>(sKV_w + kn * Q4_MQA_LD + d0 + 8 + tid_g * 2);
        q4_mma_m16n8k16_top8_bf16(s[nt], af, bf, s[nt]);
      }
    }
    __syncwarp();

    // Load V[16, 256] -> sKV_w via cp.async overlapped with online softmax!
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int32_t sl = kv_slots[r];
      void* sp = sKV_w + r * Q4_MQA_LD + lane * 8;
      if (sl >= 0) {
        const void* gp = reinterpret_cast<const uint4*>(
            v_cache + (static_cast<int64_t>(sl) * n_kv + kv_h) * 256) + lane;
        q4_cp_async_cg_16(sp, gp);
      } else {
        *static_cast<uint4*>(sp) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    q4_cp_async_commit();

    float tmax0 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int c0 = nt * 8 + tid_g * 2;
      const int c1 = c0 + 1;
      s[nt][0] = (kv_slots[c0] >= 0) ? s[nt][0] * scale_log2 : -INFINITY;
      s[nt][1] = (kv_slots[c1] >= 0) ? s[nt][1] * scale_log2 : -INFINITY;
      tmax0 = fmaxf(tmax0, fmaxf(s[nt][0], s[nt][1]));
    }
    tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1));
    tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2));

    const float mn0 = fmaxf(m_row0, tmax0);
    const float safe0 = (mn0 == -INFINITY) ? 0.0f : mn0;
    const float alpha0 = exp2f(m_row0 - safe0);
    m_row0 = mn0;

    const float p00 = (s[0][0] == -INFINITY) ? 0.0f : exp2f(s[0][0] - safe0);
    const float p01 = (s[0][1] == -INFINITY) ? 0.0f : exp2f(s[0][1] - safe0);
    const float p02 = (s[1][0] == -INFINITY) ? 0.0f : exp2f(s[1][0] - safe0);
    const float p03 = (s[1][1] == -INFINITY) ? 0.0f : exp2f(s[1][1] - safe0);

    float tsum0 = (p00 + p01) + (p02 + p03);
    tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 1);
    tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 2);
    l_row0 = fmaf(l_row0, alpha0, tsum0);

    __nv_bfloat162 b00 = __floats2bfloat162_rn(p00, p01);
    __nv_bfloat162 b01 = __floats2bfloat162_rn(p02, p03);
    uint32_t pf[4];
    pf[0] = *reinterpret_cast<uint32_t*>(&b00);
    pf[1] = 0u;
    pf[2] = *reinterpret_cast<uint32_t*>(&b01);
    pf[3] = 0u;

#pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
      o_acc[nt][0] *= alpha0; o_acc[nt][1] *= alpha0;
    }

    q4_cp_async_wait0();
    __syncwarp();
    const int v_row = lane & 15;
    const int v_col_off = (lane >= 16) ? 8 : 0;
#pragma unroll
    for (int nt = 0; nt < 32; nt += 2) {
      uint32_t bv[4];
      q4_ldmatrix_x4_trans(bv, sKV_w + v_row * Q4_MQA_LD + nt * 8 + v_col_off);
      uint32_t bf0[2] = {bv[0], bv[1]};
      uint32_t bf1[2] = {bv[2], bv[3]};
      q4_mma_m16n8k16_top8_bf16(o_acc[nt], pf, bf0, o_acc[nt]);
      q4_mma_m16n8k16_top8_bf16(o_acc[nt + 1], pf, bf1, o_acc[nt + 1]);
    }
    __syncwarp();
  };

  // Split 4-token groups evenly across all 4 warps (4 groups = 16 tokens per MMA tile).
  const int32_t g_per_warp = ((n_groups_total + 3) / 4 + 3) / 4 * 4;
  const int32_t w_g0 = warp * g_per_warp;
  const int32_t w_g1 = min(n_groups_total, w_g0 + g_per_warp);
  for (int32_t gb = w_g0; gb < w_g1; gb += 4) {
    int32_t kv_slots[16];
    bool any = false;
#pragma unroll
    for (int32_t gi = 0; gi < 4; ++gi) {
      const int32_t g_idx = gb + gi;
      int32_t sbase = -1;
      if (g_idx < w_g1) {
        const int32_t g = use_sparse ? __ldg(g_list + g_idx) : g_idx;
        if (g >= 0 && g < n_complete) {
          const int32_t pb = __ldg(bt + (g >> 4));
          sbase = (pb << 6) | ((g & 15) << 2);
          any = true;
        }
      }
      kv_slots[gi * 4 + 0] = (sbase >= 0) ? (sbase + 0) : -1;
      kv_slots[gi * 4 + 1] = (sbase >= 0) ? (sbase + 1) : -1;
      kv_slots[gi * 4 + 2] = (sbase >= 0) ? (sbase + 2) : -1;
      kv_slots[gi * 4 + 3] = (sbase >= 0) ? (sbase + 3) : -1;
    }
    if (any) run_tile16(kv_slots);
  }

  // Tail tokens (0..3) handled by warp 3.
  const int32_t tail_base = n_complete << 2;
  const int32_t tail_cnt = (q_pos + 1) - tail_base;
  if (tail_cnt > 0 && warp == 3) {
    int32_t kv_slots[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      if (r < tail_cnt) {
        const int32_t kp = tail_base + r;
        const int32_t pb = __ldg(bt + (kp >> 6));
        kv_slots[r] = (pb << 6) | (kp & 63);
      } else {
        kv_slots[r] = -1;
      }
    }
    run_tile16(kv_slots);
  }

  // 1-pass exact FP32 LSE merge across all 4 warps + fused sigmoid gate!
  __shared__ float s_m[4][8];
  __shared__ float s_l[4][8];
  __syncthreads();
  if (tid_g == 0) {
    s_m[warp][gid] = m_row0;
    s_l[warp][gid] = l_row0;
  }
  float* s_o = reinterpret_cast<float*>(smem); // [4][8][256] = 32,768 B <= 42,240 B
#pragma unroll
  for (int nt = 0; nt < 32; ++nt) {
    float* p = s_o + (warp * 8 + gid) * 256 + nt * 8 + tid_g * 2;
    p[0] = o_acc[nt][0];
    p[1] = o_acc[nt][1];
  }
  __syncthreads();

  for (int idx = tid; idx < 8 * 256; idx += 128) {
    const int rh = idx >> 8;
    const int d = idx & 255;
    const float mg = fmaxf(fmaxf(s_m[0][rh], s_m[1][rh]), fmaxf(s_m[2][rh], s_m[3][rh]));
    float num = 0.0f, den = 0.0f;
    if (mg > -INFINITY) {
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        if (s_l[w][rh] > 0.0f) {
          const float sc = exp2f(s_m[w][rh] - mg);
          num = fmaf(s_o[(w * 8 + rh) * 256 + d], sc, num);
          den = fmaf(s_l[w][rh], sc, den);
        }
      }
    }
    const int64_t off = (static_cast<int64_t>(q_row) * n_q + kv_h * gqa + rh) * 256 + d;
    const float gv = q4_sigmoid(__bfloat162float(__ldg(gate + off)));
    out[off] = __float2bfloat16_rn((den > 0.0f ? (num / den) : 0.0f) * gv);
  }
}

Q4_API int32_t aiko_q4_qsa_attn_flash_gated_bf16(
    void* out, void* partial_out, void* partial_ml,
    const void* q_in, const void* gate,
    const void* k_cache, const void* v_cache,
    const void* sel_groups, const void* positions, const void* tok_seq,
    const void* block_tables, int32_t max_blocks_per_seq,
    int32_t M, int32_t n_q, int32_t n_kv, int32_t budget_groups,
    int32_t n_splits, float scale, uint64_t stream) {
  if (M <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  if (M <= 16 && n_splits > 1) {
    dim3 g1(M, n_kv, n_splits);
    k_q4_qsa_flash_splitk_bf16<<<g1, 256, 0, st>>>(
        static_cast<float*>(partial_out), static_cast<float*>(partial_ml),
        static_cast<const __nv_bfloat16*>(q_in),
        static_cast<const __nv_bfloat16*>(k_cache), static_cast<const __nv_bfloat16*>(v_cache),
        static_cast<const int32_t*>(sel_groups),
        static_cast<const int32_t*>(positions), static_cast<const int32_t*>(tok_seq),
        static_cast<const int32_t*>(block_tables), max_blocks_per_seq,
        n_q, n_kv, budget_groups, n_splits, scale);
    cudaError_t e1 = cudaGetLastError();
    if (e1 != cudaSuccess) return static_cast<int32_t>(e1);
    dim3 g2(M, n_q);
    k_q4_qsa_flash_combine_gated_bf16<<<g2, 32, 0, st>>>(
        static_cast<__nv_bfloat16*>(out),
        static_cast<const float*>(partial_out), static_cast<const float*>(partial_ml),
        static_cast<const __nv_bfloat16*>(gate), static_cast<const int32_t*>(positions),
        n_q, n_splits);
    return q4_check(cudaGetLastError());
  }
  if (n_q == n_kv * 8) {
    static bool smem_ok = false;
    if (!smem_ok) {
      cudaFuncSetAttribute(k_q4_qsa_flash_causal_qtiled_mma_bf16,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(Q4_QSA_CAUSAL_SMEM));
      cudaFuncSetAttribute(k_q4_qsa_flash_prefill_mma_4warp_bf16,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(Q4_QSA_SPARSE_SMEM));
      smem_ok = true;
    }
    const float scale_log2 = scale * Q4_LOG2E;
    const int32_t n_qtiles = (M + Q4_MQA_BQ - 1) / Q4_MQA_BQ;
    dim3 gc(n_qtiles, n_q);
    k_q4_qsa_flash_causal_qtiled_mma_bf16<<<gc, 128, Q4_QSA_CAUSAL_SMEM, st>>>(
        static_cast<__nv_bfloat16*>(out),
        static_cast<const __nv_bfloat16*>(q_in), static_cast<const __nv_bfloat16*>(gate),
        static_cast<const __nv_bfloat16*>(k_cache), static_cast<const __nv_bfloat16*>(v_cache),
        static_cast<const int32_t*>(sel_groups),
        static_cast<const int32_t*>(positions), static_cast<const int32_t*>(tok_seq),
        static_cast<const int32_t*>(block_tables), max_blocks_per_seq,
        M, n_q, n_kv, budget_groups, scale_log2);
    cudaError_t e1 = cudaGetLastError();
    if (e1 != cudaSuccess) return static_cast<int32_t>(e1);
    dim3 gs(M, n_kv);
    k_q4_qsa_flash_prefill_mma_4warp_bf16<<<gs, 128, Q4_QSA_SPARSE_SMEM, st>>>(
        static_cast<__nv_bfloat16*>(out),
        static_cast<const __nv_bfloat16*>(q_in), static_cast<const __nv_bfloat16*>(gate),
        static_cast<const __nv_bfloat16*>(k_cache), static_cast<const __nv_bfloat16*>(v_cache),
        static_cast<const int32_t*>(sel_groups),
        static_cast<const int32_t*>(positions), static_cast<const int32_t*>(tok_seq),
        static_cast<const int32_t*>(block_tables), max_blocks_per_seq,
        M, n_q, n_kv, budget_groups, scale_log2);
    return q4_check(cudaGetLastError());
  }
  dim3 gp(M, n_kv);
  k_q4_qsa_flash_prefill_gated_bf16<<<gp, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(out),
      static_cast<const __nv_bfloat16*>(q_in), static_cast<const __nv_bfloat16*>(gate),
      static_cast<const __nv_bfloat16*>(k_cache), static_cast<const __nv_bfloat16*>(v_cache),
      static_cast<const int32_t*>(sel_groups),
      static_cast<const int32_t*>(positions), static_cast<const int32_t*>(tok_seq),
      static_cast<const int32_t*>(block_tables), max_blocks_per_seq,
      n_q, n_kv, budget_groups, scale);
  return q4_check(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 12. Stage 3: Token-Sorted Grouped WMMA Tensor Core NVFP4 MoE (M >= 16)
//     + Fused MoE Prep (router topk8 + shared silu_mul) + Fused Shared+mHC
//     + Zero-Copy Strided GDN Forward
// ---------------------------------------------------------------------------
__global__ void k_q4_moe_count(
    int32_t* __restrict__ counts,
    const int32_t* __restrict__ topk_ids,
    int32_t total) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  atomicAdd(&counts[topk_ids[i]], 1);
}

__global__ void k_q4_moe_prefix_and_tiles(
    int32_t* __restrict__ offsets,
    int32_t* __restrict__ cursors,
    int32_t* __restrict__ tile_count,
    int32_t* __restrict__ tiles, // [max_tiles, 3] = (expert_e, start, len)
    const int32_t* __restrict__ counts,
    int32_t num_experts) {
  const int32_t tid = threadIdx.x;
  __shared__ int32_t s_cnt[256];
  __shared__ int32_t s_off[257];
  s_cnt[tid] = (tid < num_experts) ? counts[tid] : 0;
  __syncthreads();
  if (tid == 0) {
    int32_t acc = 0;
    int32_t nt = 0;
    for (int32_t e = 0; e < num_experts; ++e) {
      const int32_t c = s_cnt[e];
      s_off[e] = acc;
      for (int32_t st = 0; st < c; st += 16) {
        const int32_t len = (c - st < 16) ? (c - st) : 16;
        tiles[nt * 3 + 0] = e;
        tiles[nt * 3 + 1] = acc + st;
        tiles[nt * 3 + 2] = len;
        ++nt;
      }
      acc += c;
    }
    s_off[num_experts] = acc;
    tile_count[0] = nt;
  }
  __syncthreads();
  if (tid <= num_experts) offsets[tid] = s_off[tid];
  if (tid < num_experts) cursors[tid] = s_off[tid];
}

__global__ void k_q4_moe_scatter(
    int32_t* __restrict__ sorted_slot,
    int32_t* __restrict__ sorted_tok,
    int32_t* __restrict__ inv_pos,
    int32_t* __restrict__ cursors,
    const int32_t* __restrict__ topk_ids,
    int32_t total,
    int32_t top_k) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int32_t e = topk_ids[i];
  const int32_t dst = atomicAdd(&cursors[e], 1);
  sorted_slot[dst] = i;
  sorted_tok[dst] = i / top_k;
  inv_pos[i] = dst;
}

__device__ __forceinline__ void q4_dequant_fp4_16_to_bf16_smem(
    __nv_bfloat16* dst16, uint2 packed, float scale_e4m3) {
  uint32_t h0[4], h1[4];
  q4_e2m1x8_to_f16x2(packed.x, h0);
  q4_e2m1x8_to_f16x2(packed.y, h1);
  __nv_bfloat162 out0[4], out1[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h0[j]));
    out0[j] = __floats2bfloat162_rn(f.x * scale_e4m3, f.y * scale_e4m3);
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h1[j]));
    out1[j] = __floats2bfloat162_rn(f.x * scale_e4m3, f.y * scale_e4m3);
  }
  uint4* d4 = reinterpret_cast<uint4*>(dst16);
  d4[0] = *reinterpret_cast<const uint4*>(out0);
  d4[1] = *reinterpret_cast<const uint4*>(out1);
}

__global__ void k_q4_nvfp4_moe_grouped_gate_up_silu_wmma(
    __nv_bfloat16* __restrict__ inter_sorted, // [M*top_k, inter] BF16
    const __nv_bfloat16* __restrict__ x,      // [M, H] BF16
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ s_gate,
    const float* __restrict__ s2_gate,
    const uint8_t* __restrict__ w_up,
    const uint8_t* __restrict__ s_up,
    const float* __restrict__ s2_up,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ sorted_tok,
    int32_t H,
    int32_t inter) {
  using namespace nvcuda;
  const int32_t tile_idx = blockIdx.y;
  if (tile_idx >= tile_count[0]) return;
  const int32_t n_base = blockIdx.x * 64;
  const int32_t tid = threadIdx.x; // 128 (4 warps)
  const int32_t warp = tid >> 5;   // 0..3

  const int32_t e = tiles[tile_idx * 3 + 0];
  const int32_t start = tiles[tile_idx * 3 + 1];
  const int32_t len = tiles[tile_idx * 3 + 2];

  __shared__ __nv_bfloat16 s_x[16][32];
  __shared__ __nv_bfloat16 s_wg[64][32];
  __shared__ __nv_bfloat16 s_wu[64][32];
  __shared__ float s_cg[4][256];
  __shared__ float s_cu[4][256];

  wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bg_frag, bu_frag;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> cg_frag, cu_frag;
  wmma::fill_fragment(cg_frag, 0.0f);
  wmma::fill_fragment(cu_frag, 0.0f);

  const int32_t kh = H >> 1;
  const int32_t sg_stride = H >> 4;
  const int32_t n_local = tid >> 1; // 0..63
  const int32_t g16 = tid & 1;      // 0..1
  const int64_t row_idx = static_cast<int64_t>(e) * inter + (n_base + n_local);
  const uint2* wg_ptr = reinterpret_cast<const uint2*>(w_gate + row_idx * kh);
  const uint8_t* sg_ptr = s_gate + row_idx * sg_stride;
  const uint2* wu_ptr = reinterpret_cast<const uint2*>(w_up + row_idx * kh);
  const uint8_t* su_ptr = s_up + row_idx * sg_stride;

  const int32_t xr = tid >> 2;        // 0..15 (valid for tid < 64)
  const int32_t xc = (tid & 3) << 3;  // 0, 8, 16, 24
  const int32_t x_tok = (tid < 64 && xr < len) ? sorted_tok[start + xr] : -1;

  for (int32_t k0 = 0; k0 < H; k0 += 32) {
    if (tid < 64) {
      if (x_tok >= 0) {
        *reinterpret_cast<uint4*>(&s_x[xr][xc]) =
            __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(x_tok) * H + k0 + xc));
      } else {
        *reinterpret_cast<uint4*>(&s_x[xr][xc]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    const int32_t g_abs = (k0 >> 4) + g16;
    q4_dequant_fp4_16_to_bf16_smem(
        &s_wg[n_local][g16 << 4], __ldg(wg_ptr + g_abs), q4_e4m3_to_f32(__ldg(sg_ptr + g_abs)));
    q4_dequant_fp4_16_to_bf16_smem(
        &s_wu[n_local][g16 << 4], __ldg(wu_ptr + g_abs), q4_e4m3_to_f32(__ldg(su_ptr + g_abs)));
    __syncthreads();

#pragma unroll
    for (int32_t kk = 0; kk < 32; kk += 16) {
      wmma::load_matrix_sync(a_frag, &s_x[0][kk], 32);
      wmma::load_matrix_sync(bg_frag, &s_wg[warp * 16][kk], 32);
      wmma::load_matrix_sync(bu_frag, &s_wu[warp * 16][kk], 32);
      wmma::mma_sync(cg_frag, a_frag, bg_frag, cg_frag);
      wmma::mma_sync(cu_frag, a_frag, bu_frag, cu_frag);
    }
    __syncthreads();
  }

  wmma::store_matrix_sync(s_cg[warp], cg_frag, 16, wmma::mem_row_major);
  wmma::store_matrix_sync(s_cu[warp], cu_frag, 16, wmma::mem_row_major);
  __syncwarp();
  const float s2g = __ldg(s2_gate + e);
  const float s2u = __ldg(s2_up + e);
  const int32_t lane = tid & 31;
  const int32_t n_off = n_base + warp * 16;
  for (int32_t idx = lane; idx < len * 16; idx += 32) {
    const int32_t r = idx >> 4;
    const int32_t c = idx & 15;
    const float gv = s_cg[warp][idx] * s2g;
    const float uv = s_cu[warp][idx] * s2u;
    inter_sorted[static_cast<int64_t>(start + r) * inter + n_off + c] =
        __float2bfloat16(q4_silu(gv) * uv);
  }
}

__global__ void k_q4_nvfp4_moe_grouped_down_wmma(
    __nv_bfloat16* __restrict__ down_sorted,     // [M*top_k, H] BF16
    const __nv_bfloat16* __restrict__ inter_sorted, // [M*top_k, inter] BF16
    const float* __restrict__ topk_w,
    const uint8_t* __restrict__ w_down,
    const uint8_t* __restrict__ s_down,
    const float* __restrict__ s2_down,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ sorted_slot,
    int32_t H,
    int32_t inter) {
  using namespace nvcuda;
  const int32_t tile_idx = blockIdx.y;
  if (tile_idx >= tile_count[0]) return;
  const int32_t n_base = blockIdx.x * 64;
  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;

  const int32_t e = tiles[tile_idx * 3 + 0];
  const int32_t start = tiles[tile_idx * 3 + 1];
  const int32_t len = tiles[tile_idx * 3 + 2];

  __shared__ __nv_bfloat16 s_x[16][32];
  __shared__ __nv_bfloat16 s_wd[64][32];
  __shared__ float s_cd[4][256];

  wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bd_frag;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> cd_frag;
  wmma::fill_fragment(cd_frag, 0.0f);

  const int32_t ki = inter >> 1;
  const int32_t si_stride = inter >> 4;
  const int32_t n_local = tid >> 1;
  const int32_t g16 = tid & 1;
  const int64_t row_idx = static_cast<int64_t>(e) * H + (n_base + n_local);
  const uint2* wd_ptr = reinterpret_cast<const uint2*>(w_down + row_idx * ki);
  const uint8_t* sd_ptr = s_down + row_idx * si_stride;

  const int32_t xr = tid >> 2;
  const int32_t xc = (tid & 3) << 3;
  for (int32_t k0 = 0; k0 < inter; k0 += 32) {
    if (tid < 64) {
      if (xr < len) {
        *reinterpret_cast<uint4*>(&s_x[xr][xc]) = __ldg(
            reinterpret_cast<const uint4*>(
                inter_sorted + static_cast<int64_t>(start + xr) * inter + k0 + xc));
      } else {
        *reinterpret_cast<uint4*>(&s_x[xr][xc]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    const int32_t g_abs = (k0 >> 4) + g16;
    q4_dequant_fp4_16_to_bf16_smem(
        &s_wd[n_local][g16 << 4], __ldg(wd_ptr + g_abs), q4_e4m3_to_f32(__ldg(sd_ptr + g_abs)));
    __syncthreads();

#pragma unroll
    for (int32_t kk = 0; kk < 32; kk += 16) {
      wmma::load_matrix_sync(a_frag, &s_x[0][kk], 32);
      wmma::load_matrix_sync(bd_frag, &s_wd[warp * 16][kk], 32);
      wmma::mma_sync(cd_frag, a_frag, bd_frag, cd_frag);
    }
    __syncthreads();
  }

  wmma::store_matrix_sync(s_cd[warp], cd_frag, 16, wmma::mem_row_major);
  __syncwarp();
  const float s2d = __ldg(s2_down + e);
  const int32_t lane = tid & 31;
  const int32_t n_off = n_base + warp * 16;
  for (int32_t idx = lane; idx < len * 16; idx += 32) {
    const int32_t r = idx >> 4;
    const int32_t c = idx & 15;
    const float rw = s2d * __ldg(topk_w + sorted_slot[start + r]);
    down_sorted[static_cast<int64_t>(start + r) * H + n_off + c] =
        __float2bfloat16(s_cd[warp][idx] * rw);
  }
}

__global__ void k_q4_moe_unpermute_accum_bf16(
    __nv_bfloat16* __restrict__ out,              // [M, H] BF16
    const __nv_bfloat16* __restrict__ down_sorted,// [M*top_k, H] BF16
    const int32_t* __restrict__ inv_pos,          // [M*top_k]
    int32_t M,
    int32_t top_k,
    int32_t H) {
  const int32_t m = blockIdx.y;
  const int32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t n_vec = H >> 3;
  if (m >= M || vi >= n_vec) return;
  float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int32_t k = 0; k < top_k; ++k) {
    const int32_t sr = __ldg(inv_pos + m * top_k + k);
    const uint4 raw = __ldg(
        reinterpret_cast<const uint4*>(down_sorted + static_cast<int64_t>(sr) * H) + vi);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(p[j]);
      sum[j * 2 + 0] += f.x;
      sum[j * 2 + 1] += f.y;
    }
  }
  __nv_bfloat162 op[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    op[j] = __floats2bfloat162_rn(sum[j * 2 + 0], sum[j * 2 + 1]);
  }
  reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * H)[vi] =
      *reinterpret_cast<const uint4*>(op);
}

// Fused MoE Prep: parallel warp router top-8 + shared silu(g)*u + gate_logit copy
// reading directly from `moe_in_fused [M, stride]` (eliminates split_moe_in + sh_silu_mul!)
__global__ void k_q4_moe_prep_fused_bf16(
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_w,
    __nv_bfloat16* __restrict__ sh_gu,
    __nv_bfloat16* __restrict__ sh_gate_logit,
    const __nv_bfloat16* __restrict__ fused,
    int32_t M,
    int32_t n_exp,
    int32_t inter,
    int32_t top_k,
    int32_t stride) {
  const int32_t m = blockIdx.x;
  const int32_t tid = threadIdx.x; // 256
  if (m >= M) return;
  const __nv_bfloat16* row = fused + static_cast<int64_t>(m) * stride;

  // 1. Shared MLP silu(gate) * up + gate logit.
  for (int32_t i = tid; i < inter; i += 256) {
    const float gv = __bfloat162float(row[n_exp + i]);
    const float uv = __bfloat162float(row[n_exp + inter + i]);
    sh_gu[static_cast<int64_t>(m) * inter + i] = __float2bfloat16(q4_silu(gv) * uv);
  }
  if (tid == 0) {
    sh_gate_logit[m] = row[n_exp + inter + inter];
  }

  // 2. Parallel router softmax + top-8 (all 256 threads participate!).
  __shared__ float probs[256];
  __shared__ float sm_val[8];
  __shared__ int32_t sm_idx[8];
  const float v = (tid < n_exp) ? __bfloat162float(row[tid]) : -1e30f;
  float mx = v;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  if ((tid & 31) == 0) sm_val[tid >> 5] = mx;
  __syncthreads();
  float gmax = sm_val[0];
#pragma unroll
  for (int i = 1; i < 8; ++i) gmax = fmaxf(gmax, sm_val[i]);

  const float ex = (tid < n_exp) ? expf(v - gmax) : 0.0f;
  const float wsum = q4_warp_sum(ex);
  if ((tid & 31) == 0) sm_val[tid >> 5] = wsum;
  __syncthreads();
  float tot = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) tot += sm_val[i];
  float p = (tot > 0.0f) ? (ex / tot) : 0.0f;
  probs[tid] = p;
  __syncthreads();

  float sel_sum = 0.0f;
  for (int32_t k = 0; k < top_k; ++k) {
    float bv = probs[tid];
    int32_t bi = tid;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((tid & 31) == 0) { sm_val[tid >> 5] = bv; sm_idx[tid >> 5] = bi; }
    __syncthreads();
    if (tid == 0) {
      float gv = sm_val[0];
      int32_t gi = sm_idx[0];
#pragma unroll
      for (int w = 1; w < 8; ++w) {
        if (sm_val[w] > gv || (sm_val[w] == gv && sm_idx[w] < gi)) { gv = sm_val[w]; gi = sm_idx[w]; }
      }
      topk_ids[static_cast<int64_t>(m) * top_k + k] = gi;
      topk_w[static_cast<int64_t>(m) * top_k + k] = gv;
      sel_sum += gv;
      probs[gi] = -2.0f;
    }
    __syncthreads();
  }
  if (tid == 0 && sel_sum > 0.0f) {
    const float inv_s = 1.0f / sel_sum;
    for (int32_t k = 0; k < top_k; ++k) {
      topk_w[static_cast<int64_t>(m) * top_k + k] *= inv_s;
    }
  }
}

// Fused add_gated_shared + mhc_post_inject (vectorized uint4!).
__global__ void k_q4_add_shared_mhc_inject_bf16(
    __nv_bfloat16* __restrict__ r_out,
    const __nv_bfloat16* __restrict__ r_in,
    const __nv_bfloat16* __restrict__ routed,
    const __nv_bfloat16* __restrict__ shared,
    const __nv_bfloat16* __restrict__ gate_logit,
    const __nv_bfloat16* __restrict__ inject,
    int32_t rows,
    int32_t n_embd,
    int32_t hc,
    float inv_hc) {
  const int32_t row = blockIdx.y;
  if (row >= rows) return;
  const float sg = q4_sigmoid(__bfloat162float(gate_logit[row]));
  if ((n_embd & 7) == 0) {
    const int32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t n_vec = n_embd >> 3;
    if (vi >= n_vec) return;
    const uint4 rr = __ldg(reinterpret_cast<const uint4*>(routed + static_cast<int64_t>(row) * n_embd) + vi);
    const uint4 sr = __ldg(reinterpret_cast<const uint4*>(shared + static_cast<int64_t>(row) * n_embd) + vi);
    const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&rr);
    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sr);
    float b[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fr = __bfloat1622float2(rp[j]);
      const float2 fs = __bfloat1622float2(sp[j]);
      b[j * 2 + 0] = fmaf(fs.x, sg, fr.x);
      b[j * 2 + 1] = fmaf(fs.y, sg, fr.y);
    }
    const int64_t rbase = static_cast<int64_t>(row) * hc * n_embd;
    for (int32_t c = 0; c < hc; ++c) {
      const float w = 2.0f * q4_sigmoid(__bfloat162float(inject[static_cast<int64_t>(row) * hc + c]) * inv_hc);
      const int64_t off = rbase + static_cast<int64_t>(c) * n_embd;
      const uint4 ir = reinterpret_cast<const uint4*>(r_in + off)[vi];
      const __nv_bfloat162* ip = reinterpret_cast<const __nv_bfloat162*>(&ir);
      __nv_bfloat162 op[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fi = __bfloat1622float2(ip[j]);
        op[j] = __floats2bfloat162_rn(fmaf(b[j * 2 + 0], w, fi.x), fmaf(b[j * 2 + 1], w, fi.y));
      }
      reinterpret_cast<uint4*>(r_out + off)[vi] = *reinterpret_cast<const uint4*>(op);
    }
    return;
  }
  const int32_t d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= n_embd) return;
  const float bv = fmaf(__bfloat162float(shared[static_cast<int64_t>(row) * n_embd + d]), sg,
                        __bfloat162float(routed[static_cast<int64_t>(row) * n_embd + d]));
  const int64_t rbase = static_cast<int64_t>(row) * hc * n_embd;
  for (int32_t c = 0; c < hc; ++c) {
    const float w = 2.0f * q4_sigmoid(__bfloat162float(inject[static_cast<int64_t>(row) * hc + c]) * inv_hc);
    const int64_t idx = rbase + static_cast<int64_t>(c) * n_embd + d;
    r_out[idx] = __float2bfloat16(fmaf(bv, w, __bfloat162float(r_in[idx])));
  }
}

// 2D parallel causal conv1d + SiLU for prefill (8 tokens/CTA, 100% SM saturation!).
__global__ void k_q4_gdn_conv_silu_prefill_strided(
    float* __restrict__ qkv_silu_f32,
    const float* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ fused,
    int32_t stride,
    const __nv_bfloat16* __restrict__ conv_w,
    const int32_t* __restrict__ prev_slot_ptr,
    int32_t T,
    int32_t C,
    int32_t has_init) {
  const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const int32_t t0 = blockIdx.y * 8;
  const int32_t t1 = (t0 + 8 < T) ? (t0 + 8) : T;
  const int32_t prev_slot = prev_slot_ptr[0];
  const bool use_prev = (has_init && prev_slot >= 0);
  const int64_t sbase = use_prev ? (static_cast<int64_t>(prev_slot) * 3 * C) : 0;

  auto get_x = [&](int32_t idx) -> float {
    if (idx >= 0) {
      return __bfloat162float(__ldg(fused + static_cast<int64_t>(idx) * stride + c));
    }
    return use_prev ? __ldg(conv_state + sbase + static_cast<int64_t>(idx + 3) * C + c) : 0.0f;
  };
  float h0 = get_x(t0 - 3);
  float h1 = get_x(t0 - 2);
  float h2 = get_x(t0 - 1);
  const float w0 = __bfloat162float(__ldg(conv_w + static_cast<int64_t>(c) * 4 + 0));
  const float w1 = __bfloat162float(__ldg(conv_w + static_cast<int64_t>(c) * 4 + 1));
  const float w2 = __bfloat162float(__ldg(conv_w + static_cast<int64_t>(c) * 4 + 2));
  const float w3 = __bfloat162float(__ldg(conv_w + static_cast<int64_t>(c) * 4 + 3));
  for (int32_t t = t0; t < t1; ++t) {
    const float x = __bfloat162float(__ldg(fused + static_cast<int64_t>(t) * stride + c));
    qkv_silu_f32[static_cast<int64_t>(t) * C + c] =
        q4_silu(fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3))));
    h0 = h1; h1 = h2; h2 = x;
  }
}

__global__ void k_q4_gdn_conv_state_save_strided(
    float* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ fused,
    int32_t stride,
    const int32_t* __restrict__ prev_slot_ptr,
    const int32_t* __restrict__ dst_slots,
    int32_t T,
    int32_t C,
    int32_t has_init,
    int32_t snap_tok_idx = -1,
    int32_t snap_slot = -1) {
  const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const int32_t prev_slot = prev_slot_ptr[0];
  const bool use_prev = (has_init && prev_slot >= 0);
  const int64_t sbase = use_prev ? (static_cast<int64_t>(prev_slot) * 3 * C) : 0;
  auto get_x = [&](int32_t idx) -> float {
    if (idx >= 0) {
      return __bfloat162float(__ldg(fused + static_cast<int64_t>(idx) * stride + c));
    }
    return use_prev ? __ldg(conv_state + sbase + static_cast<int64_t>(idx + 3) * C + c) : 0.0f;
  };
  if (snap_tok_idx > 0 && snap_tok_idx <= T && snap_slot >= 0) {
    const int64_t snbase = static_cast<int64_t>(snap_slot) * 3 * C;
    conv_state[snbase + 0LL * C + c] = get_x(snap_tok_idx - 3);
    conv_state[snbase + 1LL * C + c] = get_x(snap_tok_idx - 2);
    conv_state[snbase + 2LL * C + c] = get_x(snap_tok_idx - 1);
  }
  const float h0 = get_x(T - 3);
  const float h1 = get_x(T - 2);
  const float h2 = get_x(T - 1);
  const int64_t dbase = static_cast<int64_t>(dst_slots[0]) * 3 * C;
  conv_state[dbase + 0LL * C + c] = h0;
  conv_state[dbase + 1LL * C + c] = h1;
  conv_state[dbase + 2LL * C + c] = h2;
}

// Strided GDN conv/gates/out reading directly from `gdn_in_fused [M, qkv + z + 2*hv]`!
__global__ void k_q4_gdn_conv_silu_seq_strided(
    float* __restrict__ qkv_silu_f32,
    float* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ fused,
    int32_t stride,
    const __nv_bfloat16* __restrict__ conv_w,
    const int32_t* __restrict__ prev_slot_ptr,
    const int32_t* __restrict__ dst_slots,
    int32_t T,
    int32_t C,
    int32_t has_init,
    int32_t slot_per_tok) {
  const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const int32_t prev_slot = prev_slot_ptr[0];
  float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
  if (has_init && prev_slot >= 0) {
    const int64_t sbase = static_cast<int64_t>(prev_slot) * 3 * C;
    h0 = conv_state[sbase + 0LL * C + c];
    h1 = conv_state[sbase + 1LL * C + c];
    h2 = conv_state[sbase + 2LL * C + c];
  }
  const float w0 = __bfloat162float(conv_w[static_cast<int64_t>(c) * 4 + 0]);
  const float w1 = __bfloat162float(conv_w[static_cast<int64_t>(c) * 4 + 1]);
  const float w2 = __bfloat162float(conv_w[static_cast<int64_t>(c) * 4 + 2]);
  const float w3 = __bfloat162float(conv_w[static_cast<int64_t>(c) * 4 + 3]);
  for (int32_t t = 0; t < T; ++t) {
    const float x = __bfloat162float(fused[static_cast<int64_t>(t) * stride + c]);
    qkv_silu_f32[static_cast<int64_t>(t) * C + c] =
        q4_silu(fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3))));
    h0 = h1; h1 = h2; h2 = x;
    if (slot_per_tok) {
      const int64_t dbase = static_cast<int64_t>(dst_slots[t]) * 3 * C;
      conv_state[dbase + 0LL * C + c] = h0;
      conv_state[dbase + 1LL * C + c] = h1;
      conv_state[dbase + 2LL * C + c] = h2;
    }
  }
  if (!slot_per_tok) {
    const int64_t dbase = static_cast<int64_t>(dst_slots[0]) * 3 * C;
    conv_state[dbase + 0LL * C + c] = h0;
    conv_state[dbase + 1LL * C + c] = h1;
    conv_state[dbase + 2LL * C + c] = h2;
  }
}

__global__ void k_q4_gdn_conv_silu_batch_strided(
    float* __restrict__ qkv_silu_f32,
    float* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ fused,
    int32_t stride,
    const __nv_bfloat16* __restrict__ conv_w,
    const int32_t* __restrict__ prev_slots,
    const int32_t* __restrict__ dst_slots,
    int32_t B,
    int32_t C) {
  const int32_t b = blockIdx.y;
  const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= B || c >= C) return;
  const int64_t sbase = static_cast<int64_t>(prev_slots[b]) * 3 * C;
  const float h0 = conv_state[sbase + 0LL * C + c];
  const float h1 = conv_state[sbase + 1LL * C + c];
  const float h2 = conv_state[sbase + 2LL * C + c];
  const float x = __bfloat162float(fused[static_cast<int64_t>(b) * stride + c]);
  const float w0 = __bfloat162float(conv_w[static_cast<int64_t>(c) * 4 + 0]);
  const float w1 = __bfloat162float(conv_w[static_cast<int64_t>(c) * 4 + 1]);
  const float w2 = __bfloat162float(conv_w[static_cast<int64_t>(c) * 4 + 2]);
  const float w3 = __bfloat162float(conv_w[static_cast<int64_t>(c) * 4 + 3]);
  qkv_silu_f32[static_cast<int64_t>(b) * C + c] =
      q4_silu(fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3))));
  const int64_t dbase = static_cast<int64_t>(dst_slots[b]) * 3 * C;
  conv_state[dbase + 0LL * C + c] = h1;
  conv_state[dbase + 1LL * C + c] = h2;
  conv_state[dbase + 2LL * C + c] = x;
}

__global__ void k_q4_gdn_gates_strided(
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    const __nv_bfloat16* __restrict__ fused,
    int32_t stride,
    int32_t a_off,
    int32_t b_off,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ a_log,
    int32_t T,
    int32_t h_v) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= T * h_v) return;
  const int32_t t = idx / h_v;
  const int32_t hv = idx % h_v;
  const __nv_bfloat16* row = fused + static_cast<int64_t>(t) * stride;
  const float av = __bfloat162float(row[a_off + hv]) + __bfloat162float(dt_bias[hv]);
  const float al = -expf(__bfloat162float(a_log[hv]));
  g_out[idx] = q4_softplus(av) * al;
  beta_out[idx] = q4_sigmoid(__bfloat162float(row[b_off + hv]));
}

__global__ void k_q4_gdn_out_norm_sigmoid_strided_bf16(
    __nv_bfloat16* __restrict__ out_bf16,
    const float* __restrict__ ssm_out_f32,
    const __nv_bfloat16* __restrict__ fused,
    int32_t stride,
    int32_t z_off,
    const __nv_bfloat16* __restrict__ norm_w,
    int32_t T,
    int32_t h_v,
    float eps) {
  const int32_t t = blockIdx.y;
  const int32_t hv = blockIdx.x;
  if (t >= T || hv >= h_v) return;
  const int32_t lane = threadIdx.x;
  const int64_t off = (static_cast<int64_t>(t) * h_v + hv) * 128;
  const __nv_bfloat16* z_row = fused + static_cast<int64_t>(t) * stride + z_off + static_cast<int64_t>(hv) * 128;
  float v0 = ssm_out_f32[off + lane];
  float v1 = ssm_out_f32[off + lane + 32];
  float v2 = ssm_out_f32[off + lane + 64];
  float v3 = ssm_out_f32[off + lane + 96];
  float sq = q4_warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
  const float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
  out_bf16[off + lane] = __float2bfloat16(
      v0 * inv * __bfloat162float(norm_w[lane]) * q4_sigmoid(__bfloat162float(z_row[lane])));
  out_bf16[off + lane + 32] = __float2bfloat16(
      v1 * inv * __bfloat162float(norm_w[lane + 32]) * q4_sigmoid(__bfloat162float(z_row[lane + 32])));
  out_bf16[off + lane + 64] = __float2bfloat16(
      v2 * inv * __bfloat162float(norm_w[lane + 64]) * q4_sigmoid(__bfloat162float(z_row[lane + 64])));
  out_bf16[off + lane + 96] = __float2bfloat16(
      v3 * inv * __bfloat162float(norm_w[lane + 96]) * q4_sigmoid(__bfloat162float(z_row[lane + 96])));
}


} // extern "C"

template <int32_t M_TILE>
__global__ void k_q4_moe_prefix_and_tiles_mt(
    int32_t* __restrict__ offsets,
    int32_t* __restrict__ cursors,
    int32_t* __restrict__ tile_count,
    int32_t* __restrict__ tiles,
    const int32_t* __restrict__ counts,
    int32_t num_experts) {
  const int32_t tid = threadIdx.x;
  __shared__ int32_t s_cnt[256];
  __shared__ int32_t s_off[257];
  s_cnt[tid] = (tid < num_experts) ? counts[tid] : 0;
  __syncthreads();
  if (tid == 0) {
    int32_t acc = 0;
    int32_t nt = 0;
    for (int32_t e = 0; e < num_experts; ++e) {
      const int32_t c = s_cnt[e];
      s_off[e] = acc;
      for (int32_t st = 0; st < c; st += M_TILE) {
        const int32_t len = (c - st < M_TILE) ? (c - st) : M_TILE;
        tiles[nt * 3 + 0] = e;
        tiles[nt * 3 + 1] = acc + st;
        tiles[nt * 3 + 2] = len;
        ++nt;
      }
      acc += c;
    }
    s_off[num_experts] = acc;
    tile_count[0] = nt;
  }
  __syncthreads();
  if (tid <= num_experts) offsets[tid] = s_off[tid];
  if (tid < num_experts) cursors[tid] = s_off[tid];
}

__global__ void k_q4_nvfp4_moe_grouped_gate_up_silu_wmma64(
    __nv_bfloat16* __restrict__ inter_sorted,
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ s_gate,
    const float* __restrict__ s2_gate,
    const uint8_t* __restrict__ w_up,
    const uint8_t* __restrict__ s_up,
    const float* __restrict__ s2_up,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ sorted_tok,
    int32_t H,
    int32_t inter) {
  using namespace nvcuda;
  const int32_t tile_idx = blockIdx.y;
  if (tile_idx >= tile_count[0]) return;
  const int32_t n_base = blockIdx.x * 64;
  const int32_t tid = threadIdx.x; // 256 (8 warps: 4 M-tiles x 2 N-tiles of 16x32)
  const int32_t warp = tid >> 5;
  const int32_t wm = warp >> 1; // 0..3 -> M rows [wm*16 .. wm*16+15]
  const int32_t wn = warp & 1;  // 0..1 -> N cols [wn*32 .. wn*32+31]

  const int32_t e = tiles[tile_idx * 3 + 0];
  const int32_t start = tiles[tile_idx * 3 + 1];
  const int32_t len = tiles[tile_idx * 3 + 2];

  __shared__ union {
    struct {
      __nv_bfloat16 s_x[64][32];
      __nv_bfloat16 s_wg[64][32];
      __nv_bfloat16 s_wu[64][32];
    } k;
    struct {
      float s_cg[8][256];
      float s_cu[8][256];
    } epi;
  } smem;

  wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bg_frag, bu_frag;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> cg_frag[2], cu_frag[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    wmma::fill_fragment(cg_frag[j], 0.0f);
    wmma::fill_fragment(cu_frag[j], 0.0f);
  }

  const int32_t kh = H >> 1;
  const int32_t sg_stride = H >> 4;
  const int32_t n_local = tid >> 2; // 0..63
  const int32_t half_lane = tid & 3;
  // 256 threads load 64 rows x 32 elems (2 x 16-elem FP4 groups per row) => 128 threads needed
  // Use tid < 128 for weights, all 256 for X!
  const int32_t wn_idx = tid >> 1; // 0..63 when tid < 128
  const int32_t g16 = tid & 1;
  const int64_t row_idx = static_cast<int64_t>(e) * inter + (n_base + wn_idx);
  const uint2* wg_ptr = reinterpret_cast<const uint2*>(w_gate + row_idx * kh);
  const uint8_t* sg_ptr = s_gate + row_idx * sg_stride;
  const uint2* wu_ptr = reinterpret_cast<const uint2*>(w_up + row_idx * kh);
  const uint8_t* su_ptr = s_up + row_idx * sg_stride;
  (void)n_local; (void)half_lane;

  const int32_t xr = tid >> 2;        // 0..63
  const int32_t xc = (tid & 3) << 3;  // 0, 8, 16, 24
  const int32_t x_tok = (xr < len) ? sorted_tok[start + xr] : -1;

  for (int32_t k0 = 0; k0 < H; k0 += 32) {
    if (x_tok >= 0) {
      *reinterpret_cast<uint4*>(&smem.k.s_x[xr][xc]) =
          __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(x_tok) * H + k0 + xc));
    } else {
      *reinterpret_cast<uint4*>(&smem.k.s_x[xr][xc]) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 128) {
      const int32_t g_abs = (k0 >> 4) + g16;
      q4_dequant_fp4_16_to_bf16_smem(
          &smem.k.s_wg[wn_idx][g16 << 4], __ldg(wg_ptr + g_abs), q4_e4m3_to_f32(__ldg(sg_ptr + g_abs)));
      q4_dequant_fp4_16_to_bf16_smem(
          &smem.k.s_wu[wn_idx][g16 << 4], __ldg(wu_ptr + g_abs), q4_e4m3_to_f32(__ldg(su_ptr + g_abs)));
    }
    __syncthreads();

#pragma unroll
    for (int32_t kk = 0; kk < 32; kk += 16) {
      wmma::load_matrix_sync(a_frag, &smem.k.s_x[wm * 16][kk], 32);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        wmma::load_matrix_sync(bg_frag, &smem.k.s_wg[wn * 32 + j * 16][kk], 32);
        wmma::load_matrix_sync(bu_frag, &smem.k.s_wu[wn * 32 + j * 16][kk], 32);
        wmma::mma_sync(cg_frag[j], a_frag, bg_frag, cg_frag[j]);
        wmma::mma_sync(cu_frag[j], a_frag, bu_frag, cu_frag[j]);
      }
    }
    __syncthreads();
  }

  const float s2g = __ldg(s2_gate + e);
  const float s2u = __ldg(s2_up + e);
  const int32_t lane = tid & 31;
  const int32_t r_base = wm * 16;
  const int32_t r_cnt = (len > r_base) ? ((len - r_base < 16) ? (len - r_base) : 16) : 0;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    wmma::store_matrix_sync(smem.epi.s_cg[warp], cg_frag[j], 16, wmma::mem_row_major);
    wmma::store_matrix_sync(smem.epi.s_cu[warp], cu_frag[j], 16, wmma::mem_row_major);
    __syncwarp();
    const int32_t n_off = n_base + wn * 32 + j * 16;
    for (int32_t idx = lane; idx < r_cnt * 16; idx += 32) {
      const int32_t r = idx >> 4;
      const int32_t c = idx & 15;
      const float gv = smem.epi.s_cg[warp][idx] * s2g;
      const float uv = smem.epi.s_cu[warp][idx] * s2u;
      inter_sorted[static_cast<int64_t>(start + r_base + r) * inter + n_off + c] =
          __float2bfloat16(q4_silu(gv) * uv);
    }
    __syncwarp();
  }
}

__global__ void k_q4_nvfp4_moe_grouped_down_wmma64(
    __nv_bfloat16* __restrict__ down_sorted,
    const __nv_bfloat16* __restrict__ inter_sorted,
    const float* __restrict__ topk_w,
    const uint8_t* __restrict__ w_down,
    const uint8_t* __restrict__ s_down,
    const float* __restrict__ s2_down,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ sorted_slot,
    int32_t H,
    int32_t inter) {
  using namespace nvcuda;
  const int32_t tile_idx = blockIdx.y;
  if (tile_idx >= tile_count[0]) return;
  const int32_t n_base = blockIdx.x * 64;
  const int32_t tid = threadIdx.x; // 256 (8 warps: 4 M x 2 N)
  const int32_t warp = tid >> 5;
  const int32_t wm = warp >> 1;
  const int32_t wn = warp & 1;

  const int32_t e = tiles[tile_idx * 3 + 0];
  const int32_t start = tiles[tile_idx * 3 + 1];
  const int32_t len = tiles[tile_idx * 3 + 2];

  __shared__ union {
    struct {
      __nv_bfloat16 s_x[64][32];
      __nv_bfloat16 s_wd[64][32];
    } k;
    float s_cd[8][256];
  } smem;

  wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bd_frag;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> cd_frag[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) wmma::fill_fragment(cd_frag[j], 0.0f);

  const int32_t ki = inter >> 1;
  const int32_t si_stride = inter >> 4;
  const int32_t wn_idx = tid >> 1;
  const int32_t g16 = tid & 1;
  const int64_t row_idx = static_cast<int64_t>(e) * H + (n_base + wn_idx);
  const uint2* wd_ptr = reinterpret_cast<const uint2*>(w_down + row_idx * ki);
  const uint8_t* sd_ptr = s_down + row_idx * si_stride;

  const int32_t xr = tid >> 2;
  const int32_t xc = (tid & 3) << 3;
  for (int32_t k0 = 0; k0 < inter; k0 += 32) {
    if (xr < len) {
      *reinterpret_cast<uint4*>(&smem.k.s_x[xr][xc]) = __ldg(
          reinterpret_cast<const uint4*>(
              inter_sorted + static_cast<int64_t>(start + xr) * inter + k0 + xc));
    } else {
      *reinterpret_cast<uint4*>(&smem.k.s_x[xr][xc]) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 128) {
      const int32_t g_abs = (k0 >> 4) + g16;
      q4_dequant_fp4_16_to_bf16_smem(
          &smem.k.s_wd[wn_idx][g16 << 4], __ldg(wd_ptr + g_abs), q4_e4m3_to_f32(__ldg(sd_ptr + g_abs)));
    }
    __syncthreads();

#pragma unroll
    for (int32_t kk = 0; kk < 32; kk += 16) {
      wmma::load_matrix_sync(a_frag, &smem.k.s_x[wm * 16][kk], 32);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        wmma::load_matrix_sync(bd_frag, &smem.k.s_wd[wn * 32 + j * 16][kk], 32);
        wmma::mma_sync(cd_frag[j], a_frag, bd_frag, cd_frag[j]);
      }
    }
    __syncthreads();
  }

  const float s2d = __ldg(s2_down + e);
  const int32_t lane = tid & 31;
  const int32_t r_base = wm * 16;
  const int32_t r_cnt = (len > r_base) ? ((len - r_base < 16) ? (len - r_base) : 16) : 0;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    wmma::store_matrix_sync(smem.s_cd[warp], cd_frag[j], 16, wmma::mem_row_major);
    __syncwarp();
    const int32_t n_off = n_base + wn * 32 + j * 16;
    for (int32_t idx = lane; idx < r_cnt * 16; idx += 32) {
      const int32_t r = idx >> 4;
      const int32_t c = idx & 15;
      const float rw = s2d * __ldg(topk_w + sorted_slot[start + r_base + r]);
      down_sorted[static_cast<int64_t>(start + r_base + r) * H + n_off + c] =
          __float2bfloat16(smem.s_cd[warp][idx] * rw);
    }
    __syncwarp();
  }
}

// ---------------------------------------------------------------------------
// Register-only Small-M (2 <= M <= 8) Expert-Deduplicated NVFP4 MoE
// Reads each unique active expert's NVFP4 weights ONCE across all sharing
// tokens in a DFlash-2 verify / small-batch decode block (zero atomics,
// CUDA-graph safe, bit-exact FP32 reduction, reuses sort_meta + down_sorted).
// ---------------------------------------------------------------------------
__global__ void k_q4_moe_dedup_smallm_plan(
    int32_t* __restrict__ meta,
    const int32_t* __restrict__ topk_ids,
    int32_t M,
    int32_t top_k) {
  const int32_t total = M * top_k; // <= 64
  __shared__ int16_t e_map[256];
  __shared__ int32_t s_ids[64];
  for (int32_t i = threadIdx.x; i < 256; i += 32) {
    e_map[i] = -1;
  }
  if (threadIdx.x < total) {
    s_ids[threadIdx.x] = topk_ids[threadIdx.x];
  }
  if (threadIdx.x + 32 < total) {
    s_ids[threadIdx.x + 32] = topk_ids[threadIdx.x + 32];
  }
  __syncwarp();
  if (threadIdx.x == 0) {
    int32_t* u_count = meta;
    int32_t* u_expert = meta + 1;
    int32_t* u_cnt = meta + 65;
    int32_t* u_toks = meta + 129;
    int32_t* u_slots = meta + 641;
    int32_t uc = 0;
    for (int32_t s = 0; s < total; ++s) {
      const int32_t e = s_ids[s];
      const int32_t m = s / top_k;
      int32_t u = (e >= 0 && e < 256) ? static_cast<int32_t>(e_map[e]) : -1;
      if (u < 0) {
        u = uc++;
        if (e >= 0 && e < 256) e_map[e] = static_cast<int16_t>(u);
        u_expert[u] = e;
        u_cnt[u] = 1;
        u_toks[u * 8] = m;
        u_slots[u * 8] = s;
      } else {
        const int32_t c = u_cnt[u];
        if (c < 8) {
          u_toks[u * 8 + c] = m;
          u_slots[u * 8 + c] = s;
          u_cnt[u] = c + 1;
        }
      }
    }
    u_count[0] = uc;
  }
}

__global__ void __launch_bounds__(256) k_q4_nvfp4_moe_gate_up_silu_dedup(
    __nv_bfloat16* __restrict__ inter_out,  // [M * top_k, inter] BF16
    const __nv_bfloat16* __restrict__ x,    // [M, H] BF16
    const int32_t* __restrict__ meta,
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ s_gate,
    const float* __restrict__ s2_gate,
    const uint8_t* __restrict__ w_up,
    const uint8_t* __restrict__ s_up,
    const float* __restrict__ s2_up,
    int32_t H,
    int32_t inter) {
  const int32_t u = blockIdx.y;
  if (u >= __ldg(meta)) return;

  const int32_t tid = threadIdx.x; // 256 (8 warps)
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t n = blockIdx.x * 8 + warp;

  const int32_t e = __ldg(meta + 1 + u);
  const int32_t cnt = __ldg(meta + 65 + u);

  __shared__ __nv_bfloat16 sx[8 * 2048];
  __shared__ int32_t s_toks[8];
  __shared__ int32_t s_slots[8];
  if (tid < cnt) {
    s_toks[tid] = __ldg(meta + 129 + u * 8 + tid);
    s_slots[tid] = __ldg(meta + 641 + u * 8 + tid);
  }
  __syncthreads();

  const int32_t n_vec = H >> 3;
  uint4* sv = reinterpret_cast<uint4*>(sx);
  for (int32_t c = 0; c < cnt; ++c) {
    const uint4* xv = reinterpret_cast<const uint4*>(
        x + static_cast<int64_t>(s_toks[c]) * H);
    uint4* dst = sv + c * n_vec;
    for (int32_t vi = tid; vi < n_vec; vi += 256) {
      dst[vi] = __ldg(xv + vi);
    }
  }
  __syncthreads();
  if (n >= inter) return;

  const int32_t kh = H >> 1;
  const int32_t sg = H >> 4;
  const uint8_t* wg_row = w_gate + (static_cast<int64_t>(e) * inter + n) * kh;
  const uint8_t* sg_row = s_gate + (static_cast<int64_t>(e) * inter + n) * sg;
  const uint8_t* wu_row = w_up + (static_cast<int64_t>(e) * inter + n) * kh;
  const uint8_t* su_row = s_up + (static_cast<int64_t>(e) * inter + n) * sg;

  if (cnt == 1) {
    float ag = 0.0f, au = 0.0f;
    const uint4* sx0 = reinterpret_cast<const uint4*>(sx);
    for (int32_t g = lane; g < sg; g += 32) {
      const float g_sc = q4_e4m3_to_f32(__ldg(sg_row + g));
      const float u_sc = q4_e4m3_to_f32(__ldg(su_row + g));
      const uint2 vg = __ldg(reinterpret_cast<const uint2*>(wg_row) + g);
      const uint2 vu = __ldg(reinterpret_cast<const uint2*>(wu_row) + g);
      uint32_t gh0[4], gh1[4], uh0[4], uh1[4];
      q4_e2m1x8_to_f16x2(vg.x, gh0);
      q4_e2m1x8_to_f16x2(vg.y, gh1);
      q4_e2m1x8_to_f16x2(vu.x, uh0);
      q4_e2m1x8_to_f16x2(vu.y, uh1);
      const uint4 xv0 = sx0[g * 2];
      const uint4 xv1 = sx0[g * 2 + 1];
      const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
      const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
      float dg = 0.0f, du = 0.0f;
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        const float2 fx = __bfloat1622float2(xp0[j]);
        const float2 fg = __half22float2(*reinterpret_cast<const __half2*>(&gh0[j]));
        const float2 fu = __half22float2(*reinterpret_cast<const __half2*>(&uh0[j]));
        dg = fmaf(fg.x, fx.x, fmaf(fg.y, fx.y, dg));
        du = fmaf(fu.x, fx.x, fmaf(fu.y, fx.y, du));
      }
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        const float2 fx = __bfloat1622float2(xp1[j]);
        const float2 fg = __half22float2(*reinterpret_cast<const __half2*>(&gh1[j]));
        const float2 fu = __half22float2(*reinterpret_cast<const __half2*>(&uh1[j]));
        dg = fmaf(fg.x, fx.x, fmaf(fg.y, fx.y, dg));
        du = fmaf(fu.x, fx.x, fmaf(fu.y, fx.y, du));
      }
      ag = fmaf(dg, g_sc, ag);
      au = fmaf(du, u_sc, au);
    }
    ag = q4_warp_sum(ag);
    au = q4_warp_sum(au);
    if (lane == 0) {
      const float gv = ag * __ldg(s2_gate + e);
      const float uv = au * __ldg(s2_up + e);
      inter_out[static_cast<int64_t>(s_slots[0]) * inter + n] = __float2bfloat16(q4_silu(gv) * uv);
    }
    return;
  }

  float ag[8], au[8];
#pragma unroll
  for (int32_t c = 0; c < 8; ++c) {
    ag[c] = 0.0f;
    au[c] = 0.0f;
  }
  for (int32_t g = lane; g < sg; g += 32) {
    const float g_sc = q4_e4m3_to_f32(__ldg(sg_row + g));
    const float u_sc = q4_e4m3_to_f32(__ldg(su_row + g));
    const uint2 vg = __ldg(reinterpret_cast<const uint2*>(wg_row) + g);
    const uint2 vu = __ldg(reinterpret_cast<const uint2*>(wu_row) + g);
    uint32_t gh0[4], gh1[4], uh0[4], uh1[4];
    q4_e2m1x8_to_f16x2(vg.x, gh0);
    q4_e2m1x8_to_f16x2(vg.y, gh1);
    q4_e2m1x8_to_f16x2(vu.x, uh0);
    q4_e2m1x8_to_f16x2(vu.y, uh1);
#pragma unroll
    for (int32_t c = 0; c < 8; ++c) {
      if (c >= cnt) break;
      const uint4* sxc = reinterpret_cast<const uint4*>(sx) + c * n_vec;
      const uint4 xv0 = sxc[g * 2];
      const uint4 xv1 = sxc[g * 2 + 1];
      const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
      const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
      float dg = 0.0f, du = 0.0f;
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        const float2 fx = __bfloat1622float2(xp0[j]);
        const float2 fg = __half22float2(*reinterpret_cast<const __half2*>(&gh0[j]));
        const float2 fu = __half22float2(*reinterpret_cast<const __half2*>(&uh0[j]));
        dg = fmaf(fg.x, fx.x, fmaf(fg.y, fx.y, dg));
        du = fmaf(fu.x, fx.x, fmaf(fu.y, fx.y, du));
      }
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        const float2 fx = __bfloat1622float2(xp1[j]);
        const float2 fg = __half22float2(*reinterpret_cast<const __half2*>(&gh1[j]));
        const float2 fu = __half22float2(*reinterpret_cast<const __half2*>(&uh1[j]));
        dg = fmaf(fg.x, fx.x, fmaf(fg.y, fx.y, dg));
        du = fmaf(fu.x, fx.x, fmaf(fu.y, fx.y, du));
      }
      ag[c] = fmaf(dg, g_sc, ag[c]);
      au[c] = fmaf(du, u_sc, au[c]);
    }
  }
  const float s2g = __ldg(s2_gate + e);
  const float s2u = __ldg(s2_up + e);
#pragma unroll
  for (int32_t c = 0; c < 8; ++c) {
    if (c >= cnt) break;
    const float gv = q4_warp_sum(ag[c]) * s2g;
    const float uv = q4_warp_sum(au[c]) * s2u;
    if (lane == 0) {
      inter_out[static_cast<int64_t>(s_slots[c]) * inter + n] = __float2bfloat16(q4_silu(gv) * uv);
    }
  }
}

__global__ void __launch_bounds__(256) k_q4_nvfp4_moe_down_dedup(
    __nv_bfloat16* __restrict__ down_out,       // [M * top_k, H] BF16
    const __nv_bfloat16* __restrict__ inter_in, // [M * top_k, inter] BF16
    const int32_t* __restrict__ meta,
    const float* __restrict__ topk_w,
    const uint8_t* __restrict__ w_down,
    const uint8_t* __restrict__ s_down,
    const float* __restrict__ s2_down,
    int32_t H,
    int32_t inter) {
  const int32_t u = blockIdx.y;
  if (u >= __ldg(meta)) return;

  const int32_t tid = threadIdx.x; // 256 (8 warps)
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t n = blockIdx.x * 8 + warp;

  const int32_t e = __ldg(meta + 1 + u);
  const int32_t cnt = __ldg(meta + 65 + u);
  const float s2d = __ldg(s2_down + e);

  __shared__ __nv_bfloat16 s_inter[8 * 512];
  __shared__ int32_t s_slots[8];
  __shared__ float s_rw[8];
  if (tid < cnt) {
    const int32_t slot = __ldg(meta + 641 + u * 8 + tid);
    s_slots[tid] = slot;
    s_rw[tid] = __ldg(topk_w + slot) * s2d;
  }
  __syncthreads();

  const int32_t n_vec = inter >> 3;
  uint4* sv = reinterpret_cast<uint4*>(s_inter);
  const int32_t total_vec = cnt * n_vec;
  for (int32_t vi = tid; vi < total_vec; vi += 256) {
    const int32_t c = vi / n_vec;
    const int32_t k_v = vi - c * n_vec;
    const uint4* src = reinterpret_cast<const uint4*>(
        inter_in + static_cast<int64_t>(s_slots[c]) * inter);
    sv[vi] = __ldg(src + k_v);
  }
  __syncthreads();
  if (n >= H) return;

  const int32_t ki = inter >> 1;
  const int32_t si = inter >> 4;
  const uint8_t* wd_row = w_down + (static_cast<int64_t>(e) * H + n) * ki;
  const uint8_t* sd_row = s_down + (static_cast<int64_t>(e) * H + n) * si;

  if (cnt == 1) {
    float acc = 0.0f;
    const uint4* si0 = reinterpret_cast<const uint4*>(s_inter);
    for (int32_t g = lane; g < si; g += 32) {
      const float sc = q4_e4m3_to_f32(__ldg(sd_row + g));
      const uint2 vd = __ldg(reinterpret_cast<const uint2*>(wd_row) + g);
      uint32_t dh0[4], dh1[4];
      q4_e2m1x8_to_f16x2(vd.x, dh0);
      q4_e2m1x8_to_f16x2(vd.y, dh1);
      const uint4 xv0 = si0[g * 2];
      const uint4 xv1 = si0[g * 2 + 1];
      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
      float d = 0.0f;
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        const float2 fx = __bfloat1622float2(p0[j]);
        const float2 fd = __half22float2(*reinterpret_cast<const __half2*>(&dh0[j]));
        d = fmaf(fd.x, fx.x, fmaf(fd.y, fx.y, d));
      }
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        const float2 fx = __bfloat1622float2(p1[j]);
        const float2 fd = __half22float2(*reinterpret_cast<const __half2*>(&dh1[j]));
        d = fmaf(fd.x, fx.x, fmaf(fd.y, fx.y, d));
      }
      acc = fmaf(d, sc, acc);
    }
    const float sum = q4_warp_sum(acc) * s_rw[0];
    if (lane == 0) {
      down_out[static_cast<int64_t>(s_slots[0]) * H + n] = __float2bfloat16(sum);
    }
    return;
  }

  float acc[8];
#pragma unroll
  for (int32_t c = 0; c < 8; ++c) acc[c] = 0.0f;
  for (int32_t g = lane; g < si; g += 32) {
    const float sc = q4_e4m3_to_f32(__ldg(sd_row + g));
    const uint2 vd = __ldg(reinterpret_cast<const uint2*>(wd_row) + g);
    uint32_t dh0[4], dh1[4];
    q4_e2m1x8_to_f16x2(vd.x, dh0);
    q4_e2m1x8_to_f16x2(vd.y, dh1);
#pragma unroll
    for (int32_t c = 0; c < 8; ++c) {
      if (c >= cnt) break;
      const uint4* sic = reinterpret_cast<const uint4*>(s_inter) + c * n_vec;
      const uint4 xv0 = sic[g * 2];
      const uint4 xv1 = sic[g * 2 + 1];
      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
      float d = 0.0f;
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        const float2 fx = __bfloat1622float2(p0[j]);
        const float2 fd = __half22float2(*reinterpret_cast<const __half2*>(&dh0[j]));
        d = fmaf(fd.x, fx.x, fmaf(fd.y, fx.y, d));
      }
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        const float2 fx = __bfloat1622float2(p1[j]);
        const float2 fd = __half22float2(*reinterpret_cast<const __half2*>(&dh1[j]));
        d = fmaf(fd.x, fx.x, fmaf(fd.y, fx.y, d));
      }
      acc[c] = fmaf(d, sc, acc[c]);
    }
  }
#pragma unroll
  for (int32_t c = 0; c < 8; ++c) {
    if (c >= cnt) break;
    const float sum = q4_warp_sum(acc[c]) * s_rw[c];
    if (lane == 0) {
      down_out[static_cast<int64_t>(s_slots[c]) * H + n] = __float2bfloat16(sum);
    }
  }
}

__global__ void __launch_bounds__(256) k_q4_moe_sum_topk_bf16(
    __nv_bfloat16* __restrict__ out,            // [M, H] BF16
    const __nv_bfloat16* __restrict__ down_in,  // [M * top_k, H] BF16
    int32_t M,
    int32_t top_k,
    int32_t H) {
  const int32_t m = blockIdx.y;
  const int32_t vec = blockIdx.x * 256 + threadIdx.x;
  const int32_t h_vec = H >> 3;
  if (m >= M || vec >= h_vec) return;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  const int32_t base_slot = m * top_k;
  for (int32_t k = 0; k < top_k; ++k) {
    const uint4 v = __ldg(
        reinterpret_cast<const uint4*>(down_in + static_cast<int64_t>(base_slot + k) * H) + vec);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
    const float2 f0 = __bfloat1622float2(p[0]);
    const float2 f1 = __bfloat1622float2(p[1]);
    const float2 f2 = __bfloat1622float2(p[2]);
    const float2 f3 = __bfloat1622float2(p[3]);
    a0 += f0.x; a1 += f0.y; a2 += f1.x; a3 += f1.y;
    a4 += f2.x; a5 += f2.y; a6 += f3.x; a7 += f3.y;
  }
  uint4 out_v;
  __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
  op[0] = __floats2bfloat162_rn(a0, a1);
  op[1] = __floats2bfloat162_rn(a2, a3);
  op[2] = __floats2bfloat162_rn(a4, a5);
  op[3] = __floats2bfloat162_rn(a6, a7);
  reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * H)[vec] = out_v;
}

extern "C" {

Q4_API int32_t aiko_q4_nvfp4_moe_grouped_bf16(
    void* out, void* inter_sorted, void* down_sorted, void* sort_meta,
    const void* x, const void* topk_ids, const void* topk_w,
    const void* w_gate, const void* s_gate, const void* s2_gate,
    const void* w_up, const void* s_up, const void* s2_up,
    const void* w_down, const void* s_down, const void* s2_down,
    int32_t M, int32_t num_experts, int32_t top_k, int32_t H, int32_t inter, uint64_t stream) {
  if (M <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  const int32_t total = M * top_k;
  if (M >= 2 && M <= 8 && top_k <= 8 && num_experts <= 256 &&
      H <= 2048 && (H & 7) == 0 && inter <= 512 && (inter & 7) == 0) {
    int32_t* meta = static_cast<int32_t*>(sort_meta);
    k_q4_moe_dedup_smallm_plan<<<1, 32, 0, st>>>(
        meta, static_cast<const int32_t*>(topk_ids), M, top_k);
    dim3 g_gu((inter + 7) / 8, total);
    k_q4_nvfp4_moe_gate_up_silu_dedup<<<g_gu, 256, 0, st>>>(
        static_cast<__nv_bfloat16*>(inter_sorted),
        static_cast<const __nv_bfloat16*>(x),
        meta,
        static_cast<const uint8_t*>(w_gate), static_cast<const uint8_t*>(s_gate),
        static_cast<const float*>(s2_gate),
        static_cast<const uint8_t*>(w_up), static_cast<const uint8_t*>(s_up),
        static_cast<const float*>(s2_up),
        H, inter);
    dim3 g_dn((H + 7) / 8, total);
    k_q4_nvfp4_moe_down_dedup<<<g_dn, 256, 0, st>>>(
        static_cast<__nv_bfloat16*>(down_sorted),
        static_cast<const __nv_bfloat16*>(inter_sorted),
        meta,
        static_cast<const float*>(topk_w),
        static_cast<const uint8_t*>(w_down), static_cast<const uint8_t*>(s_down),
        static_cast<const float*>(s2_down),
        H, inter);
    dim3 g_sum(((H >> 3) + 255) / 256, M);
    k_q4_moe_sum_topk_bf16<<<g_sum, 256, 0, st>>>(
        static_cast<__nv_bfloat16*>(out),
        static_cast<const __nv_bfloat16*>(down_sorted),
        M, top_k, H);
    return q4_check(cudaGetLastError());
  }
  const bool use_64 = (M >= 256);
  const int32_t m_tile = use_64 ? 64 : 16;
  const int32_t max_tiles = (total + m_tile - 1) / m_tile + num_experts;
  int32_t* counts = static_cast<int32_t*>(sort_meta);
  int32_t* offsets = counts + 256;
  int32_t* cursors = offsets + 257;
  int32_t* tile_count = cursors + 256;
  int32_t* tiles = tile_count + 1;
  int32_t* sorted_slot = tiles + max_tiles * 3;
  int32_t* sorted_tok = sorted_slot + total;
  int32_t* inv_pos = sorted_tok + total;

  cudaMemsetAsync(counts, 0, 256 * sizeof(int32_t), st);
  k_q4_moe_count<<<(total + 255) / 256, 256, 0, st>>>(
      counts, static_cast<const int32_t*>(topk_ids), total);
  if (use_64) {
    k_q4_moe_prefix_and_tiles_mt<64><<<1, 256, 0, st>>>(
        offsets, cursors, tile_count, tiles, counts, num_experts);
    k_q4_moe_scatter<<<(total + 255) / 256, 256, 0, st>>>(
        sorted_slot, sorted_tok, inv_pos, cursors, static_cast<const int32_t*>(topk_ids), total, top_k);
    dim3 gg(inter / 64, max_tiles);
    k_q4_nvfp4_moe_grouped_gate_up_silu_wmma64<<<gg, 256, 0, st>>>(
        static_cast<__nv_bfloat16*>(inter_sorted), static_cast<const __nv_bfloat16*>(x),
        static_cast<const uint8_t*>(w_gate), static_cast<const uint8_t*>(s_gate), static_cast<const float*>(s2_gate),
        static_cast<const uint8_t*>(w_up), static_cast<const uint8_t*>(s_up), static_cast<const float*>(s2_up),
        tile_count, tiles, sorted_tok, H, inter);
    dim3 gd(H / 64, max_tiles);
    k_q4_nvfp4_moe_grouped_down_wmma64<<<gd, 256, 0, st>>>(
        static_cast<__nv_bfloat16*>(down_sorted), static_cast<const __nv_bfloat16*>(inter_sorted),
        static_cast<const float*>(topk_w),
        static_cast<const uint8_t*>(w_down), static_cast<const uint8_t*>(s_down), static_cast<const float*>(s2_down),
        tile_count, tiles, sorted_slot, H, inter);
  } else {
    k_q4_moe_prefix_and_tiles<<<1, 256, 0, st>>>(
        offsets, cursors, tile_count, tiles, counts, num_experts);
    k_q4_moe_scatter<<<(total + 255) / 256, 256, 0, st>>>(
        sorted_slot, sorted_tok, inv_pos, cursors, static_cast<const int32_t*>(topk_ids), total, top_k);
    dim3 gg(inter / 64, max_tiles);
    k_q4_nvfp4_moe_grouped_gate_up_silu_wmma<<<gg, 128, 0, st>>>(
        static_cast<__nv_bfloat16*>(inter_sorted), static_cast<const __nv_bfloat16*>(x),
        static_cast<const uint8_t*>(w_gate), static_cast<const uint8_t*>(s_gate), static_cast<const float*>(s2_gate),
        static_cast<const uint8_t*>(w_up), static_cast<const uint8_t*>(s_up), static_cast<const float*>(s2_up),
        tile_count, tiles, sorted_tok, H, inter);
    dim3 gd(H / 64, max_tiles);
    k_q4_nvfp4_moe_grouped_down_wmma<<<gd, 128, 0, st>>>(
        static_cast<__nv_bfloat16*>(down_sorted), static_cast<const __nv_bfloat16*>(inter_sorted),
        static_cast<const float*>(topk_w),
        static_cast<const uint8_t*>(w_down), static_cast<const uint8_t*>(s_down), static_cast<const float*>(s2_down),
        tile_count, tiles, sorted_slot, H, inter);
  }

  dim3 gu(((H >> 3) + 255) / 256, M);
  k_q4_moe_unpermute_accum_bf16<<<gu, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(out), static_cast<const __nv_bfloat16*>(down_sorted),
      inv_pos, M, top_k, H);
  return q4_check(cudaGetLastError());
}

Q4_API int32_t aiko_q4_moe_prep_fused_bf16(
    void* topk_ids, void* topk_w, void* sh_gu, void* sh_gate_logit,
    const void* fused, int32_t M, int32_t n_exp, int32_t inter, int32_t top_k,
    int32_t stride, uint64_t stream) {
  if (M <= 0) return 0;
  k_q4_moe_prep_fused_bf16<<<M, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<int32_t*>(topk_ids), static_cast<float*>(topk_w),
      static_cast<__nv_bfloat16*>(sh_gu), static_cast<__nv_bfloat16*>(sh_gate_logit),
      static_cast<const __nv_bfloat16*>(fused), M, n_exp, inter, top_k, stride);
  return q4_check(cudaGetLastError());
}

Q4_API int32_t aiko_q4_add_shared_mhc_inject_bf16(
    void* r_out, const void* r_in, const void* routed, const void* shared,
    const void* gate_logit, const void* inject,
    int32_t rows, int32_t n_embd, int32_t hc, uint64_t stream) {
  if (rows <= 0) return 0;
  const int32_t bx = ((n_embd & 7) == 0) ? (((n_embd >> 3) + 255) / 256) : ((n_embd + 255) / 256);
  dim3 g(bx, rows);
  k_q4_add_shared_mhc_inject_bf16<<<g, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(r_out), static_cast<const __nv_bfloat16*>(r_in),
      static_cast<const __nv_bfloat16*>(routed), static_cast<const __nv_bfloat16*>(shared),
      static_cast<const __nv_bfloat16*>(gate_logit), static_cast<const __nv_bfloat16*>(inject),
      rows, n_embd, hc, 1.0f / static_cast<float>(hc));
  return q4_check(cudaGetLastError());
}

// Fused GDN preprocess (conv1d+SiLU + 0-ULP L2 norm on Q/K + softplus/sigmoid gates).
// Launches 128 threads/CTA (1 head of 128 dims per CTA for blockIdx.x < 2*h_k + h_v,
// and gates on blockIdx.x == 2*h_k + h_v). Eliminates 60-90 launches/pass and 4.25-8.5 GB HBM!
__global__ void __launch_bounds__(128) k_q4_gdn_prep_batch_strided(
    float* __restrict__ qkv_silu_f32,
    float* __restrict__ conv_state,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    const __nv_bfloat16* __restrict__ fused,
    int32_t stride,
    int32_t a_off,
    int32_t b_off,
    const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ a_log,
    const int32_t* __restrict__ prev_slots,
    const int32_t* __restrict__ dst_slots,
    int32_t B,
    int32_t C,
    int32_t n_qk_heads,
    int32_t h_v,
    float eps) {
  const int32_t b = blockIdx.y;
  if (b >= B) return;
  const int32_t tid = threadIdx.x;
  const int32_t n_heads = n_qk_heads + h_v;
  if (blockIdx.x == static_cast<uint32_t>(n_heads)) {
    const __nv_bfloat16* row = fused + static_cast<int64_t>(b) * stride;
    for (int32_t hv = tid; hv < h_v; hv += 128) {
      const float av = __bfloat162float(__ldg(row + a_off + hv)) + __bfloat162float(__ldg(dt_bias + hv));
      const float al = -expf(__bfloat162float(__ldg(a_log + hv)));
      const int32_t idx = b * h_v + hv;
      g_out[idx] = q4_softplus(av) * al;
      beta_out[idx] = q4_sigmoid(__bfloat162float(__ldg(row + b_off + hv)));
    }
    return;
  }
  const int32_t hd = blockIdx.x;
  const int32_t c = hd * 128 + tid;
  if (c >= C) return;
  const int64_t sbase = static_cast<int64_t>(prev_slots[b]) * 3 * C;
  const float h0 = conv_state[sbase + 0LL * C + c];
  const float h1 = conv_state[sbase + 1LL * C + c];
  const float h2 = conv_state[sbase + 2LL * C + c];
  const float x = __bfloat162float(__ldg(fused + static_cast<int64_t>(b) * stride + c));
  const float w0 = __bfloat162float(__ldg(conv_w + static_cast<int64_t>(c) * 4 + 0));
  const float w1 = __bfloat162float(__ldg(conv_w + static_cast<int64_t>(c) * 4 + 1));
  const float w2 = __bfloat162float(__ldg(conv_w + static_cast<int64_t>(c) * 4 + 2));
  const float w3 = __bfloat162float(__ldg(conv_w + static_cast<int64_t>(c) * 4 + 3));
  float v = q4_silu(fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3))));
  const int64_t dbase = static_cast<int64_t>(dst_slots[b]) * 3 * C;
  conv_state[dbase + 0LL * C + c] = h1;
  conv_state[dbase + 1LL * C + c] = h2;
  conv_state[dbase + 2LL * C + c] = x;
  if (hd < n_qk_heads) {
    __shared__ float s_sq[4][32];
    __shared__ float s_inv;
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    s_sq[warp][lane] = v * v;
    __syncthreads();
    if (warp == 0) {
      const float sq = q4_warp_sum(((s_sq[0][lane] + s_sq[1][lane]) + s_sq[2][lane]) + s_sq[3][lane]);
      if (lane == 0) s_inv = rsqrtf(sq + eps);
    }
    __syncthreads();
    v *= s_inv;
  }
  qkv_silu_f32[static_cast<int64_t>(b) * C + c] = v;
}

__global__ void __launch_bounds__(128) k_q4_gdn_prep_seq_strided(
    float* __restrict__ qkv_silu_f32,
    float* __restrict__ conv_state,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    const __nv_bfloat16* __restrict__ fused,
    int32_t stride,
    int32_t a_off,
    int32_t b_off,
    const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ a_log,
    const int32_t* __restrict__ prev_slot_ptr,
    const int32_t* __restrict__ dst_slots,
    int32_t T,
    int32_t C,
    int32_t n_qk_heads,
    int32_t h_v,
    int32_t has_init,
    int32_t slot_per_tok,
    float eps) {
  const int32_t tid = threadIdx.x;
  const int32_t n_heads = n_qk_heads + h_v;
  if (blockIdx.x == static_cast<uint32_t>(n_heads)) {
    const int32_t total = T * h_v;
    for (int32_t idx = tid; idx < total; idx += 128) {
      const int32_t t = idx / h_v;
      const int32_t hv = idx - t * h_v;
      const __nv_bfloat16* row = fused + static_cast<int64_t>(t) * stride;
      const float av = __bfloat162float(__ldg(row + a_off + hv)) + __bfloat162float(__ldg(dt_bias + hv));
      const float al = -expf(__bfloat162float(__ldg(a_log + hv)));
      g_out[idx] = q4_softplus(av) * al;
      beta_out[idx] = q4_sigmoid(__bfloat162float(__ldg(row + b_off + hv)));
    }
    return;
  }
  const int32_t hd = blockIdx.x;
  const int32_t c = hd * 128 + tid;
  if (c >= C) return;
  const int32_t prev_slot = prev_slot_ptr[0];
  float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
  if (has_init && prev_slot >= 0) {
    const int64_t sbase = static_cast<int64_t>(prev_slot) * 3 * C;
    h0 = conv_state[sbase + 0LL * C + c];
    h1 = conv_state[sbase + 1LL * C + c];
    h2 = conv_state[sbase + 2LL * C + c];
  }
  const float w0 = __bfloat162float(__ldg(conv_w + static_cast<int64_t>(c) * 4 + 0));
  const float w1 = __bfloat162float(__ldg(conv_w + static_cast<int64_t>(c) * 4 + 1));
  const float w2 = __bfloat162float(__ldg(conv_w + static_cast<int64_t>(c) * 4 + 2));
  const float w3 = __bfloat162float(__ldg(conv_w + static_cast<int64_t>(c) * 4 + 3));
  __shared__ float s_sq[4][32];
  __shared__ float s_inv;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  for (int32_t t = 0; t < T; ++t) {
    const float x = __bfloat162float(__ldg(fused + static_cast<int64_t>(t) * stride + c));
    float v = q4_silu(fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3))));
    h0 = h1; h1 = h2; h2 = x;
    if (slot_per_tok) {
      const int64_t dbase = static_cast<int64_t>(dst_slots[t]) * 3 * C;
      conv_state[dbase + 0LL * C + c] = h0;
      conv_state[dbase + 1LL * C + c] = h1;
      conv_state[dbase + 2LL * C + c] = h2;
    }
    if (hd < n_qk_heads) {
      s_sq[warp][lane] = v * v;
      __syncthreads();
      if (warp == 0) {
        const float sq = q4_warp_sum(((s_sq[0][lane] + s_sq[1][lane]) + s_sq[2][lane]) + s_sq[3][lane]);
        if (lane == 0) s_inv = rsqrtf(sq + eps);
      }
      __syncthreads();
      v *= s_inv;
      if (t + 1 < T) __syncthreads();
    }
    qkv_silu_f32[static_cast<int64_t>(t) * C + c] = v;
  }
  if (!slot_per_tok) {
    const int64_t dbase = static_cast<int64_t>(dst_slots[0]) * 3 * C;
    conv_state[dbase + 0LL * C + c] = h0;
    conv_state[dbase + 1LL * C + c] = h1;
    conv_state[dbase + 2LL * C + c] = h2;
  }
}

__global__ void __launch_bounds__(128) k_q4_gdn_prep_prefill_strided(
    float* __restrict__ qkv_silu_f32,
    float* __restrict__ conv_state,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    const __nv_bfloat16* __restrict__ fused,
    int32_t stride,
    int32_t a_off,
    int32_t b_off,
    const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ a_log,
    const int32_t* __restrict__ prev_slot_ptr,
    const int32_t* __restrict__ dst_slots,
    int32_t T,
    int32_t C,
    int32_t n_qk_heads,
    int32_t h_v,
    int32_t has_init,
    int32_t save_conv_inline,
    float eps) {
  const int32_t t0 = blockIdx.y * 8;
  if (t0 >= T) return;
  const int32_t count = (t0 + 8 <= T) ? 8 : (T - t0);
  const int32_t tid = threadIdx.x;
  const int32_t n_heads = n_qk_heads + h_v;
  if (blockIdx.x == static_cast<uint32_t>(n_heads)) {
    const int32_t total = count * h_v;
    for (int32_t idx = tid; idx < total; idx += 128) {
      const int32_t r = idx / h_v;
      const int32_t hv = idx - r * h_v;
      const int32_t t = t0 + r;
      const __nv_bfloat16* row = fused + static_cast<int64_t>(t) * stride;
      const float av = __bfloat162float(__ldg(row + a_off + hv)) + __bfloat162float(__ldg(dt_bias + hv));
      const float al = -expf(__bfloat162float(__ldg(a_log + hv)));
      const int32_t gidx = t * h_v + hv;
      g_out[gidx] = q4_softplus(av) * al;
      beta_out[gidx] = q4_sigmoid(__bfloat162float(__ldg(row + b_off + hv)));
    }
    return;
  }
  const int32_t hd = blockIdx.x;
  const int32_t c = hd * 128 + tid;
  if (c >= C) return;
  const int32_t prev_slot = prev_slot_ptr[0];
  const bool use_prev = (has_init && prev_slot >= 0);
  const int64_t sbase = use_prev ? (static_cast<int64_t>(prev_slot) * 3 * C) : 0;
  auto get_x = [&](int32_t idx) -> float {
    if (idx >= 0) {
      return __bfloat162float(__ldg(fused + static_cast<int64_t>(idx) * stride + c));
    }
    return use_prev ? __ldg(conv_state + sbase + static_cast<int64_t>(idx + 3) * C + c) : 0.0f;
  };
  float h0 = get_x(t0 - 3);
  float h1 = get_x(t0 - 2);
  float h2 = get_x(t0 - 1);
  const float w0 = __bfloat162float(__ldg(conv_w + static_cast<int64_t>(c) * 4 + 0));
  const float w1 = __bfloat162float(__ldg(conv_w + static_cast<int64_t>(c) * 4 + 1));
  const float w2 = __bfloat162float(__ldg(conv_w + static_cast<int64_t>(c) * 4 + 2));
  const float w3 = __bfloat162float(__ldg(conv_w + static_cast<int64_t>(c) * 4 + 3));
  float vals[8];
  for (int32_t r = 0; r < count; ++r) {
    const float x = __bfloat162float(__ldg(fused + static_cast<int64_t>(t0 + r) * stride + c));
    vals[r] = q4_silu(fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3))));
    h0 = h1; h1 = h2; h2 = x;
  }
  if (save_conv_inline && (t0 + count == T)) {
    const int64_t dbase = static_cast<int64_t>(dst_slots[0]) * 3 * C;
    conv_state[dbase + 0LL * C + c] = h0;
    conv_state[dbase + 1LL * C + c] = h1;
    conv_state[dbase + 2LL * C + c] = h2;
  }
  if (hd < n_qk_heads) {
    __shared__ float s_sq[8][4][32];
    __shared__ float s_inv[8];
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    for (int32_t r = 0; r < count; ++r) {
      s_sq[r][warp][lane] = vals[r] * vals[r];
    }
    __syncthreads();
    for (int32_t r = warp; r < count; r += 4) {
      const float sq = q4_warp_sum(((s_sq[r][0][lane] + s_sq[r][1][lane]) + s_sq[r][2][lane]) + s_sq[r][3][lane]);
      if (lane == 0) s_inv[r] = rsqrtf(sq + eps);
    }
    __syncthreads();
    for (int32_t r = 0; r < count; ++r) {
      qkv_silu_f32[static_cast<int64_t>(t0 + r) * C + c] = vals[r] * s_inv[r];
    }
  } else {
    for (int32_t r = 0; r < count; ++r) {
      qkv_silu_f32[static_cast<int64_t>(t0 + r) * C + c] = vals[r];
    }
  }
}

Q4_API int32_t aiko_q4_gdn_forward_devslot_strided_snap(
    void* out_bf16, void* conv_state, void* ssm_state,
    void* qkv_silu_f32, void* g_tmp, void* beta_tmp, void* ssm_out_f32,
    const void* fused_bf16, const void* conv_w, const void* dt_bias, const void* a_log,
    const void* norm_w, const void* prev_slots_dev, const void* dst_slots_dev,
    int32_t B, int32_t T, int32_t h_k, int32_t h_v,
    int32_t has_init, int32_t slot_per_tok, int32_t repeat_interleave,
    float eps, int32_t snap_tok_idx, int32_t snap_slot, uint64_t stream) {
  if (B <= 0 || T <= 0) return 0;
  const int32_t n_qk = 2 * h_k;
  const int32_t n_heads = n_qk + h_v;
  const int32_t C = n_heads * 128;
  const int32_t z_dim = h_v * 128;
  const int32_t stride = C + z_dim + 2 * h_v;
  const int32_t a_off = C + z_dim;
  const int32_t b_off = a_off + h_v;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  const auto* fb = static_cast<const __nv_bfloat16*>(fused_bf16);
  if (B > 1) {
    k_q4_gdn_prep_batch_strided<<<dim3(n_heads + 1, B), 128, 0, st>>>(
        static_cast<float*>(qkv_silu_f32), static_cast<float*>(conv_state),
        static_cast<float*>(g_tmp), static_cast<float*>(beta_tmp),
        fb, stride, a_off, b_off,
        static_cast<const __nv_bfloat16*>(conv_w),
        static_cast<const __nv_bfloat16*>(dt_bias), static_cast<const __nv_bfloat16*>(a_log),
        static_cast<const int32_t*>(prev_slots_dev), static_cast<const int32_t*>(dst_slots_dev),
        B, C, n_qk, h_v, eps);
    k_q4_gdn_ssm_batch<<<dim3(h_v, 128, B), 32, 0, st>>>(
        static_cast<float*>(ssm_out_f32), static_cast<float*>(ssm_state),
        static_cast<const float*>(qkv_silu_f32),
        static_cast<const float*>(g_tmp), static_cast<const float*>(beta_tmp),
        static_cast<const int32_t*>(prev_slots_dev), static_cast<const int32_t*>(dst_slots_dev),
        B, C, h_k, h_v, repeat_interleave, 1.0f / sqrtf(128.0f));
    k_q4_gdn_out_norm_sigmoid_strided_bf16<<<dim3(h_v, B), 32, 0, st>>>(
        static_cast<__nv_bfloat16*>(out_bf16), static_cast<const float*>(ssm_out_f32),
        fb, stride, C, static_cast<const __nv_bfloat16*>(norm_w), B, h_v, eps);
    return q4_check(cudaGetLastError());
  }
  const bool want_snap = (snap_tok_idx > 0 && snap_tok_idx <= T && snap_slot >= 0);
  if (T >= 64 && !slot_per_tok) {
    const int32_t save_inline = (has_init == 0 && !want_snap) ? 1 : 0;
    k_q4_gdn_prep_prefill_strided<<<dim3(n_heads + 1, (T + 7) / 8), 128, 0, st>>>(
        static_cast<float*>(qkv_silu_f32), static_cast<float*>(conv_state),
        static_cast<float*>(g_tmp), static_cast<float*>(beta_tmp),
        fb, stride, a_off, b_off,
        static_cast<const __nv_bfloat16*>(conv_w),
        static_cast<const __nv_bfloat16*>(dt_bias), static_cast<const __nv_bfloat16*>(a_log),
        static_cast<const int32_t*>(prev_slots_dev), static_cast<const int32_t*>(dst_slots_dev),
        T, C, n_qk, h_v, has_init, save_inline, eps);
    if (!save_inline) {
      k_q4_gdn_conv_state_save_strided<<<(C + 255) / 256, 256, 0, st>>>(
          static_cast<float*>(conv_state), fb, stride,
          static_cast<const int32_t*>(prev_slots_dev), static_cast<const int32_t*>(dst_slots_dev),
          T, C, has_init, snap_tok_idx, snap_slot);
    }
    static int s_gdn_rows = []() {
      const char* e = getenv("AIKO_Q4_GDN_ROWS");
      if (e && atoi(e) == 16) return 16;
      return 8;
    }();
    if (s_gdn_rows == 8) {
      k_q4_gdn_ssm_seq_smem<8><<<dim3(h_v, 128 / 8), 8 * Q4_GDN_LANES, 0, st>>>(
          static_cast<float*>(ssm_out_f32), static_cast<float*>(ssm_state),
          static_cast<const float*>(qkv_silu_f32),
          static_cast<const float*>(g_tmp), static_cast<const float*>(beta_tmp),
          static_cast<const int32_t*>(prev_slots_dev), 0, static_cast<const int32_t*>(dst_slots_dev),
          T, C, h_k, h_v, has_init, repeat_interleave, 1.0f / sqrtf(128.0f),
          snap_tok_idx, snap_slot);
    } else {
      k_q4_gdn_ssm_seq_smem<16><<<dim3(h_v, 128 / 16), 16 * Q4_GDN_LANES, 0, st>>>(
          static_cast<float*>(ssm_out_f32), static_cast<float*>(ssm_state),
          static_cast<const float*>(qkv_silu_f32),
          static_cast<const float*>(g_tmp), static_cast<const float*>(beta_tmp),
          static_cast<const int32_t*>(prev_slots_dev), 0, static_cast<const int32_t*>(dst_slots_dev),
          T, C, h_k, h_v, has_init, repeat_interleave, 1.0f / sqrtf(128.0f),
          snap_tok_idx, snap_slot);
    }
  } else {
    k_q4_gdn_prep_seq_strided<<<dim3(n_heads + 1, 1), 128, 0, st>>>(
        static_cast<float*>(qkv_silu_f32), static_cast<float*>(conv_state),
        static_cast<float*>(g_tmp), static_cast<float*>(beta_tmp),
        fb, stride, a_off, b_off,
        static_cast<const __nv_bfloat16*>(conv_w),
        static_cast<const __nv_bfloat16*>(dt_bias), static_cast<const __nv_bfloat16*>(a_log),
        static_cast<const int32_t*>(prev_slots_dev), static_cast<const int32_t*>(dst_slots_dev),
        T, C, n_qk, h_v, has_init, slot_per_tok, eps);
    if (want_snap && !slot_per_tok) {
      k_q4_gdn_conv_state_save_strided<<<(C + 255) / 256, 256, 0, st>>>(
          static_cast<float*>(conv_state), fb, stride,
          static_cast<const int32_t*>(prev_slots_dev), static_cast<const int32_t*>(dst_slots_dev),
          T, C, has_init, snap_tok_idx, snap_slot);
    }
    if (want_snap && !slot_per_tok) {
      k_q4_gdn_ssm_seq_smem<8><<<dim3(h_v, 128 / 8), 8 * Q4_GDN_LANES, 0, st>>>(
          static_cast<float*>(ssm_out_f32), static_cast<float*>(ssm_state),
          static_cast<const float*>(qkv_silu_f32),
          static_cast<const float*>(g_tmp), static_cast<const float*>(beta_tmp),
          static_cast<const int32_t*>(prev_slots_dev), 0, static_cast<const int32_t*>(dst_slots_dev),
          T, C, h_k, h_v, has_init, repeat_interleave, 1.0f / sqrtf(128.0f),
          snap_tok_idx, snap_slot);
    } else {
      k_q4_gdn_ssm_seq<<<dim3(h_v, 128), 32, 0, st>>>(
          static_cast<float*>(ssm_out_f32), static_cast<float*>(ssm_state),
          static_cast<const float*>(qkv_silu_f32),
          static_cast<const float*>(g_tmp), static_cast<const float*>(beta_tmp),
          static_cast<const int32_t*>(prev_slots_dev), 0, static_cast<const int32_t*>(dst_slots_dev),
          T, C, h_k, h_v, has_init, slot_per_tok, repeat_interleave, 1.0f / sqrtf(128.0f));
    }
  }
  k_q4_gdn_out_norm_sigmoid_strided_bf16<<<dim3(h_v, T), 32, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_bf16), static_cast<const float*>(ssm_out_f32),
      fb, stride, C, static_cast<const __nv_bfloat16*>(norm_w), T, h_v, eps);
  return q4_check(cudaGetLastError());
}

Q4_API int32_t aiko_q4_gdn_forward_devslot_strided(
    void* out_bf16, void* conv_state, void* ssm_state,
    void* qkv_silu_f32, void* g_tmp, void* beta_tmp, void* ssm_out_f32,
    const void* fused_bf16, const void* conv_w, const void* dt_bias, const void* a_log,
    const void* norm_w, const void* prev_slots_dev, const void* dst_slots_dev,
    int32_t B, int32_t T, int32_t h_k, int32_t h_v,
    int32_t has_init, int32_t slot_per_tok, int32_t repeat_interleave,
    float eps, uint64_t stream) {
  return aiko_q4_gdn_forward_devslot_strided_snap(
      out_bf16, conv_state, ssm_state, qkv_silu_f32, g_tmp, beta_tmp, ssm_out_f32,
      fused_bf16, conv_w, dt_bias, a_log, norm_w, prev_slots_dev, dst_slots_dev,
      B, T, h_k, h_v, has_init, slot_per_tok, repeat_interleave, eps, -1, -1, stream);
}

Q4_API int32_t aiko_q4_qsa_attn_sparse_bf16(
    void* out, const void* q_in, const void* k_cache, const void* v_cache,
    const void* sel_groups, const void* positions, const void* tok_seq, const void* block_tables,
    int32_t max_blocks_per_seq, int32_t M, int32_t n_q, int32_t n_kv, int32_t budget_groups,
    float scale, uint64_t stream) {
  if (M <= 0) return 0;
  dim3 grid(M, n_q);
  k_q4_qsa_attn_sparse_bf16<<<grid, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(out), static_cast<const __nv_bfloat16*>(q_in),
      static_cast<const __nv_bfloat16*>(k_cache), static_cast<const __nv_bfloat16*>(v_cache),
      static_cast<const int32_t*>(sel_groups),
      static_cast<const int32_t*>(positions), static_cast<const int32_t*>(tok_seq),
      static_cast<const int32_t*>(block_tables), max_blocks_per_seq, n_q, n_kv, budget_groups, scale);
  return q4_check(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 13. Stage A.3: Varlen Multi-Sequence PLE & GDN Forward (Batched Prefill)
// ---------------------------------------------------------------------------
__global__ void k_q4_ple_conv_apply_varlen_devslot(
    __nv_bfloat16* __restrict__ out_h,
    const float* __restrict__ history_base,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ slots_dev,
    const float* __restrict__ norm_gated,
    const __nv_bfloat16* __restrict__ value_p,
    const float* __restrict__ gate,
    const __nv_bfloat16* __restrict__ conv_w,
    int32_t N,
    int32_t H) {
  const int32_t b = blockIdx.y;
  const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t D = N * H;
  if (c >= D) return;
  const int32_t s0 = seq_starts[b];
  const int32_t s1 = seq_starts[b + 1];
  const int32_t T = s1 - s0;
  if (T <= 0) return;
  const float* history = history_base + static_cast<int64_t>(slots_dev[b]) * 9 * D;
  const float w0 = __bfloat162float(conv_w[static_cast<int64_t>(c) * 4 + 0]);
  const float w1 = __bfloat162float(conv_w[static_cast<int64_t>(c) * 4 + 1]);
  const float w2 = __bfloat162float(conv_w[static_cast<int64_t>(c) * 4 + 2]);
  const float w3 = __bfloat162float(conv_w[static_cast<int64_t>(c) * 4 + 3]);
  const int32_t n_mod = c % N;
  const int32_t h_div = c / N;
  for (int32_t t = 0; t < T; ++t) {
    const int32_t g_t = s0 + t;
    const float gated = __bfloat162float(value_p[static_cast<int64_t>(g_t) * N + n_mod]) *
                        gate[static_cast<int64_t>(g_t) * H + h_div];
    float sum = 0.0f;
    const int32_t p0 = t - 9, p1 = t - 6, p2 = t - 3, p3 = t;
    sum = fmaf((p0 >= 0) ? norm_gated[static_cast<int64_t>(s0 + p0) * D + c]
                         : history[static_cast<int64_t>(9 + p0) * D + c], w0, sum);
    sum = fmaf((p1 >= 0) ? norm_gated[static_cast<int64_t>(s0 + p1) * D + c]
                         : history[static_cast<int64_t>(9 + p1) * D + c], w1, sum);
    sum = fmaf((p2 >= 0) ? norm_gated[static_cast<int64_t>(s0 + p2) * D + c]
                         : history[static_cast<int64_t>(9 + p2) * D + c], w2, sum);
    sum = fmaf(norm_gated[static_cast<int64_t>(s0 + p3) * D + c], w3, sum);
    const int64_t idx = static_cast<int64_t>(g_t) * D + c;
    out_h[idx] = __float2bfloat16(__bfloat162float(out_h[idx]) + gated + q4_silu(sum));
  }
}

__global__ void k_q4_ple_history_update_varlen_devslot(
    float* __restrict__ history_base,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ slots_dev,
    const float* __restrict__ norm_gated,
    int32_t D) {
  const int32_t b = blockIdx.y;
  const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= D) return;
  const int32_t s0 = seq_starts[b];
  const int32_t s1 = seq_starts[b + 1];
  const int32_t T = s1 - s0;
  if (T <= 0) return;
  float* history = history_base + static_cast<int64_t>(slots_dev[b]) * 9 * D;
  float h[9];
#pragma unroll
  for (int32_t r = 0; r < 9; ++r) {
    const int32_t p = T - 9 + r;
    h[r] = (p >= 0) ? norm_gated[static_cast<int64_t>(s0 + p) * D + c]
                    : history[static_cast<int64_t>(T + r) * D + c];
  }
#pragma unroll
  for (int32_t r = 0; r < 9; ++r) {
    history[static_cast<int64_t>(r) * D + c] = h[r];
  }
}

Q4_API int32_t aiko_q4_ple_postops_varlen_devslot(
    void* out_h, void* history_base, const void* seq_starts_dev, const void* ple_slots_dev,
    void* gate_tmp, void* norm_gated_tmp,
    const void* key_p, const void* value_p, const void* hidden_in,
    const void* nk_w, const void* nq_w, const void* norm_conv_w, const void* conv_w,
    int32_t B, int32_t M_total, int32_t N, int32_t H, float eps, uint64_t stream) {
  if (B <= 0 || M_total <= 0) return 0;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  k_q4_ple_gate_bf16<<<M_total * H, 256, 0, st>>>(
      static_cast<float*>(gate_tmp), static_cast<const __nv_bfloat16*>(key_p),
      static_cast<const __nv_bfloat16*>(hidden_in), static_cast<const __nv_bfloat16*>(nk_w),
      static_cast<const __nv_bfloat16*>(nq_w), M_total, N, H, eps);
  k_q4_ple_conv_residual_bf16<<<M_total * H, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_h), static_cast<float*>(history_base),
      static_cast<float*>(norm_gated_tmp), static_cast<const __nv_bfloat16*>(value_p),
      static_cast<const float*>(gate_tmp), static_cast<const __nv_bfloat16*>(norm_conv_w),
      static_cast<const __nv_bfloat16*>(conv_w), M_total, N, H, eps);
  const int32_t D = N * H;
  dim3 g((D + 255) / 256, B);
  k_q4_ple_conv_apply_varlen_devslot<<<g, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_h), static_cast<const float*>(history_base),
      static_cast<const int32_t*>(seq_starts_dev), static_cast<const int32_t*>(ple_slots_dev),
      static_cast<const float*>(norm_gated_tmp), static_cast<const __nv_bfloat16*>(value_p),
      static_cast<const float*>(gate_tmp), static_cast<const __nv_bfloat16*>(conv_w), N, H);
  k_q4_ple_history_update_varlen_devslot<<<g, 256, 0, st>>>(
      static_cast<float*>(history_base), static_cast<const int32_t*>(seq_starts_dev),
      static_cast<const int32_t*>(ple_slots_dev), static_cast<const float*>(norm_gated_tmp), D);
  return q4_check(cudaGetLastError());
}

__global__ void k_q4_gdn_conv_silu_varlen_strided(
    float* __restrict__ qkv_silu_f32,
    float* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ fused,
    int32_t stride,
    const __nv_bfloat16* __restrict__ conv_w,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ prev_slots,
    const int32_t* __restrict__ dst_slots,
    const int32_t* __restrict__ has_init_arr,
    int32_t C) {
  const int32_t b = blockIdx.y;
  const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const int32_t s0 = seq_starts[b];
  const int32_t s1 = seq_starts[b + 1];
  if (s1 <= s0) return;
  const int32_t prev_slot = prev_slots[b];
  float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
  if (has_init_arr[b] && prev_slot >= 0) {
    const int64_t sbase = static_cast<int64_t>(prev_slot) * 3 * C;
    h0 = conv_state[sbase + 0LL * C + c];
    h1 = conv_state[sbase + 1LL * C + c];
    h2 = conv_state[sbase + 2LL * C + c];
  }
  const float w0 = __bfloat162float(conv_w[static_cast<int64_t>(c) * 4 + 0]);
  const float w1 = __bfloat162float(conv_w[static_cast<int64_t>(c) * 4 + 1]);
  const float w2 = __bfloat162float(conv_w[static_cast<int64_t>(c) * 4 + 2]);
  const float w3 = __bfloat162float(conv_w[static_cast<int64_t>(c) * 4 + 3]);
  for (int32_t t = s0; t < s1; ++t) {
    const float x = __bfloat162float(fused[static_cast<int64_t>(t) * stride + c]);
    qkv_silu_f32[static_cast<int64_t>(t) * C + c] =
        q4_silu(fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3))));
    h0 = h1; h1 = h2; h2 = x;
  }
  const int64_t dbase = static_cast<int64_t>(dst_slots[b]) * 3 * C;
  conv_state[dbase + 0LL * C + c] = h0;
  conv_state[dbase + 1LL * C + c] = h1;
  conv_state[dbase + 2LL * C + c] = h2;
}

__global__ void k_q4_gdn_ssm_varlen(
    float* __restrict__ out_f32,
    float* __restrict__ ssm_state,
    const float* __restrict__ qkv_silu_f32,
    const float* __restrict__ g_in,
    const float* __restrict__ beta_in,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ prev_slots,
    const int32_t* __restrict__ dst_slots,
    const int32_t* __restrict__ has_init_arr,
    int32_t C,
    int32_t h_k,
    int32_t h_v,
    int32_t repeat_interleave,
    float q_scale) {
  const int32_t hv = blockIdx.x;
  const int32_t col = blockIdx.y;
  const int32_t b = blockIdx.z;
  const int32_t lane = threadIdx.x;
  const int32_t s0_t = seq_starts[b];
  const int32_t s1_t = seq_starts[b + 1];
  if (hv >= h_v || col >= 128 || s1_t <= s0_t) return;
  const int32_t qh = repeat_interleave ? (hv / (h_v / h_k)) : (hv % h_k);
  const int64_t slot_stride = static_cast<int64_t>(h_v) * 128 * 128;
  const int64_t head_stride = 128 * 128;
  const int64_t row_off = static_cast<int64_t>(col) * 128;

  const int32_t prev_slot = prev_slots[b];
  float4 sv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (has_init_arr[b] && prev_slot >= 0) {
    sv = reinterpret_cast<const float4*>(
        ssm_state + static_cast<int64_t>(prev_slot) * slot_stride +
        static_cast<int64_t>(hv) * head_stride + row_off)[lane];
  }
  float s0 = sv.x, s1 = sv.y, s2 = sv.z, s3 = sv.w;
  const int32_t q_base = qh * 128;
  const int32_t k_base = (h_k + qh) * 128;
  const int32_t v_base = (2 * h_k + hv) * 128;
  const int32_t k0 = lane << 2;
  for (int32_t t = s0_t; t < s1_t; ++t) {
    const float* row = qkv_silu_f32 + static_cast<int64_t>(t) * C;
    const float4 kf = *reinterpret_cast<const float4*>(row + k_base + k0);
    const float4 qf = *reinterpret_cast<const float4*>(row + q_base + k0);
    const float gv = expf(__ldg(g_in + static_cast<int64_t>(t) * h_v + hv));
    const float bv = __ldg(beta_in + static_cast<int64_t>(t) * h_v + hv);
    const float vv = row[v_base + col];
    const float kv = q4_warp_sum(fmaf(s0, kf.x, fmaf(s1, kf.y, fmaf(s2, kf.z, s3 * kf.w))));
    const float delta = (vv - gv * kv) * bv;
    s0 = fmaf(kf.x, delta, gv * s0);
    s1 = fmaf(kf.y, delta, gv * s1);
    s2 = fmaf(kf.z, delta, gv * s2);
    s3 = fmaf(kf.w, delta, gv * s3);
    const float att = q4_warp_sum(fmaf(s0, qf.x, fmaf(s1, qf.y, fmaf(s2, qf.z, s3 * qf.w))));
    if (lane == 0) {
      out_f32[(static_cast<int64_t>(t) * h_v + hv) * 128 + col] = att * q_scale;
    }
  }
  reinterpret_cast<float4*>(
      ssm_state + static_cast<int64_t>(dst_slots[b]) * slot_stride +
      static_cast<int64_t>(hv) * head_stride + row_off)[lane] = make_float4(s0, s1, s2, s3);
}

__global__ void __launch_bounds__(128) k_q4_gdn_prep_varlen_strided(
    float* __restrict__ qkv_silu_f32,
    float* __restrict__ conv_state,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    const __nv_bfloat16* __restrict__ fused,
    int32_t stride,
    int32_t a_off,
    int32_t b_off,
    const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ a_log,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ prev_slots,
    const int32_t* __restrict__ dst_slots,
    const int32_t* __restrict__ has_init_arr,
    int32_t C,
    int32_t n_qk_heads,
    int32_t h_v,
    float eps) {
  const int32_t b = blockIdx.y;
  const int32_t s0 = seq_starts[b];
  const int32_t s1 = seq_starts[b + 1];
  if (s1 <= s0) return;
  const int32_t tid = threadIdx.x;
  const int32_t n_heads = n_qk_heads + h_v;
  if (blockIdx.x == static_cast<uint32_t>(n_heads)) {
    const int32_t len = s1 - s0;
    const int32_t total = len * h_v;
    for (int32_t idx = tid; idx < total; idx += 128) {
      const int32_t r = idx / h_v;
      const int32_t hv = idx - r * h_v;
      const int32_t t = s0 + r;
      const __nv_bfloat16* row = fused + static_cast<int64_t>(t) * stride;
      const float av = __bfloat162float(__ldg(row + a_off + hv)) + __bfloat162float(__ldg(dt_bias + hv));
      const float al = -expf(__bfloat162float(__ldg(a_log + hv)));
      const int32_t gidx = t * h_v + hv;
      g_out[gidx] = q4_softplus(av) * al;
      beta_out[gidx] = q4_sigmoid(__bfloat162float(__ldg(row + b_off + hv)));
    }
    return;
  }
  const int32_t hd = blockIdx.x;
  const int32_t c = hd * 128 + tid;
  if (c >= C) return;
  const int32_t prev_slot = prev_slots[b];
  float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
  if (has_init_arr[b] && prev_slot >= 0) {
    const int64_t sbase = static_cast<int64_t>(prev_slot) * 3 * C;
    h0 = conv_state[sbase + 0LL * C + c];
    h1 = conv_state[sbase + 1LL * C + c];
    h2 = conv_state[sbase + 2LL * C + c];
  }
  const float w0 = __bfloat162float(__ldg(conv_w + static_cast<int64_t>(c) * 4 + 0));
  const float w1 = __bfloat162float(__ldg(conv_w + static_cast<int64_t>(c) * 4 + 1));
  const float w2 = __bfloat162float(__ldg(conv_w + static_cast<int64_t>(c) * 4 + 2));
  const float w3 = __bfloat162float(__ldg(conv_w + static_cast<int64_t>(c) * 4 + 3));
  __shared__ float s_sq[4][32];
  __shared__ float s_inv;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  for (int32_t t = s0; t < s1; ++t) {
    const float x = __bfloat162float(__ldg(fused + static_cast<int64_t>(t) * stride + c));
    float v = q4_silu(fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3))));
    h0 = h1; h1 = h2; h2 = x;
    if (hd < n_qk_heads) {
      s_sq[warp][lane] = v * v;
      __syncthreads();
      if (warp == 0) {
        const float sq = q4_warp_sum(((s_sq[0][lane] + s_sq[1][lane]) + s_sq[2][lane]) + s_sq[3][lane]);
        if (lane == 0) s_inv = rsqrtf(sq + eps);
      }
      __syncthreads();
      v *= s_inv;
      if (t + 1 < s1) __syncthreads();
    }
    qkv_silu_f32[static_cast<int64_t>(t) * C + c] = v;
  }
  const int64_t dbase = static_cast<int64_t>(dst_slots[b]) * 3 * C;
  conv_state[dbase + 0LL * C + c] = h0;
  conv_state[dbase + 1LL * C + c] = h1;
  conv_state[dbase + 2LL * C + c] = h2;
}

Q4_API int32_t aiko_q4_gdn_forward_varlen_strided(
    void* out_bf16, void* conv_state, void* ssm_state,
    void* qkv_silu_f32, void* g_tmp, void* beta_tmp, void* ssm_out_f32,
    const void* fused_bf16, const void* conv_w, const void* dt_bias, const void* a_log,
    const void* norm_w, const void* seq_starts_dev, const void* prev_slots_dev,
    const void* dst_slots_dev, const void* has_init_dev,
    int32_t B, int32_t M_total, int32_t h_k, int32_t h_v,
    int32_t repeat_interleave, float eps, uint64_t stream) {
  if (B <= 0 || M_total <= 0) return 0;
  const int32_t n_qk = 2 * h_k;
  const int32_t n_heads = n_qk + h_v;
  const int32_t C = n_heads * 128;
  const int32_t z_dim = h_v * 128;
  const int32_t stride = C + z_dim + 2 * h_v;
  const int32_t a_off = C + z_dim;
  const int32_t b_off = a_off + h_v;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  const auto* fb = static_cast<const __nv_bfloat16*>(fused_bf16);
  k_q4_gdn_prep_varlen_strided<<<dim3(n_heads + 1, B), 128, 0, st>>>(
      static_cast<float*>(qkv_silu_f32), static_cast<float*>(conv_state),
      static_cast<float*>(g_tmp), static_cast<float*>(beta_tmp),
      fb, stride, a_off, b_off,
      static_cast<const __nv_bfloat16*>(conv_w),
      static_cast<const __nv_bfloat16*>(dt_bias), static_cast<const __nv_bfloat16*>(a_log),
      static_cast<const int32_t*>(seq_starts_dev), static_cast<const int32_t*>(prev_slots_dev),
      static_cast<const int32_t*>(dst_slots_dev), static_cast<const int32_t*>(has_init_dev),
      C, n_qk, h_v, eps);
  k_q4_gdn_ssm_varlen<<<dim3(h_v, 128, B), 32, 0, st>>>(
      static_cast<float*>(ssm_out_f32), static_cast<float*>(ssm_state),
      static_cast<const float*>(qkv_silu_f32),
      static_cast<const float*>(g_tmp), static_cast<const float*>(beta_tmp),
      static_cast<const int32_t*>(seq_starts_dev), static_cast<const int32_t*>(prev_slots_dev),
      static_cast<const int32_t*>(dst_slots_dev), static_cast<const int32_t*>(has_init_dev),
      C, h_k, h_v, repeat_interleave, 1.0f / sqrtf(128.0f));
  k_q4_gdn_out_norm_sigmoid_strided_bf16<<<dim3(h_v, M_total), 32, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_bf16), static_cast<const float*>(ssm_out_f32),
      fb, stride, C, static_cast<const __nv_bfloat16*>(norm_w), M_total, h_v, eps);
  return q4_check(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 14. Stage B.1: Fused Saturated mHC c12 Kernels (188/188 SM saturation!)
// ---------------------------------------------------------------------------
constexpr int32_t Q4_C12_BYTES = 400;
__device__ __forceinline__ uint4 q4_c12_decode8(uint2 low, uint32_t codes, const uint4& tail, int lane) {
  const uint32_t base4 = (tail.x & 0xFFu) * 0x01010101u;
  const uint32_t high0 = ((codes & 0x07070707u) + base4) | ((codes << 4) & 0x80808080u);
  const uint32_t high1 = (((codes >> 4) & 0x07070707u) + base4) | (codes & 0x80808080u);
  uint4 out = make_uint4(__byte_perm(low.x, high0, 0x5140),
                         __byte_perm(low.x, high0, 0x7362),
                         __byte_perm(low.y, high1, 0x5140),
                         __byte_perm(low.y, high1, 0x7362));
  const int n_exc = static_cast<int>((tail.x >> 8) & 0xFFu);
  if (n_exc > 0) {
    const int base_idx = lane << 3;
    for (int k = 0; k < n_exc; ++k) {
      const int tw = (k + 1) >> 1;
      const uint32_t tv = (tw == 0) ? tail.x : ((tw == 1) ? tail.y : ((tw == 2) ? tail.z : tail.w));
      const uint32_t rec = (tv >> (16 * ((k + 1) & 1))) & 0xFFFFu;
      const int rel = static_cast<int>(rec & 511u) - base_idx;
      if (rel >= 0 && rel < 8) {
        uint32_t& word = (rel < 4) ? ((rel < 2) ? out.x : out.y) : ((rel < 6) ? out.z : out.w);
        const int shift = (rel & 1) ? 24 : 8;
        word = (word & ~(0x7Fu << shift)) | ((rec >> 9) << shift);
      }
    }
  }
  return out;
}


} // extern "C"

template <int TM>
__global__ void __launch_bounds__(256) k_q4_mhc_down_inject_silu_c12_bf16(
    __nv_bfloat16* __restrict__ hc_lo,
    __nv_bfloat16* __restrict__ hc_inject,
    const __nv_bfloat16* __restrict__ r_norm,
    const uint8_t* __restrict__ w_c12,
    int32_t M,
    int32_t hc_lr,
    int32_t hc,
    int32_t K,
    float inv_hc) {
  const int32_t row = blockIdx.x;
  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t chunks = K >> 8;
  const int64_t row_bytes = static_cast<int64_t>(chunks) * Q4_C12_BYTES;
  const uint8_t* wrow = w_c12 + static_cast<int64_t>(row) * row_bytes;
  const int32_t k_u4 = K >> 3;

  float acc[TM];
#pragma unroll
  for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

  for (int32_t c = warp; c < chunks; c += 8) {
    const uint8_t* p = wrow + static_cast<int64_t>(c) * Q4_C12_BYTES;
    const uint2 low = __ldg(reinterpret_cast<const uint2*>(p + (lane << 3)));
    const uint32_t codes = __ldg(reinterpret_cast<const uint32_t*>(p + 256 + (lane << 2)));
    const uint4 tail = __ldg(reinterpret_cast<const uint4*>(p + 384));
    const uint4 ww = q4_c12_decode8(low, codes, tail, lane);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&ww);
    const float2 w0 = __bfloat1622float2(wp[0]);
    const float2 w1 = __bfloat1622float2(wp[1]);
    const float2 w2 = __bfloat1622float2(wp[2]);
    const float2 w3 = __bfloat1622float2(wp[3]);
    const int32_t u4 = (c << 5) + lane;
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      if (m < M) {
        const uint4 xr = __ldg(reinterpret_cast<const uint4*>(r_norm) + static_cast<int64_t>(m) * k_u4 + u4);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xr);
        const float2 x0 = __bfloat1622float2(xp[0]);
        const float2 x1 = __bfloat1622float2(xp[1]);
        const float2 x2 = __bfloat1622float2(xp[2]);
        const float2 x3 = __bfloat1622float2(xp[3]);
        acc[m] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y,
                 fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
                 fmaf(w2.x, x2.x, fmaf(w2.y, x2.y,
                 fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[m]))))))));
      }
    }
  }
  __shared__ float sm[8][TM];
#pragma unroll
  for (int m = 0; m < TM; ++m) {
    const float ws = q4_warp_sum(acc[m]);
    if (lane == 0) sm[warp][m] = ws;
  }
  __syncthreads();
  if (warp == 0 && lane < M && lane < TM) {
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += sm[w][lane];
    if (row < hc_lr) {
      hc_lo[static_cast<int64_t>(lane) * hc_lr + row] = __float2bfloat16(q4_silu(s * inv_hc));
    } else if (hc_inject != nullptr) {
      hc_inject[static_cast<int64_t>(lane) * hc + (row - hc_lr)] = __float2bfloat16(s);
    }
  }
}

extern "C" {

Q4_API int32_t aiko_q4_mhc_down_inject_silu_c12_bf16(
    void* hc_lo, void* hc_inject, const void* r_norm, const void* w_c12,
    int32_t M, int32_t hc_lr, int32_t hc, int32_t K, uint64_t stream) {
  if (M <= 0 || M > 16 || (K & 255) != 0) return static_cast<int32_t>(cudaErrorInvalidValue);
  const int32_t total_n = (hc_inject != nullptr) ? (hc_lr + hc) : hc_lr;
  const float inv_hc = 1.0f / static_cast<float>(hc);
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
#define LAUNCH_MHC_DI(TM) \
  k_q4_mhc_down_inject_silu_c12_bf16<TM><<<total_n, 256, 0, st>>>( \
      static_cast<__nv_bfloat16*>(hc_lo), static_cast<__nv_bfloat16*>(hc_inject), \
      static_cast<const __nv_bfloat16*>(r_norm), static_cast<const uint8_t*>(w_c12), \
      M, hc_lr, hc, K, inv_hc)
  if (M == 1) LAUNCH_MHC_DI(1);
  else if (M == 2) LAUNCH_MHC_DI(2);
  else if (M <= 4) LAUNCH_MHC_DI(4);
  else if (M <= 8) LAUNCH_MHC_DI(8);
  else if (M <= 12) LAUNCH_MHC_DI(12);
  else LAUNCH_MHC_DI(16);
#undef LAUNCH_MHC_DI
  return q4_check(cudaGetLastError());
}


} // extern "C"

template <int TM>
__global__ void __launch_bounds__(256) k_q4_mhc_up_pre_gated_c12_bf16(
    __nv_bfloat16* __restrict__ mixed,
    const __nv_bfloat16* __restrict__ r_norm,
    const __nv_bfloat16* __restrict__ hc_lo,
    const uint8_t* __restrict__ w_c12,
    int32_t M,
    int32_t H,
    int32_t hc,
    int32_t hc_lr,
    float inv_hc) {
  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t d = blockIdx.x * 8 + warp;

  // Stage hc_lo [M, 256] into SMEM once per CTA!
  __shared__ __nv_bfloat16 s_lo[TM][256];
  const int32_t total_u4 = (M * hc_lr) >> 3;
  uint4* dst_lo = reinterpret_cast<uint4*>(&s_lo[0][0]);
  const uint4* src_lo = reinterpret_cast<const uint4*>(hc_lo);
  for (int32_t i = tid; i < total_u4; i += 256) {
    dst_lo[i] = __ldg(src_lo + i);
  }
  __syncthreads();
  if (d >= H) return;

  float out_acc[TM];
#pragma unroll
  for (int m = 0; m < TM; ++m) out_acc[m] = 0.0f;

  const int32_t h_d = H * hc;
  for (int32_t c = 0; c < hc; ++c) {
    const int64_t w_row = static_cast<int64_t>(c) * H + d;
    const uint8_t* p = w_c12 + w_row * Q4_C12_BYTES;
    const uint2 low = __ldg(reinterpret_cast<const uint2*>(p + (lane << 3)));
    const uint32_t codes = __ldg(reinterpret_cast<const uint32_t*>(p + 256 + (lane << 2)));
    const uint4 tail = __ldg(reinterpret_cast<const uint4*>(p + 384));
    const uint4 ww = q4_c12_decode8(low, codes, tail, lane);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&ww);
    const float2 w0 = __bfloat1622float2(wp[0]);
    const float2 w1 = __bfloat1622float2(wp[1]);
    const float2 w2 = __bfloat1622float2(wp[2]);
    const float2 w3 = __bfloat1622float2(wp[3]);
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      if (m < M) {
        const uint4 xr = reinterpret_cast<const uint4*>(&s_lo[m][0])[lane];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xr);
        const float2 x0 = __bfloat1622float2(xp[0]);
        const float2 x1 = __bfloat1622float2(xp[1]);
        const float2 x2 = __bfloat1622float2(xp[2]);
        const float2 x3 = __bfloat1622float2(xp[3]);
        float g = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y,
                  fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
                  fmaf(w2.x, x2.x, fmaf(w2.y, x2.y,
                  fmaf(w3.x, x3.x, w3.y * x3.y)))))));
        g = q4_warp_sum(g);
        if (lane == 0) {
          const float rv = __bfloat162float(__ldg(r_norm + static_cast<int64_t>(m) * h_d + w_row));
          out_acc[m] = fmaf(rv, q4_sigmoid(g), out_acc[m]);
        }
      }
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      if (m < M) {
        mixed[static_cast<int64_t>(m) * H + d] = __float2bfloat16(out_acc[m] * inv_hc);
      }
    }
  }
}

extern "C" {

Q4_API int32_t aiko_q4_mhc_up_pre_gated_c12_bf16(
    void* mixed, const void* r_norm, const void* hc_lo, const void* w_c12,
    int32_t M, int32_t H, int32_t hc, int32_t hc_lr, uint64_t stream) {
  if (M <= 0 || M > 16 || hc_lr != 256) return static_cast<int32_t>(cudaErrorInvalidValue);
  const int32_t grid = (H + 7) / 8;
  const float inv_hc = 1.0f / static_cast<float>(hc);
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
#define LAUNCH_MHC_UP(TM) \
  k_q4_mhc_up_pre_gated_c12_bf16<TM><<<grid, 256, 0, st>>>( \
      static_cast<__nv_bfloat16*>(mixed), static_cast<const __nv_bfloat16*>(r_norm), \
      static_cast<const __nv_bfloat16*>(hc_lo), static_cast<const uint8_t*>(w_c12), \
      M, H, hc, hc_lr, inv_hc)
  if (M == 1) LAUNCH_MHC_UP(1);
  else if (M == 2) LAUNCH_MHC_UP(2);
  else if (M <= 4) LAUNCH_MHC_UP(4);
  else if (M <= 8) LAUNCH_MHC_UP(8);
  else if (M <= 12) LAUNCH_MHC_UP(12);
  else LAUNCH_MHC_UP(16);
#undef LAUNCH_MHC_UP
  return q4_check(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 15. Stage C.2: Chunkwise WY Exact-FP32 GDN Prefill (chunk C = 32)
// ---------------------------------------------------------------------------
constexpr int32_t Q4_WY_C = 32;

__global__ void __launch_bounds__(128) k_q4_gdn_wy_prep_chunk32(
    float* __restrict__ w_buf,       // [T, h_v, 128] FP32
    float* __restrict__ u_buf,       // [T, h_v, 128] FP32
    float* __restrict__ l_buf,       // [T, h_v] FP32
    const float* __restrict__ qkv_silu_f32,
    const float* __restrict__ g_in,
    const float* __restrict__ beta_in,
    int32_t T,
    int32_t C,
    int32_t h_k,
    int32_t h_v,
    int32_t repeat_interleave) {
  const int32_t hv = blockIdx.x;
  const int32_t ch = blockIdx.y;
  const int32_t t0 = ch * Q4_WY_C;
  const int32_t c_len = (T - t0 < Q4_WY_C) ? (T - t0) : Q4_WY_C;
  if (hv >= h_v || c_len <= 0) return;
  const int32_t tid = threadIdx.x; // 128
  const int32_t warp = tid >> 5;   // 0..3
  const int32_t lane = tid & 31;
  const int32_t qh = repeat_interleave ? (hv / (h_v / h_k)) : (hv % h_k);
  const int32_t k_base = (h_k + qh) * 128;
  const int32_t v_base = (2 * h_k + hv) * 128;

  __shared__ float s_k[Q4_WY_C][128];
  __shared__ float s_u[Q4_WY_C][128];
  __shared__ float s_m[Q4_WY_C][Q4_WY_C];
  __shared__ float s_l[Q4_WY_C];
  __shared__ float s_b[Q4_WY_C];

  if (tid < c_len) {
    s_l[tid] = g_in[static_cast<int64_t>(t0 + tid) * h_v + hv];
    s_b[tid] = beta_in[static_cast<int64_t>(t0 + tid) * h_v + hv];
  }
  __syncthreads();
  if (tid == 0) {
    float acc = 0.0f;
    for (int32_t i = 0; i < c_len; ++i) {
      acc += s_l[i];
      s_l[i] = acc;
      l_buf[static_cast<int64_t>(t0 + i) * h_v + hv] = acc;
    }
  }
  for (int32_t i = 0; i < c_len; ++i) {
    const float* row = qkv_silu_f32 + static_cast<int64_t>(t0 + i) * C;
    s_k[i][tid] = row[k_base + tid];
    s_u[i][tid] = row[v_base + tid];
  }
  __syncthreads();

  // Compute strict lower-triangular M[i, j] = beta[i] * exp(L[i]-L[j]) * dot(k_i, k_j).
  for (int32_t i = warp; i < c_len; i += 4) {
    const float bi = s_b[i];
    const float li = s_l[i];
    const float4 ki = *reinterpret_cast<const float4*>(&s_k[i][lane << 2]);
    for (int32_t j = 0; j < i; ++j) {
      const float4 kj = *reinterpret_cast<const float4*>(&s_k[j][lane << 2]);
      float dot = q4_warp_sum(fmaf(ki.x, kj.x, fmaf(ki.y, kj.y, fmaf(ki.z, kj.z, ki.w * kj.w))));
      if (lane == 0) {
        s_m[i][j] = bi * expf(li - s_l[j]) * dot;
      }
    }
  }
  __syncthreads();

  // Scale RHS in-place: W_rhs = diag(beta * exp(L)) * K, U_rhs = diag(beta) * V.
  for (int32_t i = 0; i < c_len; ++i) {
    const float bi = s_b[i];
    s_k[i][tid] *= bi * expf(s_l[i]);
    s_u[i][tid] *= bi;
  }
  __syncthreads();

  // Exact 32-step forward substitution: W[i] -= sum_{j<i} M[i,j]*W[j] (same for U).
  for (int32_t i = 1; i < c_len; ++i) {
    float wi = s_k[i][tid];
    float ui = s_u[i][tid];
    for (int32_t j = 0; j < i; ++j) {
      const float mij = s_m[i][j];
      wi = fmaf(-mij, s_k[j][tid], wi);
      ui = fmaf(-mij, s_u[j][tid], ui);
    }
    s_k[i][tid] = wi;
    s_u[i][tid] = ui;
    __syncthreads();
  }

  for (int32_t i = 0; i < c_len; ++i) {
    const int64_t dst = (static_cast<int64_t>(t0 + i) * h_v + hv) * 128 + tid;
    w_buf[dst] = s_k[i][tid];
    u_buf[dst] = s_u[i][tid];
  }
}

__global__ void __launch_bounds__(128) k_q4_gdn_wy_state_scan_chunk32(
    float* __restrict__ ssm_out_f32, // [T, h_v * 128] FP32 (stores O_inter)
    float* __restrict__ ssm_state,   // [slots, h_v, 128_v, 128_k] FP32
    float* __restrict__ u_buf,       // [T, h_v, 128] FP32 (overwritten with Delta!)
    const float* __restrict__ w_buf,
    const float* __restrict__ l_buf,
    const float* __restrict__ qkv_silu_f32,
    const int32_t* __restrict__ prev_slot_ptr,
    const int32_t* __restrict__ dst_slots,
    int32_t T,
    int32_t C,
    int32_t h_k,
    int32_t h_v,
    int32_t has_init,
    int32_t repeat_interleave) {
  const int32_t hv = blockIdx.x;
  const int32_t v_blk = blockIdx.y; // 0..15 -> 8 v-rows per CTA (2 v-rows/warp)
  const int32_t tid = threadIdx.x;  // 128 (4 warps)
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t v0 = v_blk * 8 + warp * 2;
  const int32_t v1 = v0 + 1;
  if (hv >= h_v || v1 >= 128) return;

  const int32_t qh = repeat_interleave ? (hv / (h_v / h_k)) : (hv % h_k);
  const int32_t q_base = qh * 128;
  const int32_t k_base = (h_k + qh) * 128;
  const int32_t prev_slot = prev_slot_ptr[0];
  const int64_t slot_stride = static_cast<int64_t>(h_v) * 128 * 128;
  const int64_t head_stride = 128 * 128;
  const int32_t k0 = lane << 2;

  float4 sv0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 sv1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (has_init && prev_slot >= 0) {
    const float* hb = ssm_state + static_cast<int64_t>(prev_slot) * slot_stride +
                      static_cast<int64_t>(hv) * head_stride;
    sv0 = reinterpret_cast<const float4*>(hb + static_cast<int64_t>(v0) * 128)[lane];
    sv1 = reinterpret_cast<const float4*>(hb + static_cast<int64_t>(v1) * 128)[lane];
  }

  __shared__ float s_l[Q4_WY_C];
  __shared__ float s_d[Q4_WY_C][8]; // Delta[i, 0..7]
  const int32_t n_chunks = (T + Q4_WY_C - 1) / Q4_WY_C;

  for (int32_t ch = 0; ch < n_chunks; ++ch) {
    const int32_t t0 = ch * Q4_WY_C;
    const int32_t c_len = (T - t0 < Q4_WY_C) ? (T - t0) : Q4_WY_C;
    if (tid < c_len) s_l[tid] = l_buf[static_cast<int64_t>(t0 + tid) * h_v + hv];
    __syncthreads();
    const float l_end = s_l[c_len - 1];

    // 1. Delta = U - W @ S^T and O_inter = diag(exp(L)) * Q @ S^T.
    for (int32_t i = 0; i < c_len; ++i) {
      const int64_t wu_off = (static_cast<int64_t>(t0 + i) * h_v + hv) * 128;
      const float4 wi = reinterpret_cast<const float4*>(w_buf + wu_off)[lane];
      const float4 qi = reinterpret_cast<const float4*>(qkv_silu_f32 + static_cast<int64_t>(t0 + i) * C + q_base)[lane];
      const float el = expf(s_l[i]);
      float ws0 = q4_warp_sum(fmaf(wi.x, sv0.x, fmaf(wi.y, sv0.y, fmaf(wi.z, sv0.z, wi.w * sv0.w))));
      float ws1 = q4_warp_sum(fmaf(wi.x, sv1.x, fmaf(wi.y, sv1.y, fmaf(wi.z, sv1.z, wi.w * sv1.w))));
      float qs0 = q4_warp_sum(fmaf(qi.x, sv0.x, fmaf(qi.y, sv0.y, fmaf(qi.z, sv0.z, qi.w * sv0.w))));
      float qs1 = q4_warp_sum(fmaf(qi.x, sv1.x, fmaf(qi.y, sv1.y, fmaf(qi.z, sv1.z, qi.w * sv1.w))));
      if (lane == 0) {
        const float d0 = u_buf[wu_off + v0] - ws0;
        const float d1 = u_buf[wu_off + v1] - ws1;
        u_buf[wu_off + v0] = d0;
        u_buf[wu_off + v1] = d1;
        s_d[i][warp * 2 + 0] = d0;
        s_d[i][warp * 2 + 1] = d1;
        ssm_out_f32[wu_off + v0] = qs0 * el;
        ssm_out_f32[wu_off + v1] = qs1 * el;
      }
    }
    __syncthreads();

    // 2. State update: S = exp(l_end) * S + sum_i Delta[i] * (exp(l_end - l[i]) * K[i])^T.
    const float dec = expf(l_end);
    sv0.x *= dec; sv0.y *= dec; sv0.z *= dec; sv0.w *= dec;
    sv1.x *= dec; sv1.y *= dec; sv1.z *= dec; sv1.w *= dec;
    for (int32_t i = 0; i < c_len; ++i) {
      const float4 ki = *reinterpret_cast<const float4*>(
          qkv_silu_f32 + static_cast<int64_t>(t0 + i) * C + k_base + k0);
      const float ek = expf(l_end - s_l[i]);
      const float d0 = s_d[i][warp * 2 + 0] * ek;
      const float d1 = s_d[i][warp * 2 + 1] * ek;
      sv0.x = fmaf(d0, ki.x, sv0.x); sv0.y = fmaf(d0, ki.y, sv0.y);
      sv0.z = fmaf(d0, ki.z, sv0.z); sv0.w = fmaf(d0, ki.w, sv0.w);
      sv1.x = fmaf(d1, ki.x, sv1.x); sv1.y = fmaf(d1, ki.y, sv1.y);
      sv1.z = fmaf(d1, ki.z, sv1.z); sv1.w = fmaf(d1, ki.w, sv1.w);
    }
    __syncthreads();
  }

  float* db = ssm_state + static_cast<int64_t>(dst_slots[0]) * slot_stride +
              static_cast<int64_t>(hv) * head_stride;
  reinterpret_cast<float4*>(db + static_cast<int64_t>(v0) * 128)[lane] = sv0;
  reinterpret_cast<float4*>(db + static_cast<int64_t>(v1) * 128)[lane] = sv1;
}

__global__ void __launch_bounds__(128) k_q4_gdn_wy_intra_out_chunk32(
    float* __restrict__ ssm_out_f32,
    const float* __restrict__ u_buf, // Delta
    const float* __restrict__ l_buf,
    const float* __restrict__ qkv_silu_f32,
    int32_t T,
    int32_t C,
    int32_t h_k,
    int32_t h_v,
    int32_t repeat_interleave,
    float q_scale) {
  const int32_t hv = blockIdx.x;
  const int32_t ch = blockIdx.y;
  const int32_t t0 = ch * Q4_WY_C;
  const int32_t c_len = (T - t0 < Q4_WY_C) ? (T - t0) : Q4_WY_C;
  if (hv >= h_v || c_len <= 0) return;
  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t qh = repeat_interleave ? (hv / (h_v / h_k)) : (hv % h_k);
  const int32_t q_base = qh * 128;
  const int32_t k_base = (h_k + qh) * 128;

  __shared__ float s_q[Q4_WY_C][128];
  __shared__ float s_k[Q4_WY_C][128];
  __shared__ float s_a[Q4_WY_C][Q4_WY_C];
  __shared__ float s_l[Q4_WY_C];

  if (tid < c_len) s_l[tid] = l_buf[static_cast<int64_t>(t0 + tid) * h_v + hv];
  for (int32_t i = 0; i < c_len; ++i) {
    const float* row = qkv_silu_f32 + static_cast<int64_t>(t0 + i) * C;
    s_q[i][tid] = row[q_base + tid];
    s_k[i][tid] = row[k_base + tid];
  }
  __syncthreads();

  for (int32_t i = warp; i < c_len; i += 4) {
    const float li = s_l[i];
    const float4 qi = *reinterpret_cast<const float4*>(&s_q[i][lane << 2]);
    for (int32_t j = 0; j <= i; ++j) {
      const float4 kj = *reinterpret_cast<const float4*>(&s_k[j][lane << 2]);
      float dot = q4_warp_sum(fmaf(qi.x, kj.x, fmaf(qi.y, kj.y, fmaf(qi.z, kj.z, qi.w * kj.w))));
      if (lane == 0) s_a[i][j] = expf(li - s_l[j]) * dot;
    }
  }
  __syncthreads();

  for (int32_t i = 0; i < c_len; ++i) {
    const int64_t off = (static_cast<int64_t>(t0 + i) * h_v + hv) * 128;
    float acc = ssm_out_f32[off + tid];
    for (int32_t j = 0; j <= i; ++j) {
      const int64_t uoff = (static_cast<int64_t>(t0 + j) * h_v + hv) * 128;
      acc = fmaf(s_a[i][j], u_buf[uoff + tid], acc);
    }
    ssm_out_f32[off + tid] = acc * q_scale;
  }
}

Q4_API int32_t aiko_q4_gdn_forward_devslot_wy_strided(
    void* out_bf16, void* conv_state, void* ssm_state,
    void* qkv_silu_f32, void* g_tmp, void* beta_tmp, void* ssm_out_f32,
    void* wy_w, void* wy_u, void* wy_l,
    const void* fused_bf16, const void* conv_w, const void* dt_bias, const void* a_log,
    const void* norm_w, const void* prev_slots_dev, const void* dst_slots_dev,
    int32_t T, int32_t h_k, int32_t h_v,
    int32_t has_init, int32_t repeat_interleave,
    float eps, uint64_t stream) {
  if (T <= 0) return 0;
  const int32_t C = (2 * h_k + h_v) * 128;
  const int32_t z_dim = h_v * 128;
  const int32_t stride = C + z_dim + 2 * h_v;
  const int32_t a_off = C + z_dim;
  const int32_t b_off = a_off + h_v;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  const auto* fb = static_cast<const __nv_bfloat16*>(fused_bf16);
  k_q4_gdn_conv_silu_seq_strided<<<(C + 255) / 256, 256, 0, st>>>(
      static_cast<float*>(qkv_silu_f32), static_cast<float*>(conv_state),
      fb, stride, static_cast<const __nv_bfloat16*>(conv_w),
      static_cast<const int32_t*>(prev_slots_dev), static_cast<const int32_t*>(dst_slots_dev),
      T, C, has_init, 0);
  k_q4_gdn_l2_norm_qk<<<dim3(2 * h_k, T), 32, 0, st>>>(
      static_cast<float*>(qkv_silu_f32), T, C, 2 * h_k, eps);
  k_q4_gdn_gates_strided<<<(T * h_v + 255) / 256, 256, 0, st>>>(
      static_cast<float*>(g_tmp), static_cast<float*>(beta_tmp),
      fb, stride, a_off, b_off,
      static_cast<const __nv_bfloat16*>(dt_bias), static_cast<const __nv_bfloat16*>(a_log),
      T, h_v);
  const int32_t n_chunks = (T + Q4_WY_C - 1) / Q4_WY_C;
  k_q4_gdn_wy_prep_chunk32<<<dim3(h_v, n_chunks), 128, 0, st>>>(
      static_cast<float*>(wy_w), static_cast<float*>(wy_u), static_cast<float*>(wy_l),
      static_cast<const float*>(qkv_silu_f32),
      static_cast<const float*>(g_tmp), static_cast<const float*>(beta_tmp),
      T, C, h_k, h_v, repeat_interleave);
  k_q4_gdn_wy_state_scan_chunk32<<<dim3(h_v, 16), 128, 0, st>>>(
      static_cast<float*>(ssm_out_f32), static_cast<float*>(ssm_state),
      static_cast<float*>(wy_u), static_cast<const float*>(wy_w),
      static_cast<const float*>(wy_l), static_cast<const float*>(qkv_silu_f32),
      static_cast<const int32_t*>(prev_slots_dev), static_cast<const int32_t*>(dst_slots_dev),
      T, C, h_k, h_v, has_init, repeat_interleave);
  k_q4_gdn_wy_intra_out_chunk32<<<dim3(h_v, n_chunks), 128, 0, st>>>(
      static_cast<float*>(ssm_out_f32), static_cast<const float*>(wy_u),
      static_cast<const float*>(wy_l), static_cast<const float*>(qkv_silu_f32),
      T, C, h_k, h_v, repeat_interleave, 1.0f / sqrtf(128.0f));
  k_q4_gdn_out_norm_sigmoid_strided_bf16<<<dim3(h_v, T), 32, 0, st>>>(
      static_cast<__nv_bfloat16*>(out_bf16), static_cast<const float*>(ssm_out_f32),
      fb, stride, C, static_cast<const __nv_bfloat16*>(norm_w), T, h_v, eps);
  return q4_check(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 16. Stage C.3: WMMA Tensor-Core Sparse QSA Prefill (M > 16, GQA-8 x 256d)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_q4_qsa_flash_prefill_sparse_wmma_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ sel_groups,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ tok_seq,
    const int32_t* __restrict__ block_tables,
    int32_t max_blocks_per_seq,
    int32_t n_q,
    int32_t n_kv,
    int32_t budget_groups,
    float scale) {
  using namespace nvcuda;
  const int32_t q_row = blockIdx.x;
  const int32_t kv_h = blockIdx.y;
  const int32_t tid = threadIdx.x; // 128 (4 warps, each owns 64 output dims)
  const int32_t warp = tid >> 5;
  const int32_t gqa = n_q / n_kv;
  const int32_t q_pos = positions[q_row];
  const int32_t seq_idx = tok_seq[q_row];
  if (q_pos < 0 || seq_idx < 0 || gqa > 16) return;

  __shared__ __nv_bfloat16 s_q[16][256];  // 8 KB
  __shared__ __nv_bfloat16 s_kv[16][256]; // 8 KB (reused K then V)
  __shared__ float s_s[16][16];           // 1 KB
  __shared__ __nv_bfloat16 s_p[16][16];   // 512 B
  __shared__ float s_o[4][8][64];         // 8 KB (GQA <= 8)
  __shared__ float s_m[16];
  __shared__ float s_l[16];
  __shared__ float s_alpha[16];

  // Load Q[0..gqa-1][0..255] into s_q (zero-pad remaining rows up to 16).
  for (int32_t idx = tid; idx < 16 * 32; idx += 128) {
    const int32_t r = idx >> 5;
    const int32_t v = idx & 31;
    if (r < gqa) {
      const int32_t qh = kv_h * gqa + r;
      const int64_t q_off = (static_cast<int64_t>(q_row) * n_q + qh) * 256;
      *reinterpret_cast<uint4*>(&s_q[r][v << 3]) =
          __ldg(reinterpret_cast<const uint4*>(q_in + q_off) + v);
    } else {
      *reinterpret_cast<uint4*>(&s_q[r][v << 3]) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  if (tid < 16) {
    s_m[tid] = -1e30f;
    s_l[tid] = 0.0f;
    s_alpha[tid] = 1.0f;
  }
  for (int32_t idx = tid; idx < 8 * 64; idx += 128) {
    const int32_t r = idx >> 6;
    const int32_t c = idx & 63;
    s_o[0][r][c] = 0.0f;
    s_o[1][r][c] = 0.0f;
    s_o[2][r][c] = 0.0f;
    s_o[3][r][c] = 0.0f;
  }
  __syncthreads();

  const int32_t* bt = block_tables + static_cast<int64_t>(seq_idx) * max_blocks_per_seq;
  const int32_t n_complete = (q_pos + 1) >> 2;
  const bool use_sparse = (n_complete > budget_groups && sel_groups != nullptr);
  const int32_t n_groups_total = use_sparse ? budget_groups : n_complete;
  const int32_t* g_list = use_sparse ? (sel_groups + static_cast<int64_t>(q_row) * budget_groups) : nullptr;
  const int32_t tail_base = n_complete << 2;
  const int32_t tail_cnt = (q_pos + 1) - tail_base;
  const int32_t total_kv = (n_groups_total << 2) + tail_cnt;

  wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> qa_frag, p_frag;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> kb_frag;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> vb_frag;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag, o_frag;

  for (int32_t t0 = 0; t0 < total_kv; t0 += 16) {
    // 1. Load 16 K rows into s_kv.
    for (int32_t idx = tid; idx < 16 * 32; idx += 128) {
      const int32_t r = idx >> 5;
      const int32_t v = idx & 31;
      const int32_t kv_i = t0 + r;
      int32_t slot = -1;
      if (kv_i < total_kv) {
        if (kv_i < (n_groups_total << 2)) {
          const int32_t gi = kv_i >> 2;
          const int32_t g = use_sparse ? __ldg(g_list + gi) : gi;
          if (g >= 0 && g < n_complete) {
            const int32_t pb = __ldg(bt + (g >> 4));
            slot = (pb << 6) | ((g & 15) << 2) | (kv_i & 3);
          }
        } else {
          const int32_t kp = tail_base + (kv_i - (n_groups_total << 2));
          const int32_t pb = __ldg(bt + (kp >> 6));
          slot = (pb << 6) | (kp & 63);
        }
      }
      if (slot >= 0) {
        const int64_t kv_off = (static_cast<int64_t>(slot) * n_kv + kv_h) * 256;
        *reinterpret_cast<uint4*>(&s_kv[r][v << 3]) =
            __ldg(reinterpret_cast<const uint4*>(k_cache + kv_off) + v);
      } else {
        *reinterpret_cast<uint4*>(&s_kv[r][v << 3]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    // 2. Warp 0 computes S = Q @ K^T (16x16 FP32 across D=256).
    if (warp == 0) {
      wmma::fill_fragment(s_frag, 0.0f);
#pragma unroll
      for (int32_t kk = 0; kk < 256; kk += 16) {
        wmma::load_matrix_sync(qa_frag, &s_q[0][kk], 256);
        wmma::load_matrix_sync(kb_frag, &s_kv[0][kk], 256);
        wmma::mma_sync(s_frag, qa_frag, kb_frag, s_frag);
      }
      wmma::store_matrix_sync(&s_s[0][0], s_frag, 16, wmma::mem_row_major);
    }
    __syncthreads();

    // 3. Load 16 V rows into s_kv (reusing K buffer) + online softmax by first 8 threads!
    if (tid < gqa) {
      float mx = s_m[tid];
      float sc[16];
      for (int32_t r = 0; r < 16; ++r) {
        const int32_t kv_i = t0 + r;
        bool valid = false;
        if (kv_i < total_kv) {
          if (kv_i < (n_groups_total << 2)) {
            const int32_t g = use_sparse ? __ldg(g_list + (kv_i >> 2)) : (kv_i >> 2);
            valid = (g >= 0 && g < n_complete);
          } else {
            valid = true;
          }
        }
        sc[r] = valid ? (s_s[tid][r] * scale) : -1e30f;
        mx = fmaxf(mx, sc[r]);
      }
      const float alpha = expf(s_m[tid] - mx);
      float ls = s_l[tid] * alpha;
      for (int32_t r = 0; r < 16; ++r) {
        const float p = (sc[r] > -1e29f) ? expf(sc[r] - mx) : 0.0f;
        s_p[tid][r] = __float2bfloat16(p);
        ls += p;
      }
      s_m[tid] = mx;
      s_l[tid] = ls;
      s_alpha[tid] = alpha;
    } else if (tid < 16) {
      for (int32_t r = 0; r < 16; ++r) s_p[tid][r] = __float2bfloat16(0.0f);
    }
    for (int32_t idx = tid; idx < 16 * 32; idx += 128) {
      const int32_t r = idx >> 5;
      const int32_t v = idx & 31;
      const int32_t kv_i = t0 + r;
      int32_t slot = -1;
      if (kv_i < total_kv) {
        if (kv_i < (n_groups_total << 2)) {
          const int32_t gi = kv_i >> 2;
          const int32_t g = use_sparse ? __ldg(g_list + gi) : gi;
          if (g >= 0 && g < n_complete) {
            const int32_t pb = __ldg(bt + (g >> 4));
            slot = (pb << 6) | ((g & 15) << 2) | (kv_i & 3);
          }
        } else {
          const int32_t kp = tail_base + (kv_i - (n_groups_total << 2));
          const int32_t pb = __ldg(bt + (kp >> 6));
          slot = (pb << 6) | (kp & 63);
        }
      }
      if (slot >= 0) {
        const int64_t kv_off = (static_cast<int64_t>(slot) * n_kv + kv_h) * 256;
        *reinterpret_cast<uint4*>(&s_kv[r][v << 3]) =
            __ldg(reinterpret_cast<const uint4*>(v_cache + kv_off) + v);
      } else {
        *reinterpret_cast<uint4*>(&s_kv[r][v << 3]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    // 4. All 4 warps compute P @ V for their 64-col slice (4 WMMA 16x16 tiles).
    //    Stage via s_s/s_o[warp] (rows 0..7 only).
    const int32_t d_base = warp * 64;
    const int32_t lane = tid & 31;
    wmma::load_matrix_sync(p_frag, &s_p[0][0], 16);
    __shared__ float s_pv[4][256];
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      wmma::fill_fragment(o_frag, 0.0f);
      wmma::load_matrix_sync(vb_frag, &s_kv[0][d_base + j * 16], 256);
      wmma::mma_sync(o_frag, p_frag, vb_frag, o_frag);
      wmma::store_matrix_sync(s_pv[warp], o_frag, 16, wmma::mem_row_major);
      __syncwarp();
      for (int32_t idx = lane; idx < gqa * 16; idx += 32) {
        const int32_t r = idx >> 4;
        const int32_t c = idx & 15;
        s_o[warp][r][j * 16 + c] = fmaf(s_o[warp][r][j * 16 + c], s_alpha[r], s_pv[warp][idx]);
      }
      __syncwarp();
    }
    __syncthreads();
  }

  // 5. Epilogue: normalize by 1/l and apply fused sigmoid gate!
  const int32_t d_base = warp * 64;
  const int32_t lane = tid & 31;
  for (int32_t r = 0; r < gqa; ++r) {
    const float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
    const int32_t qh = kv_h * gqa + r;
    const int64_t q_off = (static_cast<int64_t>(q_row) * n_q + qh) * 256 + d_base;
    for (int32_t c = lane; c < 64; c += 32) {
      const float g = q4_sigmoid(__bfloat162float(__ldg(gate + q_off + c)));
      out[q_off + c] = __float2bfloat16(s_o[warp][r][c] * inv_l * g);
    }
  }
}

Q4_API int32_t aiko_q4_qsa_attn_flash_gated_wmma_bf16(
    void* out, void* partial_out, void* partial_ml,
    const void* q_in, const void* gate,
    const void* k_cache, const void* v_cache,
    const void* sel_groups, const void* positions, const void* tok_seq,
    const void* block_tables, int32_t max_blocks_per_seq,
    int32_t M, int32_t n_q, int32_t n_kv, int32_t budget_groups,
    int32_t n_splits, float scale, uint64_t stream) {
  if (M <= 16 || (n_q / n_kv) > 8 || (n_q / n_kv) * 1 != 8) {
    return aiko_q4_qsa_attn_flash_gated_bf16(
        out, partial_out, partial_ml, q_in, gate, k_cache, v_cache,
        sel_groups, positions, tok_seq, block_tables, max_blocks_per_seq,
        M, n_q, n_kv, budget_groups, n_splits, scale, stream);
  }
  dim3 gp(M, n_kv);
  k_q4_qsa_flash_prefill_sparse_wmma_bf16<<<gp, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(out),
      static_cast<const __nv_bfloat16*>(q_in), static_cast<const __nv_bfloat16*>(gate),
      static_cast<const __nv_bfloat16*>(k_cache), static_cast<const __nv_bfloat16*>(v_cache),
      static_cast<const int32_t*>(sel_groups),
      static_cast<const int32_t*>(positions), static_cast<const int32_t*>(tok_seq),
      static_cast<const int32_t*>(block_tables), max_blocks_per_seq,
      n_q, n_kv, budget_groups, scale);
  return q4_check(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 17. Stage 3: SM120a CUTLASS NVFP4 Block-Scaled Grouped GEMM Helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint2 q4_quant16_nvfp4(
    const __nv_bfloat16* __restrict__ src16,
    float inv_in,
    uint8_t* __restrict__ sf_out) {
  const uint4 r0 = *reinterpret_cast<const uint4*>(src16 + 0);
  const uint4 r1 = *reinterpret_cast<const uint4*>(src16 + 8);
  const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
  const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
  float v[16];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f0 = __bfloat1622float2(p0[i]);
    const float2 f1 = __bfloat1622float2(p1[i]);
    v[i * 2 + 0] = f0.x; v[i * 2 + 1] = f0.y;
    v[8 + i * 2 + 0] = f1.x; v[8 + i * 2 + 1] = f1.y;
    amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
    amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
  }
  const float sf_f = amax * (inv_in * (1.0f / 6.0f));
  const __nv_fp8_e4m3 sf_e4m3 = __nv_fp8_e4m3(sf_f);
  *sf_out = *reinterpret_cast<const uint8_t*>(&sf_e4m3);
  const float sf_q = static_cast<float>(sf_e4m3);
  const float out_sc = (sf_q > 0.0f) ? (inv_in / sf_q) : 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] *= out_sc;
  uint2 res;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm volatile(
      "{\n"
      ".reg .b8 b0, b1, b2, b3, b4, b5, b6, b7;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %3, %2;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %5, %4;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %7, %6;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b3, %9, %8;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b4, %11, %10;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b5, %13, %12;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b6, %15, %14;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b7, %17, %16;\n"
      "mov.b32 %0, {b0, b1, b2, b3};\n"
      "mov.b32 %1, {b4, b5, b6, b7};\n"
      "}"
      : "=r"(res.x), "=r"(res.y)
      : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]),
        "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]),
        "f"(v[8]), "f"(v[9]), "f"(v[10]), "f"(v[11]),
        "f"(v[12]), "f"(v[13]), "f"(v[14]), "f"(v[15]));
#else
  res = make_uint2(0u, 0u);
#endif
  return res;
}

__device__ __forceinline__ uint2 q4_quant16_silu_mul_nvfp4(
    const __nv_bfloat16* __restrict__ g16,
    const __nv_bfloat16* __restrict__ u16,
    float inv_in,
    uint8_t* __restrict__ sf_out) {
  const uint4 gr0 = *reinterpret_cast<const uint4*>(g16 + 0);
  const uint4 gr1 = *reinterpret_cast<const uint4*>(g16 + 8);
  const uint4 ur0 = *reinterpret_cast<const uint4*>(u16 + 0);
  const uint4 ur1 = *reinterpret_cast<const uint4*>(u16 + 8);
  const __nv_bfloat162* gp0 = reinterpret_cast<const __nv_bfloat162*>(&gr0);
  const __nv_bfloat162* gp1 = reinterpret_cast<const __nv_bfloat162*>(&gr1);
  const __nv_bfloat162* up0 = reinterpret_cast<const __nv_bfloat162*>(&ur0);
  const __nv_bfloat162* up1 = reinterpret_cast<const __nv_bfloat162*>(&ur1);
  float v[16];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 gf0 = __bfloat1622float2(gp0[i]);
    const float2 uf0 = __bfloat1622float2(up0[i]);
    const float2 gf1 = __bfloat1622float2(gp1[i]);
    const float2 uf1 = __bfloat1622float2(up1[i]);
    v[i * 2 + 0] = q4_silu(gf0.x) * uf0.x;
    v[i * 2 + 1] = q4_silu(gf0.y) * uf0.y;
    v[8 + i * 2 + 0] = q4_silu(gf1.x) * uf1.x;
    v[8 + i * 2 + 1] = q4_silu(gf1.y) * uf1.y;
    amax = fmaxf(amax, fmaxf(fabsf(v[i * 2 + 0]), fabsf(v[i * 2 + 1])));
    amax = fmaxf(amax, fmaxf(fabsf(v[8 + i * 2 + 0]), fabsf(v[8 + i * 2 + 1])));
  }
  const float sf_f = amax * (inv_in * (1.0f / 6.0f));
  const __nv_fp8_e4m3 sf_e4m3 = __nv_fp8_e4m3(sf_f);
  *sf_out = *reinterpret_cast<const uint8_t*>(&sf_e4m3);
  const float sf_q = static_cast<float>(sf_e4m3);
  const float out_sc = (sf_q > 0.0f) ? (inv_in / sf_q) : 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] *= out_sc;
  uint2 res;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm volatile(
      "{\n"
      ".reg .b8 b0, b1, b2, b3, b4, b5, b6, b7;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %3, %2;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %5, %4;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %7, %6;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b3, %9, %8;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b4, %11, %10;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b5, %13, %12;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b6, %15, %14;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b7, %17, %16;\n"
      "mov.b32 %0, {b0, b1, b2, b3};\n"
      "mov.b32 %1, {b4, b5, b6, b7};\n"
      "}"
      : "=r"(res.x), "=r"(res.y)
      : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]),
        "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]),
        "f"(v[8]), "f"(v[9]), "f"(v[10]), "f"(v[11]),
        "f"(v[12]), "f"(v[13]), "f"(v[14]), "f"(v[15]));
#else
  res = make_uint2(0u, 0u);
#endif
  return res;
}

__device__ __forceinline__ int64_t q4_sf_swizzle_offset(int32_t m_idx, int32_t k_idx, int32_t num_k_tiles) {
  const int32_t m_tile = m_idx >> 7;
  const int32_t outer_m = m_idx & 31;
  const int32_t inner_m = (m_idx >> 5) & 3;
  const int32_t k_tile = k_idx >> 2;
  const int32_t inner_k = k_idx & 3;
  return ((static_cast<int64_t>(m_tile) * num_k_tiles + k_tile) << 9) |
         (outer_m << 4) | (inner_m << 2) | inner_k;
}

__global__ void __launch_bounds__(256) k_q4_moe_nvfp4_scan(
    int32_t* __restrict__ exp_off,
    int32_t* __restrict__ sf_off,
    int32_t* __restrict__ cursors,
    int32_t* __restrict__ active_ids,
    int32_t* __restrict__ prob_gu,
    int32_t* __restrict__ prob_down,
    const int32_t* __restrict__ counts,
    int32_t n_exp,
    int32_t H,
    int32_t inter) {
  if (n_exp > 256) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int32_t sum_m = 0, sum_sf = 0;
    for (int32_t e = 0; e < n_exp; ++e) {
      const int32_t c = counts[e];
      exp_off[e] = sum_m; sf_off[e] = sum_sf; cursors[e] = sum_m; active_ids[e] = e;
      prob_gu[e * 3 + 0] = c; prob_gu[e * 3 + 1] = inter; prob_gu[e * 3 + 2] = H;
      prob_down[e * 3 + 0] = c; prob_down[e * 3 + 1] = H; prob_down[e * 3 + 2] = inter;
      sum_m += c; sum_sf += (c + 127) & ~127;
    }
    exp_off[n_exp] = sum_m; sf_off[n_exp] = sum_sf;
    return;
  }
  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t c = (tid < n_exp) ? counts[tid] : 0;
  const int32_t c_sf = (c + 127) & ~127;
  int32_t im = c, isf = c_sf;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int32_t pm = __shfl_up_sync(0xffffffffu, im, off);
    const int32_t psf = __shfl_up_sync(0xffffffffu, isf, off);
    if (lane >= off) { im += pm; isf += psf; }
  }
  __shared__ int32_t s_wm[8];
  __shared__ int32_t s_wsf[8];
  if (lane == 31) {
    s_wm[warp] = im;
    s_wsf[warp] = isf;
  }
  __syncthreads();
  if (warp == 0) {
    int32_t wm = (lane < 8) ? s_wm[lane] : 0;
    int32_t wsf = (lane < 8) ? s_wsf[lane] : 0;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      const int32_t pm = __shfl_up_sync(0xffffffffu, wm, off);
      const int32_t psf = __shfl_up_sync(0xffffffffu, wsf, off);
      if (lane >= off) { wm += pm; wsf += psf; }
    }
    if (lane < 8) {
      s_wm[lane] = wm;
      s_wsf[lane] = wsf;
    }
  }
  __syncthreads();
  const int32_t base_m = (warp > 0) ? s_wm[warp - 1] : 0;
  const int32_t base_sf = (warp > 0) ? s_wsf[warp - 1] : 0;
  const int32_t excl_m = base_m + im - c;
  const int32_t excl_sf = base_sf + isf - c_sf;
  if (tid < n_exp) {
    exp_off[tid] = excl_m;
    sf_off[tid] = excl_sf;
    cursors[tid] = excl_m;
    active_ids[tid] = tid;
    const int32_t k_down = (inter < 0) ? -inter : inter;
    const int32_t n_gu = (inter < 0) ? (2 * k_down) : k_down;
    prob_gu[tid * 3 + 0] = c;
    prob_gu[tid * 3 + 1] = n_gu;
    prob_gu[tid * 3 + 2] = H;
    prob_down[tid * 3 + 0] = c;
    prob_down[tid * 3 + 1] = H;
    prob_down[tid * 3 + 2] = k_down;
    if (tid + 1 == n_exp) {
      exp_off[n_exp] = excl_m + c;
      sf_off[n_exp] = excl_sf + c_sf;
    }
  }
}

__global__ void k_q4_moe_nvfp4_scatter_ids(
    int32_t* __restrict__ sorted_tok,
    int32_t* __restrict__ sorted_exp,
    int32_t* __restrict__ inv_pos,
    int32_t* __restrict__ cursors,
    const int32_t* __restrict__ topk_ids,
    int32_t S,
    int32_t top_k) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= S) return;
  const int32_t e = topk_ids[i];
  const int32_t dst = atomicAdd(&cursors[e], 1);
  sorted_tok[dst] = i / top_k;
  sorted_exp[dst] = e;
  inv_pos[i] = dst;
}

__global__ void k_q4_moe_scatter_quant_nvfp4(
    uint8_t* __restrict__ a_fp4,
    uint8_t* __restrict__ a_sf,
    const __nv_bfloat16* __restrict__ x_bf16,
    const float* __restrict__ inv_in_gu,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_exp,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sf_off,
    int32_t S,
    int32_t H) {
  const int32_t sr = blockIdx.x;
  const int32_t tid = threadIdx.x; // 128 threads = H / 16 blocks for H=2048
  const int32_t n_blk = H >> 4;
  if (sr >= S) return;
  const int32_t e = __ldg(sorted_exp + sr);
  const int32_t tok = __ldg(sorted_tok + sr);
  const int32_t row_in_e = sr - __ldg(exp_off + e);
  const float inv_in = __ldg(inv_in_gu + e);
  const int32_t k_sf_pad = (n_blk + 3) & ~3;
  const int32_t num_k_tiles = k_sf_pad >> 2;
  uint8_t* sf_base = a_sf + static_cast<int64_t>(__ldg(sf_off + e)) * k_sf_pad;
  const __nv_bfloat16* x_row = x_bf16 + static_cast<int64_t>(tok) * H;
  uint2* fp4_row = reinterpret_cast<uint2*>(a_fp4 + static_cast<int64_t>(sr) * (H >> 1));
  for (int32_t b = tid; b < n_blk; b += blockDim.x) {
    uint8_t* sf_ptr = sf_base + q4_sf_swizzle_offset(row_in_e, b, num_k_tiles);
    fp4_row[b] = q4_quant16_nvfp4(x_row + (b << 4), inv_in, sf_ptr);
  }
}

__global__ void k_q4_moe_silu_mul_quant_nvfp4(
    uint8_t* __restrict__ h_fp4,
    uint8_t* __restrict__ h_sf,
    const __nv_bfloat16* __restrict__ g_bf16,
    const __nv_bfloat16* __restrict__ u_bf16,
    const float* __restrict__ inv_in_down,
    const int32_t* __restrict__ sorted_exp,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sf_off,
    int32_t S,
    int32_t inter) {
  const int32_t sr = blockIdx.x;
  const int32_t tid = threadIdx.x; // 32 threads = inter / 16 blocks for inter=512
  const int32_t n_blk = inter >> 4;
  if (sr >= S) return;
  const int32_t e = __ldg(sorted_exp + sr);
  const int32_t row_in_e = sr - __ldg(exp_off + e);
  const float inv_in = __ldg(inv_in_down + e);
  const int32_t k_sf_pad = (n_blk + 3) & ~3;
  const int32_t num_k_tiles = k_sf_pad >> 2;
  uint8_t* sf_base = h_sf + static_cast<int64_t>(__ldg(sf_off + e)) * k_sf_pad;
  const int64_t r_off = static_cast<int64_t>(sr) * inter;
  uint2* fp4_row = reinterpret_cast<uint2*>(h_fp4 + static_cast<int64_t>(sr) * (inter >> 1));
  for (int32_t b = tid; b < n_blk; b += blockDim.x) {
    uint8_t* sf_ptr = sf_base + q4_sf_swizzle_offset(row_in_e, b, num_k_tiles);
    fp4_row[b] = q4_quant16_silu_mul_nvfp4(g_bf16 + r_off + (b << 4), u_bf16 + r_off + (b << 4), inv_in, sf_ptr);
  }
}

__global__ void k_q4_moe_weighted_reduce_bf16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ down_bf16,
    const float* __restrict__ topk_w,
    const int32_t* __restrict__ inv_pos,
    int32_t M,
    int32_t top_k,
    int32_t H) {
  const int32_t m = blockIdx.y;
  const int32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t n_vec = H >> 3;
  if (m >= M || vi >= n_vec) return;
  float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int32_t k = 0; k < top_k; ++k) {
    const int32_t sr = __ldg(inv_pos + static_cast<int64_t>(m) * top_k + k);
    const float w = __ldg(topk_w + static_cast<int64_t>(m) * top_k + k);
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(down_bf16 + static_cast<int64_t>(sr) * H) + vi);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(p[j]);
      sum[j * 2 + 0] = fmaf(f.x, w, sum[j * 2 + 0]);
      sum[j * 2 + 1] = fmaf(f.y, w, sum[j * 2 + 1]);
    }
  }
  __nv_bfloat162 op[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    op[j] = __floats2bfloat162_rn(sum[j * 2 + 0], sum[j * 2 + 1]);
  }
  reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * H)[vi] =
      *reinterpret_cast<const uint4*>(op);
}

Q4_API int32_t aiko_q4_moe_nvfp4_meta_and_scatter_quant(
    void* a_fp4, void* a_sf, void* meta_buf,
    const void* x_bf16, const void* topk_ids, const void* inv_in_gu,
    int32_t M, int32_t n_exp, int32_t top_k, int32_t H, int32_t inter,
    uint64_t stream) {
  if (M <= 0) return 0;
  const int32_t S = M * top_k;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  int32_t* p = static_cast<int32_t*>(meta_buf);
  int32_t* counts     = p;
  int32_t* exp_off    = counts + n_exp;
  int32_t* sf_off     = exp_off + (n_exp + 1);
  int32_t* cursors    = sf_off + (n_exp + 1);
  int32_t* active_ids = cursors + n_exp;
  int32_t* prob_gu    = active_ids + n_exp;
  int32_t* prob_down  = prob_gu + 3 * n_exp;
  int32_t* sorted_tok = prob_down + 3 * n_exp;
  int32_t* sorted_exp = sorted_tok + S;
  int32_t* inv_pos    = sorted_exp + S;

  cudaMemsetAsync(counts, 0, static_cast<size_t>(n_exp) * sizeof(int32_t), st);
  k_q4_moe_count<<<(S + 255) / 256, 256, 0, st>>>(counts, static_cast<const int32_t*>(topk_ids), S);
  k_q4_moe_nvfp4_scan<<<1, 256, 0, st>>>(exp_off, sf_off, cursors, active_ids, prob_gu, prob_down, counts, n_exp, H, inter);
  k_q4_moe_nvfp4_scatter_ids<<<(S + 255) / 256, 256, 0, st>>>(
      sorted_tok, sorted_exp, inv_pos, cursors, static_cast<const int32_t*>(topk_ids), S, top_k);
  const int32_t thr = ((H >> 4) <= 128) ? 128 : 256;
  k_q4_moe_scatter_quant_nvfp4<<<S, thr, 0, st>>>(
      static_cast<uint8_t*>(a_fp4), static_cast<uint8_t*>(a_sf),
      static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const float*>(inv_in_gu),
      sorted_tok, sorted_exp, exp_off, sf_off, S, H);
  return q4_check(cudaGetLastError());
}

__device__ __forceinline__ uint2 q4_quant16_silu_mul_nvfp4_scaled(
    const __nv_bfloat16* __restrict__ g16,
    const __nv_bfloat16* __restrict__ u16,
    float u_scale,
    float inv_in,
    uint8_t* __restrict__ sf_out) {
  const uint4 gr0 = *reinterpret_cast<const uint4*>(g16 + 0);
  const uint4 gr1 = *reinterpret_cast<const uint4*>(g16 + 8);
  const uint4 ur0 = *reinterpret_cast<const uint4*>(u16 + 0);
  const uint4 ur1 = *reinterpret_cast<const uint4*>(u16 + 8);
  const __nv_bfloat162* gp0 = reinterpret_cast<const __nv_bfloat162*>(&gr0);
  const __nv_bfloat162* gp1 = reinterpret_cast<const __nv_bfloat162*>(&gr1);
  const __nv_bfloat162* up0 = reinterpret_cast<const __nv_bfloat162*>(&ur0);
  const __nv_bfloat162* up1 = reinterpret_cast<const __nv_bfloat162*>(&ur1);
  float v[16];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 gf0 = __bfloat1622float2(gp0[i]);
    const float2 uf0 = __bfloat1622float2(up0[i]);
    const float2 gf1 = __bfloat1622float2(gp1[i]);
    const float2 uf1 = __bfloat1622float2(up1[i]);
    v[i * 2 + 0] = q4_silu(gf0.x) * (uf0.x * u_scale);
    v[i * 2 + 1] = q4_silu(gf0.y) * (uf0.y * u_scale);
    v[8 + i * 2 + 0] = q4_silu(gf1.x) * (uf1.x * u_scale);
    v[8 + i * 2 + 1] = q4_silu(gf1.y) * (uf1.y * u_scale);
    amax = fmaxf(amax, fmaxf(fabsf(v[i * 2 + 0]), fabsf(v[i * 2 + 1])));
    amax = fmaxf(amax, fmaxf(fabsf(v[8 + i * 2 + 0]), fabsf(v[8 + i * 2 + 1])));
  }
  const float sf_f = amax * (inv_in * (1.0f / 6.0f));
  const __nv_fp8_e4m3 sf_e4m3 = __nv_fp8_e4m3(sf_f);
  *sf_out = *reinterpret_cast<const uint8_t*>(&sf_e4m3);
  const float sf_q = static_cast<float>(sf_e4m3);
  const float out_sc = (sf_q > 0.0f) ? (inv_in / sf_q) : 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] *= out_sc;
  uint2 res;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm volatile(
      "{\n"
      ".reg .b8 b0, b1, b2, b3, b4, b5, b6, b7;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %3, %2;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %5, %4;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %7, %6;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b3, %9, %8;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b4, %11, %10;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b5, %13, %12;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b6, %15, %14;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b7, %17, %16;\n"
      "mov.b32 %0, {b0, b1, b2, b3};\n"
      "mov.b32 %1, {b4, b5, b6, b7};\n"
      "}"
      : "=r"(res.x), "=r"(res.y)
      : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]),
        "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]),
        "f"(v[8]), "f"(v[9]), "f"(v[10]), "f"(v[11]),
        "f"(v[12]), "f"(v[13]), "f"(v[14]), "f"(v[15]));
#else
  res = make_uint2(0u, 0u);
#endif
  return res;
}

__global__ void k_q4_moe_silu_mul_quant_fused_nvfp4(
    uint8_t* __restrict__ h_fp4,
    uint8_t* __restrict__ h_sf,
    const __nv_bfloat16* __restrict__ gu_bf16, // [S, 2 * inter]
    const float* __restrict__ u_ratio,         // [n_exp] (= alpha_up / alpha_gate)
    const float* __restrict__ inv_in_down,
    const int32_t* __restrict__ sorted_exp,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sf_off,
    int32_t S,
    int32_t inter) {
  const int32_t sr = blockIdx.x;
  const int32_t tid = threadIdx.x;
  const int32_t n_blk = inter >> 4;
  if (sr >= S) return;
  const int32_t e = __ldg(sorted_exp + sr);
  const int32_t row_in_e = sr - __ldg(exp_off + e);
  const float inv_in = __ldg(inv_in_down + e);
  const float ur = __ldg(u_ratio + e);
  const int32_t k_sf_pad = (n_blk + 3) & ~3;
  const int32_t num_k_tiles = k_sf_pad >> 2;
  uint8_t* sf_base = h_sf + static_cast<int64_t>(__ldg(sf_off + e)) * k_sf_pad;
  const __nv_bfloat16* g_row = gu_bf16 + static_cast<int64_t>(sr) * (2 * inter);
  const __nv_bfloat16* u_row = g_row + inter;
  uint2* fp4_row = reinterpret_cast<uint2*>(h_fp4 + static_cast<int64_t>(sr) * (inter >> 1));
  for (int32_t b = tid; b < n_blk; b += blockDim.x) {
    uint8_t* sf_ptr = sf_base + q4_sf_swizzle_offset(row_in_e, b, num_k_tiles);
    fp4_row[b] = q4_quant16_silu_mul_nvfp4_scaled(g_row + (b << 4), u_row + (b << 4), ur, inv_in, sf_ptr);
  }
}

Q4_API int32_t aiko_q4_moe_nvfp4_silu_mul_quant_fused(
    void* h_fp4, void* h_sf,
    const void* gu_bf16, const void* u_ratio,
    const void* inv_in_down, const void* meta_buf,
    int32_t M, int32_t n_exp, int32_t top_k, int32_t inter,
    uint64_t stream) {
  if (M <= 0) return 0;
  const int32_t S = M * top_k;
  const int32_t* p = static_cast<const int32_t*>(meta_buf);
  const int32_t* exp_off    = p + n_exp;
  const int32_t* sf_off     = exp_off + (n_exp + 1);
  const int32_t* sorted_exp = sf_off + (n_exp + 1) + 8 * n_exp + S;
  const int32_t thr = ((inter >> 4) <= 32) ? 32 : 64;
  k_q4_moe_silu_mul_quant_fused_nvfp4<<<S, thr, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<uint8_t*>(h_fp4), static_cast<uint8_t*>(h_sf),
      static_cast<const __nv_bfloat16*>(gu_bf16), static_cast<const float*>(u_ratio),
      static_cast<const float*>(inv_in_down), sorted_exp, exp_off, sf_off, S, inter);
  return q4_check(cudaGetLastError());
}

Q4_API int32_t aiko_q4_moe_nvfp4_silu_mul_quant(
    void* h_fp4, void* h_sf,
    const void* g_bf16, const void* u_bf16,
    const void* inv_in_down, const void* meta_buf,
    int32_t M, int32_t n_exp, int32_t top_k, int32_t inter,
    uint64_t stream) {
  if (M <= 0) return 0;
  const int32_t S = M * top_k;
  const int32_t* p = static_cast<const int32_t*>(meta_buf);
  const int32_t* exp_off    = p + n_exp;
  const int32_t* sf_off     = exp_off + (n_exp + 1);
  const int32_t* sorted_exp = sf_off + (n_exp + 1) + 8 * n_exp + S;
  const int32_t thr = ((inter >> 4) <= 32) ? 32 : 64;
  k_q4_moe_silu_mul_quant_nvfp4<<<S, thr, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<uint8_t*>(h_fp4), static_cast<uint8_t*>(h_sf),
      static_cast<const __nv_bfloat16*>(g_bf16), static_cast<const __nv_bfloat16*>(u_bf16),
      static_cast<const float*>(inv_in_down), sorted_exp, exp_off, sf_off, S, inter);
  return q4_check(cudaGetLastError());
}

Q4_API int32_t aiko_q4_moe_nvfp4_weighted_reduce_bf16(
    void* out_bf16, const void* down_bf16, const void* topk_w, const void* meta_buf,
    int32_t M, int32_t n_exp, int32_t top_k, int32_t H,
    uint64_t stream) {
  if (M <= 0) return 0;
  const int32_t S = M * top_k;
  const int32_t* p = static_cast<const int32_t*>(meta_buf);
  const int32_t* inv_pos = p + 11 * n_exp + 2 + 2 * S;
  dim3 gr(((H >> 3) + 127) / 128, M);
  k_q4_moe_weighted_reduce_bf16<<<gr, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(out_bf16), static_cast<const __nv_bfloat16*>(down_bf16),
      static_cast<const float*>(topk_w), inv_pos, M, top_k, H);
  return q4_check(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 18. Stage 4: Fused mHC Tensor-Core Up+PreGated & Cross-Block Inject+RMSNorm
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_q4_mhc_up_pre_gated_mma_bf16(
    __nv_bfloat16* __restrict__ mixed,        // [M, H] BF16
    const __nv_bfloat16* __restrict__ r_norm, // [M, hc * H] BF16
    const __nv_bfloat16* __restrict__ hc_lo,  // [M, 256] BF16
    const __nv_bfloat16* __restrict__ w_up,   // [hc * H, 256] BF16
    int32_t M,
    int32_t H,
    float inv_hc) {
  const int32_t d0 = blockIdx.x * 64;
  const int32_t m0 = blockIdx.y * 64;
  if (d0 >= H || m0 >= M) return;
  const int32_t m_valid = (M - m0 < 64) ? (M - m0) : 64;
  const int32_t tid = threadIdx.x; // 128 (4 warps)
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid_g = lane & 3;
  const int32_t wm0 = warp * 16;

  __shared__ __align__(16) __nv_bfloat16 sA[64][264]; // 33,792 B
  __shared__ __align__(16) __nv_bfloat16 sB[64][72];  //  9,216 B (total 42 KiB)

  // Stage hc_lo [m0..+64, 0..255] once per CTA (reused across all 4 hyper-streams!).
  for (int32_t idx = tid; idx < 64 * 32; idx += 128) {
    const int32_t r = idx >> 5;
    const int32_t c8 = idx & 31;
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (r < m_valid) {
      val = __ldg(reinterpret_cast<const uint4*>(
          hc_lo + static_cast<int64_t>(m0 + r) * 256) + c8);
    }
    *reinterpret_cast<uint4*>(&sA[r][c8 * 8]) = val;
  }
  __syncthreads();

  float out_acc[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    out_acc[nt][0] = 0.0f; out_acc[nt][1] = 0.0f;
    out_acc[nt][2] = 0.0f; out_acc[nt][3] = 0.0f;
  }

  const int32_t r0 = wm0 + gid;
  const int32_t r1 = r0 + 8;
  const int32_t mr0 = m0 + r0;
  const int32_t mr1 = m0 + r1;

  for (int32_t c = 0; c < 4; ++c) {
    float g_acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      g_acc[nt][0] = 0.0f; g_acc[nt][1] = 0.0f;
      g_acc[nt][2] = 0.0f; g_acc[nt][3] = 0.0f;
    }
    const __nv_bfloat16* w_base = w_up + (static_cast<int64_t>(c) * H + d0) * 256;
    for (int32_t k0 = 0; k0 < 256; k0 += 64) {
      for (int32_t idx = tid; idx < 64 * 8; idx += 128) {
        const int32_t rn = idx >> 3;
        const int32_t c8 = idx & 7;
        *reinterpret_cast<uint4*>(&sB[rn][c8 * 8]) =
            __ldg(reinterpret_cast<const uint4*>(w_base + rn * 256 + k0) + c8);
      }
      __syncthreads();
#pragma unroll
      for (int32_t kk = 0; kk < 64; kk += 16) {
        const int32_t ak = k0 + kk;
        uint32_t af[4];
        af[0] = *reinterpret_cast<const uint32_t*>(&sA[r0][ak + tid_g * 2]);
        af[1] = *reinterpret_cast<const uint32_t*>(&sA[r1][ak + tid_g * 2]);
        af[2] = *reinterpret_cast<const uint32_t*>(&sA[r0][ak + 8 + tid_g * 2]);
        af[3] = *reinterpret_cast<const uint32_t*>(&sA[r1][ak + 8 + tid_g * 2]);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int32_t bn = nt * 8 + gid;
          uint32_t bf[2];
          bf[0] = *reinterpret_cast<const uint32_t*>(&sB[bn][kk + tid_g * 2]);
          bf[1] = *reinterpret_cast<const uint32_t*>(&sB[bn][kk + 8 + tid_g * 2]);
          q4_mma_m16n8k16_bf16(g_acc[nt], af, bf, g_acc[nt]);
        }
      }
      __syncthreads();
    }
    // Coalesced 128B-cacheline uint4 staging of r_norm [m0..+64, c, d0..+64] into sB!
    for (int32_t idx = tid; idx < 64 * 8; idx += 128) {
      const int32_t rm = idx >> 3;
      const int32_t c8 = idx & 7;
      uint4 rv = make_uint4(0u, 0u, 0u, 0u);
      if (rm < m_valid) {
        rv = __ldg(reinterpret_cast<const uint4*>(
            r_norm + (static_cast<int64_t>(m0 + rm) * 4 + c) * H + d0) + c8);
      }
      *reinterpret_cast<uint4*>(&sB[rm][c8 * 8]) = rv;
    }
    __syncthreads();
    if (mr0 < M) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int32_t col = nt * 8 + tid_g * 2;
        const float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sB[r0][col]));
        const float g0 = __bfloat162float(__float2bfloat16_rn(g_acc[nt][0]));
        const float g1 = __bfloat162float(__float2bfloat16_rn(g_acc[nt][1]));
        out_acc[nt][0] = fmaf(fx.x, q4_sigmoid(g0), out_acc[nt][0]);
        out_acc[nt][1] = fmaf(fx.y, q4_sigmoid(g1), out_acc[nt][1]);
      }
    }
    if (mr1 < M) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int32_t col = nt * 8 + tid_g * 2;
        const float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sB[r1][col]));
        const float g2 = __bfloat162float(__float2bfloat16_rn(g_acc[nt][2]));
        const float g3 = __bfloat162float(__float2bfloat16_rn(g_acc[nt][3]));
        out_acc[nt][2] = fmaf(fx.x, q4_sigmoid(g2), out_acc[nt][2]);
        out_acc[nt][3] = fmaf(fx.y, q4_sigmoid(g3), out_acc[nt][3]);
      }
    }
    __syncthreads();
  }

  // Coalesced uint4 writeout of mixed [m0..+64, d0..+64] via sB!
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int32_t col = nt * 8 + tid_g * 2;
    *reinterpret_cast<__nv_bfloat162*>(&sB[r0][col]) =
        __floats2bfloat162_rn(out_acc[nt][0] * inv_hc, out_acc[nt][1] * inv_hc);
    *reinterpret_cast<__nv_bfloat162*>(&sB[r1][col]) =
        __floats2bfloat162_rn(out_acc[nt][2] * inv_hc, out_acc[nt][3] * inv_hc);
  }
  __syncthreads();
  for (int32_t idx = tid; idx < 64 * 8; idx += 128) {
    const int32_t rm = idx >> 3;
    const int32_t c8 = idx & 7;
    if (rm < m_valid) {
      reinterpret_cast<uint4*>(mixed + static_cast<int64_t>(m0 + rm) * H + d0)[c8] =
          *reinterpret_cast<const uint4*>(&sB[rm][c8 * 8]);
    }
  }
}

// Small/Medium-M (1 < M <= 128) Tensor-Core Fused mHC Up + PreGated (256 * ceil(M/16) CTAs saturating
// all 188 SMs, 4 warps = 4 hyper-streams in parallel, 15 KiB SMEM -> max occupancy, zero hc_gate DRAM traffic!).
__global__ void __launch_bounds__(128) k_q4_mhc_up_pre_gated_mma_smallm_bf16(
    __nv_bfloat16* __restrict__ mixed,        // [M, H] BF16
    const __nv_bfloat16* __restrict__ r_norm, // [M, 4 * H] BF16
    const __nv_bfloat16* __restrict__ hc_lo,  // [M, 256] BF16
    const __nv_bfloat16* __restrict__ w_up,   // [4 * H, 256] BF16
    int32_t M,
    int32_t H,
    float inv_hc) {
  const int32_t d0 = blockIdx.x * 8;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * 16;
  const int32_t m_rem = min(16, M - m_base);
  if (d0 >= H || m_rem <= 0) return;
  const int32_t tid = threadIdx.x; // 128 (4 warps: warp c handles hyper-stream c!)
  const int32_t c = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid_g = lane & 3;

  __shared__ __align__(16) __nv_bfloat16 sA[16][264];    // 8,448 B
  __shared__ __align__(16) __nv_bfloat16 sB[4][8][72];   // 4,608 B
  __shared__ float sOut[4][16][8];                       // 2,048 B

  for (int32_t idx = tid; idx < 16 * 32; idx += 128) {
    const int32_t r = idx >> 5;
    const int32_t c8 = idx & 31;
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (r < m_rem) {
      val = __ldg(reinterpret_cast<const uint4*>(
          hc_lo + static_cast<int64_t>(m_base + r) * 256) + c8);
    }
    *reinterpret_cast<uint4*>(&sA[r][c8 * 8]) = val;
  }
  __syncthreads();

  float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const __nv_bfloat16* w_base = w_up + (static_cast<int64_t>(c) * H + d0) * 256;
  const int32_t r0 = gid;
  const int32_t r1 = gid + 8;

  for (int32_t k0 = 0; k0 < 256; k0 += 64) {
    // 32 lanes load 8 rows x 8 uint4 = 64 uint4 (2 loads/lane!)
    for (int32_t idx = lane; idx < 64; idx += 32) {
      const int32_t rn = idx >> 3;
      const int32_t c8 = idx & 7;
      *reinterpret_cast<uint4*>(&sB[c][rn][c8 * 8]) =
          __ldg(reinterpret_cast<const uint4*>(w_base + rn * 256 + k0) + c8);
    }
    __syncwarp();
#pragma unroll
    for (int32_t kk = 0; kk < 64; kk += 16) {
      const int32_t ak = k0 + kk;
      uint32_t af[4];
      af[0] = *reinterpret_cast<const uint32_t*>(&sA[r0][ak + tid_g * 2]);
      af[1] = *reinterpret_cast<const uint32_t*>(&sA[r1][ak + tid_g * 2]);
      af[2] = *reinterpret_cast<const uint32_t*>(&sA[r0][ak + 8 + tid_g * 2]);
      af[3] = *reinterpret_cast<const uint32_t*>(&sA[r1][ak + 8 + tid_g * 2]);
      uint32_t bf[2];
      bf[0] = *reinterpret_cast<const uint32_t*>(&sB[c][gid][kk + tid_g * 2]);
      bf[1] = *reinterpret_cast<const uint32_t*>(&sB[c][gid][kk + 8 + tid_g * 2]);
      q4_mma_m16n8k16_bf16(g_acc, af, bf, g_acc);
    }
    __syncwarp();
  }

  const int32_t col = tid_g * 2;
  if (r0 < m_rem) {
    const __nv_bfloat162 rx0 = *reinterpret_cast<const __nv_bfloat162*>(
        r_norm + (static_cast<int64_t>(m_base + r0) * 4 + c) * H + d0 + col);
    const float2 fx0 = __bfloat1622float2(rx0);
    sOut[c][r0][col + 0] = fx0.x * q4_sigmoid(__bfloat162float(__float2bfloat16_rn(g_acc[0])));
    sOut[c][r0][col + 1] = fx0.y * q4_sigmoid(__bfloat162float(__float2bfloat16_rn(g_acc[1])));
  }
  if (r1 < m_rem) {
    const __nv_bfloat162 rx1 = *reinterpret_cast<const __nv_bfloat162*>(
        r_norm + (static_cast<int64_t>(m_base + r1) * 4 + c) * H + d0 + col);
    const float2 fx1 = __bfloat1622float2(rx1);
    sOut[c][r1][col + 0] = fx1.x * q4_sigmoid(__bfloat162float(__float2bfloat16_rn(g_acc[2])));
    sOut[c][r1][col + 1] = fx1.y * q4_sigmoid(__bfloat162float(__float2bfloat16_rn(g_acc[3])));
  }
  __syncthreads();

  const int32_t total_out = m_rem * 8;
  for (int32_t idx = tid; idx < total_out; idx += 128) {
    const int32_t rm = idx >> 3;
    const int32_t dc = idx & 7;
    const float sum = (sOut[0][rm][dc] + sOut[1][rm][dc]) + (sOut[2][rm][dc] + sOut[3][rm][dc]);
    mixed[static_cast<int64_t>(m_base + rm) * H + d0 + dc] = __float2bfloat16_rn(sum * inv_hc);
  }
}

Q4_API int32_t aiko_q4_mhc_up_pre_gated_mma_bf16(
    void* mixed, const void* r_norm, const void* hc_lo, const void* w_up,
    int32_t M, int32_t H, int32_t hc, int32_t hc_lr, uint64_t stream) {
  if (M <= 0) return 0;
  if (hc != 4 || hc_lr != 256 || (H & 63) != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  if (M <= 128) {
    dim3 g_sm(H / 8, (M + 15) / 16);
    k_q4_mhc_up_pre_gated_mma_smallm_bf16<<<g_sm, 128, 0, st>>>(
        static_cast<__nv_bfloat16*>(mixed),
        static_cast<const __nv_bfloat16*>(r_norm),
        static_cast<const __nv_bfloat16*>(hc_lo),
        static_cast<const __nv_bfloat16*>(w_up),
        M, H, 1.0f / static_cast<float>(hc));
    return q4_check(cudaGetLastError());
  }
  dim3 grid(H / 64, (M + 63) / 64);
  k_q4_mhc_up_pre_gated_mma_bf16<<<grid, 128, 0, st>>>(
      static_cast<__nv_bfloat16*>(mixed),
      static_cast<const __nv_bfloat16*>(r_norm),
      static_cast<const __nv_bfloat16*>(hc_lo),
      static_cast<const __nv_bfloat16*>(w_up),
      M, H, 1.0f / static_cast<float>(hc));
  return q4_check(cudaGetLastError());
}

__global__ void __launch_bounds__(256) k_q4_mhc_post_inject_rms_norm_2048_bf16(
    __nv_bfloat16* r_out,
    __nv_bfloat16* __restrict__ r_norm_out,
    const __nv_bfloat16* r_in,
    const __nv_bfloat16* __restrict__ block_out,
    const __nv_bfloat16* __restrict__ inject,
    const __nv_bfloat16* __restrict__ norm_w,
    int32_t rows,
    int32_t hc,
    float inv_hc,
    float eps) {
  const int32_t c = blockIdx.x;
  const int32_t row = blockIdx.y;
  if (row >= rows || c >= hc) return;
  const int32_t tid = threadIdx.x; // 0..255 -> 256 * 8 = 2048 BF16!
  const int64_t off = (static_cast<int64_t>(row) * hc + c) * 2048;
  const int64_t woff = static_cast<int64_t>(c) * 2048;

  const uint4 br = __ldg(reinterpret_cast<const uint4*>(block_out + static_cast<int64_t>(row) * 2048) + tid);
  const uint4 ir = reinterpret_cast<const uint4*>(r_in + off)[tid];
  const float w = 2.0f * q4_sigmoid(__bfloat162float(__ldg(inject + static_cast<int64_t>(row) * hc + c)) * inv_hc);
  const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&br);
  const __nv_bfloat162* ip = reinterpret_cast<const __nv_bfloat162*>(&ir);
  __nv_bfloat162 op[4];
  float fx[8];
  float sq = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 fb = __bfloat1622float2(bp[j]);
    const float2 fi = __bfloat1622float2(ip[j]);
    op[j] = __floats2bfloat162_rn(fmaf(fb.x, w, fi.x), fmaf(fb.y, w, fi.y));
    const float2 fr = __bfloat1622float2(op[j]);
    fx[j * 2 + 0] = fr.x;
    fx[j * 2 + 1] = fr.y;
    sq = fmaf(fr.x, fr.x, fmaf(fr.y, fr.y, sq));
  }
  reinterpret_cast<uint4*>(r_out + off)[tid] = *reinterpret_cast<const uint4*>(op);

  __shared__ float smem[8];
  const float ws = q4_warp_sum(sq);
  if ((tid & 31) == 0) smem[tid >> 5] = ws;
  __syncthreads();
  float tot = (tid < 8) ? smem[tid] : 0.0f;
  if (tid < 32) {
    tot = q4_warp_sum(tot);
    if (tid == 0) smem[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
  }
  __syncthreads();
  const float inv = smem[0];
  const uint4 wr = __ldg(reinterpret_cast<const uint4*>(norm_w + woff) + tid);
  const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wr);
  __nv_bfloat162 np[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 fw = __bfloat1622float2(wp[j]);
    np[j] = __floats2bfloat162_rn(
        fx[j * 2 + 0] * inv * (1.0f + fw.x),
        fx[j * 2 + 1] * inv * (1.0f + fw.y));
  }
  reinterpret_cast<uint4*>(r_norm_out + off)[tid] = *reinterpret_cast<const uint4*>(np);
}

__global__ void __launch_bounds__(256) k_q4_add_shared_mhc_inject_rms_norm_2048_bf16(
    __nv_bfloat16* r_out,
    __nv_bfloat16* __restrict__ r_norm_out,
    const __nv_bfloat16* r_in,
    const __nv_bfloat16* __restrict__ routed,
    const __nv_bfloat16* __restrict__ shared,
    const __nv_bfloat16* __restrict__ gate_logit,
    const __nv_bfloat16* __restrict__ inject,
    const __nv_bfloat16* __restrict__ norm_w,
    int32_t rows,
    int32_t hc,
    float inv_hc,
    float eps) {
  const int32_t c = blockIdx.x;
  const int32_t row = blockIdx.y;
  if (row >= rows || c >= hc) return;
  const int32_t tid = threadIdx.x; // 0..255 -> 256 * 8 = 2048 BF16!
  const int64_t off = (static_cast<int64_t>(row) * hc + c) * 2048;
  const int64_t woff = static_cast<int64_t>(c) * 2048;

  const float sg = q4_sigmoid(__bfloat162float(__ldg(gate_logit + row)));
  const float w = 2.0f * q4_sigmoid(__bfloat162float(__ldg(inject + static_cast<int64_t>(row) * hc + c)) * inv_hc);
  const uint4 rr = __ldg(reinterpret_cast<const uint4*>(routed + static_cast<int64_t>(row) * 2048) + tid);
  const uint4 sr = __ldg(reinterpret_cast<const uint4*>(shared + static_cast<int64_t>(row) * 2048) + tid);
  const uint4 ir = reinterpret_cast<const uint4*>(r_in + off)[tid];
  const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&rr);
  const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sr);
  const __nv_bfloat162* ip = reinterpret_cast<const __nv_bfloat162*>(&ir);
  __nv_bfloat162 op[4];
  float fx[8];
  float sq = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 fr = __bfloat1622float2(rp[j]);
    const float2 fs = __bfloat1622float2(sp[j]);
    const float2 fi = __bfloat1622float2(ip[j]);
    const float bx = fmaf(fs.x, sg, fr.x);
    const float by = fmaf(fs.y, sg, fr.y);
    op[j] = __floats2bfloat162_rn(fmaf(bx, w, fi.x), fmaf(by, w, fi.y));
    const float2 fv = __bfloat1622float2(op[j]);
    fx[j * 2 + 0] = fv.x;
    fx[j * 2 + 1] = fv.y;
    sq = fmaf(fv.x, fv.x, fmaf(fv.y, fv.y, sq));
  }
  reinterpret_cast<uint4*>(r_out + off)[tid] = *reinterpret_cast<const uint4*>(op);

  __shared__ float smem[8];
  const float ws = q4_warp_sum(sq);
  if ((tid & 31) == 0) smem[tid >> 5] = ws;
  __syncthreads();
  float tot = (tid < 8) ? smem[tid] : 0.0f;
  if (tid < 32) {
    tot = q4_warp_sum(tot);
    if (tid == 0) smem[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
  }
  __syncthreads();
  const float inv = smem[0];
  const uint4 wr = __ldg(reinterpret_cast<const uint4*>(norm_w + woff) + tid);
  const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wr);
  __nv_bfloat162 np[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 fw = __bfloat1622float2(wp[j]);
    np[j] = __floats2bfloat162_rn(
        fx[j * 2 + 0] * inv * (1.0f + fw.x),
        fx[j * 2 + 1] * inv * (1.0f + fw.y));
  }
  reinterpret_cast<uint4*>(r_norm_out + off)[tid] = *reinterpret_cast<const uint4*>(np);
}

Q4_API int32_t aiko_q4_mhc_post_inject_rms_norm_bf16(
    void* r_out, void* r_norm_out, const void* r_in, const void* block_out,
    const void* inject, const void* norm_w,
    int32_t rows, int32_t n_embd, int32_t hc, float eps, uint64_t stream) {
  if (rows <= 0) return 0;
  if (n_embd == 2048 && rows <= 65535) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    dim3 g(hc, rows);
    k_q4_mhc_post_inject_rms_norm_2048_bf16<<<g, 256, 0, st>>>(
        static_cast<__nv_bfloat16*>(r_out), static_cast<__nv_bfloat16*>(r_norm_out),
        static_cast<const __nv_bfloat16*>(r_in), static_cast<const __nv_bfloat16*>(block_out),
        static_cast<const __nv_bfloat16*>(inject), static_cast<const __nv_bfloat16*>(norm_w),
        rows, hc, 1.0f / static_cast<float>(hc), eps);
    return q4_check(cudaGetLastError());
  }
  int32_t rc = aiko_q4_mhc_post_inject_bf16(r_out, r_in, block_out, inject, rows, n_embd, hc, stream);
  if (rc != 0) return rc;
  return aiko_q4_mhc_rms_norm_bf16(r_norm_out, r_out, norm_w, rows, n_embd * hc, eps, stream);
}

Q4_API int32_t aiko_q4_add_shared_mhc_inject_rms_norm_bf16(
    void* r_out, void* r_norm_out, const void* r_in, const void* routed,
    const void* shared, const void* gate_logit, const void* inject, const void* norm_w,
    int32_t rows, int32_t n_embd, int32_t hc, float eps, uint64_t stream) {
  if (rows <= 0) return 0;
  if (n_embd == 2048 && rows <= 65535) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    dim3 g(hc, rows);
    k_q4_add_shared_mhc_inject_rms_norm_2048_bf16<<<g, 256, 0, st>>>(
        static_cast<__nv_bfloat16*>(r_out), static_cast<__nv_bfloat16*>(r_norm_out),
        static_cast<const __nv_bfloat16*>(r_in), static_cast<const __nv_bfloat16*>(routed),
        static_cast<const __nv_bfloat16*>(shared), static_cast<const __nv_bfloat16*>(gate_logit),
        static_cast<const __nv_bfloat16*>(inject), static_cast<const __nv_bfloat16*>(norm_w),
        rows, hc, 1.0f / static_cast<float>(hc), eps);
    return q4_check(cudaGetLastError());
  }
  int32_t rc = aiko_q4_add_shared_mhc_inject_bf16(r_out, r_in, routed, shared, gate_logit, inject, rows, n_embd, hc, stream);
  if (rc != 0) return rc;
  return aiko_q4_mhc_rms_norm_bf16(r_norm_out, r_out, norm_w, rows, n_embd * hc, eps, stream);
}

// ---------------------------------------------------------------------------
// Deterministic Split-K (K_SPLITS=8) Tensor-Core BF16 mHC Down+Inject+SiLU
// For 2 <= M <= 16 (DFlash-2 verify M=8 & small-batch decode):
// 264 CTAs on 188 SMs, 13.8 KB SMEM, zero atomics, fused SiLU/split epilogue!
// ---------------------------------------------------------------------------
static constexpr int32_t Q4_MHC_DI_KSPLITS = 8;

__global__ void __launch_bounds__(128) k_q4_mhc_di_splitk_mma_bf16(
    float* __restrict__ partial,              // [K_SPLITS, M, total_n] FP32
    const __nv_bfloat16* __restrict__ r_norm, // [M, K] BF16
    const __nv_bfloat16* __restrict__ w_di,   // [total_n, K] BF16
    int32_t M,
    int32_t total_n,
    int32_t K) {
  const int32_t n0 = blockIdx.x * 8;
  const int32_t ks = blockIdx.y;
  const int32_t m_base = static_cast<int32_t>(blockIdx.z) * 16;
  const int32_t m_rem = min(16, M - m_base);
  if (n0 >= total_n || ks >= Q4_MHC_DI_KSPLITS || m_rem <= 0) return;
  const int32_t tid = threadIdx.x; // 128 (4 warps split K_per_split)
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid_g = lane & 3;

  __shared__ __align__(16) __nv_bfloat16 sA[4][16][72]; // 9,216 B
  __shared__ __align__(16) __nv_bfloat16 sB[4][8][72];  // 4,608 B
  __shared__ float sRed[4][16][8];                      // 2,048 B

  const int32_t k_per_split = K / Q4_MHC_DI_KSPLITS;    // 1024 for K=8192
  const int32_t k_per_warp = k_per_split >> 2;          // 256
  const int32_t kw0 = ks * k_per_split + warp * k_per_warp;
  const int32_t kw1 = kw0 + k_per_warp;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int32_t r0 = gid;
  const int32_t r1 = gid + 8;

  for (int32_t k0 = kw0; k0 < kw1; k0 += 64) {
    // 32 lanes load 16 rows x 8 uint4 = 128 uint4 (4 loads/lane)
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      const int32_t idx = i * 32 + lane;
      const int32_t rm = idx >> 3;
      const int32_t c8 = idx & 7;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (rm < m_rem) {
        val = __ldg(reinterpret_cast<const uint4*>(
            r_norm + static_cast<int64_t>(m_base + rm) * K + k0) + c8);
      }
      *reinterpret_cast<uint4*>(&sA[warp][rm][c8 * 8]) = val;
    }
    // 32 lanes load 8 rows x 8 uint4 = 64 uint4 (2 loads/lane)
#pragma unroll
    for (int32_t i = 0; i < 2; ++i) {
      const int32_t idx = i * 32 + lane;
      const int32_t rn = idx >> 3;
      const int32_t c8 = idx & 7;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (n0 + rn < total_n) {
        val = __ldg(reinterpret_cast<const uint4*>(
            w_di + static_cast<int64_t>(n0 + rn) * K + k0) + c8);
      }
      *reinterpret_cast<uint4*>(&sB[warp][rn][c8 * 8]) = val;
    }
    __syncwarp();
#pragma unroll
    for (int32_t kk = 0; kk < 64; kk += 16) {
      uint32_t af[4];
      af[0] = *reinterpret_cast<const uint32_t*>(&sA[warp][r0][kk + tid_g * 2]);
      af[1] = *reinterpret_cast<const uint32_t*>(&sA[warp][r1][kk + tid_g * 2]);
      af[2] = *reinterpret_cast<const uint32_t*>(&sA[warp][r0][kk + 8 + tid_g * 2]);
      af[3] = *reinterpret_cast<const uint32_t*>(&sA[warp][r1][kk + 8 + tid_g * 2]);
      uint32_t bf[2];
      bf[0] = *reinterpret_cast<const uint32_t*>(&sB[warp][gid][kk + tid_g * 2]);
      bf[1] = *reinterpret_cast<const uint32_t*>(&sB[warp][gid][kk + 8 + tid_g * 2]);
      q4_mma_m16n8k16_bf16(acc, af, bf, acc);
    }
    __syncwarp();
  }

  const int32_t col = tid_g * 2;
  sRed[warp][r0][col + 0] = acc[0];
  sRed[warp][r0][col + 1] = acc[1];
  sRed[warp][r1][col + 0] = acc[2];
  sRed[warp][r1][col + 1] = acc[3];
  __syncthreads();

  const int32_t total_out = m_rem * 8;
  for (int32_t idx = tid; idx < total_out; idx += 128) {
    const int32_t rm = idx >> 3;
    const int32_t dc = idx & 7;
    if (n0 + dc < total_n) {
      const float sum = (sRed[0][rm][dc] + sRed[1][rm][dc]) + (sRed[2][rm][dc] + sRed[3][rm][dc]);
      partial[(static_cast<int64_t>(ks) * M + (m_base + rm)) * total_n + (n0 + dc)] = sum;
    }
  }
}

__global__ void __launch_bounds__(288) k_q4_mhc_di_splitk_epilogue_bf16(
    __nv_bfloat16* __restrict__ hc_lo,
    __nv_bfloat16* __restrict__ hc_inject,
    const float* __restrict__ partial,
    int32_t M,
    int32_t hc_lr,
    int32_t hc,
    int32_t total_n,
    float inv_hc) {
  const int32_t m = blockIdx.x;
  const int32_t col = threadIdx.x;
  if (m >= M || col >= total_n) return;
  float sum = 0.0f;
#pragma unroll
  for (int32_t ks = 0; ks < Q4_MHC_DI_KSPLITS; ++ks) {
    sum += partial[(static_cast<int64_t>(ks) * M + m) * total_n + col];
  }
  if (col < hc_lr) {
    hc_lo[static_cast<int64_t>(m) * hc_lr + col] = __float2bfloat16_rn(q4_silu(sum * inv_hc));
  } else if (hc_inject != nullptr) {
    hc_inject[static_cast<int64_t>(m) * hc + (col - hc_lr)] = __float2bfloat16_rn(sum);
  }
}

Q4_API int32_t aiko_q4_mhc_down_inject_silu_mma_bf16(
    void* hc_lo, void* hc_inject, void* partial_ws,
    const void* r_norm, const void* w_di,
    int32_t M, int32_t hc_lr, int32_t hc, int32_t K, uint64_t stream) {
  if (M <= 0 || M > 128 || (K & 2047) != 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const int32_t total_n = (hc_inject != nullptr) ? (hc_lr + hc) : hc_lr;
  if (total_n > 288) return static_cast<int32_t>(cudaErrorInvalidValue);
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  dim3 g1((total_n + 7) / 8, Q4_MHC_DI_KSPLITS, (M + 15) / 16);
  k_q4_mhc_di_splitk_mma_bf16<<<g1, 128, 0, st>>>(
      static_cast<float*>(partial_ws),
      static_cast<const __nv_bfloat16*>(r_norm),
      static_cast<const __nv_bfloat16*>(w_di),
      M, total_n, K);
  cudaError_t e1 = cudaGetLastError();
  if (e1 != cudaSuccess) return static_cast<int32_t>(e1);
  k_q4_mhc_di_splitk_epilogue_bf16<<<M, 288, 0, st>>>(
      static_cast<__nv_bfloat16*>(hc_lo),
      static_cast<__nv_bfloat16*>(hc_inject),
      static_cast<const float*>(partial_ws),
      M, hc_lr, hc, total_n, 1.0f / static_cast<float>(hc));
  return q4_check(cudaGetLastError());
}

} // extern "C"
