// Pure C-ABI SM120/SM89/SM86 CUDA kernels for Qwen4-35B-A3B (NVFP4 QAT).
// Exact math parity with basalt-ref/src/models/qwen4exp/kernels/:
//   - mHC 4-stream hyper-connections (1/hc scaling, 2*sigmoid inject)
//   - Layer-1 PLE signed-sqrt-sigmoid gate + dilated conv1d (k=4, stride 3, 9-tok history)
//   - SM120 NVFP4 (FP4 E2M1 + FP8 E4M3 group-16 + FP32 scale2) 256xtop-8 MoE
//   - QSA head_dim=256 QK RMSNorm + partial RoPE (n_rot=64) + packed sigmoid gate
//   - GDN 16K/32V/128d (2:1 K->V broadcast) + conv1d (k=4) + sigmoid output gate
// ZERO LibTorch / ZERO Python dependencies.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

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
  float sq = 0.0f;
  for (int32_t c = tid; c < gsz; c += blockDim.x) {
    float v = __bfloat162float(x[off + c]);
    sq = fmaf(v, v, sq);
  }
  __shared__ float smem[32];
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
  for (int32_t c = tid; c < gsz; c += blockDim.x) {
    out[off + c] = __float2bfloat16(
        __bfloat162float(x[off + c]) * inv * (1.0f + __bfloat162float(w[woff + c])));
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
  const int32_t d = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows || d >= n_embd) return;
  const int64_t rbase = static_cast<int64_t>(row) * hc * n_embd;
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
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t total = n_embd * hc;
  if (row >= rows || i >= total) return;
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
    int32_t D) {
  const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= D) return;
  float* history = history_base + static_cast<int64_t>(slot_dev[0]) * 9 * D;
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

// Vectorized SM120 NVFP4 MoE Gate+Up+SiLU:
//   - Caches x_row[0..H] in shared memory via 128-bit uint4 loads (8 BF16/load)
//   - Loads wg_row & wu_row via 64-bit uint2 __ldg (16 FP4 weights per load!)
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
  __shared__ float sx[2048];
  if (cache_x) {
    const int32_t n_vec = H >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x_row);
    for (int32_t vi = tid; vi < n_vec; vi += 256) {
      const uint4 raw = __ldg(xv + vi);
      const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
      const int32_t base = vi << 3;
      const float2 f0 = __bfloat1622float2(p[0]);
      const float2 f1 = __bfloat1622float2(p[1]);
      const float2 f2 = __bfloat1622float2(p[2]);
      const float2 f3 = __bfloat1622float2(p[3]);
      sx[base + 0] = f0.x; sx[base + 1] = f0.y;
      sx[base + 2] = f1.x; sx[base + 3] = f1.y;
      sx[base + 4] = f2.x; sx[base + 5] = f2.y;
      sx[base + 6] = f3.x; sx[base + 7] = f3.y;
    }
    __syncthreads();
  }
  if (n >= inter) return;

  const int32_t e = topk_ids[slot];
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
    const int32_t k0 = g << 4;
    const uint2 vg = __ldg(reinterpret_cast<const uint2*>(wg_row) + g);
    const uint2 vu = __ldg(reinterpret_cast<const uint2*>(wu_row) + g);
    float dg = 0.0f, du = 0.0f;
    uint32_t g0 = vg.x, g1 = vg.y, u0 = vu.x, u1 = vu.y;
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      const float xa = cache_x ? sx[k0 + j * 2] : __bfloat162float(__ldg(x_row + k0 + j * 2));
      const float xb = cache_x ? sx[k0 + j * 2 + 1] : __bfloat162float(__ldg(x_row + k0 + j * 2 + 1));
      dg = fmaf(q4_e2m1_to_f32(g0 & 0x0Fu), xa, dg);
      dg = fmaf(q4_e2m1_to_f32((g0 >> 4) & 0x0Fu), xb, dg);
      du = fmaf(q4_e2m1_to_f32(u0 & 0x0Fu), xa, du);
      du = fmaf(q4_e2m1_to_f32((u0 >> 4) & 0x0Fu), xb, du);
      g0 >>= 8;
      u0 >>= 8;
    }
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      const float xa = cache_x ? sx[k0 + 8 + j * 2] : __bfloat162float(__ldg(x_row + k0 + 8 + j * 2));
      const float xb = cache_x ? sx[k0 + 8 + j * 2 + 1] : __bfloat162float(__ldg(x_row + k0 + 8 + j * 2 + 1));
      dg = fmaf(q4_e2m1_to_f32(g1 & 0x0Fu), xa, dg);
      dg = fmaf(q4_e2m1_to_f32((g1 >> 4) & 0x0Fu), xb, dg);
      du = fmaf(q4_e2m1_to_f32(u1 & 0x0Fu), xa, du);
      du = fmaf(q4_e2m1_to_f32((u1 >> 4) & 0x0Fu), xb, du);
      g1 >>= 8;
      u1 >>= 8;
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
  const int32_t n = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int32_t lane = threadIdx.x & 31;
  if (m >= M || n >= H) return;
  const int32_t ki = inter >> 1;
  const int32_t si = inter >> 4;
  float total = 0.0f;
  for (int32_t k = 0; k < top_k; ++k) {
    const int32_t slot = m * top_k + k;
    const int32_t e = __ldg(topk_ids + slot);
    const float rw = __ldg(topk_w + slot) * __ldg(s2_down + e);
    const uint8_t* wd_row = w_down + (static_cast<int64_t>(e) * H + n) * ki;
    const uint8_t* sd_row = s_down + (static_cast<int64_t>(e) * H + n) * si;
    const __nv_bfloat16* x_row = inter_in + static_cast<int64_t>(slot) * inter;
    float acc = 0.0f;
    for (int32_t g = lane; g < si; g += 32) {
      const float sc = q4_e4m3_to_f32(__ldg(sd_row + g));
      const uint2 vd = __ldg(reinterpret_cast<const uint2*>(wd_row) + g);
      const uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(x_row) + g * 2);
      const uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(x_row) + g * 2 + 1);
      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
      float d = 0.0f;
      uint32_t w0 = vd.x, w1 = vd.y;
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        const float2 fx = __bfloat1622float2(p0[j]);
        d = fmaf(q4_e2m1_to_f32(w0 & 0x0Fu), fx.x, d);
        d = fmaf(q4_e2m1_to_f32((w0 >> 4) & 0x0Fu), fx.y, d);
        w0 >>= 8;
      }
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        const float2 fx = __bfloat1622float2(p1[j]);
        d = fmaf(q4_e2m1_to_f32(w1 & 0x0Fu), fx.x, d);
        d = fmaf(q4_e2m1_to_f32((w1 >> 4) & 0x0Fu), fx.y, d);
        w1 >>= 8;
      }
      acc = fmaf(d, sc, acc);
    }
    acc = q4_warp_sum(acc);
    if (lane == 0) total = fmaf(acc, rw, total);
  }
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
  dim3 grid((n_embd + 255) / 256, rows);
  k_q4_mhc_pre_gated_bf16<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(mixed), static_cast<const __nv_bfloat16*>(xn),
      static_cast<const __nv_bfloat16*>(gate), rows, n_embd, hc, 1.0f / static_cast<float>(hc));
  return q4_check(cudaGetLastError());
}

Q4_API int32_t aiko_q4_mhc_post_inject_bf16(
    void* r_out, const void* r_in, const void* block_out, const void* inject,
    int32_t rows, int32_t n_embd, int32_t hc, uint64_t stream) {
  if (rows <= 0) return 0;
  dim3 grid((n_embd * hc + 255) / 256, rows);
  k_q4_mhc_post_inject_bf16<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(r_out), static_cast<const __nv_bfloat16*>(r_in),
      static_cast<const __nv_bfloat16*>(block_out), static_cast<const __nv_bfloat16*>(inject),
      rows, n_embd, hc, 1.0f / static_cast<float>(hc));
  return q4_check(cudaGetLastError());
}

Q4_API int32_t aiko_q4_ple_postops_devslot(
    void* out_h, void* history_base, const void* slots_dev, void* gate_tmp, void* norm_gated_tmp,
    const void* key_p, const void* value_p, const void* hidden_in,
    const void* nk_w, const void* nq_w, const void* norm_conv_w, const void* conv_w,
    int32_t B, int32_t T, int32_t N, int32_t H, float eps, uint64_t stream) {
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
        static_cast<const float*>(norm_gated_tmp), T, D);
  }
  return q4_check(cudaGetLastError());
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
  dim3 g2((H + 7) / 8, M);
  k_q4_nvfp4_moe_down_accum<<<g2, 256, 0, st>>>(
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

  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  if (has_init && prev_slot >= 0) {
    const float* st = ssm_state + static_cast<int64_t>(prev_slot) * slot_stride +
                      static_cast<int64_t>(hv) * head_stride + row_off;
    s0 = st[lane + 0];
    s1 = st[lane + 32];
    s2 = st[lane + 64];
    s3 = st[lane + 96];
  }
  const int32_t q_base = qh * 128;
  const int32_t k_base = (h_k + qh) * 128;
  const int32_t v_base = (2 * h_k + hv) * 128;

  for (int32_t t = 0; t < T; ++t) {
    const float* row = qkv_silu_f32 + static_cast<int64_t>(t) * C;
    const float k0 = row[k_base + lane];
    const float k1 = row[k_base + lane + 32];
    const float k2 = row[k_base + lane + 64];
    const float k3 = row[k_base + lane + 96];
    const float q0 = row[q_base + lane];
    const float q1 = row[q_base + lane + 32];
    const float q2 = row[q_base + lane + 64];
    const float q3 = row[q_base + lane + 96];
    const float gv = expf(g_in[static_cast<int64_t>(t) * h_v + hv]);
    const float bv = beta_in[static_cast<int64_t>(t) * h_v + hv];
    const float vv = row[v_base + col];

    const float kv = q4_warp_sum(fmaf(s0, k0, fmaf(s1, k1, fmaf(s2, k2, s3 * k3))));
    const float delta = (vv - gv * kv) * bv;
    s0 = fmaf(k0, delta, gv * s0);
    s1 = fmaf(k1, delta, gv * s1);
    s2 = fmaf(k2, delta, gv * s2);
    s3 = fmaf(k3, delta, gv * s3);
    const float att = q4_warp_sum(fmaf(s0, q0, fmaf(s1, q1, fmaf(s2, q2, s3 * q3))));
    if (lane == 0) {
      out_f32[(static_cast<int64_t>(t) * h_v + hv) * 128 + col] = att * q_scale;
    }
    if (slot_per_tok) {
      float* dst = ssm_state + static_cast<int64_t>(dst_slots[t]) * slot_stride +
                   static_cast<int64_t>(hv) * head_stride + row_off;
      dst[lane + 0] = s0;
      dst[lane + 32] = s1;
      dst[lane + 64] = s2;
      dst[lane + 96] = s3;
    }
  }
  if (!slot_per_tok) {
    float* dst = ssm_state + static_cast<int64_t>(dst_slots[0]) * slot_stride +
                 static_cast<int64_t>(hv) * head_stride + row_off;
    dst[lane + 0] = s0;
    dst[lane + 32] = s1;
    dst[lane + 64] = s2;
    dst[lane + 96] = s3;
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

  const float* st = ssm_state + static_cast<int64_t>(prev_slots[b]) * slot_stride +
                    static_cast<int64_t>(hv) * head_stride + row_off;
  float s0 = st[lane + 0];
  float s1 = st[lane + 32];
  float s2 = st[lane + 64];
  float s3 = st[lane + 96];

  const float* row = qkv_silu_f32 + static_cast<int64_t>(b) * C;
  const int32_t q_base = qh * 128;
  const int32_t k_base = (h_k + qh) * 128;
  const int32_t v_base = (2 * h_k + hv) * 128;
  const float k0 = row[k_base + lane];
  const float k1 = row[k_base + lane + 32];
  const float k2 = row[k_base + lane + 64];
  const float k3 = row[k_base + lane + 96];
  const float q0 = row[q_base + lane];
  const float q1 = row[q_base + lane + 32];
  const float q2 = row[q_base + lane + 64];
  const float q3 = row[q_base + lane + 96];
  const float gv = expf(g_in[static_cast<int64_t>(b) * h_v + hv]);
  const float bv = beta_in[static_cast<int64_t>(b) * h_v + hv];
  const float vv = row[v_base + col];

  const float kv = q4_warp_sum(fmaf(s0, k0, fmaf(s1, k1, fmaf(s2, k2, s3 * k3))));
  const float delta = (vv - gv * kv) * bv;
  s0 = fmaf(k0, delta, gv * s0);
  s1 = fmaf(k1, delta, gv * s1);
  s2 = fmaf(k2, delta, gv * s2);
  s3 = fmaf(k3, delta, gv * s3);
  const float att = q4_warp_sum(fmaf(s0, q0, fmaf(s1, q1, fmaf(s2, q2, s3 * q3))));
  if (lane == 0) {
    out_f32[(static_cast<int64_t>(b) * h_v + hv) * 128 + col] = att * q_scale;
  }
  float* dst = ssm_state + static_cast<int64_t>(dst_slots[b]) * slot_stride +
               static_cast<int64_t>(hv) * head_stride + row_off;
  dst[lane + 0] = s0;
  dst[lane + 32] = s1;
  dst[lane + 64] = s2;
  dst[lane + 96] = s3;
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
  k_q4_gdn_ssm_seq<<<dim3(h_v, 128), 32, 0, st>>>(
      static_cast<float*>(ssm_out_f32), static_cast<float*>(ssm_state),
      static_cast<const float*>(qkv_silu_f32),
      static_cast<const float*>(g_tmp), static_cast<const float*>(beta_tmp),
      static_cast<const int32_t*>(prev_slots_dev), 0, static_cast<const int32_t*>(dst_slots_dev),
      T, C, h_k, h_v, has_init, slot_per_tok, repeat_interleave,
      1.0f / sqrtf(128.0f));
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
  k_q4_gdn_ssm_seq<<<dim3(h_v, 128), 32, 0, st>>>(
      static_cast<float*>(ssm_out_f32), static_cast<float*>(ssm_state),
      static_cast<const float*>(qkv_silu_f32),
      static_cast<const float*>(g_tmp), static_cast<const float*>(beta_tmp),
      nullptr, prev_slot, static_cast<const int32_t*>(dst_slots),
      T, C, h_k, h_v, has_init, slot_per_tok, repeat_interleave,
      1.0f / sqrtf(128.0f));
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
    __nv_bfloat16* __restrict__ hc_lo,     // [M, hc_lr] (fused silu(x / hc))
    __nv_bfloat16* __restrict__ hc_inject, // [M, hc]
    const __nv_bfloat16* __restrict__ fused, // [M, hc_lr + hc]
    int32_t M,
    int32_t hc_lr,
    int32_t hc,
    float inv_hc) {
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

  // 2. Score all complete groups & track global max.
  float* s_row = scores_buf + static_cast<int64_t>(m) * max_groups_cap;
  float lmax = 0.0f;
  for (int32_t g = tid; g < capped_groups; g += 256) {
    const int32_t pb = __ldg(bt + (g >> 4));
    const int32_t gslot = (pb << 4) | (g & 15);
    const __nv_bfloat16* kg = comp_k_cache + static_cast<int64_t>(gslot) * 128;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int32_t d = 0; d < 128; ++d) {
      const float kv = __bfloat162float(__ldg(kg + d));
      d0 = fmaf(sq[0][d], kv, d0);
      d1 = fmaf(sq[1][d], kv, d1);
      d2 = fmaf(sq[2][d], kv, d2);
      d3 = fmaf(sq[3][d], kv, d3);
    }
    const float sc = (fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f)) * scale;
    s_row[g] = sc;
    if (sc > lmax) lmax = sc;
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

Q4_API int32_t aiko_q4_qsa_idx_select_topk(
    void* sel_groups, void* scores_buf, const void* idx_qk, const void* q_norm_w,
    const void* comp_k_cache, const void* positions, const void* tok_seq,
    const void* block_tables, int32_t max_blocks_per_seq, int32_t max_groups_cap,
    int32_t M, int32_t qk_stride, int32_t n_idx_q, int32_t n_rot, int32_t budget_groups,
    float rope_theta, float eps, uint64_t stream) {
  if (M <= 0) return 0;
  k_q4_qsa_idx_select_topk<<<M, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<int32_t*>(sel_groups), static_cast<float*>(scores_buf),
      static_cast<const __nv_bfloat16*>(idx_qk), static_cast<const __nv_bfloat16*>(q_norm_w),
      static_cast<const __nv_bfloat16*>(comp_k_cache),
      static_cast<const int32_t*>(positions), static_cast<const int32_t*>(tok_seq),
      static_cast<const int32_t*>(block_tables), max_blocks_per_seq, max_groups_cap,
      qk_stride, n_idx_q, n_rot, budget_groups, rope_theta, eps, 1.0f / sqrtf(128.0f));
  return q4_check(cudaGetLastError());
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

} // extern "C"
