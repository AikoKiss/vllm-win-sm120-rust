#include <cmath>  // NAN for CUTLASS tensor_fill.h on MSVC
/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Standalone pure C-ABI Blackwell SM120a CUTLASS MXFP8 x MXFP4 Block-Scaled
 * Grouped GEMM for NemoChonk-Nano-95B-A7B-Preview MoE prefill.
 *
 * ZERO LibTorch, ZERO PyTorch, ZERO Python dependencies.
 */

#ifndef AIKO_KERNELS_EXPORTS
#define AIKO_KERNELS_EXPORTS
#endif
#ifndef AIKO_NO_TORCH
#define AIKO_NO_TORCH
#endif

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

#include "cutlass/arch/arch.h"
#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/tensor_ref.h"
#include "cutlass/epilogue/collective/default_epilogue.hpp"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

namespace aiko_cutlass_moe_internal {

static char g_cutlass_err[256] = "ok";

static int32_t set_cutlass_err(int32_t code, const char* msg) {
  if (msg) {
    std::strncpy(g_cutlass_err, msg, sizeof(g_cutlass_err) - 1);
    g_cutlass_err[sizeof(g_cutlass_err) - 1] = '\0';
  }
  return code;
}

template <typename ElementA, typename ElementB, typename ElementC,
          typename ElementSF, typename LayoutSFA, typename LayoutSFB,
          typename ScaleConfig>
__global__ void __aiko_mxfp8_mxfp4_get_group_gemm_starts(
    ElementA** a_offsets, ElementB** b_offsets, ElementC** out_offsets,
    ElementSF** a_scales_offsets, ElementSF** b_scales_offsets,
    LayoutSFA* layout_sfa_base, LayoutSFB* layout_sfb_base,
    ElementA* a_base, ElementB* b_base, ElementC* out_base,
    ElementSF* a_scales_base, ElementSF* b_scales_base,
    const int32_t* expert_offsets, const int32_t* sf_offsets,
    const int32_t* problem_sizes, const int32_t* active_expert_ids,
    int64_t* a_strides, int64_t* b_strides, int64_t* c_strides,
    int64_t a_stride_val, int64_t b_stride_val, int64_t c_stride_val,
    int64_t b_expert_bytes, int64_t b_sf_expert_bytes, int num_groups, int N,
    int K, int k_sf_padded) {
  int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= num_groups) return;

  const int64_t e = static_cast<int64_t>(active_expert_ids[g]);
  const int64_t expert_offset = static_cast<int64_t>(expert_offsets[g]);
  const int64_t sf_offset = static_cast<int64_t>(sf_offsets[g]);
  const int32_t m = problem_sizes[g * 3 + 0];
  const int32_t n = problem_sizes[g * 3 + 1];
  const int32_t k = problem_sizes[g * 3 + 2];

  a_offsets[g] =
      (m > 0) ? (a_base + expert_offset * static_cast<int64_t>(K)) : a_base;
  b_offsets[g] = b_base + e * b_expert_bytes;
  out_offsets[g] =
      (m > 0) ? (out_base + expert_offset * static_cast<int64_t>(N)) : out_base;
  a_scales_offsets[g] =
      (m > 0) ? (a_scales_base + sf_offset * static_cast<int64_t>(k_sf_padded))
              : a_scales_base;
  b_scales_offsets[g] = b_scales_base + e * b_sf_expert_bytes;

  a_strides[g] = a_stride_val;
  b_strides[g] = b_stride_val;
  c_strides[g] = c_stride_val;

  layout_sfa_base[g] = ScaleConfig::tile_atom_to_shape_SFA(
      cute::make_shape(static_cast<int>(m), static_cast<int>(n),
                       static_cast<int>(k), 1));
  layout_sfb_base[g] = ScaleConfig::tile_atom_to_shape_SFB(
      cute::make_shape(static_cast<int>(m), static_cast<int>(n),
                       static_cast<int>(k), 1));
}

struct CachedRawGroupBuffers {
  int max_groups = 0;
  int64_t layout_sfa_qwords = 0;
  int64_t layout_sfb_qwords = 0;
  size_t max_ws_bytes = 0;

  void* a_ptrs = nullptr;
  void* b_ptrs = nullptr;
  void* out_ptrs = nullptr;
  void* a_scales_ptrs = nullptr;
  void* b_scales_ptrs = nullptr;
  void* layout_sfa = nullptr;
  void* layout_sfb = nullptr;
  void* a_strides = nullptr;
  void* b_strides = nullptr;
  void* c_strides = nullptr;
  void* workspace = nullptr;

  void free_meta() {
    if (a_ptrs) cudaFree(a_ptrs);
    if (b_ptrs) cudaFree(b_ptrs);
    if (out_ptrs) cudaFree(out_ptrs);
    if (a_scales_ptrs) cudaFree(a_scales_ptrs);
    if (b_scales_ptrs) cudaFree(b_scales_ptrs);
    if (layout_sfa) cudaFree(layout_sfa);
    if (layout_sfb) cudaFree(layout_sfb);
    if (a_strides) cudaFree(a_strides);
    if (b_strides) cudaFree(b_strides);
    if (c_strides) cudaFree(c_strides);
    a_ptrs = b_ptrs = out_ptrs = a_scales_ptrs = b_scales_ptrs = nullptr;
    layout_sfa = layout_sfb = a_strides = b_strides = c_strides = nullptr;
  }
};

static bool ensure_buf(void** p, size_t bytes) {
  if (*p != nullptr) cudaFree(*p);
  *p = nullptr;
  return cudaMalloc(p, bytes) == cudaSuccess;
}

static CachedRawGroupBuffers* get_raw_buffers(int dev_idx, int variant_id,
                                              int num_groups,
                                              int64_t sfa_qwords,
                                              int64_t sfb_qwords,
                                              size_t ws_bytes) {
  static std::mutex mu;
  static std::unordered_map<int, CachedRawGroupBuffers> cache;
  std::lock_guard<std::mutex> lock(mu);
  const int key = dev_idx * 16 + variant_id;
  auto& buf = cache[key];

  if (num_groups > buf.max_groups || sfa_qwords != buf.layout_sfa_qwords ||
      sfb_qwords != buf.layout_sfb_qwords) {
    int cap = std::max(num_groups, std::max(buf.max_groups, 512));
    bool ok = true;
    ok &= ensure_buf(&buf.a_ptrs, static_cast<size_t>(cap) * sizeof(void*));
    ok &= ensure_buf(&buf.b_ptrs, static_cast<size_t>(cap) * sizeof(void*));
    ok &= ensure_buf(&buf.out_ptrs, static_cast<size_t>(cap) * sizeof(void*));
    ok &= ensure_buf(&buf.a_scales_ptrs, static_cast<size_t>(cap) * sizeof(void*));
    ok &= ensure_buf(&buf.b_scales_ptrs, static_cast<size_t>(cap) * sizeof(void*));
    ok &= ensure_buf(&buf.layout_sfa, static_cast<size_t>(cap) * static_cast<size_t>(sfa_qwords) * 8);
    ok &= ensure_buf(&buf.layout_sfb, static_cast<size_t>(cap) * static_cast<size_t>(sfb_qwords) * 8);
    ok &= ensure_buf(&buf.a_strides, static_cast<size_t>(cap) * sizeof(int64_t));
    ok &= ensure_buf(&buf.b_strides, static_cast<size_t>(cap) * sizeof(int64_t));
    ok &= ensure_buf(&buf.c_strides, static_cast<size_t>(cap) * sizeof(int64_t));
    if (!ok) {
      buf.free_meta();
      return nullptr;
    }
    buf.max_groups = cap;
    buf.layout_sfa_qwords = sfa_qwords;
    buf.layout_sfb_qwords = sfb_qwords;
  }

  if (ws_bytes > buf.max_ws_bytes || buf.workspace == nullptr) {
    size_t cap_ws = std::max(ws_bytes, std::max(buf.max_ws_bytes, static_cast<size_t>(4 * 1024 * 1024)));
    if (!ensure_buf(&buf.workspace, cap_ws)) {
      return nullptr;
    }
    buf.max_ws_bytes = cap_ws;
  }
  return &buf;
}

template <typename TileShape, typename ScheduleTag,
          cutlass::gemm::kernel::detail::RasterOrderOptions RasterOrder>
int32_t run_cutlass_typed(
    int variant_id, void* out_bf16, const uint8_t* a_fp8,
    const uint8_t* b_fp4, const uint8_t* a_sf, const uint8_t* b_sf,
    const int32_t* problem_sizes, const int32_t* expert_offsets,
    const int32_t* sf_offsets, const int32_t* active_expert_ids,
    int32_t num_groups, int32_t M, int32_t N, int32_t K,
    void* ext_ws, uint64_t ext_ws_bytes, cudaStream_t stream) {
  if (num_groups <= 0 || M <= 0) return 0;
  if ((K % 128) != 0 || (N % 128) != 0) {
    return set_cutlass_err(-10, "aiko_cutlass_group_mm requires N, K % 128 == 0");
  }

  using namespace cute;
  static thread_local int tls_dev_idx = -1;
  static thread_local int tls_sm_count = 0;
  static thread_local CachedRawGroupBuffers* tls_bufs[4] = {};
  static thread_local int tls_ok_n[4] = {};
  static thread_local int tls_ok_k[4] = {};

  int dev_idx = tls_dev_idx;
  if (dev_idx < 0) {
    cudaGetDevice(&dev_idx);
    tls_dev_idx = dev_idx;
  }

  using ProblemShape =
      cutlass::gemm::GroupProblemShape<Shape<int32_t, int32_t, int32_t>>;
  using ElementAData = cutlass::float_e4m3_t;
  using ElementBData = cutlass::float_e2m1_t;
  using ElementSFType = cutlass::float_ue8m0_t;
  using ElementA = cutlass::mx_float8_t<ElementAData>;
  using ElementB = cutlass::mx_float4_t<ElementBData>;

  using ElementC = cutlass::bfloat16_t;
  using ElementD = ElementC;
  using ElementAccumulator = float;

  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::ColumnMajor;
  using LayoutC = cutlass::layout::RowMajor;
  using LayoutD = LayoutC;

  static constexpr int AlignmentA = 16;
  static constexpr int AlignmentB = 32;
  static constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementC>::value;
  static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;

  using ArchTag = cutlass::arch::Sm120;
  using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;
  using ClusterShape = Shape<_1, _1, _1>;
  using MmaTileShape = TileShape;

  using FusionOperation = cutlass::epilogue::fusion::LinearCombination<
      ElementD, ElementAccumulator, ElementC, ElementAccumulator>;

  using CollectiveEpilogue =
      typename cutlass::epilogue::collective::CollectiveBuilder<
          ArchTag, OperatorClass, MmaTileShape, ClusterShape,
          cutlass::epilogue::collective::EpilogueTileAuto, ElementAccumulator,
          ElementAccumulator, ElementC, LayoutC*, AlignmentC, ElementD,
          LayoutD*, AlignmentD,
          cutlass::epilogue::collective::EpilogueScheduleAuto,
          FusionOperation>::CollectiveOp;

  using CollectiveMainloop =
      typename cutlass::gemm::collective::CollectiveBuilder<
          ArchTag, OperatorClass, ElementA, LayoutA*, AlignmentA, ElementB,
          LayoutB*, AlignmentB, ElementAccumulator, MmaTileShape, ClusterShape,
          cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
              sizeof(typename CollectiveEpilogue::SharedStorage))>,
          ScheduleTag>::CollectiveOp;

  using GemmKernel =
      cutlass::gemm::kernel::GemmUniversal<ProblemShape, CollectiveMainloop,
                                           CollectiveEpilogue>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

  using StrideA = typename Gemm::GemmKernel::InternalStrideA;
  using StrideB = typename Gemm::GemmKernel::InternalStrideB;
  using StrideC = typename Gemm::GemmKernel::InternalStrideC;
  using LayoutSFA =
      typename Gemm::GemmKernel::CollectiveMainloop::InternalLayoutSFA;
  using LayoutSFB =
      typename Gemm::GemmKernel::CollectiveMainloop::InternalLayoutSFB;
  using ScaleConfig =
      typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
  using UnderlyingProblemShape = ProblemShape::UnderlyingProblemShape;

  const int k_sf_padded = (((K >> 5) + 3) & ~3);
  const int64_t b_expert_bytes = static_cast<int64_t>(N) * (K >> 1);
  const int64_t n_pad = ((N + 127) >> 7) * 128;
  const int64_t b_sf_expert_bytes = n_pad * k_sf_padded;

  if ((b_expert_bytes % 128) != 0 || (b_sf_expert_bytes % 128) != 0) {
    return set_cutlass_err(-11, "aiko_cutlass_group_mm requires 128B-aligned expert strides");
  }
  if ((reinterpret_cast<uintptr_t>(a_sf) % 128) != 0 ||
      (reinterpret_cast<uintptr_t>(b_sf) % 128) != 0) {
    return set_cutlass_err(-12, "aiko_cutlass_group_mm requires 128B-aligned scale bases");
  }

  const int64_t sfa_qwords = static_cast<int64_t>((sizeof(LayoutSFA) + 7) / 8);
  const int64_t sfb_qwords = static_cast<int64_t>((sizeof(LayoutSFB) + 7) / 8);

  cutlass::KernelHardwareInfo hw_info;
  typename Gemm::GemmKernel::TileSchedulerArguments scheduler;
  scheduler.raster_order = RasterOrder;
  hw_info.device_id = dev_idx;
  if (tls_sm_count <= 0) {
    static std::mutex sm_mu;
    static std::unordered_map<int, int> sm_cache;
    std::lock_guard<std::mutex> lk(sm_mu);
    auto it_sm = sm_cache.find(dev_idx);
    if (it_sm == sm_cache.end()) {
      int sm = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(dev_idx);
      sm_cache[dev_idx] = sm;
      tls_sm_count = sm;
    } else {
      tls_sm_count = it_sm->second;
    }
  }
  static int sm_override = -1;
  if (sm_override < 0) {
    const char* env = std::getenv("AIKO_MOE_MXFP4_SM_COUNT");
    sm_override = (env && env[0] != '\0') ? std::atoi(env) : 0;
  }
  hw_info.sm_count = (sm_override > 0 && sm_override < tls_sm_count && M > 256)
                         ? sm_override
                         : tls_sm_count;

  CachedRawGroupBuffers* bufs = (variant_id >= 0 && variant_id < 4) ? tls_bufs[variant_id] : nullptr;
  if (!bufs || num_groups > bufs->max_groups || sfa_qwords != bufs->layout_sfa_qwords ||
      sfb_qwords != bufs->layout_sfb_qwords) {
    bufs = get_raw_buffers(dev_idx, variant_id, num_groups, sfa_qwords, sfb_qwords, 0);
    if (!bufs) {
      return set_cutlass_err(-13, "aiko_cutlass_group_mm cudaMalloc failed");
    }
    if (variant_id >= 0 && variant_id < 4) {
      tls_bufs[variant_id] = bufs;
    }
  }

  const int blocks = (num_groups + 255) / 256;
  __aiko_mxfp8_mxfp4_get_group_gemm_starts<ElementAData, ElementBData, ElementC,
                                           ElementSFType, LayoutSFA, LayoutSFB,
                                           ScaleConfig>
      <<<blocks, 256, 0, stream>>>(
          static_cast<ElementAData**>(bufs->a_ptrs),
          static_cast<ElementBData**>(bufs->b_ptrs),
          static_cast<ElementC**>(bufs->out_ptrs),
          static_cast<ElementSFType**>(bufs->a_scales_ptrs),
          static_cast<ElementSFType**>(bufs->b_scales_ptrs),
          reinterpret_cast<LayoutSFA*>(bufs->layout_sfa),
          reinterpret_cast<LayoutSFB*>(bufs->layout_sfb),
          const_cast<ElementAData*>(reinterpret_cast<const ElementAData*>(a_fp8)),
          const_cast<ElementBData*>(reinterpret_cast<const ElementBData*>(b_fp4)),
          static_cast<ElementC*>(out_bf16),
          const_cast<ElementSFType*>(reinterpret_cast<const ElementSFType*>(a_sf)),
          const_cast<ElementSFType*>(reinterpret_cast<const ElementSFType*>(b_sf)),
          expert_offsets, sf_offsets, problem_sizes, active_expert_ids,
          static_cast<int64_t*>(bufs->a_strides),
          static_cast<int64_t*>(bufs->b_strides),
          static_cast<int64_t*>(bufs->c_strides),
          static_cast<int64_t>(K), static_cast<int64_t>(K), static_cast<int64_t>(N),
          b_expert_bytes, b_sf_expert_bytes, num_groups, N, K, k_sf_padded);
  cudaError_t ce = cudaGetLastError();
  if (ce != cudaSuccess) {
    return set_cutlass_err(static_cast<int32_t>(ce), cudaGetErrorString(ce));
  }

  UnderlyingProblemShape* problem_sizes_as_shapes =
      reinterpret_cast<UnderlyingProblemShape*>(const_cast<int32_t*>(problem_sizes));

  typename GemmKernel::MainloopArguments mainloop_args{
      static_cast<const ElementAData**>(bufs->a_ptrs),
      static_cast<StrideA*>(bufs->a_strides),
      static_cast<const ElementBData**>(bufs->b_ptrs),
      static_cast<StrideB*>(bufs->b_strides),
      static_cast<const ElementSFType**>(bufs->a_scales_ptrs),
      reinterpret_cast<LayoutSFA*>(bufs->layout_sfa),
      static_cast<const ElementSFType**>(bufs->b_scales_ptrs),
      reinterpret_cast<LayoutSFB*>(bufs->layout_sfb)};

  typename GemmKernel::EpilogueArguments epilogue_args{
      {},
      nullptr,
      static_cast<StrideC*>(bufs->c_strides),
      static_cast<ElementD**>(bufs->out_ptrs),
      static_cast<StrideC*>(bufs->c_strides)};
  auto& fusion_args = epilogue_args.thread;
  fusion_args.alpha_ptr = nullptr;
  fusion_args.beta_ptr = nullptr;
  fusion_args.alpha = 1.0f;
  fusion_args.alpha_ptr_array = nullptr;
  fusion_args.dAlpha = {_0{}, _0{}, 0};
  fusion_args.beta = 0.0f;
  fusion_args.beta_ptr_array = nullptr;
  fusion_args.dBeta = {_0{}, _0{}, 0};

  typename GemmKernel::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGrouped,
      {num_groups, problem_sizes_as_shapes, nullptr},
      mainloop_args,
      epilogue_args,
      hw_info,
      scheduler};

  size_t ws_size = Gemm::get_workspace_size(args);
  void* use_ws = bufs->workspace;
  if (ext_ws != nullptr && static_cast<uint64_t>(ws_size) <= ext_ws_bytes) {
    use_ws = ext_ws;
  } else if (ws_size > bufs->max_ws_bytes) {
    bufs = get_raw_buffers(dev_idx, variant_id, num_groups, sfa_qwords, sfb_qwords, ws_size);
    if (!bufs) return set_cutlass_err(-14, "aiko_cutlass_group_mm ws realloc failed");
    use_ws = bufs->workspace;
  }

  Gemm gemm_op;
  const bool shape_verified =
      (variant_id >= 0 && variant_id < 4 && tls_ok_n[variant_id] == N && tls_ok_k[variant_id] == K);
  if (!shape_verified) {
    if (gemm_op.can_implement(args) != cutlass::Status::kSuccess) {
      return set_cutlass_err(-15, "aiko_cutlass_group_mm can_implement failed");
    }
    if (variant_id >= 0 && variant_id < 4) {
      tls_ok_n[variant_id] = N;
      tls_ok_k[variant_id] = K;
    }
  }
  auto st = gemm_op.initialize(args, use_ws, stream);
  if (st != cutlass::Status::kSuccess) {
    char msg[256];
    std::snprintf(msg, sizeof(msg), "cutlass initialize failed: %d (ws=%zu, g=%d, M=%d, N=%d, K=%d)",
                  static_cast<int>(st), ws_size, num_groups, M, N, K);
    return set_cutlass_err(-16, msg);
  }
  st = gemm_op.run(args, use_ws, stream);
  if (st != cutlass::Status::kSuccess) {
    char msg[256];
    std::snprintf(msg, sizeof(msg), "cutlass run failed: %d", static_cast<int>(st));
    return set_cutlass_err(-17, msg);
  }
  return 0;
}

// SM120a NVFP4 x NVFP4 (e2m1 x e2m1, ue4m3 block-16 scales) Grouped GEMM with per-expert alpha_ptr_array.
__global__ void __aiko_nvfp4_get_group_gemm_starts(
    void** a_offsets, void** b_offsets, void** out_offsets,
    void** a_scales_offsets, void** b_scales_offsets,
    const float** alpha_offsets,
    void* layout_sfa_raw, void* layout_sfb_raw,
    size_t sfa_elem_bytes, size_t sfb_elem_bytes,
    uint8_t* a_base, uint8_t* b_base, uint8_t* out_base,
    uint8_t* a_scales_base, uint8_t* b_scales_base,
    const float* expert_alphas,
    const int32_t* expert_offsets, const int32_t* sf_offsets,
    const int32_t* problem_sizes, const int32_t* active_expert_ids,
    int64_t* a_strides, int64_t* b_strides, int64_t* c_strides,
    int64_t a_stride_val, int64_t b_stride_val, int64_t c_stride_val,
    int64_t b_expert_bytes, int64_t b_sf_expert_bytes,
    int32_t num_groups, int32_t N, int32_t K, int32_t k_sf_padded) {
  (void)layout_sfa_raw; (void)layout_sfb_raw; (void)sfa_elem_bytes; (void)sfb_elem_bytes;
  (void)N;
  const int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= num_groups) return;
  const int64_t e = static_cast<int64_t>(active_expert_ids[g]);
  const int64_t expert_offset = static_cast<int64_t>(expert_offsets[g]);
  const int64_t sf_offset = static_cast<int64_t>(sf_offsets[g]);
  const int32_t m = problem_sizes[g * 3 + 0];
  a_offsets[g] = (m > 0) ? (a_base + expert_offset * static_cast<int64_t>(K >> 1)) : a_base;
  b_offsets[g] = b_base + e * b_expert_bytes;
  out_offsets[g] = (m > 0) ? (out_base + expert_offset * static_cast<int64_t>(c_stride_val) * 2) : out_base;
  a_scales_offsets[g] = (m > 0) ? (a_scales_base + sf_offset * static_cast<int64_t>(k_sf_padded)) : a_scales_base;
  b_scales_offsets[g] = b_scales_base + e * b_sf_expert_bytes;
  alpha_offsets[g] = expert_alphas + e;
  a_strides[g] = a_stride_val;
  b_strides[g] = b_stride_val;
  c_strides[g] = c_stride_val;
}

template <typename LayoutSFA, typename LayoutSFB, typename ScaleConfig>
__global__ void __aiko_nvfp4_fill_sf_layouts(
    LayoutSFA* layout_sfa_base, LayoutSFB* layout_sfb_base,
    const int32_t* problem_sizes, int32_t num_groups) {
  const int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= num_groups) return;
  const int32_t m = problem_sizes[g * 3 + 0];
  const int32_t n = problem_sizes[g * 3 + 1];
  const int32_t k = problem_sizes[g * 3 + 2];
  layout_sfa_base[g] = ScaleConfig::tile_atom_to_shape_SFA(
      cute::make_shape(static_cast<int>(m), static_cast<int>(n), static_cast<int>(k), 1));
  layout_sfb_base[g] = ScaleConfig::tile_atom_to_shape_SFB(
      cute::make_shape(static_cast<int>(m), static_cast<int>(n), static_cast<int>(k), 1));
}

template <typename TileShape, typename ScheduleTag,
          cutlass::gemm::kernel::detail::RasterOrderOptions RasterOrder>
int32_t run_cutlass_nvfp4_typed(
    int variant_id, void* out_bf16, const uint8_t* a_fp4,
    const uint8_t* b_fp4, const uint8_t* a_sf, const uint8_t* b_sf,
    const float* expert_alphas,
    const int32_t* problem_sizes, const int32_t* expert_offsets,
    const int32_t* sf_offsets, const int32_t* active_expert_ids,
    int32_t num_groups, int32_t M, int32_t N, int32_t K,
    void* ext_ws, uint64_t ext_ws_bytes, cudaStream_t stream) {
  if (num_groups <= 0 || M <= 0) return 0;
  if ((K % 128) != 0 || (N % 128) != 0) {
    return set_cutlass_err(-20, "aiko_cutlass_nvfp4_group_mm requires N, K % 128 == 0");
  }

  using namespace cute;
  static thread_local int tls_dev_idx = -1;
  static thread_local int tls_sm_count = 0;
  static thread_local CachedRawGroupBuffers* tls_bufs[8] = {};
  static thread_local const float** tls_alpha_ptrs[8] = {};
  static thread_local int tls_alpha_cap[8] = {};
  static thread_local int tls_ok_n[8] = {};
  static thread_local int tls_ok_k[8] = {};

  int dev_idx = tls_dev_idx;
  if (dev_idx < 0) {
    cudaGetDevice(&dev_idx);
    tls_dev_idx = dev_idx;
  }

  using ProblemShape =
      cutlass::gemm::GroupProblemShape<Shape<int32_t, int32_t, int32_t>>;
  using ElementAData = cutlass::float_e2m1_t;
  using ElementBData = cutlass::float_e2m1_t;
  using ElementSFType = cutlass::float_ue4m3_t;
  using ElementA = cutlass::nv_float4_t<ElementAData>;
  using ElementB = cutlass::nv_float4_t<ElementBData>;

  using ElementC = cutlass::bfloat16_t;
  using ElementD = ElementC;
  using ElementAccumulator = float;

  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::ColumnMajor;
  using LayoutC = cutlass::layout::RowMajor;
  using LayoutD = LayoutC;

  static constexpr int AlignmentA = 32;
  static constexpr int AlignmentB = 32;
  static constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementC>::value;
  static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;

  using ArchTag = cutlass::arch::Sm120;
  using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;
  using ClusterShape = Shape<_1, _1, _1>;
  using MmaTileShape = TileShape;

  using FusionOperation = cutlass::epilogue::fusion::LinearCombination<
      ElementD, ElementAccumulator, ElementC, ElementAccumulator>;

  using CollectiveEpilogue =
      typename cutlass::epilogue::collective::CollectiveBuilder<
          ArchTag, OperatorClass, MmaTileShape, ClusterShape,
          cutlass::epilogue::collective::EpilogueTileAuto, ElementAccumulator,
          ElementAccumulator, ElementC, LayoutC*, AlignmentC, ElementD,
          LayoutD*, AlignmentD,
          cutlass::epilogue::collective::EpilogueScheduleAuto,
          FusionOperation>::CollectiveOp;

  using CollectiveMainloop =
      typename cutlass::gemm::collective::CollectiveBuilder<
          ArchTag, OperatorClass, ElementA, LayoutA*, AlignmentA, ElementB,
          LayoutB*, AlignmentB, ElementAccumulator, MmaTileShape, ClusterShape,
          cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
              sizeof(typename CollectiveEpilogue::SharedStorage))>,
          ScheduleTag>::CollectiveOp;

  using GemmKernel =
      cutlass::gemm::kernel::GemmUniversal<ProblemShape, CollectiveMainloop,
                                           CollectiveEpilogue>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

  using StrideA = typename Gemm::GemmKernel::InternalStrideA;
  using StrideB = typename Gemm::GemmKernel::InternalStrideB;
  using StrideC = typename Gemm::GemmKernel::InternalStrideC;
  using LayoutSFA =
      typename Gemm::GemmKernel::CollectiveMainloop::InternalLayoutSFA;
  using LayoutSFB =
      typename Gemm::GemmKernel::CollectiveMainloop::InternalLayoutSFB;
  using ScaleConfig =
      typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
  using UnderlyingProblemShape = ProblemShape::UnderlyingProblemShape;

  const int k_sf_padded = (((K >> 4) + 3) & ~3);
  const int64_t b_expert_bytes = static_cast<int64_t>(N) * (K >> 1);
  const int64_t n_pad = ((N + 127) >> 7) * 128;
  const int64_t b_sf_expert_bytes = n_pad * k_sf_padded;

  if ((b_expert_bytes % 128) != 0 || (b_sf_expert_bytes % 128) != 0) {
    return set_cutlass_err(-21, "aiko_cutlass_nvfp4_group_mm requires 128B-aligned expert strides");
  }
  if ((reinterpret_cast<uintptr_t>(a_sf) % 128) != 0 ||
      (reinterpret_cast<uintptr_t>(b_sf) % 128) != 0) {
    return set_cutlass_err(-22, "aiko_cutlass_nvfp4_group_mm requires 128B-aligned scale bases");
  }

  const int64_t sfa_qwords = static_cast<int64_t>((sizeof(LayoutSFA) + 7) / 8);
  const int64_t sfb_qwords = static_cast<int64_t>((sizeof(LayoutSFB) + 7) / 8);

  cutlass::KernelHardwareInfo hw_info;
  typename Gemm::GemmKernel::TileSchedulerArguments scheduler;
  scheduler.raster_order = RasterOrder;
  hw_info.device_id = dev_idx;
  if (tls_sm_count <= 0) {
    static std::mutex sm_mu;
    static std::unordered_map<int, int> sm_cache;
    std::lock_guard<std::mutex> lk(sm_mu);
    auto it_sm = sm_cache.find(dev_idx);
    if (it_sm == sm_cache.end()) {
      int sm = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(dev_idx);
      sm_cache[dev_idx] = sm;
      tls_sm_count = sm;
    } else {
      tls_sm_count = it_sm->second;
    }
  }
  hw_info.sm_count = tls_sm_count;

  CachedRawGroupBuffers* bufs = tls_bufs[variant_id];
  if (!bufs || num_groups > bufs->max_groups || sfa_qwords != bufs->layout_sfa_qwords ||
      sfb_qwords != bufs->layout_sfb_qwords) {
    bufs = get_raw_buffers(dev_idx, variant_id, num_groups, sfa_qwords, sfb_qwords, 0);
    if (!bufs) {
      return set_cutlass_err(-23, "aiko_cutlass_nvfp4_group_mm cudaMalloc failed");
    }
    tls_bufs[variant_id] = bufs;
  }
  if (num_groups > tls_alpha_cap[variant_id]) {
    const int cap = std::max(num_groups, std::max(tls_alpha_cap[variant_id], 512));
    if (tls_alpha_ptrs[variant_id]) cudaFree(tls_alpha_ptrs[variant_id]);
    void* ap = nullptr;
    if (cudaMalloc(&ap, static_cast<size_t>(cap) * sizeof(const float*)) != cudaSuccess) {
      tls_alpha_ptrs[variant_id] = nullptr;
      tls_alpha_cap[variant_id] = 0;
      return set_cutlass_err(-23, "aiko_cutlass_nvfp4_group_mm alpha_ptrs cudaMalloc failed");
    }
    tls_alpha_ptrs[variant_id] = static_cast<const float**>(ap);
    tls_alpha_cap[variant_id] = cap;
  }

  const int blocks = (num_groups + 255) / 256;
  __aiko_nvfp4_get_group_gemm_starts<<<blocks, 256, 0, stream>>>(
      static_cast<void**>(bufs->a_ptrs),
      static_cast<void**>(bufs->b_ptrs),
      static_cast<void**>(bufs->out_ptrs),
      static_cast<void**>(bufs->a_scales_ptrs),
      static_cast<void**>(bufs->b_scales_ptrs),
      tls_alpha_ptrs[variant_id],
      bufs->layout_sfa,
      bufs->layout_sfb,
      sizeof(LayoutSFA), sizeof(LayoutSFB),
      const_cast<uint8_t*>(a_fp4),
      const_cast<uint8_t*>(b_fp4),
      static_cast<uint8_t*>(out_bf16),
      const_cast<uint8_t*>(a_sf),
      const_cast<uint8_t*>(b_sf),
      expert_alphas,
      expert_offsets, sf_offsets, problem_sizes, active_expert_ids,
      static_cast<int64_t*>(bufs->a_strides),
      static_cast<int64_t*>(bufs->b_strides),
      static_cast<int64_t*>(bufs->c_strides),
      static_cast<int64_t>(K), static_cast<int64_t>(K), static_cast<int64_t>(N),
      b_expert_bytes, b_sf_expert_bytes, num_groups, N, K, k_sf_padded);
  __aiko_nvfp4_fill_sf_layouts<LayoutSFA, LayoutSFB, ScaleConfig><<<blocks, 256, 0, stream>>>(
      reinterpret_cast<LayoutSFA*>(bufs->layout_sfa),
      reinterpret_cast<LayoutSFB*>(bufs->layout_sfb),
      problem_sizes, num_groups);
  cudaError_t ce = cudaGetLastError();
  if (ce != cudaSuccess) {
    return set_cutlass_err(static_cast<int32_t>(ce), cudaGetErrorString(ce));
  }

  UnderlyingProblemShape* problem_sizes_as_shapes =
      reinterpret_cast<UnderlyingProblemShape*>(const_cast<int32_t*>(problem_sizes));

  typename GemmKernel::MainloopArguments mainloop_args{
      static_cast<const ElementAData**>(bufs->a_ptrs),
      static_cast<StrideA*>(bufs->a_strides),
      static_cast<const ElementBData**>(bufs->b_ptrs),
      static_cast<StrideB*>(bufs->b_strides),
      static_cast<const ElementSFType**>(bufs->a_scales_ptrs),
      reinterpret_cast<LayoutSFA*>(bufs->layout_sfa),
      static_cast<const ElementSFType**>(bufs->b_scales_ptrs),
      reinterpret_cast<LayoutSFB*>(bufs->layout_sfb)};

  typename GemmKernel::EpilogueArguments epilogue_args{
      {},
      nullptr,
      static_cast<StrideC*>(bufs->c_strides),
      static_cast<ElementD**>(bufs->out_ptrs),
      static_cast<StrideC*>(bufs->c_strides)};
  auto& fusion_args = epilogue_args.thread;
  fusion_args.alpha_ptr = nullptr;
  fusion_args.beta_ptr = nullptr;
  fusion_args.alpha = 1.0f;
  fusion_args.alpha_ptr_array = tls_alpha_ptrs[variant_id];
  fusion_args.dAlpha = {_0{}, _0{}, 1};
  fusion_args.beta = 0.0f;
  fusion_args.beta_ptr_array = nullptr;
  fusion_args.dBeta = {_0{}, _0{}, 0};

  typename GemmKernel::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGrouped,
      {num_groups, problem_sizes_as_shapes, nullptr},
      mainloop_args,
      epilogue_args,
      hw_info,
      scheduler};

  size_t ws_size = Gemm::get_workspace_size(args);
  void* use_ws = bufs->workspace;
  if (ext_ws != nullptr && static_cast<uint64_t>(ws_size) <= ext_ws_bytes) {
    use_ws = ext_ws;
  } else if (ws_size > bufs->max_ws_bytes) {
    bufs = get_raw_buffers(dev_idx, variant_id, num_groups, sfa_qwords, sfb_qwords, ws_size);
    if (!bufs) return set_cutlass_err(-24, "aiko_cutlass_nvfp4_group_mm ws realloc failed");
    use_ws = bufs->workspace;
  }

  Gemm gemm_op;
  const bool shape_verified = (tls_ok_n[variant_id] == N && tls_ok_k[variant_id] == K);
  if (!shape_verified) {
    if (gemm_op.can_implement(args) != cutlass::Status::kSuccess) {
      return set_cutlass_err(-25, "aiko_cutlass_nvfp4_group_mm can_implement failed");
    }
    tls_ok_n[variant_id] = N;
    tls_ok_k[variant_id] = K;
  }
  auto st = gemm_op.initialize(args, use_ws, stream);
  if (st != cutlass::Status::kSuccess) {
    char msg[256];
    std::snprintf(msg, sizeof(msg), "cutlass nvfp4 init failed: %d (ws=%zu, g=%d, M=%d, N=%d, K=%d)",
                  static_cast<int>(st), ws_size, num_groups, M, N, K);
    return set_cutlass_err(-26, msg);
  }
  st = gemm_op.run(args, use_ws, stream);
  if (st != cutlass::Status::kSuccess) {
    char msg[256];
    std::snprintf(msg, sizeof(msg), "cutlass nvfp4 run failed: %d", static_cast<int>(st));
    return set_cutlass_err(-27, msg);
  }
  return 0;
}

}  // namespace aiko_cutlass_moe_internal

extern "C" {

#ifdef _WIN32
__declspec(dllexport)
#endif
const char* aiko_cutlass_last_error_str(void) {
  return aiko_cutlass_moe_internal::g_cutlass_err;
}

#ifdef _WIN32
__declspec(dllexport)
#endif
int32_t aiko_cutlass_mxfp8_mxfp4_group_mm_sm120(
    void* out_bf16, const uint8_t* a_fp8, const uint8_t* b_fp4,
    const uint8_t* a_sf, const uint8_t* b_sf,
    const int32_t* problem_sizes, const int32_t* expert_offsets,
    const int32_t* sf_offsets, const int32_t* active_expert_ids,
    int32_t num_groups, int32_t M, int32_t N, int32_t K,
    void* workspace, uint64_t workspace_bytes, uint64_t stream) {
  using namespace cute;
  using RasterOrderOptions = cutlass::gemm::kernel::detail::RasterOrderOptions;
  using SchedPingpong = cutlass::gemm::KernelPtrArrayTmaWarpSpecializedPingpong;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  // Verified fastest SM120a variants on RTX PRO 6000 Blackwell:
  //   W1 (N >= K, e.g. 4096x768): Pingpong / AlongN
  //   W2 (N <  K, e.g. 768x4096): Pingpong / AlongM
  if (N >= K) {
    return aiko_cutlass_moe_internal::run_cutlass_typed<Shape<_128, _128, _128>, SchedPingpong, RasterOrderOptions::AlongN>(
        2, out_bf16, a_fp8, b_fp4, a_sf, b_sf, problem_sizes, expert_offsets,
        sf_offsets, active_expert_ids, num_groups, M, N, K, workspace, workspace_bytes, st);
  }
  return aiko_cutlass_moe_internal::run_cutlass_typed<Shape<_128, _128, _128>, SchedPingpong, RasterOrderOptions::AlongM>(
      1, out_bf16, a_fp8, b_fp4, a_sf, b_sf, problem_sizes, expert_offsets,
      sf_offsets, active_expert_ids, num_groups, M, N, K, workspace, workspace_bytes, st);
}

#ifdef _WIN32
__declspec(dllexport)
#endif
int32_t aiko_cutlass_nvfp4_group_mm_sm120(
    void* out_bf16, const uint8_t* a_fp4, const uint8_t* b_fp4,
    const uint8_t* a_sf, const uint8_t* b_sf, const float* expert_alphas,
    const int32_t* problem_sizes, const int32_t* expert_offsets,
    const int32_t* sf_offsets, const int32_t* active_expert_ids,
    int32_t num_groups, int32_t M, int32_t N, int32_t K,
    void* workspace, uint64_t workspace_bytes, uint64_t stream) {
  using namespace cute;
  using RasterOrderOptions = cutlass::gemm::kernel::detail::RasterOrderOptions;
  using SchedPingpong = cutlass::gemm::KernelPtrArrayTmaWarpSpecializedPingpong;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
  if (N >= K) {
    return aiko_cutlass_moe_internal::run_cutlass_nvfp4_typed<Shape<_128, _128, _128>, SchedPingpong, RasterOrderOptions::AlongN>(
        4, out_bf16, a_fp4, b_fp4, a_sf, b_sf, expert_alphas, problem_sizes, expert_offsets,
        sf_offsets, active_expert_ids, num_groups, M, N, K, workspace, workspace_bytes, st);
  }
  return aiko_cutlass_moe_internal::run_cutlass_nvfp4_typed<Shape<_128, _128, _128>, SchedPingpong, RasterOrderOptions::AlongM>(
      5, out_bf16, a_fp4, b_fp4, a_sf, b_sf, expert_alphas, problem_sizes, expert_offsets,
      sf_offsets, active_expert_ids, num_groups, M, N, K, workspace, workspace_bytes, st);
}

}  // extern "C"
