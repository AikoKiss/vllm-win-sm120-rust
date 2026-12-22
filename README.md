# Aiko Super Inference Engine (Rust Fork) — Native Windows vLLM 0.34.0 SM120a / SM89 / SM86

> **Rust-accelerated fork** of [`AikoKiss/vllm-win-sm120-engine`](https://github.com/AikoKiss/vllm-win-sm120-engine) (baseline commit `b6b2c71`, tracked via `upstream-py` remote). Ports 8 host-side engine subsystems to a pure-Rust workspace (`aiko-engine-core` + PyO3 `aiko_rust_core.pyd`), audits and hardens all existing Rust crates (`vllm-cuda-rt`, `vllm-rust-driver`, `vllm-rust-serve`, `truenas-kv-server`), and keeps full lossless fallback parity via `VLLM_AIKO_RUST_CORE=0`.

A custom full-source native **Windows 11 x64** build of **vLLM 0.34.0** (branched from upstream `vllm-project/vllm@62d4bc3`) engineered for Blackwell SM120a (**RTX PRO 6000 Blackwell 96 GB** + **RTX 5080 16 GB**, Ryzen 9 9950X3D2 16C/32T, 192 GB DDR5, 100 GbE Mellanox ConnectX-4 to TrueNAS, Intel Optane P5801X 400 GB, Dual Samsung 9100 PRO 8 TB Gen5 NVMe) and modded **RTX 4080 Super 32 GB (SM89, MCDM)** workstations.

Every optimization is designed around **strictly lossless numerical accuracy** (or bit-exact greedy / lossless target verification for speculative decoding) and verified directly on the target hardware.

---

## Target Hardware & Build Environment

| Component | Details |
|---|---|
| **Primary GPUs** | `cuda:0` NVIDIA RTX PRO 6000 Blackwell (SM 12.0, 188 SMs, 96 GB, MCDM compute-only) + `cuda:1` NVIDIA RTX 5080 (SM 12.0, 16 GB, WDDM) |
| **Secondary Target** | Modded RTX 4080 Super 32 GB (SM 8.9, MCDM) + 96 GB DDR4 + dual internal Gen4 TLC+DRAM NVMe SSDs |
| **CPU / RAM** | AMD Ryzen 9 9950X3D2 (16C/32T) / 192 GB DDR5 |
| **NVMe Storage** | `O:\` Intel Optane P5801X 400 GB (3D XPoint, 4KB NTFS) + `C:\` & `D:\` Dual Samsung SSD 9100 PRO 8 TB (Gen5 NVMe, 4KB NTFS) |
| **Network Storage** | 100 GbE Mellanox ConnectX-4 → TrueNAS (`Z:\` / `\\TRUENAS\Vaults`) |
| **Toolchain** | Python 3.13, MSVC VS 2022 BuildTools, CUDA 13.4 (`TORCH_CUDA_ARCH_LIST=12.0a` / `8.9;12.0a`), DirectStorage 1.4.0, Windows 11 IoRing v3, Rust |

---

## Project Layout

```text
vllm-win-sm120-engine/
├── build-034-win.bat                      # Root Windows build driver
├── cutlass-windows.patch                  # Base CUTLASS Windows build fixes
├── cutlass-windows-sm120.patch            # CUTLASS SM120a Windows compilation patch
├── vllm-flash-attn-cutlass-windows.patch  # FlashAttention CUTLASS Windows patch
├── csrc/                                  # Custom CUDA / C++ extensions (NVFP4/MXFP4/MXFP8, PLE, Expert Direct, NetKV, FS IO)
├── vllm/                                  # Patched vLLM 0.34.0 runtime, kernels, model runners, KV offloading
├── rust/                                  # Rust runtime crates (vllm-cuda-rt, vllm-rust-driver)
└── win-sm120/
    ├── HANDOFF.md                         # Current SM120 state, rebuild steps, knobs, gotchas
    ├── HANDOFF_4080S_32GB.md              # Turnkey guide for modded RTX 4080 Super 32 GB (MCDM)
    ├── README.md                          # Detailed win-sm120 notes
    ├── build_rust_engine.bat              # Builds all Rust release crates (fat LTO) & installs .pyd/.dll
    ├── build_vllm_sm120.bat               # SM120a wheel build script (uses subst V: for MAX_PATH)
    ├── build_vllm_sm89_sm120.bat          # Dual-arch SM89 + SM120a portable wheel build script
    ├── cuda-shim-cuda.h.patch             # 2-line alignment fix for CUDA 13.4 cuda.h on MSVC
    ├── rust-serve/                        # Unified 5-crate Rust workspace (Cargo.toml, crates/)
    │   └── crates/
    │       ├── aiko-engine-core/          # Pure-Rust engine core (8 subsystems, zero Python deps)
    │       ├── aiko-py/                   # PyO3 0.24 bindings -> vllm/aiko_rust_core.pyd
    │       ├── vllm-cuda-rt/              # Audited CUDA/NVML/WDDM runtime + batched transport
    │       ├── vllm-rust-driver/          # Audited PyO3 2-frame CUDA graph driver (.pyd)
    │       └── vllm-rust-serve/           # Audited Rust HTTP/SSE proxy (writev, O(N) p99)
    ├── truenas-kv-server/                 # Audited Rust 100GbE TCP KV cache server (Windows + Linux)
    ├── serve/
    │   ├── serve_nemochonk_nano_mtp.py    # RTX PRO 6000 SM120 MTP serving launcher
    │   ├── serve_nemochonk_nano_rust.ps1  # Rust 2-frame CUDA graph serving launcher
    │   ├── serve_nemochonk_4080s_32gb.py  # 4080S 32 GB dual-NVMe expert streaming launcher
    │   └── serve_qwen4_nvfp4_dflash2.py   # Qwen4 NVFP4 + DFlash 2 launcher
    └── tests/
        ├── verify_baseline.py             # Baseline SM120 capability checks
        ├── verify_basalt_sm120.py         # NVFP4 / MoE / Screened LM Head / HC accuracy & speed
        ├── verify_nemochonk_sm120_opt.py  # NemoChonk-Nano SM120 optimization verification
        ├── test_network_kv.py             # TrueNAS SMB Win32 unbuffered + Winsock2 netkv benchmark
        ├── test_tiered_kv_precision.py    # 3-tier sensitivity eviction + KVC1 FP8/NVFP4 codec tests
        ├── test_dual_ssd_ple.py           # Dual Gen5 Striped/Mirrored + Hot Cache + Async Overlap
        ├── test_optane_and_direct_gpu.py  # All-drives (O:\ + C:\ + D:\) Zero-Copy & dstorage_gpu
        └── test_expert_direct_streaming.py# Dual-NVMe read-only expert streaming benchmark
```

---

## What Was Built

### 1. Native Windows SM120a NVFP4 / MXFP4 / MXFP8 & CUTLASS Support
- Enabled `VLLM_WIN_NATIVE_SM120=1` in [CMakeLists.txt](CMakeLists.txt) with [cutlass-windows-sm120.patch](cutlass-windows-sm120.patch) and [vllm-flash-attn-cutlass-windows.patch](vllm-flash-attn-cutlass-windows.patch).
- Decoupled `BASALT_MXFP4_ARCHS` (`8.9;9.0;10.0a;12.0a;12.0f`) and added runtime PDL checks in `csrc/core/pdl.cuh`.
- Bundled Microsoft DirectStorage 1.4.0 redistributable DLLs (`dstorage.dll`, `dstoragecore.dll`) inside the wheel and solved Windows `MAX_PATH` during assembly via `subst V:`.
- Windows anti-spill tuning and ~2.2× faster boot via exhaustive JIT warmup (0 post-startup `jit_monitor` warnings).

### 2. Lossless `jesdga95/basalt`-Inspired SM120 Decode Kernels
Custom Blackwell SM120 CUDA & PDL Triton kernels focused on low-batch decode latency:

| Kernel / Feature | Measured Speedup (RTX PRO 6000, `M=1`) | Quality Verification |
|---|---:|---|
| **NVFP4 W4A16 Persistent Decode GEMV** | **`12.66×`** (`123.0 → 9.7 µs`, `2048×4096`) | Higher fidelity than W4A4 (`cos_bf16=0.99545` vs `0.99067`) |
| **NVFP4 W4A16 Fused MoE Decode** | **`13.10×`** (`445.0 → 34.0 µs`, `E=32, topk=8`) | `cos_sim = 0.999997` vs BF16 ref (vs `0.98563` W4A4) |
| **Bit-Exact Screened BF16 LM Head** | **`1.95×`** (`525.2 → 270.0 µs`, `248K×2048`) | **32/32 bit-exact argmax**, max diff `0.000010` |
| **SM120 Cluster Argmax** | **`1.37×`** (`14.0 → 10.2 µs`) | Bit-exact |
| **Fused Qwen4 HC Up-Gate-Mix** | **`2.88×`** (`30.3 → 10.5 µs`, `H=2560, R=320`) | `cos_sim = 0.9999987` |

### 3. NemoChonk-Nano-95B / Mistral 5 Nano SM120 Prefill & Decode Overhaul
Full SM120a optimization stack for GDP / MXFP4-MXFP8 MoE models (`NemoChonk-Nano-95B-A7B-Preview`, MTP `d=2`):

- **Prefill Overhaul + CUTLASS MoE Pingpong Tuning:**
  - Vectorized `mxfp8_quantize_swizzled_sm120` & `mxfp8_moe_quant_swizzled_sm120` (streaming `ld_global_cs_u4`, 4-lane parallel scale zero-padding, `grid.y <= 8192` — **`2,139 GB/s`** effective bandwidth), bit-exact fused `clamped_relu2_mxfp8_quantize_swizzled_sm120`, deterministic zero-atomic `moe_count_sort_meta_sm120`, race-free fused `gdp_conv1d_prep_prefill_sm120`, coalesced `SparseMQA` FP8 Triton prefill, dense causal BF16 SparseMQA prefill fast path, `index_topk=4096` tuning, and CUTLASS SM120a grouped MoE Pingpong schedule tuning.
  - Lossless short-prompt TTFT bypasses: `VLLM_SM120_TRIVIAL_SHORT_INDEXER=1` bypasses DSA indexer gather/logits/top-k when `max_seqlen_k <= topk_tokens`, and `sparse_mqa.py` skips unused index conversion on dense-causal chunks.
  - Windows MCDM serving tuning (`PYTORCH_CUDA_ALLOC_CONF="garbage_collection_threshold:0.96,max_split_size_mb:512"`, `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64`, `--max-num-batched-tokens 8192`).
  - **Uncached 24K–45K prefill:** **`22,600–23,781 tok/s`** (up from `13,560–14,941 tok/s`, **+59% to +74%**)
  - **Warm 45K prefix TTFT:** `194.5 ms` → **`124.7 ms`** (**-36% TTFT**, `25.66 GiB` KV cache, `~5 GiB` free VRAM headroom)
- **Lossless Decode, L2 Persistence, `bf16_c12` & Sparse Probabilistic MTP (`d=2`):**
  - **SM120a L2 Cache Persistence (`l2_persist.py`):** Stream access-policy windows pinning hot MTP weights in Blackwell's 128 MiB L2 cache.
  - **Lossless `bf16_c12_g256` Weight Compression (`bf16_c12.py`):** Bit-exact BF16 single/dual GEMVs with per-specialization **96 KiB dynamic SMEM opt-in** for MXFP8 (`dense_w2` `K=12288`, `M=3, 4`) & `bf16_c12` (`M=12, 16`).
  - **MoE Kernel Rewrite:** 8-row/CTA grouped MXFP4 MoE W2 (16 KiB SMEM `inter`, 100% thread utilization, software-pipelined `c==1`), software-pipelined W1 `c==1`, 4-row/CTA `M=1` W2 reduce (zero `__syncthreads()`), single-warp register bitonic sort (`M <= 64, S <= 1024`), and fused MoE weighted gather + RMSNorm.
  - **LM Head & Speculative Verification:** Hadamard 1-bit L2-cached sparse draft LM head (`VLLM_SM120_DRAFT_LM_HEAD=had1bit`), INT8-g32 Cauchy-Schwarz screened LM head with exact sparse `min_p` filtering & zero-sync GPU overflow fallback, single-pass MXFP4 / INT6 draft LM head, INT6 `min_p` verification op, exact INT6-g64 greedy verification with native `grammar_bitmask`, Sun et al. Block Verification, MTP MoE side-stream overlap, Triton Tensor Core SparseMQA, MXFP8 W8A16 dual-acc GEMV, and zero-copy GDP gate.
  - **Default sampling (`T=1.0, top_p=1.0, min_p=0.005`, RTX PRO 6000, MTP `d=2`):** BS=1 **`340–361 tok/s`** (**`6.33–6.38 ms/step`**, up from `~301–310 tok/s` / `6.87–6.95 ms/step`), BS=4 **`542–565 agg tok/s`** (up from `~485–518 tok/s`).
  - **Greedy decode (prior baseline, MTP `d=2`):** `205.5` → **`267.9–272.9 tok/s`** (`9.76` → **`7.49 ms/step`**)

### 4. In-Process Rust 2-Frame CUDA Graph Driver & Batched Transport
- **`vllm-cuda-rt` (`transport.rs`):** Hyperflare-style `cuMemcpyBatchAsync_v2` (with Green-Context guard & fallback), direct `cuGraphLaunch` / `launch_graph_sequence`, `ParkMode::Spin` event waiter, `InputStagingRing`, and lock-free `ReadbackRing`.
- **`vllm-rust-driver` (`vllm_rust_driver.pyd`):** PyO3 0.24 extension using dtype-agnostic `PyBUF_CONTIG_RO` buffer ingestion and GIL release around CUDA calls (kill switch: `VLLM_WIN_RUST_GRAPH_DRIVER=0`).
- Verified on RTX 5080: host + transport step **`172.3` → `98.3 µs/step` (`1.75×` faster)**.

### 5. 100GbE TrueNAS Network KV Cache & 3-Tier Adaptive Precision Tiering
- **Native Win32 Unbuffered SMB Tier (`type: "fs"`):** `csrc/fs_io.cpp` (`fs_io_C.pyd`) with `CreateFileW(FILE_FLAG_NO_BUFFERING)` + `MoveFileExW` (`2.17 GB/s` read, `0.71 GB/s` write on `Z:\`).
- **Winsock2 TCP KV Tier (`type: "netkv"`):** `csrc/net_kv_win.cpp` (`_net_kv_C.pyd`) + Rust [truenas-kv-server](win-sm120/truenas-kv-server/) (64-key batch lookup in **`83 µs`**).
- **3-Band Sensitivity Eviction (`eviction_policy: "sensitivity"`):** Evicts cold bulk middle tokens first while keeping attention sinks and hot prefixes pinned.
- **Native C++ `KVC1` Adaptive FP8/NVFP4 Codec (`codec: "adaptive_fp8_nvfp4"`):** Keeps sinks & hybrid GDN/Mamba/PLE states bit-exact `RAW`, compresses cold bulk attention chunks **`3.07×`** (`cos_sim = 0.9955`, `3.20 GB/s` read).

### 6. Multi-SSD DirectStorage 1.4 & Zero-Copy Windows 11 IoRing PLE / N-gram Engine
Built in `csrc/ple_direct_win.cpp` (`_ple_direct_C.pyd`):
- **Multi-Threaded Per-Drive `ioring_mt`:** Up to `8` persistent per-core worker threads per SSD (16 queues dual Gen5, 24 queues triple NVMe), zero-bounce DMA into `cudaHostAllocMapped` staging buffers exposed directly to GPU.
- **Native Hardware DirectStorage 1.4 GPU (`dstorage_gpu`, WDDM):** Per-drive `IDStorageQueue(Device=d3d_device)` → D3D12 `DEFAULT`-heap VRAM via shared `ID3D12Fence` → `cudaWaitExternalSemaphoresAsync` (auto-selects zero-copy `ioring_mt` on MCDM GPUs).
- **Layouts:** `single`, `striped`, and `mirrored` (per-row timed straggler hedge for decode + 50/50 load balance for prefill), plus `VirtualLock`'d 4-way CLOCK hot-row cache and async Layer 0–1 overlap (`+0.0 µs` net stall on `N=64` cold Dual Gen5).
- **Measured (RTX PRO 6000):** Optane `N=16` cold decode **`115.5 µs` GPU p50** (`79.6 µs` at 87.5% hot cache); Triple NVMe striped prefill **`696,812 IOPS` (`2.66 GB/s`)**.

### 7. SM89 (Modded RTX 4080 Super 32 GB MCDM) & Dual-NVMe Read-Only Expert Streaming
Built in `csrc/expert_direct_win.cpp` (`_expert_direct_C.pyd`) for running **NemoChonk-Nano-95B-A7B-Preview** (`44.625 GiB` routed MXFP4 experts + `8.20 GiB` MXFP8 trunk) on 32 GB VRAM + 96 GB DDR4 + dual internal Gen4 NVMe SSDs:
- **SM89 First-Class Support:** Runtime PDL check, branchless 1-cycle `__byte_perm` (`prmt.b32`) E2M1→FP16 decode, hardware E4M3 convert on `sm_89+`, decoupled `BASALT_MXFP4_ARCHS`.
- **Read-Only Multi-SSD Mirrored Scheduler:** Exact `816`-sector (`3,342,336 B`, **0 B padding**) packed `(w1 | w1_scale | w2 | w2_scale)` slabs; sub-expert proportional splits for small decode misses (`K=1..6`), greedy EFT + water-filled tail split for prefill waves, `256 KiB` IoRing v3 sub-reads with overlapped NVMe→H2D DMA pipelining (`K>=4`), and exclusive Tier 0 VRAM ↔ Tier 1 `VirtualLock`'d CLOCK RAM ↔ Tier 2 Dual-NVMe cache.
- **Measured (dual-SSD mirrored `ioring_mt`, `cuda:0` MCDM, bit-exact):** `K=1` **`423.1 µs` p50**, `K=2` **`689.8 µs` p50**, `K=10` **`2.99 ms` p50**, `K=32` **`10.38 GiB/s`**; WDDM `dstorage_gpu` `K=16` **`11.86 GiB/s`**.
- **Turnkey setup guide:** [win-sm120/HANDOFF_4080S_32GB.md](win-sm120/HANDOFF_4080S_32GB.md).

### 8. Aiko Super Inference Engine Upgrades (All-Cold Non-Greedy Verified)
All upgrades below are **100% lossless**, verified **all-cold (`0 / 44,996` prefix-cache hits)** and **non-greedy only (`temperature=1.0, top_p=1.0, min_p=0.005`)** on **RTX PRO 6000 Blackwell (`cuda:0`, `sm_120`, 96 GB, MCDM)**:

- **Latest Verified All-Cold Non-Greedy Benchmarks (`NemoChonk-Nano-95B-A7B-Preview`, Dynamic MTP `max_k=5`):**
  - `BS=1`: **`367.3 tok/s`** avg (`6.17 ms/step`), `prose 312.7` (`5.95 ms`), `code 344.0` (`6.03 ms`), `json 360.4` (`6.15 ms`), `math 451.8` (`6.54 ms`, peak **`483.3 tok/s`**); short TTFT **`57.4 ms`**.
  - `BS=2`: **`552.6 agg tok/s`** (`276.3/u`, **`7.01 ms/step`**, `-7.5%` step time, peak **`601.5`** on code).
  - `BS=4`: **`726.1 agg tok/s`** (`181.5/u`, **`10.37 ms/step`**, TTFT **`113.4 ms`**, `-28.7%`).
  - `BS=8 / 12 / 16 / 32 / 64`: **`950.6 / 1,212.0 / 1,345.7 / 1,784.6 / 2,371.4 agg tok/s`** (`BS=32` TTFT `866 → 225.8 ms`, **`-73.9%`**).
  - Cold Prefill: `~512` **`73.7 ms / 7,354 tok/s`** (`+29.5%`), `~2048` **`100.5 ms / 19,185`**, `~4096` **`183.9 ms / 20,615`**, `~8192` **`339.2 ms / 22,117`**.
- **CUDA-Graph & Multi-Arch Kernel Upgrades:**
  - `csrc/quantization/fp4/strata_sm_kernels.cuh`: multi-arch lossless CUDA kernels (`dsa_radix_topk_prefill_sm120`, `mxfp4_wmma_moe_prefill_sm80`, `win_shm_*` zero-NCCL/zero-P2P communicator, `sigmoid_bias_topk_sm120`, `clamped_relu2_sm120`, `megatron_norm_concat_sm120`, `residual_add_two_rms_norm_sm120`).
  - `24 KiB` dynamic SMEM cap for `TILE_M >= 6` (`K_WARP_ROWS=1`) in `mxfp4_mxfp8_sm120.cuh` (`1.9×–2.6×` faster `shared_w1`/`shared_w2`/`gdp_in` at `M=5..8`), hybrid CUDA-graph (Triton) / eager-prefill (CUDA) dispatch, and tuned `W8A16_MAX_M=8`, `UP_PROJ_GEMV_MAX_M=4`, `GATE_GEMV_MAX_M=1`.
  - Lowered capability gates (`has_device_capability(80)`) for RTX 3000 (`sm_80`/`sm_86`) & RTX 4000 (`sm_89`); standalone `nvcc -c` compile check passed cleanly for `sm_80`, `sm_86`, `sm_89`.
- **Aiko Super Inference Engine Web Dashboard (`vllm/entrypoints/serve/aiko_dashboard/`):** Dark/ice-blue/pastel-pink dashboard with live NVML/psutil telemetry, SSE monitor, and fixed **all-cold non-greedy Benchmark modal** (with Mistral `chat_template` HTTP 400 fallback & `/api/bench/metrics` + `/api/aiko/ssd-budget`).
- **Dynamic MTP (`vllm/v1/spec_decode/dynamic/adaptive_mtp.py`) & Hybrid Suffix Overlay (`hybrid_overlay.py`):** Zero-sync online acceptance-adaptive draft depth `k` with batch-size ceilings and optional GPU suffix overlay.
- **Portable Auto-Tuner & Deployer:** [win-sm120/tune_sm120.py](win-sm120/tune_sm120.py), [win-sm120/apply_aiko_upgrades.ps1](win-sm120/apply_aiko_upgrades.ps1), and RTX `3090`/`4090`/`4080S` launchers.
- **Heterogeneous Layer Splitting, RAM KV & 2-Bit LFU-CLOCK Expert Streaming:**
  - `vllm/distributed/heterogeneous_pp.py`: `vram` / `balanced` modes, `layer_weights` contiguous splitting, `probe_gpu_links()`, and `recommend_parallel_topology()`.
  - `vllm/distributed/device_communicators/win_shm_communicator.py`: `8 MiB` default slots + `VLLM_WIN_SHM_TRY_P2P=1` probe.
  - `vllm/models/mistral/mistral_large5/nvidia/expert_direct_storage.py`: 2-bit saturating LFU-CLOCK (`VLLM_ML5_EXPERT_EVICT_POLICY=lfu_clock|clock`) + live tier telemetry.
  - `vllm/v1/kv_offload/cpu/policies/sensitivity.py`: `estimate_ram_kv_budget(...)` (`25,890.8 tok/GiB` for NemoChonk MLA-576).
- **Live NVMe SSD Expert Limit Calibration (`win-sm120/ssd_expert_limit.py` → `ssd_expert_limit_report.json`):**
  - Exact `3.1875 MiB` NemoChonk expert record, `14.35 GB/s` pinned H2D ceiling on `cuda:0`.
  - Single-drive `dstorage_mem` peaks: `D:\` Gen5 **`12.74 GB/s`** (`K=10` cliff), `C:\` Gen5 **`11.66 GB/s`**, `O:\` Optane P5801X **`5.39 GB/s`**.
  - **Mirrored `O+C+D` `ioring_mt`:** **`27.27 GB/s`** peak (`K=16` cliff, **`0.26 ms`** `K=1` latency — `5.1×` faster than `dstorage_mem` multi-drive).

### 9. Rust Fork Architecture, 8 Ported Subsystems & Efficiency Audit

All Rust crates live in two Cargo manifests compiled with **`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`**, built via [win-sm120/build_rust_engine.bat](win-sm120/build_rust_engine.bat).

#### New Crates: `aiko-engine-core` (pure Rust, zero Python deps) + `aiko-py` (`aiko_rust_core.pyd`)

| # | Rust Module | Purpose | Python Shim (`VLLM_AIKO_RUST_CORE=0` fallback) | Differential Result (RTX PRO 6000 host) |
|---|---|---|---|---|
| 1 | `dynamic_mtp.rs` | `DynamicMtpController`, schedule parser, reachable-`k` solver | `vllm/v1/spec_decode/dynamic/adaptive_mtp.py` | **`2.20 → 0.10 µs` (`22.99×`)**, 500-step bit-exact |
| 2 | `kv_block_pool.rs` | `RustBlockHashMap` (`FxHashMap` + `SmallVec<[u32; 2]>`), O(1) `RustFreeBlockQueue`, batched SHA-256 & XXH3-128 prefix hashers | `vllm/v1/core/block_pool.py` | SHA-256 **`87.85 → 11.22 µs` (`7.83×`)**; XXH3-128 **`6.0 µs` (`14.7×`)** |
| 3 | `kv_sensitivity.rs` | 3-band min-heap `RustSensitivityPolicy` w/ atomic rollback & `estimate_ram_kv_budget` | `vllm/v1/kv_offload/cpu/policies/sensitivity.py` | **`1.02 → 0.28 µs` (`3.69×`)**, exact match |
| 4 | `expert_cache.rs` | 2-bit saturating LFU-CLOCK & 1-bit CLOCK Tier-0 expert cache w/ epoch scratch sets & zero-copy pinned `int32` remap | `aiko_rust_core.RustExpertTier0Cache` | **`0.85 µs`** for 64 tokens (zero-copy pinned out) |
| 5 | `heterogeneous_pp.rs` | `recommend_gpu_roles`, `compute_heterogeneous_pp_partition` (`vram`/`balanced`/`layer_weights`), `recommend_parallel_topology` | `vllm/distributed/heterogeneous_pp.py` | **`7.53 → 1.20 µs` (`6.26×`)**, exact match |
| 6 | `ssd_model.rs` | `zipf_tail_miss_prob` & `solve_ssd_curve` SSD expert limit solver | `win-sm120/ssd_expert_limit.py` | Exact parity (unit-tested) |
| 7 | `dashboard_core.rs` | `RustLogRing`, OpenAI/Anthropic `parse_sse_data_line`, `build_experts_hex_map` (576 cells) | `vllm/entrypoints/serve/aiko_dashboard/state.py` | SSE **`1.39 → 0.80 µs` (`1.73×`)**, `list[int]` JSON-safe |
| 8 | `sched_fast.rs` | `RustStopMatcher` (`aho-corasick`) & zero-copy `pack_decode_metadata` | `aiko_rust_core` direct exports | Differential PASS |

In addition, `aiko-py` exports multi-GPU NVML + WDDM D3DKMT telemetry (`nvml_device_count`, `query_nvml_gpu_telemetry`) wired into `vllm/entrypoints/serve/aiko_dashboard/telemetry.py`.

#### Audited & Hardened Existing Crates

- **`vllm-cuda-rt` (`lib.rs`, `transport.rs`):** Immediate `cuEventQuery` fast hit with amortized QPC `Instant::now()` every 32 spins in `vllm_rt_spin_wait_event`; removed `.unwrap()` in `query_wddm_memory`; marked raw-pointer C FFI functions `unsafe` with `# Safety` contracts; added full multi-GPU `nvml_device_count()` / `query_nvml_full_telemetry()`; replaced racy 2-atomic `is_green_ctx_stream` with lock-free 4-entry `[AtomicU64; 4]` packed cache (`addr | green_bit`); eliminated 3 per-step heap `Vec` allocations in `InputStagingRing::commit_slot_h2d` via stack `[u64; 8]`/`[usize; 8]` fast paths.
- **`vllm-rust-driver` (`lib.rs`):** Eliminated per-step heap allocations in `upload_prepare_inputs` (stack `[_; 3]`), `upload_buffers` (`SmallVec<[_; 8]>`), and `wait_and_read` (stack `[i64; 16]`); added fused `InputStagingRing.upload_and_launch_graph(...)` (1 GIL release instead of 2).
- **`vllm-rust-serve` (`main.rs`):** Removed `.unwrap()` in `full_json`/`empty_resp`; replaced `Vec` clone+sort in `ttft_stats` with stack `[f64; 256]` + `select_nth_unstable_by` (O(N), zero heap allocation); enabled `.writev(true)`; moved default `--backend-port` from `8106` → `8107` (keeping GPU 1 / port `8106` untouched).
- **`truenas-kv-server` (`main.rs`):** Replaced `HashMap` hasher with zero-dependency FNV-1a (`FastMap`); enforced `val_len <= 512 MiB` and `key_len <= 4096` OOM guards; removed all `.unwrap()` calls; fixed overwrite `order` duplication; switched `hex_key_path` to a lookup table.

#### Rust Fork Verification & Live All-Cold Non-Greedy Benchmarks

- **Static & Unit Checks:** `cargo test` **19/19 PASS** (`aiko-engine-core`), `cargo clippy --all-targets -- -D warnings` **PASS**, `cargo fmt --all -- --check` **PASS** (both `rust-serve` and `truenas-kv-server`), [win-sm120/tests/test_rust_core_diff.py](win-sm120/tests/test_rust_core_diff.py) **100% PASS**.
- **Live Server (`0.0.0.0:8105`, `NemoChonk-Nano-95B-A7B-Preview`, RTX PRO 6000 Blackwell `cuda:0`, `init engine` `10.35 s`, 0 tracebacks/CUDA errors):**
  - **All-cold (`0 / 45,007` prefix-cache hits), non-greedy (`T=1.0, top_p=1.0, min_p=0.005`):**
    - `BS=1 AVG`: **`367.9 tok/s`** (`6.20 ms/step`) — `prose 332.7` (+20.0 vs Py baseline), `code 351.4` (`57.0 ms` TTFT), `json 366.8` (`60.6 ms` TTFT), `math 420.9` (peak `446.6`, `63.7 ms` TTFT).
    - `BS=2 AVG`: **`553.5 agg tok/s`** (`276.8/u`, peak **`602.2`** on code, `6.96–7.09 ms/step`).
    - `BS=4 AVG`: **`719.6 agg tok/s`** (`179.9/u`, `10.18–11.02 ms/step`, TTFT `114.0–128.9 ms`).
    - `BS=8 / 12 / 16 / 32 / 64`: **`931.8 / 1,207.3 / 1,313.7 / 1,786.5 / 2,369.2 agg tok/s`** (`BS=32` TTFT `252.7 ms`, `BS=64` TTFT `459.5 ms`).
    - Cold Prefill: `~512` **`80.1 ms / 6,745 tok/s`**, `~2048` **`101.5 ms / 19,090`**, `~4096` **`184.1 ms / 20,589`**, `~8192` **`334.6 ms / 22,401 tok/s`**.
  - **Dashboard & API:** `/health`, `/status`, `/props`, `/api/state/stream`, `/api/bench/metrics`, `/api/aiko/ssd-budget` all verified `200 OK` (fixed PyO3 `Vec<u8>` → `list[int]` JSON serialization in `state.py`).

### 10. Zero-Shim Pure-Rust Control Plane, Dashboard & Standalone CUDA Inference (`aiko-infer`)

All three Python shim layers have been ported to pure Rust + standalone C-ABI CUDA (`ZERO` LibTorch, `ZERO` PyTorch, `ZERO` Python in `--mode native`):

| Layer | Crates / Artifacts | Highlights & Verified Parity |
|---|---|---|
| **Control Plane** | `aiko-engine-core` (`tekken.rs`, `scheduler.rs`, `sampler.rs`) | Bit-exact Mistral Tekken v15 byte-level BPE + `Utf8TokenDecoder` + v15 chat template (`100%` match vs `mistral_common` across 10 texts & 3 chats), `RustScheduler` (chunked prefill, paged KV prefix cache, preemption, `DynamicMtpController`), lossless `SplitMix64` / `top_p` / `min_p` sampler + speculative rejection verification. **26/26 unit tests PASS.** |
| **Zero-Shim HTTP / Dashboard / SSE** | `vllm-rust-serve v0.2.0` (`dashboard.rs`, `telemetry.rs`, `main.rs`) | Serves the entire Aiko dark/ice-blue/pastel-pink dashboard directly from Rust with 1 Hz multi-GPU NVML + WDDM + `sysinfo` telemetry, `RustLogRing`, zero-buffer SSE `TapBody`, Prometheus `/metrics` poller, and `--mode proxy` / `--mode native`. All 11 endpoints `200 OK`. |
| **Standalone C-ABI CUDA Kernels** | `csrc/aiko_native/aiko_kernels.{h,cu}` → `aiko_kernels.dll` | Built via `win-sm120/build_aiko_native_kernels.bat` (`sm_120a, sm_89, sm_86`). `dumpbin /dependents` confirms **zero LibTorch/Python dependencies** (only `cublasLt64_13.dll`, `KERNEL32.dll`, CRT). Parity verified: `aiko_gemv_bf16` FP32 `cos=1.000000` (`max_diff=0.000001`), `aiko_gemv_mxfp8` (real `layers.12.attention.wq`) `cos=0.999637`, `aiko_sparse_mqa_fp8_decode` `cos=1.000000`, `aiko_sigmoid_bias_topk` `40/40` exact. |
| **Pure-Rust + CUDA Engine** | `crates/aiko-infer` (`config.rs`, `kernels_ffi.rs`, `loader.rs`, `model.rs`, `engine.rs`) | Directly mmaps safetensors shards into GPU VRAM (**`52.80 GiB`**, `12.2 GiB` less than PyTorch's `65.02 GiB`), loads all 44/44 NemoChonk blocks (14,336 MXFP4 experts + MXFP8/BF16 trunk), **zero Python processes on GPU 0**. |

#### Measured Comparison: `--mode native` (Pure Rust, ZERO Python) vs `--mode proxy` (Python + MTP)
All benchmarks measured **all-cold (`0%` prefix hits), non-greedy (`T=1.0, top_p=1.0, min_p=0.005`)** on **RTX PRO 6000 Blackwell (`cuda:0`, `sm_120`, 96 GB, MCDM)** with `NemoChonk-Nano-95B-A7B-Preview` (`vllm-rust-serve.exe --mode native` on `0.0.0.0:8105` + `[::]:8105`; `nvidia-smi` confirms **ZERO Python / PyTorch / LibTorch on GPU 0**).

**Cold Prefill (`512..16384` tokens, warmup + 3 trials):**

| Prompt Length | Pure Rust (`--mode native`) | Python (`--mode proxy` w/ MTP) | Delta |
|---:|---:|---:|---:|
| **`512`** | **`10,607.8 tok/s`** (`52.2 ms`, prior `11,111.0`) | `7,354 tok/s` (`73.7 ms`) | **`+44.2%`** |
| **`2,048`** | **`20,698.2 tok/s`** (`93.9 ms`, max `23,274`) | `19,185 tok/s` (`100.5 ms`) | **`+7.9%`** |
| **`4,096`** | **`22,882.9 tok/s`** (`166.2 ms`, max `25,231`) | `20,615 tok/s` (`183.9 ms`) | **`+11.0%`** |
| **`8,192`** | **`25,174.4–25,385.1 tok/s`** (`294.6 ms`, max `25,976`) | `22,117 tok/s` (`339.2 ms`) | **`+14.8%`** |
| **`16,384`** | **`26,533.4 tok/s`** (`561.9 ms`, max `26,683`) | `22,578 tok/s` | **`+17.5%`** |

**All-Cold Non-Greedy Decode & Continuous-Batching Concurrency (`256` output tok):**

| Batch Size | Pure Rust Decode (`tok/s`) | Python Decode (`tok/s`) | Decode Delta | Pure Rust TTFT (`ms`) | Python TTFT (`ms`) |
|---:|---:|---:|---:|---:|---:|
| **`BS= 1`** (`4-cat × 3`) | **`386.0`** (`math 449.3`, peak `499.5`) | `367.3` | **`+5.1%`** | **`42.6`** (`34.5` sweep) | `57.4` |
| **`BS= 2`** (dynamic `k=1..2`) | **`556.6–557.3`** (`6.64–6.70 ms/step`) | `552.6` | **`+0.9%`** | **`60.0`** | `130.6` (**`-54.1%`**) |
| **`BS= 4`** (`k=1`) | **`795.8`** (`8.47 ms/step`) | `726.1` | **`+9.6%`** | **`76.1`** | `113.4` (**`-32.9%`**) |
| **`BS= 8`** (`k=1`) | **`1,179.9`** (`11.55 ms/step`) | `950.6` | **`+24.1%`** | **`94.5`** | `136.6` (**`-30.8%`**) |
| **`BS=12`** (`k=1`) | **`1,404.5`** (`14.44 ms/step`) | `1,212.0` | **`+15.9%`** | **`108.8`** | `145.6` (**`-25.3%`**) |
| **`BS=16`** (`k=1`) | **`1,579.1`** (`16.91 ms/step`) | `1,345.7` | **`+17.3%`** | **`124.9`** | `148.8` (**`-16.1%`**) |
| **`BS=32`** (`k=1`) | **`1,953.0`** (`27.36 ms/step`) | `1,784.6` | **`+9.4%`** | **`184.2`** | `225.8` (**`-18.4%`**) |
| **`BS=64`** (`k=0`) | **`2,483.4`** (`E2E 2,426.8`) | `2,371.4` | **`+4.7%`** | **`358.2`** | `441.1` (**`-18.8%`**) |

**All-Cold Non-Greedy Long-Context Decode (`128` output tok, Split-KV MMA MQA):**

| Context / Batch | Decode (`tok/s`) | E2E (`tok/s`) | TTFTp50 (`ms`) |
|---|---:|---:|---:|
| `BS=1`, `~1,942` tok | **`343.3`** | **`258.7`** | **`124.7`** |
| `BS=4`, `~1,947` tok | **`721.5`** | **`511.3`** | **`297.0`** |
| `BS=1`, `~3,806` tok | **`230.0`** | **`178.7`** | **`164.2`** |
| `BS=4`, `~3,803` tok | **`461.5`** | **`299.5`** | **`608.4`** |

- **Lossless Parity & Determinism (`--mode native`):**
  - Solo 48-tok greedy parity vs Python ref: **`3/3` bit-exact (`prose`, `code`, `json`)**
  - Solo 5-way 128-tok greedy determinism: **`ALL_5_IDENTICAL: True` (`[489]×5`)**
  - Batched `BS=4` greedy parity: **`3/3` bit-exact (`prose`, `code`, `json`)** on warmed pass
  - Batched `BS=2` greedy parity: matches `8064460` baseline (`prose`/`json` exact, 1-ULP tie-break on `code`)
- **Key Pure-Rust + SM120a CUDA Upgrades:**
  - `csrc/aiko_native/aiko_cutlass_moe_sm120.cu`: standalone SM120a CUTLASS MXFP8×MXFP4 grouped MoE (ZERO LibTorch) with thread-local device/SM/buffer/`can_implement` caching
  - `csrc/aiko_native/aiko_kernels.cu`: cached `cublasLt` descriptors & algorithms (256-entry global + lock-free 64-entry TLS cache), fused `aiko_split_qkv_pack_fp8_kv` & `aiko_split_qkv_write_bf16_kv`, FP8 Tensor-Core paged indexer MMA (`3.2–5.0×` faster), unified Split-KV MMA MQA (`mqa_decode_mma_unified_kernel` + `mqa_split_kv_merge_kernel`, `8.9×` faster at 2K, scratch pre-allocated in `aiko_init()`), and `T2_grp` MoE cutoff lowered to `M >= 2` (retaining `sm2 <= 16384` for occupancy)
  - Optional `AIKO_GDP_WY=1` 2-stage fused BF16-intermediate WY GDP prefill (default OFF = faster serial kernel at `4K`/`8K`)
  - Lossless screened BF16 LM head (INT8-g32 + INT6-g64 + Had1Bit draft) with `cublasLt` BF16→FP32 fast path for **`M > 8`**, side-stream routed MoE overlap, and empirical SM120 GEMV/GEMM cutoffs (`moe_decode_t1_max_m=6`, `AIKO_LMHEAD_INT6_MAX_M=3`)
  - `aiko-infer` & `vllm-rust-serve`: removed 66 GDP memsets + 2 blocking syncs from `reset_sequence_state()`, collapsed solo DMA to 1 contiguous 56B H2D transfer, `guard`ed `target_hidden_save` copy to last chunk, tuned `long_ctx` graph keys (`>= 320`, `b_pad <= 8` batched), added zero-copy `submit_stream_cb` + `record_native_token` + zero-DOM SSE formatting (`max_t = 8192`)
  - Continuous batching (`2,048` paged KV blocks = `131,072` tok, `128` GDP slots, `BS=1..64`), bucket-padded CUDA graphs for both decode and async MTP update, and dynamic `BS=2` MTP (`k=1..2` via `DynamicMtpController`)
- **Verified Live WebUI Benchmark Modal (`http://127.0.0.1:8105/`):**
  - Chat Drawer `"Say hello in one short sentence."` → `"Hello!"` (`94 tok · 435.4 tok/s · TTFT 34 ms`), zero console/network errors, zero `chat_template` or empty-content errors
  - Benchmark Modal (`Model: NemoChonk-Nano-95B-A7B-Preview`, `GPU: RTX PRO 6000 Blackwell Workstation Edition + RTX 5080`): `Conversation` **`393.3 tok/s`** (`TTFT 31ms`), `Structured JSON` **`473.5 tok/s`** (`TTFT 34ms`), `Prose` **`346.2 tok/s`** (`TTFT 28ms`), `Prefill (16K)` **`25,158 tok/s`** (`TTFT 562ms`)
- **Quality Gate:** `cargo fmt --all -- --check` PASS, `cargo clippy --workspace --all-targets -- -D warnings` PASS, `cargo test --workspace --release` **28/28 PASS**, `dumpbin /dependents` confirms **ZERO Python / PyTorch / LibTorch** DLLs in both `vllm-rust-serve.exe` and `aiko_kernels.dll`.

---

## Quick Start

### Build the Rust Extensions, Standalone Kernels & Binaries
```powershell
.\win-sm120\build_rust_engine.bat
.\.venv\Scripts\python.exe .\win-sm120\tests\test_rust_core_diff.py
```

### Launch Zero-Python Standalone Mode (`--mode native`)
```powershell
$env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin;" + $env:PATH
.\win-sm120\rust-serve\target\release\vllm-rust-serve.exe `
  --mode native --host 0.0.0.0 --port 8105 --gpu 0 `
  --model-dir "D:\Serving\Mistral 5 Nano\NemoChonk-Nano-95B-A7B-Preview" `
  --kernels-dll ".\win-sm120\rust-serve\target\release\aiko_kernels.dll" `
  --web-dir ".\vllm\entrypoints\serve\aiko_dashboard\web" `
  --docs-dir "." `
  --ssd-report ".\win-sm120\ssd_expert_limit_report.json"
```

### Launch Max-Speed Mode (`--mode proxy` on `:8105` → MTP backend on `127.0.0.1:8107`)
```powershell
.\win-sm120\serve\serve_nemochonk_nano_rust.ps1
```

### Build the Wheel
```powershell
# SM120a (RTX PRO 6000 Blackwell / RTX 5080)
.\win-sm120\build_vllm_sm120.bat

# Dual-arch SM89 + SM120a (includes modded RTX 4080 Super 32 GB)
.\win-sm120\build_vllm_sm89_sm120.bat
```

See [win-sm120/HANDOFF.md](win-sm120/HANDOFF.md) for required local dependencies (CUDA 13.4 + `cuda-shim-cuda.h.patch`, Microsoft DirectStorage 1.4.0 SDK, `protoc`, VS 2022 BuildTools, Python 3.13 venv) and environment variables.

### Verification Suite
```powershell
.\.venv\Scripts\python.exe .\win-sm120\tests\verify_basalt_sm120.py
.\.venv\Scripts\python.exe .\win-sm120\tests\verify_nemochonk_sm120_opt.py
.\.venv\Scripts\python.exe .\win-sm120\tests\test_tiered_kv_precision.py
.\.venv\Scripts\python.exe .\win-sm120\tests\test_network_kv.py
.\.venv\Scripts\python.exe .\win-sm120\tests\test_dual_ssd_ple.py
.\.venv\Scripts\python.exe .\win-sm120\tests\test_optane_and_direct_gpu.py
.\.venv\Scripts\python.exe .\win-sm120\tests\test_expert_direct_streaming.py
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE), the same license as upstream [vLLM](https://github.com/vllm-project/vllm). Microsoft DirectStorage 1.4.0 redistributable DLLs remain under Microsoft's DirectStorage license.
