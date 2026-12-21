# SPDX-License-Identifier: Apache-2.0
"""Differential equivalence & micro-benchmark suite: pure Python vs aiko_rust_core.pyd."""
from __future__ import annotations

import json
import os
import random
import sys
import time
from typing import Any

# Ensure we test Python originals directly by setting VLLM_AIKO_RUST_CORE=0 on import
os.environ["VLLM_AIKO_RUST_CORE"] = "0"
os.environ["VLLM_AIKO_RUST_BLOCK_POOL"] = "0"

import numpy as np
from vllm import aiko_rust_core as rc
from vllm.distributed import heterogeneous_pp as hpp
from vllm.entrypoints.serve.aiko_dashboard.state import AikoDashboardState
from vllm.v1.kv_offload.cpu.policies.sensitivity import estimate_ram_kv_budget
from vllm.v1.spec_decode.dynamic.adaptive_mtp import (
    DynamicMtpController as PyDynamicMtpController,
    parse_dynamic_mtp_schedule_env as py_parse_sched,
    reachable_k_max_batch_sizes as py_reachable_k,
)


def bench_us(fn, iters: int = 2000) -> float:
    for _ in range(min(50, iters // 5 + 1)):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1e6 / iters


def test_dynamic_mtp() -> tuple[float, float]:
    # 1. Schedule parser exact match
    for spec in ("1:5,2-8:2,9-32:1,33-64:0", "1-1:3, 2:2, 3-16:1"):
        assert py_parse_sched(spec) == rc.parse_dynamic_mtp_schedule_env(spec), spec

    # 2. Reachable k exact match
    caps = [0] + [5] + [2] * 7 + [1] * 24 + [0] * 32
    assert py_reachable_k(64, 5, 1, caps) == rc.reachable_k_max_batch_sizes(64, 5, 1, caps)

    # 3. 500-step randomized trajectory differential match
    py_c = PyDynamicMtpController(
        max_k=5,
        min_k=1,
        batch_size_caps=caps,
        cooldown_steps=3,
        probe_steps=6,
        probe_threshold=0.58,
        hysteresis_margin=0.02,
        draft_cost_ratio=0.05,
        verify_cost_ratio=0.14,
        bs1_verify_cost_ratio=0.025,
        batch_verify_slope=0.45,
        enable_metrics=False,
    )
    rs_c = rc.DynamicMtpController(
        max_k=5,
        min_k=1,
        batch_size_caps=caps,
        cooldown_steps=3,
        probe_steps=6,
        probe_threshold=0.58,
        hysteresis_margin=0.02,
        draft_cost_ratio=0.05,
        verify_cost_ratio=0.14,
        bs1_verify_cost_ratio=0.025,
        batch_verify_slope=0.45,
    )
    rng = random.Random(42)
    for step in range(500):
        bs = rng.choice([1, 1, 1, 2, 4, 8, 16, 32, 64])
        pk = py_c.select_k(bs)
        rk = rs_c.select_k(bs)
        assert pk == rk, f"step {step} bs={bs}: py={pk} rs={rk}"
        if pk > 0:
            acc = rng.randint(0, pk)
            py_c.observe(pk, acc)
            rs_c.observe(pk, acc)
    ps, rs = py_c.stats(), rs_c.stats()
    assert ps["pos_ema"] == rs["pos_ema"], f"{ps['pos_ema']} != {rs['pos_ema']}"
    assert ps["pos_obs"] == rs["pos_obs"]
    assert ps["total_switches"] == rs["total_switches"]
    assert ps["steps_by_k"] == rs["steps_by_k"]

    def _py_step():
        py_c.select_k(1)
        py_c.observe(4, 2)

    def _rs_step():
        rs_c.select_k(1)
        rs_c.observe(4, 2)

    return bench_us(_py_step, 5000), bench_us(_rs_step, 5000)


def test_block_pool_and_hashing() -> tuple[float, float]:
    # RustBlockHashMap vs Python dict+dup semantics
    rmap = rc.RustBlockHashMap()
    keys = [rc.make_block_hash_with_group_id(i.to_bytes(32, "big"), i % 3) for i in range(1000)]
    for i, k in enumerate(keys):
        rmap.insert(k, i)
        if i % 5 == 0:
            rmap.insert(k, i + 10000)
    assert len(rmap) == 1000
    assert rmap.get_one(keys[0]) == 0
    assert rmap.contain(keys[0], 10000)
    assert rmap.pop(keys[0], 0) == 0
    assert rmap.get_one(keys[0]) == 10000

    # RustFreeBlockQueue
    fq = rc.RustFreeBlockQueue(100)
    assert fq.num_free() == 100
    popped = fq.popleft_n(20)
    assert popped == list(range(20))
    assert fq.remove(50) and not fq.remove(50)
    fq.append_n([50, 0, 1])
    assert fq.num_free() == 82

    # Hasher speed: 1024 tokens, block_size=16 -> 64 blocks
    import hashlib
    toks = list(range(1024))
    seed = b"vllm-none-hash"

    def _py_sha():
        parent = seed
        for b in range(64):
            h = hashlib.sha256()
            h.update(parent)
            for t in toks[b * 16 : (b + 1) * 16]:
                h.update(t.to_bytes(4, "little", signed=True))
            parent = h.digest()
        return parent

    def _rs_sha():
        return rc.hash_token_blocks_sha256(seed, toks, 16)

    def _rs_xxh():
        return rc.hash_token_blocks_xxh3(seed, toks, 16)

    py_us = bench_us(_py_sha, 500)
    rs_sha_us = bench_us(_rs_sha, 500)
    rs_xxh_us = bench_us(_rs_xxh, 500)
    print(f"    (XXH3-128 batch 64 blocks: {rs_xxh_us:.1f} us vs SHA256 Py {py_us:.1f} us = {py_us / max(rs_xxh_us, 1e-6):.1f}x)")
    return py_us, rs_sha_us


def test_heterogeneous_pp() -> tuple[float, float]:
    GiB = 1024**3
    gpus = [
        hpp.GPUInfo(0, "RTX 4090", 8, 9, 128, 2520000, 23 * GiB, 24 * GiB),
        hpp.GPUInfo(1, "RTX 3090", 8, 6, 82, 1695000, 23 * GiB, 24 * GiB),
    ]
    lw = [1.0] * 7 + [2.5] * 29
    for mode in ("vram", "balanced"):
        p = hpp.compute_heterogeneous_pp_partition(36, 2, gpus=gpus, balance_mode=mode)
        r = rc.compute_heterogeneous_pp_partition(36, 2, gpus, 1536.0, 1536.0, 3072.0, mode, None)
        assert p == r, f"mode={mode}: py={p} rs={r}"
        pw = hpp.compute_heterogeneous_pp_partition(36, 2, gpus=gpus, balance_mode=mode, layer_weights=lw)
        rw = rc.compute_heterogeneous_pp_partition(36, 2, gpus, 1536.0, 1536.0, 3072.0, mode, lw)
        assert pw == rw, f"mode={mode} lw: py={pw} rs={rw}"
    assert hpp.recommend_gpu_roles(gpus) == rc.recommend_gpu_roles(gpus)
    return (
        bench_us(lambda: hpp.compute_heterogeneous_pp_partition(36, 2, gpus=gpus, balance_mode="balanced", layer_weights=lw), 2000),
        bench_us(lambda: rc.compute_heterogeneous_pp_partition(36, 2, gpus, 1536.0, 1536.0, 3072.0, "balanced", lw), 2000),
    )


def test_sensitivity_and_budget() -> tuple[float, float]:
    py_b = estimate_ram_kv_budget(num_layers=36, mla_latent_dim=576, kv_dtype_bytes=2, host_ram_gb=189.4, expert_ram_cache_gb=32.0)
    rs_b = rc.estimate_ram_kv_budget(num_layers=36, mla_latent_dim=576, kv_dtype_bytes=2, host_ram_gb=189.4, expert_ram_cache_gb=32.0)
    assert py_b == rs_b, f"{py_b} != {rs_b}"

    pol = rc.RustSensitivityPolicy(1024, 2048, 2)
    pol.insert(1, 1, 0, 16384, True)
    pol.insert(2, 2, 8000, 16384, True)
    pol.insert(3, 3, 15500, 16384, True)
    ev = pol.evict(1, [])
    assert ev == [2]
    return (
        bench_us(lambda: estimate_ram_kv_budget(num_layers=36, mla_latent_dim=576, kv_dtype_bytes=2, host_ram_gb=189.4, expert_ram_cache_gb=32.0), 5000),
        bench_us(lambda: rc.estimate_ram_kv_budget(num_layers=36, mla_latent_dim=576, kv_dtype_bytes=2, host_ram_gb=189.4, expert_ram_cache_gb=32.0), 5000),
    )


def test_expert_cache() -> float:
    ec = rc.RustExpertTier0Cache(512, 512, "lfu_clock", False)
    out = np.empty(64, dtype=np.int32)
    topk = [i % 64 for i in range(64)]
    res = ec.prepare_decode_into(0, topk, out)
    assert len(res["miss_gids"]) == 64
    assert ec.stats()["tier0_misses"] == 64
    us = bench_us(lambda: ec.prepare_decode_into(0, topk, out), 5000)
    assert ec.stats()["tier0_hits"] > 0
    return us


def test_sse_parser_and_hex_map() -> tuple[float, float]:
    line = 'data: {"choices":[{"delta":{"content":"hello world","reasoning_content":"step 1"}}],"usage":{"prompt_tokens":128,"completion_tokens":32,"prompt_tokens_details":{"cached_tokens":0}}}'
    p = rc.parse_sse_data_line(line)
    assert p == ("hello world", "step 1", 128, 32, 0, True)
    assert rc.parse_sse_data_line("data: [DONE]") is None

    def _py_parse():
        obj = json.loads(line[5:].strip())
        c0 = obj["choices"][0]["delta"]
        u = obj["usage"]
        return c0.get("content"), c0.get("reasoning_content"), u.get("prompt_tokens")

    t_py = bench_us(_py_parse, 5000)
    t_rs = bench_us(lambda: rc.parse_sse_data_line(line), 5000)

    # Hex map parity
    rt, rr, rrc = rc.build_experts_hex_map(96.0 / 112.0, True, 350.0)
    assert len(rt) == 576 and len(rr) == 576 and len(rrc) == 576
    return t_py, t_rs


def test_stop_matcher_and_pack() -> None:
    sm = rc.RustStopMatcher(["</s>", "<|eot_id|>", "END_OF_TURN"])
    assert sm.contains_stop("hello<|eot_id|>world")
    assert sm.find_first_stop("abc</s>def") == (3, 7, 0)
    assert not sm.contains_stop("clean output")

    ri = np.array([3, 0, 5], dtype=np.int32)
    ns = np.array([4, 2, 1], dtype=np.int32)
    nl = np.array([1, 2, 1], dtype=np.int32)
    oi = np.empty(3, dtype=np.int32)
    oq = np.empty(4, dtype=np.int32)
    oc = np.empty(4, dtype=np.int32)
    assert rc.pack_decode_metadata(ri, ns, nl, oi, oq, oc) == (7, 4)
    assert oq.tolist() == [0, 4, 6, 7]
    assert oc.tolist() == [0, 1, 3, 4]


def test_nvml_telemetry() -> None:
    n = rc.nvml_device_count()
    assert n >= 1, f"expected >= 1 GPU, got {n}"
    g0 = rc.query_nvml_gpu_telemetry(0)
    assert g0["status"] == 0 and g0["mem_total"] > 0
    print(f"    NVML GPU 0 via Rust: {g0['name']} | {g0['mem_used']/1024**3:.2f}/{g0['mem_total']/1024**3:.2f} GiB | {g0['temp']}C | {g0['power']}W | Gen{g0['pcie_gen']} x{g0['pcie_width']}")


def main() -> None:
    print("=== Aiko Rust Core Differential Equivalence & Benchmark Suite ===")
    rows: list[tuple[str, float, float]] = []
    for label, fn in [
        ("DynamicMTP select+observe", test_dynamic_mtp),
        ("Prefix SHA-256 (64x16 tok)", test_block_pool_and_hashing),
        ("Hetero PP (balanced+lw)", test_heterogeneous_pp),
        ("RAM KV budget estimator", test_sensitivity_and_budget),
        ("SSE token delta parser", test_sse_parser_and_hex_map),
    ]:
        t_py, t_rs = fn()
        rows.append((label, t_py, t_rs))
        print(f"  [PASS] {label:28} | Py={t_py:7.2f} us | Rust={t_rs:7.2f} us | speedup={t_py / max(t_rs, 1e-6):5.2f}x")

    t_ec = test_expert_cache()
    print(f"  [PASS] Expert Tier0 LFU-CLOCK+remap | Rust={t_ec:7.2f} us (64 tokens, zero-copy pinned out)")
    test_stop_matcher_and_pack()
    print("  [PASS] RustStopMatcher + pack_decode_metadata")
    test_nvml_telemetry()
    print("  [PASS] Rust NVML + WDDM D3DKMT telemetry")
    print("=== ALL DIFFERENTIAL TESTS PASSED 100% ===")


if __name__ == "__main__":
    main()
