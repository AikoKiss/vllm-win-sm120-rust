//! PyO3 0.24 extension module `aiko_rust_core.pyd`.
//!
//! Exposes all 8 pure-Rust subsystems from `aiko-engine-core` plus direct
//! Windows NVML/D3DKMT telemetry from `vllm-cuda-rt`.

use aiko_engine_core::{
    dashboard_core::{self, RustLogRing as CoreLogRing},
    dynamic_mtp::{self, DynamicMtpConfig, DynamicMtpController as CoreMtpCtrl},
    expert_cache::{EvictPolicy, RustExpertTier0Cache as CoreExpertCache},
    heterogeneous_pp::{self, GpuLinkSpec, GpuSpec},
    kv_block_pool::{
        self, RustBlockHashMap as CoreBlockHashMap, RustFreeBlockQueue as CoreFreeBlockQueue,
    },
    kv_sensitivity::{self, RustSensitivityPolicy as CoreSensitivityPolicy},
    sched_fast::{self, RustStopMatcher as CoreStopMatcher},
    ssd_model,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};
use rustc_hash::FxHashSet;
use std::mem::MaybeUninit;

fn map_core_err(msg: String) -> PyErr {
    if let Some(rest) = msg.strip_prefix("ValueError: ") {
        PyValueError::new_err(rest.to_string())
    } else if let Some(rest) = msg.strip_prefix("RuntimeError: ") {
        PyRuntimeError::new_err(rest.to_string())
    } else {
        PyRuntimeError::new_err(msg)
    }
}

/// RAII writable contiguous `i32` buffer view (`PyBUF_WRITABLE`).
struct MutI32Buf {
    view: ffi::Py_buffer,
}

impl MutI32Buf {
    fn get(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut view = MaybeUninit::<ffi::Py_buffer>::uninit();
        // SAFETY: `obj` is a live Python object and `view` is valid stack storage.
        let rc = unsafe {
            ffi::PyObject_GetBuffer(
                obj.as_ptr(),
                view.as_mut_ptr(),
                ffi::PyBUF_WRITABLE | ffi::PyBUF_C_CONTIGUOUS,
            )
        };
        if rc != 0 {
            return Err(PyErr::fetch(obj.py()));
        }
        // SAFETY: `PyObject_GetBuffer` succeeded and initialized `view`.
        let view = unsafe { view.assume_init() };
        if view.len < 0 || !(view.len as usize).is_multiple_of(std::mem::size_of::<i32>()) {
            let mut v = view;
            // SAFETY: releasing a valid acquired buffer view.
            unsafe { ffi::PyBuffer_Release(&mut v) };
            return Err(PyValueError::new_err(
                "Expected i32-aligned contiguous writable buffer",
            ));
        }
        Ok(Self { view })
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [i32] {
        let n = (self.view.len as usize) / std::mem::size_of::<i32>();
        if n == 0 {
            return &mut [];
        }
        // SAFETY: buffer is writable, C-contiguous, and length is a multiple of 4.
        unsafe { std::slice::from_raw_parts_mut(self.view.buf.cast::<i32>(), n) }
    }
}

impl Drop for MutI32Buf {
    fn drop(&mut self) {
        // SAFETY: `self.view` was acquired via `PyObject_GetBuffer`.
        unsafe { ffi::PyBuffer_Release(&mut self.view) };
    }
}

/// RAII read-only contiguous `i32` buffer view.
struct RoI32Buf {
    view: ffi::Py_buffer,
}

impl RoI32Buf {
    fn get(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut view = MaybeUninit::<ffi::Py_buffer>::uninit();
        // SAFETY: `obj` is a live Python object and `view` is valid stack storage.
        let rc = unsafe {
            ffi::PyObject_GetBuffer(obj.as_ptr(), view.as_mut_ptr(), ffi::PyBUF_CONTIG_RO)
        };
        if rc != 0 {
            return Err(PyErr::fetch(obj.py()));
        }
        // SAFETY: `PyObject_GetBuffer` succeeded.
        let view = unsafe { view.assume_init() };
        if view.len < 0 || !(view.len as usize).is_multiple_of(std::mem::size_of::<i32>()) {
            let mut v = view;
            // SAFETY: releasing acquired buffer view.
            unsafe { ffi::PyBuffer_Release(&mut v) };
            return Err(PyValueError::new_err(
                "Expected i32-aligned contiguous read-only buffer",
            ));
        }
        Ok(Self { view })
    }

    #[inline]
    fn as_slice(&self) -> &[i32] {
        let n = (self.view.len as usize) / std::mem::size_of::<i32>();
        if n == 0 {
            return &[];
        }
        // SAFETY: buffer is read-only, C-contiguous, and length is a multiple of 4.
        unsafe { std::slice::from_raw_parts(self.view.buf.cast::<i32>(), n) }
    }
}

impl Drop for RoI32Buf {
    fn drop(&mut self) {
        // SAFETY: `self.view` was acquired via `PyObject_GetBuffer`.
        unsafe { ffi::PyBuffer_Release(&mut self.view) };
    }
}

// ============================================================================
// 1. Dynamic MTP
// ============================================================================

#[pyfunction]
fn parse_dynamic_mtp_schedule_env(spec: &str) -> PyResult<Vec<(i64, i64, i64)>> {
    dynamic_mtp::parse_dynamic_mtp_schedule_env(spec).map_err(map_core_err)
}

#[pyfunction]
#[pyo3(signature = (max_num_seqs, max_k, min_k=0, batch_size_caps=None))]
fn reachable_k_max_batch_sizes(
    py: Python<'_>,
    max_num_seqs: i64,
    max_k: i64,
    min_k: i64,
    batch_size_caps: Option<Vec<i64>>,
) -> PyResult<Py<PyDict>> {
    let map = dynamic_mtp::reachable_k_max_batch_sizes(
        max_num_seqs,
        max_k,
        min_k,
        batch_size_caps.as_deref(),
    );
    let d = PyDict::new(py);
    for (k, v) in map {
        d.set_item(k, v)?;
    }
    Ok(d.unbind())
}

#[pyclass(name = "DynamicMtpController")]
struct PyDynamicMtpController {
    inner: CoreMtpCtrl,
}

#[pymethods]
impl PyDynamicMtpController {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        max_k,
        min_k=0,
        batch_size_caps=None,
        ema_alpha=0.15,
        cooldown_steps=4,
        probe_steps=10,
        probe_threshold=0.62,
        hysteresis_margin=0.02,
        draft_cost_ratio=0.08,
        verify_cost_ratio=0.035,
        bs1_verify_cost_ratio=None,
        batch_verify_slope=0.08
    ))]
    fn new(
        max_k: i64,
        min_k: i64,
        batch_size_caps: Option<Vec<i64>>,
        ema_alpha: f64,
        cooldown_steps: i64,
        probe_steps: i64,
        probe_threshold: f64,
        hysteresis_margin: f64,
        draft_cost_ratio: f64,
        verify_cost_ratio: f64,
        bs1_verify_cost_ratio: Option<f64>,
        batch_verify_slope: f64,
    ) -> PyResult<Self> {
        let inner = CoreMtpCtrl::new(DynamicMtpConfig {
            max_k,
            min_k,
            batch_size_caps,
            ema_alpha,
            cooldown_steps,
            probe_steps,
            probe_threshold,
            hysteresis_margin,
            draft_cost_ratio,
            verify_cost_ratio,
            bs1_verify_cost_ratio,
            batch_verify_slope,
        })
        .map_err(map_core_err)?;
        Ok(Self { inner })
    }

    fn observe(&mut self, num_draft_tokens: i64, num_accepted: i64) {
        self.inner.observe(num_draft_tokens, num_accepted);
    }

    fn select_k(&mut self, batch_size: i64) -> i64 {
        self.inner.select_k(batch_size)
    }

    #[getter]
    fn current_k(&self) -> i64 {
        self.inner.current_k
    }

    #[getter]
    fn pos_ema(&self) -> Vec<f64> {
        self.inner.pos_ema.clone()
    }

    #[getter]
    fn pos_obs(&self) -> Vec<i64> {
        self.inner.pos_obs.clone()
    }

    #[getter]
    fn total_switches(&self) -> i64 {
        self.inner.total_switches
    }

    fn stats(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let st = self.inner.stats();
        let d = PyDict::new(py);
        d.set_item("current_k", st.current_k)?;
        d.set_item("max_k", st.max_k)?;
        d.set_item("min_k", st.min_k)?;
        d.set_item("pos_ema", st.pos_ema)?;
        d.set_item("pos_obs", st.pos_obs)?;
        d.set_item("total_switches", st.total_switches)?;
        let sbk = PyDict::new(py);
        for (k, v) in st.steps_by_k {
            sbk.set_item(k, v)?;
        }
        d.set_item("steps_by_k", sbk)?;
        Ok(d.unbind())
    }
}

// ============================================================================
// 2. KV Block Pool & Prefix Hasher
// ============================================================================

#[pyclass(name = "RustBlockHashMap")]
struct PyRustBlockHashMap {
    inner: CoreBlockHashMap,
}

#[pymethods]
impl PyRustBlockHashMap {
    #[new]
    #[pyo3(signature = (capacity=0))]
    fn new(capacity: usize) -> Self {
        Self {
            inner: if capacity > 0 {
                CoreBlockHashMap::with_capacity(capacity)
            } else {
                CoreBlockHashMap::new()
            },
        }
    }

    fn get_one(&self, key: &[u8]) -> Option<u32> {
        self.inner.get_one(key)
    }

    fn contain(&self, key: &[u8], block_id: u32) -> bool {
        self.inner.contain(key, block_id)
    }

    fn insert(&mut self, key: &[u8], block_id: u32) {
        self.inner.insert(key, block_id);
    }

    fn pop(&mut self, key: &[u8], block_id: u32) -> Option<u32> {
        self.inner.pop(key, block_id)
    }

    fn clear(&mut self) {
        self.inner.clear();
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }
}

#[pyclass(name = "RustFreeBlockQueue")]
struct PyRustFreeBlockQueue {
    inner: CoreFreeBlockQueue,
}

#[pymethods]
impl PyRustFreeBlockQueue {
    #[new]
    fn new(num_blocks: usize) -> PyResult<Self> {
        Ok(Self {
            inner: CoreFreeBlockQueue::new(num_blocks).map_err(map_core_err)?,
        })
    }

    fn num_free(&self) -> usize {
        self.inner.num_free()
    }

    fn popleft(&mut self) -> Option<u32> {
        self.inner.popleft()
    }

    fn popleft_n(&mut self, n: usize) -> PyResult<Vec<u32>> {
        self.inner.popleft_n(n).map_err(map_core_err)
    }

    fn remove(&mut self, block_id: usize) -> bool {
        self.inner.remove(block_id)
    }

    fn append(&mut self, block_id: usize) -> bool {
        self.inner.append(block_id)
    }

    fn append_n(&mut self, ids: Vec<u32>) {
        self.inner.append_n(&ids);
    }
}

#[pyfunction]
fn make_block_hash_with_group_id(py: Python<'_>, block_hash: &[u8], group_id: u32) -> Py<PyBytes> {
    PyBytes::new(
        py,
        &kv_block_pool::make_block_hash_with_group_id(block_hash, group_id),
    )
    .unbind()
}

#[pyfunction]
#[pyo3(signature = (parent_hash, token_ids, block_size, salt=None))]
fn hash_token_blocks_sha256(
    py: Python<'_>,
    parent_hash: &[u8],
    token_ids: Vec<i32>,
    block_size: usize,
    salt: Option<&[u8]>,
) -> PyResult<Py<PyList>> {
    let salt_bytes = salt.unwrap_or(&[]);
    let hashes = py.allow_threads(|| {
        kv_block_pool::hash_token_blocks_sha256(parent_hash, &token_ids, block_size, salt_bytes)
    });
    let list = PyList::empty(py);
    for h in hashes {
        list.append(PyBytes::new(py, &h))?;
    }
    Ok(list.unbind())
}

#[pyfunction]
#[pyo3(signature = (parent_hash, token_ids, block_size, salt=None))]
fn hash_token_blocks_xxh3(
    py: Python<'_>,
    parent_hash: &[u8],
    token_ids: Vec<i32>,
    block_size: usize,
    salt: Option<&[u8]>,
) -> PyResult<Py<PyList>> {
    let salt_bytes = salt.unwrap_or(&[]);
    let hashes = py.allow_threads(|| {
        kv_block_pool::hash_token_blocks_xxh3(parent_hash, &token_ids, block_size, salt_bytes)
    });
    let list = PyList::empty(py);
    for h in hashes {
        list.append(PyBytes::new(py, &h))?;
    }
    Ok(list.unbind())
}

// ============================================================================
// 3. KV Sensitivity Policy & RAM Budget
// ============================================================================

#[pyclass(name = "RustSensitivityPolicy")]
struct PyRustSensitivityPolicy {
    inner: CoreSensitivityPolicy,
}

#[pymethods]
impl PyRustSensitivityPolicy {
    #[new]
    #[pyo3(signature = (sink_tokens=1024, tail_tokens=2048, hot_reuse_threshold=2))]
    fn new(sink_tokens: i64, tail_tokens: i64, hot_reuse_threshold: i32) -> Self {
        Self {
            inner: CoreSensitivityPolicy::new(sink_tokens, tail_tokens, hot_reuse_threshold),
        }
    }

    #[pyo3(signature = (key, recency, position=None, req_total_tokens=None, is_evictable=true))]
    fn insert(
        &mut self,
        key: u64,
        recency: i64,
        position: Option<i64>,
        req_total_tokens: Option<i64>,
        is_evictable: bool,
    ) {
        self.inner
            .insert(key, recency, position, req_total_tokens, is_evictable);
    }

    fn remove(&mut self, key: u64) {
        self.inner.remove(key);
    }

    #[pyo3(signature = (key, recency, position=None, req_total_tokens=None))]
    fn on_access(
        &mut self,
        key: u64,
        recency: i64,
        position: Option<i64>,
        req_total_tokens: Option<i64>,
    ) {
        self.inner
            .on_access(key, recency, position, req_total_tokens);
    }

    #[pyo3(signature = (items, req_total_tokens=None))]
    fn on_finished_batch(
        &mut self,
        items: Vec<(u64, Option<i64>, bool)>,
        req_total_tokens: Option<i64>,
    ) {
        self.inner.on_finished_batch(&items, req_total_tokens);
    }

    fn mark_evictable(&mut self, key: u64) {
        self.inner.mark_evictable(key);
    }

    fn mark_non_evictable(&mut self, key: u64) {
        self.inner.mark_non_evictable(key);
    }

    fn evict(&mut self, n: usize, protected: Vec<u64>) -> Option<Vec<u64>> {
        let prot: FxHashSet<u64> = protected.into_iter().collect();
        self.inner.evict(n, &prot)
    }

    fn clear(&mut self) {
        self.inner.clear();
    }

    fn evictable_len(&self) -> usize {
        self.inner.evictable_len()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    *,
    num_layers,
    num_kv_heads=1,
    head_dim=128,
    kv_dtype_bytes=2,
    mla_latent_dim=None,
    host_ram_gb=0.0,
    expert_ram_cache_gb=0.0,
    reserved_os_ram_gb=24.0,
    target_kv_ram_gb=None
))]
fn estimate_ram_kv_budget(
    py: Python<'_>,
    num_layers: i64,
    num_kv_heads: i64,
    head_dim: i64,
    kv_dtype_bytes: i64,
    mla_latent_dim: Option<i64>,
    host_ram_gb: f64,
    expert_ram_cache_gb: f64,
    reserved_os_ram_gb: f64,
    target_kv_ram_gb: Option<f64>,
) -> PyResult<Py<PyDict>> {
    let b = kv_sensitivity::estimate_ram_kv_budget(
        num_layers,
        num_kv_heads,
        head_dim,
        kv_dtype_bytes,
        mla_latent_dim,
        host_ram_gb,
        expert_ram_cache_gb,
        reserved_os_ram_gb,
        target_kv_ram_gb,
    );
    let d = PyDict::new(py);
    d.set_item("bytes_per_token", b.bytes_per_token)?;
    d.set_item("tokens_per_gib", b.tokens_per_gib)?;
    d.set_item("available_ram_for_kv_gb", b.available_ram_for_kv_gb)?;
    d.set_item("recommended_ram_kv_gb", b.recommended_ram_kv_gb)?;
    d.set_item(
        "max_tokens_in_recommended_ram",
        b.max_tokens_in_recommended_ram,
    )?;
    Ok(d.unbind())
}

// ============================================================================
// 4. Expert Tier 0 VRAM 2-bit LFU-CLOCK Cache
// ============================================================================

#[pyclass(name = "RustExpertTier0Cache")]
struct PyRustExpertTier0Cache {
    inner: CoreExpertCache,
}

#[pymethods]
impl PyRustExpertTier0Cache {
    #[new]
    #[pyo3(signature = (num_cache_slots, num_experts_per_layer, policy="lfu_clock", disjoint_enabled=false))]
    fn new(
        num_cache_slots: usize,
        num_experts_per_layer: usize,
        policy: &str,
        disjoint_enabled: bool,
    ) -> PyResult<Self> {
        let p = if policy.eq_ignore_ascii_case("clock") {
            EvictPolicy::Clock
        } else {
            EvictPolicy::LfuClock
        };
        Ok(Self {
            inner: CoreExpertCache::new(
                num_cache_slots,
                num_experts_per_layer,
                p,
                disjoint_enabled,
            )
            .map_err(map_core_err)?,
        })
    }

    fn set_peer_owned(&mut self, gids: Vec<i64>) {
        self.inner.set_peer_owned(&gids);
    }

    fn is_peer_owned(&self, gid: i64) -> bool {
        self.inner.is_peer_owned(gid)
    }

    fn prepare_decode_into(
        &mut self,
        py: Python<'_>,
        slab_layer_idx: usize,
        topk_ids: Vec<i32>,
        out_slot_buf: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyDict>> {
        let mut out_buf = MutI32Buf::get(out_slot_buf)?;
        let res = self
            .inner
            .prepare_decode(slab_layer_idx, &topk_ids, out_buf.as_mut_slice())
            .map_err(map_core_err)?;
        let d = PyDict::new(py);
        d.set_item("miss_gids", res.miss_gids)?;
        d.set_item("miss_slots", res.miss_slots)?;
        d.set_item("spill_gids", res.spill_gids)?;
        d.set_item("spill_slots", res.spill_slots)?;
        d.set_item("unique_local_count", res.unique_local_count)?;
        Ok(d.unbind())
    }

    fn stats(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let s = self.inner.stats();
        let d = PyDict::new(py);
        d.set_item("evict_policy", s.evict_policy)?;
        d.set_item("tier0_slots", s.tier0_slots)?;
        d.set_item("tier0_hits", s.tier0_hits)?;
        d.set_item("tier0_misses", s.tier0_misses)?;
        d.set_item("tier0_hit_rate", s.tier0_hit_rate)?;
        d.set_item("tier0_evictions", s.tier0_evictions)?;
        Ok(d.unbind())
    }
}

// ============================================================================
// 5. Heterogeneous PP & Topology Advisor
// ============================================================================

fn parse_gpu_specs(obj: &Bound<'_, PyList>) -> PyResult<Vec<GpuSpec>> {
    let mut out = Vec::with_capacity(obj.len());
    for item in obj.iter() {
        out.push(GpuSpec {
            index: item.getattr("index")?.extract()?,
            name: item.getattr("name")?.extract()?,
            cc_major: item.getattr("cc_major")?.extract()?,
            cc_minor: item.getattr("cc_minor")?.extract()?,
            sm_count: item.getattr("sm_count")?.extract()?,
            clock_khz: item.getattr("clock_khz")?.extract()?,
            free_bytes: item.getattr("free_bytes")?.extract()?,
            total_bytes: item.getattr("total_bytes")?.extract()?,
        });
    }
    Ok(out)
}

#[pyfunction]
fn recommend_gpu_roles(py: Python<'_>, gpus: &Bound<'_, PyList>) -> PyResult<Py<PyDict>> {
    let specs = parse_gpu_specs(gpus)?;
    let roles = heterogeneous_pp::recommend_gpu_roles(&specs);
    let d = PyDict::new(py);
    for (k, v) in roles {
        d.set_item(k, v)?;
    }
    Ok(d.unbind())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    num_hidden_layers,
    pp_size,
    gpus,
    vram_reserve_mib=1536.0,
    stage0_embed_mib=1536.0,
    last_stage_head_mtp_mib=3072.0,
    balance_mode="vram",
    layer_weights=None
))]
fn compute_heterogeneous_pp_partition(
    num_hidden_layers: usize,
    pp_size: usize,
    gpus: &Bound<'_, PyList>,
    vram_reserve_mib: f64,
    stage0_embed_mib: f64,
    last_stage_head_mtp_mib: f64,
    balance_mode: &str,
    layer_weights: Option<Vec<f64>>,
) -> PyResult<Vec<usize>> {
    let specs = parse_gpu_specs(gpus)?;
    Ok(heterogeneous_pp::compute_heterogeneous_pp_partition(
        num_hidden_layers,
        pp_size,
        &specs,
        vram_reserve_mib,
        stage0_embed_mib,
        last_stage_head_mtp_mib,
        balance_mode,
        layer_weights.as_deref(),
    ))
}

#[pyfunction]
fn recommend_parallel_topology(
    py: Python<'_>,
    model_size_gib: f64,
    gpus: &Bound<'_, PyList>,
    links: &Bound<'_, PyList>,
) -> PyResult<Py<PyDict>> {
    let gpu_specs = parse_gpu_specs(gpus)?;
    let mut link_specs = Vec::with_capacity(links.len());
    for item in links.iter() {
        link_specs.push(GpuLinkSpec {
            src: item.getattr("src")?.extract()?,
            dst: item.getattr("dst")?.extract()?,
            can_p2p: item.getattr("can_p2p")?.extract()?,
            pcie_gen_src: item.getattr("pcie_gen_src")?.extract()?,
            pcie_width_src: item.getattr("pcie_width_src")?.extract()?,
            pcie_gen_dst: item.getattr("pcie_gen_dst")?.extract()?,
            pcie_width_dst: item.getattr("pcie_width_dst")?.extract()?,
            same_arch: item.getattr("same_arch")?.extract()?,
        });
    }
    let rec =
        heterogeneous_pp::recommend_parallel_topology(model_size_gib, &gpu_specs, &link_specs);
    let d = PyDict::new(py);
    d.set_item("topology", rec.topology)?;
    d.set_item("main_gpu", rec.main_gpu)?;
    let roles = PyDict::new(py);
    for (k, v) in rec.roles {
        roles.set_item(k, v)?;
    }
    d.set_item("roles", roles)?;
    d.set_item("reason", rec.reason)?;
    Ok(d.unbind())
}

// ============================================================================
// 6. SSD Expert Limit Zipf Solver
// ============================================================================

#[pyfunction]
fn zipf_tail_miss_prob(num_total: usize, num_cached: usize, alpha: f64) -> f64 {
    ssd_model::zipf_tail_miss_prob(num_total, num_cached, alpha)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn solve_ssd_curve(
    py: Python<'_>,
    bw_gbps: f64,
    base_lat_ms: f64,
    h2d_gbps: f64,
    record_bytes: usize,
    total_experts: usize,
    num_moe_layers: usize,
    topk_per_layer: usize,
    base_step_ms: f64,
    t_overlap_ms: f64,
    zipf_alpha: f64,
    ram_cache_gib: f64,
    vram_cache_gib: f64,
    tok_per_step: f64,
) -> PyResult<String> {
    let sol = py.allow_threads(|| {
        ssd_model::solve_ssd_curve(
            bw_gbps,
            base_lat_ms,
            h2d_gbps,
            record_bytes,
            total_experts,
            num_moe_layers,
            topk_per_layer,
            base_step_ms,
            t_overlap_ms,
            zipf_alpha,
            ram_cache_gib,
            vram_cache_gib,
            tok_per_step,
        )
    });
    serde_json::to_string(&sol).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

// ============================================================================
// 7. Dashboard Core + Native NVML/D3DKMT Telemetry
// ============================================================================

#[pyclass(name = "RustLogRing")]
struct PyRustLogRing {
    inner: CoreLogRing,
}

#[pymethods]
impl PyRustLogRing {
    #[new]
    #[pyo3(signature = (instance_id, maxlen=2000))]
    fn new(instance_id: String, maxlen: usize) -> Self {
        Self {
            inner: CoreLogRing::new(instance_id, maxlen),
        }
    }

    #[getter]
    fn instance_id(&self) -> &str {
        &self.inner.instance_id
    }

    fn push(&self, level: &str, source: &str, msg: &str, timestamp: f64) -> u64 {
        self.inner.push(level, source, msg, timestamp)
    }

    fn since_json(&self, after: u64, limit: usize) -> PyResult<(String, u64)> {
        let (items, last) = self.inner.since(after, limit);
        let json =
            serde_json::to_string(&items).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok((json, last))
    }

    #[pyo3(signature = (after=None, limit=300, instance=None))]
    fn snapshot_json(
        &self,
        after: Option<u64>,
        limit: usize,
        instance: Option<&str>,
    ) -> PyResult<String> {
        let snap = self.inner.snapshot(after, limit, instance);
        serde_json::to_string(&snap).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
}

#[pyfunction]
fn parse_sse_data_line(py: Python<'_>, line: &str) -> PyResult<Option<Py<PyTuple>>> {
    let Some(p) = dashboard_core::parse_sse_data_line(line) else {
        return Ok(None);
    };
    let tup = (
        p.content,
        p.reasoning,
        p.prompt_tokens,
        p.completion_tokens,
        p.cached_tokens,
        p.has_usage,
    )
        .into_pyobject(py)?;
    Ok(Some(tup.unbind()))
}

#[pyfunction]
fn build_experts_hex_map(
    primary_frac: f64,
    multi_gpu: bool,
    active_rate: f64,
) -> (Vec<u8>, Vec<f64>, Vec<f64>) {
    dashboard_core::build_experts_hex_map(primary_frac, multi_gpu, active_rate)
}

#[pyfunction]
fn nvml_device_count() -> u32 {
    vllm_cuda_rt::nvml_device_count()
}

#[pyfunction]
fn query_nvml_gpu_telemetry(py: Python<'_>, device_index: u32) -> PyResult<Py<PyDict>> {
    let t = py.allow_threads(|| vllm_cuda_rt::query_nvml_full_telemetry(device_index));
    let d = PyDict::new(py);
    d.set_item("index", t.index)?;
    d.set_item("name", t.name)?;
    d.set_item("util", t.util_gpu)?;
    d.set_item("mem_used", t.mem_used)?;
    d.set_item("mem_total", t.mem_total)?;
    d.set_item("temp", t.temp_c)?;
    d.set_item("power", t.power_w)?;
    d.set_item("power_limit", t.power_limit_w)?;
    d.set_item("pcie_gen", t.pcie_gen)?;
    d.set_item("pcie_gen_max", t.pcie_gen_max)?;
    d.set_item("pcie_width", t.pcie_width)?;
    d.set_item("pcie_rx_mb", t.pcie_rx_mb)?;
    d.set_item("pcie_tx_mb", t.pcie_tx_mb)?;
    d.set_item("sm_clock", t.sm_clock)?;
    d.set_item("mem_clock", t.mem_clock)?;
    d.set_item("throttle_mask", t.throttle_mask)?;
    d.set_item("wddm_local_used", t.wddm_local_used)?;
    d.set_item("wddm_shared_used", t.wddm_shared_used)?;
    d.set_item("gpu_va_bits", t.gpu_va_bits)?;
    d.set_item("status", t.status)?;
    Ok(d.unbind())
}

// ============================================================================
// 8. Scheduler Fast Helpers
// ============================================================================

#[pyclass(name = "RustStopMatcher")]
struct PyRustStopMatcher {
    inner: CoreStopMatcher,
}

#[pymethods]
impl PyRustStopMatcher {
    #[new]
    fn new(stops: Vec<String>) -> PyResult<Self> {
        Ok(Self {
            inner: CoreStopMatcher::new(stops).map_err(map_core_err)?,
        })
    }

    fn contains_stop(&self, text: &str) -> bool {
        self.inner.contains_stop(text)
    }

    fn find_first_stop(&self, text: &str) -> Option<(usize, usize, usize)> {
        self.inner.find_first_stop(text)
    }

    fn __len__(&self) -> usize {
        self.inner.patterns().len()
    }
}

#[pyfunction]
fn pack_decode_metadata(
    req_indices: &Bound<'_, PyAny>,
    num_scheduled: &Bound<'_, PyAny>,
    num_logits: &Bound<'_, PyAny>,
    out_idx_mapping: &Bound<'_, PyAny>,
    out_qsl: &Bound<'_, PyAny>,
    out_cu_logits: &Bound<'_, PyAny>,
) -> PyResult<(i32, i32)> {
    let ri = RoI32Buf::get(req_indices)?;
    let ns = RoI32Buf::get(num_scheduled)?;
    let nl = RoI32Buf::get(num_logits)?;
    let mut oi = MutI32Buf::get(out_idx_mapping)?;
    let mut oq = MutI32Buf::get(out_qsl)?;
    let mut oc = MutI32Buf::get(out_cu_logits)?;
    sched_fast::pack_decode_metadata(
        ri.as_slice(),
        ns.as_slice(),
        nl.as_slice(),
        oi.as_mut_slice(),
        oq.as_mut_slice(),
        oc.as_mut_slice(),
    )
    .map_err(map_core_err)
}

#[pymodule]
fn aiko_rust_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(parse_dynamic_mtp_schedule_env, m)?)?;
    m.add_function(wrap_pyfunction!(reachable_k_max_batch_sizes, m)?)?;
    m.add_class::<PyDynamicMtpController>()?;

    m.add_class::<PyRustBlockHashMap>()?;
    m.add_class::<PyRustFreeBlockQueue>()?;
    m.add_function(wrap_pyfunction!(make_block_hash_with_group_id, m)?)?;
    m.add_function(wrap_pyfunction!(hash_token_blocks_sha256, m)?)?;
    m.add_function(wrap_pyfunction!(hash_token_blocks_xxh3, m)?)?;

    m.add_class::<PyRustSensitivityPolicy>()?;
    m.add_function(wrap_pyfunction!(estimate_ram_kv_budget, m)?)?;

    m.add_class::<PyRustExpertTier0Cache>()?;

    m.add_function(wrap_pyfunction!(recommend_gpu_roles, m)?)?;
    m.add_function(wrap_pyfunction!(compute_heterogeneous_pp_partition, m)?)?;
    m.add_function(wrap_pyfunction!(recommend_parallel_topology, m)?)?;

    m.add_function(wrap_pyfunction!(zipf_tail_miss_prob, m)?)?;
    m.add_function(wrap_pyfunction!(solve_ssd_curve, m)?)?;

    m.add_class::<PyRustLogRing>()?;
    m.add_function(wrap_pyfunction!(parse_sse_data_line, m)?)?;
    m.add_function(wrap_pyfunction!(build_experts_hex_map, m)?)?;
    m.add_function(wrap_pyfunction!(nvml_device_count, m)?)?;
    m.add_function(wrap_pyfunction!(query_nvml_gpu_telemetry, m)?)?;

    m.add_class::<PyRustStopMatcher>()?;
    m.add_function(wrap_pyfunction!(pack_decode_metadata, m)?)?;
    Ok(())
}
