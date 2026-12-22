//! Zero-Python, zero-LibTorch FFI bindings to `nvcuda.dll` and `aiko_kernels.dll`.

use libloading::Library;
use std::ffi::{c_char, c_void, CStr};
use std::path::Path;

pub type CuDevicePtr = u64;
pub type CuStream = u64;

const CUDA_SUCCESS: i32 = 0;
const CUDA_ERROR_NOT_READY: i32 = 600;
const CU_EVENT_DISABLE_TIMING: u32 = 0x02;
const CU_STREAM_NON_BLOCKING: u32 = 0x01;
const CU_MEMHOSTALLOC_DEFAULT: u32 = 0x00;
const CU_STREAM_CAPTURE_MODE_GLOBAL: i32 = 0;

#[allow(non_snake_case)]
pub struct CudaDriver {
    _lib: Library,
    cu_mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> i32,
    cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> i32,
    cu_mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> i32,
    cu_mem_host_alloc: unsafe extern "C" fn(*mut *mut c_void, usize, u32) -> i32,
    cu_mem_free_host: unsafe extern "C" fn(*mut c_void) -> i32,
    cu_memcpy_htod_async: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> i32,
    cu_memcpy_dtoh_async: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> i32,
    cu_memcpy_dtod_async: unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize, CuStream) -> i32,
    cu_memset_d8_async: unsafe extern "C" fn(CuDevicePtr, u8, usize, CuStream) -> i32,
    cu_stream_create: unsafe extern "C" fn(*mut CuStream, u32) -> i32,
    cu_stream_synchronize: unsafe extern "C" fn(CuStream) -> i32,
    cu_stream_wait_event: unsafe extern "C" fn(CuStream, *mut c_void, u32) -> i32,
    cu_event_create: unsafe extern "C" fn(*mut *mut c_void, u32) -> i32,
    cu_event_destroy_v2: unsafe extern "C" fn(*mut c_void) -> i32,
    cu_event_record: unsafe extern "C" fn(*mut c_void, CuStream) -> i32,
    cu_event_query: unsafe extern "C" fn(*mut c_void) -> i32,
    cu_event_synchronize: unsafe extern "C" fn(*mut c_void) -> i32,
    cu_stream_begin_capture: unsafe extern "C" fn(CuStream, i32) -> i32,
    cu_stream_end_capture: unsafe extern "C" fn(CuStream, *mut *mut c_void) -> i32,
    cu_graph_instantiate_with_flags:
        unsafe extern "C" fn(*mut *mut c_void, *mut c_void, u64) -> i32,
    cu_graph_launch: unsafe extern "C" fn(*mut c_void, CuStream) -> i32,
    cu_graph_exec_destroy: unsafe extern "C" fn(*mut c_void) -> i32,
    cu_graph_destroy: unsafe extern "C" fn(*mut c_void) -> i32,
    cu_device_primary_ctx_retain: unsafe extern "C" fn(*mut *mut c_void, i32) -> i32,
    cu_ctx_set_current: unsafe extern "C" fn(*mut c_void) -> i32,
    ctx: *mut c_void,
}

unsafe impl Send for CudaDriver {}
unsafe impl Sync for CudaDriver {}

impl CudaDriver {
    pub fn load(device_id: i32) -> Result<Self, String> {
        // SAFETY: Standard Windows CUDA driver DLL entrypoints.
        unsafe {
            let lib = Library::new("nvcuda.dll").map_err(|e| format!("load nvcuda.dll: {e}"))?;
            let cu_init: unsafe extern "C" fn(u32) -> i32 =
                *lib.get(b"cuInit\0").map_err(|e| format!("cuInit: {e}"))?;
            let rc = cu_init(0);
            if rc != 0 {
                return Err(format!("cuInit failed: {rc}"));
            }
            let mut drv = Self {
                cu_mem_alloc: *lib.get(b"cuMemAlloc_v2\0").map_err(|e| e.to_string())?,
                cu_mem_free: *lib.get(b"cuMemFree_v2\0").map_err(|e| e.to_string())?,
                cu_mem_get_info: *lib.get(b"cuMemGetInfo_v2\0").map_err(|e| e.to_string())?,
                cu_mem_host_alloc: *lib.get(b"cuMemHostAlloc\0").map_err(|e| e.to_string())?,
                cu_mem_free_host: *lib.get(b"cuMemFreeHost\0").map_err(|e| e.to_string())?,
                cu_memcpy_htod_async: *lib
                    .get(b"cuMemcpyHtoDAsync_v2\0")
                    .map_err(|e| e.to_string())?,
                cu_memcpy_dtoh_async: *lib
                    .get(b"cuMemcpyDtoHAsync_v2\0")
                    .map_err(|e| e.to_string())?,
                cu_memcpy_dtod_async: *lib
                    .get(b"cuMemcpyDtoDAsync_v2\0")
                    .map_err(|e| e.to_string())?,
                cu_memset_d8_async: *lib.get(b"cuMemsetD8Async\0").map_err(|e| e.to_string())?,
                cu_stream_create: *lib.get(b"cuStreamCreate\0").map_err(|e| e.to_string())?,
                cu_stream_synchronize: *lib
                    .get(b"cuStreamSynchronize\0")
                    .map_err(|e| e.to_string())?,
                cu_stream_wait_event: *lib
                    .get(b"cuStreamWaitEvent\0")
                    .map_err(|e| e.to_string())?,
                cu_event_create: *lib.get(b"cuEventCreate\0").map_err(|e| e.to_string())?,
                cu_event_destroy_v2: *lib.get(b"cuEventDestroy_v2\0").map_err(|e| e.to_string())?,
                cu_event_record: *lib.get(b"cuEventRecord\0").map_err(|e| e.to_string())?,
                cu_event_query: *lib.get(b"cuEventQuery\0").map_err(|e| e.to_string())?,
                cu_event_synchronize: *lib
                    .get(b"cuEventSynchronize\0")
                    .map_err(|e| e.to_string())?,
                cu_stream_begin_capture: *lib
                    .get(b"cuStreamBeginCapture_v2\0")
                    .map_err(|e| e.to_string())?,
                cu_stream_end_capture: *lib
                    .get(b"cuStreamEndCapture\0")
                    .map_err(|e| e.to_string())?,
                cu_graph_instantiate_with_flags: *lib
                    .get(b"cuGraphInstantiateWithFlags\0")
                    .map_err(|e| e.to_string())?,
                cu_graph_launch: *lib.get(b"cuGraphLaunch\0").map_err(|e| e.to_string())?,
                cu_graph_exec_destroy: *lib
                    .get(b"cuGraphExecDestroy\0")
                    .map_err(|e| e.to_string())?,
                cu_graph_destroy: *lib.get(b"cuGraphDestroy\0").map_err(|e| e.to_string())?,
                cu_device_primary_ctx_retain: *lib
                    .get(b"cuDevicePrimaryCtxRetain\0")
                    .map_err(|e| e.to_string())?,
                cu_ctx_set_current: *lib.get(b"cuCtxSetCurrent\0").map_err(|e| e.to_string())?,
                ctx: std::ptr::null_mut(),
                _lib: lib,
            };
            let mut ctx: *mut c_void = std::ptr::null_mut();
            let rc = (drv.cu_device_primary_ctx_retain)(&mut ctx, device_id);
            if rc != 0 {
                return Err(format!(
                    "cuDevicePrimaryCtxRetain({device_id}) failed: {rc}"
                ));
            }
            drv.ctx = ctx;
            let rc = (drv.cu_ctx_set_current)(ctx);
            if rc != 0 {
                return Err(format!("cuCtxSetCurrent failed: {rc}"));
            }
            Ok(drv)
        }
    }

    /// Bind this device's retained primary CUDA context to the calling OS thread.
    pub fn ensure_current(&self) -> Result<(), String> {
        let rc = unsafe { (self.cu_ctx_set_current)(self.ctx) };
        if rc != 0 {
            return Err(format!("cuCtxSetCurrent failed: {rc}"));
        }
        Ok(())
    }

    pub fn mem_get_info(&self) -> Result<(usize, usize), String> {
        let mut free_b: usize = 0;
        let mut total_b: usize = 0;
        let rc = unsafe { (self.cu_mem_get_info)(&mut free_b, &mut total_b) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuMemGetInfo_v2 failed: {rc}"));
        }
        Ok((free_b, total_b))
    }

    pub fn alloc(&self, bytes: usize) -> Result<GpuBuf, String> {
        let size = bytes.max(16);
        let mut ptr: CuDevicePtr = 0;
        let rc = unsafe { (self.cu_mem_alloc)(&mut ptr, size) };
        if rc != 0 {
            return Err(format!("cuMemAlloc({size} B) failed: {rc}"));
        }
        Ok(GpuBuf {
            ptr,
            bytes: size,
            free_fn: self.cu_mem_free,
        })
    }

    pub fn create_stream(&self) -> Result<CuStream, String> {
        let mut st: CuStream = 0;
        let rc = unsafe { (self.cu_stream_create)(&mut st, CU_STREAM_NON_BLOCKING) };
        if rc != 0 {
            return Err(format!("cuStreamCreate failed: {rc}"));
        }
        Ok(st)
    }

    #[inline]
    pub fn stream_wait_event(&self, stream: CuStream, ev: &CuEvent) -> Result<(), String> {
        let rc = unsafe { (self.cu_stream_wait_event)(stream, ev.handle, 0) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuStreamWaitEvent failed: {rc}"));
        }
        Ok(())
    }

    pub fn htod(&self, dst: CuDevicePtr, src: &[u8], stream: CuStream) -> Result<(), String> {
        if src.is_empty() {
            return Ok(());
        }
        let rc =
            unsafe { (self.cu_memcpy_htod_async)(dst, src.as_ptr().cast(), src.len(), stream) };
        if rc != 0 {
            return Err(format!("cuMemcpyHtoDAsync failed: {rc}"));
        }
        Ok(())
    }

    pub fn dtoh(&self, dst: &mut [u8], src: CuDevicePtr, stream: CuStream) -> Result<(), String> {
        if dst.is_empty() {
            return Ok(());
        }
        let rc =
            unsafe { (self.cu_memcpy_dtoh_async)(dst.as_mut_ptr().cast(), src, dst.len(), stream) };
        if rc != 0 {
            return Err(format!("cuMemcpyDtoHAsync failed: {rc}"));
        }
        Ok(())
    }

    pub fn dtod(
        &self,
        dst: CuDevicePtr,
        src: CuDevicePtr,
        bytes: usize,
        stream: CuStream,
    ) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        let rc = unsafe { (self.cu_memcpy_dtod_async)(dst, src, bytes, stream) };
        if rc != 0 {
            return Err(format!("cuMemcpyDtoDAsync failed: {rc}"));
        }
        Ok(())
    }

    pub fn memset_zero(
        &self,
        dst: CuDevicePtr,
        bytes: usize,
        stream: CuStream,
    ) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        let rc = unsafe { (self.cu_memset_d8_async)(dst, 0, bytes, stream) };
        if rc != 0 {
            return Err(format!("cuMemsetD8Async failed: {rc}"));
        }
        Ok(())
    }

    pub fn sync_stream(&self, stream: CuStream) -> Result<(), String> {
        let rc = unsafe { (self.cu_stream_synchronize)(stream) };
        if rc != 0 {
            return Err(format!("cuStreamSynchronize failed: {rc}"));
        }
        Ok(())
    }

    pub fn alloc_pinned(&self, bytes: usize) -> Result<PinnedBuf, String> {
        let size = bytes.max(64);
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { (self.cu_mem_host_alloc)(&mut ptr, size, CU_MEMHOSTALLOC_DEFAULT) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuMemHostAlloc({size} B) failed: {rc}"));
        }
        Ok(PinnedBuf {
            ptr: ptr.cast::<u8>(),
            bytes: size,
            free_fn: self.cu_mem_free_host,
        })
    }

    pub fn create_event(&self) -> Result<CuEvent, String> {
        let mut ev: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { (self.cu_event_create)(&mut ev, CU_EVENT_DISABLE_TIMING) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuEventCreate failed: {rc}"));
        }
        Ok(CuEvent {
            handle: ev,
            destroy_fn: self.cu_event_destroy_v2,
            record_fn: self.cu_event_record,
            query_fn: self.cu_event_query,
            sync_fn: self.cu_event_synchronize,
        })
    }

    pub fn begin_capture(&self, stream: CuStream) -> Result<(), String> {
        let rc = unsafe { (self.cu_stream_begin_capture)(stream, CU_STREAM_CAPTURE_MODE_GLOBAL) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuStreamBeginCapture_v2 failed: {rc}"));
        }
        Ok(())
    }

    pub fn end_capture_instantiate(&self, stream: CuStream) -> Result<CudaGraphExec, String> {
        let mut graph: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { (self.cu_stream_end_capture)(stream, &mut graph) };
        if rc != CUDA_SUCCESS || graph.is_null() {
            return Err(format!("cuStreamEndCapture failed: {rc}"));
        }
        let mut exec: *mut c_void = std::ptr::null_mut();
        let irc = unsafe { (self.cu_graph_instantiate_with_flags)(&mut exec, graph, 0) };
        unsafe {
            let _ = (self.cu_graph_destroy)(graph);
        }
        if irc != CUDA_SUCCESS || exec.is_null() {
            return Err(format!("cuGraphInstantiateWithFlags failed: {irc}"));
        }
        Ok(CudaGraphExec {
            exec,
            launch_fn: self.cu_graph_launch,
            destroy_fn: self.cu_graph_exec_destroy,
        })
    }
}

/// RAII pinned host staging buffer (`cuMemHostAlloc` / `cuMemFreeHost`).
pub struct PinnedBuf {
    pub ptr: *mut u8,
    pub bytes: usize,
    free_fn: unsafe extern "C" fn(*mut c_void) -> i32,
}

unsafe impl Send for PinnedBuf {}
unsafe impl Sync for PinnedBuf {}

impl PinnedBuf {
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.bytes) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.bytes) }
    }
}

impl Drop for PinnedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = (self.free_fn)(self.ptr.cast());
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// RAII timing-disabled CUDA event with `ParkMode::Spin` wait.
pub struct CuEvent {
    handle: *mut c_void,
    destroy_fn: unsafe extern "C" fn(*mut c_void) -> i32,
    record_fn: unsafe extern "C" fn(*mut c_void, CuStream) -> i32,
    query_fn: unsafe extern "C" fn(*mut c_void) -> i32,
    sync_fn: unsafe extern "C" fn(*mut c_void) -> i32,
}

unsafe impl Send for CuEvent {}
unsafe impl Sync for CuEvent {}

impl CuEvent {
    #[inline]
    pub fn record(&self, stream: CuStream) -> Result<(), String> {
        let rc = unsafe { (self.record_fn)(self.handle, stream) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuEventRecord failed: {rc}"));
        }
        Ok(())
    }

    #[inline]
    pub fn spin_wait(&self, spin_limit_us: u32) -> Result<(), String> {
        unsafe {
            let rc = (self.query_fn)(self.handle);
            if rc == CUDA_SUCCESS {
                return Ok(());
            }
            if rc != CUDA_ERROR_NOT_READY {
                return Err(format!("cuEventQuery failed: {rc}"));
            }
            let deadline =
                std::time::Instant::now() + std::time::Duration::from_micros(spin_limit_us as u64);
            let mut iter: u32 = 0;
            loop {
                for _ in 0..4 {
                    std::hint::spin_loop();
                }
                let rc = (self.query_fn)(self.handle);
                if rc == CUDA_SUCCESS {
                    return Ok(());
                }
                if rc != CUDA_ERROR_NOT_READY {
                    return Err(format!("cuEventQuery failed: {rc}"));
                }
                iter = iter.wrapping_add(1);
                if (iter & 31) == 0 && std::time::Instant::now() >= deadline {
                    let src = (self.sync_fn)(self.handle);
                    return if src == CUDA_SUCCESS {
                        Ok(())
                    } else {
                        Err(format!("cuEventSynchronize failed: {src}"))
                    };
                }
            }
        }
    }
}

impl Drop for CuEvent {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = (self.destroy_fn)(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

/// RAII instantiated CUDA graph (`CUgraphExec`).
pub struct CudaGraphExec {
    exec: *mut c_void,
    launch_fn: unsafe extern "C" fn(*mut c_void, CuStream) -> i32,
    destroy_fn: unsafe extern "C" fn(*mut c_void) -> i32,
}

unsafe impl Send for CudaGraphExec {}
unsafe impl Sync for CudaGraphExec {}

impl CudaGraphExec {
    #[inline]
    pub fn launch(&self, stream: CuStream) -> Result<(), String> {
        let rc = unsafe { (self.launch_fn)(self.exec, stream) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuGraphLaunch failed: {rc}"));
        }
        Ok(())
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            unsafe {
                let _ = (self.destroy_fn)(self.exec);
            }
            self.exec = std::ptr::null_mut();
        }
    }
}

pub const AIKO_SAMPLE_FILTER_MAX: usize = 256;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AikoSampleFilterOut {
    pub max_logit: f32,
    pub argmax: i32,
    pub count: i32,
    pub overflow: i32,
    pub ids: [i32; AIKO_SAMPLE_FILTER_MAX],
    pub logits: [f32; AIKO_SAMPLE_FILTER_MAX],
}

/// RAII device memory buffer freed automatically via `cuMemFree_v2`.
pub struct GpuBuf {
    pub ptr: CuDevicePtr,
    pub bytes: usize,
    free_fn: unsafe extern "C" fn(CuDevicePtr) -> i32,
}

unsafe impl Send for GpuBuf {}
unsafe impl Sync for GpuBuf {}

impl Drop for GpuBuf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe {
                let _ = (self.free_fn)(self.ptr);
            }
            self.ptr = 0;
        }
    }
}

#[allow(clippy::type_complexity)]
pub struct AikoKernels {
    _lib: Library,
    init: unsafe extern "C" fn(i32) -> i32,
    destroy: unsafe extern "C" fn(),
    last_error_str: unsafe extern "C" fn() -> *const c_char,
    pub device_sync: unsafe extern "C" fn() -> i32,
    pub gemm_bf16: unsafe extern "C" fn(u64, u64, u64, i32, i32, i32, i32, u64) -> i32,
    pub gemm_bf16_ws: unsafe extern "C" fn(u64, u64, u64, i32, i32, i32, i32, u64, u64, u64) -> i32,
    pub gemm_mxfp8:
        unsafe extern "C" fn(u64, u64, u64, u64, u64, i32, i32, i32, u64, u64, u64) -> i32,
    pub quantize_bf16_to_mxfp8_swizzled: unsafe extern "C" fn(u64, u64, u64, i32, i32, u64) -> i32,
    pub clamped_relu2_mxfp8_quant_swizzled:
        unsafe extern "C" fn(u64, u64, u64, i32, i32, f32, u64) -> i32,
    pub quantize_weight_with_qscale_mxfp8:
        unsafe extern "C" fn(u64, u64, u64, u64, i32, i32, u64) -> i32,
    pub bf16_to_f32: unsafe extern "C" fn(u64, u64, i64, u64) -> i32,
    pub mxfp4_swizzle_scales: unsafe extern "C" fn(u64, u64, i32, i32, i32, u64) -> i32,
    pub bf16_c12_encode: unsafe extern "C" fn(u64, u64, u64, i32, i32, u64) -> i32,
    pub bf16_c12_gemv: unsafe extern "C" fn(u64, u64, u64, i32, i32, i32, i32, i32, u64) -> i32,
    pub bf16_c12_dual_gemv:
        unsafe extern "C" fn(u64, u64, u64, u64, u64, i32, i32, i32, i32, i32, i32, u64) -> i32,
    pub bf16_c12_triple_gemv: unsafe extern "C" fn(
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        u64,
    ) -> i32,
    pub l2_persist_set_limit: unsafe extern "C" fn(i32, i64) -> i32,
    pub l2_persist_set_window: unsafe extern "C" fn(u64, u64, i64, i32) -> i32,
    pub gemv_bf16: unsafe extern "C" fn(u64, u64, u64, i32, i32, i32, i32, i32, u64) -> i32,
    pub gemv_mxfp8: unsafe extern "C" fn(u64, u64, u64, u64, u64, i32, i32, i32, f32, u64) -> i32,
    pub embed_repeat_wide: unsafe extern "C" fn(u64, u64, u64, i32, i32, i32, u64) -> i32,
    pub wide_write_read_rms_norm: unsafe extern "C" fn(
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        f32,
        u64,
        u64,
        f32,
        u64,
        u64,
        f32,
        i32,
        i32,
        u64,
    ) -> i32,
    pub rms_norm_bf16: unsafe extern "C" fn(u64, u64, u64, i32, i32, f32, u64) -> i32,
    pub layer_norm_bf16: unsafe extern "C" fn(u64, u64, u64, u64, i32, i32, f32, u64) -> i32,
    pub add_bf16: unsafe extern "C" fn(u64, u64, u64, i64, u64) -> i32,
    pub add_rms_norm_bf16: unsafe extern "C" fn(u64, u64, u64, u64, u64, i32, i32, f32, u64) -> i32,
    pub embed_gather_bf16: unsafe extern "C" fn(u64, u64, u64, i32, i32, u64) -> i32,
    pub kv_write_bf16: unsafe extern "C" fn(u64, u64, u64, u64, i32, u64) -> i32,
    pub mqa_bf16_decode_causal_devpos:
        unsafe extern "C" fn(u64, u64, u64, u64, i32, i32, f32, u64) -> i32,
    pub sparse_mqa_fp8_verify_causal_devpos:
        unsafe extern "C" fn(u64, u64, u64, u64, i32, i32, f32, u64) -> i32,
    pub gdp_conv1d_spec_state_write: unsafe extern "C" fn(u64, u64, u64, u64, i32, i32, u64) -> i32,
    pub gdp_conv1d_spec_qkv_prep_and_write: unsafe extern "C" fn(
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        u64,
    ) -> i32,
    pub gdp_spec_decode: unsafe extern "C" fn(
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        u64,
    ) -> i32,
    pub megatron_norm_concat:
        unsafe extern "C" fn(u64, u64, u64, u64, u64, i32, i32, i32, i32, f32, u64) -> i32,
    pub residual_add_two_rms_norm:
        unsafe extern "C" fn(u64, u64, u64, u64, u64, i32, i32, f32, u64) -> i32,
    pub sample_filter_f32_batched:
        unsafe extern "C" fn(u64, u64, u64, u64, i32, i32, f32, f32, u64) -> i32,
    pub clamped_relu2_bf16: unsafe extern "C" fn(u64, u64, i64, f32, u64) -> i32,
    pub gdp_conv1d_qkv_prep: unsafe extern "C" fn(
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        u64,
    ) -> i32,
    pub gdp_conv1d_state_write:
        unsafe extern "C" fn(u64, u64, u64, u64, u64, i32, i32, i32, i32, u64) -> i32,
    pub gdp_gates_expand:
        unsafe extern "C" fn(u64, u64, u64, u64, u64, u64, i32, i32, i32, u64) -> i32,
    pub gdp_decode: unsafe extern "C" fn(
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        u64,
    ) -> i32,
    pub gdp_prefill_scan: unsafe extern "C" fn(
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        u64,
    ) -> i32,
    pub rmsnorm_gated_silu: unsafe extern "C" fn(u64, u64, u64, u64, i32, i32, f32, u64) -> i32,
    pub kv_pack_fp8_ds_mla: unsafe extern "C" fn(u64, u64, u64, u64, i32, u64) -> i32,
    pub sparse_mqa_fp8_decode: unsafe extern "C" fn(
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        i32,
        i32,
        i32,
        i32,
        f32,
        i32,
        u64,
    ) -> i32,
    pub sparse_mqa_fp8_prefill_causal:
        unsafe extern "C" fn(u64, u64, u64, u64, i32, i32, i32, f32, u64) -> i32,
    pub kv_dequant_fp8_to_bf16: unsafe extern "C" fn(u64, u64, i32, u64) -> i32,
    pub mqa_bf16_prefill_causal:
        unsafe extern "C" fn(u64, u64, u64, i32, i32, i32, i32, f32, u64) -> i32,
    pub mqa_bf16_prefill_sparse:
        unsafe extern "C" fn(u64, u64, u64, u64, i32, i32, i32, i32, f32, u64) -> i32,
    pub indexer_q_quant_scale:
        unsafe extern "C" fn(u64, u64, u64, u64, i32, i32, i32, f32, f32, u64) -> i32,
    pub indexer_k_norm_cache:
        unsafe extern "C" fn(u64, u64, u64, u64, u64, i32, i32, f32, f32, u64) -> i32,
    pub indexer_mqa_logits_prefill:
        unsafe extern "C" fn(u64, u64, u64, u64, u64, i32, i32, u64) -> i32,
    pub dsa_radix_topk: unsafe extern "C" fn(u64, u64, u64, i32, i32, i32, u64) -> i32,
    pub sparse_mqa_fp8_decode_causal_devpos:
        unsafe extern "C" fn(u64, u64, u64, u64, i32, f32, u64) -> i32,
    pub sample_filter_f32: unsafe extern "C" fn(u64, u64, u64, u64, i32, f32, f32, u64) -> i32,
    pub sigmoid_bias_topk:
        unsafe extern "C" fn(u64, u64, u64, u64, i32, i32, i32, f32, i32, u64) -> i32,
    pub mxfp4_w4a16_moe_clamped_relu2: unsafe extern "C" fn(
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        u64,
        i32,
        u64,
        f32,
        u64,
    ) -> i32,
    pub mxfp4_moe_prefill_cutlass_sm120: unsafe extern "C" fn(
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        u64,
        f32,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
    ) -> i32,
    pub argmax_f32: unsafe extern "C" fn(u64, u64, i32, i32, u64) -> i32,
    pub lm_head_prepare_screen_g32:
        unsafe extern "C" fn(u64, u64, u64, u64, u64, i32, i32, u64) -> i32,
    pub lm_head_prepare_screen_int6:
        unsafe extern "C" fn(u64, u64, u64, u64, u64, i32, i32, u64) -> i32,
    pub lm_head_prepare_had1bit: unsafe extern "C" fn(u64, u64, u64, i32, i32, u64) -> i32,
    pub had1bit_sparse_draft: unsafe extern "C" fn(
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        f32,
        u64,
    ) -> i32,
    pub screened_lm_head_minp_verify: unsafe extern "C" fn(
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        i32,
        u64,
        u64,
        u64,
        u64,
        i32,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        i32,
        i32,
        i32,
        i32,
        u64,
    ) -> i32,
    pub screened_lm_head_argmax: unsafe extern "C" fn(
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        i32,
        i32,
        i32,
        u64,
    ) -> i32,
    pub mtp_advance_draft_slot: unsafe extern "C" fn(u64, u64, u64, u64, u64, u64, i32, u64) -> i32,
    pub split_qkv_bf16: unsafe extern "C" fn(u64, u64, u64, u64, i32, i32, i32, i32, u64) -> i32,
    pub split_qkv_pack_fp8_kv: unsafe extern "C" fn(u64, u64, u64, u64, i32, i32, u64) -> i32,
    pub split_qkv_write_bf16_kv: unsafe extern "C" fn(u64, u64, u64, u64, i32, i32, u64) -> i32,
    pub set_mqa_splits_override: unsafe extern "C" fn(i32) -> i32,
    pub pos_plus_one: unsafe extern "C" fn(u64, u64, i32, u64) -> i32,
    pub sparse_mqa_fp8_verify_sparse_devpos:
        unsafe extern "C" fn(u64, u64, u64, u64, u64, i32, i32, i32, f32, u64) -> i32,
    pub mqa_bf16_verify_sparse_devpos:
        unsafe extern "C" fn(u64, u64, u64, u64, u64, i32, i32, i32, f32, u64) -> i32,
    pub gather_rows_bf16: unsafe extern "C" fn(u64, u64, u64, i32, i32, u64) -> i32,
    pub sparse_mqa_fp8_decode_paged: unsafe extern "C" fn(
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        i32,
        u64,
        i32,
        i32,
        i32,
        f32,
        u64,
    ) -> i32,
    pub mqa_bf16_decode_paged: unsafe extern "C" fn(
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        i32,
        u64,
        i32,
        i32,
        i32,
        f32,
        u64,
    ) -> i32,
    pub kv_dequant_fp8_to_bf16_paged: unsafe extern "C" fn(u64, u64, u64, i32, u64) -> i32,
    pub indexer_mqa_logits_paged:
        unsafe extern "C" fn(u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, u64) -> i32,
    pub mtp_advance_draft_slot_batched: unsafe extern "C" fn(
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        i32,
        i32,
        i32,
        i32,
        u64,
    ) -> i32,
    pub stage_batch_draft0_from_dev: unsafe extern "C" fn(u64, u64, u64, u64, i32, i32, u64) -> i32,
    pub prompt_logprobs_topk_f32:
        unsafe extern "C" fn(u64, u64, u64, u64, u64, u64, i32, i32, i32, u64) -> i32,
    pub pixtral_rope_2d_bf16: unsafe extern "C" fn(u64, u64, u64, i32, i32, i32, u64) -> i32,
    pub pixtral_attn_bf16:
        unsafe extern "C" fn(u64, u64, u64, u64, u64, i32, i32, i32, f32, u64) -> i32,
    pub pixtral_silu_mul_bf16: unsafe extern "C" fn(u64, u64, u64, i64, u64) -> i32,
    pub pixtral_gelu_tanh_bf16: unsafe extern "C" fn(u64, u64, i64, u64) -> i32,
    pub scatter_mm_embeds_bf16: unsafe extern "C" fn(u64, u64, u64, i32, i32, i32, u64) -> i32,
}

unsafe impl Send for AikoKernels {}
unsafe impl Sync for AikoKernels {}

impl AikoKernels {
    pub fn load(dll_path: &Path, device_id: i32) -> Result<Self, String> {
        unsafe {
            let lib = Library::new(dll_path)
                .map_err(|e| format!("failed to load {:?}: {e}", dll_path))?;
            let k = Self {
                init: *lib.get(b"aiko_init\0").map_err(|e| e.to_string())?,
                destroy: *lib.get(b"aiko_destroy\0").map_err(|e| e.to_string())?,
                last_error_str: *lib
                    .get(b"aiko_last_error_str\0")
                    .map_err(|e| e.to_string())?,
                device_sync: *lib.get(b"aiko_device_sync\0").map_err(|e| e.to_string())?,
                gemm_bf16: *lib.get(b"aiko_gemm_bf16\0").map_err(|e| e.to_string())?,
                gemm_bf16_ws: *lib.get(b"aiko_gemm_bf16_ws\0").map_err(|e| e.to_string())?,
                gemm_mxfp8: *lib.get(b"aiko_gemm_mxfp8\0").map_err(|e| e.to_string())?,
                quantize_bf16_to_mxfp8_swizzled: *lib
                    .get(b"aiko_quantize_bf16_to_mxfp8_swizzled\0")
                    .map_err(|e| e.to_string())?,
                clamped_relu2_mxfp8_quant_swizzled: *lib
                    .get(b"aiko_clamped_relu2_mxfp8_quant_swizzled\0")
                    .map_err(|e| e.to_string())?,
                quantize_weight_with_qscale_mxfp8: *lib
                    .get(b"aiko_quantize_weight_with_qscale_mxfp8\0")
                    .map_err(|e| e.to_string())?,
                bf16_to_f32: *lib.get(b"aiko_bf16_to_f32\0").map_err(|e| e.to_string())?,
                mxfp4_swizzle_scales: *lib
                    .get(b"aiko_mxfp4_swizzle_scales\0")
                    .map_err(|e| e.to_string())?,
                bf16_c12_encode: *lib
                    .get(b"aiko_bf16_c12_encode\0")
                    .map_err(|e| e.to_string())?,
                bf16_c12_gemv: *lib
                    .get(b"aiko_bf16_c12_gemv\0")
                    .map_err(|e| e.to_string())?,
                bf16_c12_dual_gemv: *lib
                    .get(b"aiko_bf16_c12_dual_gemv\0")
                    .map_err(|e| e.to_string())?,
                bf16_c12_triple_gemv: *lib
                    .get(b"aiko_bf16_c12_triple_gemv\0")
                    .map_err(|e| e.to_string())?,
                l2_persist_set_limit: *lib
                    .get(b"aiko_l2_persist_set_limit\0")
                    .map_err(|e| e.to_string())?,
                l2_persist_set_window: *lib
                    .get(b"aiko_l2_persist_set_window\0")
                    .map_err(|e| e.to_string())?,
                gemv_bf16: *lib.get(b"aiko_gemv_bf16\0").map_err(|e| e.to_string())?,
                gemv_mxfp8: *lib.get(b"aiko_gemv_mxfp8\0").map_err(|e| e.to_string())?,
                embed_repeat_wide: *lib
                    .get(b"aiko_embed_repeat_wide\0")
                    .map_err(|e| e.to_string())?,
                wide_write_read_rms_norm: *lib
                    .get(b"aiko_wide_write_read_rms_norm\0")
                    .map_err(|e| e.to_string())?,
                rms_norm_bf16: *lib
                    .get(b"aiko_rms_norm_bf16\0")
                    .map_err(|e| e.to_string())?,
                layer_norm_bf16: *lib
                    .get(b"aiko_layer_norm_bf16\0")
                    .map_err(|e| e.to_string())?,
                add_bf16: *lib.get(b"aiko_add_bf16\0").map_err(|e| e.to_string())?,
                add_rms_norm_bf16: *lib
                    .get(b"aiko_add_rms_norm_bf16\0")
                    .map_err(|e| e.to_string())?,
                embed_gather_bf16: *lib
                    .get(b"aiko_embed_gather_bf16\0")
                    .map_err(|e| e.to_string())?,
                kv_write_bf16: *lib
                    .get(b"aiko_kv_write_bf16\0")
                    .map_err(|e| e.to_string())?,
                mqa_bf16_decode_causal_devpos: *lib
                    .get(b"aiko_mqa_bf16_decode_causal_devpos\0")
                    .map_err(|e| e.to_string())?,
                sparse_mqa_fp8_verify_causal_devpos: *lib
                    .get(b"aiko_sparse_mqa_fp8_verify_causal_devpos\0")
                    .map_err(|e| e.to_string())?,
                gdp_conv1d_spec_state_write: *lib
                    .get(b"aiko_gdp_conv1d_spec_state_write\0")
                    .map_err(|e| e.to_string())?,
                gdp_conv1d_spec_qkv_prep_and_write: *lib
                    .get(b"aiko_gdp_conv1d_spec_qkv_prep_and_write\0")
                    .map_err(|e| e.to_string())?,
                gdp_spec_decode: *lib
                    .get(b"aiko_gdp_spec_decode\0")
                    .map_err(|e| e.to_string())?,
                megatron_norm_concat: *lib
                    .get(b"aiko_megatron_norm_concat\0")
                    .map_err(|e| e.to_string())?,
                residual_add_two_rms_norm: *lib
                    .get(b"aiko_residual_add_two_rms_norm\0")
                    .map_err(|e| e.to_string())?,
                sample_filter_f32_batched: *lib
                    .get(b"aiko_sample_filter_f32_batched\0")
                    .map_err(|e| e.to_string())?,
                clamped_relu2_bf16: *lib
                    .get(b"aiko_clamped_relu2_bf16\0")
                    .map_err(|e| e.to_string())?,
                gdp_conv1d_qkv_prep: *lib
                    .get(b"aiko_gdp_conv1d_qkv_prep\0")
                    .map_err(|e| e.to_string())?,
                gdp_conv1d_state_write: *lib
                    .get(b"aiko_gdp_conv1d_state_write\0")
                    .map_err(|e| e.to_string())?,
                gdp_gates_expand: *lib
                    .get(b"aiko_gdp_gates_expand\0")
                    .map_err(|e| e.to_string())?,
                gdp_decode: *lib.get(b"aiko_gdp_decode\0").map_err(|e| e.to_string())?,
                gdp_prefill_scan: *lib
                    .get(b"aiko_gdp_prefill_scan\0")
                    .map_err(|e| e.to_string())?,
                rmsnorm_gated_silu: *lib
                    .get(b"aiko_rmsnorm_gated_silu\0")
                    .map_err(|e| e.to_string())?,
                kv_pack_fp8_ds_mla: *lib
                    .get(b"aiko_kv_pack_fp8_ds_mla\0")
                    .map_err(|e| e.to_string())?,
                sparse_mqa_fp8_decode: *lib
                    .get(b"aiko_sparse_mqa_fp8_decode\0")
                    .map_err(|e| e.to_string())?,
                sparse_mqa_fp8_prefill_causal: *lib
                    .get(b"aiko_sparse_mqa_fp8_prefill_causal\0")
                    .map_err(|e| e.to_string())?,
                kv_dequant_fp8_to_bf16: *lib
                    .get(b"aiko_kv_dequant_fp8_to_bf16\0")
                    .map_err(|e| e.to_string())?,
                mqa_bf16_prefill_causal: *lib
                    .get(b"aiko_mqa_bf16_prefill_causal\0")
                    .map_err(|e| e.to_string())?,
                mqa_bf16_prefill_sparse: *lib
                    .get(b"aiko_mqa_bf16_prefill_sparse\0")
                    .map_err(|e| e.to_string())?,
                indexer_q_quant_scale: *lib
                    .get(b"aiko_indexer_q_quant_scale\0")
                    .map_err(|e| e.to_string())?,
                indexer_k_norm_cache: *lib
                    .get(b"aiko_indexer_k_norm_cache\0")
                    .map_err(|e| e.to_string())?,
                indexer_mqa_logits_prefill: *lib
                    .get(b"aiko_indexer_mqa_logits_prefill\0")
                    .map_err(|e| e.to_string())?,
                dsa_radix_topk: *lib
                    .get(b"aiko_dsa_radix_topk\0")
                    .map_err(|e| e.to_string())?,
                sparse_mqa_fp8_decode_causal_devpos: *lib
                    .get(b"aiko_sparse_mqa_fp8_decode_causal_devpos\0")
                    .map_err(|e| e.to_string())?,
                sample_filter_f32: *lib
                    .get(b"aiko_sample_filter_f32\0")
                    .map_err(|e| e.to_string())?,
                sigmoid_bias_topk: *lib
                    .get(b"aiko_sigmoid_bias_topk\0")
                    .map_err(|e| e.to_string())?,
                mxfp4_w4a16_moe_clamped_relu2: *lib
                    .get(b"aiko_mxfp4_w4a16_moe_clamped_relu2\0")
                    .map_err(|e| e.to_string())?,
                mxfp4_moe_prefill_cutlass_sm120: *lib
                    .get(b"aiko_mxfp4_moe_prefill_cutlass_sm120\0")
                    .map_err(|e| e.to_string())?,
                argmax_f32: *lib.get(b"aiko_argmax_f32\0").map_err(|e| e.to_string())?,
                lm_head_prepare_screen_g32: *lib
                    .get(b"aiko_lm_head_prepare_screen_g32\0")
                    .map_err(|e| e.to_string())?,
                lm_head_prepare_screen_int6: *lib
                    .get(b"aiko_lm_head_prepare_screen_int6\0")
                    .map_err(|e| e.to_string())?,
                lm_head_prepare_had1bit: *lib
                    .get(b"aiko_lm_head_prepare_had1bit\0")
                    .map_err(|e| e.to_string())?,
                had1bit_sparse_draft: *lib
                    .get(b"aiko_had1bit_sparse_draft\0")
                    .map_err(|e| e.to_string())?,
                screened_lm_head_minp_verify: *lib
                    .get(b"aiko_screened_lm_head_minp_verify\0")
                    .map_err(|e| e.to_string())?,
                screened_lm_head_argmax: *lib
                    .get(b"aiko_screened_lm_head_argmax\0")
                    .map_err(|e| e.to_string())?,
                mtp_advance_draft_slot: *lib
                    .get(b"aiko_mtp_advance_draft_slot\0")
                    .map_err(|e| e.to_string())?,
                split_qkv_bf16: *lib
                    .get(b"aiko_split_qkv_bf16\0")
                    .map_err(|e| e.to_string())?,
                split_qkv_pack_fp8_kv: *lib
                    .get(b"aiko_split_qkv_pack_fp8_kv\0")
                    .map_err(|e| e.to_string())?,
                split_qkv_write_bf16_kv: *lib
                    .get(b"aiko_split_qkv_write_bf16_kv\0")
                    .map_err(|e| e.to_string())?,
                set_mqa_splits_override: *lib
                    .get(b"aiko_set_mqa_splits_override\0")
                    .map_err(|e| e.to_string())?,
                pos_plus_one: *lib.get(b"aiko_pos_plus_one\0").map_err(|e| e.to_string())?,
                sparse_mqa_fp8_verify_sparse_devpos: *lib
                    .get(b"aiko_sparse_mqa_fp8_verify_sparse_devpos\0")
                    .map_err(|e| e.to_string())?,
                mqa_bf16_verify_sparse_devpos: *lib
                    .get(b"aiko_mqa_bf16_verify_sparse_devpos\0")
                    .map_err(|e| e.to_string())?,
                gather_rows_bf16: *lib
                    .get(b"aiko_gather_rows_bf16\0")
                    .map_err(|e| e.to_string())?,
                sparse_mqa_fp8_decode_paged: *lib
                    .get(b"aiko_sparse_mqa_fp8_decode_paged\0")
                    .map_err(|e| e.to_string())?,
                mqa_bf16_decode_paged: *lib
                    .get(b"aiko_mqa_bf16_decode_paged\0")
                    .map_err(|e| e.to_string())?,
                kv_dequant_fp8_to_bf16_paged: *lib
                    .get(b"aiko_kv_dequant_fp8_to_bf16_paged\0")
                    .map_err(|e| e.to_string())?,
                indexer_mqa_logits_paged: *lib
                    .get(b"aiko_indexer_mqa_logits_paged\0")
                    .map_err(|e| e.to_string())?,
                mtp_advance_draft_slot_batched: *lib
                    .get(b"aiko_mtp_advance_draft_slot_batched\0")
                    .map_err(|e| e.to_string())?,
                stage_batch_draft0_from_dev: *lib
                    .get(b"aiko_stage_batch_draft0_from_dev\0")
                    .map_err(|e| e.to_string())?,
                prompt_logprobs_topk_f32: *lib
                    .get(b"aiko_prompt_logprobs_topk_f32\0")
                    .map_err(|e| e.to_string())?,
                pixtral_rope_2d_bf16: *lib
                    .get(b"aiko_pixtral_rope_2d_bf16\0")
                    .map_err(|e| e.to_string())?,
                pixtral_attn_bf16: *lib
                    .get(b"aiko_pixtral_attn_bf16\0")
                    .map_err(|e| e.to_string())?,
                pixtral_silu_mul_bf16: *lib
                    .get(b"aiko_pixtral_silu_mul_bf16\0")
                    .map_err(|e| e.to_string())?,
                pixtral_gelu_tanh_bf16: *lib
                    .get(b"aiko_pixtral_gelu_tanh_bf16\0")
                    .map_err(|e| e.to_string())?,
                scatter_mm_embeds_bf16: *lib
                    .get(b"aiko_scatter_mm_embeds_bf16\0")
                    .map_err(|e| e.to_string())?,
                _lib: lib,
            };
            let rc = (k.init)(device_id);
            k.check("aiko_init", rc)?;
            Ok(k)
        }
    }

    pub fn check(&self, op: &str, rc: i32) -> Result<(), String> {
        if rc == 0 {
            return Ok(());
        }
        let msg = unsafe {
            let p = (self.last_error_str)();
            if p.is_null() {
                "unknown".to_string()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        Err(format!("{op} failed (rc={rc}): {msg}"))
    }
}

impl Drop for AikoKernels {
    fn drop(&mut self) {
        unsafe {
            (self.destroy)();
        }
    }
}
