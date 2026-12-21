//! Zero-Python, zero-LibTorch FFI bindings to `nvcuda.dll` and `aiko_kernels.dll`.

use libloading::Library;
use std::ffi::{c_char, c_void, CStr};
use std::path::Path;

pub type CuDevicePtr = u64;
pub type CuStream = u64;

#[allow(non_snake_case)]
pub struct CudaDriver {
    _lib: Library,
    cu_mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> i32,
    cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> i32,
    cu_memcpy_htod_async: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> i32,
    cu_memcpy_dtoh_async: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> i32,
    cu_memcpy_dtod_async: unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize, CuStream) -> i32,
    cu_memset_d8_async: unsafe extern "C" fn(CuDevicePtr, u8, usize, CuStream) -> i32,
    cu_stream_create: unsafe extern "C" fn(*mut CuStream, u32) -> i32,
    cu_stream_synchronize: unsafe extern "C" fn(CuStream) -> i32,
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
        let rc = unsafe { (self.cu_stream_create)(&mut st, 0) };
        if rc != 0 {
            return Err(format!("cuStreamCreate failed: {rc}"));
        }
        Ok(st)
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
    pub gemm_mxfp8:
        unsafe extern "C" fn(u64, u64, u64, u64, u64, i32, i32, i32, u64, u64, u64) -> i32,
    pub quantize_bf16_to_mxfp8_swizzled: unsafe extern "C" fn(u64, u64, u64, i32, i32, u64) -> i32,
    pub clamped_relu2_mxfp8_quant_swizzled:
        unsafe extern "C" fn(u64, u64, u64, i32, i32, f32, u64) -> i32,
    pub quantize_weight_with_qscale_mxfp8:
        unsafe extern "C" fn(u64, u64, u64, u64, i32, i32, u64) -> i32,
    pub bf16_to_f32: unsafe extern "C" fn(u64, u64, i64, u64) -> i32,
    pub mxfp4_swizzle_scales: unsafe extern "C" fn(u64, u64, i32, i32, i32, u64) -> i32,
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
    pub add_bf16: unsafe extern "C" fn(u64, u64, u64, i64, u64) -> i32,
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
    pub argmax_f32: unsafe extern "C" fn(u64, u64, i32, i32, u64) -> i32,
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
                add_bf16: *lib.get(b"aiko_add_bf16\0").map_err(|e| e.to_string())?,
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
                sigmoid_bias_topk: *lib
                    .get(b"aiko_sigmoid_bias_topk\0")
                    .map_err(|e| e.to_string())?,
                mxfp4_w4a16_moe_clamped_relu2: *lib
                    .get(b"aiko_mxfp4_w4a16_moe_clamped_relu2\0")
                    .map_err(|e| e.to_string())?,
                argmax_f32: *lib.get(b"aiko_argmax_f32\0").map_err(|e| e.to_string())?,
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
