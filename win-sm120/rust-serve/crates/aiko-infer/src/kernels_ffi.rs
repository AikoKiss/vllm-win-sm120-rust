//! Zero-Python, zero-LibTorch FFI bindings to `nvcuda.dll` and `aiko_kernels.dll`.

use libloading::Library;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};

pub type CuDevicePtr = u64;
pub type CuStream = u64;

const CUDA_SUCCESS: i32 = 0;
const CUDA_ERROR_NOT_READY: i32 = 600;
const CU_EVENT_DISABLE_TIMING: u32 = 0x02;
const CU_STREAM_NON_BLOCKING: u32 = 0x01;
const CU_MEMHOSTALLOC_DEFAULT: u32 = 0x00;
const CU_MEMHOSTALLOC_DEVICEMAP: u32 = 0x02;
const CU_STREAM_CAPTURE_MODE_GLOBAL: i32 = 0;
const CU_STREAM_WRITE_VALUE_DEFAULT: u32 = 0x0;

const CU_DEV_ATTR_CAN_MAP_HOST_MEMORY: i32 = 19;
const CU_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
const CU_DEV_ATTR_COMPUTE_CAPABILITY_MINOR: i32 = 76;
const CU_DEV_ATTR_CAN_USE_STREAM_MEM_OPS_V1: i32 = 104;
const CU_DEV_ATTR_CLUSTER_LAUNCH: i32 = 120;

const CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION: u32 = 4;
const CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: u32 = 6;

/// ABI-exact mirror of CUDA 13.4 `CUlaunchAttribute` (72 bytes, align 8).
#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct CuLaunchAttribute {
    pub id: u32,
    pub _pad: u32,
    pub value: [u8; 64],
}

impl Default for CuLaunchAttribute {
    fn default() -> Self {
        Self {
            id: 0,
            _pad: 0,
            value: [0u8; 64],
        }
    }
}

impl CuLaunchAttribute {
    #[inline]
    pub fn cluster_dim(x: u32, y: u32, z: u32) -> Self {
        let mut attr = Self {
            id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
            ..Self::default()
        };
        attr.value[0..4].copy_from_slice(&x.to_le_bytes());
        attr.value[4..8].copy_from_slice(&y.to_le_bytes());
        attr.value[8..12].copy_from_slice(&z.to_le_bytes());
        attr
    }

    #[inline]
    pub fn programmatic_stream_serialization(allowed: bool) -> Self {
        let mut attr = Self {
            id: CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
            ..Self::default()
        };
        let v: i32 = i32::from(allowed);
        attr.value[0..4].copy_from_slice(&v.to_le_bytes());
        attr
    }
}

/// ABI-exact mirror of CUDA 13.4 `CUlaunchConfig` (56 bytes, align 8).
#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct CuLaunchConfig {
    pub grid_dim_x: u32,
    pub grid_dim_y: u32,
    pub grid_dim_z: u32,
    pub block_dim_x: u32,
    pub block_dim_y: u32,
    pub block_dim_z: u32,
    pub shared_mem_bytes: u32,
    pub _pad: u32,
    pub h_stream: CuStream,
    pub attrs: *mut CuLaunchAttribute,
    pub num_attrs: u32,
    pub _pad2: u32,
}

/// High-level extensible launch configuration (`cuLaunchKernelEx`).
#[derive(Clone, Copy, Debug)]
pub struct LaunchExConfig {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared_mem_bytes: u32,
    pub stream: CuStream,
    pub cluster_dim: Option<[u32; 3]>,
    pub pdl_serialize: bool,
}

#[allow(non_snake_case)]
pub struct CudaDriver {
    _lib: Library,
    cu_device_get: unsafe extern "C" fn(*mut i32, i32) -> i32,
    cu_device_get_attribute: unsafe extern "C" fn(*mut i32, i32, i32) -> i32,
    cu_mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> i32,
    cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> i32,
    cu_mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> i32,
    cu_mem_host_alloc: unsafe extern "C" fn(*mut *mut c_void, usize, u32) -> i32,
    cu_mem_host_get_device_ptr: unsafe extern "C" fn(*mut CuDevicePtr, *mut c_void, u32) -> i32,
    cu_mem_free_host: unsafe extern "C" fn(*mut c_void) -> i32,
    cu_memcpy_htod_async: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> i32,
    cu_memcpy_dtoh_async: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> i32,
    cu_memcpy_dtod_async: unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize, CuStream) -> i32,
    cu_memset_d8_async: unsafe extern "C" fn(CuDevicePtr, u8, usize, CuStream) -> i32,
    cu_stream_create: unsafe extern "C" fn(*mut CuStream, u32) -> i32,
    cu_stream_destroy: unsafe extern "C" fn(CuStream) -> i32,
    cu_stream_synchronize: unsafe extern "C" fn(CuStream) -> i32,
    cu_stream_query: unsafe extern "C" fn(CuStream) -> i32,
    cu_stream_write_value32: Option<unsafe extern "C" fn(CuStream, CuDevicePtr, u32, u32) -> i32>,
    cu_stream_wait_event: unsafe extern "C" fn(CuStream, *mut c_void, u32) -> i32,
    cu_event_create: unsafe extern "C" fn(*mut *mut c_void, u32) -> i32,
    cu_event_destroy_v2: unsafe extern "C" fn(*mut c_void) -> i32,
    cu_event_record: unsafe extern "C" fn(*mut c_void, CuStream) -> i32,
    cu_event_query: unsafe extern "C" fn(*mut c_void) -> i32,
    cu_event_synchronize: unsafe extern "C" fn(*mut c_void) -> i32,
    cu_event_elapsed_time: unsafe extern "C" fn(*mut f32, *mut c_void, *mut c_void) -> i32,
    cu_stream_begin_capture: unsafe extern "C" fn(CuStream, i32) -> i32,
    cu_stream_end_capture: unsafe extern "C" fn(CuStream, *mut *mut c_void) -> i32,
    cu_graph_instantiate_with_flags:
        unsafe extern "C" fn(*mut *mut c_void, *mut c_void, u64) -> i32,
    cu_graph_launch: unsafe extern "C" fn(*mut c_void, CuStream) -> i32,
    cu_graph_exec_destroy: unsafe extern "C" fn(*mut c_void) -> i32,
    cu_graph_destroy: unsafe extern "C" fn(*mut c_void) -> i32,
    cu_module_load_data_ex:
        unsafe extern "C" fn(*mut *mut c_void, *const c_void, u32, *mut i32, *mut *mut c_void) -> i32,
    cu_module_unload: unsafe extern "C" fn(*mut c_void) -> i32,
    cu_module_get_function:
        unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> i32,
    cu_launch_kernel: unsafe extern "C" fn(
        *mut c_void,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        CuStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> i32,
    cu_launch_kernel_ex: Option<
        unsafe extern "C" fn(
            *const CuLaunchConfig,
            *mut c_void,
            *mut *mut c_void,
            *mut *mut c_void,
        ) -> i32,
    >,
    cu_device_primary_ctx_retain: unsafe extern "C" fn(*mut *mut c_void, i32) -> i32,
    cu_device_primary_ctx_release: unsafe extern "C" fn(i32) -> i32,
    cu_ctx_set_current: unsafe extern "C" fn(*mut c_void) -> i32,
    device_id: i32,
    ctx: *mut c_void,
    sm_arch: u32,
    supports_map_host_mem: bool,
    supports_stream_mem_ops: bool,
    supports_cluster_launch: bool,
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
            let cu_stream_write_value32 = lib
                .get::<unsafe extern "C" fn(CuStream, CuDevicePtr, u32, u32) -> i32>(
                    b"cuStreamWriteValue32_v2\0",
                )
                .ok()
                .map(|s| *s)
                .or_else(|| {
                    lib.get::<unsafe extern "C" fn(CuStream, CuDevicePtr, u32, u32) -> i32>(
                        b"cuStreamWriteValue32\0",
                    )
                    .ok()
                    .map(|s| *s)
                });
            let cu_launch_kernel_ex = lib
                .get::<unsafe extern "C" fn(
                    *const CuLaunchConfig,
                    *mut c_void,
                    *mut *mut c_void,
                    *mut *mut c_void,
                ) -> i32>(b"cuLaunchKernelEx\0")
                .ok()
                .map(|s| *s);
            let mut drv = Self {
                cu_device_get: *lib.get(b"cuDeviceGet\0").map_err(|e| e.to_string())?,
                cu_device_get_attribute: *lib
                    .get(b"cuDeviceGetAttribute\0")
                    .map_err(|e| e.to_string())?,
                cu_mem_alloc: *lib.get(b"cuMemAlloc_v2\0").map_err(|e| e.to_string())?,
                cu_mem_free: *lib.get(b"cuMemFree_v2\0").map_err(|e| e.to_string())?,
                cu_mem_get_info: *lib.get(b"cuMemGetInfo_v2\0").map_err(|e| e.to_string())?,
                cu_mem_host_alloc: *lib.get(b"cuMemHostAlloc\0").map_err(|e| e.to_string())?,
                cu_mem_host_get_device_ptr: *lib
                    .get(b"cuMemHostGetDevicePointer_v2\0")
                    .map_err(|e| e.to_string())?,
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
                cu_stream_destroy: *lib.get(b"cuStreamDestroy_v2\0").map_err(|e| e.to_string())?,
                cu_stream_synchronize: *lib
                    .get(b"cuStreamSynchronize\0")
                    .map_err(|e| e.to_string())?,
                cu_stream_query: *lib.get(b"cuStreamQuery\0").map_err(|e| e.to_string())?,
                cu_stream_write_value32,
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
                cu_event_elapsed_time: *lib
                    .get(b"cuEventElapsedTime\0")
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
                cu_module_load_data_ex: *lib
                    .get(b"cuModuleLoadDataEx\0")
                    .map_err(|e| e.to_string())?,
                cu_module_unload: *lib.get(b"cuModuleUnload\0").map_err(|e| e.to_string())?,
                cu_module_get_function: *lib
                    .get(b"cuModuleGetFunction\0")
                    .map_err(|e| e.to_string())?,
                cu_launch_kernel: *lib.get(b"cuLaunchKernel\0").map_err(|e| e.to_string())?,
                cu_launch_kernel_ex,
                cu_device_primary_ctx_retain: *lib
                    .get(b"cuDevicePrimaryCtxRetain\0")
                    .map_err(|e| e.to_string())?,
                cu_device_primary_ctx_release: *lib
                    .get(b"cuDevicePrimaryCtxRelease_v2\0")
                    .map_err(|e| e.to_string())?,
                cu_ctx_set_current: *lib.get(b"cuCtxSetCurrent\0").map_err(|e| e.to_string())?,
                device_id,
                ctx: std::ptr::null_mut(),
                sm_arch: 0,
                supports_map_host_mem: false,
                supports_stream_mem_ops: false,
                supports_cluster_launch: false,
                _lib: lib,
            };
            let mut dev: i32 = 0;
            if (drv.cu_device_get)(&mut dev, device_id) == CUDA_SUCCESS {
                let attr_val = |attr: i32| -> i32 {
                    let mut v: i32 = 0;
                    if (drv.cu_device_get_attribute)(&mut v, attr, dev) == CUDA_SUCCESS {
                        v
                    } else {
                        0
                    }
                };
                let maj = attr_val(CU_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR).max(0) as u32;
                let min = attr_val(CU_DEV_ATTR_COMPUTE_CAPABILITY_MINOR).max(0) as u32;
                drv.sm_arch = maj * 10 + min;
                drv.supports_map_host_mem = attr_val(CU_DEV_ATTR_CAN_MAP_HOST_MEMORY) != 0;
                drv.supports_stream_mem_ops = attr_val(CU_DEV_ATTR_CAN_USE_STREAM_MEM_OPS_V1) != 0;
                drv.supports_cluster_launch = attr_val(CU_DEV_ATTR_CLUSTER_LAUNCH) != 0;
            }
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
}

impl Drop for CudaDriver {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe {
                let _ = (self.cu_device_primary_ctx_release)(self.device_id);
            }
            self.ctx = std::ptr::null_mut();
        }
    }
}

impl CudaDriver {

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

    pub fn destroy_stream(&self, stream: CuStream) {
        if stream != 0 {
            unsafe {
                let _ = (self.cu_stream_destroy)(stream);
            }
        }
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

    #[inline]
    pub fn sm_arch(&self) -> u32 {
        self.sm_arch
    }

    #[inline]
    pub fn supports_stream_mem_ops(&self) -> bool {
        self.supports_map_host_mem
            && self.supports_stream_mem_ops
            && self.cu_stream_write_value32.is_some()
    }

    #[inline]
    pub fn supports_cluster_launch(&self) -> bool {
        self.supports_cluster_launch
    }

    #[inline]
    pub fn supports_launch_ex(&self) -> bool {
        self.cu_launch_kernel_ex.is_some()
    }

    pub fn create_stream_waiter(&self, test_stream: CuStream) -> Result<StreamWaiter, String> {
        let fallback_ev = self.create_event()?;
        let env_enabled = std::env::var("AIKO_FLAG_WAIT")
            .ok()
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let mut waiter = StreamWaiter {
            host_ptr: std::ptr::null_mut(),
            dev_ptr: 0,
            seq: AtomicU32::new(0),
            use_flag: false,
            write_fn: self.cu_stream_write_value32,
            query_stream_fn: self.cu_stream_query,
            sync_stream_fn: self.cu_stream_synchronize,
            free_host_fn: self.cu_mem_free_host,
            fallback_ev,
        };
        if env_enabled && self.supports_stream_mem_ops() {
            if let Some(write_fn) = self.cu_stream_write_value32 {
                let mut hptr: *mut c_void = std::ptr::null_mut();
                let rc = unsafe { (self.cu_mem_host_alloc)(&mut hptr, 64, CU_MEMHOSTALLOC_DEVICEMAP) };
                if rc == CUDA_SUCCESS && !hptr.is_null() {
                    let mut dptr: CuDevicePtr = 0;
                    let drc = unsafe { (self.cu_mem_host_get_device_ptr)(&mut dptr, hptr, 0) };
                    if drc == CUDA_SUCCESS && dptr != 0 {
                        unsafe {
                            std::ptr::write_bytes(hptr.cast::<u8>(), 0, 64);
                        }
                        waiter.host_ptr = hptr.cast::<u8>();
                        waiter.dev_ptr = dptr;
                        // One-time WDDM self-test: verify GPU write-value reaches host memory cleanly.
                        let trc = unsafe {
                            (write_fn)(test_stream, dptr, 1u32, CU_STREAM_WRITE_VALUE_DEFAULT)
                        };
                        let src = if trc == CUDA_SUCCESS {
                            unsafe { (self.cu_stream_synchronize)(test_stream) }
                        } else {
                            trc
                        };
                        let seen = unsafe { (*(hptr.cast::<AtomicU32>())).load(Ordering::Acquire) };
                        if src == CUDA_SUCCESS && seen == 1 {
                            waiter.seq.store(1, Ordering::Relaxed);
                            waiter.use_flag = true;
                        } else {
                            eprintln!(
                                "[aiko-infer] StreamWaiter flag self-test failed (rc={src}, seen={seen}); falling back to CuEvent"
                            );
                        }
                    } else {
                        unsafe {
                            let _ = (self.cu_mem_free_host)(hptr);
                        }
                    }
                }
            }
        }
        Ok(waiter)
    }

    pub fn load_cubin(&self, cubin: &[u8]) -> Result<CuModule, String> {
        if cubin.is_empty() {
            return Err("load_cubin: empty cubin bytes".to_string());
        }
        let mut module: *mut c_void = std::ptr::null_mut();
        let rc = unsafe {
            (self.cu_module_load_data_ex)(
                &mut module,
                cubin.as_ptr().cast(),
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        if rc != CUDA_SUCCESS || module.is_null() {
            return Err(format!("cuModuleLoadDataEx failed: {rc}"));
        }
        Ok(CuModule {
            handle: module,
            get_fn: self.cu_module_get_function,
            unload_fn: self.cu_module_unload,
        })
    }

    /// Launch a `CuFunction` via `cuLaunchKernelEx` (with cluster / PDL attributes when enabled),
    /// falling back to `cuLaunchKernel` if `cuLaunchKernelEx` is unavailable.
    ///
    /// # Safety
    /// Caller must ensure `params` matches the kernel signature and all device pointers remain valid.
    pub unsafe fn launch_kernel_ex(
        &self,
        func: CuFunction,
        cfg: LaunchExConfig,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        let mut attrs = [CuLaunchAttribute::default(); 2];
        let mut num_attrs: u32 = 0;
        if let Some([cx, cy, cz]) = cfg.cluster_dim {
            if self.supports_cluster_launch && (cx > 1 || cy > 1 || cz > 1) {
                attrs[num_attrs as usize] = CuLaunchAttribute::cluster_dim(cx, cy, cz);
                num_attrs += 1;
            }
        }
        if cfg.pdl_serialize && self.sm_arch >= 90 {
            attrs[num_attrs as usize] = CuLaunchAttribute::programmatic_stream_serialization(true);
            num_attrs += 1;
        }
        let params_ptr = if params.is_empty() {
            std::ptr::null_mut()
        } else {
            params.as_mut_ptr()
        };
        if let Some(launch_ex) = self.cu_launch_kernel_ex {
            let cu_cfg = CuLaunchConfig {
                grid_dim_x: cfg.grid[0],
                grid_dim_y: cfg.grid[1],
                grid_dim_z: cfg.grid[2],
                block_dim_x: cfg.block[0],
                block_dim_y: cfg.block[1],
                block_dim_z: cfg.block[2],
                shared_mem_bytes: cfg.shared_mem_bytes,
                _pad: 0,
                h_stream: cfg.stream,
                attrs: if num_attrs > 0 {
                    attrs.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                num_attrs,
                _pad2: 0,
            };
            let rc = (launch_ex)(&cu_cfg, func.handle, params_ptr, std::ptr::null_mut());
            if rc != CUDA_SUCCESS {
                return Err(format!("cuLaunchKernelEx failed: {rc}"));
            }
            return Ok(());
        }
        let rc = (self.cu_launch_kernel)(
            func.handle,
            cfg.grid[0],
            cfg.grid[1],
            cfg.grid[2],
            cfg.block[0],
            cfg.block[1],
            cfg.block[2],
            cfg.shared_mem_bytes,
            cfg.stream,
            params_ptr,
            std::ptr::null_mut(),
        );
        if rc != CUDA_SUCCESS {
            return Err(format!("cuLaunchKernel failed: {rc}"));
        }
        Ok(())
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

    pub fn create_timed_event(&self) -> Result<CuEvent, String> {
        let mut ev: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { (self.cu_event_create)(&mut ev, 0) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuEventCreate(timed) failed: {rc}"));
        }
        Ok(CuEvent {
            handle: ev,
            destroy_fn: self.cu_event_destroy_v2,
            record_fn: self.cu_event_record,
            query_fn: self.cu_event_query,
            sync_fn: self.cu_event_synchronize,
        })
    }

    pub fn event_elapsed_ms(&self, start: &CuEvent, end: &CuEvent) -> Result<f32, String> {
        let mut ms = 0.0_f32;
        let rc = unsafe { (self.cu_event_elapsed_time)(&mut ms, start.handle, end.handle) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuEventElapsedTime failed: {rc}"));
        }
        Ok(ms)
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

/// Userspace pinned-flag completion waiter modeled on `NVIDIA/cuda-rust` `cuda-async`.
///
/// Enqueues a single GPU `cuStreamWriteValue32_v2` into device-mapped pinned host memory and
/// polls an `AtomicU32` in pure userspace (zero WDDM driver thunks per spin iteration), while
/// probing `cuStreamQuery` periodically to surface sticky CUDA device faults immediately.
/// Automatically falls back to `CuEvent` when disabled (`AIKO_FLAG_WAIT=0`) or unsupported.
pub struct StreamWaiter {
    host_ptr: *mut u8,
    dev_ptr: CuDevicePtr,
    seq: AtomicU32,
    use_flag: bool,
    write_fn: Option<unsafe extern "C" fn(CuStream, CuDevicePtr, u32, u32) -> i32>,
    query_stream_fn: unsafe extern "C" fn(CuStream) -> i32,
    sync_stream_fn: unsafe extern "C" fn(CuStream) -> i32,
    free_host_fn: unsafe extern "C" fn(*mut c_void) -> i32,
    fallback_ev: CuEvent,
}

unsafe impl Send for StreamWaiter {}
unsafe impl Sync for StreamWaiter {}

impl StreamWaiter {
    #[inline]
    pub fn mode_name(&self) -> &'static str {
        if self.use_flag {
            "pinned-flag"
        } else {
            "event"
        }
    }

    #[inline]
    pub fn is_flag_mode(&self) -> bool {
        self.use_flag
    }

    #[inline]
    pub fn record_and_wait(&self, stream: CuStream, spin_limit_us: u32) -> Result<(), String> {
        if !self.use_flag {
            self.fallback_ev.record(stream)?;
            return self.fallback_ev.spin_wait(spin_limit_us);
        }
        let Some(write_fn) = self.write_fn else {
            self.fallback_ev.record(stream)?;
            return self.fallback_ev.spin_wait(spin_limit_us);
        };
        let mut next_seq = self.seq.load(Ordering::Relaxed).wrapping_add(1);
        if next_seq == 0 {
            next_seq = 1;
        }
        self.seq.store(next_seq, Ordering::Relaxed);
        let rc =
            unsafe { (write_fn)(stream, self.dev_ptr, next_seq, CU_STREAM_WRITE_VALUE_DEFAULT) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuStreamWriteValue32_v2 failed: {rc}"));
        }
        let flag = unsafe { &*(self.host_ptr.cast::<AtomicU32>()) };
        if flag.load(Ordering::Acquire) == next_seq {
            return Ok(());
        }
        let deadline =
            std::time::Instant::now() + std::time::Duration::from_micros(spin_limit_us as u64);
        let mut iter: u32 = 0;
        loop {
            for _ in 0..4 {
                std::hint::spin_loop();
            }
            if flag.load(Ordering::Acquire) == next_seq {
                return Ok(());
            }
            iter = iter.wrapping_add(1);
            if (iter & 16383) == 0 {
                // Probe stream health to abort promptly on sticky CUDA device faults.
                let qrc = unsafe { (self.query_stream_fn)(stream) };
                if qrc != CUDA_SUCCESS && qrc != CUDA_ERROR_NOT_READY {
                    return Err(format!("CUDA stream fault during flag wait: {qrc}"));
                }
                if qrc == CUDA_SUCCESS && flag.load(Ordering::Acquire) == next_seq {
                    return Ok(());
                }
            }
            if (iter & 1023) == 0 && std::time::Instant::now() >= deadline {
                let src = unsafe { (self.sync_stream_fn)(stream) };
                return if src == CUDA_SUCCESS {
                    Ok(())
                } else {
                    Err(format!("cuStreamSynchronize failed after flag timeout: {src}"))
                };
            }
        }
    }
}

impl Drop for StreamWaiter {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() {
            unsafe {
                let _ = (self.free_host_fn)(self.host_ptr.cast());
            }
            self.host_ptr = std::ptr::null_mut();
        }
    }
}

/// RAII CUDA driver module loaded from cubin/PTX bytes (`cuModuleLoadDataEx`).
pub struct CuModule {
    handle: *mut c_void,
    get_fn: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> i32,
    unload_fn: unsafe extern "C" fn(*mut c_void) -> i32,
}

unsafe impl Send for CuModule {}
unsafe impl Sync for CuModule {}

impl CuModule {
    pub fn get_function(&self, name: &str) -> Result<CuFunction, String> {
        let cname = CString::new(name).map_err(|e| format!("invalid kernel name: {e}"))?;
        let mut func: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { (self.get_fn)(&mut func, self.handle, cname.as_ptr()) };
        if rc != CUDA_SUCCESS || func.is_null() {
            return Err(format!("cuModuleGetFunction({name}) failed: {rc}"));
        }
        Ok(CuFunction { handle: func })
    }
}

impl Drop for CuModule {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = (self.unload_fn)(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

/// Copyable handle to a function inside a live `CuModule`.
#[derive(Clone, Copy, Debug)]
pub struct CuFunction {
    handle: *mut c_void,
}

unsafe impl Send for CuFunction {}
unsafe impl Sync for CuFunction {}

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
    pub gdp_conv1d_state_write_snap: Option<
        unsafe extern "C" fn(u64, u64, u64, u64, u64, i32, i32, i32, i32, i32, i32, u64) -> i32,
    >,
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
    pub gdp_prefill_scan_snap: Option<
        unsafe extern "C" fn(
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
            i32,
            u64,
        ) -> i32,
    >,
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
    pub kvbm_transfer_blocks: unsafe extern "C" fn(u64, u64, u64, i32, i64, i32, u64) -> i32,
    // Optional DFlash-2 + batched Top-K kernels (`dflash2_kernels.cu`)
    pub dflash2_grouped_conv_bf16: Option<
        unsafe extern "C" fn(u64, u64, u64, u64, i32, i32, i32, i32, i32, i32, u64) -> i32,
    >,
    pub dflash2_conv_residual_norm_bf16: Option<
        unsafe extern "C" fn(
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
            f32,
            u64,
        ) -> i32,
    >,
    pub dflash2_store_kv_bf16: Option<
        unsafe extern "C" fn(u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, f32, i32, f32, u64)
            -> i32,
    >,
    pub dflash2_gqa_attn_bf16: Option<
        unsafe extern "C" fn(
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
            f32,
            i32,
            f32,
            f32,
            u64,
        ) -> i32,
    >,
    pub dflash2_score_edges_f32: Option<
        unsafe extern "C" fn(u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32, u64) -> i32,
    >,
    pub dflash2_selector_walk: Option<
        unsafe extern "C" fn(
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
            u64,
        ) -> i32,
    >,
    pub topk_f32_batched:
        Option<unsafe extern "C" fn(u64, u64, u64, i32, i32, i32, u64) -> i32>,
    pub topk_f32_batched_ws:
        Option<unsafe extern "C" fn(u64, u64, u64, u64, u64, i32, i32, i32, u64) -> i32>,
    pub dflash2_verify_sample_f32: Option<
        unsafe extern "C" fn(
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
            f32,
            f32,
            u64,
            i64,
            u64,
        ) -> i32,
    >,
    pub dflash2_verify_sample_f32_ws: Option<
        unsafe extern "C" fn(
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
            f32,
            f32,
            u64,
            i64,
            u64,
        ) -> i32,
    >,
    pub dflash2_verify_topk_sample_f32: Option<
        unsafe extern "C" fn(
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
            f32,
            f32,
            f32,
            u64,
            i64,
            u64,
        ) -> i32,
    >,
    pub dflash2_scatter_tap_bf16:
        Option<unsafe extern "C" fn(u64, u64, i32, i32, i32, i32, u64) -> i32>,
    pub dflash2_store_kv_strided_bf16: Option<
        unsafe extern "C" fn(
            u64, u64, u64, i32, i32, i32, u64, u64, u64, i32, i32, i32, f32, i32, f32, u64,
        ) -> i32,
    >,
    pub dflash2_silu_mul_fused_bf16:
        Option<unsafe extern "C" fn(u64, u64, i32, i32, u64) -> i32>,
    pub dflash2_gqa_attn_strided_q_bf16: Option<
        unsafe extern "C" fn(
            u64, u64, i32, u64, u64, u64, u64, u64, u64, u64,
            i32, i32, i32, i32, i32, i32, i32, i32, f32, i32, f32, f32, u64,
        ) -> i32,
    >,
    pub dflash2_gqa_attn_split_bf16: Option<
        unsafe extern "C" fn(
            u64, u64, u64, u64, i32, u64, u64, u64, u64, u64, u64, u64,
            i32, i32, i32, i32, i32, i32, i32, i32, f32, i32, f32, f32, i32, u64,
        ) -> i32,
    >,
    pub screened_lm_head_topk_f32: Option<
        unsafe extern "C" fn(
            u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
            i32, i32, i32, i32, u64,
        ) -> i32,
    >,
    pub screened_lm_head_minp_filter_f32: Option<
        unsafe extern "C" fn(
            u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
            i32, i32, f32, f32, u64,
        ) -> i32,
    >,
    pub screened_lm_head_dflash2_verify_f32: Option<
        unsafe extern "C" fn(
            u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
            i32, i32, i32, i32, f32, f32, u64, i64, u64,
        ) -> i32,
    >,
    // Optional Qwen4-35B-A3B NVFP4 QAT kernels (`qwen4_kernels.cu`)
    pub q4_broadcast_embed_bf16:
        Option<unsafe extern "C" fn(u64, u64, u64, i32, i32, i32, u64) -> i32>,
    pub q4_mhc_rms_norm_bf16:
        Option<unsafe extern "C" fn(u64, u64, u64, i32, i32, f32, u64) -> i32>,
    pub q4_mhc_down_silu_bf16: Option<unsafe extern "C" fn(u64, i64, i32, u64) -> i32>,
    pub q4_mhc_pre_gated_bf16:
        Option<unsafe extern "C" fn(u64, u64, u64, i32, i32, i32, u64) -> i32>,
    pub q4_mhc_post_inject_bf16:
        Option<unsafe extern "C" fn(u64, u64, u64, u64, i32, i32, i32, u64) -> i32>,
    pub q4_ple_postops_bf16: Option<
        unsafe extern "C" fn(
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
            f32,
            u64,
        ) -> i32,
    >,
    pub q4_router_topk8: Option<unsafe extern "C" fn(u64, u64, u64, i32, i32, i32, u64) -> i32>,
    pub q4_nvfp4_moe_bf16: Option<
        unsafe extern "C" fn(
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
            u64,
        ) -> i32,
    >,
    pub q4_add_gated_shared_bf16:
        Option<unsafe extern "C" fn(u64, u64, u64, i32, i32, u64) -> i32>,
    pub q4_qsa_split_q_gate_norm_rope: Option<
        unsafe extern "C" fn(u64, u64, u64, u64, u64, i32, i32, i32, i32, f32, f32, u64) -> i32,
    >,
    pub q4_qsa_store_kv_bf16: Option<
        unsafe extern "C" fn(u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, f32, f32, u64)
            -> i32,
    >,
    pub q4_qsa_attn_bf16: Option<
        unsafe extern "C" fn(u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, f32, u64)
            -> i32,
    >,
    pub q4_sigmoid_mul_bf16: Option<unsafe extern "C" fn(u64, u64, u64, i64, u64) -> i32>,
    pub q4_gdn_forward_seq: Option<
        unsafe extern "C" fn(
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
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            f32,
            u64,
        ) -> i32,
    >,
    pub q4_gdn_forward_devslot: Option<
        unsafe extern "C" fn(
            u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
            u64, u64, i32, i32, i32, i32, i32, i32, i32, f32, u64,
        ) -> i32,
    >,
    pub q4_ple_postops_devslot: Option<
        unsafe extern "C" fn(
            u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
            i32, i32, i32, i32, f32, u64,
        ) -> i32,
    >,
    pub q4_ple_history_rollback:
        Option<unsafe extern "C" fn(u64, u64, u64, i32, i32, u64) -> i32>,
    pub q4_split_hc_down_inject_bf16:
        Option<unsafe extern "C" fn(u64, u64, u64, i32, i32, i32, u64) -> i32>,
    pub q4_split_gdn_in_bf16:
        Option<unsafe extern "C" fn(u64, u64, u64, u64, u64, i32, i32, i32, i32, u64) -> i32>,
    pub q4_split_qsa_qkv_bf16:
        Option<unsafe extern "C" fn(u64, u64, u64, u64, i32, i32, i32, u64) -> i32>,
    pub q4_split_moe_in_bf16:
        Option<unsafe extern "C" fn(u64, u64, u64, u64, u64, i32, i32, i32, i32, u64) -> i32>,
    pub q4_qsa_idx_store_k_bf16: Option<
        unsafe extern "C" fn(u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, f32, f32, u64)
            -> i32,
    >,
    pub q4_qsa_idx_select_topk: Option<
        unsafe extern "C" fn(
            u64, u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32, i32, i32, f32, f32, u64,
        ) -> i32,
    >,
    pub q4_qsa_attn_sparse_bf16: Option<
        unsafe extern "C" fn(
            u64, u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32, f32, u64,
        ) -> i32,
    >,
    pub q4_qsa_prep_qkv_strided: Option<
        unsafe extern "C" fn(
            u64, u64, u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, f32, f32, u64,
        ) -> i32,
    >,
    pub q4_qsa_attn_flash_gated_bf16: Option<
        unsafe extern "C" fn(
            u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
            i32, i32, i32, i32, i32, i32, f32, u64,
        ) -> i32,
    >,
    pub q4_nvfp4_moe_grouped_bf16: Option<
        unsafe extern "C" fn(
            u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
            i32, i32, i32, i32, i32, u64,
        ) -> i32,
    >,
    pub cutlass_nvfp4_group_mm_sm120: Option<
        unsafe extern "C" fn(
            u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
            i32, i32, i32, i32, u64, u64, u64,
        ) -> i32,
    >,
    pub q4_moe_nvfp4_meta_and_scatter_quant: Option<
        unsafe extern "C" fn(
            u64, u64, u64, u64, u64, u64,
            i32, i32, i32, i32, i32, u64,
        ) -> i32,
    >,
    pub q4_moe_nvfp4_silu_mul_quant: Option<
        unsafe extern "C" fn(
            u64, u64, u64, u64, u64, u64,
            i32, i32, i32, i32, u64,
        ) -> i32,
    >,
    pub q4_moe_nvfp4_weighted_reduce_bf16: Option<
        unsafe extern "C" fn(
            u64, u64, u64, u64,
            i32, i32, i32, i32, u64,
        ) -> i32,
    >,
    pub q4_moe_prep_fused_bf16: Option<
        unsafe extern "C" fn(u64, u64, u64, u64, u64, i32, i32, i32, i32, i32, u64) -> i32,
    >,
    pub q4_add_shared_mhc_inject_bf16: Option<
        unsafe extern "C" fn(u64, u64, u64, u64, u64, u64, i32, i32, i32, u64) -> i32,
    >,
    pub q4_gdn_forward_devslot_strided: Option<
        unsafe extern "C" fn(
            u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
            i32, i32, i32, i32, i32, i32, i32, f32, u64,
        ) -> i32,
    >,
    pub q4_ple_postops_varlen_devslot: Option<
        unsafe extern "C" fn(
            u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
            i32, i32, i32, i32, f32, u64,
        ) -> i32,
    >,
    pub q4_gdn_forward_varlen_strided: Option<
        unsafe extern "C" fn(
            u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
            i32, i32, i32, i32, i32, f32, u64,
        ) -> i32,
    >,
    pub q4_mhc_down_inject_silu_c12_bf16:
        Option<unsafe extern "C" fn(u64, u64, u64, u64, i32, i32, i32, i32, u64) -> i32>,
    pub q4_mhc_down_inject_silu_mma_bf16:
        Option<unsafe extern "C" fn(u64, u64, u64, u64, u64, i32, i32, i32, i32, u64) -> i32>,
    pub q4_mhc_up_pre_gated_c12_bf16:
        Option<unsafe extern "C" fn(u64, u64, u64, u64, i32, i32, i32, i32, u64) -> i32>,
    pub q4_gdn_forward_devslot_wy_strided: Option<
        unsafe extern "C" fn(
            u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
            i32, i32, i32, i32, i32, f32, u64,
        ) -> i32,
    >,
    pub q4_qsa_attn_flash_gated_wmma_bf16: Option<
        unsafe extern "C" fn(
            u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
            i32, i32, i32, i32, i32, i32, f32, u64,
        ) -> i32,
    >,
    pub q4_mhc_up_pre_gated_mma_bf16:
        Option<unsafe extern "C" fn(u64, u64, u64, u64, i32, i32, i32, i32, u64) -> i32>,
    pub q4_mhc_post_inject_rms_norm_bf16: Option<
        unsafe extern "C" fn(u64, u64, u64, u64, u64, u64, i32, i32, i32, f32, u64) -> i32,
    >,
    pub q4_add_shared_mhc_inject_rms_norm_bf16: Option<
        unsafe extern "C" fn(
            u64, u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, f32, u64,
        ) -> i32,
    >,
    pub q4_ple_postops_devslot_snap: Option<
        unsafe extern "C" fn(
            u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
            i32, i32, i32, i32, f32, i32, i32, u64,
        ) -> i32,
    >,
    pub q4_gdn_forward_devslot_strided_snap: Option<
        unsafe extern "C" fn(
            u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
            i32, i32, i32, i32, i32, i32, i32, f32, i32, i32, u64,
        ) -> i32,
    >,
    pub q4_moe_nvfp4_silu_mul_quant_fused: Option<
        unsafe extern "C" fn(
            u64, u64, u64, u64, u64, u64,
            i32, i32, i32, i32, u64,
        ) -> i32,
    >,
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
                gdp_conv1d_state_write_snap: lib
                    .get(b"aiko_gdp_conv1d_state_write_snap\0")
                    .ok()
                    .map(|s| *s),
                gdp_gates_expand: *lib
                    .get(b"aiko_gdp_gates_expand\0")
                    .map_err(|e| e.to_string())?,
                gdp_decode: *lib.get(b"aiko_gdp_decode\0").map_err(|e| e.to_string())?,
                gdp_prefill_scan: *lib
                    .get(b"aiko_gdp_prefill_scan\0")
                    .map_err(|e| e.to_string())?,
                gdp_prefill_scan_snap: lib
                    .get(b"aiko_gdp_prefill_scan_snap\0")
                    .ok()
                    .map(|s| *s),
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
                kvbm_transfer_blocks: *lib
                    .get(b"aiko_kvbm_transfer_blocks\0")
                    .map_err(|e| e.to_string())?,
                dflash2_grouped_conv_bf16: lib
                    .get(b"aiko_dflash2_grouped_conv_bf16\0")
                    .ok()
                    .map(|s| *s),
                dflash2_conv_residual_norm_bf16: lib
                    .get(b"aiko_dflash2_conv_residual_norm_bf16\0")
                    .ok()
                    .map(|s| *s),
                dflash2_store_kv_bf16: lib
                    .get(b"aiko_dflash2_store_kv_bf16\0")
                    .ok()
                    .map(|s| *s),
                dflash2_gqa_attn_bf16: lib
                    .get(b"aiko_dflash2_gqa_attn_bf16\0")
                    .ok()
                    .map(|s| *s),
                dflash2_score_edges_f32: lib
                    .get(b"aiko_dflash2_score_edges_f32\0")
                    .ok()
                    .map(|s| *s),
                dflash2_selector_walk: lib
                    .get(b"aiko_dflash2_selector_walk\0")
                    .ok()
                    .map(|s| *s),
                topk_f32_batched: lib
                    .get(b"aiko_topk_f32_batched\0")
                    .ok()
                    .map(|s| *s),
                topk_f32_batched_ws: lib
                    .get(b"aiko_topk_f32_batched_ws\0")
                    .ok()
                    .map(|s| *s),
                dflash2_verify_sample_f32: lib
                    .get(b"aiko_dflash2_verify_sample_f32\0")
                    .ok()
                    .map(|s| *s),
                dflash2_verify_sample_f32_ws: lib
                    .get(b"aiko_dflash2_verify_sample_f32_ws\0")
                    .ok()
                    .map(|s| *s),
                dflash2_verify_topk_sample_f32: lib
                    .get(b"aiko_dflash2_verify_topk_sample_f32\0")
                    .ok()
                    .map(|s| *s),
                dflash2_scatter_tap_bf16: lib
                    .get(b"aiko_dflash2_scatter_tap_bf16\0")
                    .ok()
                    .map(|s| *s),
                dflash2_store_kv_strided_bf16: lib
                    .get(b"aiko_dflash2_store_kv_strided_bf16\0")
                    .ok()
                    .map(|s| *s),
                dflash2_silu_mul_fused_bf16: lib
                    .get(b"aiko_dflash2_silu_mul_fused_bf16\0")
                    .ok()
                    .map(|s| *s),
                dflash2_gqa_attn_strided_q_bf16: lib
                    .get(b"aiko_dflash2_gqa_attn_strided_q_bf16\0")
                    .ok()
                    .map(|s| *s),
                q4_broadcast_embed_bf16: lib
                    .get(b"aiko_q4_broadcast_embed_bf16\0")
                    .ok()
                    .map(|s| *s),
                q4_mhc_rms_norm_bf16: lib
                    .get(b"aiko_q4_mhc_rms_norm_bf16\0")
                    .ok()
                    .map(|s| *s),
                q4_mhc_down_silu_bf16: lib
                    .get(b"aiko_q4_mhc_down_silu_bf16\0")
                    .ok()
                    .map(|s| *s),
                q4_mhc_pre_gated_bf16: lib
                    .get(b"aiko_q4_mhc_pre_gated_bf16\0")
                    .ok()
                    .map(|s| *s),
                q4_mhc_post_inject_bf16: lib
                    .get(b"aiko_q4_mhc_post_inject_bf16\0")
                    .ok()
                    .map(|s| *s),
                q4_ple_postops_bf16: lib
                    .get(b"aiko_q4_ple_postops_bf16\0")
                    .ok()
                    .map(|s| *s),
                q4_router_topk8: lib.get(b"aiko_q4_router_topk8\0").ok().map(|s| *s),
                q4_nvfp4_moe_bf16: lib.get(b"aiko_q4_nvfp4_moe_bf16\0").ok().map(|s| *s),
                q4_add_gated_shared_bf16: lib
                    .get(b"aiko_q4_add_gated_shared_bf16\0")
                    .ok()
                    .map(|s| *s),
                q4_qsa_split_q_gate_norm_rope: lib
                    .get(b"aiko_q4_qsa_split_q_gate_norm_rope\0")
                    .ok()
                    .map(|s| *s),
                q4_qsa_store_kv_bf16: lib
                    .get(b"aiko_q4_qsa_store_kv_bf16\0")
                    .ok()
                    .map(|s| *s),
                q4_qsa_attn_bf16: lib.get(b"aiko_q4_qsa_attn_bf16\0").ok().map(|s| *s),
                q4_sigmoid_mul_bf16: lib
                    .get(b"aiko_q4_sigmoid_mul_bf16\0")
                    .ok()
                    .map(|s| *s),
                q4_gdn_forward_seq: lib.get(b"aiko_q4_gdn_forward_seq\0").ok().map(|s| *s),
                q4_gdn_forward_devslot: lib
                    .get(b"aiko_q4_gdn_forward_devslot\0")
                    .ok()
                    .map(|s| *s),
                q4_ple_postops_devslot: lib
                    .get(b"aiko_q4_ple_postops_devslot\0")
                    .ok()
                    .map(|s| *s),
                q4_ple_history_rollback: lib
                    .get(b"aiko_q4_ple_history_rollback\0")
                    .ok()
                    .map(|s| *s),
                q4_split_hc_down_inject_bf16: lib
                    .get(b"aiko_q4_split_hc_down_inject_bf16\0")
                    .ok()
                    .map(|s| *s),
                q4_split_gdn_in_bf16: lib
                    .get(b"aiko_q4_split_gdn_in_bf16\0")
                    .ok()
                    .map(|s| *s),
                q4_split_qsa_qkv_bf16: lib
                    .get(b"aiko_q4_split_qsa_qkv_bf16\0")
                    .ok()
                    .map(|s| *s),
                q4_split_moe_in_bf16: lib
                    .get(b"aiko_q4_split_moe_in_bf16\0")
                    .ok()
                    .map(|s| *s),
                q4_qsa_idx_store_k_bf16: lib
                    .get(b"aiko_q4_qsa_idx_store_k_bf16\0")
                    .ok()
                    .map(|s| *s),
                q4_qsa_idx_select_topk: lib
                    .get(b"aiko_q4_qsa_idx_select_topk\0")
                    .ok()
                    .map(|s| *s),
                q4_qsa_attn_sparse_bf16: lib
                    .get(b"aiko_q4_qsa_attn_sparse_bf16\0")
                    .ok()
                    .map(|s| *s),
                q4_qsa_prep_qkv_strided: lib
                    .get(b"aiko_q4_qsa_prep_qkv_strided\0")
                    .ok()
                    .map(|s| *s),
                q4_qsa_attn_flash_gated_bf16: lib
                    .get(b"aiko_q4_qsa_attn_flash_gated_bf16\0")
                    .ok()
                    .map(|s| *s),
                q4_nvfp4_moe_grouped_bf16: lib
                    .get(b"aiko_q4_nvfp4_moe_grouped_bf16\0")
                    .ok()
                    .map(|s| *s),
                cutlass_nvfp4_group_mm_sm120: lib
                    .get(b"aiko_cutlass_nvfp4_group_mm_sm120\0")
                    .ok()
                    .map(|s| *s),
                q4_moe_nvfp4_meta_and_scatter_quant: lib
                    .get(b"aiko_q4_moe_nvfp4_meta_and_scatter_quant\0")
                    .ok()
                    .map(|s| *s),
                q4_moe_nvfp4_silu_mul_quant: lib
                    .get(b"aiko_q4_moe_nvfp4_silu_mul_quant\0")
                    .ok()
                    .map(|s| *s),
                q4_moe_nvfp4_weighted_reduce_bf16: lib
                    .get(b"aiko_q4_moe_nvfp4_weighted_reduce_bf16\0")
                    .ok()
                    .map(|s| *s),
                q4_moe_prep_fused_bf16: lib
                    .get(b"aiko_q4_moe_prep_fused_bf16\0")
                    .ok()
                    .map(|s| *s),
                q4_add_shared_mhc_inject_bf16: lib
                    .get(b"aiko_q4_add_shared_mhc_inject_bf16\0")
                    .ok()
                    .map(|s| *s),
                q4_gdn_forward_devslot_strided: lib
                    .get(b"aiko_q4_gdn_forward_devslot_strided\0")
                    .ok()
                    .map(|s| *s),
                q4_ple_postops_varlen_devslot: lib
                    .get(b"aiko_q4_ple_postops_varlen_devslot\0")
                    .ok()
                    .map(|s| *s),
                q4_gdn_forward_varlen_strided: lib
                    .get(b"aiko_q4_gdn_forward_varlen_strided\0")
                    .ok()
                    .map(|s| *s),
                q4_mhc_down_inject_silu_c12_bf16: lib
                    .get(b"aiko_q4_mhc_down_inject_silu_c12_bf16\0")
                    .ok()
                    .map(|s| *s),
                q4_mhc_down_inject_silu_mma_bf16: lib
                    .get(b"aiko_q4_mhc_down_inject_silu_mma_bf16\0")
                    .ok()
                    .map(|s| *s),
                q4_mhc_up_pre_gated_c12_bf16: lib
                    .get(b"aiko_q4_mhc_up_pre_gated_c12_bf16\0")
                    .ok()
                    .map(|s| *s),
                q4_gdn_forward_devslot_wy_strided: lib
                    .get(b"aiko_q4_gdn_forward_devslot_wy_strided\0")
                    .ok()
                    .map(|s| *s),
                q4_qsa_attn_flash_gated_wmma_bf16: lib
                    .get(b"aiko_q4_qsa_attn_flash_gated_wmma_bf16\0")
                    .ok()
                    .map(|s| *s),
                q4_mhc_up_pre_gated_mma_bf16: lib
                    .get(b"aiko_q4_mhc_up_pre_gated_mma_bf16\0")
                    .ok()
                    .map(|s| *s),
                q4_mhc_post_inject_rms_norm_bf16: lib
                    .get(b"aiko_q4_mhc_post_inject_rms_norm_bf16\0")
                    .ok()
                    .map(|s| *s),
                q4_add_shared_mhc_inject_rms_norm_bf16: lib
                    .get(b"aiko_q4_add_shared_mhc_inject_rms_norm_bf16\0")
                    .ok()
                    .map(|s| *s),
                dflash2_gqa_attn_split_bf16: lib
                    .get(b"aiko_dflash2_gqa_attn_split_bf16\0")
                    .ok()
                    .map(|s| *s),
                screened_lm_head_topk_f32: lib
                    .get(b"aiko_screened_lm_head_topk_f32\0")
                    .ok()
                    .map(|s| *s),
                screened_lm_head_minp_filter_f32: lib
                    .get(b"aiko_screened_lm_head_minp_filter_f32\0")
                    .ok()
                    .map(|s| *s),
                screened_lm_head_dflash2_verify_f32: lib
                    .get(b"aiko_screened_lm_head_dflash2_verify_f32\0")
                    .ok()
                    .map(|s| *s),
                q4_ple_postops_devslot_snap: lib
                    .get(b"aiko_q4_ple_postops_devslot_snap\0")
                    .ok()
                    .map(|s| *s),
                q4_gdn_forward_devslot_strided_snap: lib
                    .get(b"aiko_q4_gdn_forward_devslot_strided_snap\0")
                    .ok()
                    .map(|s| *s),
                q4_moe_nvfp4_silu_mul_quant_fused: lib
                    .get(b"aiko_q4_moe_nvfp4_silu_mul_quant_fused\0")
                    .ok()
                    .map(|s| *s),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda134_launch_abi_layouts() {
        // Verified against CUDA 13.4 include/cuda.h on Windows x64 MSVC.
        assert_eq!(std::mem::size_of::<CuLaunchAttribute>(), 72);
        assert_eq!(std::mem::align_of::<CuLaunchAttribute>(), 8);
        assert_eq!(std::mem::size_of::<CuLaunchConfig>(), 56);
        assert_eq!(std::mem::align_of::<CuLaunchConfig>(), 8);
    }
}
