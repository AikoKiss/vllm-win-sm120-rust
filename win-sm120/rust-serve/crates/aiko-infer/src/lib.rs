//! 100% pure-Rust + CUDA standalone inference engine for `NemoChonk-Nano-95B-A7B-Preview`.
//!
//! Zero Python, zero LibTorch, zero PyO3. Calls `aiko_kernels.dll` (linking only
//! `cublasLt64_13.dll`) and `nvcuda.dll` directly from Rust.

pub mod abliteration;
pub mod backend;
pub mod capture;
pub mod config;
pub mod dflash2;
pub mod engine;
pub mod kernels_ffi;
pub mod loader;
pub mod model;
pub mod ple;
pub mod prefix_cache;
pub mod qwen4_config;
pub mod qwen4_loader;
pub mod qwen4_model;
pub mod qwen4_vision;
pub mod vision;

pub use config::ModelConfig;
pub use engine::{AikoNativeEngine, EngineTelemetrySnapshot, GenerationChunk};
pub use prefix_cache::PrefixCache;

#[cfg(all(test, feature = "cutile"))]
mod cutile_gpu_tests {
    use crate::kernels_ffi::{AikoKernels, CudaDriver, LaunchExConfig};
    use aiko_cutile::{kernels, TileIrCompiler};
    use std::ffi::c_void;
    use std::path::Path;

    fn vec_to_bytes<T: Copy>(v: &[T]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
    }

    fn bytes_to_vec_f32(b: &[u8]) -> Vec<f32> {
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn gpu0_cutile_ex_pdl_and_stream_waiter_and_kvbm() {
        let drv = CudaDriver::load(0).expect("load CUDA driver on GPU 0");
        let stream = drv.create_stream().expect("create CUDA stream");
        let waiter = drv
            .create_stream_waiter(stream)
            .expect("create StreamWaiter");
        assert!(
            waiter.is_flag_mode(),
            "expected pinned-flag StreamWaiter on SM120 WDDM, got {}",
            waiter.mode_name()
        );
        let arch = format!("sm_{}", drv.sm_arch());
        let compiler = TileIrCompiler::discover().expect("discover CUDA 13.4 tileiras");
        let ver = compiler.default_version;

        // 1. Live GPU 0 test: tile_add_f32 via cuLaunchKernelEx (PDL serialize enabled).
        const N: usize = 4096;
        let a: Vec<f32> = (0..N).map(|i| (i as f32) * 0.25 - 10.0).collect();
        let b: Vec<f32> = (0..N).map(|i| ((i % 37) as f32) * 0.5 + 1.25).collect();
        let d_a = drv.alloc(N * 4).unwrap();
        let d_b = drv.alloc(N * 4).unwrap();
        let d_o = drv.alloc(N * 4).unwrap();
        drv.htod(d_a.ptr, vec_to_bytes(&a), stream).unwrap();
        drv.htod(d_b.ptr, vec_to_bytes(&b), stream).unwrap();
        let add_cubin = compiler
            .compile_module(&kernels::tile_add_f32(&arch), &arch, ver)
            .expect("compile tile_add_f32");
        let add_mod = drv.load_cubin(&add_cubin.cubin).expect("load add cubin");
        let add_fn = add_mod.get_function("tile_add_f32").expect("get add fn");
        let mut pa = d_a.ptr;
        let mut pb = d_b.ptr;
        let mut po = d_o.ptr;
        let mut add_params: [*mut c_void; 3] = [
            (&mut pa as *mut u64).cast(),
            (&mut pb as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
        ];
        unsafe {
            drv.launch_kernel_ex(
                add_fn,
                LaunchExConfig {
                    grid: [(N / 128) as u32, 1, 1],
                    block: [128, 1, 1],
                    shared_mem_bytes: 0,
                    stream,
                    cluster_dim: None,
                    pdl_serialize: true,
                },
                &mut add_params,
            )
            .expect("launch_kernel_ex tile_add_f32");
        }
        let mut out_bytes = vec![0u8; N * 4];
        drv.dtoh(&mut out_bytes, d_o.ptr, stream).unwrap();
        waiter
            .record_and_wait(stream, 20_000)
            .expect("StreamWaiter wait add");
        let got_add = bytes_to_vec_f32(&out_bytes);
        let max_add_err = a
            .iter()
            .zip(&b)
            .zip(&got_add)
            .map(|((&x, &y), &g)| (x + y - g).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_add_err < 1e-5,
            "tile_add_f32 max_abs_err={max_add_err}"
        );

        // 2. Live GPU 0 test: tile_rmsnorm_row_f32 (16 rows x 128).
        const ROWS: usize = 16;
        const ROW: usize = 128;
        let x: Vec<f32> = (0..ROWS * ROW)
            .map(|i| (((i * 17) % 101) as f32 - 50.0) * 0.05)
            .collect();
        let w: Vec<f32> = (0..ROW).map(|i| 0.5 + (i as f32) * 0.01).collect();
        let eps: f32 = 1e-5;
        let d_x = drv.alloc(ROWS * ROW * 4).unwrap();
        let d_w = drv.alloc(ROW * 4).unwrap();
        let d_y = drv.alloc(ROWS * ROW * 4).unwrap();
        drv.htod(d_x.ptr, vec_to_bytes(&x), stream).unwrap();
        drv.htod(d_w.ptr, vec_to_bytes(&w), stream).unwrap();
        let rms_cubin = compiler
            .compile_module(&kernels::tile_rmsnorm_row_f32(&arch), &arch, ver)
            .expect("compile tile_rmsnorm_row_f32");
        let rms_mod = drv.load_cubin(&rms_cubin.cubin).expect("load rms cubin");
        let rms_fn = rms_mod
            .get_function("tile_rmsnorm_row_f32")
            .expect("get rms fn");
        let mut px = d_x.ptr;
        let mut pw = d_w.ptr;
        let mut py = d_y.ptr;
        let mut peps = eps;
        let mut rms_params: [*mut c_void; 4] = [
            (&mut px as *mut u64).cast(),
            (&mut pw as *mut u64).cast(),
            (&mut py as *mut u64).cast(),
            (&mut peps as *mut f32).cast(),
        ];
        unsafe {
            drv.launch_kernel_ex(
                rms_fn,
                LaunchExConfig {
                    grid: [ROWS as u32, 1, 1],
                    block: [128, 1, 1],
                    shared_mem_bytes: 0,
                    stream,
                    cluster_dim: None,
                    pdl_serialize: true,
                },
                &mut rms_params,
            )
            .expect("launch_kernel_ex tile_rmsnorm_row_f32");
        }
        let mut y_bytes = vec![0u8; ROWS * ROW * 4];
        drv.dtoh(&mut y_bytes, d_y.ptr, stream).unwrap();
        waiter
            .record_and_wait(stream, 20_000)
            .expect("StreamWaiter wait rmsnorm");
        let got_rms = bytes_to_vec_f32(&y_bytes);
        let mut max_rms_err = 0.0f32;
        for r in 0..ROWS {
            let row = &x[r * ROW..(r + 1) * ROW];
            let ss: f32 = row.iter().map(|v| v * v).sum();
            let inv = 1.0f32 / (ss / (ROW as f32) + eps).sqrt();
            for c in 0..ROW {
                let want = row[c] * inv * w[c];
                let err = (want - got_rms[r * ROW + c]).abs();
                if err > max_rms_err {
                    max_rms_err = err;
                }
            }
        }
        assert!(
            max_rms_err < 1e-5,
            "tile_rmsnorm_row_f32 max_abs_err={max_rms_err}"
        );

        // 3. Live GPU 0 test: aiko_kvbm_transfer_blocks round-trip bit-exactness.
        let dll = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("target")
            .join("release")
            .join("aiko_kernels.dll");
        if dll.is_file() {
            let k = AikoKernels::load(&dll, 0).expect("load aiko_kernels.dll");
            const NUM_POOL: usize = 32;
            const BLK_BYTES: usize = 4096;
            let ids: [i32; 6] = [27, 3, 19, 0, 14, 31];
            let pool_host: Vec<u8> = (0..NUM_POOL * BLK_BYTES)
                .map(|i| ((i.wrapping_mul(31).wrapping_add(17)) & 0xFF) as u8)
                .collect();
            let d_pool = drv.alloc(NUM_POOL * BLK_BYTES).unwrap();
            let d_pool2 = drv.alloc(NUM_POOL * BLK_BYTES).unwrap();
            let d_stage = drv.alloc(ids.len() * BLK_BYTES).unwrap();
            let d_ids = drv.alloc(ids.len() * 4).unwrap();
            drv.htod(d_pool.ptr, &pool_host, stream).unwrap();
            drv.memset_zero(d_pool2.ptr, NUM_POOL * BLK_BYTES, stream)
                .unwrap();
            drv.htod(d_ids.ptr, vec_to_bytes(&ids), stream).unwrap();
            let rc1 = unsafe {
                (k.kvbm_transfer_blocks)(
                    d_stage.ptr,
                    d_pool.ptr,
                    d_ids.ptr,
                    ids.len() as i32,
                    BLK_BYTES as i64,
                    1,
                    stream,
                )
            };
            k.check("kvbm_to_staging", rc1).unwrap();
            let rc2 = unsafe {
                (k.kvbm_transfer_blocks)(
                    d_stage.ptr,
                    d_pool2.ptr,
                    d_ids.ptr,
                    ids.len() as i32,
                    BLK_BYTES as i64,
                    0,
                    stream,
                )
            };
            k.check("kvbm_to_pool", rc2).unwrap();
            let mut got_pool2 = vec![0u8; NUM_POOL * BLK_BYTES];
            drv.dtoh(&mut got_pool2, d_pool2.ptr, stream).unwrap();
            waiter.record_and_wait(stream, 20_000).unwrap();
            for &pid in &ids {
                let off = (pid as usize) * BLK_BYTES;
                assert_eq!(
                    &got_pool2[off..off + BLK_BYTES],
                    &pool_host[off..off + BLK_BYTES],
                    "KVBM mismatch on block {pid}"
                );
            }
            println!(
                "  [gpu0] PASS: waiter={}, arch={arch}, tile_add err={max_add_err:.2e}, tile_rmsnorm err={max_rms_err:.2e}, kvbm=bit-exact",
                waiter.mode_name()
            );
        } else {
            println!(
                "  [gpu0] PASS: waiter={}, arch={arch}, tile_add err={max_add_err:.2e}, tile_rmsnorm err={max_rms_err:.2e} (dll skipped)",
                waiter.mode_name()
            );
        }
    }
}
