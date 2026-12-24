//! Memory-mapped parallel safetensors loader directly into GPU VRAM.
//!
//! Zero Python, zero PyTorch, zero LibTorch. Packs all 512 routed MXFP4 experts
//! per MoE layer contiguously, quantizes `qscale_weight` linear layers to MXFP8
//! on GPU, and converts BF16 logits/biases/decay params to FP32.

use crate::abliteration::{bf16_bits_to_f32, Ml5Abliterator, Ml5HealPatcher};
use crate::config::{BlockSpec, CheckpointIndex, FfnKind, MixerKind, ModelConfig};
use crate::kernels_ffi::{AikoKernels, CuStream, CudaDriver, GpuBuf};
use memmap2::Mmap;
use safetensors::SafeTensors;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

pub struct MxFp8Linear {
    pub w_fp8: GpuBuf,
    pub w_sf: GpuBuf,
    pub n: usize,
    pub k: usize,
}

pub struct GdpLayerWeights {
    pub wqkv: GpuBuf,
    pub wqkv_c12: Option<GpuBuf>,
    pub wo_gate: GpuBuf,
    pub wo_gate_c12: Option<GpuBuf>,
    pub w_decay_beta: GpuBuf,
    pub w_decay_beta_c12: Option<GpuBuf>,
    pub wo: GpuBuf,
    pub wo_c12: Option<GpuBuf>,
    pub conv_w: GpuBuf, // stacked [qkv_dim, 4] BF16
    pub a_log_f32: GpuBuf,
    pub dt_bias_f32: GpuBuf,
    pub o_norm: GpuBuf,
}

pub struct DsaIndexerWeights {
    pub q_input_norm_w: GpuBuf,
    pub q_input_norm_b: GpuBuf,
    pub wq_b: MxFp8Linear,
    pub wk_weights_proj: GpuBuf, // stacked [128 + 4, 3072] BF16
    pub k_norm_w: GpuBuf,
    pub k_norm_b: GpuBuf,
}

pub struct DsaLayerWeights {
    pub wqkv: MxFp8Linear,
    pub nq: usize,
    pub nk: usize,
    pub nv: usize,
    pub wo: MxFp8Linear,
    pub indexer: DsaIndexerWeights,
}

pub struct DenseFfnWeights {
    pub w1: MxFp8Linear,
    pub w2: MxFp8Linear,
}

pub struct MoeFfnWeights {
    pub shortcut_read_logit_f32: GpuBuf,
    pub shortcut_pre_norm: GpuBuf,
    pub gate_bf16: GpuBuf,
    pub gate_c12: Option<GpuBuf>,
    pub router_biases_f32: GpuBuf,
    pub down_proj: GpuBuf,
    pub down_proj_c12: Option<GpuBuf>,
    pub routed_norm: GpuBuf,
    pub up_proj: GpuBuf,
    pub up_proj_c12: Option<GpuBuf>,
    pub experts_w1_fp4: GpuBuf,
    pub experts_w1_sf: GpuBuf,
    pub experts_w2_fp4: GpuBuf,
    pub experts_w2_sf: GpuBuf,
    pub experts_sf_swizzled: bool,
    pub shared_w1: MxFp8Linear,
    pub shared_w2: MxFp8Linear,
}

pub struct WideConnWeights {
    pub read_logit_f32: GpuBuf,
    pub write_logit_f32: GpuBuf,
    pub retention_logit_f32: GpuBuf,
    pub read_logit_host: Vec<f32>,
    pub write_logit_host: Vec<f32>,
    pub retention_logit_host: Vec<f32>,
}

pub struct BlockWeights {
    pub spec: BlockSpec,
    pub attn_norm: Option<GpuBuf>,
    pub attn_conn: Option<WideConnWeights>,
    pub gdp: Option<GdpLayerWeights>,
    pub dsa: Option<DsaLayerWeights>,
    pub ffn_norm: Option<GpuBuf>,
    pub ffn_conn: Option<WideConnWeights>,
    pub dense: Option<DenseFfnWeights>,
    pub moe: Option<MoeFfnWeights>,
}

pub struct MtpWeights {
    pub norm_e: GpuBuf,
    pub norm_h: GpuBuf,
    pub norm: GpuBuf,
    pub eagle_linear: MxFp8Linear,
    pub attn_norm: GpuBuf,
    pub dsa: DsaLayerWeights,
    pub ffn_norm: GpuBuf,
    pub shortcut_pre_norm: GpuBuf,
    pub gate_bf16: GpuBuf,
    pub gate_c12: Option<GpuBuf>,
    pub router_biases_f32: GpuBuf,
    pub down_proj: GpuBuf,
    pub down_proj_c12: Option<GpuBuf>,
    pub routed_norm: GpuBuf,
    pub up_proj: GpuBuf,
    pub up_proj_c12: Option<GpuBuf>,
    pub experts_w1_fp4: GpuBuf,
    pub experts_w1_sf: GpuBuf,
    pub experts_w2_fp4: GpuBuf,
    pub experts_w2_sf: GpuBuf,
    pub experts_sf_swizzled: bool,
    pub shared_w1: MxFp8Linear,
    pub shared_w2: MxFp8Linear,
}

pub struct ScreenedLmHeadWeights {
    pub w_q8: GpuBuf,
    pub w_scale_g32: GpuBuf,
    pub w_res_norm_g32: GpuBuf,
    pub w_q8_norm_g32: GpuBuf,
    pub w_q6_lo: GpuBuf,
    pub w_q6_hi: GpuBuf,
    pub w_scale_g64: GpuBuf,
    pub w_res_norm_int6: GpuBuf,
    pub w_had1bit: GpuBuf,
    pub w_had1bit_alpha: GpuBuf,
}

pub struct LoadedWeights {
    pub cfg: ModelConfig,
    pub tok_embeddings: GpuBuf,
    pub output_weight: Option<GpuBuf>,
    pub output_c12: Option<GpuBuf>,
    pub screened_lm_head: Option<ScreenedLmHeadWeights>,
    pub final_norm: GpuBuf,
    pub readout_logit_f32: GpuBuf,
    pub readout_logit_host: Vec<f32>,
    pub blocks: Vec<BlockWeights>,
    pub mtp: Option<MtpWeights>,
    pub total_vram_bytes: u64,
}

impl LoadedWeights {
    pub fn routed_moe_vram_bytes(&self) -> u64 {
        let mut s = 0u64;
        for b in &self.blocks {
            if let Some(ref m) = b.moe {
                s += (m.experts_w1_fp4.bytes
                    + m.experts_w1_sf.bytes
                    + m.experts_w2_fp4.bytes
                    + m.experts_w2_sf.bytes) as u64;
            }
        }
        if let Some(ref mtp) = self.mtp {
            s += (mtp.experts_w1_fp4.bytes
                + mtp.experts_w1_sf.bytes
                + mtp.experts_w2_fp4.bytes
                + mtp.experts_w2_sf.bytes) as u64;
        }
        s
    }

    pub fn fast_path_aux_vram_bytes(&self) -> u64 {
        let mut s = self.output_c12.as_ref().map_or(0u64, |b| b.bytes as u64);
        if let Some(ref scr) = self.screened_lm_head {
            s += (scr.w_q8.bytes
                + scr.w_scale_g32.bytes
                + scr.w_res_norm_g32.bytes
                + scr.w_q8_norm_g32.bytes
                + scr.w_q6_lo.bytes
                + scr.w_q6_hi.bytes
                + scr.w_scale_g64.bytes
                + scr.w_res_norm_int6.bytes
                + scr.w_had1bit.bytes
                + scr.w_had1bit_alpha.bytes) as u64;
        }
        for b in &self.blocks {
            if let Some(ref m) = b.moe {
                s += m.up_proj_c12.as_ref().map_or(0u64, |x| x.bytes as u64);
            }
        }
        if let Some(ref mtp) = self.mtp {
            s += mtp.gate_c12.as_ref().map_or(0u64, |x| x.bytes as u64)
                + mtp.down_proj_c12.as_ref().map_or(0u64, |x| x.bytes as u64)
                + mtp.up_proj_c12.as_ref().map_or(0u64, |x| x.bytes as u64);
        }
        s
    }
}

struct TensorLoc {
    shard: String,
    start: usize,
    end: usize,
    shape: Vec<usize>,
}

struct ShardCache {
    maps: HashMap<String, Mmap>,
    locs: HashMap<String, TensorLoc>,
}

impl ShardCache {
    fn open_all(model_dir: &Path, idx: &CheckpointIndex) -> Result<Self, String> {
        let mut names: Vec<String> = idx.weight_map.values().cloned().collect();
        names.sort();
        names.dedup();
        let mut maps = HashMap::new();
        let mut locs = HashMap::with_capacity(idx.weight_map.len());
        for name in names {
            let path = model_dir.join(&name);
            let f = File::open(&path).map_err(|e| format!("open {name}: {e}"))?;
            // SAFETY: Read-only safetensors shards never modified during inference.
            let mmap = unsafe { Mmap::map(&f).map_err(|e| format!("mmap {name}: {e}"))? };
            // Parse safetensors header ONCE per shard (instead of 60,861 times!).
            let base_ptr = mmap.as_ptr() as usize;
            let st = SafeTensors::deserialize(&mmap[..])
                .map_err(|e| format!("safetensors deserialize {name}: {e}"))?;
            for (tname, view) in st.tensors() {
                let ptr = view.data().as_ptr() as usize;
                let start = ptr - base_ptr;
                let end = start + view.data().len();
                locs.insert(
                    tname,
                    TensorLoc {
                        shard: name.clone(),
                        start,
                        end,
                        shape: view.shape().to_vec(),
                    },
                );
            }
            maps.insert(name, mmap);
        }
        Ok(Self { maps, locs })
    }

    fn tensor_bytes<'a>(
        &'a self,
        _idx: &CheckpointIndex,
        key: &str,
    ) -> Result<(&'a [u8], Vec<usize>), String> {
        let loc = self
            .locs
            .get(key)
            .ok_or_else(|| format!("missing tensor in shard headers: {key}"))?;
        let mmap = self
            .maps
            .get(&loc.shard)
            .ok_or_else(|| format!("missing shard mmap: {}", loc.shard))?;
        Ok((&mmap[loc.start..loc.end], loc.shape.clone()))
    }
}

fn upload_raw(
    drv: &CudaDriver,
    stream: CuStream,
    cache: &ShardCache,
    idx: &CheckpointIndex,
    key: &str,
    total_vram: &mut u64,
) -> Result<GpuBuf, String> {
    let (data, _shape) = cache.tensor_bytes(idx, key)?;
    let buf = drv.alloc(data.len())?;
    drv.htod(buf.ptr, data, stream)?;
    *total_vram += buf.bytes as u64;
    Ok(buf)
}

fn upload_bf16_as_f32(
    drv: &CudaDriver,
    k: &AikoKernels,
    stream: CuStream,
    cache: &ShardCache,
    idx: &CheckpointIndex,
    key: &str,
    total_vram: &mut u64,
) -> Result<GpuBuf, String> {
    let (data, _shape) = cache.tensor_bytes(idx, key)?;
    let n = (data.len() / 2) as i64;
    let tmp = drv.alloc(data.len())?;
    drv.htod(tmp.ptr, data, stream)?;
    let out = drv.alloc((n as usize) * 4)?;
    k.check("bf16_to_f32", unsafe {
        (k.bf16_to_f32)(out.ptr, tmp.ptr, n, stream)
    })?;
    drv.sync_stream(stream)?;
    *total_vram += out.bytes as u64;
    Ok(out)
}

struct LoadPatchers<'a> {
    ablit: Option<&'a Ml5Abliterator>,
    heal: Option<&'a Ml5HealPatcher>,
}

fn read_bf16_host_f32(cache: &ShardCache, idx: &CheckpointIndex, key: &str) -> Result<Vec<f32>, String> {
    let (data, _) = cache.tensor_bytes(idx, key)?;
    Ok(data
        .chunks_exact(2)
        .map(|c| bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect())
}

fn maybe_patch_raw_bytes(
    data: &[u8],
    shape: &[usize],
    ckpt_key: &str,
    patch: &LoadPatchers<'_>,
    logical_blk: usize,
    role: &str,
) -> Option<Vec<u8>> {
    if shape.len() != 2 || (patch.ablit.is_none() && patch.heal.is_none()) {
        return None;
    }
    let (rows, cols) = (shape[0], shape[1]);
    let mut owned: Option<Vec<u8>> = None;
    if let Some(ab) = patch.ablit {
        if let Some((nw, _)) = ab.maybe_apply(logical_blk, role, data, None, rows, cols) {
            owned = Some(nw);
        }
    }
    if let Some(hl) = patch.heal {
        let cur = owned.as_deref().unwrap_or(data);
        let canon = format!("model.layers.{logical_blk}.{role}");
        if let Some((nw, _)) =
            hl.maybe_apply_with_ckpt_key(Some(ckpt_key), &canon, cur, None, rows, cols)
        {
            owned = Some(nw);
        }
    }
    owned
}

#[allow(clippy::too_many_arguments)]
fn upload_raw_patched(
    drv: &CudaDriver,
    stream: CuStream,
    cache: &ShardCache,
    idx: &CheckpointIndex,
    key: &str,
    patch: &LoadPatchers<'_>,
    logical_blk: usize,
    role: &str,
    total_vram: &mut u64,
) -> Result<GpuBuf, String> {
    let (data, shape) = cache.tensor_bytes(idx, key)?;
    let owned = maybe_patch_raw_bytes(data, &shape, key, patch, logical_blk, role);
    let slice = owned.as_deref().unwrap_or(data);
    let buf = drv.alloc(slice.len())?;
    drv.htod(buf.ptr, slice, stream)?;
    *total_vram += buf.bytes as u64;
    Ok(buf)
}

#[allow(clippy::too_many_arguments)]
fn load_mxfp8_linear_patched(
    drv: &CudaDriver,
    k: &AikoKernels,
    stream: CuStream,
    cache: &ShardCache,
    idx: &CheckpointIndex,
    prefix: &str,
    patch: &LoadPatchers<'_>,
    logical_blk: usize,
    role: &str,
    total_vram: &mut u64,
) -> Result<MxFp8Linear, String> {
    let w_key = format!("{prefix}.weight");
    let s_key = format!("{prefix}.qscale_weight");
    let (w_bytes, w_shape) = cache.tensor_bytes(idx, &w_key)?;
    let (s_bytes, _s_shape) = cache.tensor_bytes(idx, &s_key)?;
    let n = w_shape[0];
    let kk = w_shape[1];
    let mut w_owned: Option<Vec<u8>> = None;
    let mut s_owned: Option<Vec<u8>> = None;
    if patch.ablit.is_some() || patch.heal.is_some() {
        if let Some(ab) = patch.ablit {
            if let Some((nw, ns)) = ab.maybe_apply(logical_blk, role, w_bytes, Some(s_bytes), n, kk)
            {
                w_owned = Some(nw);
                s_owned = ns;
            }
        }
        if let Some(hl) = patch.heal {
            let cw = w_owned.as_deref().unwrap_or(w_bytes);
            let cs = s_owned.as_deref().unwrap_or(s_bytes);
            let canon = format!("model.layers.{logical_blk}.{role}");
            if let Some((nw, ns)) =
                hl.maybe_apply_with_ckpt_key(Some(&w_key), &canon, cw, Some(cs), n, kk)
            {
                w_owned = Some(nw);
                s_owned = ns;
            }
        }
    }
    let w_use = w_owned.as_deref().unwrap_or(w_bytes);
    let s_use = s_owned.as_deref().unwrap_or(s_bytes);
    let num_k_tiles = (kk / 32).div_ceil(4);
    let n_pad = n.div_ceil(128) * 128;
    let k_sf_pad = num_k_tiles * 4;

    let tmp_w = drv.alloc(w_use.len())?;
    let tmp_s = drv.alloc(s_use.len())?;
    drv.htod(tmp_w.ptr, w_use, stream)?;
    drv.htod(tmp_s.ptr, s_use, stream)?;

    let w_fp8 = drv.alloc(n * kk)?;
    let w_sf = drv.alloc(n_pad * k_sf_pad)?;
    drv.memset_zero(w_sf.ptr, w_sf.bytes, stream)?;

    k.check("quantize_weight_with_qscale_mxfp8", unsafe {
        (k.quantize_weight_with_qscale_mxfp8)(
            w_fp8.ptr, w_sf.ptr, tmp_w.ptr, tmp_s.ptr, n as i32, kk as i32, stream,
        )
    })?;
    drv.sync_stream(stream)?;
    *total_vram += (w_fp8.bytes + w_sf.bytes) as u64;
    Ok(MxFp8Linear {
        w_fp8,
        w_sf,
        n,
        k: kk,
    })
}

fn load_mxfp8_linear(
    drv: &CudaDriver,
    k: &AikoKernels,
    stream: CuStream,
    cache: &ShardCache,
    idx: &CheckpointIndex,
    prefix: &str,
    total_vram: &mut u64,
) -> Result<MxFp8Linear, String> {
    let w_key = format!("{prefix}.weight");
    let s_key = format!("{prefix}.qscale_weight");
    let (w_bytes, w_shape) = cache.tensor_bytes(idx, &w_key)?;
    let (s_bytes, _s_shape) = cache.tensor_bytes(idx, &s_key)?;
    let n = w_shape[0];
    let kk = w_shape[1];
    let num_k_tiles = (kk / 32).div_ceil(4);
    let n_pad = n.div_ceil(128) * 128;
    let k_sf_pad = num_k_tiles * 4;

    let tmp_w = drv.alloc(w_bytes.len())?;
    let tmp_s = drv.alloc(s_bytes.len())?;
    drv.htod(tmp_w.ptr, w_bytes, stream)?;
    drv.htod(tmp_s.ptr, s_bytes, stream)?;

    let w_fp8 = drv.alloc(n * kk)?;
    let w_sf = drv.alloc(n_pad * k_sf_pad)?;
    drv.memset_zero(w_sf.ptr, w_sf.bytes, stream)?;

    k.check("quantize_weight_with_qscale_mxfp8", unsafe {
        (k.quantize_weight_with_qscale_mxfp8)(
            w_fp8.ptr, w_sf.ptr, tmp_w.ptr, tmp_s.ptr, n as i32, kk as i32, stream,
        )
    })?;
    drv.sync_stream(stream)?;
    *total_vram += (w_fp8.bytes + w_sf.bytes) as u64;
    Ok(MxFp8Linear {
        w_fp8,
        w_sf,
        n,
        k: kk,
    })
}

fn try_encode_bf16_c12(
    drv: &CudaDriver,
    k: &AikoKernels,
    stream: CuStream,
    w: &GpuBuf,
    n: usize,
    kk: usize,
    total_vram: &mut u64,
) -> Result<Option<GpuBuf>, String> {
    if !(n * kk).is_multiple_of(256) {
        return Ok(None);
    }
    let blocks = (n * kk) / 256;
    let c12 = drv.alloc(blocks * 400)?;
    let fail = drv.alloc(4)?;
    drv.memset_zero(fail.ptr, 4, stream)?;
    let rc = unsafe { (k.bf16_c12_encode)(c12.ptr, fail.ptr, w.ptr, n as i32, kk as i32, stream) };
    if rc != 0 {
        return Ok(None);
    }
    let mut flag = [0u8; 4];
    drv.dtoh(&mut flag, fail.ptr, stream)?;
    drv.sync_stream(stream)?;
    if i32::from_le_bytes(flag) == 0 {
        *total_vram += c12.bytes as u64;
        Ok(Some(c12))
    } else {
        Ok(None)
    }
}

fn load_wide_conn(
    drv: &CudaDriver,
    k: &AikoKernels,
    stream: CuStream,
    cache: &ShardCache,
    idx: &CheckpointIndex,
    prefix: &str,
    total_vram: &mut u64,
) -> Result<WideConnWeights, String> {
    let r_key = format!("{prefix}.reader.read_logit");
    let w_key = format!("{prefix}.writer.write_logit");
    let ret_key = format!("{prefix}.writer.discount.retention_logit");
    Ok(WideConnWeights {
        read_logit_host: read_bf16_host_f32(cache, idx, &r_key)?,
        write_logit_host: read_bf16_host_f32(cache, idx, &w_key)?,
        retention_logit_host: read_bf16_host_f32(cache, idx, &ret_key)?,
        read_logit_f32: upload_bf16_as_f32(drv, k, stream, cache, idx, &r_key, total_vram)?,
        write_logit_f32: upload_bf16_as_f32(drv, k, stream, cache, idx, &w_key, total_vram)?,
        retention_logit_f32: upload_bf16_as_f32(drv, k, stream, cache, idx, &ret_key, total_vram)?,
    })
}

fn concat_mxfp8_qkv(
    drv: &CudaDriver,
    stream: CuStream,
    wq: MxFp8Linear,
    wk: MxFp8Linear,
    wv: MxFp8Linear,
) -> Result<(MxFp8Linear, usize, usize, usize), String> {
    if !wq.n.is_multiple_of(128)
        || !wk.n.is_multiple_of(128)
        || !wv.n.is_multiple_of(128)
        || wq.k != wk.k
        || wq.k != wv.k
    {
        return Err(format!(
            "cannot fuse DSA wqkv: shapes ({},{}) ({},{}) ({},{})",
            wq.n, wq.k, wk.n, wk.k, wv.n, wv.k
        ));
    }
    let nq = wq.n;
    let nk = wk.n;
    let nv = wv.n;
    let kk = wq.k;
    let w_fp8 = drv.alloc(wq.w_fp8.bytes + wk.w_fp8.bytes + wv.w_fp8.bytes)?;
    drv.dtod(w_fp8.ptr, wq.w_fp8.ptr, wq.w_fp8.bytes, stream)?;
    drv.dtod(
        w_fp8.ptr + wq.w_fp8.bytes as u64,
        wk.w_fp8.ptr,
        wk.w_fp8.bytes,
        stream,
    )?;
    drv.dtod(
        w_fp8.ptr + (wq.w_fp8.bytes + wk.w_fp8.bytes) as u64,
        wv.w_fp8.ptr,
        wv.w_fp8.bytes,
        stream,
    )?;
    let w_sf = drv.alloc(wq.w_sf.bytes + wk.w_sf.bytes + wv.w_sf.bytes)?;
    drv.dtod(w_sf.ptr, wq.w_sf.ptr, wq.w_sf.bytes, stream)?;
    drv.dtod(
        w_sf.ptr + wq.w_sf.bytes as u64,
        wk.w_sf.ptr,
        wk.w_sf.bytes,
        stream,
    )?;
    drv.dtod(
        w_sf.ptr + (wq.w_sf.bytes + wk.w_sf.bytes) as u64,
        wv.w_sf.ptr,
        wv.w_sf.bytes,
        stream,
    )?;
    drv.sync_stream(stream)?;
    drop(wq);
    drop(wk);
    drop(wv);
    Ok((
        MxFp8Linear {
            w_fp8,
            w_sf,
            n: nq + nk + nv,
            k: kk,
        },
        nq,
        nk,
        nv,
    ))
}

#[allow(clippy::too_many_arguments)]
fn load_dsa_layer(
    drv: &CudaDriver,
    k: &AikoKernels,
    stream: CuStream,
    cache: &ShardCache,
    idx: &CheckpointIndex,
    lp: &str,
    patch: &LoadPatchers<'_>,
    logical_blk: usize,
    total_vram: &mut u64,
) -> Result<DsaLayerWeights, String> {
    let (b_iwk, _) = cache.tensor_bytes(idx, &format!("{lp}.attention.indexer.wk.weight"))?;
    let (b_iwp, _) =
        cache.tensor_bytes(idx, &format!("{lp}.attention.indexer.weights_proj.weight"))?;
    let wk_weights_proj = drv.alloc(b_iwk.len() + b_iwp.len())?;
    drv.htod(wk_weights_proj.ptr, b_iwk, stream)?;
    drv.htod(wk_weights_proj.ptr + b_iwk.len() as u64, b_iwp, stream)?;
    *total_vram += wk_weights_proj.bytes as u64;
    let indexer = DsaIndexerWeights {
        q_input_norm_w: upload_raw(
            drv,
            stream,
            cache,
            idx,
            &format!("{lp}.attention.indexer.q_input_norm.weight"),
            total_vram,
        )?,
        q_input_norm_b: upload_raw(
            drv,
            stream,
            cache,
            idx,
            &format!("{lp}.attention.indexer.q_input_norm.bias"),
            total_vram,
        )?,
        wq_b: load_mxfp8_linear(
            drv,
            k,
            stream,
            cache,
            idx,
            &format!("{lp}.attention.indexer.wq_b"),
            total_vram,
        )?,
        wk_weights_proj,
        k_norm_w: upload_raw(
            drv,
            stream,
            cache,
            idx,
            &format!("{lp}.attention.indexer.k_norm.weight"),
            total_vram,
        )?,
        k_norm_b: upload_raw(
            drv,
            stream,
            cache,
            idx,
            &format!("{lp}.attention.indexer.k_norm.bias"),
            total_vram,
        )?,
    };
    let wq = load_mxfp8_linear_patched(
        drv,
        k,
        stream,
        cache,
        idx,
        &format!("{lp}.attention.wq"),
        patch,
        logical_blk,
        "self_attn.wq",
        total_vram,
    )?;
    let wk = load_mxfp8_linear_patched(
        drv,
        k,
        stream,
        cache,
        idx,
        &format!("{lp}.attention.wk"),
        patch,
        logical_blk,
        "self_attn.wk",
        total_vram,
    )?;
    let wv = load_mxfp8_linear_patched(
        drv,
        k,
        stream,
        cache,
        idx,
        &format!("{lp}.attention.wv"),
        patch,
        logical_blk,
        "self_attn.wv",
        total_vram,
    )?;
    let (wqkv, nq, nk, nv) = concat_mxfp8_qkv(drv, stream, wq, wk, wv)?;
    Ok(DsaLayerWeights {
        wqkv,
        nq,
        nk,
        nv,
        wo: load_mxfp8_linear_patched(
            drv,
            k,
            stream,
            cache,
            idx,
            &format!("{lp}.attention.wo"),
            patch,
            logical_blk,
            "self_attn.o_proj",
            total_vram,
        )?,
        indexer,
    })
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn load_moe_experts(
    drv: &CudaDriver,
    k: &AikoKernels,
    stream: CuStream,
    cache: &ShardCache,
    idx: &CheckpointIndex,
    lp: &str,
    cfg: &ModelConfig,
    patch: &LoadPatchers<'_>,
    logical_blk: usize,
    total_vram: &mut u64,
) -> Result<
    (
        GpuBuf,
        Option<GpuBuf>,
        GpuBuf,
        GpuBuf,
        Option<GpuBuf>,
        GpuBuf,
        GpuBuf,
        Option<GpuBuf>,
        GpuBuf,
        GpuBuf,
        GpuBuf,
        GpuBuf,
        MxFp8Linear,
        MxFp8Linear,
    ),
    String,
> {
    let e_cnt = cfg.moe.num_experts;
    let e_h = cfg.moe.expert_hidden_dim;
    let e_l = cfg.moe.expert_latent_dim;
    let w1_eb = e_h * (e_l / 2);
    let w1_sfb = e_h * (e_l / 32);
    let w2_eb = e_l * (e_h / 2);
    let w2_sfb = e_l * (e_h / 32);
    let ew1 = drv.alloc(e_cnt * w1_eb)?;
    let ew1_sf_raw = drv.alloc(e_cnt * w1_sfb)?;
    let ew2 = drv.alloc(e_cnt * w2_eb)?;
    let ew2_sf_raw = drv.alloc(e_cnt * w2_sfb)?;
    for e in 0..e_cnt {
        let (b1, _) = cache.tensor_bytes(idx, &format!("{lp}.experts.{e}.w1.weight"))?;
        let (s1, _) = cache.tensor_bytes(idx, &format!("{lp}.experts.{e}.w1.weight_scale"))?;
        let (b2, _) = cache.tensor_bytes(idx, &format!("{lp}.experts.{e}.w2.weight"))?;
        let (s2, _) = cache.tensor_bytes(idx, &format!("{lp}.experts.{e}.w2.weight_scale"))?;
        drv.htod(ew1.ptr + (e * w1_eb) as u64, b1, stream)?;
        drv.htod(ew1_sf_raw.ptr + (e * w1_sfb) as u64, s1, stream)?;
        drv.htod(ew2.ptr + (e * w2_eb) as u64, b2, stream)?;
        drv.htod(ew2_sf_raw.ptr + (e * w2_sfb) as u64, s2, stream)?;
    }
    drv.sync_stream(stream)?;
    let k_blk1 = e_l / 32;
    let k_pad1 = k_blk1.div_ceil(4) * 4;
    let n_pad1 = e_h.div_ceil(128) * 128;
    let ew1_sf = drv.alloc(e_cnt * n_pad1 * k_pad1)?;
    k.check("mxfp4_swizzle_w1", unsafe {
        (k.mxfp4_swizzle_scales)(
            ew1_sf.ptr,
            ew1_sf_raw.ptr,
            e_cnt as i32,
            e_h as i32,
            k_blk1 as i32,
            stream,
        )
    })?;
    let n_blk2 = e_h / 32;
    let n_pad2 = n_blk2.div_ceil(4) * 4;
    let k_pad2 = e_l.div_ceil(128) * 128;
    let ew2_sf = drv.alloc(e_cnt * k_pad2 * n_pad2)?;
    k.check("mxfp4_swizzle_w2", unsafe {
        (k.mxfp4_swizzle_scales)(
            ew2_sf.ptr,
            ew2_sf_raw.ptr,
            e_cnt as i32,
            e_l as i32,
            n_blk2 as i32,
            stream,
        )
    })?;
    drv.sync_stream(stream)?;
    drop(ew1_sf_raw);
    drop(ew2_sf_raw);
    *total_vram += (ew1.bytes + ew1_sf.bytes + ew2.bytes + ew2_sf.bytes) as u64;

    let gate_bf16 = upload_raw(
        drv,
        stream,
        cache,
        idx,
        &format!("{lp}.gate.weight"),
        total_vram,
    )?;
    let gate_c12 = try_encode_bf16_c12(drv, k, stream, &gate_bf16, e_cnt, cfg.dim, total_vram)?;
    let router_biases_f32 = upload_raw(
        drv,
        stream,
        cache,
        idx,
        &format!("{lp}.router_biases"),
        total_vram,
    )?;
    let down_proj = upload_raw_patched(
        drv,
        stream,
        cache,
        idx,
        &format!("{lp}.routed_expert_down_proj.weight"),
        patch,
        logical_blk,
        "mlp.routed_expert_down_proj",
        total_vram,
    )?;
    let down_proj_c12 = try_encode_bf16_c12(drv, k, stream, &down_proj, e_l, cfg.dim, total_vram)?;
    let routed_norm = upload_raw(
        drv,
        stream,
        cache,
        idx,
        &format!("{lp}.routed_expert_norm.weight"),
        total_vram,
    )?;
    let up_proj = upload_raw_patched(
        drv,
        stream,
        cache,
        idx,
        &format!("{lp}.routed_expert_up_proj.weight"),
        patch,
        logical_blk,
        "mlp.routed_expert_up_proj",
        total_vram,
    )?;
    let up_proj_c12 = try_encode_bf16_c12(drv, k, stream, &up_proj, cfg.dim, e_l, total_vram)?;
    let shared_w1 = load_mxfp8_linear_patched(
        drv,
        k,
        stream,
        cache,
        idx,
        &format!("{lp}.shared_experts.w1"),
        patch,
        logical_blk,
        "mlp.shared_experts.w1",
        total_vram,
    )?;
    let shared_w2 = load_mxfp8_linear_patched(
        drv,
        k,
        stream,
        cache,
        idx,
        &format!("{lp}.shared_experts.w2"),
        patch,
        logical_blk,
        "mlp.shared_experts.w2",
        total_vram,
    )?;
    Ok((
        gate_bf16,
        gate_c12,
        router_biases_f32,
        down_proj,
        down_proj_c12,
        routed_norm,
        up_proj,
        up_proj_c12,
        ew1,
        ew1_sf,
        ew2,
        ew2_sf,
        shared_w1,
        shared_w2,
    ))
}

pub fn load_model_weights(
    model_dir: &Path,
    drv: Arc<CudaDriver>,
    k: Arc<AikoKernels>,
    stream: CuStream,
) -> Result<(LoadedWeights, Vec<BlockSpec>), String> {
    let (cfg, idx, specs) = ModelConfig::from_model_dir(model_dir)?;
    let shards = ShardCache::open_all(model_dir, &idx)?;
    let abliterator = Ml5Abliterator::from_env()?;
    let heal_patcher = Ml5HealPatcher::from_env()?;
    let patch = LoadPatchers {
        ablit: abliterator.as_ref(),
        heal: heal_patcher.as_ref(),
    };
    let mut total_vram = 0u64;

    eprintln!(
        "[aiko-infer] Loading NemoChonk ({} blocks, {} experts/MoE) directly from safetensors -> GPU...",
        specs.len(),
        cfg.moe.num_experts
    );

    let tok_embeddings = upload_raw(
        &drv,
        stream,
        &shards,
        &idx,
        "tok_embeddings.weight",
        &mut total_vram,
    )?;
    let output_raw = upload_raw(
        &drv,
        stream,
        &shards,
        &idx,
        "output.weight",
        &mut total_vram,
    )?;
    let v = cfg.vocab_size;
    let dim = cfg.dim;
    let (output_weight, output_c12, screened_lm_head) = if dim % 1024 == 0 {
        let w_q8 = drv.alloc(v * dim)?;
        let w_scale_g32 = drv.alloc(v * (dim / 32) * 2)?;
        let w_res_norm_g32 = drv.alloc(v * 4)?;
        let w_q8_norm_g32 = drv.alloc(v * 4)?;
        k.check("lm_head_prepare_screen_g32", unsafe {
            (k.lm_head_prepare_screen_g32)(
                output_raw.ptr,
                w_q8.ptr,
                w_scale_g32.ptr,
                w_res_norm_g32.ptr,
                w_q8_norm_g32.ptr,
                v as i32,
                dim as i32,
                stream,
            )
        })?;
        let w_q6_lo = drv.alloc(v * (dim / 2))?;
        let w_q6_hi = drv.alloc(v * (dim / 4))?;
        let w_scale_g64 = drv.alloc(v * (dim / 64) * 2)?;
        let w_res_norm_int6 = drv.alloc(v * 4)?;
        k.check("lm_head_prepare_screen_int6", unsafe {
            (k.lm_head_prepare_screen_int6)(
                output_raw.ptr,
                w_q6_lo.ptr,
                w_q6_hi.ptr,
                w_scale_g64.ptr,
                w_res_norm_int6.ptr,
                v as i32,
                dim as i32,
                stream,
            )
        })?;
        let w_had1bit = drv.alloc(v * (dim / 32) * 4)?;
        let w_had1bit_alpha = drv.alloc(v * 2)?;
        k.check("lm_head_prepare_had1bit", unsafe {
            (k.lm_head_prepare_had1bit)(
                output_raw.ptr,
                w_had1bit.ptr,
                w_had1bit_alpha.ptr,
                v as i32,
                dim as i32,
                stream,
            )
        })?;
        drv.sync_stream(stream)?;
        let scr_bytes = (w_q8.bytes
            + w_scale_g32.bytes
            + w_res_norm_g32.bytes
            + w_q8_norm_g32.bytes
            + w_q6_lo.bytes
            + w_q6_hi.bytes
            + w_scale_g64.bytes
            + w_res_norm_int6.bytes
            + w_had1bit.bytes
            + w_had1bit_alpha.bytes) as u64;
        total_vram += scr_bytes;
        eprintln!(
            "[aiko-infer]   prepared 100% lossless screened BF16 LM head (INT8-g32 + INT6-g64 + Had1Bit: +{:.2} GiB VRAM)",
            scr_bytes as f64 / (1024.0_f64).powi(3)
        );
        (
            Some(output_raw),
            None,
            Some(ScreenedLmHeadWeights {
                w_q8,
                w_scale_g32,
                w_res_norm_g32,
                w_q8_norm_g32,
                w_q6_lo,
                w_q6_hi,
                w_scale_g64,
                w_res_norm_int6,
                w_had1bit,
                w_had1bit_alpha,
            }),
        )
    } else {
        let output_c12 =
            try_encode_bf16_c12(&drv, &k, stream, &output_raw, v, dim, &mut total_vram)?;
        let output_weight = if output_c12.is_some() {
            total_vram -= output_raw.bytes as u64;
            drop(output_raw);
            eprintln!(
                "[aiko-infer]   output.weight losslessly compressed with bf16_c12 (freeing raw BF16)"
            );
            None
        } else {
            Some(output_raw)
        };
        (output_weight, output_c12, None)
    };
    let final_norm = upload_raw(&drv, stream, &shards, &idx, "norm.weight", &mut total_vram)?;
    let readout_logit_host =
        read_bf16_host_f32(&shards, &idx, "wide_residual_readout.read_logit")?;
    let readout_logit_f32 = upload_bf16_as_f32(
        &drv,
        &k,
        stream,
        &shards,
        &idx,
        "wide_residual_readout.read_logit",
        &mut total_vram,
    )?;

    let e_cnt = cfg.moe.num_experts;
    let e_h = cfg.moe.expert_hidden_dim;
    let e_l = cfg.moe.expert_latent_dim;
    let w1_eb = e_h * (e_l / 2);
    let w1_sfb = e_h * (e_l / 32);
    let w2_eb = e_l * (e_h / 2);
    let w2_sfb = e_l * (e_h / 32);

    let mut blocks = Vec::with_capacity(specs.len());
    for (bi, spec) in specs.iter().enumerate() {
        let lp = format!("layers.{}", spec.ckpt_id);
        let (attn_norm, attn_conn, gdp, dsa) = match spec.mixer {
            MixerKind::None => (None, None, None, None),
            MixerKind::Gdp => {
                let an = upload_raw(
                    &drv,
                    stream,
                    &shards,
                    &idx,
                    &format!("{lp}.attention_norm.weight"),
                    &mut total_vram,
                )?;
                let ac = load_wide_conn(
                    &drv,
                    &k,
                    stream,
                    &shards,
                    &idx,
                    &format!("{lp}.attention_connection"),
                    &mut total_vram,
                )?;
                let (qc, _) =
                    shards.tensor_bytes(&idx, &format!("{lp}.attention.q_conv1d.weight"))?;
                let (kc, _) =
                    shards.tensor_bytes(&idx, &format!("{lp}.attention.k_conv1d.weight"))?;
                let (vc, _) =
                    shards.tensor_bytes(&idx, &format!("{lp}.attention.v_conv1d.weight"))?;
                let conv_w = drv.alloc(qc.len() + kc.len() + vc.len())?;
                drv.htod(conv_w.ptr, qc, stream)?;
                drv.htod(conv_w.ptr + qc.len() as u64, kc, stream)?;
                drv.htod(conv_w.ptr + (qc.len() + kc.len()) as u64, vc, stream)?;
                total_vram += conv_w.bytes as u64;
                let k_wq = format!("{lp}.attention.wq.weight");
                let k_wk = format!("{lp}.attention.wk.weight");
                let k_wv = format!("{lp}.attention.wv.weight");
                let (b_wq, s_wq) = shards.tensor_bytes(&idx, &k_wq)?;
                let (b_wk, s_wk) = shards.tensor_bytes(&idx, &k_wk)?;
                let (b_wv, s_wv) = shards.tensor_bytes(&idx, &k_wv)?;
                let p_wq = maybe_patch_raw_bytes(
                    b_wq,
                    &s_wq,
                    &k_wq,
                    &patch,
                    spec.logical_block_idx,
                    "self_attn.wq",
                );
                let p_wk = maybe_patch_raw_bytes(
                    b_wk,
                    &s_wk,
                    &k_wk,
                    &patch,
                    spec.logical_block_idx,
                    "self_attn.wk",
                );
                let p_wv = maybe_patch_raw_bytes(
                    b_wv,
                    &s_wv,
                    &k_wv,
                    &patch,
                    spec.logical_block_idx,
                    "self_attn.wv",
                );
                let u_wq = p_wq.as_deref().unwrap_or(b_wq);
                let u_wk = p_wk.as_deref().unwrap_or(b_wk);
                let u_wv = p_wv.as_deref().unwrap_or(b_wv);
                let qkv_n = s_wq[0] + s_wk[0] + s_wv[0];
                let qkv_k = s_wq[1];
                let wqkv = drv.alloc(u_wq.len() + u_wk.len() + u_wv.len())?;
                drv.htod(wqkv.ptr, u_wq, stream)?;
                drv.htod(wqkv.ptr + u_wq.len() as u64, u_wk, stream)?;
                drv.htod(wqkv.ptr + (u_wq.len() + u_wk.len()) as u64, u_wv, stream)?;
                total_vram += wqkv.bytes as u64;
                let wqkv_c12 =
                    try_encode_bf16_c12(&drv, &k, stream, &wqkv, qkv_n, qkv_k, &mut total_vram)?;
                let wo_gate = upload_raw(
                    &drv,
                    stream,
                    &shards,
                    &idx,
                    &format!("{lp}.attention.wo_gate.weight"),
                    &mut total_vram,
                )?;
                let wo_gate_c12 = try_encode_bf16_c12(
                    &drv,
                    &k,
                    stream,
                    &wo_gate,
                    cfg.gdp.n_v_heads * cfg.gdp.v_head_dim,
                    cfg.dim,
                    &mut total_vram,
                )?;
                let wo = upload_raw_patched(
                    &drv,
                    stream,
                    &shards,
                    &idx,
                    &format!("{lp}.attention.wo.weight"),
                    &patch,
                    spec.logical_block_idx,
                    "self_attn.o_proj",
                    &mut total_vram,
                )?;
                let wo_c12 = try_encode_bf16_c12(
                    &drv,
                    &k,
                    stream,
                    &wo,
                    cfg.dim,
                    cfg.gdp.n_v_heads * cfg.gdp.v_head_dim,
                    &mut total_vram,
                )?;
                let (b_decay, _) =
                    shards.tensor_bytes(&idx, &format!("{lp}.attention.w_decay.weight"))?;
                let (b_beta, _) =
                    shards.tensor_bytes(&idx, &format!("{lp}.attention.w_beta.weight"))?;
                let w_decay_beta = drv.alloc(b_decay.len() + b_beta.len())?;
                drv.htod(w_decay_beta.ptr, b_decay, stream)?;
                drv.htod(w_decay_beta.ptr + b_decay.len() as u64, b_beta, stream)?;
                total_vram += w_decay_beta.bytes as u64;
                let w_decay_beta_c12 = try_encode_bf16_c12(
                    &drv,
                    &k,
                    stream,
                    &w_decay_beta,
                    cfg.gdp.n_v_heads * (1 + cfg.gdp.num_householder),
                    cfg.dim,
                    &mut total_vram,
                )?;
                let gw = GdpLayerWeights {
                    wqkv,
                    wqkv_c12,
                    wo_gate,
                    wo_gate_c12,
                    w_decay_beta,
                    w_decay_beta_c12,
                    wo,
                    wo_c12,
                    conv_w,
                    a_log_f32: upload_bf16_as_f32(
                        &drv,
                        &k,
                        stream,
                        &shards,
                        &idx,
                        &format!("{lp}.attention.decay.A_log"),
                        &mut total_vram,
                    )?,
                    dt_bias_f32: upload_bf16_as_f32(
                        &drv,
                        &k,
                        stream,
                        &shards,
                        &idx,
                        &format!("{lp}.attention.decay.dt_bias"),
                        &mut total_vram,
                    )?,
                    o_norm: upload_raw(
                        &drv,
                        stream,
                        &shards,
                        &idx,
                        &format!("{lp}.attention.o_norm.weight"),
                        &mut total_vram,
                    )?,
                };
                (Some(an), Some(ac), Some(gw), None)
            }
            MixerKind::Dsa => {
                let an = upload_raw(
                    &drv,
                    stream,
                    &shards,
                    &idx,
                    &format!("{lp}.attention_norm.weight"),
                    &mut total_vram,
                )?;
                let ac = load_wide_conn(
                    &drv,
                    &k,
                    stream,
                    &shards,
                    &idx,
                    &format!("{lp}.attention_connection"),
                    &mut total_vram,
                )?;
                let (b_iwk, _) =
                    shards.tensor_bytes(&idx, &format!("{lp}.attention.indexer.wk.weight"))?;
                let (b_iwp, _) = shards
                    .tensor_bytes(&idx, &format!("{lp}.attention.indexer.weights_proj.weight"))?;
                let wk_weights_proj = drv.alloc(b_iwk.len() + b_iwp.len())?;
                drv.htod(wk_weights_proj.ptr, b_iwk, stream)?;
                drv.htod(wk_weights_proj.ptr + b_iwk.len() as u64, b_iwp, stream)?;
                total_vram += wk_weights_proj.bytes as u64;
                let indexer = DsaIndexerWeights {
                    q_input_norm_w: upload_raw(
                        &drv,
                        stream,
                        &shards,
                        &idx,
                        &format!("{lp}.attention.indexer.q_input_norm.weight"),
                        &mut total_vram,
                    )?,
                    q_input_norm_b: upload_raw(
                        &drv,
                        stream,
                        &shards,
                        &idx,
                        &format!("{lp}.attention.indexer.q_input_norm.bias"),
                        &mut total_vram,
                    )?,
                    wq_b: load_mxfp8_linear(
                        &drv,
                        &k,
                        stream,
                        &shards,
                        &idx,
                        &format!("{lp}.attention.indexer.wq_b"),
                        &mut total_vram,
                    )?,
                    wk_weights_proj,
                    k_norm_w: upload_raw(
                        &drv,
                        stream,
                        &shards,
                        &idx,
                        &format!("{lp}.attention.indexer.k_norm.weight"),
                        &mut total_vram,
                    )?,
                    k_norm_b: upload_raw(
                        &drv,
                        stream,
                        &shards,
                        &idx,
                        &format!("{lp}.attention.indexer.k_norm.bias"),
                        &mut total_vram,
                    )?,
                };
                let wq = load_mxfp8_linear_patched(
                    &drv,
                    &k,
                    stream,
                    &shards,
                    &idx,
                    &format!("{lp}.attention.wq"),
                    &patch,
                    spec.logical_block_idx,
                    "self_attn.wq",
                    &mut total_vram,
                )?;
                let wk = load_mxfp8_linear_patched(
                    &drv,
                    &k,
                    stream,
                    &shards,
                    &idx,
                    &format!("{lp}.attention.wk"),
                    &patch,
                    spec.logical_block_idx,
                    "self_attn.wk",
                    &mut total_vram,
                )?;
                let wv = load_mxfp8_linear_patched(
                    &drv,
                    &k,
                    stream,
                    &shards,
                    &idx,
                    &format!("{lp}.attention.wv"),
                    &patch,
                    spec.logical_block_idx,
                    "self_attn.wv",
                    &mut total_vram,
                )?;
                let (wqkv, nq, nk, nv) = concat_mxfp8_qkv(&drv, stream, wq, wk, wv)?;
                let dw = DsaLayerWeights {
                    wqkv,
                    nq,
                    nk,
                    nv,
                    wo: load_mxfp8_linear_patched(
                        &drv,
                        &k,
                        stream,
                        &shards,
                        &idx,
                        &format!("{lp}.attention.wo"),
                        &patch,
                        spec.logical_block_idx,
                        "self_attn.o_proj",
                        &mut total_vram,
                    )?,
                    indexer,
                };
                (Some(an), Some(ac), None, Some(dw))
            }
        };

        let (ffn_norm, ffn_conn, dense, moe) = match spec.ffn {
            FfnKind::None => (None, None, None, None),
            FfnKind::Dense => {
                let fnm = upload_raw(
                    &drv,
                    stream,
                    &shards,
                    &idx,
                    &format!("{lp}.ffn_norm.weight"),
                    &mut total_vram,
                )?;
                let fc = load_wide_conn(
                    &drv,
                    &k,
                    stream,
                    &shards,
                    &idx,
                    &format!("{lp}.ffn_connection"),
                    &mut total_vram,
                )?;
                let df = DenseFfnWeights {
                    w1: load_mxfp8_linear_patched(
                        &drv,
                        &k,
                        stream,
                        &shards,
                        &idx,
                        &format!("{lp}.ffn.ffn.w1"),
                        &patch,
                        spec.logical_block_idx,
                        "mlp.w1",
                        &mut total_vram,
                    )?,
                    w2: load_mxfp8_linear_patched(
                        &drv,
                        &k,
                        stream,
                        &shards,
                        &idx,
                        &format!("{lp}.ffn.ffn.w2"),
                        &patch,
                        spec.logical_block_idx,
                        "mlp.w2",
                        &mut total_vram,
                    )?,
                };
                (Some(fnm), Some(fc), Some(df), None)
            }
            FfnKind::Moe => {
                let fnm = upload_raw(
                    &drv,
                    stream,
                    &shards,
                    &idx,
                    &format!("{lp}.ffn_norm.weight"),
                    &mut total_vram,
                )?;
                let fc = load_wide_conn(
                    &drv,
                    &k,
                    stream,
                    &shards,
                    &idx,
                    &format!("{lp}.ffn_connection"),
                    &mut total_vram,
                )?;
                let ew1 = drv.alloc(e_cnt * w1_eb)?;
                let ew1_sf_raw = drv.alloc(e_cnt * w1_sfb)?;
                let ew2 = drv.alloc(e_cnt * w2_eb)?;
                let ew2_sf_raw = drv.alloc(e_cnt * w2_sfb)?;
                for e in 0..e_cnt {
                    let (b1, _) =
                        shards.tensor_bytes(&idx, &format!("{lp}.experts.{e}.w1.weight"))?;
                    let (s1, _) =
                        shards.tensor_bytes(&idx, &format!("{lp}.experts.{e}.w1.weight_scale"))?;
                    let (b2, _) =
                        shards.tensor_bytes(&idx, &format!("{lp}.experts.{e}.w2.weight"))?;
                    let (s2, _) =
                        shards.tensor_bytes(&idx, &format!("{lp}.experts.{e}.w2.weight_scale"))?;
                    drv.htod(ew1.ptr + (e * w1_eb) as u64, b1, stream)?;
                    drv.htod(ew1_sf_raw.ptr + (e * w1_sfb) as u64, s1, stream)?;
                    drv.htod(ew2.ptr + (e * w2_eb) as u64, b2, stream)?;
                    drv.htod(ew2_sf_raw.ptr + (e * w2_sfb) as u64, s2, stream)?;
                }
                drv.sync_stream(stream)?;

                let k_blk1 = e_l / 32;
                let k_pad1 = k_blk1.div_ceil(4) * 4;
                let n_pad1 = e_h.div_ceil(128) * 128;
                let ew1_sf = drv.alloc(e_cnt * n_pad1 * k_pad1)?;
                k.check("mxfp4_swizzle_w1", unsafe {
                    (k.mxfp4_swizzle_scales)(
                        ew1_sf.ptr,
                        ew1_sf_raw.ptr,
                        e_cnt as i32,
                        e_h as i32,
                        k_blk1 as i32,
                        stream,
                    )
                })?;

                let n_blk2 = e_h / 32;
                let n_pad2 = n_blk2.div_ceil(4) * 4;
                let k_pad2 = e_l.div_ceil(128) * 128;
                let ew2_sf = drv.alloc(e_cnt * k_pad2 * n_pad2)?;
                k.check("mxfp4_swizzle_w2", unsafe {
                    (k.mxfp4_swizzle_scales)(
                        ew2_sf.ptr,
                        ew2_sf_raw.ptr,
                        e_cnt as i32,
                        e_l as i32,
                        n_blk2 as i32,
                        stream,
                    )
                })?;
                drv.sync_stream(stream)?;
                drop(ew1_sf_raw);
                drop(ew2_sf_raw);
                total_vram += (ew1.bytes + ew1_sf.bytes + ew2.bytes + ew2_sf.bytes) as u64;

                let down_proj = upload_raw_patched(
                    &drv,
                    stream,
                    &shards,
                    &idx,
                    &format!("{lp}.routed_expert_down_proj.weight"),
                    &patch,
                    spec.logical_block_idx,
                    "mlp.routed_expert_down_proj",
                    &mut total_vram,
                )?;
                let down_proj_c12 = try_encode_bf16_c12(
                    &drv,
                    &k,
                    stream,
                    &down_proj,
                    e_l,
                    cfg.dim,
                    &mut total_vram,
                )?;
                let up_proj = upload_raw_patched(
                    &drv,
                    stream,
                    &shards,
                    &idx,
                    &format!("{lp}.routed_expert_up_proj.weight"),
                    &patch,
                    spec.logical_block_idx,
                    "mlp.routed_expert_up_proj",
                    &mut total_vram,
                )?;
                let up_proj_c12 =
                    try_encode_bf16_c12(&drv, &k, stream, &up_proj, cfg.dim, e_l, &mut total_vram)?;

                let gate_bf16 = upload_raw(
                    &drv,
                    stream,
                    &shards,
                    &idx,
                    &format!("{lp}.gate.weight"),
                    &mut total_vram,
                )?;
                let gate_c12 = try_encode_bf16_c12(
                    &drv,
                    &k,
                    stream,
                    &gate_bf16,
                    e_cnt,
                    cfg.dim,
                    &mut total_vram,
                )?;
                let mw = MoeFfnWeights {
                    shortcut_read_logit_f32: upload_bf16_as_f32(
                        &drv,
                        &k,
                        stream,
                        &shards,
                        &idx,
                        &format!("{lp}.shortcut_moe_reader.read_logit"),
                        &mut total_vram,
                    )?,
                    shortcut_pre_norm: upload_raw(
                        &drv,
                        stream,
                        &shards,
                        &idx,
                        &format!("{lp}.shortcut_moe_pre_norm.weight"),
                        &mut total_vram,
                    )?,
                    gate_bf16,
                    gate_c12,
                    router_biases_f32: upload_raw(
                        &drv,
                        stream,
                        &shards,
                        &idx,
                        &format!("{lp}.router_biases"),
                        &mut total_vram,
                    )?,
                    down_proj,
                    down_proj_c12,
                    routed_norm: upload_raw(
                        &drv,
                        stream,
                        &shards,
                        &idx,
                        &format!("{lp}.routed_expert_norm.weight"),
                        &mut total_vram,
                    )?,
                    up_proj,
                    up_proj_c12,
                    experts_w1_fp4: ew1,
                    experts_w1_sf: ew1_sf,
                    experts_w2_fp4: ew2,
                    experts_w2_sf: ew2_sf,
                    experts_sf_swizzled: true,
                    shared_w1: load_mxfp8_linear_patched(
                        &drv,
                        &k,
                        stream,
                        &shards,
                        &idx,
                        &format!("{lp}.shared_experts.w1"),
                        &patch,
                        spec.logical_block_idx,
                        "mlp.shared_experts.w1",
                        &mut total_vram,
                    )?,
                    shared_w2: load_mxfp8_linear_patched(
                        &drv,
                        &k,
                        stream,
                        &shards,
                        &idx,
                        &format!("{lp}.shared_experts.w2"),
                        &patch,
                        spec.logical_block_idx,
                        "mlp.shared_experts.w2",
                        &mut total_vram,
                    )?,
                };
                (Some(fnm), Some(fc), None, Some(mw))
            }
        };

        blocks.push(BlockWeights {
            spec: spec.clone(),
            attn_norm,
            attn_conn,
            gdp,
            dsa,
            ffn_norm,
            ffn_conn,
            dense,
            moe,
        });

        if (bi + 1) % 8 == 0 || bi + 1 == specs.len() {
            eprintln!(
                "[aiko-infer]   loaded {}/{} blocks ({:.2} GiB VRAM)",
                bi + 1,
                specs.len(),
                total_vram as f64 / (1024.0_f64).powi(3)
            );
        }
    }

    let mut mtp: Option<MtpWeights> = None;
    if cfg.mtp.is_some() && idx.weight_map.contains_key("mtp_linear.weight") {
        let lp = "mtp_layers.0";
        let norm_e = upload_raw(
            &drv,
            stream,
            &shards,
            &idx,
            "mtp_norm_e.weight",
            &mut total_vram,
        )?;
        let norm_h = upload_raw(
            &drv,
            stream,
            &shards,
            &idx,
            "mtp_norm_h.weight",
            &mut total_vram,
        )?;
        let norm = upload_raw(
            &drv,
            stream,
            &shards,
            &idx,
            "mtp_norm.weight",
            &mut total_vram,
        )?;
        let eagle_linear = load_mxfp8_linear_patched(
            &drv,
            &k,
            stream,
            &shards,
            &idx,
            "mtp_linear",
            &patch,
            40,
            "mtp_linear",
            &mut total_vram,
        )?;
        let attn_norm = upload_raw(
            &drv,
            stream,
            &shards,
            &idx,
            &format!("{lp}.attention_norm.weight"),
            &mut total_vram,
        )?;
        let dsa = load_dsa_layer(&drv, &k, stream, &shards, &idx, lp, &patch, 40, &mut total_vram)?;
        let ffn_norm = upload_raw(
            &drv,
            stream,
            &shards,
            &idx,
            &format!("{lp}.ffn_norm.weight"),
            &mut total_vram,
        )?;
        let shortcut_pre_norm = upload_raw(
            &drv,
            stream,
            &shards,
            &idx,
            &format!("{lp}.shortcut_moe_pre_norm.weight"),
            &mut total_vram,
        )?;
        let (
            gate_bf16,
            gate_c12,
            router_biases_f32,
            down_proj,
            down_proj_c12,
            routed_norm,
            up_proj,
            up_proj_c12,
            experts_w1_fp4,
            experts_w1_sf,
            experts_w2_fp4,
            experts_w2_sf,
            shared_w1,
            shared_w2,
        ) = load_moe_experts(&drv, &k, stream, &shards, &idx, lp, &cfg, &patch, 40, &mut total_vram)?;
        eprintln!(
            "[aiko-infer]   loaded MTP draft layer mtp_layers.0 ({:.2} GiB total VRAM, BF16 KV cache)",
            total_vram as f64 / (1024.0_f64).powi(3)
        );
        mtp = Some(MtpWeights {
            norm_e,
            norm_h,
            norm,
            eagle_linear,
            attn_norm,
            dsa,
            ffn_norm,
            shortcut_pre_norm,
            gate_bf16,
            gate_c12,
            router_biases_f32,
            down_proj,
            down_proj_c12,
            routed_norm,
            up_proj,
            up_proj_c12,
            experts_w1_fp4,
            experts_w1_sf,
            experts_w2_fp4,
            experts_w2_sf,
            experts_sf_swizzled: true,
            shared_w1,
            shared_w2,
        });
    }

    if let Some(ref ab) = abliterator {
        ab.log_summary();
    }
    if let Some(ref hl) = heal_patcher {
        hl.log_summary();
    }

    Ok((
        LoadedWeights {
            cfg,
            tok_embeddings,
            output_weight,
            output_c12,
            screened_lm_head,
            final_norm,
            readout_logit_f32,
            readout_logit_host,
            blocks,
            mtp,
            total_vram_bytes: total_vram,
        },
        specs,
    ))
}
