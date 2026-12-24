//! Native pure-Rust + CUDA Pixtral multimodal vision encoder (`0 B` permanent GPU VRAM).
//!
//! Keeps all 276 BF16 vision tensors mmap'd in host OS page cache and streams each layer
//! through reusable temporary `GpuBuf`s freed immediately on drop. Exact match to
//! `mistral_common.tokens.tokenizers.multimodal.ImageEncoder` and
//! `vllm/model_executor/models/pixtral.py`.

use crate::abliteration::f32_to_bf16_bits;
use crate::config::{ModelConfig, VisionEncoderConfig};
use crate::kernels_ffi::{AikoKernels, CuStream, CudaDriver};
use image::imageops::FilterType;
use image::GenericImageView;
use memmap2::Mmap;
use safetensors::SafeTensors;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

pub const DATASET_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
#[allow(clippy::excessive_precision)]
pub const DATASET_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

struct VisionTensorLoc {
    shard: String,
    start: usize,
    end: usize,
}

/// Host-only mmap shard cache holding strictly the vision tensors (`0 B` GPU VRAM).
pub struct PixtralVisionEncoder {
    pub cfg: VisionEncoderConfig,
    maps: HashMap<String, Mmap>,
    locs: HashMap<String, VisionTensorLoc>,
    pub out_dim: usize,
}

#[derive(Debug, Clone)]
pub struct PreprocessedImage {
    /// Patch grid height (in `patch_size` units, always divisible by `spatial_merge_size`).
    pub h_patches: usize,
    /// Patch grid width (in `patch_size` units, always divisible by `spatial_merge_size`).
    pub w_patches: usize,
    /// Merged token grid height (`h_patches / spatial_merge_size`).
    pub height_tokens: usize,
    /// Merged token grid width (`w_patches / spatial_merge_size`).
    pub width_tokens: usize,
    /// Flattened patches `[h_patches * w_patches, num_channels * patch_size * patch_size]` BF16,
    /// each patch in `(c, kh, kw)` order matching `vision_encoder.patch_conv.weight`.
    pub patches_bf16: Vec<u16>,
    /// 2D RoPE frequencies `[h_patches * w_patches, head_dim / 2, 2]` F32 interleaved `(cos, sin)`.
    pub freqs_cos_sin: Vec<f32>,
    /// Marker token IDs: `([image_token_id] * width_tokens + [image_break_token_id]) * height_tokens`
    /// with the final token replaced by `image_end_token_id`.
    pub marker_tokens: Vec<u32>,
    /// 64-bit FNV-1a content hash of the raw image bytes for `PrefixCache` isolation.
    pub content_hash: u64,
}

impl PreprocessedImage {
    #[inline]
    pub fn n_patches(&self) -> usize {
        self.h_patches * self.w_patches
    }

    #[inline]
    pub fn n_merged_tokens(&self) -> usize {
        self.height_tokens * self.width_tokens
    }
}

#[inline]
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Compute `(width_tokens, height_tokens)` matching `mistral_common` `ImageEncoder._image_to_num_tokens`.
pub fn image_to_num_tokens(
    orig_w: u32,
    orig_h: u32,
    max_image_size: usize,
    patch_size: usize,
    spatial_merge_size: usize,
) -> (usize, usize) {
    let mut w = orig_w as f64;
    let mut h = orig_h as f64;
    let max_sz = max_image_size.max(1) as f64;
    let ratio = (h / max_sz).max(w / max_sz);
    if ratio > 1.0 {
        w = (w / ratio).round().max(1.0);
        h = (h / ratio).round().max(1.0);
    }
    let unit = (patch_size * spatial_merge_size).max(1);
    let width_tokens = (w as usize).saturating_sub(1) / unit + 1;
    let height_tokens = (h as usize).saturating_sub(1) / unit + 1;
    (width_tokens, height_tokens)
}

/// Build 2D RoPE interleaved `(cos, sin)` array matching `pixtral.py:precompute_freqs_cis_2d`.
pub fn build_freqs_cos_sin_2d(
    head_dim: usize,
    h_patches: usize,
    w_patches: usize,
    theta: f32,
) -> Vec<f32> {
    let half_d = head_dim / 2;
    let mut freqs = Vec::with_capacity(half_d);
    for k in 0..half_d {
        let exp = (2 * k) as f32 / head_dim as f32;
        freqs.push(1.0_f32 / theta.powf(exp));
    }
    let q_h = half_d.div_ceil(2);
    let q_w = half_d / 2;
    let mut out = Vec::with_capacity(h_patches * w_patches * half_d * 2);
    for r in 0..h_patches {
        let rf = r as f32;
        for c in 0..w_patches {
            let cf = c as f32;
            for i in 0..q_h {
                let ang = rf * freqs[2 * i];
                out.push(ang.cos());
                out.push(ang.sin());
            }
            for i in 0..q_w {
                let ang = cf * freqs[2 * i + 1];
                out.push(ang.cos());
                out.push(ang.sin());
            }
        }
    }
    out
}

/// Pack ViT patch outputs `[N, d]` into `PatchMerger` 2×2 unfold order `[N / (s*s), d * s * s]`.
/// Exact match to `pixtral.py:get_sub_grids`: `d` outer, then `sub_r`, then `sub_c`.
pub fn patch_merger_unfold_bf16(
    x_bf16: &[u16],
    image_grids: &[(usize, usize)], // (h_patches, w_patches)
    d: usize,
    s: usize,
) -> Vec<u16> {
    let total_merged: usize = image_grids
        .iter()
        .map(|&(hp, wp)| (hp / s) * (wp / s))
        .sum();
    let out_stride = d * s * s;
    let mut out = vec![0u16; total_merged * out_stride];
    let mut img_row_base = 0usize;
    let mut out_row = 0usize;
    for &(hp, wp) in image_grids {
        let ht = hp / s;
        let wt = wp / s;
        for mr in 0..ht {
            for mc in 0..wt {
                let dst = &mut out[out_row * out_stride..(out_row + 1) * out_stride];
                for ch in 0..d {
                    let ch_off = ch * s * s;
                    for sr in 0..s {
                        for sc in 0..s {
                            let src_row = img_row_base + (mr * s + sr) * wp + (mc * s + sc);
                            dst[ch_off + sr * s + sc] = x_bf16[src_row * d + ch];
                        }
                    }
                }
                out_row += 1;
            }
        }
        img_row_base += hp * wp;
    }
    out
}

/// Decode, composite alpha over white, resize, normalize, patchify, and build marker tokens.
pub fn preprocess_image(
    bytes: &[u8],
    cfg: &VisionEncoderConfig,
) -> Result<PreprocessedImage, String> {
    let dyn_img = image::load_from_memory(bytes).map_err(|e| format!("decode image: {e}"))?;
    let (orig_w, orig_h) = dyn_img.dimensions();
    if orig_w == 0 || orig_h == 0 {
        return Err("image has zero dimension".into());
    }
    if orig_w > 16_384 || orig_h > 16_384 || (orig_w as u64) * (orig_h as u64) > 100_000_000 {
        return Err(format!(
            "image dimensions {orig_w}x{orig_h} exceed safety limit (max 16384/side, 100M pixels)"
        ));
    }
    let rgba = dyn_img.to_rgba8();
    let mut rgb_buf = image::RgbImage::new(orig_w, orig_h);
    for (x, y, px) in rgba.enumerate_pixels() {
        let [r, g, b, a] = px.0;
        let af = a as f32 / 255.0;
        let inv = 1.0 - af;
        rgb_buf.put_pixel(
            x,
            y,
            image::Rgb([
                (r as f32 * af + 255.0 * inv).round().clamp(0.0, 255.0) as u8,
                (g as f32 * af + 255.0 * inv).round().clamp(0.0, 255.0) as u8,
                (b as f32 * af + 255.0 * inv).round().clamp(0.0, 255.0) as u8,
            ]),
        );
    }

    let max_img_sz = cfg.max_image_size.unwrap_or(cfg.image_size);
    let (width_tokens, height_tokens) = image_to_num_tokens(
        orig_w,
        orig_h,
        max_img_sz,
        cfg.patch_size,
        cfg.spatial_merge_size,
    );
    let unit = cfg.patch_size * cfg.spatial_merge_size;
    let new_w = (width_tokens * unit) as u32;
    let new_h = (height_tokens * unit) as u32;
    let resized = if orig_w == new_w && orig_h == new_h {
        rgb_buf
    } else {
        image::imageops::resize(&rgb_buf, new_w, new_h, FilterType::Triangle)
    };

    let ps = cfg.patch_size;
    let c = cfg.num_channels;
    let h_patches = height_tokens * cfg.spatial_merge_size;
    let w_patches = width_tokens * cfg.spatial_merge_size;
    let patch_elems = c * ps * ps;
    let mut patches_bf16 = vec![0u16; h_patches * w_patches * patch_elems];
    let raw = resized.as_raw();
    let stride_w = new_w as usize;

    for pr in 0..h_patches {
        for pc in 0..w_patches {
            let p_idx = pr * w_patches + pc;
            let dst = &mut patches_bf16[p_idx * patch_elems..(p_idx + 1) * patch_elems];
            for ch in 0..c {
                let mean = DATASET_MEAN[ch.min(2)];
                let std = DATASET_STD[ch.min(2)];
                let ch_base = ch * ps * ps;
                for kh in 0..ps {
                    let y = pr * ps + kh;
                    let row_base = ch_base + kh * ps;
                    for kw in 0..ps {
                        let x = pc * ps + kw;
                        let px_u8 = raw[(y * stride_w + x) * 3 + ch];
                        let norm = ((px_u8 as f32 / 255.0) - mean) / std;
                        dst[row_base + kw] = f32_to_bf16_bits(norm);
                    }
                }
            }
        }
    }

    let head_dim = cfg.hidden_size / cfg.num_attention_heads;
    let freqs_cos_sin = build_freqs_cos_sin_2d(head_dim, h_patches, w_patches, cfg.rope_theta);

    let mut marker_tokens = Vec::with_capacity(height_tokens * (width_tokens + 1));
    for _ in 0..height_tokens {
        marker_tokens.extend(std::iter::repeat_n(cfg.image_token_id, width_tokens));
        marker_tokens.push(cfg.image_break_token_id);
    }
    if let Some(last) = marker_tokens.last_mut() {
        *last = cfg.image_end_token_id;
    }

    Ok(PreprocessedImage {
        h_patches,
        w_patches,
        height_tokens,
        width_tokens,
        patches_bf16,
        freqs_cos_sin,
        marker_tokens,
        content_hash: fnv1a64(bytes),
    })
}

fn is_vision_key(k: &str) -> bool {
    k.starts_with("vision_encoder.")
        || k.starts_with("vision_language_adapter.")
        || k.starts_with("patch_merger.")
        || k.starts_with("pre_mm_projector_norm.")
}

fn u16_slice_as_bytes(s: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), s.len() * 2) }
}

fn f32_slice_as_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), s.len() * 4) }
}

fn i32_slice_as_bytes(s: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), s.len() * 4) }
}

impl PixtralVisionEncoder {
    pub fn host_mmap_bytes(&self) -> u64 {
        self.locs
            .values()
            .map(|l| l.end.saturating_sub(l.start) as u64)
            .sum()
    }

    /// Open mmap handles strictly for shards containing vision tensors (`0 B` GPU VRAM).
    /// Returns `Ok(None)` if the checkpoint does not contain `vision_encoder.patch_conv.weight`.
    pub fn from_model_dir(
        model_dir: &Path,
        cfg: &VisionEncoderConfig,
        out_dim: usize,
    ) -> Result<Option<Self>, String> {
        let (_, idx, _) = ModelConfig::from_model_dir(model_dir)?;
        if !idx
            .weight_map
            .contains_key("vision_encoder.patch_conv.weight")
        {
            return Ok(None);
        }
        let mut shards: Vec<String> = idx
            .weight_map
            .iter()
            .filter(|(k, _)| is_vision_key(k))
            .map(|(_, v)| v.clone())
            .collect();
        shards.sort();
        shards.dedup();

        let mut maps = HashMap::with_capacity(shards.len());
        let mut locs = HashMap::new();
        for name in shards {
            let path = model_dir.join(&name);
            let f = File::open(&path).map_err(|e| format!("vision open {name}: {e}"))?;
            // SAFETY: Read-only safetensors shards never modified during inference.
            let mmap = unsafe { Mmap::map(&f).map_err(|e| format!("vision mmap {name}: {e}"))? };
            let base_ptr = mmap.as_ptr() as usize;
            let st = SafeTensors::deserialize(&mmap[..])
                .map_err(|e| format!("vision parse {name}: {e}"))?;
            for (tname, view) in st.tensors() {
                if !is_vision_key(&tname) {
                    continue;
                }
                let ptr = view.data().as_ptr() as usize;
                let start = ptr - base_ptr;
                let end = start + view.data().len();
                locs.insert(tname, VisionTensorLoc { shard: name.clone(), start, end });
            }
            maps.insert(name, mmap);
        }
        eprintln!(
            "[aiko-infer] Pixtral vision encoder ready (mmap-only, {} tensors across {} shards, 0 B permanent VRAM)",
            locs.len(),
            maps.len()
        );
        Ok(Some(Self {
            cfg: cfg.clone(),
            maps,
            locs,
            out_dim,
        }))
    }

    fn tensor_bytes<'a>(&'a self, key: &str) -> Result<&'a [u8], String> {
        let loc = self
            .locs
            .get(key)
            .ok_or_else(|| format!("missing vision tensor: {key}"))?;
        let mmap = self
            .maps
            .get(&loc.shard)
            .ok_or_else(|| format!("missing vision shard: {}", loc.shard))?;
        Ok(&mmap[loc.start..loc.end])
    }

    /// Run the full 30-layer Pixtral ViT + `PatchMerger` + `VisionLanguageAdapter` on temporary
    /// GPU buffers (all freed before returning). Returns `[total_merged_tokens * out_dim]` BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_images(
        &self,
        drv: &CudaDriver,
        k: &AikoKernels,
        stream: CuStream,
        lt_ws_ptr: u64,
        lt_ws_bytes: u64,
        images: &[PreprocessedImage],
    ) -> Result<Vec<u16>, String> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let d = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let n_heads = self.cfg.num_attention_heads;
        let head_dim = d / n_heads;
        let merge = self.cfg.spatial_merge_size;
        let patch_dim = self.cfg.num_channels * self.cfg.patch_size * self.cfg.patch_size;
        let num_imgs = images.len();

        let n_total: usize = images.iter().map(PreprocessedImage::n_patches).sum();
        let n_merged: usize = images.iter().map(PreprocessedImage::n_merged_tokens).sum();
        let mut all_patches: Vec<u16> = Vec::with_capacity(n_total * patch_dim);
        let mut all_freqs: Vec<f32> = Vec::with_capacity(n_total * head_dim);
        let mut cu_seqlens: Vec<i32> = Vec::with_capacity(num_imgs + 1);
        let mut grids: Vec<(usize, usize)> = Vec::with_capacity(num_imgs);
        cu_seqlens.push(0);
        let mut cursor = 0i32;
        for im in images {
            all_patches.extend_from_slice(&im.patches_bf16);
            all_freqs.extend_from_slice(&im.freqs_cos_sin);
            cursor += im.n_patches() as i32;
            cu_seqlens.push(cursor);
            grids.push((im.h_patches, im.w_patches));
        }

        // Temporary activations (dropped automatically on function exit -> 0 B retained VRAM).
        let x_buf = drv.alloc(n_total * d * 2)?;
        let norm_buf = drv.alloc(n_total * d * 2)?;
        let q_buf = drv.alloc(n_total * d * 2)?;
        let k_buf = drv.alloc(n_total * d * 2)?;
        let v_buf = drv.alloc(n_total * d * 2)?;
        let attn_buf = drv.alloc(n_total * d * 2)?;
        let gate_buf = drv.alloc(n_total * inter * 2)?;
        let up_buf = drv.alloc(n_total * inter * 2)?;
        let d_freqs = drv.alloc(all_freqs.len() * 4)?;
        let d_cu = drv.alloc(cu_seqlens.len() * 4)?;
        drv.htod(d_freqs.ptr, f32_slice_as_bytes(&all_freqs), stream)?;
        drv.htod(d_cu.ptr, i32_slice_as_bytes(&cu_seqlens), stream)?;

        // 1. patch_conv: [N, patch_dim] @ [d, patch_dim]^T -> [N, d]
        {
            let d_in = drv.alloc(all_patches.len() * 2)?;
            let d_w = drv.alloc(d * patch_dim * 2)?;
            drv.htod(d_in.ptr, u16_slice_as_bytes(&all_patches), stream)?;
            drv.htod(d_w.ptr, self.tensor_bytes("vision_encoder.patch_conv.weight")?, stream)?;
            k.check("vision_patch_conv", unsafe {
                (k.gemm_bf16_ws)(
                    x_buf.ptr,
                    d_in.ptr,
                    d_w.ptr,
                    n_total as i32,
                    d as i32,
                    patch_dim as i32,
                    0,
                    lt_ws_ptr,
                    lt_ws_bytes,
                    stream,
                )
            })?;
            drv.sync_stream(stream)?;
        }

        // Reusable weight staging buffers (streamed per layer).
        let w_norm = drv.alloc(d * 2)?;
        let w_sq = drv.alloc(d * d * 2)?;
        let w_ffn1 = drv.alloc(inter * d * 2)?;
        let w_ffn2 = drv.alloc(d * inter * 2)?;

        // 2. ln_pre
        drv.htod(w_norm.ptr, self.tensor_bytes("vision_encoder.ln_pre.weight")?, stream)?;
        k.check("vision_ln_pre", unsafe {
            (k.rms_norm_bf16)(
                x_buf.ptr,
                x_buf.ptr,
                w_norm.ptr,
                n_total as i32,
                d as i32,
                1e-5,
                stream,
            )
        })?;

        let attn_scale = 1.0_f32 / (head_dim as f32).sqrt();
        let n_i32 = n_total as i32;
        let d_i32 = d as i32;
        let inter_i32 = inter as i32;
        let x_elems = (n_total * d) as i64;
        let inter_elems = (n_total * inter) as i64;

        // 3. 30 streamed ViT transformer layers
        for l in 0..self.cfg.num_hidden_layers {
            let pfx = format!("vision_encoder.transformer.layers.{l}");
            // attention_norm
            drv.htod(w_norm.ptr, self.tensor_bytes(&format!("{pfx}.attention_norm.weight"))?, stream)?;
            k.check("vision_attn_norm", unsafe {
                (k.rms_norm_bf16)(norm_buf.ptr, x_buf.ptr, w_norm.ptr, n_i32, d_i32, 1e-5, stream)
            })?;
            // Q, K, V
            for (proj, dst) in [("wq", q_buf.ptr), ("wk", k_buf.ptr), ("wv", v_buf.ptr)] {
                drv.htod(w_sq.ptr, self.tensor_bytes(&format!("{pfx}.attention.{proj}.weight"))?, stream)?;
                k.check("vision_qkv", unsafe {
                    (k.gemm_bf16_ws)(
                        dst, norm_buf.ptr, w_sq.ptr, n_i32, d_i32, d_i32, 0, lt_ws_ptr, lt_ws_bytes, stream,
                    )
                })?;
            }
            // 2D RoPE + full per-image attention
            k.check("vision_rope_2d", unsafe {
                (k.pixtral_rope_2d_bf16)(
                    q_buf.ptr, k_buf.ptr, d_freqs.ptr, n_i32, n_heads as i32, head_dim as i32, stream,
                )
            })?;
            k.check("vision_attn", unsafe {
                (k.pixtral_attn_bf16)(
                    attn_buf.ptr,
                    q_buf.ptr,
                    k_buf.ptr,
                    v_buf.ptr,
                    d_cu.ptr,
                    num_imgs as i32,
                    n_heads as i32,
                    head_dim as i32,
                    attn_scale,
                    stream,
                )
            })?;
            // wo + residual
            drv.htod(w_sq.ptr, self.tensor_bytes(&format!("{pfx}.attention.wo.weight"))?, stream)?;
            k.check("vision_wo", unsafe {
                (k.gemm_bf16_ws)(
                    norm_buf.ptr, attn_buf.ptr, w_sq.ptr, n_i32, d_i32, d_i32, 0, lt_ws_ptr, lt_ws_bytes, stream,
                )
            })?;
            k.check("vision_attn_res", unsafe {
                (k.add_bf16)(x_buf.ptr, x_buf.ptr, norm_buf.ptr, x_elems, stream)
            })?;
            // ffn_norm
            drv.htod(w_norm.ptr, self.tensor_bytes(&format!("{pfx}.ffn_norm.weight"))?, stream)?;
            k.check("vision_ffn_norm", unsafe {
                (k.rms_norm_bf16)(norm_buf.ptr, x_buf.ptr, w_norm.ptr, n_i32, d_i32, 1e-5, stream)
            })?;
            // w1 (gate), w3 (up), silu_mul
            drv.htod(w_ffn1.ptr, self.tensor_bytes(&format!("{pfx}.feed_forward.w1.weight"))?, stream)?;
            k.check("vision_w1", unsafe {
                (k.gemm_bf16_ws)(
                    gate_buf.ptr, norm_buf.ptr, w_ffn1.ptr, n_i32, inter_i32, d_i32, 0, lt_ws_ptr, lt_ws_bytes, stream,
                )
            })?;
            drv.htod(w_ffn1.ptr, self.tensor_bytes(&format!("{pfx}.feed_forward.w3.weight"))?, stream)?;
            k.check("vision_w3", unsafe {
                (k.gemm_bf16_ws)(
                    up_buf.ptr, norm_buf.ptr, w_ffn1.ptr, n_i32, inter_i32, d_i32, 0, lt_ws_ptr, lt_ws_bytes, stream,
                )
            })?;
            k.check("vision_silu_mul", unsafe {
                (k.pixtral_silu_mul_bf16)(gate_buf.ptr, gate_buf.ptr, up_buf.ptr, inter_elems, stream)
            })?;
            // w2 + residual
            drv.htod(w_ffn2.ptr, self.tensor_bytes(&format!("{pfx}.feed_forward.w2.weight"))?, stream)?;
            k.check("vision_w2", unsafe {
                (k.gemm_bf16_ws)(
                    norm_buf.ptr, gate_buf.ptr, w_ffn2.ptr, n_i32, d_i32, inter_i32, 0, lt_ws_ptr, lt_ws_bytes, stream,
                )
            })?;
            k.check("vision_ffn_res", unsafe {
                (k.add_bf16)(x_buf.ptr, x_buf.ptr, norm_buf.ptr, x_elems, stream)
            })?;
        }

        // 4. Optional pre_mm_projector_norm
        if self.cfg.add_pre_mm_projector_layer_norm {
            drv.htod(w_norm.ptr, self.tensor_bytes("pre_mm_projector_norm.weight")?, stream)?;
            k.check("vision_pre_mm_norm", unsafe {
                (k.rms_norm_bf16)(x_buf.ptr, x_buf.ptr, w_norm.ptr, n_i32, d_i32, 1e-5, stream)
            })?;
        }

        // 5. PatchMerger 2×2 unfold on host (exact pixtral.py:get_sub_grids order)
        let mut x_host = vec![0u16; n_total * d];
        let x_host_bytes = unsafe {
            std::slice::from_raw_parts_mut(x_host.as_mut_ptr().cast::<u8>(), x_host.len() * 2)
        };
        drv.dtoh(x_host_bytes, x_buf.ptr, stream)?;
        drv.sync_stream(stream)?;
        // Drop large ViT scratch buffers before allocating projector buffers.
        drop((norm_buf, q_buf, k_buf, v_buf, attn_buf, gate_buf, up_buf, w_norm, w_sq, w_ffn1, w_ffn2, x_buf, d_freqs, d_cu));

        let merged_in = patch_merger_unfold_bf16(&x_host, &grids, d, merge);
        drop(x_host);

        let merge_dim = d * merge * merge;
        let d_min = drv.alloc(merged_in.len() * 2)?;
        let d_mw = drv.alloc(d * merge_dim * 2)?;
        let d_m = drv.alloc(n_merged * d * 2)?;
        drv.htod(d_min.ptr, u16_slice_as_bytes(&merged_in), stream)?;
        drv.htod(d_mw.ptr, self.tensor_bytes("patch_merger.merging_layer.weight")?, stream)?;
        k.check("vision_patch_merger", unsafe {
            (k.gemm_bf16_ws)(
                d_m.ptr,
                d_min.ptr,
                d_mw.ptr,
                n_merged as i32,
                d_i32,
                merge_dim as i32,
                0,
                lt_ws_ptr,
                lt_ws_bytes,
                stream,
            )
        })?;
        drv.sync_stream(stream)?;
        drop((d_min, d_mw));

        // 6. VisionLanguageAdapter: w_in -> gelu_tanh -> w_out
        let out_d = self.out_dim;
        let d_win = drv.alloc(out_d * d * 2)?;
        let d_mid = drv.alloc(n_merged * out_d * 2)?;
        let d_wout = drv.alloc(out_d * out_d * 2)?;
        let d_out = drv.alloc(n_merged * out_d * 2)?;
        drv.htod(d_win.ptr, self.tensor_bytes("vision_language_adapter.w_in.weight")?, stream)?;
        k.check("vision_adapter_in", unsafe {
            (k.gemm_bf16_ws)(
                d_mid.ptr,
                d_m.ptr,
                d_win.ptr,
                n_merged as i32,
                out_d as i32,
                d_i32,
                0,
                lt_ws_ptr,
                lt_ws_bytes,
                stream,
            )
        })?;
        k.check("vision_adapter_gelu", unsafe {
            (k.pixtral_gelu_tanh_bf16)(
                d_mid.ptr,
                d_mid.ptr,
                (n_merged * out_d) as i64,
                stream,
            )
        })?;
        drv.htod(d_wout.ptr, self.tensor_bytes("vision_language_adapter.w_out.weight")?, stream)?;
        k.check("vision_adapter_out", unsafe {
            (k.gemm_bf16_ws)(
                d_out.ptr,
                d_mid.ptr,
                d_wout.ptr,
                n_merged as i32,
                out_d as i32,
                out_d as i32,
                0,
                lt_ws_ptr,
                lt_ws_bytes,
                stream,
            )
        })?;
        let mut out_host = vec![0u16; n_merged * out_d];
        let out_bytes = unsafe {
            std::slice::from_raw_parts_mut(out_host.as_mut_ptr().cast::<u8>(), out_host.len() * 2)
        };
        drv.dtoh(out_bytes, d_out.ptr, stream)?;
        drv.sync_stream(stream)?;
        Ok(out_host)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_grid_and_rope_and_patch_merger() {
        // 56x28 -> 2x1 merged tokens, 4x2 patches
        assert_eq!(image_to_num_tokens(56, 28, 1540, 14, 2), (2, 1));
        assert_eq!(image_to_num_tokens(57, 29, 1540, 14, 2), (3, 2));
        // 3080x1540 -> scaled to 1540x770 -> 55x28 tokens
        assert_eq!(image_to_num_tokens(3080, 1540, 1540, 14, 2), (55, 28));

        let freqs = build_freqs_cos_sin_2d(128, 2, 4, 10000.0);
        assert_eq!(freqs.len(), 2 * 4 * 64 * 2);
        // Patch (0, 0) has all angles == 0 => cos=1, sin=0
        for d in 0..64 {
            assert!((freqs[d * 2] - 1.0).abs() < 1e-6);
            assert!(freqs[d * 2 + 1].abs() < 1e-6);
        }

        // Verify PatchMerger unfold order: [h=2, w=4, d=2], s=2 => [2, 8]
        // x[(r, c), ch] = r * 100 + c * 10 + ch
        let mut x = vec![0u16; 2 * 4 * 2];
        for r in 0..2 {
            for c in 0..4 {
                for ch in 0..2 {
                    x[(r * 4 + c) * 2 + ch] = (r * 100 + c * 10 + ch) as u16;
                }
            }
        }
        let m = patch_merger_unfold_bf16(&x, &[(2, 4)], 2, 2);
        assert_eq!(m.len(), 2 * 8);
        // First merged patch (mr=0, mc=0): ch=0 [(0,0),(0,1),(1,0),(1,1)], ch=1 [...]
        assert_eq!(&m[0..8], &[0, 10, 100, 110, 1, 11, 101, 111]);
        // Second merged patch (mr=0, mc=1): columns 2,3
        assert_eq!(&m[8..16], &[20, 30, 120, 130, 21, 31, 121, 131]);
    }

    #[test]
    fn preprocess_handles_1x1_grayscale_and_rgba() {
        let cfg = VisionEncoderConfig {
            image_token_id: 10,
            image_break_token_id: 12,
            image_end_token_id: 13,
            intermediate_size: 6144,
            num_hidden_layers: 30,
            num_attention_heads: 16,
            mm_projector_id: "patch_merge".into(),
            spatial_merge_size: 2,
            hidden_size: 2048,
            num_channels: 3,
            image_size: 1540,
            max_image_size: Some(1540),
            patch_size: 14,
            rope_theta: 10000.0,
            add_pre_mm_projector_layer_norm: true,
            adapter_bias: false,
            projector_gelu_tanh_approximate: true,
        };
        // 1x1 grayscale PNG
        let mut buf1 = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageLuma8(image::GrayImage::from_pixel(1, 1, image::Luma([128])))
            .write_to(&mut buf1, image::ImageFormat::Png)
            .unwrap();
        let p1 = preprocess_image(&buf1.into_inner(), &cfg).unwrap();
        assert_eq!((p1.width_tokens, p1.height_tokens), (1, 1));
        assert_eq!(p1.marker_tokens, vec![10, 13]);

        // Transparent RGBA pixel should composite over white (255, 255, 255)
        let mut buf2 = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(
            28,
            28,
            image::Rgba([0, 0, 0, 0]),
        ))
        .write_to(&mut buf2, image::ImageFormat::Png)
        .unwrap();
        let p2 = preprocess_image(&buf2.into_inner(), &cfg).unwrap();
        assert_eq!((p2.width_tokens, p2.height_tokens), (1, 1));
        let ch0 = f32::from_bits((p2.patches_bf16[0] as u32) << 16);
        let expect_white = (1.0 - DATASET_MEAN[0]) / DATASET_STD[0];
        assert!((ch0 - expect_white).abs() < 0.02, "ch0={ch0} expect={expect_white}");

        // Corrupt bytes -> clean Err
        assert!(preprocess_image(b"not an image", &cfg).is_err());
    }
}
