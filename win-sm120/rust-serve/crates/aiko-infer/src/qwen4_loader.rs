//! Parallel pure-Rust safetensors loader for Qwen4-35B-A3B (`NVFP4 QAT`).
//!
//! Loads:
//! - `nonexpert-00001..00002.safetensors` (BF16 trunk, mHC, GDN, QSA, PLE projections & metadata)
//! - `experts-L00..L39.safetensors` (NVFP4 E2M1 packed U8 + FP8 E4M3 g16 scales + FP32 scale2)
//! - `O:\ple_slabs\<model_name>\ple_slab.bin` via `ple::ensure_ple_slab` + `PleTable` (`optane`|`ram`|`auto`)
//!
//! Zero Python, zero LibTorch.

use crate::kernels_ffi::{CudaDriver, GpuBuf};
use crate::ple::{ensure_ple_slab, PleHashConsts, PleMode, PleTable, PLE_NGRAM_SIZE, PLE_N_HEADS};
use crate::qwen4_config::Qwen4Config;
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::SafeTensors;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub struct Qwen4HcWeights {
    pub hc_norm: GpuBuf,
    pub down_inject: GpuBuf, // [260, 8192] = [down(256); inject(4)] BF16
    pub up: GpuBuf,
}

pub struct Qwen4GdnWeights {
    pub in_proj_all: GpuBuf, // [12352, 2048] = [qkv(8192); z(4096); a(32); b(32)] BF16
    pub out_proj: GpuBuf,    // [2048, 4096]
    pub conv1d: GpuBuf,      // [8192, 4] BF16
    pub a_log: GpuBuf,       // [32] BF16
    pub dt_bias: GpuBuf,     // [32] BF16
    pub norm: GpuBuf,        // [128] BF16
}

pub struct Qwen4QsaWeights {
    pub qkv_proj: GpuBuf,      // [9216, 2048] = [q_proj(8192); k_proj(512); v_proj(512)] BF16
    pub o_proj: GpuBuf,        // [2048, 4096]
    pub q_norm: GpuBuf,        // [256]
    pub k_norm: GpuBuf,        // [256]
    pub idx_qk_proj: GpuBuf,   // [640, 2048]
    pub idx_q_norm: GpuBuf,    // [128]
    pub idx_k_norm: GpuBuf,    // [128]
}

pub struct Qwen4PleWeights {
    pub key_proj: GpuBuf,    // [8192, 2048]
    pub value_proj: GpuBuf,  // [2048, 2048]
    pub norm_key: GpuBuf,    // [8192]
    pub norm_query: GpuBuf,  // [8192]
    pub norm_conv: GpuBuf,   // [8192]
    pub conv1d: GpuBuf,      // [8192, 4]
}

pub struct Qwen4Nvfp4MoeWeights {
    pub in_proj_all: GpuBuf,       // [1288, 2048] = [router(256); sh_g(512); sh_u(512); sh_gate(1); pad(7)] BF16
    pub shared_down: GpuBuf,       // [2048, 512] BF16
    pub w_gate: GpuBuf,            // [256, inter, H/2] U8
    pub s_gate: GpuBuf,            // [256, inter, H/16] E4M3 (row-major, decode)
    pub s_gate_swz: GpuBuf,        // [256, inter, H/16] UE4M3 (F8_128x4 swizzled, CUTLASS)
    pub s2_gate: GpuBuf,           // [256] F32
    pub alpha_gate: GpuBuf,        // [256] F32 (= input_scale_g * s2_gate)
    pub w_up: GpuBuf,              // [256, inter, H/2] U8
    pub s_up: GpuBuf,              // [256, inter, H/16] E4M3
    pub s_up_swz: GpuBuf,          // [256, inter, H/16] UE4M3 (F8_128x4 swizzled, CUTLASS)
    pub s2_up: GpuBuf,             // [256] F32
    pub alpha_up: GpuBuf,          // [256] F32 (= input_scale_u * s2_up)
    pub w_gate_up: GpuBuf,         // [256, 2*inter, H/2] U8 (fused Gate+Up for 1-call CUTLASS)
    pub s_gate_up_swz: GpuBuf,     // [256, 2*inter, H/16] UE4M3 (F8_128x4 swizzled)
    pub u_ratio_gu: GpuBuf,        // [256] F32 (= alpha_up / alpha_gate)
    pub inv_in_gu: GpuBuf,         // [256] F32 (= 1.0 / input_scale_g)
    pub w_down: GpuBuf,            // [256, H, inter/2] U8
    pub s_down: GpuBuf,            // [256, H, inter/16] E4M3
    pub s_down_swz: GpuBuf,        // [256, H, inter/16] UE4M3 (F8_128x4 swizzled, CUTLASS)
    pub s2_down: GpuBuf,           // [256] F32
    pub alpha_down: GpuBuf,        // [256] F32 (= input_scale_d * s2_down)
    pub inv_in_down: GpuBuf,       // [256] F32 (= 1.0 / input_scale_d)
}

pub enum Qwen4MixerWeights {
    Gdn(Qwen4GdnWeights),
    Qsa(Qwen4QsaWeights),
}

pub struct Qwen4LayerWeights {
    pub attn_hc: Qwen4HcWeights,
    pub mlp_hc: Qwen4HcWeights,
    pub ple: Option<Qwen4PleWeights>,
    pub mixer: Qwen4MixerWeights,
    pub moe: Qwen4Nvfp4MoeWeights,
}

pub struct Qwen4LoadedWeights {
    pub cfg: Qwen4Config,
    pub embed_tokens: GpuBuf, // [vocab, H] BF16
    pub lm_head: GpuBuf,      // [vocab, H] BF16
    pub final_hc_norm: GpuBuf,
    pub final_hc_down: GpuBuf,
    pub final_hc_up: GpuBuf,
    pub layers: Vec<Qwen4LayerWeights>,
    pub ple_table: Option<PleTable>,
}

impl Qwen4LoadedWeights {
    /// Returns `(total_gpu_weight_bytes, base_checkpoint_gpu_bytes, routed_moe_gpu_bytes)`.
    pub fn gpu_weight_breakdown(&self) -> (u64, u64, u64) {
        let head_and_emb = (self.embed_tokens.bytes
            + self.lm_head.bytes
            + self.final_hc_norm.bytes
            + self.final_hc_down.bytes
            + self.final_hc_up.bytes) as u64;
        let mut total = head_and_emb;
        let mut base = head_and_emb;
        let mut routed_moe = 0u64;
        for l in &self.layers {
            let hc_b = (l.attn_hc.hc_norm.bytes
                + l.attn_hc.down_inject.bytes
                + l.attn_hc.up.bytes
                + l.mlp_hc.hc_norm.bytes
                + l.mlp_hc.down_inject.bytes
                + l.mlp_hc.up.bytes) as u64;
            let ple_b = l.ple.as_ref().map_or(0u64, |p| {
                (p.key_proj.bytes
                    + p.value_proj.bytes
                    + p.norm_key.bytes
                    + p.norm_query.bytes
                    + p.norm_conv.bytes
                    + p.conv1d.bytes) as u64
            });
            let mix_b = match &l.mixer {
                Qwen4MixerWeights::Gdn(g) => {
                    (g.in_proj_all.bytes
                        + g.out_proj.bytes
                        + g.conv1d.bytes
                        + g.a_log.bytes
                        + g.dt_bias.bytes
                        + g.norm.bytes) as u64
                }
                Qwen4MixerWeights::Qsa(q) => {
                    (q.qkv_proj.bytes
                        + q.o_proj.bytes
                        + q.q_norm.bytes
                        + q.k_norm.bytes
                        + q.idx_qk_proj.bytes
                        + q.idx_q_norm.bytes
                        + q.idx_k_norm.bytes) as u64
                }
            };
            let moe_shared_b = (l.moe.in_proj_all.bytes + l.moe.shared_down.bytes) as u64;
            let moe_routed_base = (l.moe.w_gate.bytes
                + l.moe.s_gate.bytes
                + l.moe.s2_gate.bytes
                + l.moe.alpha_gate.bytes
                + l.moe.w_up.bytes
                + l.moe.s_up.bytes
                + l.moe.s2_up.bytes
                + l.moe.alpha_up.bytes
                + l.moe.u_ratio_gu.bytes
                + l.moe.inv_in_gu.bytes
                + l.moe.w_down.bytes
                + l.moe.s_down.bytes
                + l.moe.s2_down.bytes
                + l.moe.alpha_down.bytes
                + l.moe.inv_in_down.bytes) as u64;
            let moe_routed_dup = (l.moe.s_gate_swz.bytes
                + l.moe.s_up_swz.bytes
                + l.moe.w_gate_up.bytes
                + l.moe.s_gate_up_swz.bytes
                + l.moe.s_down_swz.bytes) as u64;
            let layer_routed = moe_routed_base + moe_routed_dup;
            routed_moe += layer_routed;
            base += hc_b + ple_b + mix_b + moe_shared_b + moe_routed_base;
            total += hc_b + ple_b + mix_b + moe_shared_b + layer_routed;
        }
        (total, base, routed_moe)
    }
}

struct MappedShard {
    _file: File,
    mmap: Mmap,
}

fn open_mmap(path: &Path) -> Result<MappedShard, String> {
    let f = File::open(path).map_err(|e| format!("open {:?}: {e}", path))?;
    let mmap = unsafe { Mmap::map(&f) }.map_err(|e| format!("mmap {:?}: {e}", path))?;
    Ok(MappedShard { _file: f, mmap })
}

fn upload_bytes(drv: &CudaDriver, stream: u64, data: &[u8]) -> Result<GpuBuf, String> {
    let buf = drv.alloc(data.len())?;
    drv.htod(buf.ptr, data, stream)?;
    Ok(buf)
}

fn get_tensor_bytes<'a>(
    shards: &'a [SafeTensors<'a>],
    loc: &HashMap<String, usize>,
    name: &str,
) -> Result<&'a [u8], String> {
    let &si = loc
        .get(name)
        .ok_or_else(|| format!("Qwen4 missing tensor '{name}'"))?;
    let view = shards[si]
        .tensor(name)
        .map_err(|e| format!("Qwen4 tensor '{name}' read error: {e}"))?;
    Ok(view.data())
}

fn upload_concat_padded(
    drv: &CudaDriver,
    stream: u64,
    slices: &[&[u8]],
    pad_bytes: usize,
) -> Result<GpuBuf, String> {
    let total: usize = slices.iter().map(|s| s.len()).sum::<usize>() + pad_bytes;
    let mut host = Vec::with_capacity(total);
    for s in slices {
        host.extend_from_slice(s);
    }
    if pad_bytes > 0 {
        host.resize(total, 0u8);
    }
    upload_bytes(drv, stream, &host)
}

fn upload_named(
    drv: &CudaDriver,
    stream: u64,
    shards: &[SafeTensors<'_>],
    loc: &HashMap<String, usize>,
    name: &str,
) -> Result<GpuBuf, String> {
    let b = get_tensor_bytes(shards, loc, name)?;
    upload_bytes(drv, stream, b)
}

fn read_i64_vec(
    shards: &[SafeTensors<'_>],
    loc: &HashMap<String, usize>,
    name: &str,
) -> Result<Vec<i64>, String> {
    let b = get_tensor_bytes(shards, loc, name)?;
    if b.len() % 8 != 0 {
        return Err(format!("Qwen4 tensor '{name}' byte len {} not multiple of 8", b.len()));
    }
    Ok(b.chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

fn swizzle_sf_128x4(dst: &mut [u8], src: &[u8], n: usize, k_sf: usize) {
    let n_pad = n.div_ceil(128) * 128;
    let k_pad = k_sf.div_ceil(4) * 4;
    let num_k_tiles = k_pad / 4;
    debug_assert_eq!(dst.len(), n_pad * k_pad);
    for m_idx in 0..n {
        let m_tile = m_idx >> 7;
        let outer_m = m_idx & 31;
        let inner_m = (m_idx >> 5) & 3;
        let row_src = &src[m_idx * k_sf..(m_idx + 1) * k_sf];
        let m_base = (m_tile * num_k_tiles) << 9;
        let m_off = (outer_m << 4) | (inner_m << 2);
        for (k_idx, &val) in row_src.iter().enumerate() {
            let k_tile = k_idx >> 2;
            let inner_k = k_idx & 3;
            dst[m_base + (k_tile << 9) + m_off + inner_k] = val;
        }
    }
}

struct PackedLayerExperts {
    w_gate: Vec<u8>,
    s_gate: Vec<u8>,
    s_gate_swz: Vec<u8>,
    s2_gate: Vec<u8>,
    alpha_gate: Vec<u8>,
    w_up: Vec<u8>,
    s_up: Vec<u8>,
    s_up_swz: Vec<u8>,
    s2_up: Vec<u8>,
    alpha_up: Vec<u8>,
    w_gate_up: Vec<u8>,
    s_gate_up_swz: Vec<u8>,
    u_ratio_gu: Vec<u8>,
    inv_in_gu: Vec<u8>,
    w_down: Vec<u8>,
    s_down: Vec<u8>,
    s_down_swz: Vec<u8>,
    s2_down: Vec<u8>,
    alpha_down: Vec<u8>,
    inv_in_down: Vec<u8>,
}

fn pack_layer_experts_host(
    path: &Path,
    layer_idx: usize,
    n_experts: usize,
    h: usize,
    inter: usize,
) -> Result<PackedLayerExperts, String> {
    let m = open_mmap(path)?;
    let st = SafeTensors::deserialize(&m.mmap)
        .map_err(|e| format!("deserialize {:?}: {e}", path))?;
    let gate_w_sz = inter * (h / 2);
    let gate_k_sf = h / 16;
    let gate_s_sz = inter * gate_k_sf;
    let gate_s_swz_sz = (inter.div_ceil(128) * 128) * (gate_k_sf.div_ceil(4) * 4);
    let down_w_sz = h * (inter / 2);
    let down_k_sf = inter / 16;
    let down_s_sz = h * down_k_sf;
    let down_s_swz_sz = (h.div_ceil(128) * 128) * (down_k_sf.div_ceil(4) * 4);

    let mut w_gate = vec![0u8; n_experts * gate_w_sz];
    let mut s_gate = vec![0u8; n_experts * gate_s_sz];
    let mut s_gate_swz = vec![0u8; n_experts * gate_s_swz_sz];
    let mut s2_gate = vec![0u8; n_experts * 4];
    let mut alpha_gate = vec![0u8; n_experts * 4];
    let mut w_up = vec![0u8; n_experts * gate_w_sz];
    let mut s_up = vec![0u8; n_experts * gate_s_sz];
    let mut s_up_swz = vec![0u8; n_experts * gate_s_swz_sz];
    let mut s2_up = vec![0u8; n_experts * 4];
    let mut alpha_up = vec![0u8; n_experts * 4];
    let gu_w_sz = 2 * gate_w_sz;
    let gu_s_swz_sz = ((2 * inter).div_ceil(128) * 128) * (gate_k_sf.div_ceil(4) * 4);
    let mut w_gate_up = vec![0u8; n_experts * gu_w_sz];
    let mut s_gate_up_swz = vec![0u8; n_experts * gu_s_swz_sz];
    let mut u_ratio_gu = vec![0u8; n_experts * 4];
    let mut s_gu_tmp = vec![0u8; 2 * gate_s_sz];
    let mut inv_in_gu = vec![0u8; n_experts * 4];
    let mut w_down = vec![0u8; n_experts * down_w_sz];
    let mut s_down = vec![0u8; n_experts * down_s_sz];
    let mut s_down_swz = vec![0u8; n_experts * down_s_swz_sz];
    let mut s2_down = vec![0u8; n_experts * 4];
    let mut alpha_down = vec![0u8; n_experts * 4];
    let mut inv_in_down = vec![0u8; n_experts * 4];

    for e in 0..n_experts {
        let pfx = format!("model.language_model.layers.{layer_idx}.mlp.experts.{e}");
        for (proj, wd, sd, swzd, s2d, ad, invd, wsz, ssz, swz_sz, n_dim, k_sf) in [
            ("gate_proj", &mut w_gate, &mut s_gate, &mut s_gate_swz, &mut s2_gate, &mut alpha_gate, Some(&mut inv_in_gu), gate_w_sz, gate_s_sz, gate_s_swz_sz, inter, gate_k_sf),
            ("up_proj", &mut w_up, &mut s_up, &mut s_up_swz, &mut s2_up, &mut alpha_up, None, gate_w_sz, gate_s_sz, gate_s_swz_sz, inter, gate_k_sf),
            ("down_proj", &mut w_down, &mut s_down, &mut s_down_swz, &mut s2_down, &mut alpha_down, Some(&mut inv_in_down), down_w_sz, down_s_sz, down_s_swz_sz, h, down_k_sf),
        ] {
            let w = st
                .tensor(&format!("{pfx}.{proj}.weight"))
                .map_err(|er| format!("missing {pfx}.{proj}.weight: {er}"))?
                .data();
            let s = st
                .tensor(&format!("{pfx}.{proj}.weight_scale"))
                .map_err(|er| format!("missing {pfx}.{proj}.weight_scale: {er}"))?
                .data();
            let s2 = st
                .tensor(&format!("{pfx}.{proj}.weight_scale_2"))
                .map_err(|er| format!("missing {pfx}.{proj}.weight_scale_2: {er}"))?
                .data();
            let ins = st
                .tensor(&format!("{pfx}.{proj}.input_scale"))
                .map_err(|er| format!("missing {pfx}.{proj}.input_scale: {er}"))?
                .data();
            if w.len() != wsz || s.len() != ssz || s2.len() != 4 || ins.len() != 4 {
                return Err(format!(
                    "expert shape mismatch L{layer_idx} E{e} {proj}: w={} s={} s2={} in={}",
                    w.len(),
                    s.len(),
                    s2.len(),
                    ins.len()
                ));
            }
            wd[e * wsz..(e + 1) * wsz].copy_from_slice(w);
            sd[e * ssz..(e + 1) * ssz].copy_from_slice(s);
            swizzle_sf_128x4(&mut swzd[e * swz_sz..(e + 1) * swz_sz], s, n_dim, k_sf);
            s2d[e * 4..(e + 1) * 4].copy_from_slice(s2);
            let s2_f = f32::from_le_bytes(s2.try_into().unwrap());
            let in_f = f32::from_le_bytes(ins.try_into().unwrap());
            ad[e * 4..(e + 1) * 4].copy_from_slice(&(in_f * s2_f).to_le_bytes());
            if let Some(id_buf) = invd {
                let inv_f = if in_f > 0.0 { 1.0 / in_f } else { 1.0 };
                id_buf[e * 4..(e + 1) * 4].copy_from_slice(&inv_f.to_le_bytes());
            }
        }
        // Pack fused [gate; up] per expert for 1-call CUTLASS NVFP4 grouped GEMM.
        let gu_w_dst = &mut w_gate_up[e * gu_w_sz..(e + 1) * gu_w_sz];
        gu_w_dst[..gate_w_sz].copy_from_slice(&w_gate[e * gate_w_sz..(e + 1) * gate_w_sz]);
        gu_w_dst[gate_w_sz..].copy_from_slice(&w_up[e * gate_w_sz..(e + 1) * gate_w_sz]);
        s_gu_tmp[..gate_s_sz].copy_from_slice(&s_gate[e * gate_s_sz..(e + 1) * gate_s_sz]);
        s_gu_tmp[gate_s_sz..].copy_from_slice(&s_up[e * gate_s_sz..(e + 1) * gate_s_sz]);
        swizzle_sf_128x4(
            &mut s_gate_up_swz[e * gu_s_swz_sz..(e + 1) * gu_s_swz_sz],
            &s_gu_tmp,
            2 * inter,
            gate_k_sf,
        );
        let ag = f32::from_le_bytes(alpha_gate[e * 4..(e + 1) * 4].try_into().unwrap());
        let au = f32::from_le_bytes(alpha_up[e * 4..(e + 1) * 4].try_into().unwrap());
        let ur = if ag.abs() > 1e-30 { au / ag } else { 1.0 };
        u_ratio_gu[e * 4..(e + 1) * 4].copy_from_slice(&ur.to_le_bytes());
    }
    Ok(PackedLayerExperts {
        w_gate,
        s_gate,
        s_gate_swz,
        s2_gate,
        alpha_gate,
        w_up,
        s_up,
        s_up_swz,
        s2_up,
        alpha_up,
        w_gate_up,
        s_gate_up_swz,
        u_ratio_gu,
        inv_in_gu,
        w_down,
        s_down,
        s_down_swz,
        s2_down,
        alpha_down,
        inv_in_down,
    })
}

pub fn default_ple_slab_dir(model_dir: &Path) -> PathBuf {
    let name = model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("qwen4");
    PathBuf::from(r"O:\ple_slabs").join(name)
}

pub fn load_qwen4_weights(
    model_dir: &Path,
    drv: &CudaDriver,
    stream: u64,
    ple_mode: PleMode,
    ple_slab_dir: Option<&Path>,
    lora_dir: Option<&Path>,
) -> Result<Qwen4LoadedWeights, String> {
    let t0 = Instant::now();
    if let Some(ld) = lora_dir {
        if ld.exists() {
            let adapter_cfg = ld.join("adapter_config.json");
            let adapter_st = ld.join("adapter_model.safetensors");
            if adapter_cfg.is_file() && adapter_st.is_file() {
                eprintln!(
                    "[aiko-infer][Qwen4] Note: --lora-dir {:?} detected (adapter folding pending exact target map; serving base checkpoint weights)",
                    ld
                );
            } else {
                return Err(format!(
                    "--lora-dir {:?} missing adapter_config.json or adapter_model.safetensors",
                    ld
                ));
            }
        } else {
            return Err(format!("--lora-dir {:?} does not exist", ld));
        }
    }
    let cfg = Qwen4Config::from_dir(model_dir)?;
    let tc = &cfg.text_config;
    let h = tc.hidden_size;
    let inter = tc.moe_intermediate_size;
    let n_experts = tc.num_experts;
    let n_layers = tc.num_hidden_layers;

    // 1. Mmap nonexpert shards.
    let mut nonexp_paths: Vec<PathBuf> = Vec::new();
    for i in 1..=16 {
        let p = model_dir.join(format!("nonexpert-{i:05}.safetensors"));
        if p.is_file() {
            nonexp_paths.push(p);
        }
    }
    if nonexp_paths.is_empty() {
        return Err(format!("no nonexpert-*.safetensors found in {:?}", model_dir));
    }
    let mapped_ne: Vec<MappedShard> = nonexp_paths
        .iter()
        .map(|p| open_mmap(p))
        .collect::<Result<Vec<_>, _>>()?;
    let ne_sts: Vec<SafeTensors<'_>> = mapped_ne
        .iter()
        .map(|m| SafeTensors::deserialize(&m.mmap).map_err(|e| format!("deserialize nonexpert: {e}")))
        .collect::<Result<Vec<_>, _>>()?;
    let mut loc: HashMap<String, usize> = HashMap::new();
    for (si, st) in ne_sts.iter().enumerate() {
        for k in st.names() {
            loc.insert(k.to_string(), si);
        }
    }

    // 2. Upload top-level weights.
    let embed_tokens = upload_named(drv, stream, &ne_sts, &loc, "model.language_model.embed_tokens.weight")?;
    let lm_head = upload_named(drv, stream, &ne_sts, &loc, "lm_head.weight")?;
    let final_hc_norm = upload_named(
        drv,
        stream,
        &ne_sts,
        &loc,
        "model.language_model.hyper_connection_mixer.hc_norm.weight",
    )?;
    let final_hc_down = upload_named(
        drv,
        stream,
        &ne_sts,
        &loc,
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
    )?;
    let final_hc_up = upload_named(
        drv,
        stream,
        &ne_sts,
        &loc,
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
    )?;

    // 3. Parallel host packing of NVFP4 experts across all 40 layers.
    let t_exp = Instant::now();
    let exp_paths: Vec<PathBuf> = (0..n_layers)
        .map(|l| model_dir.join(format!("experts-L{l:02}.safetensors")))
        .collect();
    let packed_experts: Vec<_> = exp_paths
        .par_iter()
        .enumerate()
        .map(|(l, p)| pack_layer_experts_host(p, l, n_experts, h, inter))
        .collect::<Result<Vec<_>, _>>()?;
    eprintln!(
        "[aiko-infer][Qwen4] Packed {n_layers}×{n_experts} NVFP4 experts on CPU in {:.2}s",
        t_exp.elapsed().as_secs_f64()
    );

    // 4. Upload per-layer non-expert + expert weights.
    let mut layers = Vec::with_capacity(n_layers);
    for (l, pe) in packed_experts.into_iter().enumerate() {
        let lp = format!("model.language_model.layers.{l}");
        let load_hc = |kind: &str| -> Result<Qwen4HcWeights, String> {
            let down_b = get_tensor_bytes(&ne_sts, &loc, &format!("{lp}.{kind}.input_mix_weight_down.weight"))?;
            let inject_b = get_tensor_bytes(&ne_sts, &loc, &format!("{lp}.{kind}.block_inject_weight.weight"))?;
            Ok(Qwen4HcWeights {
                hc_norm: upload_named(drv, stream, &ne_sts, &loc, &format!("{lp}.{kind}.hc_norm.weight"))?,
                down_inject: upload_concat_padded(drv, stream, &[down_b, inject_b], 0)?,
                up: upload_named(
                    drv,
                    stream,
                    &ne_sts,
                    &loc,
                    &format!("{lp}.{kind}.input_mix_weight_up.weight"),
                )?,
            })
        };
        let attn_hc = load_hc("attn_hyper_connection")?;
        let mlp_hc = load_hc("mlp_hyper_connection")?;
        let ple = if tc.is_ple_layer(l) {
            Some(Qwen4PleWeights {
                key_proj: upload_named(drv, stream, &ne_sts, &loc, &format!("{lp}.ple.key_proj.weight"))?,
                value_proj: upload_named(drv, stream, &ne_sts, &loc, &format!("{lp}.ple.value_proj.weight"))?,
                norm_key: upload_named(drv, stream, &ne_sts, &loc, &format!("{lp}.ple.norm_key.weight"))?,
                norm_query: upload_named(drv, stream, &ne_sts, &loc, &format!("{lp}.ple.norm_query.weight"))?,
                norm_conv: upload_named(drv, stream, &ne_sts, &loc, &format!("{lp}.ple.norm_conv.weight"))?,
                conv1d: upload_named(drv, stream, &ne_sts, &loc, &format!("{lp}.ple.conv1d.weight"))?,
            })
        } else {
            None
        };
        let mixer = if tc.is_linear_attn(l) {
            let qkv_b = get_tensor_bytes(&ne_sts, &loc, &format!("{lp}.linear_attn.in_proj_qkv.weight"))?;
            let z_b = get_tensor_bytes(&ne_sts, &loc, &format!("{lp}.linear_attn.in_proj_z.weight"))?;
            let a_b = get_tensor_bytes(&ne_sts, &loc, &format!("{lp}.linear_attn.in_proj_a.weight"))?;
            let b_b = get_tensor_bytes(&ne_sts, &loc, &format!("{lp}.linear_attn.in_proj_b.weight"))?;
            Qwen4MixerWeights::Gdn(Qwen4GdnWeights {
                in_proj_all: upload_concat_padded(drv, stream, &[qkv_b, z_b, a_b, b_b], 0)?,
                out_proj: upload_named(drv, stream, &ne_sts, &loc, &format!("{lp}.linear_attn.out_proj.weight"))?,
                conv1d: upload_named(drv, stream, &ne_sts, &loc, &format!("{lp}.linear_attn.conv1d.weight"))?,
                a_log: upload_named(drv, stream, &ne_sts, &loc, &format!("{lp}.linear_attn.A_log"))?,
                dt_bias: upload_named(drv, stream, &ne_sts, &loc, &format!("{lp}.linear_attn.dt_bias"))?,
                norm: upload_named(drv, stream, &ne_sts, &loc, &format!("{lp}.linear_attn.norm.weight"))?,
            })
        } else {
            let q_b = get_tensor_bytes(&ne_sts, &loc, &format!("{lp}.self_attn.q_proj.weight"))?;
            let k_b = get_tensor_bytes(&ne_sts, &loc, &format!("{lp}.self_attn.k_proj.weight"))?;
            let v_b = get_tensor_bytes(&ne_sts, &loc, &format!("{lp}.self_attn.v_proj.weight"))?;
            Qwen4MixerWeights::Qsa(Qwen4QsaWeights {
                qkv_proj: upload_concat_padded(drv, stream, &[q_b, k_b, v_b], 0)?,
                o_proj: upload_named(drv, stream, &ne_sts, &loc, &format!("{lp}.self_attn.o_proj.weight"))?,
                q_norm: upload_named(drv, stream, &ne_sts, &loc, &format!("{lp}.self_attn.q_norm.weight"))?,
                k_norm: upload_named(drv, stream, &ne_sts, &loc, &format!("{lp}.self_attn.k_norm.weight"))?,
                idx_qk_proj: upload_named(
                    drv,
                    stream,
                    &ne_sts,
                    &loc,
                    &format!("{lp}.self_attn.indexer.index_qk_proj.weight"),
                )?,
                idx_q_norm: upload_named(
                    drv,
                    stream,
                    &ne_sts,
                    &loc,
                    &format!("{lp}.self_attn.indexer.q_layernorm.weight"),
                )?,
                idx_k_norm: upload_named(
                    drv,
                    stream,
                    &ne_sts,
                    &loc,
                    &format!("{lp}.self_attn.indexer.k_layernorm.weight"),
                )?,
            })
        };
        let r_b = get_tensor_bytes(&ne_sts, &loc, &format!("{lp}.mlp.gate.weight"))?;
        let sg_b = get_tensor_bytes(&ne_sts, &loc, &format!("{lp}.mlp.shared_expert.gate_proj.weight"))?;
        let su_b = get_tensor_bytes(&ne_sts, &loc, &format!("{lp}.mlp.shared_expert.up_proj.weight"))?;
        let sgl_b = get_tensor_bytes(&ne_sts, &loc, &format!("{lp}.mlp.shared_expert_gate.weight"))?;
        let moe = Qwen4Nvfp4MoeWeights {
            // Pad 7 rows so output stride (256 + 512 + 512 + 1 + 7 = 1288) is 8-row Tensor-Core aligned!
            in_proj_all: upload_concat_padded(drv, stream, &[r_b, sg_b, su_b, sgl_b], 7 * h * 2)?,
            shared_down: upload_named(drv, stream, &ne_sts, &loc, &format!("{lp}.mlp.shared_expert.down_proj.weight"))?,
            w_gate: upload_bytes(drv, stream, &pe.w_gate)?,
            s_gate: upload_bytes(drv, stream, &pe.s_gate)?,
            s_gate_swz: upload_bytes(drv, stream, &pe.s_gate_swz)?,
            s2_gate: upload_bytes(drv, stream, &pe.s2_gate)?,
            alpha_gate: upload_bytes(drv, stream, &pe.alpha_gate)?,
            w_up: upload_bytes(drv, stream, &pe.w_up)?,
            s_up: upload_bytes(drv, stream, &pe.s_up)?,
            s_up_swz: upload_bytes(drv, stream, &pe.s_up_swz)?,
            s2_up: upload_bytes(drv, stream, &pe.s2_up)?,
            alpha_up: upload_bytes(drv, stream, &pe.alpha_up)?,
            w_gate_up: upload_bytes(drv, stream, &pe.w_gate_up)?,
            s_gate_up_swz: upload_bytes(drv, stream, &pe.s_gate_up_swz)?,
            u_ratio_gu: upload_bytes(drv, stream, &pe.u_ratio_gu)?,
            inv_in_gu: upload_bytes(drv, stream, &pe.inv_in_gu)?,
            w_down: upload_bytes(drv, stream, &pe.w_down)?,
            s_down: upload_bytes(drv, stream, &pe.s_down)?,
            s_down_swz: upload_bytes(drv, stream, &pe.s_down_swz)?,
            s2_down: upload_bytes(drv, stream, &pe.s2_down)?,
            alpha_down: upload_bytes(drv, stream, &pe.alpha_down)?,
            inv_in_down: upload_bytes(drv, stream, &pe.inv_in_down)?,
        };
        layers.push(Qwen4LayerWeights {
            attn_hc,
            mlp_hc,
            ple,
            mixer,
            moe,
        });
    }
    drv.sync_stream(stream)?;

    // 5. Load PLE hash constants & open Optane/RAM PLE table (40.96 GB slab).
    let ple_table = if tc.ple_layer_ids.is_empty() {
        None
    } else {
        let mult_v = read_i64_vec(
            &ne_sts,
            &loc,
            "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
        )?;
        let off_v = read_i64_vec(
            &ne_sts,
            &loc,
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
        )?;
        let voc_v = read_i64_vec(
            &ne_sts,
            &loc,
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
        )?;
        if mult_v.len() != PLE_NGRAM_SIZE || off_v.len() != PLE_N_HEADS || voc_v.len() != PLE_N_HEADS {
            return Err("unexpected PLE hash constant lengths".to_string());
        }
        let mut mult = [0u64; PLE_NGRAM_SIZE];
        let mut offset = [0u64; PLE_N_HEADS];
        let mut vocab = [0u64; PLE_N_HEADS];
        for i in 0..PLE_NGRAM_SIZE {
            mult[i] = mult_v[i] as u64;
        }
        for i in 0..PLE_N_HEADS {
            offset[i] = off_v[i] as u64;
            vocab[i] = voc_v[i] as u64;
        }
        let total_rows = offset[PLE_N_HEADS - 1] + vocab[PLE_N_HEADS - 1];
        let eos_id = std::fs::read_to_string(model_dir.join("config.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .and_then(|v| {
                v.get("text_config")
                    .and_then(|tc| tc.get("eos_token_id"))
                    .and_then(|x| x.as_i64())
            })
            .unwrap_or(248_044);
        let consts = PleHashConsts {
            mult,
            vocab,
            offset,
            eos_token_id: eos_id,
            total_rows,
        };
        let slab_dir = ple_slab_dir
            .map(PathBuf::from)
            .unwrap_or_else(|| default_ple_slab_dir(model_dir));
        let slab_path = ensure_ple_slab(model_dir, &slab_dir, total_rows)?;
        let cache_mb: usize = std::env::var("AIKO_PLE_CACHE_MB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4096);
        Some(PleTable::open(consts, &slab_path, ple_mode, cache_mb)?)
    };

    eprintln!(
        "[aiko-infer][Qwen4] Loaded {:?} ({n_layers} layers, PLE={}) in {:.2}s",
        model_dir,
        ple_table.as_ref().map(|t| t.mode.as_str()).unwrap_or("none"),
        t0.elapsed().as_secs_f64()
    );
    Ok(Qwen4LoadedWeights {
        cfg,
        embed_tokens,
        lm_head,
        final_hc_norm,
        final_hc_down,
        final_hc_up,
        layers,
        ple_table,
    })
}
