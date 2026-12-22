//! Activation, covariance, think-mean, and heal Gram/delta capture hooks.
//!
//! Faithful pure-Rust port of `vllm/models/mistral/mistral_large5/nvidia/model.py:816-1365`:
//! - `VLLM_ML5_CAPTURE_COV_PATH` (`.reset` / `.save` -> `C.<blk>` [H, H] F32, `meta.tokens` I64)
//! - `VLLM_ML5_CAPTURE_THINK_MEAN_PATH` (`.reset` / `.save` / `.mask` -> `M.<blk>` [H] F64, `meta.tokens` I64)
//! - `VLLM_ML5_HEAL_CAPTURE_DIR` + `VLLM_ML5_HEAL_CAPTURE_ROLE` (`stock`|`strip`)
//!   + `VLLM_ML5_HEAL_CAPTURE_B39`, `VLLM_ML5_HEAL_JOINT`, `VLLM_ML5_HEAL_BLOCK_START`/`END`
//!     -> `stock_deltas*.safetensors`, `strip_stats*.safetensors`, `b39_capture.safetensors`.
//!
//! Zero overhead when env vars are unset (checked once at prefill entry).

use crate::abliteration::{bf16_bits_to_f32, f32_to_bf16_bits};
use memmap2::Mmap;
use safetensors::tensor::{serialize_to_file, TensorView};
use safetensors::{Dtype, SafeTensors};
use std::collections::HashMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn stream_read_weights(read_logit: &[f32]) -> Vec<f32> {
    let mut w: Vec<f32> = read_logit.iter().map(|&x| sigmoid(x)).collect();
    let s: f32 = w.iter().sum::<f32>().max(1e-8);
    for v in &mut w {
        *v /= s;
    }
    w
}

pub fn retention_vec(ret_logit: &[f32], max_forget: f32) -> Vec<f32> {
    ret_logit
        .iter()
        .map(|&x| 1.0 - max_forget * sigmoid(-x))
        .collect()
}

pub fn write_vec(write_logit: &[f32]) -> Vec<f32> {
    write_logit.iter().map(|&x| 2.0 * sigmoid(x)).collect()
}

#[derive(Default)]
pub struct CaptureState {
    // Covariance hook
    cov_accum: HashMap<usize, Vec<f64>>,
    cov_tokens: i64,
    // Think-mean hook
    think_active: bool,
    think_sum: HashMap<usize, Vec<f64>>,
    think_tokens: i64,
    // Heal hook
    heal_active: bool,
    heal_seq_lens: Vec<i64>,
    heal_stock_d: HashMap<usize, Vec<Vec<u16>>>, // BF16 [T_cur, H] chunks per block
    heal_loaded_stock: HashMap<usize, (Vec<f32>, usize)>, // flat [N, H] F32 + cols
    heal_expected_tokens: i64,
    heal_offset: usize,
    heal_g: HashMap<usize, (Vec<f64>, usize)>, // flat [D, D] F64 + D
    heal_r: HashMap<usize, (Vec<f64>, usize, usize)>, // flat [H, D] F64 + H + D
    heal_role_id: HashMap<usize, i64>,
    heal_b39_x: Vec<Vec<u16>>,
    heal_b39_h: Vec<Vec<u16>>,
    heal_b39_keep: Vec<i64>,
    heal_b39_alpha: Option<f32>,
    heal_b39_dim_x: usize,
    // Per-step transient buffers
    pub pre_streams: HashMap<usize, Vec<u16>>,
    pub heal_moe_inputs: HashMap<usize, (Vec<u16>, usize)>,
    pub heal_attn_inputs: HashMap<usize, (Vec<u16>, usize)>,
    pub heal_b39_x_cur: Option<(Vec<u16>, usize)>,
}

pub struct StepCaptureCfg {
    pub cov_path: Option<String>,
    pub think_path: Option<String>,
    pub cap_b_end: usize,
    pub think_mask: Option<Vec<bool>>,
    pub heal_dir: Option<String>,
    pub heal_role: String,
    pub heal_b39: bool,
    pub heal_joint: bool,
    pub heal_b_start: usize,
    pub heal_b_end: usize,
    pub do_cov: bool,
    pub do_think: bool,
    pub do_heal: bool,
}

impl StepCaptureCfg {
    #[inline]
    pub fn any_env_set() -> bool {
        let non_empty = |k: &str| {
            std::env::var(k)
                .ok()
                .is_some_and(|v| !v.trim().is_empty())
        };
        non_empty("VLLM_ML5_CAPTURE_COV_PATH")
            || non_empty("VLLM_ML5_CAPTURE_THINK_MEAN_PATH")
            || non_empty("VLLM_ML5_HEAL_CAPTURE_DIR")
    }

    pub fn any_active(&self) -> bool {
        self.do_cov || self.do_think || self.do_heal
    }
}

type StockDeltaMap = HashMap<usize, (Vec<f32>, usize)>;

fn load_stock_deltas_file(path: &Path) -> Result<(StockDeltaMap, i64), String> {
    let f = File::open(path).map_err(|e| format!("open stock deltas {:?}: {e}", path))?;
    let mmap = unsafe { Mmap::map(&f).map_err(|e| format!("mmap stock deltas: {e}"))? };
    let st = SafeTensors::deserialize(&mmap[..]).map_err(|e| format!("parse stock deltas: {e}"))?;
    let mut out = HashMap::new();
    let mut expected = 0i64;
    for name in st.names() {
        let v = st.tensor(name).map_err(|e| e.to_string())?;
        if let Some(rest) = name.strip_prefix("D.") {
            if let Ok(bi) = rest.parse::<usize>() {
                let shape = v.shape();
                let cols = shape.get(1).copied().unwrap_or(0);
                let data = v.data();
                let fvals: Vec<f32> = match v.dtype() {
                    Dtype::BF16 => data
                        .chunks_exact(2)
                        .map(|c| bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
                        .collect(),
                    Dtype::F32 => data
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect(),
                    other => return Err(format!("unexpected D.{bi} dtype {other:?}")),
                };
                out.insert(bi, (fvals, cols));
            }
        } else if name == "meta.seq_lens" {
            for c in v.data().chunks_exact(8) {
                expected += i64::from_le_bytes(c.try_into().unwrap());
            }
        }
    }
    Ok((out, expected))
}

fn f32_vec_bytes(v: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 4);
    for &x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}

fn f64_vec_bytes(v: &[f64]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 8);
    for &x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}

fn i64_vec_bytes(v: &[i64]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 8);
    for &x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}

fn u16_vec_bytes(v: &[u16]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 2);
    for &x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}

fn save_cov_file(path: &str, accum: &HashMap<usize, Vec<f64>>, tokens: i64, dim: usize) -> Result<(), String> {
    let denom = tokens.max(1) as f64;
    let mut bufs: Vec<(String, Vec<usize>, Dtype, Vec<u8>)> = Vec::with_capacity(accum.len() + 1);
    let mut keys: Vec<usize> = accum.keys().copied().collect();
    keys.sort_unstable();
    for k in keys {
        let g = &accum[&k];
        let f32_v: Vec<f32> = g.iter().map(|&x| (x / denom) as f32).collect();
        bufs.push((format!("C.{k}"), vec![dim, dim], Dtype::F32, f32_vec_bytes(&f32_v)));
    }
    bufs.push(("meta.tokens".into(), vec![1], Dtype::I64, i64_vec_bytes(&[tokens])));
    let p = Path::new(path);
    if let Some(parent) = p.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let views: Vec<(String, TensorView<'_>)> = bufs
        .iter()
        .map(|(n, sh, dt, b)| (n.clone(), TensorView::new(*dt, sh.clone(), b).unwrap()))
        .collect();
    serialize_to_file(views, &None, p).map_err(|e| format!("save cov {path}: {e}"))?;
    eprintln!("[aiko-infer] ML5 capture cov saved: {path} (blocks={}, tokens={tokens})", accum.len());
    Ok(())
}

fn save_think_file(path: &str, sum: &HashMap<usize, Vec<f64>>, tokens: i64, dim: usize) -> Result<(), String> {
    let denom = tokens.max(1) as f64;
    let mut bufs: Vec<(String, Vec<usize>, Dtype, Vec<u8>)> = Vec::with_capacity(sum.len() + 1);
    let mut keys: Vec<usize> = sum.keys().copied().collect();
    keys.sort_unstable();
    for k in keys {
        let v = &sum[&k];
        let mean: Vec<f64> = v.iter().map(|&x| x / denom).collect();
        bufs.push((format!("M.{k}"), vec![dim], Dtype::F64, f64_vec_bytes(&mean)));
    }
    bufs.push(("meta.tokens".into(), vec![1], Dtype::I64, i64_vec_bytes(&[tokens])));
    let p = Path::new(path);
    if let Some(parent) = p.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let views: Vec<(String, TensorView<'_>)> = bufs
        .iter()
        .map(|(n, sh, dt, b)| (n.clone(), TensorView::new(*dt, sh.clone(), b).unwrap()))
        .collect();
    serialize_to_file(views, &None, p).map_err(|e| format!("save think mean {path}: {e}"))?;
    eprintln!("[aiko-infer] ML5 capture think mean saved: {path} (blocks={}, tokens={tokens})", sum.len());
    Ok(())
}

impl CaptureState {
    /// Inspect env vars & `.reset`/`.save`/`.mask` sentinels at the start of a prefill call.
    pub fn begin_step(&mut self, tokens: &[u32], dim: usize) -> Option<StepCaptureCfg> {
        let num_tokens = tokens.len();
        if num_tokens <= 8 || !StepCaptureCfg::any_env_set() {
            return None;
        }
        let cap_b_end = std::env::var("VLLM_ML5_CAPTURE_BLOCK_END")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(35);

        let cov_path = std::env::var("VLLM_ML5_CAPTURE_COV_PATH")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let mut do_cov = false;
        if let Some(ref cp) = cov_path {
            let rflag = format!("{cp}.reset");
            if Path::new(&rflag).exists() {
                self.cov_accum.clear();
                self.cov_tokens = 0;
                let _ = fs::remove_file(&rflag);
            }
            do_cov = true;
        }

        let think_path = std::env::var("VLLM_ML5_CAPTURE_THINK_MEAN_PATH")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let mut do_think = false;
        let mut think_mask: Option<Vec<bool>> = None;
        if let Some(ref tp) = think_path {
            let rflag = format!("{tp}.reset");
            let sflag = format!("{tp}.save");
            let mflag = format!("{tp}.mask");
            if Path::new(&rflag).exists() {
                self.think_sum.clear();
                self.think_tokens = 0;
                self.think_active = true;
                let _ = fs::remove_file(&rflag);
                let _ = fs::remove_file(&mflag);
            } else if Path::new(&sflag).exists() {
                if let Err(e) = save_think_file(tp, &self.think_sum, self.think_tokens, dim) {
                    eprintln!("[aiko-infer] {e}");
                }
                self.think_active = false;
                let _ = fs::remove_file(&sflag);
            } else if self.think_active {
                let mlist = if Path::new(&mflag).exists() {
                    let raw = fs::read_to_string(&mflag).unwrap_or_default();
                    let _ = fs::remove_file(&mflag);
                    let parsed: Vec<bool> = serde_json::from_str::<Vec<serde_json::Value>>(&raw)
                        .unwrap_or_default()
                        .into_iter()
                        .map(|v| v.as_bool().unwrap_or_else(|| v.as_i64().unwrap_or(0) != 0))
                        .collect();
                    if parsed.len() == num_tokens {
                        Some(parsed)
                    } else {
                        None
                    }
                } else {
                    let mut m = vec![false; num_tokens];
                    let mut in_think = false;
                    for (i, &tid) in tokens.iter().enumerate() {
                        if tid == 34 {
                            in_think = true;
                            continue;
                        }
                        if tid == 35 {
                            in_think = false;
                            continue;
                        }
                        if in_think {
                            m[i] = true;
                        }
                    }
                    Some(m)
                };
                if let Some(m) = mlist {
                    let cnt = m.iter().filter(|&&b| b).count() as i64;
                    if cnt > 0 {
                        self.think_tokens += cnt;
                        think_mask = Some(m);
                        do_think = true;
                    }
                }
            }
        }

        let heal_dir = std::env::var("VLLM_ML5_HEAL_CAPTURE_DIR")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let heal_role = std::env::var("VLLM_ML5_HEAL_CAPTURE_ROLE")
            .unwrap_or_default()
            .trim()
            .to_string();
        let heal_b39 = std::env::var("VLLM_ML5_HEAL_CAPTURE_B39")
            .unwrap_or_default()
            .trim()
            == "1";
        let heal_joint = std::env::var("VLLM_ML5_HEAL_JOINT")
            .unwrap_or_default()
            .trim()
            == "1";
        let heal_b_start = std::env::var("VLLM_ML5_HEAL_BLOCK_START")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(8);
        let heal_b_end = std::env::var("VLLM_ML5_HEAL_BLOCK_END")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(if heal_joint { 39 } else { 37 });
        let mut do_heal = false;
        if let Some(ref hd) = heal_dir {
            if heal_role == "stock" || heal_role == "strip" {
                let rflag = PathBuf::from(hd).join(format!("{heal_role}.reset"));
                let sflag = PathBuf::from(hd).join(format!("{heal_role}.save"));
                if rflag.exists() {
                    self.heal_stock_d.clear();
                    self.heal_seq_lens.clear();
                    self.heal_g.clear();
                    self.heal_r.clear();
                    self.heal_role_id.clear();
                    self.heal_loaded_stock.clear();
                    self.heal_offset = 0;
                    self.heal_expected_tokens = 0;
                    self.heal_b39_x.clear();
                    self.heal_b39_h.clear();
                    self.heal_b39_keep.clear();
                    self.heal_b39_alpha = None;
                    if heal_role == "strip" && !heal_b39 {
                        let fname = if heal_joint {
                            "stock_deltas_raw.safetensors"
                        } else {
                            "stock_deltas.safetensors"
                        };
                        match load_stock_deltas_file(&PathBuf::from(hd).join(fname)) {
                            Ok((dmap, exp)) => {
                                eprintln!(
                                    "[aiko-infer] ML5 heal capture (strip, joint={heal_joint}): loaded {fname} ({} blocks, {exp} tokens)",
                                    dmap.len()
                                );
                                self.heal_loaded_stock = dmap;
                                self.heal_expected_tokens = exp;
                            }
                            Err(e) => eprintln!("[aiko-infer] {e}"),
                        }
                    }
                    self.heal_active = true;
                    let _ = fs::remove_file(&rflag);
                } else if sflag.exists() {
                    if let Err(e) = self.save_heal(hd, &heal_role, heal_b39, heal_joint, heal_b_start, heal_b_end, dim) {
                        eprintln!("[aiko-infer] {e}");
                    }
                    self.heal_active = false;
                    let _ = fs::remove_file(&sflag);
                } else {
                    do_heal = self.heal_active;
                }
            }
        }
        self.pre_streams.clear();
        self.heal_moe_inputs.clear();
        self.heal_attn_inputs.clear();
        self.heal_b39_x_cur = None;

        Some(StepCaptureCfg {
            cov_path,
            think_path,
            cap_b_end,
            think_mask,
            heal_dir,
            heal_role,
            heal_b39,
            heal_joint,
            heal_b_start,
            heal_b_end,
            do_cov,
            do_think,
            do_heal,
        })
    }

    /// Record covariance / think-mean / heal delta at the end of a logical block `lidx`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_block_end(
        &mut self,
        cfg: &StepCaptureCfg,
        lidx: usize,
        m: usize,
        ns: usize,
        dim: usize,
        post_streams_bf16: &[u16],
        w_read: &[f32],
        ret_tot: &[f32],
        alpha_ffn: f32,
        alpha_attn: f32,
        has_moe: bool,
    ) {
        let need_cov = cfg.do_cov && (8..=cfg.cap_b_end).contains(&lidx);
        let need_think = cfg.do_think && (8..=cfg.cap_b_end).contains(&lidx);
        let need_heal = cfg.do_heal
            && (cfg.heal_b_start..=cfg.heal_b_end).contains(&lidx)
            && !(cfg.heal_role == "strip" && cfg.heal_b39);
        if !need_cov && !need_think && !need_heal {
            return;
        }
        if need_cov || need_think {
            let mut h = vec![0f32; m * dim];
            for t in 0..m {
                let s_base = t * ns * dim;
                let h_base = t * dim;
                for (s, &ws) in w_read.iter().enumerate().take(ns) {
                    let off = s_base + s * dim;
                    for d in 0..dim {
                        h[h_base + d] += bf16_bits_to_f32(post_streams_bf16[off + d]) * ws;
                    }
                }
            }
            if need_think {
                if let Some(ref mask) = cfg.think_mask {
                    let acc = self
                        .think_sum
                        .entry(lidx)
                        .or_insert_with(|| vec![0f64; dim]);
                    for (t, &keep) in mask.iter().enumerate().take(m) {
                        if !keep {
                            continue;
                        }
                        let hb = t * dim;
                        for d in 0..dim {
                            acc[d] += h[hb + d] as f64;
                        }
                    }
                }
            }
            if need_cov {
                let acc = self
                    .cov_accum
                    .entry(lidx)
                    .or_insert_with(|| vec![0f64; dim * dim]);
                for t in 0..m {
                    let hr = &h[t * dim..(t + 1) * dim];
                    for r in 0..dim {
                        let vr = hr[r] as f64;
                        let ar = &mut acc[r * dim..(r + 1) * dim];
                        for c in 0..dim {
                            ar[c] += vr * (hr[c] as f64);
                        }
                    }
                }
            }
        }
        if need_heal {
            if let Some(pre) = self.pre_streams.remove(&lidx) {
                let mut delta_h_raw = vec![0f32; m * dim];
                for t in 0..m {
                    let s_base = t * ns * dim;
                    let h_base = t * dim;
                    for s in 0..ns {
                        let ws = w_read[s];
                        let rs = ret_tot[s];
                        let off = s_base + s * dim;
                        for d in 0..dim {
                            let post_v = bf16_bits_to_f32(post_streams_bf16[off + d]);
                            let pre_v = bf16_bits_to_f32(pre[off + d]);
                            delta_h_raw[h_base + d] += (post_v - pre_v * rs) * ws;
                        }
                    }
                }
                if cfg.heal_role == "stock" {
                    let store: Vec<u16> = delta_h_raw
                        .iter()
                        .map(|&v| {
                            let sv = if cfg.heal_joint { v } else { v / alpha_ffn };
                            f32_to_bf16_bits(sv)
                        })
                        .collect();
                    self.heal_stock_d.entry(lidx).or_default().push(store);
                } else if cfg.heal_role == "strip" {
                    let moe_in = self.heal_moe_inputs.remove(&lidx);
                    let attn_in = self.heal_attn_inputs.remove(&lidx);
                    let Some((d_stock_flat, _)) = self.heal_loaded_stock.get(&lidx) else {
                        return;
                    };
                    let d_start = self.heal_offset * dim;
                    if d_start + m * dim > d_stock_flat.len() {
                        return;
                    }
                    let d_slice = &d_stock_flat[d_start..d_start + m * dim];
                    let (z_rows, z_dim, err_rows, mode_id): (Vec<f64>, usize, Vec<f64>, i64) =
                        if cfg.heal_joint {
                            match (moe_in, attn_in) {
                                (Some((xm, dm)), Some((xa, da))) => {
                                    let zd = dm + da;
                                    let mut z = vec![0f64; m * zd];
                                    for t in 0..m {
                                        for c in 0..dm {
                                            z[t * zd + c] =
                                                (bf16_bits_to_f32(xm[t * dm + c]) * alpha_ffn) as f64;
                                        }
                                        for c in 0..da {
                                            z[t * zd + dm + c] =
                                                (bf16_bits_to_f32(xa[t * da + c]) * alpha_attn) as f64;
                                        }
                                    }
                                    let err: Vec<f64> = (0..m * dim)
                                        .map(|i| (d_slice[i] - delta_h_raw[i]) as f64)
                                        .collect();
                                    (z, zd, err, 2)
                                }
                                (Some((xm, dm)), None) => {
                                    let z: Vec<f64> = xm
                                        .iter()
                                        .map(|&b| (bf16_bits_to_f32(b) * alpha_ffn) as f64)
                                        .collect();
                                    let err: Vec<f64> = (0..m * dim)
                                        .map(|i| (d_slice[i] - delta_h_raw[i]) as f64)
                                        .collect();
                                    (z, dm, err, 0)
                                }
                                (None, Some((xa, da))) => {
                                    let z: Vec<f64> = xa
                                        .iter()
                                        .map(|&b| (bf16_bits_to_f32(b) * alpha_attn) as f64)
                                        .collect();
                                    let err: Vec<f64> = (0..m * dim)
                                        .map(|i| (d_slice[i] - delta_h_raw[i]) as f64)
                                        .collect();
                                    (z, da, err, 1)
                                }
                                (None, None) => return,
                            }
                        } else if let Some((x_in, dx)) = moe_in.or(attn_in) {
                            let z: Vec<f64> =
                                x_in.iter().map(|&b| bf16_bits_to_f32(b) as f64).collect();
                            let err: Vec<f64> = (0..m * dim)
                                .map(|i| (d_slice[i] - delta_h_raw[i] / alpha_ffn) as f64)
                                .collect();
                            (z, dx, err, if has_moe { 0 } else { 1 })
                        } else {
                            return;
                        };
                    let (g_buf, _) = self
                        .heal_g
                        .entry(lidx)
                        .or_insert_with(|| (vec![0f64; z_dim * z_dim], z_dim));
                    let (r_buf, _, _) = self
                        .heal_r
                        .entry(lidx)
                        .or_insert_with(|| (vec![0f64; dim * z_dim], dim, z_dim));
                    self.heal_role_id.entry(lidx).or_insert(mode_id);
                    for t in 0..m {
                        let zr = &z_rows[t * z_dim..(t + 1) * z_dim];
                        let er = &err_rows[t * dim..(t + 1) * dim];
                        for a in 0..z_dim {
                            let va = zr[a];
                            let ga = &mut g_buf[a * z_dim..(a + 1) * z_dim];
                            for b in 0..z_dim {
                                ga[b] += va * zr[b];
                            }
                        }
                        for r in 0..dim {
                            let vr = er[r];
                            let ra = &mut r_buf[r * z_dim..(r + 1) * z_dim];
                            for c in 0..z_dim {
                                ra[c] += vr * zr[c];
                            }
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn end_step(
        &mut self,
        cfg: &StepCaptureCfg,
        m: usize,
        ns: usize,
        dim: usize,
        final_streams_bf16: Option<&[u16]>,
        readout_logit: &[f32],
        b39_alpha: Option<f32>,
    ) {
        if cfg.do_heal {
            self.heal_seq_lens.push(m as i64);
            if cfg.heal_role == "strip" && cfg.heal_b39 {
                if let (Some((x_cur, dx)), Some(fs)) = (self.heal_b39_x_cur.take(), final_streams_bf16) {
                    let k_keep = m.min(64);
                    let x_slice = x_cur[(m - k_keep) * dx..m * dx].to_vec();
                    let w_ro: Vec<f32> = readout_logit.iter().map(|&x| sigmoid(x)).collect();
                    let mut h_slice = Vec::with_capacity(k_keep * dim);
                    for t in (m - k_keep)..m {
                        let sb = t * ns * dim;
                        for d in 0..dim {
                            let mut acc = 0f32;
                            for s in 0..ns {
                                acc += bf16_bits_to_f32(fs[sb + s * dim + d]) * w_ro[s];
                            }
                            h_slice.push(f32_to_bf16_bits(acc));
                        }
                    }
                    self.heal_b39_dim_x = dx;
                    self.heal_b39_x.push(x_slice);
                    self.heal_b39_h.push(h_slice);
                    self.heal_b39_keep.push(k_keep as i64);
                    if self.heal_b39_alpha.is_none() {
                        self.heal_b39_alpha = b39_alpha;
                    }
                }
            } else if cfg.heal_role == "strip" {
                self.heal_offset += m;
            }
        }
        if cfg.do_cov {
            self.cov_tokens += m as i64;
            if let Some(ref cp) = cfg.cov_path {
                let sflag = format!("{cp}.save");
                if Path::new(&sflag).exists() {
                    if let Err(e) = save_cov_file(cp, &self.cov_accum, self.cov_tokens, dim) {
                        eprintln!("[aiko-infer] {e}");
                    }
                    let _ = fs::remove_file(&sflag);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn save_heal(
        &self,
        heal_dir: &str,
        role: &str,
        capture_b39: bool,
        joint: bool,
        b_start: usize,
        b_end: usize,
        dim: usize,
    ) -> Result<(), String> {
        fs::create_dir_all(heal_dir).map_err(|e| format!("mkdir {heal_dir}: {e}"))?;
        let mut bufs: Vec<(String, Vec<usize>, Dtype, Vec<u8>)> = Vec::new();
        let out_path = if role == "stock" {
            let mut keys: Vec<usize> = self.heal_stock_d.keys().copied().collect();
            keys.sort_unstable();
            for bi in keys {
                let mut flat = Vec::new();
                for ch in &self.heal_stock_d[&bi] {
                    flat.extend_from_slice(ch);
                }
                let rows = flat.len() / dim.max(1);
                bufs.push((format!("D.{bi}"), vec![rows, dim], Dtype::BF16, u16_vec_bytes(&flat)));
            }
            bufs.push((
                "meta.seq_lens".into(),
                vec![self.heal_seq_lens.len()],
                Dtype::I64,
                i64_vec_bytes(&self.heal_seq_lens),
            ));
            let fname = if joint {
                "stock_deltas_raw.safetensors"
            } else {
                "stock_deltas.safetensors"
            };
            PathBuf::from(heal_dir).join(fname)
        } else if capture_b39 {
            let mut x_flat = Vec::new();
            let mut h_flat = Vec::new();
            for x in &self.heal_b39_x {
                x_flat.extend_from_slice(x);
            }
            for h in &self.heal_b39_h {
                h_flat.extend_from_slice(h);
            }
            let total_k: usize = self.heal_b39_keep.iter().sum::<i64>() as usize;
            let dx = self.heal_b39_dim_x;
            let alpha = self.heal_b39_alpha.unwrap_or(1.0);
            bufs.push(("x71".into(), vec![total_k, dx], Dtype::BF16, u16_vec_bytes(&x_flat)));
            bufs.push(("h_base".into(), vec![total_k, dim], Dtype::BF16, u16_vec_bytes(&h_flat)));
            bufs.push(("alpha".into(), vec![1], Dtype::F32, f32_vec_bytes(&[alpha])));
            bufs.push((
                "seq_lens".into(),
                vec![self.heal_seq_lens.len()],
                Dtype::I64,
                i64_vec_bytes(&self.heal_seq_lens),
            ));
            bufs.push((
                "keep_lens".into(),
                vec![self.heal_b39_keep.len()],
                Dtype::I64,
                i64_vec_bytes(&self.heal_b39_keep),
            ));
            PathBuf::from(heal_dir).join("b39_capture.safetensors")
        } else {
            let id_key = if joint { "mode_id" } else { "role_id" };
            let mut keys: Vec<usize> = self.heal_g.keys().copied().collect();
            keys.sort_unstable();
            for bi in keys {
                let (g, gd) = &self.heal_g[&bi];
                let (r, rh, rd) = &self.heal_r[&bi];
                bufs.push((format!("G.{bi}"), vec![*gd, *gd], Dtype::F64, f64_vec_bytes(g)));
                bufs.push((format!("R.{bi}"), vec![*rh, *rd], Dtype::F64, f64_vec_bytes(r)));
                let rid = self.heal_role_id.get(&bi).copied().unwrap_or(0);
                bufs.push((format!("{id_key}.{bi}"), vec![1], Dtype::I64, i64_vec_bytes(&[rid])));
            }
            bufs.push((
                "meta.tokens".into(),
                vec![1],
                Dtype::I64,
                i64_vec_bytes(&[self.heal_offset as i64]),
            ));
            bufs.push((
                "meta.seq_lens".into(),
                vec![self.heal_seq_lens.len()],
                Dtype::I64,
                i64_vec_bytes(&self.heal_seq_lens),
            ));
            let fname = if joint {
                format!("strip_stats_joint_b{b_start}_{b_end}.safetensors")
            } else {
                "strip_stats.safetensors".to_string()
            };
            PathBuf::from(heal_dir).join(fname)
        };
        let views: Vec<(String, TensorView<'_>)> = bufs
            .iter()
            .map(|(n, sh, dt, b)| (n.clone(), TensorView::new(*dt, sh.clone(), b).unwrap()))
            .collect();
        serialize_to_file(views, &None, &out_path)
            .map_err(|e| format!("save heal {:?}: {e}", out_path))?;
        eprintln!("[aiko-infer] ML5 heal capture ({role}, joint={joint}): saved {:?}", out_path);
        Ok(())
    }
}
