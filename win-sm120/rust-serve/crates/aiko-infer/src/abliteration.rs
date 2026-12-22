//! Load-time refined directional abliteration (`VLLM_ML5_ABLIT_PATH`) and additive
//! null-space heal deltas (`VLLM_ML5_HEAL_PATH`) for Mistral Large 5 / NemoChonk.
//!
//! Faithful pure-Rust port of `vllm/models/mistral/mistral_large5/nvidia/abliteration.py`
//! with `rayon` parallelism across columns so edits apply in ~1 s on load.

use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

#[inline]
pub fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
pub fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    // Round-to-nearest-even (IEEE BF16).
    let lsb = (bits >> 16) & 1;
    let rounding = 0x7FFF_u32 + lsb;
    ((bits.wrapping_add(rounding)) >> 16) as u16
}

fn load_tensor_f32(view: &safetensors::tensor::TensorView<'_>) -> Result<(Vec<f32>, Vec<usize>), String> {
    let shape = view.shape().to_vec();
    let data = view.data();
    let vals: Vec<f32> = match view.dtype() {
        Dtype::F32 => data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        Dtype::BF16 => data
            .chunks_exact(2)
            .map(|c| bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        Dtype::F64 => data
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32)
            .collect(),
        other => return Err(format!("unsupported safetensors dtype {other:?}")),
    };
    Ok((vals, shape))
}

#[derive(Debug, Clone)]
pub struct Ml5AbliterationConfig {
    pub path: String,
    pub block_start: usize,
    pub block_end: usize,
    pub rank: usize,
    pub s_attn: f32,
    pub s_moe: f32,
    pub s_shared: f32,
    pub s_dense: f32,
    pub s_mtp: f32,
    pub mtp_basis_block: Option<usize>,
    pub taper: usize,
    pub norm_preserve: bool,
    pub bf16_only: bool,
    pub exclude_blocks: BTreeSet<usize>,
    pub col_scales: Vec<f32>,
}

impl Ml5AbliterationConfig {
    pub fn from_env() -> Option<Self> {
        let path = std::env::var("VLLM_ML5_ABLIT_PATH").ok()?.trim().to_string();
        if path.is_empty() {
            return None;
        }
        let blocks_raw = std::env::var("VLLM_ML5_ABLIT_BLOCKS").unwrap_or_else(|_| "8-35".into());
        let (block_start, block_end) = if let Some((a, b)) = blocks_raw.trim().split_once('-') {
            (
                a.trim().parse::<usize>().unwrap_or(8),
                b.trim().parse::<usize>().unwrap_or(35),
            )
        } else {
            let v = blocks_raw.trim().parse::<usize>().unwrap_or(8);
            (v, v)
        };
        let exclude_blocks: BTreeSet<usize> = std::env::var("VLLM_ML5_ABLIT_EXCLUDE_BLOCKS")
            .unwrap_or_default()
            .split(',')
            .filter_map(|s| s.trim().parse::<usize>().ok())
            .collect();
        let rank = std::env::var("VLLM_ML5_ABLIT_RANK")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(3)
            .clamp(1, 8);
        let mut col_scales: Vec<f32> = std::env::var("VLLM_ML5_ABLIT_COL_SCALES")
            .unwrap_or_else(|_| "1.0,1.0,1.0".into())
            .split(',')
            .filter_map(|s| s.trim().parse::<f32>().ok())
            .collect();
        while col_scales.len() < rank {
            col_scales.push(1.0);
        }
        col_scales.truncate(rank);

        let env_f32 = |k: &str, d: f32| -> f32 {
            std::env::var(k)
                .ok()
                .and_then(|s| s.trim().parse::<f32>().ok())
                .unwrap_or(d)
        };
        let s_attn = env_f32("VLLM_ML5_ABLIT_S_ATTN", 1.0);
        let s_moe = env_f32("VLLM_ML5_ABLIT_S_MOE", 1.15);
        let s_shared = env_f32("VLLM_ML5_ABLIT_S_SHARED", s_moe);
        let s_dense = env_f32("VLLM_ML5_ABLIT_S_DENSE", s_moe);
        let s_mtp = env_f32("VLLM_ML5_ABLIT_S_MTP", 0.0);
        let mtp_basis_block = std::env::var("VLLM_ML5_ABLIT_MTP_BASIS_BLOCK")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok());
        let taper = std::env::var("VLLM_ML5_ABLIT_TAPER")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(0);
        let norm_preserve = !matches!(
            std::env::var("VLLM_ML5_ABLIT_NORM_PRESERVE")
                .unwrap_or_else(|_| "1".into())
                .trim(),
            "0" | "false" | "False"
        );
        let bf16_only = matches!(
            std::env::var("VLLM_ML5_ABLIT_BF16_ONLY")
                .unwrap_or_else(|_| "0".into())
                .trim(),
            "1" | "true" | "True"
        );
        Some(Self {
            path,
            block_start,
            block_end,
            rank,
            s_attn,
            s_moe,
            s_shared,
            s_dense,
            s_mtp,
            mtp_basis_block,
            taper,
            norm_preserve,
            bf16_only,
            exclude_blocks,
            col_scales,
        })
    }

    pub fn block_taper_factor(&self, block_idx: usize) -> f32 {
        if self.taper == 0 {
            return 1.0;
        }
        let dist_start = block_idx.saturating_sub(self.block_start);
        let dist_end = self.block_end.saturating_sub(block_idx);
        let dist = dist_start.min(dist_end);
        if dist >= self.taper {
            1.0
        } else {
            (dist + 1) as f32 / (self.taper + 1) as f32
        }
    }

    pub fn strength_for_role(&self, role: &str, block_idx: usize) -> f32 {
        let base = match role {
            "self_attn.o_proj" => self.s_attn,
            "mlp.routed_expert_up_proj" => self.s_moe,
            "mlp.shared_experts.w2" => self.s_shared,
            "mlp.w2" => self.s_dense,
            _ => return 0.0,
        };
        base * self.block_taper_factor(block_idx)
    }
}

/// Keep original power-of-2 MXFP8 block scales unless an edited block overflows E4M3 max (448.0).
/// Operates on raw BF16 weight `[rows, cols]` and raw F32 `qscale_weight` `[rows, cols / 32]` bytes.
pub fn recompute_mxfp8_qscale(w_f32: &[f32], scale_bytes: &[u8], rows: usize, cols: usize) -> (Vec<u8>, usize, usize) {
    let n_scale_cols = cols / 32;
    let total = rows * n_scale_cols;
    let fp8_max = 448.0_f32;
    let min_scale = 2.0_f32.powi(-126);
    let max_scale = 2.0_f32.powi(127);

    // Supports both F32 qscale_weight (4 B/elem) and UE8M0 uint8 (1 B/elem).
    let is_u8 = scale_bytes.len() == total;
    let mut out = scale_bytes.to_vec();
    let mut bumped = 0usize;
    for r in 0..rows {
        let w_row = &w_f32[r * cols..(r + 1) * cols];
        for c_blk in 0..n_scale_cols {
            let idx = r * n_scale_cols + c_blk;
            let s_cur = if is_u8 {
                f32::from_bits((scale_bytes[idx] as u32) << 23)
            } else {
                f32::from_le_bytes(scale_bytes[idx * 4..idx * 4 + 4].try_into().unwrap())
            };
            let mut absmax = 0.0_f32;
            let base = c_blk * 32;
            for j in 0..32 {
                let a = w_row[base + j].abs();
                if a > absmax {
                    absmax = a;
                }
            }
            let needed = (absmax / fp8_max).max(min_scale);
            let needed_exp = needed.log2().ceil().clamp(-126.0, 127.0);
            let mut needed_scale = needed_exp.exp2();
            if absmax > needed_scale * fp8_max {
                needed_scale = (needed_scale * 2.0).min(max_scale);
            }
            let new_s = s_cur.max(needed_scale);
            if new_s > s_cur {
                bumped += 1;
            }
            if is_u8 {
                let exp_byte = ((new_s.to_bits() >> 23) & 0xFF).clamp(1, 254) as u8;
                out[idx] = exp_byte;
            } else {
                out[idx * 4..idx * 4 + 4].copy_from_slice(&new_s.to_le_bytes());
            }
        }
    }
    (out, bumped, total)
}

struct BasisEntry {
    rows: usize,
    rank: usize,
    /// Column-major stored as `[rank][rows]` for cache-friendly dot products `b^T @ w_col`.
    b_cols: Vec<Vec<f32>>,
    l_cols: Vec<Vec<f32>>,
}

pub struct Ml5Abliterator {
    pub config: Ml5AbliterationConfig,
    bases: HashMap<usize, BasisEntry>,
    col_scales_per_blk: HashMap<usize, Vec<f32>>,
    mtp_basis_block: Option<usize>,
    bf16_edited: AtomicU64,
    mxfp8_edited: AtomicU64,
    mxfp8_skipped: AtomicU64,
    mtp_edited: AtomicU64,
    mxfp8_blocks_bumped: AtomicU64,
    mxfp8_blocks_total: AtomicU64,
}

impl Ml5Abliterator {
    pub fn from_env() -> Result<Option<Self>, String> {
        let Some(cfg) = Ml5AbliterationConfig::from_env() else {
            return Ok(None);
        };
        let p = Path::new(&cfg.path);
        if !p.is_file() {
            return Err(format!("VLLM_ML5_ABLIT_PATH does not exist: {}", cfg.path));
        }
        let f = File::open(p).map_err(|e| format!("open ablit {:?}: {e}", p))?;
        let mmap = unsafe { Mmap::map(&f).map_err(|e| format!("mmap ablit: {e}"))? };
        let st =
            SafeTensors::deserialize(&mmap[..]).map_err(|e| format!("parse ablit st: {e}"))?;

        let mut b_raw: HashMap<usize, (Vec<f32>, Vec<usize>)> = HashMap::new();
        let mut l_raw: HashMap<usize, (Vec<f32>, Vec<usize>)> = HashMap::new();
        let mut col_scales_per_blk: HashMap<usize, Vec<f32>> = HashMap::new();

        for name in st.names() {
            let view = st.tensor(name).map_err(|e| e.to_string())?;
            if let Some(rest) = name.strip_prefix("B.") {
                if let Ok(bi) = rest.parse::<usize>() {
                    b_raw.insert(bi, load_tensor_f32(&view)?);
                }
            } else if let Some(rest) = name.strip_prefix("L.") {
                if let Ok(bi) = rest.parse::<usize>() {
                    l_raw.insert(bi, load_tensor_f32(&view)?);
                }
            } else if let Some(rest) = name.strip_prefix("S.") {
                if let Ok(bi) = rest.parse::<usize>() {
                    let (mut vals, _) = load_tensor_f32(&view)?;
                    vals.truncate(cfg.rank);
                    col_scales_per_blk.insert(bi, vals);
                }
            }
        }

        let has_oblique = !l_raw.is_empty();
        let mut bases = HashMap::new();
        for (bi, (b_vals, b_shape)) in b_raw {
            if b_shape.len() != 2 {
                continue;
            }
            let rows = b_shape[0];
            let full_r = b_shape[1];
            let use_r = full_r.min(cfg.rank);
            let mut b_cols = vec![vec![0f32; rows]; use_r];
            for r in 0..rows {
                for c in 0..use_r {
                    b_cols[c][r] = b_vals[r * full_r + c];
                }
            }
            let l_cols = if let Some((l_vals, l_shape)) = l_raw.get(&bi) {
                if l_shape.len() == 2 && l_shape[0] == rows {
                    let lf = l_shape[1];
                    let mut lc = vec![vec![0f32; rows]; use_r];
                    for r in 0..rows {
                        for c in 0..use_r {
                            lc[c][r] = l_vals[r * lf + c.min(lf - 1)];
                        }
                    }
                    lc
                } else {
                    b_cols.clone()
                }
            } else {
                b_cols.clone()
            };
            bases.insert(
                bi,
                BasisEntry {
                    rows,
                    rank: use_r,
                    b_cols,
                    l_cols,
                },
            );
        }

        let mtp_basis_block = cfg
            .mtp_basis_block
            .or_else(|| bases.contains_key(&35).then_some(35))
            .or_else(|| bases.keys().max().copied());

        eprintln!(
            "[aiko-infer] ML5 load-time abliteration enabled: path={} blocks={}-{} exclude={:?} rank={} oblique={} col_scales={:?} s_attn={:.3} s_moe={:.3} s_shared={:.3} s_dense={:.3} s_mtp={:.3} taper={} norm_preserve={} bf16_only={} (loaded {} basis blocks)",
            cfg.path,
            cfg.block_start,
            cfg.block_end,
            cfg.exclude_blocks,
            cfg.rank,
            has_oblique,
            cfg.col_scales,
            cfg.s_attn,
            cfg.s_moe,
            cfg.s_shared,
            cfg.s_dense,
            cfg.s_mtp,
            cfg.taper,
            cfg.norm_preserve,
            cfg.bf16_only,
            bases.len(),
        );
        Ok(Some(Self {
            config: cfg,
            bases,
            col_scales_per_blk,
            mtp_basis_block,
            bf16_edited: AtomicU64::new(0),
            mxfp8_edited: AtomicU64::new(0),
            mxfp8_skipped: AtomicU64::new(0),
            mtp_edited: AtomicU64::new(0),
            mxfp8_blocks_bumped: AtomicU64::new(0),
            mxfp8_blocks_total: AtomicU64::new(0),
        }))
    }

    /// Apply abliteration to a row-major `[rows, cols]` BF16 weight (and optional MXFP8 qscale).
    /// Returns `Some((new_bf16_bytes, new_scale_opt))` if modified, or `None` if untouched.
    pub fn maybe_apply(
        &self,
        block_idx: usize,
        role: &str,
        w_bytes: &[u8],
        scale_bytes: Option<&[u8]>,
        rows: usize,
        cols: usize,
    ) -> Option<(Vec<u8>, Option<Vec<u8>>)> {
        let is_mtp = block_idx == 40
            && role == "mlp.routed_expert_up_proj"
            && scale_bytes.is_none()
            && self.config.s_mtp.abs() > 1e-12;
        let (basis_blk, strength) = if is_mtp {
            let bb = self.mtp_basis_block?;
            (bb, self.config.s_mtp)
        } else {
            if block_idx < self.config.block_start
                || block_idx > self.config.block_end
                || self.config.exclude_blocks.contains(&block_idx)
            {
                return None;
            }
            let s = self.config.strength_for_role(role, block_idx);
            if s.abs() <= 1e-12 {
                return None;
            }
            (block_idx, s)
        };
        if scale_bytes.is_some() && self.config.bf16_only {
            self.mxfp8_skipped.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let basis = self.bases.get(&basis_blk)?;
        if basis.rows != rows || w_bytes.len() != rows * cols * 2 {
            return None;
        }
        let cs = self
            .col_scales_per_blk
            .get(&basis_blk)
            .unwrap_or(&self.config.col_scales);

        // Convert BF16 -> F32
        let mut w_f32: Vec<f32> = w_bytes
            .par_chunks_exact(2)
            .map(|c| bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();

        // Compute oblique/orthogonal projection in parallel over columns.
        let use_r = basis.rank;
        let norm_preserve = self.config.norm_preserve;
        let mut coeffs = vec![0f32; use_r * cols];
        coeffs.par_chunks_mut(cols).enumerate().for_each(|(ri, c_row)| {
            let b_col = &basis.b_cols[ri];
            let s_mul = strength * cs.get(ri).copied().unwrap_or(1.0);
            for (r, &bv) in b_col.iter().enumerate() {
                if bv == 0.0 {
                    continue;
                }
                let wr = &w_f32[r * cols..(r + 1) * cols];
                for c in 0..cols {
                    c_row[c] += bv * wr[c];
                }
            }
            for cv in c_row.iter_mut() {
                *cv *= s_mul;
            }
        });

        let orig_norms = if norm_preserve {
            let mut n2 = vec![0f32; cols];
            for r in 0..rows {
                let wr = &w_f32[r * cols..(r + 1) * cols];
                for c in 0..cols {
                    n2[c] += wr[c] * wr[c];
                }
            }
            for v in &mut n2 {
                *v = v.sqrt();
            }
            Some(n2)
        } else {
            None
        };

        w_f32.par_chunks_mut(cols).enumerate().for_each(|(r, wr)| {
            for (ri, l_col) in basis.l_cols.iter().enumerate() {
                let lv = l_col[r];
                if lv == 0.0 {
                    continue;
                }
                let c_row = &coeffs[ri * cols..(ri + 1) * cols];
                for c in 0..cols {
                    wr[c] -= lv * c_row[c];
                }
            }
        });

        if let Some(ref on) = orig_norms {
            let mut new_n2 = vec![0f32; cols];
            for r in 0..rows {
                let wr = &w_f32[r * cols..(r + 1) * cols];
                for c in 0..cols {
                    new_n2[c] += wr[c] * wr[c];
                }
            }
            let ratios: Vec<f32> = (0..cols)
                .map(|c| (on[c] / new_n2[c].sqrt().max(1e-8)).clamp(0.5, 1.5))
                .collect();
            w_f32.par_chunks_mut(cols).for_each(|wr| {
                for c in 0..cols {
                    wr[c] *= ratios[c];
                }
            });
        }

        let new_scale = if let Some(sb) = scale_bytes {
            let (ns, bumped, total) = recompute_mxfp8_qscale(&w_f32, sb, rows, cols);
            self.mxfp8_edited.fetch_add(1, Ordering::Relaxed);
            self.mxfp8_blocks_bumped
                .fetch_add(bumped as u64, Ordering::Relaxed);
            self.mxfp8_blocks_total
                .fetch_add(total as u64, Ordering::Relaxed);
            Some(ns)
        } else if is_mtp {
            self.mtp_edited.fetch_add(1, Ordering::Relaxed);
            None
        } else {
            self.bf16_edited.fetch_add(1, Ordering::Relaxed);
            None
        };

        let mut out_bytes = vec![0u8; rows * cols * 2];
        out_bytes
            .par_chunks_exact_mut(2)
            .zip(w_f32.par_iter())
            .for_each(|(dst, &v)| {
                dst.copy_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            });
        Some((out_bytes, new_scale))
    }

    pub fn log_summary(&self) {
        let bf16 = self.bf16_edited.load(Ordering::Relaxed);
        let mx = self.mxfp8_edited.load(Ordering::Relaxed);
        let sk = self.mxfp8_skipped.load(Ordering::Relaxed);
        let mtp = self.mtp_edited.load(Ordering::Relaxed);
        let bumped = self.mxfp8_blocks_bumped.load(Ordering::Relaxed);
        let total = self.mxfp8_blocks_total.load(Ordering::Relaxed);
        let pct = if total > 0 {
            100.0 * (bumped as f64) / (total as f64)
        } else {
            0.0
        };
        eprintln!(
            "[aiko-infer] ML5 load-time abliteration summary: bf16_edited={bf16} mxfp8_edited={mx} mxfp8_skipped={sk} mtp_edited={mtp} total_edited={} mxfp8_blocks_bumped={bumped}/{total} ({pct:.3}%)",
            bf16 + mx + mtp
        );
    }
}

pub struct Ml5HealPatcher {
    deltas: HashMap<String, (Vec<f32>, Vec<usize>)>,
    bf16_healed: AtomicU64,
    mxfp8_healed: AtomicU64,
    mxfp8_blocks_bumped: AtomicU64,
    mxfp8_blocks_total: AtomicU64,
    max_rel_dw: std::sync::Mutex<f64>,
}

impl Ml5HealPatcher {
    pub fn from_env() -> Result<Option<Self>, String> {
        let Ok(path) = std::env::var("VLLM_ML5_HEAL_PATH") else {
            return Ok(None);
        };
        let path = path.trim();
        if path.is_empty() {
            return Ok(None);
        }
        let p = Path::new(path);
        if !p.is_file() {
            return Err(format!("VLLM_ML5_HEAL_PATH does not exist: {path}"));
        }
        let f = File::open(p).map_err(|e| format!("open heal {:?}: {e}", p))?;
        let mmap = unsafe { Mmap::map(&f).map_err(|e| format!("mmap heal: {e}"))? };
        let st = SafeTensors::deserialize(&mmap[..]).map_err(|e| format!("parse heal st: {e}"))?;
        let mut deltas = HashMap::new();
        for name in st.names() {
            if let Some(rest) = name.strip_prefix("DW.") {
                let norm_k = rest
                    .find("model.layers.")
                    .map(|i| rest[i..].to_string())
                    .unwrap_or_else(|| rest.to_string());
                let view = st.tensor(name).map_err(|e| e.to_string())?;
                deltas.insert(norm_k, load_tensor_f32(&view)?);
            }
        }
        eprintln!(
            "[aiko-infer] ML5 load-time heal patcher enabled: path={path} (loaded {} DW tensors)",
            deltas.len()
        );
        Ok(Some(Self {
            deltas,
            bf16_healed: AtomicU64::new(0),
            mxfp8_healed: AtomicU64::new(0),
            mxfp8_blocks_bumped: AtomicU64::new(0),
            mxfp8_blocks_total: AtomicU64::new(0),
            max_rel_dw: std::sync::Mutex::new(0.0),
        }))
    }

    pub fn maybe_apply(
        &self,
        canonical_layer: &str,
        w_bytes: &[u8],
        scale_bytes: Option<&[u8]>,
        rows: usize,
        cols: usize,
    ) -> Option<(Vec<u8>, Option<Vec<u8>>)> {
        self.maybe_apply_with_ckpt_key(None, canonical_layer, w_bytes, scale_bytes, rows, cols)
    }

    pub fn maybe_apply_with_ckpt_key(
        &self,
        ckpt_key: Option<&str>,
        canonical_layer: &str,
        w_bytes: &[u8],
        scale_bytes: Option<&[u8]>,
        rows: usize,
        cols: usize,
    ) -> Option<(Vec<u8>, Option<Vec<u8>>)> {
        let entry = ckpt_key
            .and_then(|ck| self.deltas.get(ck))
            .or_else(|| {
                let key = canonical_layer
                    .find("model.layers.")
                    .map(|i| &canonical_layer[i..])
                    .unwrap_or(canonical_layer);
                self.deltas.get(key)
            })?;
        let (dw, d_shape) = entry;
        if d_shape.len() != 2 || d_shape[0] != rows || d_shape[1] != cols {
            return None;
        }
        let mut w_f32: Vec<f32> = w_bytes
            .par_chunks_exact(2)
            .map(|c| bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        let w_norm2: f64 = w_f32.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let dw_norm2: f64 = dw.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let rel = dw_norm2.sqrt() / w_norm2.sqrt().max(1e-12);
        if let Ok(mut mx) = self.max_rel_dw.lock() {
            if rel > *mx {
                *mx = rel;
            }
        }
        w_f32
            .par_iter_mut()
            .zip(dw.par_iter())
            .for_each(|(w, &d)| *w += d);
        let new_scale = if let Some(sb) = scale_bytes {
            let (ns, bumped, total) = recompute_mxfp8_qscale(&w_f32, sb, rows, cols);
            self.mxfp8_healed.fetch_add(1, Ordering::Relaxed);
            self.mxfp8_blocks_bumped
                .fetch_add(bumped as u64, Ordering::Relaxed);
            self.mxfp8_blocks_total
                .fetch_add(total as u64, Ordering::Relaxed);
            Some(ns)
        } else {
            self.bf16_healed.fetch_add(1, Ordering::Relaxed);
            None
        };
        let mut out_bytes = vec![0u8; rows * cols * 2];
        out_bytes
            .par_chunks_exact_mut(2)
            .zip(w_f32.par_iter())
            .for_each(|(dst, &v)| dst.copy_from_slice(&f32_to_bf16_bits(v).to_le_bytes()));
        Some((out_bytes, new_scale))
    }

    pub fn log_summary(&self) {
        let bf16 = self.bf16_healed.load(Ordering::Relaxed);
        let mx = self.mxfp8_healed.load(Ordering::Relaxed);
        let bumped = self.mxfp8_blocks_bumped.load(Ordering::Relaxed);
        let total = self.mxfp8_blocks_total.load(Ordering::Relaxed);
        let rel = self.max_rel_dw.lock().map(|g| *g).unwrap_or(0.0);
        let pct = if total > 0 {
            100.0 * (bumped as f64) / (total as f64)
        } else {
            0.0
        };
        eprintln!(
            "[aiko-infer] ML5 load-time heal summary: bf16_healed={bf16} mxfp8_healed={mx} total={} max_rel_dw={rel:.6} mxfp8_blocks_bumped={bumped}/{total} ({pct:.3}%)",
            bf16 + mx
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_roundtrip_and_mxfp8_scale_bump() {
        let vals = [0.0f32, 1.0, -2.5, 448.0, -500.0];
        for v in vals {
            let r = bf16_bits_to_f32(f32_to_bf16_bits(v));
            assert!((r - v).abs() <= v.abs() * 0.01 + 1e-6);
        }
        // 1x32 block: scale=1.0, one value overflows 448.0 -> bumps to 2.0.
        let mut w = vec![1.0f32; 32];
        w[7] = 600.0;
        let sb = 1.0f32.to_le_bytes().to_vec();
        let (ns, bumped, total) = recompute_mxfp8_qscale(&w, &sb, 1, 32);
        let new_s = f32::from_le_bytes(ns.try_into().unwrap());
        assert_eq!(bumped, 1);
        assert_eq!(total, 1);
        assert!(new_s >= 2.0 && 600.0 <= new_s * 448.0);
    }

    #[test]
    fn heal_patcher_matches_both_legacy_and_consolidated_keys() {
        let mut deltas = HashMap::new();
        deltas.insert("model.layers.8.self_attn.o_proj".to_string(), (vec![1.0f32; 4], vec![2, 2]));
        deltas.insert("layers.14.routed_expert_down_proj.weight".to_string(), (vec![2.0f32; 4], vec![2, 2]));
        deltas.insert("mtp_layers.0.routed_expert_up_proj.weight".to_string(), (vec![3.0f32; 4], vec![2, 2]));
        let patcher = Ml5HealPatcher {
            deltas,
            bf16_healed: AtomicU64::new(0),
            mxfp8_healed: AtomicU64::new(0),
            mxfp8_blocks_bumped: AtomicU64::new(0),
            mxfp8_blocks_total: AtomicU64::new(0),
            max_rel_dw: std::sync::Mutex::new(0.0),
        };
        let zeros = vec![0u8; 8];
        let (b1, _) = patcher
            .maybe_apply_with_ckpt_key(Some("layers.12.attention.wo.weight"), "model.layers.8.self_attn.o_proj", &zeros, None, 2, 2)
            .expect("legacy key match");
        assert_eq!(bf16_bits_to_f32(u16::from_le_bytes([b1[0], b1[1]])), 1.0);
        let (b2, _) = patcher
            .maybe_apply_with_ckpt_key(Some("layers.14.routed_expert_down_proj.weight"), "model.layers.9.mlp.routed_expert_down_proj", &zeros, None, 2, 2)
            .expect("consolidated key match");
        assert_eq!(bf16_bits_to_f32(u16::from_le_bytes([b2[0], b2[1]])), 2.0);
        let (b3, _) = patcher
            .maybe_apply_with_ckpt_key(Some("mtp_layers.0.routed_expert_up_proj.weight"), "model.layers.40.mlp.routed_expert_up_proj", &zeros, None, 2, 2)
            .expect("mtp consolidated key match");
        assert_eq!(bf16_bits_to_f32(u16::from_le_bytes([b3[0], b3[1]])), 3.0);
    }
}
