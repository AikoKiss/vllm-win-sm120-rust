//! Heterogeneous GPU role recommendation, VRAM/compute-balanced PP partitioner,
//! and multi-GPU topology advisor.
//!
//! Exact Rust port of `vllm/distributed/heterogeneous_pp.py`.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuSpec {
    pub index: i32,
    pub name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub sm_count: i32,
    pub clock_khz: i64,
    pub free_bytes: u64,
    pub total_bytes: u64,
}

impl GpuSpec {
    #[inline]
    pub fn speed_score(&self) -> i64 {
        (self.sm_count as i64) * self.clock_khz.max(1)
    }

    #[inline]
    pub fn arch_bw_factor(&self) -> f64 {
        if self.cc_major >= 12 {
            1.35
        } else if self.cc_major == 10 {
            1.45
        } else if self.cc_major == 9 {
            1.25
        } else if self.cc_major == 8 && self.cc_minor >= 9 {
            1.05
        } else {
            0.85
        }
    }

    #[inline]
    pub fn balanced_score(&self) -> f64 {
        (self.speed_score() as f64) * self.arch_bw_factor()
    }

    #[inline]
    pub fn free_mib(&self) -> f64 {
        self.free_bytes as f64 / (1024.0 * 1024.0)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuLinkSpec {
    pub src: i32,
    pub dst: i32,
    pub can_p2p: bool,
    pub pcie_gen_src: Option<i32>,
    pub pcie_width_src: Option<i32>,
    pub pcie_gen_dst: Option<i32>,
    pub pcie_width_dst: Option<i32>,
    pub same_arch: bool,
}

/// Recommend `main` / `helper` / `off` roles matching Strata & Python `recommend_gpu_roles`.
pub fn recommend_gpu_roles(gpus: &[GpuSpec]) -> BTreeMap<i32, &'static str> {
    let mut roles = BTreeMap::new();
    if gpus.is_empty() {
        return roles;
    }
    if gpus.len() == 1 {
        roles.insert(gpus[0].index, "main");
        return roles;
    }
    let max_vram = gpus.iter().map(|g| g.total_bytes).max().unwrap_or(0);
    let max_speed = gpus.iter().map(GpuSpec::speed_score).max().unwrap_or(1);

    let main_idx = gpus
        .iter()
        .max_by_key(|g| {
            let big_fast = if g.total_bytes >= (max_vram as f64 * 0.85) as u64
                && g.speed_score() >= (max_speed as f64 * 0.5) as i64
            {
                1i64
            } else {
                0i64
            };
            let bucket =
                (g.speed_score() as f64 / (0.05 * max_speed as f64).max(1.0)).round() as u64;
            (
                big_fast,
                if big_fast == 1 { g.total_bytes } else { bucket },
                -g.index,
            )
        })
        .map(|g| g.index)
        .unwrap_or(gpus[0].index);

    let has_large = max_vram > 8 * (1024u64.pow(3));
    for g in gpus {
        let role = if g.index == main_idx {
            "main"
        } else if g.total_bytes < 4 * (1024u64.pow(3))
            || (has_large && g.total_bytes <= 8 * (1024u64.pow(3)))
        {
            "off"
        } else {
            "helper"
        };
        roles.insert(g.index, role);
    }
    roles
}

/// Partition `num_hidden_layers` across `pp_size` GPUs (`balance_mode`: `"vram"` | `"balanced"`).
#[allow(clippy::too_many_arguments)]
pub fn compute_heterogeneous_pp_partition(
    num_hidden_layers: usize,
    pp_size: usize,
    gpus: &[GpuSpec],
    vram_reserve_mib: f64,
    stage0_embed_mib: f64,
    last_stage_head_mtp_mib: f64,
    balance_mode: &str,
    layer_weights: Option<&[f64]>,
) -> Vec<usize> {
    if pp_size <= 1 {
        return vec![num_hidden_layers];
    }
    if gpus.len() < pp_size {
        let base = num_hidden_layers / pp_size;
        let mut parts = vec![base; pp_size];
        for p in parts.iter_mut().take(num_hidden_layers % pp_size) {
            *p += 1;
        }
        return parts;
    }

    let selected = &gpus[..pp_size];
    let mut usable_mib = Vec::with_capacity(pp_size);
    for (i, g) in selected.iter().enumerate() {
        let mut overhead = vram_reserve_mib;
        if i == 0 {
            overhead += stage0_embed_mib;
        }
        if i == pp_size - 1 {
            overhead += last_stage_head_mtp_mib;
        }
        usable_mib.push((g.free_mib() - overhead).max(256.0));
    }

    let stage_weights: Vec<f64> = if balance_mode.eq_ignore_ascii_case("balanced") {
        let max_bs = selected
            .iter()
            .map(GpuSpec::balanced_score)
            .fold(0.0_f64, f64::max)
            .max(1.0);
        let max_u = usable_mib.iter().copied().fold(0.0_f64, f64::max).max(1.0);
        selected
            .iter()
            .zip(usable_mib.iter())
            .map(|(g, &u)| {
                let v_norm = u / max_u;
                let c_norm = g.balanced_score() / max_bs;
                (v_norm.sqrt() * c_norm.sqrt()).min(v_norm * 1.15)
            })
            .collect()
    } else {
        usable_mib
    };

    let total_cap: f64 = stage_weights.iter().sum::<f64>().max(1.0);
    let min_per_stage = usize::from(num_hidden_layers >= pp_size);

    if let Some(lw) = layer_weights {
        if lw.len() == num_hidden_layers {
            let clean_lw: Vec<f64> = lw.iter().map(|&w| w.max(1e-6)).collect();
            let total_lw: f64 = clean_lw.iter().sum();
            let mut parts = vec![0usize; pp_size];
            let mut idx = 0usize;
            let mut cum_target = 0.0_f64;
            let mut cum_actual = 0.0_f64;
            for s in 0..pp_size {
                cum_target += total_lw * (stage_weights[s] / total_cap);
                if s == pp_size - 1 {
                    parts[s] = num_hidden_layers - idx;
                    break;
                }
                let max_idx = num_hidden_layers - min_per_stage * (pp_size - 1 - s);
                let start_idx = idx;
                if min_per_stage > 0 && idx < max_idx {
                    cum_actual += clean_lw[idx];
                    idx += 1;
                }
                while idx < max_idx {
                    let nxt = cum_actual + clean_lw[idx];
                    if (nxt - cum_target).abs() <= (cum_actual - cum_target).abs() {
                        cum_actual = nxt;
                        idx += 1;
                    } else {
                        break;
                    }
                }
                parts[s] = idx - start_idx;
            }
            return parts;
        }
    }

    let remaining = num_hidden_layers - min_per_stage * pp_size;
    let raw: Vec<f64> = stage_weights
        .iter()
        .map(|&w| remaining as f64 * (w / total_cap))
        .collect();
    let mut parts: Vec<usize> = raw.iter().map(|&r| min_per_stage + r as usize).collect();
    let leftover = num_hidden_layers - parts.iter().sum::<usize>();
    let mut order: Vec<usize> = (0..pp_size).collect();
    order.sort_by(|&a, &b| {
        let fa = raw[a] - raw[a].floor();
        let fb = raw[b] - raw[b].floor();
        fb.partial_cmp(&fa)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                stage_weights[b]
                    .partial_cmp(&stage_weights[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
    for k in 0..leftover {
        parts[order[k % pp_size]] += 1;
    }
    parts
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopologyRecommendation {
    pub topology: &'static str,
    pub main_gpu: i32,
    pub roles: BTreeMap<i32, &'static str>,
    pub reason: String,
}

pub fn recommend_parallel_topology(
    model_size_gib: f64,
    gpus: &[GpuSpec],
    links: &[GpuLinkSpec],
) -> TopologyRecommendation {
    if gpus.is_empty() {
        return TopologyRecommendation {
            topology: "none",
            main_gpu: -1,
            roles: BTreeMap::new(),
            reason: "No CUDA GPUs detected".to_string(),
        };
    }
    let roles = recommend_gpu_roles(gpus);
    let main_gpu = roles
        .iter()
        .find_map(|(&idx, &r)| (r == "main").then_some(idx))
        .unwrap_or(gpus[0].index);
    let main_info = gpus
        .iter()
        .find(|g| g.index == main_gpu)
        .unwrap_or(&gpus[0]);
    let gib = (1024u64.pow(3)) as f64;
    if (main_info.free_bytes as f64 / gib) >= model_size_gib + 10.0 {
        return TopologyRecommendation {
            topology: "single",
            main_gpu,
            roles,
            reason: format!(
                "Model ({model_size_gib:.1} GiB) fits comfortably in GPU {main_gpu} ({}).",
                main_info.name
            ),
        };
    }
    if gpus.len() == 1 {
        return TopologyRecommendation {
            topology: "single_streamed",
            main_gpu,
            roles,
            reason: "Single GPU cannot fit full model; enable RAM+SSD expert streaming."
                .to_string(),
        };
    }
    let active: Vec<&GpuSpec> = gpus
        .iter()
        .filter(|g| roles.get(&g.index).copied() != Some("off"))
        .collect();
    let arch_set: HashSet<(i32, i32)> = active.iter().map(|g| (g.cc_major, g.cc_minor)).collect();
    let min_vram = active.iter().map(|g| g.total_bytes).min().unwrap_or(0);
    let max_vram = active.iter().map(|g| g.total_bytes).max().unwrap_or(0);
    let all_same_arch = arch_set.len() == 1;
    let near_equal_vram = active.len() >= 2 && min_vram >= (max_vram as f64 * 0.85) as u64;
    let all_p2p = !links.is_empty() && links.iter().all(|lk| lk.can_p2p);

    let (topology, reason) = if all_same_arch && near_equal_vram && all_p2p {
        (
            "tp",
            "Matched GPU arch + VRAM with bidirectional P2P enables Tensor Parallelism.",
        )
    } else if all_p2p {
        (
            "pp_peer_direct",
            "Mixed GPUs with bidirectional P2P: use heterogeneous PP with VLLM_WIN_SHM_TRY_P2P=1.",
        )
    } else {
        (
            "pp_win_shm",
            "Mixed GPUs without P2P: use heterogeneous PP over WinShm pinned host ring (VLLM_PP_LAYER_PARTITION=auto).",
        )
    };
    TopologyRecommendation {
        topology,
        main_gpu,
        roles,
        reason: reason.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gib(n: u64) -> u64 {
        n * 1024 * 1024 * 1024
    }

    #[test]
    fn test_4090_3090_and_2x4090() {
        let g4090 = GpuSpec {
            index: 0,
            name: "RTX 4090".into(),
            cc_major: 8,
            cc_minor: 9,
            sm_count: 128,
            clock_khz: 2_520_000,
            free_bytes: gib(23),
            total_bytes: gib(24),
        };
        let g3090 = GpuSpec {
            index: 1,
            name: "RTX 3090".into(),
            cc_major: 8,
            cc_minor: 6,
            sm_count: 82,
            clock_khz: 1_695_000,
            free_bytes: gib(23),
            total_bytes: gib(24),
        };
        let mixed = [g4090.clone(), g3090];
        assert_eq!(
            compute_heterogeneous_pp_partition(36, 2, &mixed, 1536.0, 1536.0, 3072.0, "vram", None),
            vec![19, 17]
        );
        assert_eq!(
            compute_heterogeneous_pp_partition(
                36, 2, &mixed, 1536.0, 1536.0, 3072.0, "balanced", None
            ),
            vec![23, 13]
        );
        let mut lw = vec![1.0; 7];
        lw.extend(vec![2.5; 29]);
        let pw = compute_heterogeneous_pp_partition(
            36,
            2,
            &mixed,
            1536.0,
            1536.0,
            3072.0,
            "balanced",
            Some(&lw),
        );
        assert_eq!(pw, vec![24, 12]);

        let pair = [g4090.clone(), GpuSpec { index: 1, ..g4090 }];
        let link = [GpuLinkSpec {
            src: 0,
            dst: 1,
            can_p2p: true,
            pcie_gen_src: Some(4),
            pcie_width_src: Some(16),
            pcie_gen_dst: Some(4),
            pcie_width_dst: Some(16),
            same_arch: true,
        }];
        assert_eq!(
            recommend_parallel_topology(60.0, &pair, &link).topology,
            "tp"
        );
    }
}
