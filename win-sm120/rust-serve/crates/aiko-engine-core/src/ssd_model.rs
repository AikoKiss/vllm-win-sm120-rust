//! Analytical Zipf MoE routing & NVMe SSD saturation curve solver.
//!
//! Exact Rust port of `win-sm120/ssd_expert_limit.py`.

use serde::{Deserialize, Serialize};

#[inline]
pub fn zipf_tail_miss_prob(num_total: usize, num_cached: usize, alpha: f64) -> f64 {
    if num_cached >= num_total {
        return 0.0;
    }
    if num_cached == 0 {
        return 1.0;
    }
    let nt = num_total as f64;
    let nc = num_cached as f64;
    if (alpha - 1.0).abs() < 1e-4 {
        (nt / nc).ln() / nt.ln()
    } else {
        let p = 1.0 - alpha;
        (nt.powf(p) - nc.powf(p)) / (nt.powf(p) - 1.0)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SsdCurvePoint {
    pub ssd_pct: i32,
    pub ssd_experts: usize,
    pub ssd_gib: f64,
    pub cached_experts: usize,
    pub cached_gib: f64,
    pub miss_prob_pct: f64,
    pub exp_misses_per_step: f64,
    pub exposed_io_ms_per_step: f64,
    pub pred_step_ms: f64,
    pub slowdown_pct: f64,
    pub pred_tok_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SsdThresholds {
    pub zero_slowdown: Option<SsdCurvePoint>,
    pub lt_5pct: Option<SsdCurvePoint>,
    pub lt_10pct: Option<SsdCurvePoint>,
    pub lt_25pct: Option<SsdCurvePoint>,
    pub lt_50pct: Option<SsdCurvePoint>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SsdCurveSolution {
    pub max_experts_hidden_per_layer_overlap: f64,
    pub total_mem_experts: usize,
    pub base_tok_s: f64,
    pub thresholds: SsdThresholds,
    pub curve: Vec<SsdCurvePoint>,
}

#[inline]
fn round_dp(v: f64, digits: i32) -> f64 {
    let f = 10_f64.powi(digits);
    (v * f).round() / f
}

#[allow(clippy::too_many_arguments)]
pub fn solve_ssd_curve(
    bw_gbps: f64,
    base_lat_ms: f64,
    h2d_gbps: f64,
    record_bytes: usize,
    total_experts: usize,
    num_moe_layers: usize,
    topk_per_layer: usize,
    base_step_ms: f64,
    t_overlap_ms: f64,
    zipf_alpha: f64,
    ram_cache_gib: f64,
    vram_cache_gib: f64,
    tok_per_step: f64,
) -> SsdCurveSolution {
    let expert_gib = record_bytes as f64 / (1024u64.pow(3) as f64);
    let vram_experts = ((vram_cache_gib / expert_gib) as usize).min(total_experts);
    let ram_experts = ((ram_cache_gib / expert_gib) as usize).min(total_experts - vram_experts);
    let total_mem_experts = vram_experts + ram_experts;

    let ssd_ms_per_exp = (record_bytes as f64 / 1e9) / bw_gbps.max(0.1) * 1000.0;
    let h2d_ms_per_exp = (record_bytes as f64 / 1e9) / h2d_gbps.max(1.0) * 1000.0;
    let base_tok_s = tok_per_step / (base_step_ms / 1000.0);

    let mut curve = Vec::with_capacity(21);
    let mut thresholds = SsdThresholds {
        zero_slowdown: None,
        lt_5pct: None,
        lt_10pct: None,
        lt_25pct: None,
        lt_50pct: None,
    };
    let per_layer_total = (total_experts / num_moe_layers.max(1)).max(1);

    for pct in (0..=100).step_by(5) {
        let ssd_experts = (total_experts as f64 * pct as f64 / 100.0).round() as usize;
        let cached_experts = total_experts.saturating_sub(ssd_experts);
        let per_layer_cached = ((cached_experts as f64 / num_moe_layers.max(1) as f64).round()
            as usize)
            .min(per_layer_total);
        let p_miss = zipf_tail_miss_prob(per_layer_total, per_layer_cached, zipf_alpha);
        let exp_miss_per_layer = topk_per_layer as f64 * p_miss;

        let added_step_ms = if exp_miss_per_layer <= 1e-4 {
            0.0
        } else {
            let p_any = 1.0 - (1.0 - p_miss).powi(topk_per_layer as i32);
            let fetch_ms_layer =
                p_any * base_lat_ms + exp_miss_per_layer * (ssd_ms_per_exp + h2d_ms_per_exp);
            (fetch_ms_layer - p_any * t_overlap_ms).max(0.0) * num_moe_layers as f64
        };

        let pred_step_ms = base_step_ms + added_step_ms;
        let slowdown_pct = (pred_step_ms / base_step_ms - 1.0) * 100.0;
        let pred_tok_s = tok_per_step / (pred_step_ms / 1000.0);

        let pt = SsdCurvePoint {
            ssd_pct: pct,
            ssd_experts,
            ssd_gib: round_dp(ssd_experts as f64 * expert_gib, 2),
            cached_experts,
            cached_gib: round_dp(cached_experts as f64 * expert_gib, 2),
            miss_prob_pct: round_dp(p_miss * 100.0, 3),
            exp_misses_per_step: round_dp(exp_miss_per_layer * num_moe_layers as f64, 2),
            exposed_io_ms_per_step: round_dp(added_step_ms, 3),
            pred_step_ms: round_dp(pred_step_ms, 2),
            slowdown_pct: round_dp(slowdown_pct, 1),
            pred_tok_s: round_dp(pred_tok_s, 1),
        };
        if slowdown_pct <= 0.1 {
            thresholds.zero_slowdown = Some(pt.clone());
        }
        if slowdown_pct <= 5.0 {
            thresholds.lt_5pct = Some(pt.clone());
        }
        if slowdown_pct <= 10.0 {
            thresholds.lt_10pct = Some(pt.clone());
        }
        if slowdown_pct <= 25.0 {
            thresholds.lt_25pct = Some(pt.clone());
        }
        if slowdown_pct <= 50.0 {
            thresholds.lt_50pct = Some(pt.clone());
        }
        curve.push(pt);
    }

    let max_hidden =
        ((t_overlap_ms - base_lat_ms) / (ssd_ms_per_exp + h2d_ms_per_exp).max(1e-6)).max(0.0);

    SsdCurveSolution {
        max_experts_hidden_per_layer_overlap: round_dp(max_hidden, 3),
        total_mem_experts,
        base_tok_s: round_dp(base_tok_s, 1),
        thresholds,
        curve,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zipf_and_ssd_curve() {
        assert_eq!(zipf_tail_miss_prob(512, 512, 1.18), 0.0);
        assert_eq!(zipf_tail_miss_prob(512, 0, 1.18), 1.0);
        let p_alpha1 = zipf_tail_miss_prob(512, 256, 1.0);
        assert!(p_alpha1 > 0.0 && p_alpha1 < 1.0);

        let sol = solve_ssd_curve(
            27.27, 0.137, 14.35, 3_342_336, 14_848, 29, 8, 6.29, 0.14, 1.18, 32.0, 12.0, 2.26,
        );
        assert_eq!(sol.curve.len(), 21);
        assert_eq!(sol.curve[0].slowdown_pct, 0.0);
        assert!(sol.thresholds.lt_10pct.is_some());
    }
}
