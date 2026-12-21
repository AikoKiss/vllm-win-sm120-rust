//! Online acceptance-adaptive Dynamic MTP controller.
//!
//! Exact Rust port of `vllm/v1/spec_decode/dynamic/adaptive_mtp.py`.
//! 100% lossless: target model verifies every drafted token identically.

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Parse `"1-2:3,3-6:2,7-12:1,13-16:0"` or `"1:3,2-4:2"` into `(lo, hi, k)` ranges.
pub fn parse_dynamic_mtp_schedule_env(spec: &str) -> Result<Vec<(i64, i64, i64)>, String> {
    let mut ranges = Vec::new();
    for raw_part in spec.split(',') {
        let part = raw_part.trim();
        if part.is_empty() {
            continue;
        }
        let Some((bs_part, k_part)) = part.split_once(':') else {
            return Err(format!(
                "ValueError: Invalid VLLM_DYNAMIC_MTP_SCHEDULE entry '{part}'; expected 'start-end:k' or 'bs:k'."
            ));
        };
        let bs_part = bs_part.trim();
        let k_val = k_part
            .trim()
            .parse::<i64>()
            .map_err(|_| format!("ValueError: invalid k value '{}'", k_part.trim()))?;
        let (lo_bs, hi_bs) = if let Some((lo_s, hi_s)) = bs_part.split_once('-') {
            let lo = lo_s
                .trim()
                .parse::<i64>()
                .map_err(|_| format!("ValueError: invalid lo bs '{}'", lo_s.trim()))?;
            let hi = hi_s
                .trim()
                .parse::<i64>()
                .map_err(|_| format!("ValueError: invalid hi bs '{}'", hi_s.trim()))?;
            (lo, hi)
        } else {
            let single = bs_part
                .parse::<i64>()
                .map_err(|_| format!("ValueError: invalid bs '{bs_part}'"))?;
            (single, single)
        };
        ranges.push((lo_bs, hi_bs, k_val));
    }
    if ranges.is_empty() {
        return Err(format!(
            "ValueError: Empty VLLM_DYNAMIC_MTP_SCHEDULE: '{spec}'"
        ));
    }
    Ok(ranges)
}

/// Compute `{k: max_batch_size}` for every `k` reachable at runtime.
pub fn reachable_k_max_batch_sizes(
    max_num_seqs: i64,
    max_k: i64,
    min_k: i64,
    batch_size_caps: Option<&[i64]>,
) -> BTreeMap<i64, i64> {
    let mut reachable = BTreeMap::new();
    if max_num_seqs <= 0 || max_k < 0 {
        return reachable;
    }
    let min_k_clamped = min_k.max(0).min(max_k);
    for bs in 1..=max_num_seqs {
        let cap = match batch_size_caps {
            Some(caps) if !caps.is_empty() => {
                let idx = (bs as usize).min(caps.len() - 1);
                caps[idx]
            }
            _ => max_k,
        }
        .clamp(0, max_k);
        let lo = min_k_clamped.min(cap);
        for k in lo..=cap {
            reachable.insert(k, bs);
        }
    }
    reachable
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DynamicMtpStats {
    pub current_k: i64,
    pub max_k: i64,
    pub min_k: i64,
    pub pos_ema: Vec<f64>,
    pub pos_obs: Vec<i64>,
    pub total_switches: i64,
    pub steps_by_k: BTreeMap<i64, i64>,
}

/// Configuration for [`DynamicMtpController`].
#[derive(Debug, Clone)]
pub struct DynamicMtpConfig {
    pub max_k: i64,
    pub min_k: i64,
    pub batch_size_caps: Option<Vec<i64>>,
    pub ema_alpha: f64,
    pub cooldown_steps: i64,
    pub probe_steps: i64,
    pub probe_threshold: f64,
    pub hysteresis_margin: f64,
    pub draft_cost_ratio: f64,
    pub verify_cost_ratio: f64,
    pub bs1_verify_cost_ratio: Option<f64>,
    pub batch_verify_slope: f64,
}

/// Zero-sync online acceptance-adaptive draft-depth controller for MTP.
#[derive(Debug, Clone)]
pub struct DynamicMtpController {
    pub max_k: i64,
    pub min_k: i64,
    pub batch_size_caps: Option<Vec<i64>>,
    pub ema_alpha: f64,
    pub cooldown_steps: i64,
    pub probe_steps: i64,
    pub probe_threshold: f64,
    pub hysteresis_margin: f64,
    pub draft_cost_ratio: f64,
    pub verify_cost_ratio: f64,
    pub bs1_verify_cost_ratio: Option<f64>,
    pub batch_verify_slope: f64,
    pub pos_ema: Vec<f64>,
    pub pos_obs: Vec<i64>,
    pub current_k: i64,
    pub steps_since_change: i64,
    pub high_accept_streak: i64,
    pub total_switches: i64,
    pub steps_by_k: FxHashMap<i64, i64>,
}

impl DynamicMtpController {
    pub fn new(cfg: DynamicMtpConfig) -> Result<Self, String> {
        if cfg.max_k <= 0 {
            return Err(format!("ValueError: max_k must be > 0, got {}", cfg.max_k));
        }
        let max_k = cfg.max_k;
        let min_k = cfg.min_k.clamp(0, max_k);
        let cooldown_steps = cfg.cooldown_steps.max(1);
        let probe_steps = cfg.probe_steps.max(1);
        let pos_ema = (0..max_k).map(|i| 0.78 * 0.85_f64.powi(i as i32)).collect();
        let pos_obs = vec![0i64; max_k as usize];
        let current_k = max_k.min(min_k.max(2));
        let mut steps_by_k = FxHashMap::default();
        for k in 0..=max_k {
            steps_by_k.insert(k, 0);
        }
        Ok(Self {
            max_k,
            min_k,
            batch_size_caps: cfg.batch_size_caps.filter(|v| !v.is_empty()),
            ema_alpha: cfg.ema_alpha,
            cooldown_steps,
            probe_steps,
            probe_threshold: cfg.probe_threshold,
            hysteresis_margin: cfg.hysteresis_margin.max(0.0),
            draft_cost_ratio: cfg.draft_cost_ratio.max(0.0),
            verify_cost_ratio: cfg.verify_cost_ratio.max(0.0),
            bs1_verify_cost_ratio: cfg.bs1_verify_cost_ratio.map(|v| v.max(0.0)),
            batch_verify_slope: cfg.batch_verify_slope.max(0.0),
            pos_ema,
            pos_obs,
            current_k,
            steps_since_change: cooldown_steps,
            high_accept_streak: 0,
            total_switches: 0,
            steps_by_k,
        })
    }

    #[inline]
    fn cap_for_batch(&self, batch_size: i64) -> i64 {
        let Some(ref caps) = self.batch_size_caps else {
            return self.max_k;
        };
        let idx = batch_size.max(1).min((caps.len() - 1) as i64) as usize;
        caps[idx].clamp(0, self.max_k)
    }

    #[inline]
    fn expected_tokens(&self, k: i64) -> f64 {
        let mut total = 1.0_f64;
        let mut survival = 1.0_f64;
        for i in 0..(k as usize) {
            survival *= self.pos_ema[i];
            total += survival;
        }
        total
    }

    #[inline]
    fn score(&self, k: i64, batch_size: i64) -> f64 {
        let per_draft_cost = if batch_size == 1 {
            if let Some(bs1_v) = self.bs1_verify_cost_ratio {
                bs1_v + self.draft_cost_ratio
            } else {
                self.verify_cost_ratio * (1.0 + self.batch_verify_slope * 0.0)
                    + self.draft_cost_ratio
            }
        } else {
            self.verify_cost_ratio
                * (1.0 + self.batch_verify_slope * (batch_size - 1).max(0) as f64)
                + self.draft_cost_ratio
        };
        let cost = 1.0 + per_draft_cost * (k as f64);
        self.expected_tokens(k) / cost
    }

    /// Update per-position conditional acceptance EMAs from one request.
    pub fn observe(&mut self, num_draft_tokens: i64, num_accepted: i64) {
        if num_draft_tokens <= 0 {
            return;
        }
        let n_draft = num_draft_tokens.min(self.max_k) as usize;
        let n_acc = num_accepted.clamp(0, n_draft as i64) as usize;
        let alpha = self.ema_alpha;

        for j in 0..n_acc {
            self.pos_ema[j] = (1.0 - alpha) * self.pos_ema[j] + alpha * 1.0;
            self.pos_obs[j] += 1;
        }

        let mut last_obs = n_acc as i64 - 1;
        if n_acc < n_draft {
            self.pos_ema[n_acc] *= 1.0 - alpha;
            self.pos_obs[n_acc] += 1;
            last_obs = n_acc as i64;
        }

        let start = (last_obs + 1).max(0) as usize;
        let decay_alpha = alpha * 0.25;
        for j in start..(self.max_k as usize) {
            let anchor = (self.pos_ema[j - 1] * 0.85).max(0.05);
            self.pos_ema[j] = (1.0 - decay_alpha) * self.pos_ema[j] + decay_alpha * anchor;
        }
    }

    /// Select optimal draft depth `k` for the current scheduled batch.
    pub fn select_k(&mut self, batch_size: i64) -> i64 {
        let bs = batch_size.max(1);
        let cap = self.cap_for_batch(bs);
        let lo = self.min_k.min(cap);
        let old_k = self.current_k;

        if self.current_k > cap {
            self.current_k = cap;
            self.steps_since_change = 0;
            self.high_accept_streak = 0;
        } else if self.current_k < lo {
            self.current_k = lo;
            self.steps_since_change = 0;
            self.high_accept_streak = 0;
        } else {
            let mut best_k = self.current_k;
            let mut best_score = self.score(self.current_k, bs);
            for k in lo..=cap {
                let sc = self.score(k, bs);
                if sc > best_score {
                    best_score = sc;
                    best_k = k;
                }
            }

            let cur_score = self.score(self.current_k, bs);
            let mut switched = false;
            if best_k != self.current_k
                && self.steps_since_change >= self.cooldown_steps
                && best_score >= cur_score * (1.0 + self.hysteresis_margin)
            {
                self.current_k += if best_k > self.current_k { 1 } else { -1 };
                self.steps_since_change = 0;
                self.high_accept_streak = 0;
                switched = true;
            }

            if !switched {
                if self.current_k > 0
                    && self.current_k < cap
                    && self.pos_ema[(self.current_k - 1) as usize] >= self.probe_threshold
                {
                    self.high_accept_streak += 1;
                    if self.high_accept_streak >= self.probe_steps
                        && self.steps_since_change >= self.cooldown_steps
                    {
                        self.current_k += 1;
                        self.steps_since_change = 0;
                        self.high_accept_streak = 0;
                        switched = true;
                    }
                } else {
                    self.high_accept_streak = 0;
                }
            }

            if !switched {
                self.steps_since_change += 1;
            }
        }

        if self.current_k != old_k {
            self.total_switches += 1;
        }

        *self.steps_by_k.entry(self.current_k).or_insert(0) += 1;
        self.current_k
    }

    pub fn stats(&self) -> DynamicMtpStats {
        let pos_ema = self
            .pos_ema
            .iter()
            .map(|x| (x * 10000.0).round() / 10000.0)
            .collect();
        let steps_by_k: BTreeMap<i64, i64> =
            self.steps_by_k.iter().map(|(&k, &v)| (k, v)).collect();
        DynamicMtpStats {
            current_k: self.current_k,
            max_k: self.max_k,
            min_k: self.min_k,
            pos_ema,
            pos_obs: self.pos_obs.clone(),
            total_switches: self.total_switches,
            steps_by_k,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_schedule() {
        let r = parse_dynamic_mtp_schedule_env("1:5, 2-8:2, 9-32:1, 33-64:0").unwrap();
        assert_eq!(r, vec![(1, 1, 5), (2, 8, 2), (9, 32, 1), (33, 64, 0)]);
        assert!(parse_dynamic_mtp_schedule_env("").is_err());
        assert!(parse_dynamic_mtp_schedule_env("bad").is_err());
    }

    #[test]
    fn test_reachable_k() {
        let mut caps = vec![0i64; 65];
        for c in &mut caps[1..=1] {
            *c = 5;
        }
        for c in &mut caps[2..=8] {
            *c = 2;
        }
        for c in &mut caps[9..=32] {
            *c = 1;
        }
        let r = reachable_k_max_batch_sizes(64, 5, 1, Some(&caps));
        assert_eq!(r.get(&5), Some(&1));
        assert_eq!(r.get(&2), Some(&8));
        assert_eq!(r.get(&1), Some(&32));
        assert_eq!(r.get(&0), Some(&64));
    }

    #[test]
    fn test_controller_adapts_and_caps() {
        let mut caps = vec![0i64; 17];
        caps[1] = 5;
        for c in &mut caps[2..=4] {
            *c = 2;
        }
        let mut ctrl = DynamicMtpController::new(DynamicMtpConfig {
            max_k: 5,
            min_k: 1,
            batch_size_caps: Some(caps),
            ema_alpha: 0.15,
            cooldown_steps: 2,
            probe_steps: 4,
            probe_threshold: 0.6,
            hysteresis_margin: 0.02,
            draft_cost_ratio: 0.05,
            verify_cost_ratio: 0.14,
            bs1_verify_cost_ratio: Some(0.025),
            batch_verify_slope: 0.45,
        })
        .unwrap();

        for _ in 0..20 {
            ctrl.observe(5, 5);
        }
        assert!(ctrl.select_k(1) >= 3);
        assert_eq!(ctrl.select_k(8), 0);
        assert!(ctrl.stats().total_switches >= 1);
    }

    #[test]
    fn test_invalid_max_k() {
        let res = DynamicMtpController::new(DynamicMtpConfig {
            max_k: 0,
            min_k: 0,
            batch_size_caps: None,
            ema_alpha: 0.15,
            cooldown_steps: 4,
            probe_steps: 10,
            probe_threshold: 0.62,
            hysteresis_margin: 0.02,
            draft_cost_ratio: 0.08,
            verify_cost_ratio: 0.035,
            bs1_verify_cost_ratio: None,
            batch_verify_slope: 0.08,
        });
        assert!(res.is_err());
    }
}
