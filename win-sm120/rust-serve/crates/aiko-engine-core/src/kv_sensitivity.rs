//! 3-band sensitivity-aware tiered KV cache eviction policy & RAM KV budget estimator.
//!
//! Exact Rust port of `vllm/v1/kv_offload/cpu/policies/sensitivity.py`.

use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// `(band, capped_reuse, recency_rank, neg_position)` — lowest tuple evicts first.
pub type PriorityKey = (i32, i32, i64, i64);

#[derive(Debug)]
pub struct RustSensitivityPolicy {
    pub sink_tokens: i64,
    pub tail_tokens: i64,
    pub hot_reuse_threshold: i32,
    present: FxHashSet<u64>,
    ranks: FxHashMap<u64, PriorityKey>,
    positions: FxHashMap<u64, i64>,
    reuse_counts: FxHashMap<u64, i32>,
    evictable: FxHashSet<u64>,
    heap: BinaryHeap<Reverse<(PriorityKey, u64)>>,
    next_rank: i64,
}

impl RustSensitivityPolicy {
    pub fn new(sink_tokens: i64, tail_tokens: i64, hot_reuse_threshold: i32) -> Self {
        Self {
            sink_tokens,
            tail_tokens,
            hot_reuse_threshold,
            present: FxHashSet::default(),
            ranks: FxHashMap::default(),
            positions: FxHashMap::default(),
            reuse_counts: FxHashMap::default(),
            evictable: FxHashSet::default(),
            heap: BinaryHeap::new(),
            next_rank: 0,
        }
    }

    #[inline]
    fn compute_priority(
        &self,
        key: u64,
        recency: i64,
        position: Option<i64>,
        req_total_tokens: Option<i64>,
    ) -> PriorityKey {
        let reuse = self.reuse_counts.get(&key).copied().unwrap_or(0);
        let pos = position
            .or_else(|| self.positions.get(&key).copied())
            .unwrap_or(-1);
        let band = if (pos >= 0 && pos <= self.sink_tokens) || reuse >= self.hot_reuse_threshold {
            2
        } else if reuse >= 1
            || req_total_tokens.is_some_and(|tot| pos >= 0 && (tot - pos) <= self.tail_tokens)
        {
            1
        } else {
            0
        };
        let neg_pos = if pos >= 0 { -pos } else { 0 };
        (band, reuse.min(8), recency, neg_pos)
    }

    #[inline]
    fn is_current(&self, rank: PriorityKey, key: u64) -> bool {
        self.evictable.contains(&key) && self.ranks.get(&key).copied() == Some(rank)
    }

    fn maybe_compact(&mut self) {
        let min_thresh = 64usize.max(2 * self.evictable.len());
        if self.heap.len() < min_thresh {
            return;
        }
        self.rebuild_heap();
    }

    fn rebuild_heap(&mut self) {
        self.heap.clear();
        self.heap.reserve(self.evictable.len());
        for &key in &self.evictable {
            if let Some(&rk) = self.ranks.get(&key) {
                self.heap.push(Reverse((rk, key)));
            }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.present.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.present.is_empty()
    }

    #[inline]
    pub fn evictable_len(&self) -> usize {
        self.evictable.len()
    }

    pub fn insert(
        &mut self,
        key: u64,
        recency: i64,
        position: Option<i64>,
        req_total_tokens: Option<i64>,
        is_evictable: bool,
    ) {
        self.present.insert(key);
        if let Some(p) = position {
            self.positions.insert(key, p);
        }
        let rk = self.compute_priority(key, recency, position, req_total_tokens);
        self.ranks.insert(key, rk);
        if is_evictable {
            self.evictable.insert(key);
            self.heap.push(Reverse((rk, key)));
        }
    }

    pub fn remove(&mut self, key: u64) {
        self.present.remove(&key);
        self.ranks.remove(&key);
        self.positions.remove(&key);
        self.reuse_counts.remove(&key);
        self.evictable.remove(&key);
    }

    pub fn on_access(
        &mut self,
        key: u64,
        recency: i64,
        position: Option<i64>,
        req_total_tokens: Option<i64>,
    ) {
        if let Some(p) = position {
            self.positions.insert(key, p);
        }
        if self.present.contains(&key) {
            let rk = self.compute_priority(key, recency, position, req_total_tokens);
            self.ranks.insert(key, rk);
            if self.evictable.contains(&key) {
                self.heap.push(Reverse((rk, key)));
                self.maybe_compact();
            }
        }
    }

    pub fn on_finished_batch(
        &mut self,
        items: &[(u64, Option<i64>, bool)],
        req_total_tokens: Option<i64>,
    ) {
        let mut updated = 0usize;
        for &(key, pos, reused) in items {
            if !self.present.contains(&key) {
                continue;
            }
            if reused {
                *self.reuse_counts.entry(key).or_insert(0) += 1;
            }
            self.next_rank += 1;
            if let Some(p) = pos {
                self.positions.insert(key, p);
            }
            let rk = self.compute_priority(key, self.next_rank, pos, req_total_tokens);
            self.ranks.insert(key, rk);
            if self.evictable.contains(&key) {
                self.heap.push(Reverse((rk, key)));
                updated += 1;
            }
        }
        if updated >= 64.max(self.evictable.len() / 4) {
            self.rebuild_heap();
        } else {
            self.maybe_compact();
        }
    }

    pub fn mark_evictable(&mut self, key: u64) {
        if self.present.contains(&key) && self.evictable.insert(key) {
            if let Some(&rk) = self.ranks.get(&key) {
                self.heap.push(Reverse((rk, key)));
            }
        }
    }

    pub fn mark_non_evictable(&mut self, key: u64) {
        self.evictable.remove(&key);
    }

    /// Evict `n` lowest-priority non-protected keys with atomic rollback if fewer than `n` qualify.
    pub fn evict(&mut self, n: usize, protected: &FxHashSet<u64>) -> Option<Vec<u64>> {
        if n == 0 {
            return Some(Vec::new());
        }
        if self.evictable.len() < n {
            return None;
        }
        let mut evicted: Vec<(PriorityKey, u64)> = Vec::with_capacity(n);
        let mut skipped: Vec<Reverse<(PriorityKey, u64)>> = Vec::new();

        while evicted.len() < n {
            let Some(entry) = self.heap.pop() else {
                break;
            };
            let Reverse((rk, key)) = entry;
            if !self.is_current(rk, key) {
                continue;
            }
            if protected.contains(&key) {
                skipped.push(entry);
                continue;
            }
            evicted.push((rk, key));
            self.evictable.remove(&key);
        }

        for entry in skipped {
            self.heap.push(entry);
        }

        if evicted.len() < n {
            for (rk, key) in evicted {
                self.evictable.insert(key);
                self.heap.push(Reverse((rk, key)));
            }
            return None;
        }

        let mut out = Vec::with_capacity(n);
        for (_, key) in evicted {
            self.present.remove(&key);
            self.ranks.remove(&key);
            self.positions.remove(&key);
            self.reuse_counts.remove(&key);
            out.push(key);
        }
        self.maybe_compact();
        Some(out)
    }

    pub fn clear(&mut self) {
        self.present.clear();
        self.ranks.clear();
        self.positions.clear();
        self.reuse_counts.clear();
        self.evictable.clear();
        self.heap.clear();
        self.next_rank = 0;
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RamKvBudget {
    pub bytes_per_token: i64,
    pub tokens_per_gib: f64,
    pub available_ram_for_kv_gb: f64,
    pub recommended_ram_kv_gb: f64,
    pub max_tokens_in_recommended_ram: i64,
}

/// Estimate Tier 1 host RAM KV-cache capacity in tokens/GiB and max tokens.
#[allow(clippy::too_many_arguments)]
pub fn estimate_ram_kv_budget(
    num_layers: i64,
    num_kv_heads: i64,
    head_dim: i64,
    kv_dtype_bytes: i64,
    mla_latent_dim: Option<i64>,
    host_ram_gb: f64,
    expert_ram_cache_gb: f64,
    reserved_os_ram_gb: f64,
    target_kv_ram_gb: Option<f64>,
) -> RamKvBudget {
    let raw_bpt = match mla_latent_dim {
        Some(d) if d > 0 => num_layers * d * kv_dtype_bytes,
        _ => 2 * num_layers * num_kv_heads * head_dim * kv_dtype_bytes,
    };
    let bytes_per_token = raw_bpt.max(1);
    let gib = (1024u64.pow(3)) as f64;
    let tokens_per_gib = gib / (bytes_per_token as f64);
    let free_for_kv = (host_ram_gb - reserved_os_ram_gb - expert_ram_cache_gb).max(0.0);
    let chosen_gb = match target_kv_ram_gb {
        Some(t) => t.clamp(0.0, free_for_kv),
        None => free_for_kv.min(64.0),
    };
    RamKvBudget {
        bytes_per_token,
        tokens_per_gib: (tokens_per_gib * 10.0).round() / 10.0,
        available_ram_for_kv_gb: (free_for_kv * 100.0).round() / 100.0,
        recommended_ram_kv_gb: (chosen_gb * 100.0).round() / 100.0,
        max_tokens_in_recommended_ram: (chosen_gb * tokens_per_gib) as i64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_evicts_cold_middle_before_sink_and_hot() {
        let mut p = RustSensitivityPolicy::new(1024, 2048, 2);
        p.insert(1, 1, Some(0), Some(16384), true); // sink -> band 2
        p.insert(2, 2, Some(8000), Some(16384), true); // cold middle -> band 0
        p.insert(3, 3, Some(15500), Some(16384), true); // tail -> band 1
        p.insert(4, 4, Some(4000), Some(16384), true); // promoted to band 2
        p.on_finished_batch(&[(4, Some(4000), true), (4, Some(4000), true)], Some(16384));

        let ev = p.evict(2, &FxHashSet::default()).unwrap();
        assert_eq!(ev, vec![2, 3]);
    }

    #[test]
    fn test_atomic_rollback_on_protected() {
        let mut p = RustSensitivityPolicy::new(1024, 2048, 2);
        p.insert(1, 1, Some(4096), Some(16384), true);
        p.insert(2, 2, Some(8192), Some(16384), true);
        let mut prot = FxHashSet::default();
        prot.insert(1);
        assert!(p.evict(2, &prot).is_none());
        assert_eq!(p.evictable_len(), 2);
    }

    #[test]
    fn test_ram_kv_budget_nemochonk() {
        let b = estimate_ram_kv_budget(36, 1, 128, 2, Some(576), 189.4, 32.0, 24.0, None);
        assert_eq!(b.bytes_per_token, 41_472);
        assert!((b.tokens_per_gib - 25_890.8).abs() < 0.2);
        assert_eq!(b.recommended_ram_kv_gb, 64.0);
    }
}
