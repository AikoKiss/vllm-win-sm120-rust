//! Exclusive Tier 0 VRAM expert cache manager (2-bit saturating LFU-CLOCK / 1-bit CLOCK)
//! and zero-allocation decode slot remapper.
//!
//! Ports the hot path of `vllm/models/mistral/mistral_large5/nvidia/expert_direct_storage.py`.

use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EvictPolicy {
    LfuClock,
    Clock,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DecodePrepareResult {
    /// Global expert IDs missing from Tier 0 (need RAM/SSD fetch into `miss_slots`).
    pub miss_gids: Vec<i64>,
    /// Target Tier 0 VRAM slot indices receiving `miss_gids`.
    pub miss_slots: Vec<i32>,
    /// Evicted global expert IDs to spill to Tier 1 RAM over D2H DMA.
    pub spill_gids: Vec<i64>,
    /// Tier 0 VRAM slot indices being evicted (matched 1:1 with `spill_gids`).
    pub spill_slots: Vec<i32>,
    /// Unique local expert IDs touched by this batch.
    pub unique_local_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpertCacheStats {
    pub evict_policy: &'static str,
    pub tier0_slots: usize,
    pub tier0_hits: u64,
    pub tier0_misses: u64,
    pub tier0_hit_rate: f64,
    pub tier0_evictions: u64,
}

/// Fast pure-Rust Tier 0 VRAM slot table + LFU-CLOCK victim selector.
#[derive(Debug)]
pub struct RustExpertTier0Cache {
    num_cache_slots: usize,
    num_experts_per_layer: usize,
    policy: EvictPolicy,
    disjoint_enabled: bool,
    slot_to_gid: Vec<i64>,
    slot_ref: Vec<u8>,
    gid_to_slot: FxHashMap<i64, i32>,
    peer_owned: FxHashSet<i64>,
    clock_hand: usize,
    // Reusable scratch sets to eliminate per-layer heap churn
    seen_local: Vec<u32>,
    seen_epoch: u32,
    pinned_epoch: Vec<u32>,
    cur_pinned_epoch: u32,
    // Telemetry
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

impl RustExpertTier0Cache {
    pub fn new(
        num_cache_slots: usize,
        num_experts_per_layer: usize,
        policy: EvictPolicy,
        disjoint_enabled: bool,
    ) -> Result<Self, String> {
        if num_cache_slots == 0 || num_experts_per_layer == 0 {
            return Err(
                "ValueError: num_cache_slots and num_experts_per_layer must be > 0".to_string(),
            );
        }
        Ok(Self {
            num_cache_slots,
            num_experts_per_layer,
            policy,
            disjoint_enabled,
            slot_to_gid: vec![-1; num_cache_slots],
            slot_ref: vec![0; num_cache_slots],
            gid_to_slot: FxHashMap::with_capacity_and_hasher(num_cache_slots, Default::default()),
            peer_owned: FxHashSet::default(),
            clock_hand: 0,
            seen_local: vec![0; num_experts_per_layer],
            seen_epoch: 0,
            pinned_epoch: vec![0; num_cache_slots],
            cur_pinned_epoch: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
        })
    }

    pub fn set_peer_owned(&mut self, gids: &[i64]) {
        self.peer_owned.clear();
        self.peer_owned.reserve(gids.len());
        for &g in gids {
            self.peer_owned.insert(g);
        }
    }

    #[inline]
    pub fn is_peer_owned(&self, gid: i64) -> bool {
        self.disjoint_enabled && self.peer_owned.contains(&gid)
    }

    #[inline]
    fn touch_slot(&mut self, s: usize, is_new: bool) {
        match self.policy {
            EvictPolicy::LfuClock => {
                self.slot_ref[s] = if is_new {
                    1
                } else {
                    (self.slot_ref[s] + 1).min(3)
                };
            }
            EvictPolicy::Clock => {
                self.slot_ref[s] = 1;
            }
        }
    }

    #[inline]
    fn next_seen_epoch(&mut self) -> u32 {
        self.seen_epoch = self.seen_epoch.wrapping_add(1);
        if self.seen_epoch == 0 {
            self.seen_local.fill(0);
            self.seen_epoch = 1;
        }
        self.seen_epoch
    }

    #[inline]
    fn next_pinned_epoch(&mut self) -> u32 {
        self.cur_pinned_epoch = self.cur_pinned_epoch.wrapping_add(1);
        if self.cur_pinned_epoch == 0 {
            self.pinned_epoch.fill(0);
            self.cur_pinned_epoch = 1;
        }
        self.cur_pinned_epoch
    }

    fn select_victims(&mut self, count: usize, pin_tag: u32) -> Result<Vec<i32>, String> {
        let cap = self.num_cache_slots;
        let mut chosen = Vec::with_capacity(count);
        // Pass 1: empty slots
        for _ in 0..cap {
            if chosen.len() >= count {
                return Ok(chosen);
            }
            let s = self.clock_hand;
            self.clock_hand = (s + 1) % cap;
            if self.slot_to_gid[s] == -1 && self.pinned_epoch[s] != pin_tag {
                self.pinned_epoch[s] = pin_tag;
                chosen.push(s as i32);
            }
        }
        // Pass 2: 2-bit LFU-CLOCK or 1-bit CLOCK sweep
        let max_attempts =
            cap * match self.policy {
                EvictPolicy::LfuClock => 6,
                EvictPolicy::Clock => 4,
            } + count;
        let mut attempts = 0usize;
        while chosen.len() < count && attempts < max_attempts {
            attempts += 1;
            let s = self.clock_hand;
            self.clock_hand = (s + 1) % cap;
            if self.pinned_epoch[s] == pin_tag {
                continue;
            }
            if self.slot_ref[s] > 0 {
                match self.policy {
                    EvictPolicy::LfuClock => self.slot_ref[s] -= 1,
                    EvictPolicy::Clock => self.slot_ref[s] = 0,
                }
                continue;
            }
            self.pinned_epoch[s] = pin_tag;
            chosen.push(s as i32);
        }
        if chosen.len() < count {
            return Err(format!(
                "RuntimeError: Tier 0 VRAM pool ({cap} slots) too small to allocate {count} victims"
            ));
        }
        Ok(chosen)
    }

    /// Single-pass decode prepare: dedup `topk_ids`, hit/miss lookup, LFU-CLOCK
    /// victim selection, spill list generation, and in-place remap into `out_slot_ids`.
    pub fn prepare_decode(
        &mut self,
        slab_layer_idx: usize,
        topk_ids: &[i32],
        out_slot_ids: &mut [i32],
    ) -> Result<DecodePrepareResult, String> {
        if out_slot_ids.len() < topk_ids.len() {
            return Err("ValueError: out_slot_ids shorter than topk_ids".to_string());
        }
        let base_gid = (slab_layer_idx * self.num_experts_per_layer) as i64;
        let e_per_layer = self.num_experts_per_layer as i32;
        let seen_tag = self.next_seen_epoch();
        let pin_tag = self.next_pinned_epoch();

        let mut miss_gids = Vec::new();
        let mut pinned_count = 0usize;
        let mut unique_local_count = 0usize;

        for &eid in topk_ids {
            if eid < 0 || eid >= e_per_layer {
                continue;
            }
            let ue = eid as usize;
            if self.seen_local[ue] == seen_tag {
                continue;
            }
            self.seen_local[ue] = seen_tag;
            unique_local_count += 1;
            let gid = base_gid + (eid as i64);
            if let Some(&slot) = self.gid_to_slot.get(&gid) {
                let su = slot as usize;
                self.touch_slot(su, false);
                self.pinned_epoch[su] = pin_tag;
                pinned_count += 1;
                self.hits += 1;
            } else {
                miss_gids.push(gid);
                self.misses += 1;
            }
        }

        if miss_gids.len() > self.num_cache_slots.saturating_sub(pinned_count) {
            return Err(format!(
                "RuntimeError: Decode batch needs {unique_local_count} unique experts > Tier 0 cache ({})",
                self.num_cache_slots
            ));
        }

        let mut miss_slots = Vec::with_capacity(miss_gids.len());
        let mut spill_gids = Vec::new();
        let mut spill_slots = Vec::new();
        if !miss_gids.is_empty() {
            let victims = self.select_victims(miss_gids.len(), pin_tag)?;
            for (&gid, &s) in miss_gids.iter().zip(victims.iter()) {
                let su = s as usize;
                let old_gid = self.slot_to_gid[su];
                if old_gid != -1 {
                    self.gid_to_slot.remove(&old_gid);
                    self.evictions += 1;
                    spill_gids.push(old_gid);
                    spill_slots.push(s);
                }
                self.slot_to_gid[su] = gid;
                self.touch_slot(su, true);
                self.gid_to_slot.insert(gid, s);
                miss_slots.push(s);
            }
        }

        // Write remapped slot IDs directly into caller's pinned CPU buffer.
        for (i, &eid) in topk_ids.iter().enumerate() {
            out_slot_ids[i] = if eid >= 0 && eid < e_per_layer {
                self.gid_to_slot
                    .get(&(base_gid + (eid as i64)))
                    .copied()
                    .unwrap_or(-1)
            } else {
                -1
            };
        }

        Ok(DecodePrepareResult {
            miss_gids,
            miss_slots,
            spill_gids,
            spill_slots,
            unique_local_count,
        })
    }

    pub fn stats(&self) -> ExpertCacheStats {
        let total = self.hits + self.misses;
        ExpertCacheStats {
            evict_policy: match self.policy {
                EvictPolicy::LfuClock => "lfu_clock",
                EvictPolicy::Clock => "clock",
            },
            tier0_slots: self.num_cache_slots,
            tier0_hits: self.hits,
            tier0_misses: self.misses,
            tier0_hit_rate: if total > 0 {
                ((self.hits as f64 / total as f64) * 10000.0).round() / 10000.0
            } else {
                0.0
            },
            tier0_evictions: self.evictions,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lfu_clock_protects_hot_expert() {
        let mut c = RustExpertTier0Cache::new(4, 16, EvictPolicy::LfuClock, false).unwrap();
        let mut out = [0i32; 4];
        // Load 0,1,2,3
        let r1 = c.prepare_decode(0, &[0, 1, 2, 3], &mut out).unwrap();
        assert_eq!(r1.miss_gids, vec![0, 1, 2, 3]);
        assert_eq!(out, [0, 1, 2, 3]);
        // Hit expert 0 twice more -> ref=3
        c.prepare_decode(0, &[0, 0, 0, 0], &mut out).unwrap();
        c.prepare_decode(0, &[0, 0, 0, 0], &mut out).unwrap();
        assert_eq!(c.slot_ref[0], 3);
        // Load expert 4 -> slot 0 must survive 2 sweeps; slot 1 (ref=1) evicted
        let r2 = c.prepare_decode(0, &[4, 0, -1, 99], &mut out).unwrap();
        assert_eq!(r2.miss_gids, vec![4]);
        assert_eq!(r2.spill_gids, vec![1]);
        assert_eq!(r2.spill_slots, vec![1]);
        // Expert 0 was pinned by the current batch so its LFU counter stays at 3.
        assert_eq!(c.slot_ref[0], 3);
        assert_eq!(out[2], -1);
        assert_eq!(out[3], -1);
    }

    #[test]
    fn test_clock_caps_ref_at_one() {
        let mut c = RustExpertTier0Cache::new(4, 16, EvictPolicy::Clock, false).unwrap();
        let mut out = [0i32; 2];
        c.prepare_decode(0, &[0, 1], &mut out).unwrap();
        c.prepare_decode(0, &[0, 0], &mut out).unwrap();
        c.prepare_decode(0, &[0, 0], &mut out).unwrap();
        assert_eq!(c.slot_ref[0], 1);
    }
}
