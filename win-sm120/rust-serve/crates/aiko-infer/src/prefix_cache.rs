//! Lossless Hybrid GPU KV + Host-RAM GDP Prefix Cache (`KV_BLOCK_SIZE = 64`).
//!
//! Stores zero extra permanent GPU VRAM:
//! - Reuses existing physical KV/indexer blocks (`0..num_kv_blocks`) via refcounting + LRU eviction.
//! - Stores GDP recurrent/conv state snapshots + `last_hidden_bf16` in bounded host RAM
//!   (`AIKO_PREFIX_GDP_SLOTS`, default `64` snapshots × ~28–30 MiB ≈ 1.8 GiB DDR5).
//! - Verifies exact token-by-token equality + `mm_salt` on every block hit (zero hash-collision risk).

use crate::model::KV_BLOCK_SIZE;
use std::collections::HashMap;
use std::sync::Arc;

/// Default maximum host-RAM GDP snapshots (each ~28–30 MiB depending on GDP layer count).
pub const DEFAULT_MAX_GDP_SNAPS: usize = 64;

#[inline]
fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Computes a strong 128-bit chained hash over `(parent, block_tokens[..64], mm_salt)`.
/// Exact token comparison is still performed on lookup to guarantee zero collisions.
pub fn hash_block(parent: u128, tokens: &[u32; KV_BLOCK_SIZE], mm_salt: u64) -> u128 {
    let mut lo = (parent as u64) ^ mix64(mm_salt ^ 0xA1C0_51E0_0000_0001);
    let mut hi = ((parent >> 64) as u64) ^ mix64(mm_salt.wrapping_add(0x9E37_79B9_7F4A_7C15));
    for (i, &tok) in tokens.iter().enumerate() {
        let t = tok as u64;
        lo = mix64(lo ^ t.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        hi = mix64(hi.rotate_left(17) ^ t.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (i as u64));
    }
    ((hi as u128) << 64) | (lo as u128)
}

/// Precompute chained 128-bit block hashes for every full 64-token block in `tokens`
/// so HTTP ingress threads can offload hashing from the GPU worker critical path.
pub fn precompute_block_hashes(tokens: &[u32], mm_salt: u64) -> Vec<u128> {
    let n_full = tokens.len() / KV_BLOCK_SIZE;
    let mut out = Vec::with_capacity(n_full);
    let mut parent = 0u128;
    for b in 0..n_full {
        let start = b * KV_BLOCK_SIZE;
        let arr: &[u32; KV_BLOCK_SIZE] = tokens[start..start + KV_BLOCK_SIZE]
            .try_into()
            .expect("slice len == KV_BLOCK_SIZE");
        let h = hash_block(parent, arr, mm_salt);
        out.push(h);
        parent = h;
    }
    out
}

/// Saved GDP + hidden snapshot captured at an exact `KV_BLOCK_SIZE` token boundary:
/// `(boundary_tokens, conv_bytes, ssm_bytes, last_hidden_bf16)`.
pub type PendingGdpSnap = (usize, Arc<Vec<u8>>, Arc<Vec<u8>>, Arc<Vec<u8>>);

/// Host-RAM snapshot of all GDP layers' conv + SSM states and the final-normed
/// hidden state at the last token of a cached 64-token block boundary.
pub struct GdpSnapshot {
    pub conv_bytes: Arc<Vec<u8>>,
    pub ssm_bytes: Arc<Vec<u8>>,
    pub last_hidden_bf16: Arc<Vec<u8>>,
    pub mtp_cached: bool,
    pub last_access: u64,
}

struct CachedBlock {
    phys_block: i32,
    tokens: [u32; KV_BLOCK_SIZE],
    mm_salt: u64,
    ref_count: u32,
    last_access: u64,
    mtp_cached: bool,
}

/// Result of a longest-prefix lookup that has a valid host-RAM GDP snapshot at its end.
pub struct PrefixMatch {
    /// Number of full 64-token blocks matched (`hit_tokens = hit_blocks.len() * 64`).
    pub hit_blocks: Vec<i32>,
    /// Block hashes corresponding 1-to-1 to `hit_blocks` (for later unpin/commit).
    pub block_hashes: Vec<u128>,
    /// Whether `mtp_kv_bf16` and `mtp_idx_k` are populated for all matched blocks.
    pub mtp_cached: bool,
    /// Zero-copy Arc handle to GDP conv state bytes (host RAM).
    pub conv_bytes: Arc<Vec<u8>>,
    /// Zero-copy Arc handle to GDP SSM state bytes (host RAM).
    pub ssm_bytes: Arc<Vec<u8>>,
    /// Zero-copy Arc handle to final-normed BF16 hidden state at token `hit_tokens - 1`.
    pub last_hidden_bf16: Arc<Vec<u8>>,
}

impl PrefixMatch {
    #[inline]
    pub fn hit_tokens(&self) -> usize {
        self.hit_blocks.len() * KV_BLOCK_SIZE
    }

    #[inline]
    pub fn is_linear(&self) -> bool {
        self.hit_blocks
            .iter()
            .enumerate()
            .all(|(i, &pb)| pb == i as i32)
    }
}

pub struct PrefixCache {
    enabled: bool,
    max_cached_blocks: usize,
    max_gdp_snaps: usize,
    clock: u64,
    eviction_count: u64,
    blocks: HashMap<u128, CachedBlock>,
    phys_to_hash: HashMap<i32, u128>,
    gdp_snaps: HashMap<u128, GdpSnapshot>,
}

impl PrefixCache {
    pub fn new(num_kv_blocks: usize) -> Self {
        let max_gdp_snaps: usize = std::env::var("AIKO_PREFIX_GDP_SLOTS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_MAX_GDP_SNAPS);
        let enabled = max_gdp_snaps > 0 && num_kv_blocks >= 4;
        // Allow caching up to 75% of the KV pool when idle; any unpinned blocks are evicted on demand.
        let max_cached_blocks = (num_kv_blocks * 3) / 4;
        Self {
            enabled,
            max_cached_blocks,
            max_gdp_snaps,
            clock: 1,
            eviction_count: 0,
            blocks: HashMap::new(),
            phys_to_hash: HashMap::new(),
            gdp_snaps: HashMap::new(),
        }
    }

    #[inline]
    pub fn eviction_count(&self) -> u64 {
        self.eviction_count
    }

    pub fn total_parked_bytes(&self, bytes_per_kv_block: u64) -> u64 {
        let kv_b = (self.blocks.len() as u64).saturating_mul(bytes_per_kv_block);
        let gdp_b: u64 = self
            .gdp_snaps
            .values()
            .map(|s| (s.conv_bytes.len() + s.ssm_bytes.len() + s.last_hidden_bf16.len()) as u64)
            .sum();
        kv_b.saturating_add(gdp_b)
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled && !crate::capture::StepCaptureCfg::any_env_set()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    #[inline]
    pub fn cached_block_count(&self) -> usize {
        self.blocks.len()
    }

    #[inline]
    pub fn gdp_snap_count(&self) -> usize {
        self.gdp_snaps.len()
    }

    #[inline]
    pub fn contains_phys(&self, phys_block: i32) -> bool {
        self.phys_to_hash.contains_key(&phys_block)
    }

    #[inline]
    pub fn is_phys_pinned(&self, phys_block: i32) -> bool {
        self.phys_to_hash
            .get(&phys_block)
            .and_then(|h| self.blocks.get(h))
            .is_some_and(|b| b.ref_count > 0)
    }

    fn next_tick(&mut self) -> u64 {
        let t = self.clock;
        self.clock = self.clock.wrapping_add(1);
        t
    }

    /// Find the longest cached prefix of full 64-token blocks with `hit_tokens < tokens.len()`
    /// that ends at a block possessing a host-RAM GDP snapshot.
    /// Does NOT pin yet; call `pin_hashes` if you accept the match.
    pub fn match_prefix(&mut self, tokens: &[u32], mm_salt: u64) -> Option<PrefixMatch> {
        self.match_prefix_hashed(tokens, mm_salt, &[])
    }

    /// Same as `match_prefix`, reusing HTTP-thread `pre_hashes` when provided (still verifying
    /// exact token-by-token `[u32; 64]` equality + `mm_salt` on every hit).
    pub fn match_prefix_hashed(
        &mut self,
        tokens: &[u32],
        mm_salt: u64,
        pre_hashes: &[u128],
    ) -> Option<PrefixMatch> {
        if !self.is_enabled() || tokens.len() <= KV_BLOCK_SIZE || self.gdp_snaps.is_empty() {
            return None;
        }
        // Leave at least 1 token un-cached so logits for `tokens.len() - 1` are always computed.
        let max_full = (tokens.len() - 1) / KV_BLOCK_SIZE;
        let mut parent = 0u128;
        let mut chain_phys: Vec<i32> = Vec::with_capacity(max_full);
        let mut chain_hashes: Vec<u128> = Vec::with_capacity(max_full);
        let mut best_len = 0usize;
        let mut all_mtp = true;
        let mut best_all_mtp = false;

        for b in 0..max_full {
            let start = b * KV_BLOCK_SIZE;
            let arr: &[u32; KV_BLOCK_SIZE] = tokens[start..start + KV_BLOCK_SIZE]
                .try_into()
                .expect("slice len == KV_BLOCK_SIZE");
            let h = if b < pre_hashes.len() {
                pre_hashes[b]
            } else {
                hash_block(parent, arr, mm_salt)
            };
            let Some(entry) = self.blocks.get(&h) else {
                break;
            };
            if entry.mm_salt != mm_salt || &entry.tokens != arr {
                break;
            }
            all_mtp &= entry.mtp_cached;
            chain_phys.push(entry.phys_block);
            chain_hashes.push(h);
            if let Some(snap) = self.gdp_snaps.get(&h) {
                best_len = b + 1;
                best_all_mtp = all_mtp && snap.mtp_cached;
            }
            parent = h;
        }

        if best_len == 0 {
            return None;
        }
        let tick = self.next_tick();
        chain_phys.truncate(best_len);
        chain_hashes.truncate(best_len);
        for &h in &chain_hashes {
            if let Some(e) = self.blocks.get_mut(&h) {
                e.last_access = tick;
            }
        }
        let last_h = chain_hashes[best_len - 1];
        let snap = self.gdp_snaps.get_mut(&last_h)?;
        snap.last_access = tick;
        Some(PrefixMatch {
            hit_blocks: chain_phys,
            block_hashes: chain_hashes,
            mtp_cached: best_all_mtp,
            conv_bytes: Arc::clone(&snap.conv_bytes),
            ssm_bytes: Arc::clone(&snap.ssm_bytes),
            last_hidden_bf16: Arc::clone(&snap.last_hidden_bf16),
        })
    }

    pub fn pin_hashes(&mut self, hashes: &[u128]) {
        let tick = self.next_tick();
        for &h in hashes {
            if let Some(e) = self.blocks.get_mut(&h) {
                e.ref_count = e.ref_count.saturating_add(1);
                e.last_access = tick;
            }
        }
    }

    pub fn unpin_hashes(&mut self, hashes: &[u128]) {
        for &h in hashes {
            if let Some(e) = self.blocks.get_mut(&h) {
                e.ref_count = e.ref_count.saturating_sub(1);
            }
        }
    }

    /// Remove and return the physical block ID of the oldest unpinned cached block.
    pub fn evict_one_unpinned(&mut self) -> Option<i32> {
        let victim = self
            .blocks
            .iter()
            .filter(|(_, b)| b.ref_count == 0)
            .min_by_key(|(_, b)| b.last_access)
            .map(|(&h, _)| h)?;
        let entry = self.blocks.remove(&victim)?;
        self.phys_to_hash.remove(&entry.phys_block);
        self.gdp_snaps.remove(&victim);
        self.eviction_count = self.eviction_count.saturating_add(1);
        Some(entry.phys_block)
    }

    /// Evict a specific physical block if it is currently cached and unpinned.
    /// Returns `true` if the block was evicted and is now free to reuse.
    pub fn evict_specific_if_unpinned(&mut self, phys_block: i32) -> bool {
        let Some(&h) = self.phys_to_hash.get(&phys_block) else {
            return false;
        };
        if self.blocks.get(&h).is_some_and(|b| b.ref_count > 0) {
            return false;
        }
        self.phys_to_hash.remove(&phys_block);
        self.blocks.remove(&h);
        self.gdp_snaps.remove(&h);
        self.eviction_count = self.eviction_count.saturating_add(1);
        true
    }

    fn evict_gdp_if_full(&mut self) {
        while self.gdp_snaps.len() >= self.max_gdp_snaps {
            let Some(victim) = self
                .gdp_snaps
                .iter()
                .min_by_key(|(_, s)| s.last_access)
                .map(|(&h, _)| h)
            else {
                break;
            };
            self.gdp_snaps.remove(&victim);
            self.eviction_count = self.eviction_count.saturating_add(1);
        }
    }

    /// Immediately publish full blocks `0..n_full` of an *active* (still-decoding) sequence into
    /// the cache with `ref_count = 1`, plus its host-RAM GDP snapshot, so concurrent requests
    /// arriving while this sequence decodes can immediately hit its shared prefix.
    ///
    /// Returns `(updated_pinned_hashes, evicted_phys_blocks_to_free)`.
    /// Any block whose hash already exists in cache on a *different* physical block is left alone
    /// (the active sequence retains ownership of its own physical block until `commit_and_free`).
    #[allow(clippy::too_many_arguments)]
    pub fn publish_active_prefix(
        &mut self,
        tokens: &[u32],
        mm_salt: u64,
        block_table: &[i32],
        n_full: usize,
        mtp_cached: bool,
        snap: Option<PendingGdpSnap>,
        already_pinned_hashes: &[u128],
    ) -> (Vec<u128>, Vec<i32>) {
        let mut evicted_to_free = Vec::new();
        let mut pinned = already_pinned_hashes.to_vec();
        if !self.enabled || n_full == 0 {
            return (pinned, evicted_to_free);
        }
        let max_n = n_full
            .min(tokens.len() / KV_BLOCK_SIZE)
            .min(block_table.len());
        let tick = self.next_tick();
        let mut parent = 0u128;
        let mut snap_hash: Option<u128> = None;
        let snap_blocks = snap.as_ref().map(|(tok_cnt, _, _, _)| tok_cnt / KV_BLOCK_SIZE);
        let mut contiguous_pinned = true;

        for b in 0..max_n {
            let start = b * KV_BLOCK_SIZE;
            let arr: &[u32; KV_BLOCK_SIZE] = tokens[start..start + KV_BLOCK_SIZE]
                .try_into()
                .expect("slice len == KV_BLOCK_SIZE");
            let h = hash_block(parent, arr, mm_salt);
            let pb = block_table[b];

            if b < already_pinned_hashes.len() && already_pinned_hashes[b] == h {
                if let Some(e) = self.blocks.get_mut(&h) {
                    e.last_access = tick;
                    if mtp_cached {
                        e.mtp_cached = true;
                    }
                }
            } else if let Some(existing) = self.blocks.get_mut(&h) {
                existing.last_access = tick;
                if mtp_cached {
                    existing.mtp_cached = true;
                }
                if existing.phys_block == pb && contiguous_pinned {
                    existing.ref_count = existing.ref_count.saturating_add(1);
                    if b == pinned.len() {
                        pinned.push(h);
                    }
                } else {
                    contiguous_pinned = false;
                }
            } else if contiguous_pinned {
                while self.blocks.len() >= self.max_cached_blocks {
                    if let Some(ev_pb) = self.evict_one_unpinned() {
                        evicted_to_free.push(ev_pb);
                    } else {
                        break;
                    }
                }
                if self.blocks.len() >= self.max_cached_blocks {
                    contiguous_pinned = false;
                } else {
                    if let Some(old_h) = self.phys_to_hash.insert(pb, h) {
                        self.blocks.remove(&old_h);
                        self.gdp_snaps.remove(&old_h);
                    }
                    self.blocks.insert(
                        h,
                        CachedBlock {
                            phys_block: pb,
                            tokens: *arr,
                            mm_salt,
                            ref_count: 1,
                            last_access: tick,
                            mtp_cached,
                        },
                    );
                    if b == pinned.len() {
                        pinned.push(h);
                    }
                }
            }
            if snap_blocks == Some(b + 1) && self.blocks.contains_key(&h) {
                snap_hash = Some(h);
            }
            parent = h;
        }

        if let (Some(sh), Some((_, conv_bytes, ssm_bytes, last_hidden_bf16))) = (snap_hash, snap) {
            if !self.gdp_snaps.contains_key(&sh) {
                self.evict_gdp_if_full();
            }
            self.gdp_snaps.insert(
                sh,
                GdpSnapshot {
                    conv_bytes,
                    ssm_bytes,
                    last_hidden_bf16,
                    mtp_cached,
                    last_access: tick,
                },
            );
        }

        (pinned, evicted_to_free)
    }

    /// Insert newly populated full blocks (indices `0..n_full` of `block_table`) into the cache,
    /// returning the list of physical blocks that were NOT adopted into the cache (and should be
    /// returned to `free_kv_blocks`), plus the list of cached block hashes now belonging to the
    /// prefix `0..n_full` (if pinned or tracked).
    ///
    /// Note: Caller must NOT include blocks that are still in `free_kv_blocks`; every block in
    /// `block_table[..n_full]` must either already be pinned in this cache (with matching hash) or
    /// exclusively owned by the finishing request.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_prefix_blocks(
        &mut self,
        tokens: &[u32],
        mm_salt: u64,
        block_table: &[i32],
        n_full: usize,
        mtp_cached: bool,
        snap: Option<PendingGdpSnap>,
        already_pinned_hashes: &[u128],
    ) -> Vec<i32> {
        let mut to_free = Vec::new();
        if !self.enabled || n_full == 0 {
            // Unpin any previously pinned blocks and return non-cached ones to caller to free.
            let pinned_len = already_pinned_hashes.len();
            self.unpin_hashes(already_pinned_hashes);
            for &pb in &block_table[pinned_len.min(block_table.len())..] {
                if !self.phys_to_hash.contains_key(&pb) {
                    to_free.push(pb);
                }
            }
            return to_free;
        }
        let max_n = n_full
            .min(tokens.len() / KV_BLOCK_SIZE)
            .min(block_table.len());
        let tick = self.next_tick();
        let mut parent = 0u128;
        let mut snap_hash: Option<u128> = None;
        let snap_blocks = snap.as_ref().map(|(tok_cnt, _, _, _)| tok_cnt / KV_BLOCK_SIZE);

        for b in 0..max_n {
            let start = b * KV_BLOCK_SIZE;
            let arr: &[u32; KV_BLOCK_SIZE] = tokens[start..start + KV_BLOCK_SIZE]
                .try_into()
                .expect("slice len == KV_BLOCK_SIZE");
            let h = hash_block(parent, arr, mm_salt);
            let pb = block_table[b];

            if b < already_pinned_hashes.len() && already_pinned_hashes[b] == h {
                if let Some(e) = self.blocks.get_mut(&h) {
                    e.last_access = tick;
                    if mtp_cached {
                        e.mtp_cached = true;
                    }
                }
            } else if let Some(existing) = self.blocks.get_mut(&h) {
                // Another identical block is already cached! Free this duplicate physical block.
                existing.last_access = tick;
                if mtp_cached {
                    existing.mtp_cached = true;
                }
                if existing.phys_block != pb {
                    to_free.push(pb);
                }
            } else {
                // Evict oldest unpinned block if cache is at its soft cap.
                while self.blocks.len() >= self.max_cached_blocks {
                    if let Some(ev_pb) = self.evict_one_unpinned() {
                        to_free.push(ev_pb);
                    } else {
                        break;
                    }
                }
                if self.blocks.len() >= self.max_cached_blocks {
                    to_free.push(pb);
                } else {
                    // Clean up stale phys mapping if any (should not happen for owned blocks).
                    if let Some(old_h) = self.phys_to_hash.insert(pb, h) {
                        self.blocks.remove(&old_h);
                        self.gdp_snaps.remove(&old_h);
                    }
                    self.blocks.insert(
                        h,
                        CachedBlock {
                            phys_block: pb,
                            tokens: *arr,
                            mm_salt,
                            ref_count: 0,
                            last_access: tick,
                            mtp_cached,
                        },
                    );
                }
            }
            if snap_blocks == Some(b + 1) && self.blocks.contains_key(&h) {
                snap_hash = Some(h);
            }
            parent = h;
        }

        // Release pins from the request's prefix match.
        self.unpin_hashes(already_pinned_hashes);

        // Free any tail blocks allocated beyond `max_n`.
        for &pb in &block_table[max_n..] {
            if !self.phys_to_hash.contains_key(&pb) {
                to_free.push(pb);
            }
        }

        // Store the host-RAM GDP snapshot at its exact block boundary hash.
        if let (Some(sh), Some((_, conv_bytes, ssm_bytes, last_hidden_bf16))) = (snap_hash, snap) {
            if !self.gdp_snaps.contains_key(&sh) {
                self.evict_gdp_if_full();
            }
            self.gdp_snaps.insert(
                sh,
                GdpSnapshot {
                    conv_bytes,
                    ssm_bytes,
                    last_hidden_bf16,
                    mtp_cached,
                    last_access: tick,
                },
            );
        }

        to_free
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_tokens(n: usize, seed: u32) -> Vec<u32> {
        (0..n).map(|i| seed.wrapping_mul(1000) + (i as u32)).collect()
    }

    #[test]
    fn longest_prefix_match_and_mm_salt_isolation() {
        let mut cache = PrefixCache::new(64);
        let t1 = mk_tokens(200, 1); // 3 full blocks (192 toks) + 8 tail
        let bt1 = vec![0, 1, 2, 3];
        let snap = Some((
            192,
            Arc::new(vec![1u8; 8]),
            Arc::new(vec![2u8; 16]),
            Arc::new(vec![3u8; 6]),
        ));
        let freed = cache.commit_prefix_blocks(&t1, 0, &bt1, 3, true, snap, &[]);
        assert_eq!(freed, vec![3]);
        assert_eq!(cache.cached_block_count(), 3);
        assert_eq!(cache.gdp_snap_count(), 1);

        // Same prefix, longer prompt -> hits all 192 tokens linearly.
        let mut t2 = t1[..192].to_vec();
        t2.extend(mk_tokens(30, 9));
        let m = cache.match_prefix(&t2, 0).expect("should hit");
        assert_eq!(m.hit_tokens(), 192);
        assert!(m.is_linear());
        assert!(m.mtp_cached);
        assert_eq!(*m.conv_bytes, vec![1u8; 8]);
        assert_eq!(*m.ssm_bytes, vec![2u8; 16]);
        assert_eq!(*m.last_hidden_bf16, vec![3u8; 6]);

        // Different mm_salt -> must miss!
        assert!(cache.match_prefix(&t2, 42).is_none());

        // Exact length == cached tokens -> must leave at least 1 token uncached (no snapshot at block 1).
        assert!(cache.match_prefix(&t1[..192], 0).is_none());
    }

    #[test]
    fn publish_active_prefix_shares_and_unpins_cleanly() {
        let mut cache = PrefixCache::new(64);
        let t1 = mk_tokens(200, 7);
        let bt1 = vec![0, 1, 2, 3];
        let snap = Some((
            192,
            Arc::new(vec![5u8; 8]),
            Arc::new(vec![6u8; 16]),
            Arc::new(vec![7u8; 6]),
        ));
        let (pinned, evicted) = cache.publish_active_prefix(&t1, 0, &bt1, 3, true, snap, &[]);
        assert!(evicted.is_empty());
        assert_eq!(pinned.len(), 3);
        assert!(cache.is_phys_pinned(0));
        assert!(cache.is_phys_pinned(2));

        // Second concurrent request immediately hits the published active prefix!
        let mut t2 = t1[..192].to_vec();
        t2.extend(mk_tokens(20, 13));
        let m2 = cache.match_prefix(&t2, 0).expect("active prefix should hit");
        assert_eq!(m2.hit_tokens(), 192);
        assert!(m2.mtp_cached);
        cache.pin_hashes(&m2.block_hashes);

        // First request finishes and releases its pins; blocks stay pinned by req 2.
        let freed1 = cache.commit_prefix_blocks(&t1, 0, &bt1, 3, true, None, &pinned);
        assert_eq!(freed1, vec![3]);
        assert!(cache.is_phys_pinned(0));

        // Second request finishes; refcounts return to 0 and all blocks are evictable.
        let bt2 = vec![0, 1, 2, 4];
        let freed2 = cache.commit_prefix_blocks(&t2, 0, &bt2, 3, true, None, &m2.block_hashes);
        assert_eq!(freed2, vec![4]);
        assert!(!cache.is_phys_pinned(0));
        assert!(cache.evict_one_unpinned().is_some());
    }

    #[test]
    fn lru_eviction_respects_pins() {
        let mut cache = PrefixCache::new(16);
        let t1 = mk_tokens(130, 1);
        cache.commit_prefix_blocks(
            &t1,
            0,
            &[0, 1, 2],
            2,
            false,
            Some((128, Arc::new(vec![1]), Arc::new(vec![2]), Arc::new(vec![3]))),
            &[],
        );
        let m = cache.match_prefix(&t1, 0).unwrap();
        cache.pin_hashes(&m.block_hashes);
        assert!(cache.is_phys_pinned(0));
        assert!(!cache.evict_specific_if_unpinned(0));
        assert!(cache.evict_one_unpinned().is_none());
        cache.unpin_hashes(&m.block_hashes);
        assert!(!cache.is_phys_pinned(0));
        assert!(cache.evict_one_unpinned().is_some());
    }
}
