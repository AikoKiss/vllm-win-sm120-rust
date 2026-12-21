//! High-efficiency KV-cache block hash map, O(1) index-based free block queue,
//! and batch prefix-block hasher (SHA-256 & XXH3-128).
//!
//! Ports the hot structures from `vllm/v1/core/block_pool.py` and
//! `vllm/v1/core/kv_cache_utils.py`, eliminating Python dict GC overhead and
//! per-block Python object churn.

use rustc_hash::FxHashMap;
use sha2::{Digest, Sha256};
use smallvec::{smallvec, SmallVec};
use xxhash_rust::xxh3::xxh3_128;

/// Zero-GC replacement for Python `BlockHashToBlockMap`.
///
/// Maps raw `BlockHashWithGroupId` bytes to 1 or more `block_id`s in insertion
/// order (`SmallVec<[u32; 2]>` avoids heap allocation for the 99% single/dup case).
#[derive(Debug, Default)]
pub struct RustBlockHashMap {
    map: FxHashMap<Box<[u8]>, SmallVec<[u32; 2]>>,
}

impl RustBlockHashMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            map: FxHashMap::with_capacity_and_hasher(cap, Default::default()),
        }
    }

    #[inline]
    pub fn get_one(&self, key: &[u8]) -> Option<u32> {
        self.map.get(key).and_then(|v| v.first().copied())
    }

    #[inline]
    pub fn contain(&self, key: &[u8], block_id: u32) -> bool {
        self.map.get(key).is_some_and(|v| v.contains(&block_id))
    }

    #[inline]
    pub fn insert(&mut self, key: &[u8], block_id: u32) {
        if let Some(ids) = self.map.get_mut(key) {
            if !ids.contains(&block_id) {
                ids.push(block_id);
            }
        } else {
            self.map
                .insert(key.to_vec().into_boxed_slice(), smallvec![block_id]);
        }
    }

    #[inline]
    pub fn pop(&mut self, key: &[u8], block_id: u32) -> Option<u32> {
        let ids = self.map.get_mut(key)?;
        let pos = ids.iter().position(|&id| id == block_id)?;
        ids.remove(pos);
        if ids.is_empty() {
            self.map.remove(key);
        }
        Some(block_id)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn clear(&mut self) {
        self.map.clear();
    }
}

#[derive(Debug, Clone, Copy)]
struct FreeNode {
    prev: i32,
    next: i32,
    in_queue: bool,
}

/// Contiguous O(1) index-based doubly-linked free block queue.
/// Zero pointer chasing and zero heap allocations on push/pop/remove.
#[derive(Debug, Clone)]
pub struct RustFreeBlockQueue {
    nodes: Vec<FreeNode>,
    head: i32,
    tail: i32,
    num_free: usize,
}

impl RustFreeBlockQueue {
    pub fn new(num_blocks: usize) -> Result<Self, String> {
        if num_blocks > i32::MAX as usize {
            return Err("ValueError: num_blocks exceeds i32::MAX".to_string());
        }
        let mut nodes = Vec::with_capacity(num_blocks);
        for i in 0..num_blocks {
            nodes.push(FreeNode {
                prev: if i == 0 { -1 } else { (i - 1) as i32 },
                next: if i + 1 == num_blocks {
                    -1
                } else {
                    (i + 1) as i32
                },
                in_queue: true,
            });
        }
        let head = if num_blocks > 0 { 0 } else { -1 };
        let tail = if num_blocks > 0 {
            (num_blocks - 1) as i32
        } else {
            -1
        };
        Ok(Self {
            nodes,
            head,
            tail,
            num_free: num_blocks,
        })
    }

    #[inline]
    pub fn num_free(&self) -> usize {
        self.num_free
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn contains(&self, block_id: usize) -> bool {
        self.nodes.get(block_id).is_some_and(|n| n.in_queue)
    }

    #[inline]
    pub fn popleft(&mut self) -> Option<u32> {
        if self.head < 0 {
            return None;
        }
        let id = self.head as usize;
        let next = self.nodes[id].next;
        self.nodes[id].prev = -1;
        self.nodes[id].next = -1;
        self.nodes[id].in_queue = false;
        self.head = next;
        if next >= 0 {
            self.nodes[next as usize].prev = -1;
        } else {
            self.tail = -1;
        }
        self.num_free -= 1;
        Some(id as u32)
    }

    pub fn popleft_n(&mut self, n: usize) -> Result<Vec<u32>, String> {
        if n > self.num_free {
            return Err(format!(
                "ValueError: Cannot pop {n} blocks; only {} free.",
                self.num_free
            ));
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            if let Some(id) = self.popleft() {
                out.push(id);
            }
        }
        Ok(out)
    }

    #[inline]
    pub fn remove(&mut self, block_id: usize) -> bool {
        let Some(node) = self.nodes.get(block_id).copied() else {
            return false;
        };
        if !node.in_queue {
            return false;
        }
        if node.prev >= 0 {
            self.nodes[node.prev as usize].next = node.next;
        } else {
            self.head = node.next;
        }
        if node.next >= 0 {
            self.nodes[node.next as usize].prev = node.prev;
        } else {
            self.tail = node.prev;
        }
        self.nodes[block_id].prev = -1;
        self.nodes[block_id].next = -1;
        self.nodes[block_id].in_queue = false;
        self.num_free -= 1;
        true
    }

    #[inline]
    pub fn append(&mut self, block_id: usize) -> bool {
        let Some(node) = self.nodes.get(block_id) else {
            return false;
        };
        if node.in_queue {
            return false;
        }
        let id_i32 = block_id as i32;
        self.nodes[block_id].prev = self.tail;
        self.nodes[block_id].next = -1;
        self.nodes[block_id].in_queue = true;
        if self.tail >= 0 {
            self.nodes[self.tail as usize].next = id_i32;
        } else {
            self.head = id_i32;
        }
        self.tail = id_i32;
        self.num_free += 1;
        true
    }

    pub fn append_n(&mut self, ids: &[u32]) {
        for &id in ids {
            let _ = self.append(id as usize);
        }
    }
}

/// Pack `block_hash` and big-endian `u32` `group_id` into `BlockHashWithGroupId`.
#[inline]
pub fn make_block_hash_with_group_id(block_hash: &[u8], group_id: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(block_hash.len() + 4);
    out.extend_from_slice(block_hash);
    out.extend_from_slice(&group_id.to_be_bytes());
    out
}

/// Chain-hash full token blocks with SHA-256 (32 bytes per block).
pub fn hash_token_blocks_sha256(
    parent_hash: &[u8],
    token_ids: &[i32],
    block_size: usize,
    salt: &[u8],
) -> Vec<Vec<u8>> {
    if block_size == 0 || token_ids.len() < block_size {
        return Vec::new();
    }
    let num_blocks = token_ids.len() / block_size;
    let mut out = Vec::with_capacity(num_blocks);
    let mut cur_parent = parent_hash.to_vec();
    for b in 0..num_blocks {
        let mut hasher = Sha256::new();
        hasher.update(&cur_parent);
        let start = b * block_size;
        for &tok in &token_ids[start..start + block_size] {
            hasher.update(tok.to_le_bytes());
        }
        if !salt.is_empty() && b == 0 {
            hasher.update(salt);
        }
        let digest = hasher.finalize();
        cur_parent.clear();
        cur_parent.extend_from_slice(&digest);
        out.push(digest.to_vec());
    }
    out
}

/// Chain-hash full token blocks with XXH3-128 (16 bytes per block, ultra-fast).
pub fn hash_token_blocks_xxh3(
    parent_hash: &[u8],
    token_ids: &[i32],
    block_size: usize,
    salt: &[u8],
) -> Vec<[u8; 16]> {
    if block_size == 0 || token_ids.len() < block_size {
        return Vec::new();
    }
    let num_blocks = token_ids.len() / block_size;
    let mut out = Vec::with_capacity(num_blocks);
    let mut buf = Vec::with_capacity(parent_hash.len() + block_size * 4 + salt.len());
    let mut prev_digest = [0u8; 16];
    let mut use_prev = false;
    for b in 0..num_blocks {
        buf.clear();
        if use_prev {
            buf.extend_from_slice(&prev_digest);
        } else {
            buf.extend_from_slice(parent_hash);
        }
        let start = b * block_size;
        for &tok in &token_ids[start..start + block_size] {
            buf.extend_from_slice(&tok.to_le_bytes());
        }
        if !salt.is_empty() && b == 0 {
            buf.extend_from_slice(salt);
        }
        let d = xxh3_128(&buf).to_be_bytes();
        prev_digest = d;
        use_prev = true;
        out.push(d);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_block_hash_map_crud_and_dups() {
        let mut m = RustBlockHashMap::new();
        let k1 = make_block_hash_with_group_id(b"abc", 0);
        let k2 = make_block_hash_with_group_id(b"abc", 1);
        m.insert(&k1, 10);
        m.insert(&k1, 20);
        m.insert(&k2, 30);
        assert_eq!(m.len(), 2);
        assert_eq!(m.get_one(&k1), Some(10));
        assert!(m.contain(&k1, 10));
        assert!(m.contain(&k1, 20));
        assert!(!m.contain(&k1, 99));
        assert_eq!(m.pop(&k1, 10), Some(10));
        assert_eq!(m.get_one(&k1), Some(20));
        assert_eq!(m.pop(&k1, 20), Some(20));
        assert_eq!(m.get_one(&k1), None);
        assert_eq!(m.len(), 1);
    }

    #[test]
    fn test_free_block_queue_o1() {
        let mut q = RustFreeBlockQueue::new(5).unwrap();
        assert_eq!(q.num_free(), 5);
        assert_eq!(q.popleft(), Some(0));
        assert_eq!(q.popleft_n(2).unwrap(), vec![1, 2]);
        assert_eq!(q.num_free(), 2);
        assert!(q.remove(3));
        assert!(!q.remove(3));
        assert_eq!(q.popleft(), Some(4));
        assert_eq!(q.popleft(), None);
        q.append_n(&[3, 1, 0]);
        assert_eq!(q.num_free(), 3);
        assert_eq!(q.popleft_n(3).unwrap(), vec![3, 1, 0]);
    }

    #[test]
    fn test_prefix_hashers_deterministic() {
        let toks = vec![1, 2, 3, 4, 5, 6, 7, 8, 9];
        let s1 = hash_token_blocks_sha256(b"seed", &toks, 4, b"");
        let s2 = hash_token_blocks_sha256(b"seed", &toks, 4, b"");
        assert_eq!(s1.len(), 2);
        assert_eq!(s1, s2);
        let s3 = hash_token_blocks_sha256(b"seed", &toks, 4, b"saltA");
        assert_ne!(s1[0], s3[0]);

        let x1 = hash_token_blocks_xxh3(b"seed", &toks, 4, b"");
        let x2 = hash_token_blocks_xxh3(b"seed", &toks, 4, b"");
        assert_eq!(x1.len(), 2);
        assert_eq!(x1, x2);
        assert_ne!(x1[0], x1[1]);
    }
}
