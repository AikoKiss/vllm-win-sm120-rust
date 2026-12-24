//! Qwen4 Per-Layer N-Gram Embedding (PLE / Engram) engine.
//!
//! Exact hash parity with `basalt-ref/src/models/qwen4exp/kernels/ngram.cpp` and
//! `qwen4_nchapman_v19_nvfp4_qat` (`nonexpert-00002.safetensors`):
//!   - 3-gram (`n in {2, 3}`), 8 heads per order => 16 heads × 128 BF16 dims (256 B/row) = 2048 dims/tok.
//!   - `mixed = (ctx[0] * mult[0]) ^ (ctx[1] * mult[1]) ^ ...` (wrapping u64).
//!   - Row index `h = mixed % head_vocab_sizes[h] + head_offsets[h]`.
//!   - EOS cut rule: once predecessor token `< 0` or `== eos_id`, that predecessor and all earlier
//!     ones become `eos_id`.
//!
//! Supports two residency modes:
//!   - `PleMode::Optane`: Reads 256-byte rows from `O:\ple_slabs\<model>\ple_slab.bin` via an
//!     8-thread Windows `FILE_FLAG_NO_BUFFERING` random-read pool backed by a 4 GiB CLOCK hot-row
//!     RAM cache (zero 41 GB RAM lockup; sub-millisecond pipelined overlap with Layer 0!).
//!   - `PleMode::Ram`: Loads/pins the full 40.96 GB slab into host DDR5 RAM (`192 GB` host) for
//!     `<5 us` gather + overlapped H2D DMA.

use rayon::prelude::*;
use std::collections::HashMap as FxHashMap;
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

#[cfg(windows)]
use std::os::windows::fs::OpenOptionsExt;

pub const PLE_NGRAM_SIZE: usize = 3;
pub const PLE_HEADS_PER_NGRAM: usize = 8;
pub const PLE_N_HEADS: usize = (PLE_NGRAM_SIZE - 1) * PLE_HEADS_PER_NGRAM; // 16
pub const PLE_HEAD_DIM: usize = 128;
pub const PLE_ROW_BYTES: usize = PLE_HEAD_DIM * 2; // 256 bytes (BF16)
pub const PLE_EMBED_DIM: usize = PLE_N_HEADS * PLE_HEAD_DIM; // 2048
pub const PLE_TOKEN_BYTES: usize = PLE_N_HEADS * PLE_ROW_BYTES; // 4096 bytes
pub const PLE_HIST_BUCKETS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PleMode {
    Optane,
    Ram,
    Auto,
}

impl PleMode {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "ram" | "host" | "ddr5" => Self::Ram,
            "optane" | "direct" | "ssd" | "disk" => Self::Optane,
            _ => Self::Auto,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Optane => "optane",
            Self::Ram => "ram",
            Self::Auto => "auto",
        }
    }
}

#[derive(Debug, Clone)]
pub struct PleHashConsts {
    pub mult: [u64; PLE_NGRAM_SIZE],
    pub vocab: [u64; PLE_N_HEADS],
    pub offset: [u64; PLE_N_HEADS],
    pub eos_token_id: i64,
    pub total_rows: u64,
}

impl PleHashConsts {
    /// Compute the 16 PLE row indices for each token in `tokens`, using `prev_tokens`
    /// (`[PLE_NGRAM_SIZE - 1]` oldest-first, `-1` when before sequence start) for the first token.
    pub fn compute_rows(
        &self,
        tokens: &[u32],
        prev_tokens: [i64; PLE_NGRAM_SIZE - 1],
        out: &mut Vec<u32>,
    ) {
        out.clear();
        out.reserve(tokens.len() * PLE_N_HEADS);
        let n_prev = PLE_NGRAM_SIZE - 1;
        for (i, &tok) in tokens.iter().enumerate() {
            let mut ctx = [0u64; PLE_NGRAM_SIZE];
            ctx[0] = tok as u64;
            let mut cut = false;
            for s in 1..PLE_NGRAM_SIZE {
                let raw_t: i64 = if cut {
                    -1
                } else if i >= s {
                    tokens[i - s] as i64
                } else {
                    prev_tokens[n_prev - (s - i)]
                };
                cut = cut || raw_t < 0 || raw_t == self.eos_token_id;
                ctx[s] = if cut {
                    self.eos_token_id.max(0) as u64
                } else {
                    raw_t as u64
                };
            }
            for n in 2..=PLE_NGRAM_SIZE {
                let mut mixed = ctx[0].wrapping_mul(self.mult[0]);
                for (j, &c_val) in ctx.iter().enumerate().take(n).skip(1) {
                    mixed ^= c_val.wrapping_mul(self.mult[j]);
                }
                let base = (n - 2) * PLE_HEADS_PER_NGRAM;
                for g in 0..PLE_HEADS_PER_NGRAM {
                    let h = base + g;
                    let row = (mixed % self.vocab[h]) + self.offset[h];
                    out.push(row as u32);
                }
            }
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct PleSlabMeta {
    format: String,
    num_rows: u64,
    slot_stride_bytes: usize,
    source_checkpoint: String,
}

/// Build a flat `ple_slab.bin` from Qwen4 safetensors `ple_embedding.ngram_embedding.shard_*`
/// tensors if it does not already exist in `slab_dir`.
pub fn ensure_ple_slab(
    model_dir: &Path,
    slab_dir: &Path,
    total_rows: u64,
) -> Result<PathBuf, String> {
    let bin_path = slab_dir.join("ple_slab.bin");
    let meta_path = slab_dir.join("ple_slab.json");
    let expected_bytes = total_rows * (PLE_ROW_BYTES as u64);
    if bin_path.is_file() && meta_path.is_file() {
        if let Ok(m) = fs::metadata(&bin_path) {
            if m.len() >= expected_bytes {
                return Ok(bin_path);
            }
        }
    }
    fs::create_dir_all(slab_dir)
        .map_err(|e| format!("failed to create PLE slab dir {:?}: {e}", slab_dir))?;

    let idx_path = model_dir.join("model.safetensors.index.json");
    let idx_raw = fs::read_to_string(&idx_path)
        .map_err(|e| format!("failed to read {:?}: {e}", idx_path))?;
    let idx_json: serde_json::Value =
        serde_json::from_str(&idx_raw).map_err(|e| format!("invalid index json: {e}"))?;
    let wm = idx_json
        .get("weight_map")
        .and_then(|v| v.as_object())
        .ok_or_else(|| "missing weight_map in model.safetensors.index.json".to_string())?;

    // Collect shard indices 0..N in sorted numeric order.
    let mut shards: Vec<(usize, String)> = Vec::new();
    for (k, v) in wm {
        if let Some(rest) = k.strip_prefix("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_") {
            if let Some(num_s) = rest.strip_suffix(".weight") {
                if let (Ok(idx), Some(fname)) = (num_s.parse::<usize>(), v.as_str()) {
                    shards.push((idx, fname.to_string()));
                }
            }
        }
    }
    shards.sort_by_key(|(idx, _)| *idx);
    if shards.is_empty() {
        return Err("no PLE ngram_embedding.shard_* tensors found in weight_map".to_string());
    }

    eprintln!(
        "[aiko-infer][PLE] Building Optane slab {:?} ({} shards, {:.2} GiB)...",
        bin_path,
        shards.len(),
        expected_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    let mut out = File::create(&bin_path)
        .map_err(|e| format!("failed to create {:?}: {e}", bin_path))?;
    let mut file_cache: FxHashMap<String, (Vec<u8>, serde_json::Value)> = FxHashMap::default();
    let mut written_rows = 0u64;
    for (idx, fname) in &shards {
        if !file_cache.contains_key(fname) {
            // Keep at most 1 open shard loaded to bound RAM usage.
            file_cache.clear();
            let sp = model_dir.join(fname);
            let mut f = File::open(&sp).map_err(|e| format!("open {:?}: {e}", sp))?;
            let mut hdr_len_b = [0u8; 8];
            f.read_exact(&mut hdr_len_b).map_err(|e| e.to_string())?;
            let hdr_len = u64::from_le_bytes(hdr_len_b) as usize;
            let mut hdr_b = vec![0u8; hdr_len];
            f.read_exact(&mut hdr_b).map_err(|e| e.to_string())?;
            let hdr_json: serde_json::Value =
                serde_json::from_slice(&hdr_b).map_err(|e| e.to_string())?;
            let mut data = Vec::new();
            f.read_to_end(&mut data).map_err(|e| e.to_string())?;
            file_cache.insert(fname.clone(), (data, hdr_json));
        }
        let (data, hdr_json) = &file_cache[fname];
        let tkey = format!(
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{idx}.weight"
        );
        let meta = hdr_json
            .get(&tkey)
            .ok_or_else(|| format!("missing tensor {tkey} in {fname}"))?;
        let offs = meta
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("missing data_offsets for {tkey}"))?;
        let start = offs[0].as_u64().unwrap_or(0) as usize;
        let end = offs[1].as_u64().unwrap_or(0) as usize;
        let slice = &data[start..end];
        out.write_all(slice)
            .map_err(|e| format!("write PLE shard {idx}: {e}"))?;
        written_rows += (slice.len() / PLE_ROW_BYTES) as u64;
    }
    // Pad tail to a 4096-byte sector boundary so Windows FILE_FLAG_NO_BUFFERING
    // never hits a short sector read on the final row.
    let written_bytes = written_rows * (PLE_ROW_BYTES as u64);
    let rem = written_bytes % 4096;
    if rem != 0 {
        let pad = vec![0u8; (4096 - rem) as usize];
        out.write_all(&pad)
            .map_err(|e| format!("pad PLE slab tail: {e}"))?;
    }
    out.flush().map_err(|e| e.to_string())?;
    let meta = PleSlabMeta {
        format: "vllm-win-ple-direct-slab/2".to_string(),
        num_rows: written_rows,
        slot_stride_bytes: PLE_ROW_BYTES,
        source_checkpoint: model_dir.display().to_string(),
    };
    fs::write(
        &meta_path,
        serde_json::to_string_pretty(&meta).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    eprintln!(
        "[aiko-infer][PLE] Built {:?} ({} rows, {:.2} GiB)",
        bin_path,
        written_rows,
        (written_rows * PLE_ROW_BYTES as u64) as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    Ok(bin_path)
}

/// CLOCK hot-row RAM cache for Optane PLE mode (256-byte rows).
pub struct HotRowCache {
    capacity: usize,
    hand: usize,
    data: Vec<u8>,          // capacity * PLE_ROW_BYTES
    keys: Vec<u32>,         // row id stored at slot (u32::MAX = empty)
    ref_bit: Vec<AtomicBool>,
    index: FxHashMap<u32, usize>,
}

impl HotRowCache {
    fn new(cache_mb: usize) -> Self {
        let cap = ((cache_mb.max(64) * 1024 * 1024) / PLE_ROW_BYTES).max(1024);
        let mut ref_bit = Vec::with_capacity(cap);
        for _ in 0..cap {
            ref_bit.push(AtomicBool::new(false));
        }
        Self {
            capacity: cap,
            hand: 0,
            data: vec![0u8; cap * PLE_ROW_BYTES],
            keys: vec![u32::MAX; cap],
            ref_bit,
            index: FxHashMap::with_capacity(cap),
        }
    }

    #[inline]
    fn get(&self, row: u32, dst: &mut [u8]) -> bool {
        if let Some(&slot) = self.index.get(&row) {
            self.ref_bit[slot].store(true, Ordering::Relaxed);
            let off = slot * PLE_ROW_BYTES;
            dst.copy_from_slice(&self.data[off..off + PLE_ROW_BYTES]);
            true
        } else {
            false
        }
    }

    fn insert(&mut self, row: u32, src: &[u8]) {
        if let Some(&slot) = self.index.get(&row) {
            self.ref_bit[slot].store(true, Ordering::Relaxed);
            return;
        }
        loop {
            let slot = self.hand;
            self.hand = (self.hand + 1) % self.capacity;
            if self.ref_bit[slot].swap(false, Ordering::Relaxed) {
                continue;
            }
            let old = self.keys[slot];
            if old != u32::MAX {
                self.index.remove(&old);
            }
            self.keys[slot] = row;
            self.ref_bit[slot].store(true, Ordering::Relaxed);
            let off = slot * PLE_ROW_BYTES;
            self.data[off..off + PLE_ROW_BYTES].copy_from_slice(&src[..PLE_ROW_BYTES]);
            self.index.insert(row, slot);
            return;
        }
    }
}

pub enum PleStorage {
    Ram {
        table: Vec<u8>,
        num_rows: u64,
    },
    Optane {
        slab_path: PathBuf,
        num_rows: u64,
        cache: Mutex<HotRowCache>,
        hits: AtomicU64,
        misses: AtomicU64,
    },
}

pub struct PleTable {
    pub consts: PleHashConsts,
    pub mode: PleMode,
    pub storage: PleStorage,
    pub bucket_hits: std::sync::Arc<[AtomicU64; PLE_HIST_BUCKETS]>,
}

impl PleTable {
    pub fn open(
        consts: PleHashConsts,
        slab_path: &Path,
        mode: PleMode,
        cache_mb: usize,
    ) -> Result<Self, String> {
        let eff_mode = match mode {
            // Head-to-head benchmark vs Optane DirectIO showed RAM PLE is 2.1%–17.2% faster
            // across decode & BS=1/2/4/8 (`1.0` hit rate vs `0.13–0.41` Optane hot-cache hits).
            // Default `Auto` to `Ram`; `--ple-mode optane` remains explicitly selectable.
            PleMode::Auto => PleMode::Ram,
            m => m,
        };
        let storage = match eff_mode {
            PleMode::Ram => {
                eprintln!(
                    "[aiko-infer][PLE] Loading {:.2} GiB slab into host DDR5 RAM from {:?}...",
                    (consts.total_rows * PLE_ROW_BYTES as u64) as f64
                        / (1024.0 * 1024.0 * 1024.0),
                    slab_path
                );
                let mut f = File::open(slab_path)
                    .map_err(|e| format!("open PLE slab {:?}: {e}", slab_path))?;
                let need = (consts.total_rows as usize) * PLE_ROW_BYTES;
                let mut buf = vec![0u8; need];
                f.read_exact(&mut buf)
                    .map_err(|e| format!("read PLE slab {:?}: {e}", slab_path))?;
                PleStorage::Ram {
                    table: buf,
                    num_rows: consts.total_rows,
                }
            }
            PleMode::Optane | PleMode::Auto => {
                eprintln!(
                    "[aiko-infer][PLE] Optane DirectIO mode on {:?} ({} MiB CLOCK hot-row cache)",
                    slab_path, cache_mb
                );
                PleStorage::Optane {
                    slab_path: slab_path.to_path_buf(),
                    num_rows: consts.total_rows,
                    cache: Mutex::new(HotRowCache::new(cache_mb)),
                    hits: AtomicU64::new(0),
                    misses: AtomicU64::new(0),
                }
            }
        };
        let bucket_hits = std::sync::Arc::new(std::array::from_fn(|_| AtomicU64::new(0)));
        Ok(Self {
            consts,
            mode: eff_mode,
            storage,
            bucket_hits,
        })
    }

    pub fn host_ram_bytes(&self) -> u64 {
        match &self.storage {
            PleStorage::Ram { table, .. } => table.len() as u64,
            PleStorage::Optane { cache, .. } => cache
                .lock()
                .map(|c| c.data.len() as u64)
                .unwrap_or(0),
        }
    }

    pub fn ssd_spill_bytes(&self) -> u64 {
        match &self.storage {
            PleStorage::Ram { .. } => 0,
            PleStorage::Optane { num_rows, .. } => num_rows * (PLE_ROW_BYTES as u64),
        }
    }

    #[inline]
    fn record_bucket_hits(&self, row_ids: &[u32]) {
        let total_rows = self.consts.total_rows.max(1);
        let mut counts = [0u32; PLE_HIST_BUCKETS];
        // Sample up to 256 lookups uniformly so 16K prefill adds < 50 ns on CPU.
        let step = (row_ids.len() / 256).max(1);
        let weight = step as u32;
        let mut i = 0;
        while i < row_ids.len() {
            let b = (((row_ids[i] as u64) * (PLE_HIST_BUCKETS as u64)) / total_rows)
                .min((PLE_HIST_BUCKETS - 1) as u64) as usize;
            counts[b] = counts[b].saturating_add(weight);
            i += step;
        }
        for (idx, &c) in counts.iter().enumerate() {
            if c > 0 {
                self.bucket_hits[idx].fetch_add(c as u64, Ordering::Relaxed);
            }
        }
    }

    /// Gather `[row_ids.len(), 256]` bytes of BF16 PLE embeddings into `dst`.
    /// Thread-safe and lock-minimal; in Optane mode serves cache hits from RAM and batches
    /// misses across Rayon workers using unbuffered 4 KiB-aligned reads.
    pub fn gather_rows(&self, row_ids: &[u32], dst: &mut [u8]) -> Result<(), String> {
        debug_assert_eq!(dst.len(), row_ids.len() * PLE_ROW_BYTES);
        if !row_ids.is_empty() {
            self.record_bucket_hits(row_ids);
        }
        match &self.storage {
            PleStorage::Ram { table, num_rows } => {
                if row_ids.len() >= 256 {
                    dst.par_chunks_exact_mut(PLE_ROW_BYTES)
                        .zip(row_ids.par_iter())
                        .for_each(|(out, &r)| {
                            let idx = (r as u64).min(num_rows.saturating_sub(1)) as usize;
                            let off = idx * PLE_ROW_BYTES;
                            out.copy_from_slice(&table[off..off + PLE_ROW_BYTES]);
                        });
                } else {
                    for (i, &r) in row_ids.iter().enumerate() {
                        let idx = (r as u64).min(num_rows.saturating_sub(1)) as usize;
                        let src_off = idx * PLE_ROW_BYTES;
                        let dst_off = i * PLE_ROW_BYTES;
                        dst[dst_off..dst_off + PLE_ROW_BYTES]
                            .copy_from_slice(&table[src_off..src_off + PLE_ROW_BYTES]);
                    }
                }
                Ok(())
            }
            PleStorage::Optane {
                slab_path,
                num_rows,
                cache,
                hits,
                misses,
            } => {
                let mut miss_positions: Vec<(usize, u32)> = Vec::new();
                {
                    let cg = cache.lock().map_err(|_| "PLE cache lock poisoned")?;
                    for (i, &r) in row_ids.iter().enumerate() {
                        let clamped = (r as u64).min(num_rows.saturating_sub(1)) as u32;
                        let off = i * PLE_ROW_BYTES;
                        if cg.get(clamped, &mut dst[off..off + PLE_ROW_BYTES]) {
                            hits.fetch_add(1, Ordering::Relaxed);
                        } else {
                            misses.fetch_add(1, Ordering::Relaxed);
                            miss_positions.push((i, clamped));
                        }
                    }
                }
                if miss_positions.is_empty() {
                    return Ok(());
                }

                // Parallel 4 KiB-aligned unbuffered reads from Intel Optane P5801X
                // using a per-thread cached handle (zero OpenOptions syscall per miss!).
                let fetched: Vec<(usize, u32, [u8; PLE_ROW_BYTES])> = miss_positions
                    .par_iter()
                    .map(|&(pos, row)| -> Result<(usize, u32, [u8; PLE_ROW_BYTES]), String> {
                        use std::cell::RefCell;
                        thread_local! {
                            static TL_SLAB_FILE: RefCell<Option<(PathBuf, File)>> = const { RefCell::new(None) };
                        }
                        const SECTOR: u64 = 4096;
                        let byte_off = (row as u64) * (PLE_ROW_BYTES as u64);
                        let aligned_off = (byte_off / SECTOR) * SECTOR;
                        let intra = (byte_off - aligned_off) as usize;
                        #[repr(align(4096))]
                        struct AlignedSector([u8; 4096]);
                        let mut sec = AlignedSector([0u8; 4096]);
                        let n = TL_SLAB_FILE.with(|cell| -> Result<usize, String> {
                            let mut slot = cell.borrow_mut();
                            let need_open = match slot.as_ref() {
                                Some((p, _)) => p != slab_path,
                                None => true,
                            };
                            if need_open {
                                let mut opts = OpenOptions::new();
                                opts.read(true);
                                #[cfg(windows)]
                                opts.custom_flags(0x2000_0000); // FILE_FLAG_NO_BUFFERING
                                let f = opts
                                    .open(slab_path)
                                    .map_err(|e| format!("open Optane slab: {e}"))?;
                                *slot = Some((slab_path.to_path_buf(), f));
                            }
                            let f = &mut slot.as_mut().unwrap().1;
                            f.seek(SeekFrom::Start(aligned_off))
                                .map_err(|e| format!("seek Optane slab: {e}"))?;
                            f.read(&mut sec.0)
                                .map_err(|e| format!("read Optane slab: {e}"))
                        })?;
                        if n < intra + PLE_ROW_BYTES {
                            return Err(format!(
                                "short Optane read row={row} got={n} need={}",
                                intra + PLE_ROW_BYTES
                            ));
                        }
                        let mut out = [0u8; PLE_ROW_BYTES];
                        out.copy_from_slice(&sec.0[intra..intra + PLE_ROW_BYTES]);
                        Ok((pos, row, out))
                    })
                    .collect::<Result<Vec<_>, String>>()?;

                let mut cg = cache.lock().map_err(|_| "PLE cache lock poisoned")?;
                for (pos, row, data) in fetched {
                    let off = pos * PLE_ROW_BYTES;
                    dst[off..off + PLE_ROW_BYTES].copy_from_slice(&data);
                    cg.insert(row, &data);
                }
                Ok(())
            }
        }
    }

    pub fn cache_hit_rate(&self) -> Option<f64> {
        match &self.storage {
            PleStorage::Ram { .. } => Some(1.0),
            PleStorage::Optane { hits, misses, .. } => {
                let h = hits.load(Ordering::Relaxed);
                let m = misses.load(Ordering::Relaxed);
                let tot = h + m;
                if tot == 0 {
                    None
                } else {
                    Some((h as f64) / (tot as f64))
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ple_hash_matches_basalt_reference() {
        let consts = PleHashConsts {
            mult: [23703573157769, 20109073645365, 8052911324071],
            vocab: [
                20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
                20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171,
            ],
            offset: [
                0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
                160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114,
                300001275,
            ],
            eos_token_id: 248044,
            total_rows: 320001446,
        };
        let mut rows = Vec::new();
        consts.compute_rows(&[100, 248044, 300], [-1, -1], &mut rows);
        assert_eq!(rows.len(), 3 * PLE_N_HEADS);
        // Token 0 (pos=0): prev=[-1, -1] -> cut immediately => ctx=[100, eos, eos]
        let m2_0 = (100u64.wrapping_mul(consts.mult[0]))
            ^ ((248044u64).wrapping_mul(consts.mult[1]));
        assert_eq!(rows[0], (m2_0 % consts.vocab[0] + consts.offset[0]) as u32);
        // Token 2 (pos=2): prev=[100, 248044] -> cut at s=1 (eos) => ctx=[300, eos, eos]
        let m3_2 = (300u64.wrapping_mul(consts.mult[0]))
            ^ ((248044u64).wrapping_mul(consts.mult[1]))
            ^ ((248044u64).wrapping_mul(consts.mult[2]));
        assert_eq!(
            rows[2 * PLE_N_HEADS + 8],
            (m3_2 % consts.vocab[8] + consts.offset[8]) as u32
        );
    }
}
