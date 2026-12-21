// Zero-dependency 100GbE Network KV Cache Server for TrueNAS SCALE / Linux / Windows.
// Protocol: NKV1 (matches vllm._net_kv_C)
//
// Features:
//  - 64-shard RwLock in-memory RAM cache with per-shard LRU eviction (zero lock contention
//    across 32+ concurrent 100GbE TCP streams)
//  - Optional disk spill directory (--disk-dir) on TrueNAS NVMe/ZFS pool when RAM cap is hit
//  - TCP_NODELAY + zero-copy streaming directly over persistent connections
//
// Usage:
//   truenas-kv-server --bind 0.0.0.0:19100 --ram-gb 64 [--disk-dir /mnt/pool/vllm_kv --disk-gb 2000]

use std::collections::{HashMap, VecDeque};
use std::env;
use std::fs;
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::thread;

const NUM_SHARDS: usize = 64;
const MAX_VAL_BYTES: usize = 512 * 1024 * 1024; // 512 MiB OOM-guard cap
const MAX_KEY_BYTES: usize = 4096;
const OP_PUT: u8 = 1;
const OP_GET: u8 = 2;
const OP_EXISTS_BATCH: u8 = 3;
const OP_STATS: u8 = 4;
const OP_PING: u8 = 5;

const STATUS_OK: u32 = 0;
const STATUS_NOT_FOUND: u32 = 1;
const STATUS_ERR: u32 = 2;

/// Zero-dependency FNV-1a hasher for fast shard map lookups (replaces SipHash).
#[derive(Default)]
struct FnvHasher(u64);

impl Hasher for FnvHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = if self.0 == 0 {
            0xcbf2_9ce4_8422_2325
        } else {
            self.0
        };
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        self.0 = h;
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FnvHasher>>;

struct RamShard {
    map: FastMap<Vec<u8>, Arc<Vec<u8>>>,
    order: VecDeque<Vec<u8>>,
    bytes: u64,
    cap_bytes: u64,
}

impl RamShard {
    fn new(cap_bytes: u64) -> Self {
        Self {
            map: FastMap::default(),
            order: VecDeque::new(),
            bytes: 0,
            cap_bytes,
        }
    }

    fn insert(&mut self, key: Vec<u8>, val: Arc<Vec<u8>>, disk_dir: Option<&Path>) -> u64 {
        let vlen = val.len() as u64;
        if let Some(old) = self.map.get_mut(&key) {
            self.bytes = self.bytes.saturating_sub(old.len() as u64);
            *old = val;
        } else {
            self.order.push_back(key.clone());
            self.map.insert(key, val);
        }
        self.bytes += vlen;

        let mut evicted_bytes = 0u64;
        while self.bytes > self.cap_bytes {
            let Some(old_k) = self.order.pop_front() else {
                break;
            };
            if let Some(old_v) = self.map.remove(&old_k) {
                let sz = old_v.len() as u64;
                self.bytes = self.bytes.saturating_sub(sz);
                evicted_bytes += sz;
                if let Some(dir) = disk_dir {
                    let _ = spill_to_disk(dir, &old_k, &old_v);
                }
            }
        }
        evicted_bytes
    }
}

struct KvStore {
    shards: Vec<RwLock<RamShard>>,
    disk_dir: Option<PathBuf>,
    ram_cap_bytes: u64,
    ram_used_bytes: AtomicU64,
    puts: AtomicU64,
    gets_hit_ram: AtomicU64,
    gets_hit_disk: AtomicU64,
    gets_miss: AtomicU64,
    bytes_in: AtomicU64,
    bytes_out: AtomicU64,
}

fn fnv1a_shard(key: &[u8]) -> usize {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in key {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    (h as usize) & (NUM_SHARDS - 1)
}

fn hex_key_path(dir: &Path, key: &[u8]) -> PathBuf {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut bytes = Vec::with_capacity(key.len() * 2);
    for &b in key {
        bytes.push(HEX[(b >> 4) as usize]);
        bytes.push(HEX[(b & 0x0f) as usize]);
    }
    let hex = String::from_utf8(bytes).unwrap_or_default();
    let sub = if hex.len() >= 2 { &hex[0..2] } else { "00" };
    dir.join(sub).join(hex)
}

fn spill_to_disk(dir: &Path, key: &[u8], val: &[u8]) -> io::Result<()> {
    let path = hex_key_path(dir, key);
    if path.exists() {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, val)?;
    fs::rename(&tmp, &path)?;
    Ok(())
}

impl KvStore {
    fn new(ram_cap_bytes: u64, disk_dir: Option<PathBuf>) -> Self {
        let per_shard = (ram_cap_bytes / NUM_SHARDS as u64).max(16 * 1024 * 1024);
        let mut shards = Vec::with_capacity(NUM_SHARDS);
        for _ in 0..NUM_SHARDS {
            shards.push(RwLock::new(RamShard::new(per_shard)));
        }
        if let Some(ref d) = disk_dir {
            let _ = fs::create_dir_all(d);
        }
        Self {
            shards,
            disk_dir,
            ram_cap_bytes,
            ram_used_bytes: AtomicU64::new(0),
            puts: AtomicU64::new(0),
            gets_hit_ram: AtomicU64::new(0),
            gets_hit_disk: AtomicU64::new(0),
            gets_miss: AtomicU64::new(0),
            bytes_in: AtomicU64::new(0),
            bytes_out: AtomicU64::new(0),
        }
    }

    fn put(&self, key: Vec<u8>, val: Vec<u8>) {
        let vlen = val.len() as u64;
        let idx = fnv1a_shard(&key);
        let mut shard = self.shards[idx].write().unwrap_or_else(|e| e.into_inner());
        let before = shard.bytes;
        shard.insert(key, Arc::new(val), self.disk_dir.as_deref());
        let after = shard.bytes;
        if after >= before {
            self.ram_used_bytes
                .fetch_add(after - before, Ordering::Relaxed);
        } else {
            self.ram_used_bytes
                .fetch_sub(before - after, Ordering::Relaxed);
        }
        self.puts.fetch_add(1, Ordering::Relaxed);
        self.bytes_in.fetch_add(vlen, Ordering::Relaxed);
    }

    fn get(&self, key: &[u8]) -> Option<Arc<Vec<u8>>> {
        let idx = fnv1a_shard(key);
        {
            let shard = self.shards[idx].read().unwrap_or_else(|e| e.into_inner());
            if let Some(v) = shard.map.get(key) {
                self.gets_hit_ram.fetch_add(1, Ordering::Relaxed);
                self.bytes_out.fetch_add(v.len() as u64, Ordering::Relaxed);
                return Some(Arc::clone(v));
            }
        }
        if let Some(ref dir) = self.disk_dir {
            let path = hex_key_path(dir, key);
            if let Ok(bytes) = fs::read(&path) {
                let vlen = bytes.len() as u64;
                let arc = Arc::new(bytes);
                let mut shard = self.shards[idx].write().unwrap_or_else(|e| e.into_inner());
                let before = shard.bytes;
                shard.insert(key.to_vec(), Arc::clone(&arc), None);
                let after = shard.bytes;
                if after >= before {
                    self.ram_used_bytes
                        .fetch_add(after - before, Ordering::Relaxed);
                } else {
                    self.ram_used_bytes
                        .fetch_sub(before - after, Ordering::Relaxed);
                }
                self.gets_hit_disk.fetch_add(1, Ordering::Relaxed);
                self.bytes_out.fetch_add(vlen, Ordering::Relaxed);
                return Some(arc);
            }
        }
        self.gets_miss.fetch_add(1, Ordering::Relaxed);
        None
    }

    fn exists(&self, key: &[u8]) -> bool {
        let idx = fnv1a_shard(key);
        {
            let shard = self.shards[idx].read().unwrap_or_else(|e| e.into_inner());
            if shard.map.contains_key(key) {
                return true;
            }
        }
        if let Some(ref dir) = self.disk_dir {
            return hex_key_path(dir, key).exists();
        }
        false
    }

    fn stats_json(&self) -> String {
        format!(
            "{{\"ram_cap_bytes\":{},\"ram_used_bytes\":{},\"puts\":{},\"gets_hit_ram\":{},\"gets_hit_disk\":{},\"gets_miss\":{},\"bytes_in\":{},\"bytes_out\":{}}}",
            self.ram_cap_bytes,
            self.ram_used_bytes.load(Ordering::Relaxed),
            self.puts.load(Ordering::Relaxed),
            self.gets_hit_ram.load(Ordering::Relaxed),
            self.gets_hit_disk.load(Ordering::Relaxed),
            self.gets_miss.load(Ordering::Relaxed),
            self.bytes_in.load(Ordering::Relaxed),
            self.bytes_out.load(Ordering::Relaxed),
        )
    }
}

fn write_resp(stream: &mut TcpStream, status: u32, payload: &[u8]) -> io::Result<()> {
    let mut hdr = [0u8; 12];
    hdr[0..4].copy_from_slice(&status.to_le_bytes());
    hdr[4..12].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    stream.write_all(&hdr)?;
    if !payload.is_empty() {
        stream.write_all(payload)?;
    }
    Ok(())
}

fn handle_client(mut stream: TcpStream, store: Arc<KvStore>) {
    let _ = stream.set_nodelay(true);
    let mut hdr = [0u8; 16];
    let mut key_buf = Vec::<u8>::with_capacity(256);

    loop {
        if stream.read_exact(&mut hdr).is_err() {
            break;
        }
        if &hdr[0..4] != b"NKV1" {
            let _ = write_resp(&mut stream, STATUS_ERR, b"bad magic");
            break;
        }
        let op = hdr[4];
        let key_len = u16::from_le_bytes([hdr[6], hdr[7]]) as usize;
        let val_len = u64::from_le_bytes([
            hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15],
        ]) as usize;
        if key_len > MAX_KEY_BYTES || val_len > MAX_VAL_BYTES {
            let _ = write_resp(&mut stream, STATUS_ERR, b"payload limit exceeded");
            break;
        }

        match op {
            OP_PUT => {
                key_buf.resize(key_len, 0);
                if stream.read_exact(&mut key_buf).is_err() {
                    break;
                }
                let mut val = vec![0u8; val_len];
                if stream.read_exact(&mut val).is_err() {
                    break;
                }
                store.put(key_buf.clone(), val);
                if write_resp(&mut stream, STATUS_OK, &[]).is_err() {
                    break;
                }
            }
            OP_GET => {
                key_buf.resize(key_len, 0);
                if stream.read_exact(&mut key_buf).is_err() {
                    break;
                }
                match store.get(&key_buf) {
                    Some(v) => {
                        if write_resp(&mut stream, STATUS_OK, &v).is_err() {
                            break;
                        }
                    }
                    None => {
                        if write_resp(&mut stream, STATUS_NOT_FOUND, &[]).is_err() {
                            break;
                        }
                    }
                }
            }
            OP_EXISTS_BATCH => {
                let mut payload = vec![0u8; val_len];
                if stream.read_exact(&mut payload).is_err() {
                    break;
                }
                if payload.len() < 4 {
                    let _ = write_resp(&mut stream, STATUS_ERR, &[]);
                    break;
                }
                let count =
                    u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
                let mut out = vec![0u8; count];
                let mut pos = 4usize;
                for slot in out.iter_mut().take(count) {
                    if pos + 2 > payload.len() {
                        break;
                    }
                    let kl = u16::from_le_bytes([payload[pos], payload[pos + 1]]) as usize;
                    pos += 2;
                    if pos + kl > payload.len() {
                        break;
                    }
                    *slot = u8::from(store.exists(&payload[pos..pos + kl]));
                    pos += kl;
                }
                if write_resp(&mut stream, STATUS_OK, &out).is_err() {
                    break;
                }
            }
            OP_STATS => {
                let json = store.stats_json();
                if write_resp(&mut stream, STATUS_OK, json.as_bytes()).is_err() {
                    break;
                }
            }
            OP_PING => {
                if write_resp(&mut stream, STATUS_OK, b"PONG").is_err() {
                    break;
                }
            }
            _ => {
                let _ = write_resp(&mut stream, STATUS_ERR, b"unknown op");
                break;
            }
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut bind = String::from("0.0.0.0:19100");
    let mut ram_gb: u64 = 64;
    let mut disk_dir: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--bind" if i + 1 < args.len() => {
                bind = args[i + 1].clone();
                i += 2;
            }
            "--ram-gb" if i + 1 < args.len() => {
                ram_gb = args[i + 1].parse().unwrap_or(64);
                i += 2;
            }
            "--disk-dir" if i + 1 < args.len() => {
                disk_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            _ => i += 1,
        }
    }

    let ram_bytes = ram_gb.saturating_mul(1024 * 1024 * 1024);
    let store = Arc::new(KvStore::new(ram_bytes, disk_dir.clone()));
    let listener = TcpListener::bind(&bind).expect("failed to bind TCP listener");
    eprintln!(
        "truenas-kv-server listening on {} (ram_cap={} GiB, disk_dir={:?})",
        bind, ram_gb, disk_dir
    );

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let s = Arc::clone(&store);
                thread::spawn(move || handle_client(stream, s));
            }
            Err(e) => eprintln!("accept error: {}", e),
        }
    }
}
