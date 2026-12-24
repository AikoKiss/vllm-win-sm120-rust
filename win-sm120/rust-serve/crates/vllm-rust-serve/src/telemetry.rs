//! Native Rust 1 Hz NVML + WDDM + host CPU/RAM/disk telemetry sampler.
//!
//! Zero Python dependency; matches `aiko_dashboard/telemetry.py` and `web/app.js` JSON schema.

use serde::Serialize;
use serde_json::json;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use sysinfo::System;
use vllm_cuda_rt::{nvml_device_count, query_nvml_full_telemetry};

pub const HISTORY_LEN: usize = 60;

const THROTTLE_REASONS: &[(u64, &str)] = &[
    (0x4, "power cap"),
    (0x8, "hardware slowdown"),
    (0x10, "sync boost"),
    (0x20, "thermal"),
    (0x40, "hardware thermal"),
    (0x80, "power brake"),
];

fn format_throttle(mask: u64) -> String {
    let mut parts = Vec::new();
    for &(bit, name) in THROTTLE_REASONS {
        if (mask & bit) != 0 {
            parts.push(name);
        }
    }
    parts.join(", ")
}

#[cfg(windows)]
fn process_read_bytes() -> Option<u64> {
    use std::ffi::c_void;
    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetProcessIoCounters(h_process: *mut c_void, lp_io_counters: *mut IoCounters) -> i32;
    }
    // SAFETY: `GetCurrentProcess` returns pseudo-handle -1; `IoCounters` matches Win32 `IO_COUNTERS`.
    unsafe {
        let mut io = IoCounters::default();
        if GetProcessIoCounters(GetCurrentProcess(), &mut io) != 0 {
            Some(io.read_transfer_count)
        } else {
            None
        }
    }
}

#[cfg(not(windows))]
fn process_read_bytes() -> Option<u64> {
    None
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuStaticInfo {
    pub index: u32,
    pub name: String,
    pub bus: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct HardwareStatic {
    pub gpus: Vec<GpuStaticInfo>,
    pub cpu_name: String,
    pub cores: usize,
    pub threads: usize,
    pub driver: String,
    pub cuda: String,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct GpuSnapshot {
    pub index: u32,
    pub util: u32,
    pub mem_used: u64,
    pub mem_total: u64,
    pub temp: u32,
    pub power: f64,
    pub power_limit: f64,
    pub pcie_gen: u32,
    pub pcie_gen_max: u32,
    pub pcie_width: u32,
    pub pcie_rx_mb: f64,
    pub pcie_tx_mb: f64,
    pub sm_clock: u32,
    pub mem_clock: u32,
    pub throttle: String,
    pub mem_used_peak: u64,
    pub expert_slots: Option<u64>,
    pub h2d_gbps: Option<f64>,
    pub vram_parts: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct HardwareSnapshot {
    pub gpus: Vec<GpuSnapshot>,
    pub cpu: f64,
    pub ram_used: u64,
    pub ram_total: u64,
    pub disk_read_mb: f64,
    pub disk_hist: Vec<f64>,
    pub cpu_ccd: Option<serde_json::Value>,
    pub ram_parts: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct GpuHistorySeries {
    pub index: u32,
    pub util: Vec<u32>,
    pub power: Vec<f64>,
    pub temp: Vec<u32>,
    pub mem_used: Vec<u64>,
    pub pcie_rx_mb: Vec<f64>,
    pub pcie_tx_mb: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct HistorySnapshot {
    pub tok_s: Vec<f64>,
    pub prefill_tok_s_mean: Vec<f64>,
    pub slot_tok_s: Vec<Vec<f64>>,
    pub gpus: Vec<GpuHistorySeries>,
}

#[derive(Debug, Clone)]
pub struct TelemetryFrame {
    pub hardware: HardwareSnapshot,
    pub hardware_static: HardwareStatic,
    pub history: HistorySnapshot,
}

struct Inner {
    gpu_indices: Vec<u32>,
    static_info: HardwareStatic,
    gpu_peaks: Vec<u64>,
    latest: HardwareSnapshot,
    tok_s_hist: VecDeque<f64>,
    prefill_hist: VecDeque<f64>,
    slot_tok_s_hist: VecDeque<Vec<f64>>,
    disk_hist: VecDeque<f64>,
    disk_prev: Option<(Instant, u64)>,
    gpu_hist: Vec<GpuHistoryInner>,
}

#[derive(Default)]
struct GpuHistoryInner {
    index: u32,
    util: VecDeque<u32>,
    power: VecDeque<f64>,
    temp: VecDeque<u32>,
    mem_used: VecDeque<u64>,
    pcie_rx_mb: VecDeque<f64>,
    pcie_tx_mb: VecDeque<f64>,
}

fn push_bounded<T>(q: &mut VecDeque<T>, v: T) {
    if q.len() >= HISTORY_LEN {
        q.pop_front();
    }
    q.push_back(v);
}

#[derive(Clone)]
pub struct TelemetryStore {
    inner: Arc<Mutex<Inner>>,
}

impl Default for TelemetryStore {
    fn default() -> Self {
        Self::new()
    }
}

impl TelemetryStore {
    pub fn new() -> Self {
        Self::new_for_gpus(&[])
    }

    pub fn new_for_gpus(requested_gpus: &[u32]) -> Self {
        let mut sys = System::new_all();
        sys.refresh_cpu_all();
        sys.refresh_memory();
        let cpu_name = sys
            .cpus()
            .first()
            .map(|c| c.brand().trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "x86_64 CPU".to_string());
        let threads = sys.cpus().len().max(1);
        let cores = sys.physical_core_count().unwrap_or(threads);

        let n_gpus = nvml_device_count();
        let mut gpu_indices: Vec<u32> = if !requested_gpus.is_empty() {
            requested_gpus
                .iter()
                .copied()
                .filter(|&idx| n_gpus == 0 || idx < n_gpus)
                .collect()
        } else {
            (0..n_gpus).collect()
        };
        gpu_indices.dedup();
        if gpu_indices.is_empty() && !requested_gpus.is_empty() {
            gpu_indices.push(requested_gpus[0]);
        }

        let mut static_gpus = Vec::with_capacity(gpu_indices.len());
        let mut gpu_hist = Vec::with_capacity(gpu_indices.len());
        let mut driver = String::new();
        let mut cuda = String::new();
        for &idx in &gpu_indices {
            let t = query_nvml_full_telemetry(idx);
            if driver.is_empty() && !t.driver_version.is_empty() {
                driver = t.driver_version.clone();
            }
            if cuda.is_empty() && !t.cuda_version.is_empty() {
                cuda = t.cuda_version.clone();
            }
            static_gpus.push(GpuStaticInfo {
                index: idx,
                name: if t.name.is_empty() {
                    format!("GPU {idx}")
                } else {
                    t.name
                },
                bus: if t.bus_id.is_empty() {
                    format!("gpu:{idx}")
                } else {
                    t.bus_id
                },
            });
            gpu_hist.push(GpuHistoryInner {
                index: idx,
                ..GpuHistoryInner::default()
            });
        }
        if driver.is_empty() {
            driver = "NVML".to_string();
        }
        if cuda.is_empty() {
            cuda = "13.4".to_string();
        }

        let static_info = HardwareStatic {
            gpus: static_gpus,
            cpu_name,
            cores,
            threads,
            driver,
            cuda,
        };

        let init_disk = process_read_bytes().map(|b| (Instant::now(), b));
        let store = Self {
            inner: Arc::new(Mutex::new(Inner {
                gpu_peaks: vec![0u64; gpu_indices.len()],
                gpu_indices,
                static_info,
                latest: HardwareSnapshot::default(),
                tok_s_hist: VecDeque::with_capacity(HISTORY_LEN),
                prefill_hist: VecDeque::with_capacity(HISTORY_LEN),
                slot_tok_s_hist: VecDeque::with_capacity(HISTORY_LEN),
                disk_hist: VecDeque::with_capacity(HISTORY_LEN),
                disk_prev: init_disk,
                gpu_hist,
            })),
        };
        store.sample_once(&mut sys, 0.0, 0.0, &[0.0]);
        store
    }

    pub fn sample_once(
        &self,
        sys: &mut System,
        tok_s: f64,
        prefill_tok_s: f64,
        slot_rates: &[f64],
    ) {
        sys.refresh_cpu_usage();
        sys.refresh_memory();
        let cpu_pct = sys.global_cpu_usage() as f64;
        let ram_used = sys.used_memory();
        let ram_total = sys.total_memory();

        let cpus = sys.cpus();
        let cpu_ccd = if cpus.len() >= 24 {
            let mid = cpus.len() / 2;
            let c0: f64 =
                cpus[..mid].iter().map(|c| c.cpu_usage() as f64).sum::<f64>() / (mid as f64);
            let c1: f64 = cpus[mid..]
                .iter()
                .map(|c| c.cpu_usage() as f64)
                .sum::<f64>()
                / ((cpus.len() - mid) as f64);
            Some(json!([
                (c0 * 10.0).round() / 10.0,
                (c1 * 10.0).round() / 10.0
            ]))
        } else {
            None
        };

        let indices = {
            let Ok(g) = self.inner.lock() else {
                return;
            };
            g.gpu_indices.clone()
        };

        let mut raw_gpus = Vec::with_capacity(indices.len());
        for &idx in &indices {
            raw_gpus.push((idx, query_nvml_full_telemetry(idx)));
        }

        let cur_io = process_read_bytes().map(|b| (Instant::now(), b));

        let Ok(mut guard) = self.inner.lock() else {
            return;
        };
        while guard.gpu_peaks.len() < raw_gpus.len() {
            guard.gpu_peaks.push(0);
            guard.gpu_hist.push(GpuHistoryInner::default());
        }

        let disk_mb = match (guard.disk_prev, cur_io) {
            (Some((t0, b0)), Some((t1, b1))) => {
                guard.disk_prev = Some((t1, b1));
                let dt = t1.saturating_duration_since(t0).as_secs_f64();
                if dt > 0.05 && b1 >= b0 {
                    (((b1 - b0) as f64) / dt / (1024.0 * 1024.0) * 10.0).round() / 10.0
                } else {
                    0.0
                }
            }
            (_, next) => {
                guard.disk_prev = next;
                0.0
            }
        };

        let mut gpus = Vec::with_capacity(raw_gpus.len());
        for (slot_i, (gpu_idx, t)) in raw_gpus.into_iter().enumerate() {
            let mem_used = t.mem_used.unwrap_or(t.wddm_local_used);
            if mem_used > guard.gpu_peaks[slot_i] {
                guard.gpu_peaks[slot_i] = mem_used;
            }
            let util = t.util_gpu.unwrap_or(0);
            let temp = t.temp_c.unwrap_or(0);
            let power = (t.power_w.unwrap_or(0.0) * 10.0).round() / 10.0;
            let pcie_rx = (t.pcie_rx_mb.unwrap_or(0.0) * 10.0).round() / 10.0;
            let pcie_tx = (t.pcie_tx_mb.unwrap_or(0.0) * 10.0).round() / 10.0;
            let snap = GpuSnapshot {
                index: gpu_idx,
                util,
                mem_used,
                mem_total: t.mem_total.unwrap_or(0),
                temp,
                power,
                power_limit: t.power_limit_w.unwrap_or(0.0),
                pcie_gen: t.pcie_gen.unwrap_or(0),
                pcie_gen_max: t.pcie_gen_max.unwrap_or(0),
                pcie_width: t.pcie_width.unwrap_or(0),
                pcie_rx_mb: pcie_rx,
                pcie_tx_mb: pcie_tx,
                sm_clock: t.sm_clock.unwrap_or(0),
                mem_clock: t.mem_clock.unwrap_or(0),
                throttle: format_throttle(t.throttle_mask),
                mem_used_peak: guard.gpu_peaks[slot_i],
                expert_slots: None,
                h2d_gbps: None,
                vram_parts: None,
            };
            let h = &mut guard.gpu_hist[slot_i];
            h.index = gpu_idx;
            push_bounded(&mut h.util, util);
            push_bounded(&mut h.power, power);
            push_bounded(&mut h.temp, temp);
            push_bounded(&mut h.mem_used, mem_used);
            push_bounded(&mut h.pcie_rx_mb, pcie_rx);
            push_bounded(&mut h.pcie_tx_mb, pcie_tx);
            gpus.push(snap);
        }

        push_bounded(&mut guard.tok_s_hist, (tok_s * 10.0).round() / 10.0);
        push_bounded(
            &mut guard.prefill_hist,
            (prefill_tok_s * 10.0).round() / 10.0,
        );
        let rounded_slots: Vec<f64> = if slot_rates.is_empty() {
            vec![(tok_s * 10.0).round() / 10.0]
        } else {
            slot_rates
                .iter()
                .map(|&v| (v * 10.0).round() / 10.0)
                .collect()
        };
        push_bounded(&mut guard.slot_tok_s_hist, rounded_slots);
        push_bounded(&mut guard.disk_hist, disk_mb);

        guard.latest = HardwareSnapshot {
            gpus,
            cpu: (cpu_pct * 10.0).round() / 10.0,
            ram_used,
            ram_total,
            disk_read_mb: disk_mb,
            disk_hist: guard.disk_hist.iter().copied().collect(),
            cpu_ccd,
            ram_parts: None,
        };
    }

    pub fn snapshot(&self) -> TelemetryFrame {
        let Ok(guard) = self.inner.lock() else {
            return TelemetryFrame {
                hardware: HardwareSnapshot::default(),
                hardware_static: HardwareStatic {
                    gpus: Vec::new(),
                    cpu_name: "unknown".into(),
                    cores: 1,
                    threads: 1,
                    driver: "NVML".into(),
                    cuda: "13.4".into(),
                },
                history: HistorySnapshot::default(),
            };
        };
        let gpus = guard
            .gpu_hist
            .iter()
            .map(|h| GpuHistorySeries {
                index: h.index,
                util: h.util.iter().copied().collect(),
                power: h.power.iter().copied().collect(),
                temp: h.temp.iter().copied().collect(),
                mem_used: h.mem_used.iter().copied().collect(),
                pcie_rx_mb: h.pcie_rx_mb.iter().copied().collect(),
                pcie_tx_mb: h.pcie_tx_mb.iter().copied().collect(),
            })
            .collect();
        let n_slots = guard
            .slot_tok_s_hist
            .iter()
            .map(|row| row.len())
            .max()
            .unwrap_or(0);
        let mut slot_tok_s = vec![Vec::with_capacity(guard.slot_tok_s_hist.len()); n_slots];
        for sample in &guard.slot_tok_s_hist {
            for (j, col) in slot_tok_s.iter_mut().enumerate() {
                col.push(sample.get(j).copied().unwrap_or(0.0));
            }
        }
        TelemetryFrame {
            hardware: guard.latest.clone(),
            hardware_static: guard.static_info.clone(),
            history: HistorySnapshot {
                tok_s: guard.tok_s_hist.iter().copied().collect(),
                prefill_tok_s_mean: guard.prefill_hist.iter().copied().collect(),
                slot_tok_s,
                gpus,
            },
        }
    }

    pub fn spawn_sampler<F>(self, rate_fn: F)
    where
        F: Fn() -> (f64, f64, Vec<f64>) + Send + Sync + 'static,
    {
        std::thread::Builder::new()
            .name("aiko-rust-telemetry".into())
            .spawn(move || {
                let mut sys = System::new_all();
                loop {
                    std::thread::sleep(Duration::from_secs(1));
                    let (tok_s, pre_s, slot_rates) = rate_fn();
                    self.sample_once(&mut sys, tok_s, pre_s, &slot_rates);
                }
            })
            .ok();
    }
}
