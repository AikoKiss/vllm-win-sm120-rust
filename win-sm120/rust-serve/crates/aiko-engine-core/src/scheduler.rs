//! Native Rust continuous-batching V1 scheduler with paged KV block pool,
//! prefix caching, dynamic MTP depth selection, and Prometheus-parity metrics.

use crate::dynamic_mtp::DynamicMtpController;
use crate::kv_block_pool::{hash_token_blocks_sha256, RustBlockHashMap, RustFreeBlockQueue};
use crate::sampler::SamplingParams;
use crate::sched_fast::RustStopMatcher;
use std::collections::{HashMap, VecDeque};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestStatus {
    Waiting,
    Running,
    Preempted,
    FinishedStop,
    FinishedLength,
    FinishedAbort,
}

pub struct SchedulerRequest {
    pub id: String,
    pub prompt_tokens: Vec<u32>,
    pub output_tokens: Vec<u32>,
    pub num_computed_tokens: usize,
    pub num_cached_tokens: usize,
    pub block_ids: Vec<u32>,
    pub block_hashes: Vec<Vec<u8>>,
    pub sampling: SamplingParams,
    pub stop_matcher: Option<RustStopMatcher>,
    pub status: RequestStatus,
    pub arrival_seq: u64,
}

impl SchedulerRequest {
    pub fn total_tokens(&self) -> usize {
        self.prompt_tokens.len() + self.output_tokens.len()
    }

    pub fn token_at(&self, idx: usize) -> u32 {
        if idx < self.prompt_tokens.len() {
            self.prompt_tokens[idx]
        } else {
            self.output_tokens[idx - self.prompt_tokens.len()]
        }
    }

    pub fn remaining_prompt_tokens(&self) -> usize {
        self.prompt_tokens
            .len()
            .saturating_sub(self.num_computed_tokens)
    }
}

#[derive(Debug, Clone)]
pub struct ScheduledRequest {
    pub id: String,
    pub start_pos: usize,
    pub num_tokens: usize,
    pub is_prefill: bool,
    pub block_ids: Vec<u32>,
    pub speculative_k: usize,
}

#[derive(Debug, Clone, Default)]
pub struct SchedulerOutput {
    pub scheduled: Vec<ScheduledRequest>,
    pub total_scheduled_tokens: usize,
    pub dynamic_mtp_k: usize,
}

#[derive(Debug, Clone, Default)]
pub struct SchedulerMetrics {
    pub prefix_cache_hits: u64,
    pub prefix_cache_queries: u64,
    pub spec_drafts: u64,
    pub spec_draft_tokens: u64,
    pub spec_accepted_tokens: u64,
    pub num_preemptions: u64,
    pub dynamic_mtp_k: usize,
    pub num_requests_running: usize,
    pub num_requests_waiting: usize,
    pub kv_cache_usage_perc: f64,
}

pub struct SchedulerConfig {
    pub max_num_seqs: usize,
    pub max_num_batched_tokens: usize,
    pub block_size: usize,
    pub num_gpu_blocks: usize,
    pub enable_prefix_caching: bool,
    pub max_model_len: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_num_seqs: 64,
            max_num_batched_tokens: 8192,
            block_size: 16,
            num_gpu_blocks: 4096,
            enable_prefix_caching: true,
            max_model_len: 1_048_576,
        }
    }
}

pub struct RustScheduler {
    pub cfg: SchedulerConfig,
    waiting: VecDeque<String>,
    running: Vec<String>,
    requests: HashMap<String, SchedulerRequest>,
    free_blocks: RustFreeBlockQueue,
    ref_counts: Vec<u32>,
    block_hashes_by_id: Vec<Option<Vec<u8>>>,
    prefix_cache: RustBlockHashMap,
    next_arrival_seq: u64,
    mtp: Option<DynamicMtpController>,
    pub metrics: SchedulerMetrics,
}

impl RustScheduler {
    pub fn new(cfg: SchedulerConfig, mtp: Option<DynamicMtpController>) -> Self {
        let num_blocks = cfg.num_gpu_blocks.max(1);
        Self {
            cfg,
            waiting: VecDeque::new(),
            running: Vec::new(),
            requests: HashMap::new(),
            free_blocks: RustFreeBlockQueue::new(num_blocks).expect("valid num_blocks"),
            ref_counts: vec![0u32; num_blocks],
            block_hashes_by_id: vec![None; num_blocks],
            prefix_cache: RustBlockHashMap::new(),
            next_arrival_seq: 0,
            mtp,
            metrics: SchedulerMetrics::default(),
        }
    }

    pub fn add_request(&mut self, id: String, prompt_tokens: Vec<u32>, sampling: SamplingParams) {
        let stop_matcher = if sampling.stop.is_empty() {
            None
        } else {
            RustStopMatcher::new(sampling.stop.clone()).ok()
        };
        let arrival_seq = self.next_arrival_seq;
        self.next_arrival_seq += 1;
        let req = SchedulerRequest {
            id: id.clone(),
            prompt_tokens,
            output_tokens: Vec::new(),
            num_computed_tokens: 0,
            num_cached_tokens: 0,
            block_ids: Vec::new(),
            block_hashes: Vec::new(),
            sampling,
            stop_matcher,
            status: RequestStatus::Waiting,
            arrival_seq,
        };
        self.requests.insert(id.clone(), req);
        self.waiting.push_back(id);
        self.sync_counts();
    }

    pub fn abort_request(&mut self, id: &str) -> bool {
        if let Some(req) = self.requests.remove(id) {
            self.release_blocks(&req.block_ids);
            self.waiting.retain(|x| x != id);
            self.running.retain(|x| x != id);
            self.sync_counts();
            true
        } else {
            false
        }
    }

    pub fn get_request(&self, id: &str) -> Option<&SchedulerRequest> {
        self.requests.get(id)
    }

    pub fn has_pending(&self) -> bool {
        !self.waiting.is_empty() || !self.running.is_empty()
    }

    pub fn num_free_blocks(&self) -> usize {
        self.free_blocks.num_free()
    }

    fn alloc_blocks(&mut self, need: usize) -> Option<Vec<u32>> {
        if need == 0 {
            return Some(Vec::new());
        }
        if self.free_blocks.num_free() < need {
            return None;
        }
        let ids = self.free_blocks.popleft_n(need).ok()?;
        for &bid in &ids {
            // If this recycled free block was still indexed in the prefix cache, evict its stale entry.
            if let Some(old_hash) = self.block_hashes_by_id[bid as usize].take() {
                self.prefix_cache.pop(&old_hash, bid);
            }
            self.ref_counts[bid as usize] = 1;
        }
        Some(ids)
    }

    fn release_blocks(&mut self, block_ids: &[u32]) {
        let mut newly_free = Vec::new();
        for &bid in block_ids {
            let rc = &mut self.ref_counts[bid as usize];
            if *rc > 0 {
                *rc -= 1;
                if *rc == 0 {
                    newly_free.push(bid);
                }
            }
        }
        if !newly_free.is_empty() {
            self.free_blocks.append_n(&newly_free);
        }
    }

    fn lookup_prefix_blocks(&mut self, prompt_tokens: &[u32]) -> (Vec<u32>, Vec<Vec<u8>>) {
        if !self.cfg.enable_prefix_caching || prompt_tokens.len() < self.cfg.block_size {
            return (Vec::new(), Vec::new());
        }
        let n_full = prompt_tokens.len() / self.cfg.block_size;
        let toks_i32: Vec<i32> = prompt_tokens[..n_full * self.cfg.block_size]
            .iter()
            .map(|&t| t as i32)
            .collect();
        let hashes = hash_token_blocks_sha256(b"aiko-v1-kv", &toks_i32, self.cfg.block_size, &[]);
        let mut hit_blocks = Vec::new();
        let mut hit_hashes = Vec::new();
        self.metrics.prefix_cache_queries += n_full as u64;
        for h in hashes {
            let Some(bid) = self.prefix_cache.get_one(&h) else {
                break;
            };
            // Revive from free queue if refcount was 0.
            if self.ref_counts[bid as usize] == 0 {
                self.free_blocks.remove(bid as usize);
            }
            self.ref_counts[bid as usize] += 1;
            hit_blocks.push(bid);
            hit_hashes.push(h);
            self.metrics.prefix_cache_hits += 1;
        }
        (hit_blocks, hit_hashes)
    }

    fn commit_full_blocks(&mut self, req_id: &str) {
        if !self.cfg.enable_prefix_caching {
            return;
        }
        let bs = self.cfg.block_size;
        let (toks_i32, already_hashed, block_ids): (Vec<i32>, usize, Vec<u32>) = {
            let Some(req) = self.requests.get(req_id) else {
                return;
            };
            let n_full = (req.num_computed_tokens / bs).min(req.block_ids.len());
            if n_full <= req.block_hashes.len() {
                return;
            }
            let total_needed = n_full * bs;
            let mut toks = Vec::with_capacity(total_needed);
            for i in 0..total_needed {
                toks.push(req.token_at(i) as i32);
            }
            (
                toks,
                req.block_hashes.len(),
                req.block_ids[..n_full].to_vec(),
            )
        };
        let hashes = hash_token_blocks_sha256(b"aiko-v1-kv", &toks_i32, bs, &[]);
        if let Some(req) = self.requests.get_mut(req_id) {
            for (bi, h) in hashes.into_iter().enumerate().skip(already_hashed) {
                let bid = block_ids[bi];
                if self.block_hashes_by_id[bid as usize].is_none() {
                    self.prefix_cache.insert(&h, bid);
                    self.block_hashes_by_id[bid as usize] = Some(h.clone());
                }
                req.block_hashes.push(h);
            }
        }
    }

    pub fn schedule(&mut self) -> SchedulerOutput {
        let mut token_budget = self.cfg.max_num_batched_tokens;
        let mut out = SchedulerOutput::default();
        let bs = self.cfg.block_size;

        // 1. Schedule running requests (decode or continuing chunked prefill).
        let mut i = 0;
        while i < self.running.len() && token_budget > 0 {
            let rid = self.running[i].clone();
            let (start_pos, rem_prefill, total_after_step, have_blocks) = {
                let req = &self.requests[&rid];
                let rem = req.remaining_prompt_tokens();
                let step = if rem > 0 { rem.min(token_budget) } else { 1 };
                (
                    req.num_computed_tokens,
                    rem,
                    req.num_computed_tokens + step,
                    req.block_ids.len(),
                )
            };
            let need_blocks = total_after_step.div_ceil(bs).saturating_sub(have_blocks);
            if need_blocks > 0 {
                match self.alloc_blocks(need_blocks) {
                    Some(new_b) => {
                        if let Some(req) = self.requests.get_mut(&rid) {
                            req.block_ids.extend(new_b);
                        }
                    }
                    None => {
                        // Preempt the tail running request (FCFS protection).
                        if let Some(victim_id) = self.running.pop() {
                            self.metrics.num_preemptions += 1;
                            let vblocks = if let Some(v) = self.requests.get_mut(&victim_id) {
                                v.status = RequestStatus::Preempted;
                                v.num_computed_tokens = 0;
                                v.num_cached_tokens = 0;
                                v.block_hashes.clear();
                                std::mem::take(&mut v.block_ids)
                            } else {
                                Vec::new()
                            };
                            self.release_blocks(&vblocks);
                            self.waiting.push_front(victim_id);
                            if self.running.len() <= i {
                                break;
                            }
                            continue;
                        }
                        break;
                    }
                }
            }
            let step_toks = total_after_step - start_pos;
            token_budget -= step_toks;
            let req = &self.requests[&rid];
            out.scheduled.push(ScheduledRequest {
                id: rid,
                start_pos,
                num_tokens: step_toks,
                is_prefill: rem_prefill > 0,
                block_ids: req.block_ids.clone(),
                speculative_k: 0,
            });
            out.total_scheduled_tokens += step_toks;
            i += 1;
        }

        // 2. Admit waiting requests while budget & concurrency slots allow.
        while self.running.len() < self.cfg.max_num_seqs && token_budget > 0 {
            let Some(rid) = self.waiting.front().cloned() else {
                break;
            };
            let prompt = self.requests[&rid].prompt_tokens.clone();
            let (cached_blocks, cached_hashes) = self.lookup_prefix_blocks(&prompt);
            // Keep at least 1 uncached token so the model produces logits.
            let max_cached = cached_blocks.len().min(prompt.len().saturating_sub(1) / bs);
            let mut hit_blocks = cached_blocks;
            let mut hit_hashes = cached_hashes;
            if hit_blocks.len() > max_cached {
                let extra: Vec<u32> = hit_blocks.drain(max_cached..).collect();
                hit_hashes.truncate(max_cached);
                self.release_blocks(&extra);
            }
            let cached_toks = hit_blocks.len() * bs;
            let to_compute = (prompt.len() - cached_toks).min(token_budget);
            if to_compute == 0 {
                self.release_blocks(&hit_blocks);
                break;
            }
            let total_blocks_needed = (cached_toks + to_compute).div_ceil(bs);
            let new_blocks_needed = total_blocks_needed.saturating_sub(hit_blocks.len());
            let Some(new_blocks) = self.alloc_blocks(new_blocks_needed) else {
                self.release_blocks(&hit_blocks);
                break;
            };
            hit_blocks.extend(new_blocks);
            self.waiting.pop_front();
            if let Some(req) = self.requests.get_mut(&rid) {
                req.status = RequestStatus::Running;
                req.num_cached_tokens = cached_toks;
                req.num_computed_tokens = cached_toks;
                req.block_ids = hit_blocks.clone();
                req.block_hashes = hit_hashes;
            }
            self.running.push(rid.clone());
            token_budget -= to_compute;
            out.scheduled.push(ScheduledRequest {
                id: rid,
                start_pos: cached_toks,
                num_tokens: to_compute,
                is_prefill: true,
                block_ids: hit_blocks,
                speculative_k: 0,
            });
            out.total_scheduled_tokens += to_compute;
        }

        // 3. Assign dynamic MTP speculative depth k for decode batch.
        let decode_bs = out.scheduled.iter().filter(|s| !s.is_prefill).count();
        let dyn_k = if let Some(mtp) = self.mtp.as_mut() {
            if decode_bs > 0 {
                mtp.select_k(decode_bs as i64).max(0) as usize
            } else {
                0
            }
        } else {
            0
        };
        if dyn_k > 0 {
            for s in &mut out.scheduled {
                if !s.is_prefill {
                    s.speculative_k = dyn_k;
                }
            }
        }
        out.dynamic_mtp_k = dyn_k;
        self.metrics.dynamic_mtp_k = dyn_k;
        self.sync_counts();
        out
    }

    /// Record completion of a scheduled step for one request, emitting finish status if done.
    pub fn update_after_step(
        &mut self,
        req_id: &str,
        num_computed_delta: usize,
        new_tokens: &[u32],
        eos_token_id: u32,
        draft_k: usize,
        accepted_k: usize,
    ) -> Option<RequestStatus> {
        if draft_k > 0 {
            self.metrics.spec_drafts += 1;
            self.metrics.spec_draft_tokens += draft_k as u64;
            self.metrics.spec_accepted_tokens += accepted_k as u64;
            if let Some(mtp) = self.mtp.as_mut() {
                mtp.observe(draft_k as i64, accepted_k as i64);
            }
        }

        let finish = {
            let req = self.requests.get_mut(req_id)?;
            req.num_computed_tokens += num_computed_delta;
            for &t in new_tokens {
                req.output_tokens.push(t);
                if t == eos_token_id {
                    req.status = RequestStatus::FinishedStop;
                    break;
                }
                if req.output_tokens.len() >= req.sampling.max_tokens {
                    req.status = RequestStatus::FinishedLength;
                    break;
                }
            }
            if req.status == RequestStatus::Running {
                None
            } else {
                Some(req.status)
            }
        };

        self.commit_full_blocks(req_id);

        if let Some(st) = finish {
            if let Some(req) = self.requests.remove(req_id) {
                self.release_blocks(&req.block_ids);
            }
            self.running.retain(|x| x != req_id);
            self.sync_counts();
            return Some(st);
        }
        self.sync_counts();
        None
    }

    fn sync_counts(&mut self) {
        self.metrics.num_requests_running = self.running.len();
        self.metrics.num_requests_waiting = self.waiting.len();
        let total = self.cfg.num_gpu_blocks.max(1) as f64;
        let used = (self
            .cfg
            .num_gpu_blocks
            .saturating_sub(self.free_blocks.num_free())) as f64;
        self.metrics.kv_cache_usage_perc = used / total;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamic_mtp::DynamicMtpConfig;

    #[test]
    fn test_chunked_prefill_and_decode() {
        let cfg = SchedulerConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 16,
            block_size: 4,
            num_gpu_blocks: 32,
            enable_prefix_caching: true,
            max_model_len: 1024,
        };
        let mut sched = RustScheduler::new(cfg, None);
        sched.add_request(
            "r1".into(),
            (0..24u32).collect(),
            SamplingParams {
                max_tokens: 3,
                ..Default::default()
            },
        );
        // Step 1: chunk 16 of 24
        let s1 = sched.schedule();
        assert_eq!(s1.scheduled.len(), 1);
        assert_eq!(s1.scheduled[0].num_tokens, 16);
        assert!(s1.scheduled[0].is_prefill);
        assert!(sched.update_after_step("r1", 16, &[], 2, 0, 0).is_none());
        // Step 2: remaining 8 of 24 + emit first token
        let s2 = sched.schedule();
        assert_eq!(s2.scheduled[0].start_pos, 16);
        assert_eq!(s2.scheduled[0].num_tokens, 8);
        assert!(sched.update_after_step("r1", 8, &[100], 2, 0, 0).is_none());
        // Step 3: decode
        let s3 = sched.schedule();
        assert!(!s3.scheduled[0].is_prefill);
        assert_eq!(s3.scheduled[0].num_tokens, 1);
        assert!(sched.update_after_step("r1", 1, &[101], 2, 0, 0).is_none());
        // Step 4: finishes on max_tokens=3
        let s4 = sched.schedule();
        assert_eq!(s4.scheduled.len(), 1);
        assert_eq!(
            sched.update_after_step("r1", 1, &[102], 2, 0, 0),
            Some(RequestStatus::FinishedLength)
        );
        assert_eq!(sched.num_free_blocks(), 32);
    }

    #[test]
    fn test_prefix_cache_reuse() {
        let cfg = SchedulerConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 64,
            block_size: 4,
            num_gpu_blocks: 32,
            enable_prefix_caching: true,
            max_model_len: 1024,
        };
        let mut sched = RustScheduler::new(cfg, None);
        let shared: Vec<u32> = (10..22).collect(); // 3 full blocks of 4
        sched.add_request("r1".into(), shared.clone(), SamplingParams::default());
        let _ = sched.schedule();
        sched.update_after_step("r1", 12, &[2], 2, 0, 0);

        let mut p2 = shared;
        p2.push(99);
        sched.add_request("r2".into(), p2, SamplingParams::default());
        let s2 = sched.schedule();
        assert_eq!(s2.scheduled[0].start_pos, 12);
        assert_eq!(s2.scheduled[0].num_tokens, 1);
        assert_eq!(sched.metrics.prefix_cache_hits, 3);
    }

    #[test]
    fn test_dynamic_mtp_depth_assigned() {
        let cfg = SchedulerConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 64,
            block_size: 4,
            num_gpu_blocks: 32,
            enable_prefix_caching: false,
            max_model_len: 1024,
        };
        let caps = vec![0i64, 5, 2, 2, 2];
        let mtp = DynamicMtpController::new(DynamicMtpConfig {
            max_k: 5,
            min_k: 1,
            batch_size_caps: Some(caps),
            ema_alpha: 0.15,
            cooldown_steps: 2,
            probe_steps: 4,
            probe_threshold: 0.5,
            hysteresis_margin: 0.02,
            draft_cost_ratio: 0.05,
            verify_cost_ratio: 0.14,
            bs1_verify_cost_ratio: Some(0.025),
            batch_verify_slope: 0.45,
        })
        .expect("mtp");
        let mut sched = RustScheduler::new(cfg, Some(mtp));
        sched.add_request("r1".into(), vec![1, 3, 4], SamplingParams::default());
        let _ = sched.schedule();
        sched.update_after_step("r1", 3, &[5], 2, 0, 0);
        let s_dec = sched.schedule();
        assert!((1..=5).contains(&s_dec.dynamic_mtp_k));
        assert_eq!(s_dec.scheduled[0].speculative_k, s_dec.dynamic_mtp_k);
    }
}
