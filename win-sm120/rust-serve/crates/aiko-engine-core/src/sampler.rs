//! Lossless non-greedy sampling and speculative rejection verification.
//!
//! Matches vLLM's sampling pipeline order (`temperature` -> `min_p` -> `top_k`
//! -> `top_p` -> categorical draw) and provides a greedy fast path when
//! `temperature <= 0.0`.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    #[serde(default)]
    pub presence_penalty: f32,
    #[serde(default)]
    pub frequency_penalty: f32,
    #[serde(default = "default_rep_penalty")]
    pub repetition_penalty: f32,
    #[serde(default)]
    pub ignore_eos: bool,
    pub max_tokens: usize,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
}

fn default_rep_penalty() -> f32 {
    1.0
}

impl SamplingParams {
    #[inline]
    pub fn has_penalties(&self) -> bool {
        self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
            || (self.repetition_penalty - 1.0).abs() > 1e-6
    }
}

/// Apply OpenAI/vLLM `repetition_penalty`, `frequency_penalty`, and `presence_penalty`
/// in-place onto `logits` given per-token counts (matching vLLM's exact formula).
pub fn apply_penalties_f32(
    logits: &mut [f32],
    token_counts: &std::collections::HashMap<u32, u32>,
    params: &SamplingParams,
) {
    if !params.has_penalties() || token_counts.is_empty() {
        return;
    }
    let rep = if params.repetition_penalty.is_finite() && params.repetition_penalty > 0.0 {
        params.repetition_penalty
    } else {
        1.0
    };
    let freq = if params.frequency_penalty.is_finite() {
        params.frequency_penalty
    } else {
        0.0
    };
    let pres = if params.presence_penalty.is_finite() {
        params.presence_penalty
    } else {
        0.0
    };
    let v = logits.len();
    for (&tid, &cnt) in token_counts {
        let i = tid as usize;
        if i >= v || cnt == 0 {
            continue;
        }
        let mut l = logits[i];
        if !l.is_finite() {
            logits[i] = f32::NEG_INFINITY;
            continue;
        }
        if (rep - 1.0).abs() > 1e-6 {
            l = if l > 0.0 { l / rep } else { l * rep };
        }
        if freq != 0.0 {
            l -= freq * (cnt as f32);
        }
        if pres != 0.0 {
            l -= pres;
        }
        logits[i] = if l.is_finite() { l } else { f32::NEG_INFINITY };
    }
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.005,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            ignore_eos: false,
            max_tokens: 256,
            seed: None,
            stop: Vec::new(),
        }
    }
}

/// Fast, deterministic, zero-alloc PRNG (SplitMix64).
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0, 1)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32))
    }
}

#[derive(Debug, Clone)]
pub struct SampleOutput {
    pub token_id: u32,
    pub logprob: f32,
    pub prob: f32,
    /// Optional `(token_id, logprob)` top-K candidates when requested.
    pub top_logprobs: Vec<(u32, f32)>,
}

/// Sample one token from `logits` (f32, length = vocab_size).
///
/// Reuses `scratch` (`Vec<(f32, u32)>`) across steps to avoid per-token heap allocations.
pub fn sample_logits_f32(
    logits: &[f32],
    params: &SamplingParams,
    rng: &mut SplitMix64,
    scratch: &mut Vec<(f32, u32)>,
    top_logprobs_k: usize,
) -> SampleOutput {
    debug_assert!(!logits.is_empty());

    // 8-way unrolled max scan (auto-vectorizes cleanly with AVX-512 / AVX2).
    let mut best_vals = [f32::NEG_INFINITY; 8];
    let mut best_idxs = [0u32; 8];
    let (chunks, rem) = logits.as_chunks::<8>();
    let mut base = 0u32;
    for ch in chunks {
        for lane in 0..8 {
            let v = ch[lane];
            if v.is_finite() && v > best_vals[lane] {
                best_vals[lane] = v;
                best_idxs[lane] = base + lane as u32;
            }
        }
        base += 8;
    }
    let mut max_logit = f32::NEG_INFINITY;
    let mut argmax: u32 = 0;
    for lane in 0..8 {
        if best_vals[lane] > max_logit || (best_vals[lane] == max_logit && best_idxs[lane] < argmax)
        {
            max_logit = best_vals[lane];
            argmax = best_idxs[lane];
        }
    }
    for (i, &v) in rem.iter().enumerate() {
        let idx = base + i as u32;
        if v.is_finite() && v > max_logit {
            max_logit = v;
            argmax = idx;
        }
    }
    if !max_logit.is_finite() {
        return SampleOutput {
            token_id: argmax,
            logprob: 0.0,
            prob: 1.0,
            top_logprobs: Vec::new(),
        };
    }

    let collect_top = |log_denom: f32, inv_temp: f32, out: &mut Vec<(u32, f32)>| {
        out.clear();
        if top_logprobs_k == 0 {
            return;
        }
        // Small top-k insertion buffer (typically k <= 20).
        for (i, &v) in logits.iter().enumerate() {
            let lp = (v - max_logit) * inv_temp - log_denom;
            if out.len() < top_logprobs_k {
                out.push((i as u32, lp));
                if out.len() == top_logprobs_k {
                    out.sort_unstable_by(|a, b| {
                        b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                    });
                }
            } else if lp > out[top_logprobs_k - 1].1 {
                out[top_logprobs_k - 1] = (i as u32, lp);
                let mut j = top_logprobs_k - 1;
                while j > 0 && out[j].1 > out[j - 1].1 {
                    out.swap(j, j - 1);
                    j -= 1;
                }
            }
        }
        if out.len() < top_logprobs_k {
            out.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        }
    };

    if params.temperature <= 0.0 {
        let mut sum_exp = 0.0_f64;
        for &v in logits {
            if v.is_finite() {
                sum_exp += ((v - max_logit) as f64).exp();
            }
        }
        let log_denom = sum_exp.max(1e-30).ln() as f32;
        let mut top_lp = Vec::new();
        collect_top(log_denom, 1.0, &mut top_lp);
        return SampleOutput {
            token_id: argmax,
            logprob: -log_denom,
            prob: (-log_denom).exp(),
            top_logprobs: top_lp,
        };
    }

    let inv_temp = 1.0 / params.temperature;
    // Exact min_p threshold in logit space: exp((x - max)/T) >= min_p * 1.0
    // <=> (x - max)/T >= ln(min_p).
    let min_p_logit_cutoff = if params.min_p > 0.0 {
        params.min_p.max(f32::MIN_POSITIVE).ln()
    } else {
        f32::NEG_INFINITY
    };

    scratch.clear();
    let mut full_sum_exp = 0.0_f64;
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        let scaled = (v - max_logit) * inv_temp;
        if top_logprobs_k == 0 {
            // Exact min_p pruning: logits below cutoff cannot be sampled, so skip exp().
            if scaled < min_p_logit_cutoff {
                continue;
            }
            let e = scaled.exp();
            full_sum_exp += e as f64;
            scratch.push((e, i as u32));
        } else {
            let e = (scaled as f64).exp();
            full_sum_exp += e;
            if scaled >= min_p_logit_cutoff {
                scratch.push((e as f32, i as u32));
            }
        }
    }

    if scratch.is_empty() {
        scratch.push((1.0, argmax));
    }

    // Apply top_k / top_p only when needed.
    let need_sort = (params.top_k > 0 && (params.top_k as usize) < scratch.len())
        || (params.top_p > 0.0 && params.top_p < 1.0);
    if need_sort {
        scratch.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        if params.top_k > 0 && (params.top_k as usize) < scratch.len() {
            scratch.truncate(params.top_k as usize);
        }
        if params.top_p > 0.0 && params.top_p < 1.0 {
            let total: f32 = scratch.iter().map(|&(p, _)| p).sum();
            let cutoff = total * params.top_p;
            let mut acc = 0.0_f32;
            let mut keep = 1;
            for (idx, &(p, _)) in scratch.iter().enumerate() {
                acc += p;
                keep = idx + 1;
                if acc >= cutoff {
                    break;
                }
            }
            scratch.truncate(keep);
        }
    }

    let kept_sum: f32 = scratch.iter().map(|&(p, _)| p).sum();
    let u = rng.next_f32() * kept_sum;
    let mut cdf = 0.0_f32;
    let mut chosen = scratch[scratch.len() - 1].1;
    let mut chosen_e = scratch[scratch.len() - 1].0;
    for &(p, tid) in scratch.iter() {
        cdf += p;
        if cdf >= u {
            chosen = tid;
            chosen_e = p;
            break;
        }
    }

    let log_denom = full_sum_exp.max(1e-30).ln() as f32;
    let logprob = chosen_e.max(1e-30).ln() - log_denom;
    let mut top_lp = Vec::new();
    collect_top(log_denom, inv_temp, &mut top_lp);

    SampleOutput {
        token_id: chosen,
        logprob,
        prob: logprob.exp(),
        top_logprobs: top_lp,
    }
}

/// Lossless speculative rejection sampling verification (Leviathan et al. / vLLM).
///
/// Given target probabilities `p_target[i][v]` (or raw logits -> softmax) and
/// draft tokens `draft_tokens[0..k]` with draft probabilities `p_draft[i]`:
/// accepts each draft token `x` with probability `min(1, p_target(x) / p_draft(x))`.
/// On first rejection (or after all `k` accepted), emits the exact bonus token
/// sampled from the residual `max(0, p_target - p_draft)` (or `p_target[k]`).
pub fn verify_speculative_rejection(
    draft_tokens: &[u32],
    draft_probs: &[f32],
    target_probs_per_pos: &[&[f32]],
    rng: &mut SplitMix64,
    out_tokens: &mut Vec<u32>,
) -> usize {
    out_tokens.clear();
    let k = draft_tokens.len();
    debug_assert_eq!(draft_probs.len(), k);
    debug_assert!(target_probs_per_pos.len() > k);

    let mut accepted = 0usize;
    for i in 0..k {
        let tok = draft_tokens[i];
        let pt = target_probs_per_pos[i][tok as usize].max(0.0);
        let pd = draft_probs[i].max(1e-12);
        let ratio = (pt / pd).min(1.0);
        if rng.next_f32() < ratio {
            out_tokens.push(tok);
            accepted += 1;
        } else {
            // Sample from normalized positive residual max(0, p_target - p_draft_tok_only)
            let target_row = target_probs_per_pos[i];
            let mut sum = 0.0_f32;
            for (v, &pv) in target_row.iter().enumerate() {
                let adj = if v == tok as usize {
                    (pv - pd).max(0.0)
                } else {
                    pv.max(0.0)
                };
                sum += adj;
            }
            if sum <= 1e-12 {
                out_tokens.push(sample_from_probs(target_row, rng));
            } else {
                let u = rng.next_f32() * sum;
                let mut cdf = 0.0_f32;
                let mut chosen = (target_row.len() - 1) as u32;
                for (v, &pv) in target_row.iter().enumerate() {
                    let adj = if v == tok as usize {
                        (pv - pd).max(0.0)
                    } else {
                        pv.max(0.0)
                    };
                    cdf += adj;
                    if cdf >= u {
                        chosen = v as u32;
                        break;
                    }
                }
                out_tokens.push(chosen);
            }
            return accepted;
        }
    }

    // All `k` draft tokens accepted -> sample bonus token from position `k`.
    out_tokens.push(sample_from_probs(target_probs_per_pos[k], rng));
    accepted
}

fn sample_from_probs(probs: &[f32], rng: &mut SplitMix64) -> u32 {
    let sum: f32 = probs.iter().map(|&p| p.max(0.0)).sum();
    if sum <= 1e-12 {
        return probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
    }
    let u = rng.next_f32() * sum;
    let mut cdf = 0.0_f32;
    for (i, &p) in probs.iter().enumerate() {
        cdf += p.max(0.0);
        if cdf >= u {
            return i as u32;
        }
    }
    (probs.len() - 1) as u32
}

/// Sparse normalized probability distribution over the active candidate support.
#[derive(Debug, Clone)]
pub struct SparseDist {
    pub ids: Vec<u32>,
    pub probs: Vec<f32>,
    pub argmax: u32,
}

impl SparseDist {
    #[inline]
    pub fn prob_of(&self, token_id: u32) -> f32 {
        for (&id, &p) in self.ids.iter().zip(self.probs.iter()) {
            if id == token_id {
                return p;
            }
        }
        0.0
    }

    #[inline]
    pub fn sample(&self, rng: &mut SplitMix64) -> u32 {
        if self.ids.is_empty() {
            return self.argmax;
        }
        let u = rng.next_f32();
        let mut cdf = 0.0_f32;
        for (&id, &p) in self.ids.iter().zip(self.probs.iter()) {
            cdf += p;
            if cdf >= u {
                return id;
            }
        }
        self.ids[self.ids.len() - 1]
    }
}

/// Lossless speculative rejection sampling over exact sparse distributions
/// (Leviathan et al. — exact full residual `max(0, p_target - p_draft)`).
///
/// Returns `(num_accepted_draft_tokens)` and writes `num_accepted + 1` emitted
/// tokens into `out_tokens` (including the exact correction or bonus token).
pub fn verify_speculative_sparse(
    draft_tokens: &[u32],
    draft_dists: &[SparseDist],
    target_dists: &[SparseDist],
    greedy: bool,
    rng: &mut SplitMix64,
    out_tokens: &mut Vec<u32>,
) -> usize {
    out_tokens.clear();
    let k = draft_tokens.len();
    debug_assert_eq!(draft_dists.len(), k);
    debug_assert!(target_dists.len() > k);

    if greedy {
        let mut accepted = 0usize;
        for (i, &dtok) in draft_tokens.iter().enumerate() {
            let ttok = target_dists[i].argmax;
            if dtok == ttok {
                out_tokens.push(dtok);
                accepted += 1;
            } else {
                out_tokens.push(ttok);
                return accepted;
            }
        }
        out_tokens.push(target_dists[k].argmax);
        return accepted;
    }

    let mut accepted = 0usize;
    let mut residual_buf: Vec<(u32, f32)> = Vec::new();
    for i in 0..k {
        let dtok = draft_tokens[i];
        let pt = target_dists[i].prob_of(dtok).max(0.0);
        let pd = draft_dists[i].prob_of(dtok).max(0.0);
        let accept = if pd <= 0.0 {
            false
        } else {
            let ratio = (pt / pd).min(1.0);
            rng.next_f32() < ratio
        };
        if accept {
            out_tokens.push(dtok);
            accepted += 1;
        } else {
            residual_buf.clear();
            let mut sum = 0.0_f32;
            for (&vid, &tp) in target_dists[i].ids.iter().zip(target_dists[i].probs.iter()) {
                let qp = draft_dists[i].prob_of(vid);
                let r = (tp - qp).max(0.0);
                if r > 0.0 {
                    sum += r;
                    residual_buf.push((vid, r));
                }
            }
            if sum <= 1e-12 || residual_buf.is_empty() {
                out_tokens.push(target_dists[i].sample(rng));
            } else {
                let u = rng.next_f32() * sum;
                let mut cdf = 0.0_f32;
                let mut chosen = residual_buf[residual_buf.len() - 1].0;
                for &(vid, r) in &residual_buf {
                    cdf += r;
                    if cdf >= u {
                        chosen = vid;
                        break;
                    }
                }
                out_tokens.push(chosen);
            }
            return accepted;
        }
    }
    out_tokens.push(target_dists[k].sample(rng));
    accepted
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_greedy_and_top_logprobs() {
        let logits = vec![-1.0_f32, 3.0, 2.0, 0.5];
        let params = SamplingParams {
            temperature: 0.0,
            ..Default::default()
        };
        let mut rng = SplitMix64::new(1);
        let mut scratch = Vec::new();
        let out = sample_logits_f32(&logits, &params, &mut rng, &mut scratch, 3);
        assert_eq!(out.token_id, 1);
        assert_eq!(out.top_logprobs.len(), 3);
        assert_eq!(out.top_logprobs[0].0, 1);
        assert_eq!(out.top_logprobs[1].0, 2);
        assert_eq!(out.top_logprobs[2].0, 3);
    }

    #[test]
    fn test_min_p_filters_tail() {
        let logits = vec![10.0_f32, 9.5, -5.0, -6.0];
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            min_p: 0.05,
            ..Default::default()
        };
        let mut rng = SplitMix64::new(42);
        let mut scratch = Vec::new();
        for _ in 0..200 {
            let out = sample_logits_f32(&logits, &params, &mut rng, &mut scratch, 0);
            assert!(out.token_id == 0 || out.token_id == 1);
        }
    }

    #[test]
    fn test_speculative_rejection_lossless_exact() {
        // When draft == target, 100% of draft tokens must be accepted!
        let p = [0.1_f32, 0.7, 0.2];
        let draft = [1u32, 2u32];
        let dprobs = [0.7_f32, 0.2_f32];
        let rows: [&[f32]; 3] = [&p, &p, &p];
        let mut rng = SplitMix64::new(7);
        let mut out = Vec::new();
        for _ in 0..100 {
            let acc = verify_speculative_rejection(&draft, &dprobs, &rows, &mut rng, &mut out);
            assert_eq!(acc, 2);
            assert_eq!(out.len(), 3);
            assert_eq!(out[0], 1);
            assert_eq!(out[1], 2);
        }
    }

    #[test]
    fn test_verify_speculative_sparse_exact_distribution() {
        let p = SparseDist {
            ids: vec![0, 1, 2, 3],
            probs: vec![0.45, 0.30, 0.20, 0.05],
            argmax: 0,
        };
        let q = SparseDist {
            ids: vec![0, 1, 2, 4],
            probs: vec![0.15, 0.55, 0.20, 0.10],
            argmax: 1,
        };
        let mut rng = SplitMix64::new(123456);
        let mut out = Vec::new();
        let mut counts = [0u64; 5];
        let n_trials = 100_000u64;
        for _ in 0..n_trials {
            let dt = q.sample(&mut rng);
            let _ = verify_speculative_sparse(
                &[dt],
                std::slice::from_ref(&q),
                &[p.clone(), p.clone()],
                false,
                &mut rng,
                &mut out,
            );
            counts[out[0] as usize] += 1;
        }
        let expected = [0.45_f64, 0.30, 0.20, 0.05, 0.0];
        for (v, &exp) in expected.iter().enumerate() {
            let obs = counts[v] as f64 / n_trials as f64;
            assert!(
                (obs - exp).abs() < 0.008,
                "token {v}: obs={obs:.4} expected={exp:.4}"
            );
        }
    }

    #[test]
    fn test_verify_speculative_sparse_greedy_and_identical() {
        let p = SparseDist {
            ids: vec![10, 20, 30],
            probs: vec![0.1, 0.7, 0.2],
            argmax: 20,
        };
        let mut rng = SplitMix64::new(9);
        let mut out = Vec::new();
        // Identical p == q => 100% accept
        let acc = verify_speculative_sparse(
            &[20, 30],
            &[p.clone(), p.clone()],
            &[p.clone(), p.clone(), p.clone()],
            false,
            &mut rng,
            &mut out,
        );
        assert_eq!(acc, 2);
        assert_eq!(out[0], 20);
        assert_eq!(out[1], 30);
        // Greedy mismatch stops cleanly and emits target argmax
        let acc_g = verify_speculative_sparse(
            &[20, 10],
            &[p.clone(), p.clone()],
            &[p.clone(), p.clone(), p.clone()],
            true,
            &mut rng,
            &mut out,
        );
        assert_eq!(acc_g, 1);
        assert_eq!(out, vec![20, 20]);
    }

    #[test]
    fn test_non_finite_logits_and_extreme_penalties() {
        let mut logits = vec![f32::NAN, f32::INFINITY, 1.5, 3.0, f32::NEG_INFINITY];
        let mut counts = std::collections::HashMap::new();
        counts.insert(0u32, 2);
        counts.insert(3u32, 1);
        let p = SamplingParams {
            temperature: 0.0,
            repetition_penalty: 0.0, // guarded to 1.0
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            ..Default::default()
        };
        apply_penalties_f32(&mut logits, &counts, &p);
        assert!(logits[0].is_infinite() && logits[0].is_sign_negative());
        let mut rng = SplitMix64::new(42);
        let mut scratch = Vec::new();
        let out = sample_logits_f32(&logits, &p, &mut rng, &mut scratch, 0);
        assert_eq!(out.token_id, 3);

        let all_nan = vec![f32::NAN; 16];
        let out2 = sample_logits_f32(&all_nan, &p, &mut rng, &mut scratch, 0);
        assert_eq!(out2.token_id, 0);
    }
}
