//! Fast scheduler helpers: Aho-Corasick multi-pattern stop-string matcher and
//! single-pass contiguous decode metadata packer.

use aho_corasick::{AhoCorasick, MatchKind};

/// Compiled multi-pattern stop-string matcher (`O(text_len)` regardless of stop count).
pub struct RustStopMatcher {
    ac: AhoCorasick,
    stops: Vec<String>,
}

impl RustStopMatcher {
    pub fn new(stops: Vec<String>) -> Result<Self, String> {
        let filtered: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let ac = AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostFirst)
            .build(&filtered)
            .map_err(|e| format!("ValueError: failed to build stop matcher: {e}"))?;
        Ok(Self {
            ac,
            stops: filtered,
        })
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.stops.is_empty()
    }

    #[inline]
    pub fn contains_stop(&self, text: &str) -> bool {
        !self.stops.is_empty() && self.ac.is_match(text)
    }

    /// Return `(byte_start, byte_end, pattern_index)` of the earliest stop match.
    #[inline]
    pub fn find_first_stop(&self, text: &str) -> Option<(usize, usize, usize)> {
        if self.stops.is_empty() {
            return None;
        }
        self.ac
            .find(text)
            .map(|m| (m.start(), m.end(), m.pattern().as_usize()))
    }

    pub fn patterns(&self) -> &[String] {
        &self.stops
    }
}

/// Pack per-request scheduler metadata in a single Rust pass with zero allocations.
///
/// Writes:
/// - `out_idx_mapping[i] = req_indices[i]`
/// - `out_qsl[0] = 0`, `out_qsl[i + 1] = sum_{j<=i} num_scheduled[j]`
/// - `out_cu_logits[0] = 0`, `out_cu_logits[i + 1] = sum_{j<=i} num_logits[j]`
///
/// Returns `(total_scheduled_tokens, total_logits)`.
pub fn pack_decode_metadata(
    req_indices: &[i32],
    num_scheduled: &[i32],
    num_logits: &[i32],
    out_idx_mapping: &mut [i32],
    out_qsl: &mut [i32],
    out_cu_logits: &mut [i32],
) -> Result<(i32, i32), String> {
    let n = req_indices.len();
    if num_scheduled.len() != n || num_logits.len() != n {
        return Err("ValueError: input slice length mismatch".to_string());
    }
    if out_idx_mapping.len() < n || out_qsl.len() < n + 1 || out_cu_logits.len() < n + 1 {
        return Err("ValueError: output buffer too small".to_string());
    }
    out_qsl[0] = 0;
    out_cu_logits[0] = 0;
    let mut tok_sum = 0i32;
    let mut logit_sum = 0i32;
    for i in 0..n {
        out_idx_mapping[i] = req_indices[i];
        tok_sum = tok_sum.saturating_add(num_scheduled[i]);
        logit_sum = logit_sum.saturating_add(num_logits[i]);
        out_qsl[i + 1] = tok_sum;
        out_cu_logits[i + 1] = logit_sum;
    }
    Ok((tok_sum, logit_sum))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stop_matcher() {
        let m = RustStopMatcher::new(vec!["</s>".into(), "<|eot|>".into(), "END".into()]).unwrap();
        assert!(m.contains_stop("hello world</s>"));
        assert!(!m.contains_stop("hello world"));
        assert_eq!(m.find_first_stop("abc<|eot|>xyz"), Some((3, 10, 1)));
    }

    #[test]
    fn test_pack_decode_metadata() {
        let idx = [3, 0, 5];
        let sched = [4, 2, 1];
        let logits = [1, 2, 1];
        let mut out_idx = [0; 3];
        let mut out_qsl = [0; 4];
        let mut out_cu = [0; 4];
        let (ts, ls) = pack_decode_metadata(
            &idx,
            &sched,
            &logits,
            &mut out_idx,
            &mut out_qsl,
            &mut out_cu,
        )
        .unwrap();
        assert_eq!((ts, ls), (7, 4));
        assert_eq!(out_idx, [3, 0, 5]);
        assert_eq!(out_qsl, [0, 4, 6, 7]);
        assert_eq!(out_cu, [0, 1, 3, 4]);
    }
}
