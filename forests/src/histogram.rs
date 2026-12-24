//! CPU reference histogram search for depth-1 residual stumps (Issue #5).
//!
//! This is the correctness oracle for every other search backend. It is
//! written for clarity: per feature and bin it accumulates `count`, `Σr` and
//! `Σr²` of the correction-space residual `r`, then evaluates every threshold
//! with prefix/suffix scans.
//!
//! ## Gain model (squared error)
//!
//! Adding a constant `c` to `n` records with residual sum `s` and sum of
//! squares `q` changes the residual SSE from `q` to `q - 2cs + nc²`; the
//! reduction is `2cs - nc²`, maximised at `c* = s/n` giving `s²/n`. With a
//! clamp `|c| ≤ max_correction` the reduction is evaluated at the clamped `c`.
//! The gain is **only a ranking signal**; the scorer decides what is better.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

/// One chunk of quantised records plus their residual for the output being searched.
#[derive(Debug, Clone, Default)]
pub struct BinnedChunk {
    /// Records in the chunk.
    pub records: usize,
    /// Features per record.
    pub features: usize,
    /// Row-major bin indices (`records × features`).
    pub bins: Vec<u8>,
    /// Correction-space residual per record.
    pub residual: Vec<f32>,
    /// Optional per-record weight (1.0 when absent).
    pub weight: Option<Vec<f32>>,
    /// Global index of the first record (for diagnostics).
    pub first_index: u64,
}

/// A re-iterable source of [`BinnedChunk`]s (in-memory sample or streaming corpus).
pub trait ChunkSource {
    /// Visit every chunk in order.
    fn for_each_chunk(
        &self,
        f: &mut dyn FnMut(&BinnedChunk) -> Result<(), String>,
    ) -> Result<(), String>;
    /// Number of features per record.
    fn features(&self) -> usize;
    /// Total records.
    fn records(&self) -> u64;
    /// Human label for provenance (`memory-sample`, `streaming-full`, …).
    fn label(&self) -> String;
    /// In-memory chunks, when the source holds them (enables parallel accumulation).
    fn chunk_slice(&self) -> Option<&[BinnedChunk]> {
        None
    }
}

/// In-memory chunk source.
#[derive(Debug, Clone, Default)]
pub struct MemorySource {
    /// Chunks in order.
    pub chunks: Vec<BinnedChunk>,
    /// Label for provenance.
    pub label: String,
}

impl ChunkSource for MemorySource {
    fn for_each_chunk(
        &self,
        f: &mut dyn FnMut(&BinnedChunk) -> Result<(), String>,
    ) -> Result<(), String> {
        for c in &self.chunks {
            f(c)?;
        }
        Ok(())
    }
    fn features(&self) -> usize {
        self.chunks.first().map_or(0, |c| c.features)
    }
    fn records(&self) -> u64 {
        self.chunks.iter().map(|c| c.records as u64).sum()
    }
    fn label(&self) -> String {
        self.label.clone()
    }
    fn chunk_slice(&self) -> Option<&[BinnedChunk]> {
        Some(&self.chunks)
    }
}

/// Per-feature sufficient statistics, indexed `[bin]`.
#[derive(Debug, Clone, PartialEq)]
pub struct FeatureHistogram {
    /// Weighted record count per bin.
    pub count: Vec<f64>,
    /// Σ w·r per bin.
    pub sum: Vec<f64>,
    /// Σ w·r² per bin.
    pub sum_sq: Vec<f64>,
}

impl FeatureHistogram {
    /// Empty histogram with `bins` bins.
    pub fn new(bins: usize) -> Self {
        Self {
            count: vec![0.0; bins],
            sum: vec![0.0; bins],
            sum_sq: vec![0.0; bins],
        }
    }

    /// Add another histogram (same shape).
    pub fn merge(&mut self, other: &Self) {
        for b in 0..self.count.len() {
            self.count[b] += other.count[b];
            self.sum[b] += other.sum[b];
            self.sum_sq[b] += other.sum_sq[b];
        }
    }
}

/// Histograms for every feature.
#[derive(Debug, Clone, PartialEq)]
pub struct HistogramSet {
    /// One histogram per feature.
    pub features: Vec<FeatureHistogram>,
    /// Records accumulated.
    pub records: u64,
    /// Total Σ w·r² (SSE before any correction).
    pub total_sum_sq: f64,
    /// Total Σ w·r.
    pub total_sum: f64,
    /// Total Σ w.
    pub total_count: f64,
}

impl HistogramSet {
    /// Empty set; `bins_per_feature[f]` is the bin count of feature `f`.
    pub fn new(bins_per_feature: &[usize]) -> Self {
        Self {
            features: bins_per_feature
                .iter()
                .map(|&b| FeatureHistogram::new(b))
                .collect(),
            records: 0,
            total_sum_sq: 0.0,
            total_sum: 0.0,
            total_count: 0.0,
        }
    }

    /// Accumulate one chunk. `mask` (if given) selects which records count.
    pub fn accumulate(&mut self, chunk: &BinnedChunk, mask: Option<&[bool]>) {
        let nf = chunk.features;
        for r in 0..chunk.records {
            if mask.is_some_and(|m| !m[r]) {
                continue;
            }
            let w = chunk.weight.as_ref().map_or(1.0, |w| f64::from(w[r]));
            let res = f64::from(chunk.residual[r]);
            let row = &chunk.bins[r * nf..(r + 1) * nf];
            for (f, &b) in row.iter().enumerate() {
                let h = &mut self.features[f];
                let b = usize::from(b).min(h.count.len() - 1);
                h.count[b] += w;
                h.sum[b] += w * res;
                h.sum_sq[b] += w * res * res;
            }
            self.records += 1;
            self.total_count += w;
            self.total_sum += w * res;
            self.total_sum_sq += w * res * res;
        }
    }

    /// Remove `other`'s contribution, where `other` accumulated a subset of
    /// this set's rows (Issue #69).
    ///
    /// A split partitions its parent's rows exactly, so one child's histogram
    /// is the parent's minus the other's and need not be accumulated at all.
    /// Accumulating the *smaller* child and subtracting for the larger keeps
    /// the cancellation small and does the least work.
    ///
    /// Counts and squares are clamped at zero. They are non-negative by
    /// construction, and float cancellation on a bin whose rows all belong to
    /// the other child can otherwise leave a value like `-1e-16` — harmless
    /// arithmetically, but enough to make a variance negative and a gain `NaN`.
    pub fn subtract(&mut self, other: &Self) {
        for (a, b) in self.features.iter_mut().zip(&other.features) {
            for i in 0..a.count.len() {
                a.count[i] = (a.count[i] - b.count[i]).max(0.0);
                a.sum[i] -= b.sum[i];
                a.sum_sq[i] = (a.sum_sq[i] - b.sum_sq[i]).max(0.0);
            }
        }
        self.records = self.records.saturating_sub(other.records);
        self.total_count = (self.total_count - other.total_count).max(0.0);
        self.total_sum -= other.total_sum;
        self.total_sum_sq = (self.total_sum_sq - other.total_sum_sq).max(0.0);
    }

    /// Merge another set (same shape).
    pub fn merge(&mut self, other: &Self) {
        for (a, b) in self.features.iter_mut().zip(&other.features) {
            a.merge(b);
        }
        self.records += other.records;
        self.total_sum_sq += other.total_sum_sq;
        self.total_sum += other.total_sum;
        self.total_count += other.total_count;
    }

    /// Accumulate every chunk of a source (single thread).
    pub fn from_source(
        source: &dyn ChunkSource,
        bins_per_feature: &[usize],
    ) -> Result<Self, String> {
        let mut set = Self::new(bins_per_feature);
        source.for_each_chunk(&mut |c| {
            set.accumulate(c, None);
            Ok(())
        })?;
        Ok(set)
    }

    /// Accumulate with up to `threads` workers, each owning a contiguous
    /// **feature range** and scanning every record. Per-feature accumulation
    /// order is identical to [`Self::from_source`], so the result is
    /// bit-identical regardless of thread count; splitting by feature (not by
    /// chunk) keeps each worker's histograms small enough to stay cache-resident,
    /// which is what makes it faster (see `docs/benchmarks.md`). Falls back to
    /// the single-thread path when the source is not in memory.
    pub fn from_source_threads(
        source: &dyn ChunkSource,
        bins_per_feature: &[usize],
        threads: usize,
    ) -> Result<Self, String> {
        let Some(chunks) = source.chunk_slice() else {
            return Self::from_source(source, bins_per_feature);
        };
        let features = bins_per_feature.len();
        let threads = threads.max(1).min(features.max(1));
        if threads <= 1 || chunks.is_empty() {
            return Self::from_source(source, bins_per_feature);
        }
        let per = features.div_ceil(threads);
        let partials: Vec<Vec<FeatureHistogram>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..features)
                .step_by(per)
                .map(|lo| {
                    let hi = (lo + per).min(features);
                    scope.spawn(move || {
                        let mut hists: Vec<FeatureHistogram> = bins_per_feature[lo..hi]
                            .iter()
                            .map(|&b| FeatureHistogram::new(b))
                            .collect();
                        for chunk in chunks {
                            let nf = chunk.features;
                            for r in 0..chunk.records {
                                let w = chunk.weight.as_ref().map_or(1.0, |w| f64::from(w[r]));
                                let res = f64::from(chunk.residual[r]);
                                let row = &chunk.bins[r * nf + lo..r * nf + hi];
                                for (h, &b) in hists.iter_mut().zip(row) {
                                    let b = usize::from(b).min(h.count.len() - 1);
                                    h.count[b] += w;
                                    h.sum[b] += w * res;
                                    h.sum_sq[b] += w * res * res;
                                }
                            }
                        }
                        hists
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .map_err(|_| "histogram worker panicked".to_string())
                })
                .collect::<Result<Vec<_>, String>>()
        })?;
        let mut set = Self::new(&[]);
        set.features = partials.into_iter().flatten().collect();
        for chunk in chunks {
            for r in 0..chunk.records {
                let w = chunk.weight.as_ref().map_or(1.0, |w| f64::from(w[r]));
                let res = f64::from(chunk.residual[r]);
                set.records += 1;
                set.total_count += w;
                set.total_sum += w * res;
                set.total_sum_sq += w * res * res;
            }
        }
        Ok(set)
    }
}

/// Which side(s) receive a correction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Hash, PartialOrd, Ord)]
#[serde(rename_all = "kebab-case")]
pub enum StumpKind {
    /// Correct records with `x <= threshold`; right leaf is exactly zero.
    LeftOnly,
    /// Correct records with `x > threshold`; left leaf is exactly zero.
    RightOnly,
    /// Correct both sides.
    TwoLeaf,
}

impl StumpKind {
    /// All kinds in deterministic order.
    pub const ALL: [StumpKind; 3] = [
        StumpKind::LeftOnly,
        StumpKind::RightOnly,
        StumpKind::TwoLeaf,
    ];

    /// Kebab-case label (`left-only`, `right-only`, `two-leaf`).
    pub fn label(self) -> &'static str {
        match self {
            Self::LeftOnly => "left-only",
            Self::RightOnly => "right-only",
            Self::TwoLeaf => "two-leaf",
        }
    }

    /// Which leaves this kind corrects, `(left, right)` — the single place the
    /// variants' shape is spelled out (Issue #115).
    pub fn sides(self) -> (bool, bool) {
        match self {
            Self::LeftOnly => (true, false),
            Self::RightOnly => (false, true),
            Self::TwoLeaf => (true, true),
        }
    }

    /// Combine per-side fits `(correction, gain, records)` into this kind's
    /// `(left, right, gain, affected)`: an uncorrected side is a zero leaf and
    /// contributes no gain or records.
    pub fn combine(self, left: (f64, f64, f64), right: (f64, f64, f64)) -> (f64, f64, f64, f64) {
        let (use_left, use_right) = self.sides();
        let pick = |on: bool, side: (f64, f64, f64)| if on { side } else { (0.0, 0.0, 0.0) };
        let (cl, gl, nl) = pick(use_left, left);
        let (cr, gr, nr) = pick(use_right, right);
        (cl, cr, gl + gr, nl + nr)
    }

    /// Whether every side this kind corrects holds at least `min` records.
    pub fn meets_min_records(self, left_records: f64, right_records: f64, min: f64) -> bool {
        let (use_left, use_right) = self.sides();
        (!use_left || left_records >= min) && (!use_right || right_records >= min)
    }
}

impl std::fmt::Display for StumpKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// Search controls.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchControls {
    /// Minimum (weighted) records in any corrected leaf.
    pub min_leaf_records: f64,
    /// Clamp on |leaf correction|.
    pub max_correction: f64,
    /// Minimum predicted gain to report.
    pub min_gain: f64,
    /// Kinds to evaluate.
    pub kinds: Vec<StumpKind>,
    /// Stumps to return.
    pub top_k: usize,
    /// Diversity cap: at most this many stumps per feature (0 = unlimited).
    pub max_per_feature: usize,
    /// Prior strength `K` of the leaf estimate, in the same (weighted) units
    /// as the counts; 0 fits plain residual means (Issue #202).
    pub leaf_prior: f64,
}

impl Default for SearchControls {
    fn default() -> Self {
        Self {
            min_leaf_records: 50.0,
            max_correction: 1.0,
            min_gain: 0.0,
            kinds: StumpKind::ALL.to_vec(),
            top_k: 32,
            max_per_feature: 0,
            leaf_prior: 0.0,
        }
    }
}

/// A ranked stump discovery.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StumpCandidate {
    /// Feature index.
    pub feature: usize,
    /// Split is "after bin `bin`" (`x > edges[bin]`).
    pub bin: usize,
    /// Threshold value carried into the creature.
    pub threshold: f32,
    /// Which side(s) are corrected.
    pub kind: StumpKind,
    /// Correction for `x <= threshold`.
    pub left_correction: f32,
    /// Correction for `x > threshold`.
    pub right_correction: f32,
    /// Predicted SSE reduction.
    pub gain: f64,
    /// Records on the left.
    pub left_records: f64,
    /// Records on the right.
    pub right_records: f64,
    /// Records that receive a non-zero correction.
    pub affected_records: f64,
    /// `affected / total` — how concentrated the patch is.
    pub affected_fraction: f64,
    /// Backend label.
    pub backend: String,
}

/// The correction of a constant leaf holding `n` (weighted) records whose
/// residuals sum to `s`, and the SSE reduction it buys.
///
/// The correction is the posterior mean `s / (n + prior)` under a zero-centred
/// normal prior worth `prior` records (Issue #202, [`crate::shrinkage`]),
/// clamped to `±max_abs`; `prior = 0` is the plain mean. The gain is the
/// training SSE reduction at the correction actually applied, `2cs − nc²`.
/// Every constant-leaf search uses this one estimator.
#[inline]
pub fn leaf_estimate(s: f64, n: f64, prior: f64, max_abs: f64) -> (f64, f64) {
    if n <= 0.0 {
        return (0.0, 0.0);
    }
    let c = (s / (n + prior)).clamp(-max_abs, max_abs);
    (c, 2.0 * c * s - n * c * c)
}

/// Evaluate one threshold of one feature for a given kind.
fn evaluate_split(
    nl: f64,
    sl: f64,
    nr: f64,
    sr: f64,
    kind: StumpKind,
    controls: &SearchControls,
) -> Option<(f64, f64, f64, f64)> {
    if nl <= 0.0 || nr <= 0.0 {
        return None;
    }
    let (cl, gl) = leaf_estimate(sl, nl, controls.leaf_prior, controls.max_correction);
    let (cr, gr) = leaf_estimate(sr, nr, controls.leaf_prior, controls.max_correction);
    let (left, right, gain, affected) = kind.combine((cl, gl, nl), (cr, gr, nr));
    let ok = kind.meets_min_records(nl, nr, controls.min_leaf_records);
    if !ok || !gain.is_finite() || gain < controls.min_gain || gain <= 0.0 {
        return None;
    }
    Some((left, right, gain, affected))
}

/// Deterministic ordering: gain desc, then feature, bin, kind.
pub fn rank_order(a: &StumpCandidate, b: &StumpCandidate) -> Ordering {
    b.gain
        .total_cmp(&a.gain)
        .then(a.feature.cmp(&b.feature))
        .then(a.bin.cmp(&b.bin))
        .then(a.kind.cmp(&b.kind))
}

/// Keep the best `k` candidates (unordered), dropping the rest.
///
/// `rank_order` ties only between candidates with equal (feature, bin, kind),
/// which are bit-identical (a repeated kind), so unstable selection and sort
/// need no original position to reproduce the stable baseline.
fn keep_best(v: &mut Vec<StumpCandidate>, k: usize) {
    crate::select::keep_best_by(v, k, rank_order);
}

/// Evaluate every threshold of every feature and return the top-K stumps.
///
/// `thresholds(f, bin)` maps a bin boundary to its threshold value; features
/// with fewer than two bins are skipped. Selection avoids full sorts: a
/// per-feature cap and the global `top_k` each select the best entries, and
/// only the retained `top_k` are sorted.
pub fn search_stumps(
    set: &HistogramSet,
    thresholds: &dyn Fn(usize, usize) -> Option<f32>,
    controls: &SearchControls,
    backend: &str,
) -> Vec<StumpCandidate> {
    let mut out: Vec<StumpCandidate> = Vec::new();
    let mut buffer: Vec<StumpCandidate> = Vec::new();
    let capped = controls.max_per_feature > 0;
    let total = set.total_count;
    for (f, h) in set.features.iter().enumerate() {
        let bins = h.count.len();
        if bins < 2 {
            continue;
        }
        buffer.clear();
        let (mut nl, mut sl) = (0.0, 0.0);
        let n_total: f64 = h.count.iter().sum();
        let s_total: f64 = h.sum.iter().sum();
        for b in 0..bins - 1 {
            nl += h.count[b];
            sl += h.sum[b];
            let nr = n_total - nl;
            let sr = s_total - sl;
            let Some(threshold) = thresholds(f, b) else {
                continue;
            };
            for &kind in &controls.kinds {
                if let Some((left, right, gain, affected)) =
                    evaluate_split(nl, sl, nr, sr, kind, controls)
                {
                    let cand = StumpCandidate {
                        feature: f,
                        bin: b,
                        threshold,
                        kind,
                        left_correction: left as f32,
                        right_correction: right as f32,
                        gain,
                        left_records: nl,
                        right_records: nr,
                        affected_records: affected,
                        affected_fraction: if total > 0.0 { affected / total } else { 0.0 },
                        backend: backend.to_string(),
                    };
                    if capped {
                        buffer.push(cand);
                    } else {
                        out.push(cand);
                    }
                }
            }
        }
        if capped {
            keep_best(&mut buffer, controls.max_per_feature);
            out.append(&mut buffer);
        }
    }
    keep_best(&mut out, controls.top_k);
    out.sort_unstable_by(rank_order);
    out
}

/// Brute-force oracle: evaluates every distinct per-record threshold directly
/// (no histogram). Intended for tests and backend parity checks on small data.
pub fn brute_force_best_stump(
    values: &[Vec<f32>],
    residual: &[f32],
    feature: usize,
    controls: &SearchControls,
) -> Option<StumpCandidate> {
    let mut idx: Vec<usize> = (0..values.len()).collect();
    idx.sort_by(|&a, &b| values[a][feature].total_cmp(&values[b][feature]));
    let total_n = values.len() as f64;
    let total_s: f64 = residual.iter().map(|&r| f64::from(r)).sum();
    let mut best: Option<StumpCandidate> = None;
    let (mut nl, mut sl) = (0.0, 0.0);
    for (k, &i) in idx.iter().enumerate() {
        nl += 1.0;
        sl += f64::from(residual[i]);
        let t = values[i][feature];
        if t.is_nan() || idx.get(k + 1).is_some_and(|&j| values[j][feature] == t) {
            continue;
        }
        for &kind in &controls.kinds {
            if let Some((left, right, gain, affected)) =
                evaluate_split(nl, sl, total_n - nl, total_s - sl, kind, controls)
            {
                let cand = StumpCandidate {
                    feature,
                    bin: k,
                    threshold: t,
                    kind,
                    left_correction: left as f32,
                    right_correction: right as f32,
                    gain,
                    left_records: nl,
                    right_records: total_n - nl,
                    affected_records: affected,
                    affected_fraction: affected / total_n,
                    backend: "brute-force".into(),
                };
                if best
                    .as_ref()
                    .is_none_or(|b| rank_order(&cand, b) == Ordering::Less)
                {
                    best = Some(cand);
                }
            }
        }
    }
    best
}

#[cfg(test)]
#[path = "../examples/support/search_stumps_reference.rs"]
pub(crate) mod reference;

#[cfg(test)]
mod tests {
    use super::*;

    /// Issue #202 — the shared leaf estimate, against hand-worked numbers.
    #[test]
    fn the_leaf_estimate_shrinks_by_support_and_reports_the_applied_gain() {
        // S = 5 over n = 10: mean 0.5; with K = 10, c = 5/20 = 0.25 and the
        // gain is 2·0.25·5 − 10·0.25² = 1.875 (the plain mean's is 2.5).
        assert_eq!(leaf_estimate(5.0, 10.0, 0.0, 1.0), (0.5, 2.5));
        assert_eq!(leaf_estimate(5.0, 10.0, 10.0, 1.0), (0.25, 1.875));
        // The clamp comes after the prior, and the gain is the clamped one's.
        assert_eq!(leaf_estimate(5.0, 10.0, 10.0, 0.1), (0.1, 0.9));
        // Symmetric in the residual's sign.
        for k in [0.0, 1.0, 100.0] {
            let (c, g) = leaf_estimate(5.0, 10.0, k, 1.0);
            assert_eq!(leaf_estimate(-5.0, 10.0, k, 1.0), (-c, g));
        }
        // Residuals that cancel, and an empty leaf, are left alone.
        assert_eq!(leaf_estimate(0.0, 10.0, 100.0, 1.0), (0.0, 0.0));
        assert_eq!(leaf_estimate(0.0, 0.0, 100.0, 1.0), (0.0, 0.0));
        // One record is almost ignored, a million barely move.
        assert!((leaf_estimate(1.0, 1.0, 100.0, 1.0).0 - 1.0 / 101.0).abs() < 1e-15);
        assert!((leaf_estimate(1e6 * 0.5, 1e6, 100.0, 1.0).0 - 0.5).abs() < 1e-4);
    }

    /// Issue #202 — more prior never grows a leaf or its gain, more records
    /// at the same mean never shrink it, and `K = 0` is the old formula to
    /// the last bit.
    #[test]
    fn the_leaf_estimate_is_monotonic_and_zero_prior_is_the_plain_mean() {
        for n in [1.0, 3.0, 50.0, 7e5] {
            for mean in [-0.9f64, -0.013, 0.2, 3.0] {
                let s = mean * n;
                let old = {
                    let c = (s / n).clamp(-1.0, 1.0);
                    (c, 2.0 * c * s - n * c * c)
                };
                let zero = leaf_estimate(s, n, 0.0, 1.0);
                assert_eq!(
                    (zero.0.to_bits(), zero.1.to_bits()),
                    (old.0.to_bits(), old.1.to_bits())
                );
                let mut last = zero;
                for k in [1.0, 10.0, 100.0, 1000.0, 1e9] {
                    let next = leaf_estimate(s, n, k, 1.0);
                    assert!(next.0.abs() <= last.0.abs() && next.1 <= last.1 && next.1 > 0.0);
                    assert!(leaf_estimate(2.0 * s, 2.0 * n, k, 1.0).0.abs() >= next.0.abs());
                    last = next;
                }
            }
        }
    }

    /// Issue #202 — a rare split on noise outranks a well-supported one under
    /// plain means and loses to it under the prior; the prior does not move
    /// the minimum support.
    #[test]
    fn a_rare_noisy_split_loses_to_repeatable_evidence_under_the_prior() {
        // 10,000 records. Feature 0 isolates 20 whose residuals average 0.7;
        // feature 1 splits the rest evenly at ±0.03.
        let n = 10_000usize;
        let mut bins = Vec::with_capacity(2 * n);
        let mut residual = Vec::with_capacity(n);
        for r in 0..n {
            let rare = r % 500 == 0;
            // The rare records fall evenly on both halves.
            let half = if rare { r / 500 } else { r / 2 } % 2 == 0;
            bins.extend([u8::from(rare), u8::from(half)]);
            residual.push(if rare {
                0.7
            } else if half {
                0.03
            } else {
                -0.03
            });
        }
        let source = MemorySource {
            chunks: vec![BinnedChunk {
                records: n,
                features: 2,
                bins,
                residual,
                weight: None,
                first_index: 0,
            }],
            label: "rare".into(),
        };
        let hist = HistogramSet::from_source(&source, &[2, 2]).unwrap();
        let best = |k: f64, min: f64| {
            search_stumps(
                &hist,
                &|_, _| Some(0.5),
                &SearchControls {
                    min_leaf_records: min,
                    leaf_prior: k,
                    ..Default::default()
                },
                "cpu",
            )[0]
            .clone()
        };
        // Plain means: 20·0.7² = 9.8 beats about 10,000·0.03² = 9.
        assert_eq!(best(0.0, 10.0).feature, 0);
        let shrunk = best(100.0, 10.0);
        assert_eq!(shrunk.feature, 1, "the supported split ranks first");
        assert!(shrunk.right_correction > 0.02, "and is hardly shrunk");
        assert_eq!(best(0.0, 50.0).feature, 1, "the support gate is separate");
    }

    /// Issue #115 — one place combines per-side fits for every kind: the
    /// uncorrected side is a zero leaf and adds no gain or records.
    #[test]
    fn combine_zeroes_the_uncorrected_side() {
        let left = (0.25, 3.0, 10.0);
        let right = (-0.5, 4.0, 6.0);
        assert_eq!(
            StumpKind::LeftOnly.combine(left, right),
            (0.25, 0.0, 3.0, 10.0)
        );
        assert_eq!(
            StumpKind::RightOnly.combine(left, right),
            (0.0, -0.5, 4.0, 6.0)
        );
        assert_eq!(
            StumpKind::TwoLeaf.combine(left, right),
            (0.25, -0.5, 7.0, 16.0)
        );
    }

    /// Issue #115 — only a corrected side is held to the minimum leaf size.
    #[test]
    fn min_records_checks_only_corrected_sides() {
        // Left is big enough, right is not.
        assert!(StumpKind::LeftOnly.meets_min_records(5.0, 1.0, 5.0));
        assert!(!StumpKind::RightOnly.meets_min_records(5.0, 1.0, 5.0));
        assert!(!StumpKind::TwoLeaf.meets_min_records(5.0, 1.0, 5.0));
        // Boundary: exactly `min` on both sides passes every kind.
        for kind in StumpKind::ALL {
            assert!(kind.meets_min_records(5.0, 5.0, 5.0), "{kind}");
            assert!(!kind.meets_min_records(0.0, 0.0, 5.0), "{kind}");
        }
    }

    /// Issue #69 — the sibling trick: a split partitions its parent's rows
    /// exactly, so the second child is the parent minus the first and need not
    /// be accumulated at all. Pinned against exact accumulation of both.
    #[test]
    fn a_sibling_histogram_is_the_parent_minus_the_other_child() {
        // Two features, four bins each, weights and residuals both varied so
        // every accumulator field is exercised.
        let records = 400;
        let mut seed = 3u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / (1u64 << 24) as f32
        };
        let mut bins_data = Vec::with_capacity(records * 2);
        let mut residual = Vec::with_capacity(records);
        let mut weight = Vec::with_capacity(records);
        for _ in 0..records {
            bins_data.push((next() * 4.0) as u8 % 4);
            bins_data.push((next() * 4.0) as u8 % 4);
            residual.push(next() * 2.0 - 1.0);
            weight.push(0.5 + next());
        }
        let chunk = BinnedChunk {
            records,
            features: 2,
            bins: bins_data,
            residual,
            weight: Some(weight),
            first_index: 0,
        };
        let bins = vec![4usize, 4];
        let left_mask: Vec<bool> = (0..chunk.records).map(|r| chunk.bins[r * 2] < 2).collect();
        let right_mask: Vec<bool> = left_mask.iter().map(|k| !k).collect();

        let mut parent = HistogramSet::new(&bins);
        parent.accumulate(&chunk, None);
        let mut left = HistogramSet::new(&bins);
        left.accumulate(&chunk, Some(&left_mask));
        let mut exact_right = HistogramSet::new(&bins);
        exact_right.accumulate(&chunk, Some(&right_mask));

        let mut derived = parent.clone();
        derived.subtract(&left);

        assert_eq!(derived.records, exact_right.records);
        assert!((derived.total_count - exact_right.total_count).abs() <= 1e-9);
        assert!((derived.total_sum - exact_right.total_sum).abs() <= 1e-9);
        assert!((derived.total_sum_sq - exact_right.total_sum_sq).abs() <= 1e-9);
        for (d, e) in derived.features.iter().zip(&exact_right.features) {
            for b in 0..d.count.len() {
                assert!((d.count[b] - e.count[b]).abs() <= 1e-9, "count bin {b}");
                assert!((d.sum[b] - e.sum[b]).abs() <= 1e-9, "sum bin {b}");
                assert!((d.sum_sq[b] - e.sum_sq[b]).abs() <= 1e-9, "sumSq bin {b}");
            }
        }
        // Subtracting a set from itself leaves nothing negative to trip the
        // gain arithmetic up: counts and squares are clamped at zero.
        let mut empty = left.clone();
        empty.subtract(&left);
        assert!(
            empty
                .features
                .iter()
                .all(|f| f.count.iter().all(|c| *c >= 0.0))
        );
        assert!(
            empty
                .features
                .iter()
                .all(|f| f.sum_sq.iter().all(|s| *s >= 0.0))
        );
        assert_eq!(empty.records, 0);
    }
    use crate::bins::{BinCache, BinMeta, quantile_edges};

    fn cache_for(values: &[Vec<f32>], bins: usize) -> BinCache {
        let features = values[0].len();
        let edges: Vec<Vec<f32>> = (0..features)
            .map(|f| quantile_edges(&mut values.iter().map(|v| v[f]).collect(), bins))
            .collect();
        BinCache {
            meta: BinMeta {
                format_version: 1,
                algorithm_version: 1,
                input_count: features,
                output_count: 1,
                record_count: values.len() as u64,
                corpus_identity: "test".into(),
                requested_bins: bins,
                effective_bins: edges.iter().map(|e| (e.len() + 1) as u16).collect(),
                non_finite_counts: vec![0; features],
                non_finite_policy: String::new(),
                sample_records: values.len() as u64,
                sample_stride: 1,
                created_at_unix: 0,
                grid: None,
            },
            edges,
        }
    }

    fn source(cache: &BinCache, values: &[Vec<f32>], residual: &[f32]) -> MemorySource {
        let features = values[0].len();
        let flat: Vec<f32> = values.iter().flatten().copied().collect();
        let mut bins = Vec::new();
        cache.bin_rows(&flat, features, &mut bins);
        MemorySource {
            chunks: vec![BinnedChunk {
                records: values.len(),
                features,
                bins,
                residual: residual.to_vec(),
                weight: None,
                first_index: 0,
            }],
            label: "test".into(),
        }
    }

    #[test]
    fn finds_known_optimal_split_and_leaf_value() {
        // Feature 1 carries the signal: residual = +0.5 when x1 > 0.3 else 0.
        let values: Vec<Vec<f32>> = (0..200)
            .map(|i| vec![(i % 7) as f32, i as f32 / 200.0])
            .collect();
        let residual: Vec<f32> = values
            .iter()
            .map(|v| if v[1] > 0.3 { 0.5 } else { 0.0 })
            .collect();
        let cache = cache_for(&values, 20);
        let src = source(&cache, &values, &residual);
        let bins: Vec<usize> = (0..2).map(|f| cache.bins(f)).collect();
        let set = HistogramSet::from_source(&src, &bins).unwrap();
        let controls = SearchControls {
            min_leaf_records: 5.0,
            top_k: 5,
            ..Default::default()
        };
        let top = search_stumps(&set, &|f, b| cache.threshold(f, b), &controls, "cpu");
        let best = &top[0];
        assert_eq!(best.feature, 1);
        assert!(
            best.threshold >= 0.295 && best.threshold < 0.305,
            "threshold {}",
            best.threshold
        );
        assert_eq!(best.kind, StumpKind::RightOnly);
        assert!((best.right_correction - 0.5).abs() < 1e-6);
        assert_eq!(best.left_correction, 0.0);
        let expected_gain = 0.25 * residual.iter().filter(|&&r| r > 0.0).count() as f64;
        assert!((best.gain - expected_gain).abs() < 1e-9);
        assert_eq!(
            best.affected_records,
            residual.iter().filter(|&&r| r > 0.0).count() as f64
        );
    }

    #[test]
    fn histogram_matches_brute_force_when_bins_resolve_every_value() {
        let values: Vec<Vec<f32>> = (0..60)
            .map(|i| {
                vec![
                    ((i * 37) % 61) as f32 / 10.0,
                    ((i * 11) % 13) as f32,
                    ((i * 5) % 17) as f32 - 8.0,
                ]
            })
            .collect();
        let residual: Vec<f32> = values
            .iter()
            .map(|v| (v[0] * 0.3 - 1.0).sin() + if v[2] > 0.0 { 0.4 } else { -0.1 })
            .collect();
        let cache = cache_for(&values, 256);
        let src = source(&cache, &values, &residual);
        let bins: Vec<usize> = (0..3).map(|f| cache.bins(f)).collect();
        let set = HistogramSet::from_source(&src, &bins).unwrap();
        let controls = SearchControls {
            min_leaf_records: 3.0,
            top_k: 1000,
            ..Default::default()
        };
        let hist = search_stumps(&set, &|f, b| cache.threshold(f, b), &controls, "cpu");
        for f in 0..3 {
            let brute = brute_force_best_stump(&values, &residual, f, &controls).unwrap();
            let h = hist.iter().find(|c| c.feature == f).unwrap();
            assert!(
                (h.gain - brute.gain).abs() < 1e-6,
                "feature {f}: {} vs {}",
                h.gain,
                brute.gain
            );
            assert_eq!(h.kind, brute.kind);
            assert_eq!(h.threshold, brute.threshold);
        }
    }

    #[test]
    fn threaded_accumulation_matches_sequential() {
        let values: Vec<Vec<f32>> = (0..500)
            .map(|i| vec![((i * 37) % 61) as f32, ((i * 11) % 13) as f32])
            .collect();
        let residual: Vec<f32> = values
            .iter()
            .map(|v| (v[0] * 0.1).sin() + v[1] * 0.01)
            .collect();
        let cache = cache_for(&values, 32);
        let mut src = source(&cache, &values, &residual);
        // Split into 7 chunks.
        let one = src.chunks.remove(0);
        let nf = one.features;
        for (k, rows) in (0..one.records).collect::<Vec<_>>().chunks(73).enumerate() {
            let mut c = BinnedChunk {
                records: rows.len(),
                features: nf,
                first_index: k as u64,
                ..Default::default()
            };
            for &r in rows {
                c.bins.extend_from_slice(&one.bins[r * nf..(r + 1) * nf]);
                c.residual.push(one.residual[r]);
            }
            src.chunks.push(c);
        }
        let bins: Vec<usize> = (0..2).map(|f| cache.bins(f)).collect();
        let seq = HistogramSet::from_source(&src, &bins).unwrap();
        let par = HistogramSet::from_source_threads(&src, &bins, 4).unwrap();
        assert_eq!(seq.records, par.records);
        for (a, b) in seq.features.iter().zip(&par.features) {
            for k in 0..a.count.len() {
                assert_eq!(a.count[k], b.count[k]);
                assert!((a.sum[k] - b.sum[k]).abs() < 1e-9);
                assert!((a.sum_sq[k] - b.sum_sq[k]).abs() < 1e-9);
            }
        }
        assert_eq!(
            par,
            HistogramSet::from_source_threads(&src, &bins, 4).unwrap()
        );
    }

    #[test]
    fn controls_are_enforced_and_ranking_is_deterministic() {
        let values: Vec<Vec<f32>> = (0..100).map(|i| vec![i as f32]).collect();
        let residual: Vec<f32> = values
            .iter()
            .map(|v| if v[0] > 94.0 { 10.0 } else { 0.0 })
            .collect();
        let cache = cache_for(&values, 100);
        let src = source(&cache, &values, &residual);
        let set = HistogramSet::from_source(&src, &[cache.bins(0)]).unwrap();
        let strict = SearchControls {
            min_leaf_records: 10.0,
            max_correction: 1.0,
            top_k: 3,
            ..Default::default()
        };
        let top = search_stumps(&set, &|f, b| cache.threshold(f, b), &strict, "cpu");
        for c in &top {
            assert!(c.left_correction.abs() <= 1.0 && c.right_correction.abs() <= 1.0);
            assert!(c.affected_records >= 10.0);
        }
        let again = search_stumps(&set, &|f, b| cache.threshold(f, b), &strict, "cpu");
        assert_eq!(top, again);
        let none = SearchControls {
            min_gain: 1e12,
            ..strict.clone()
        };
        assert!(search_stumps(&set, &|f, b| cache.threshold(f, b), &none, "cpu").is_empty());
        let one_per = SearchControls {
            max_per_feature: 1,
            top_k: 10,
            ..strict
        };
        assert_eq!(
            search_stumps(&set, &|f, b| cache.threshold(f, b), &one_per, "cpu").len(),
            1
        );
    }

    #[allow(clippy::type_complexity)]
    fn bits(
        v: &[StumpCandidate],
    ) -> Vec<(
        usize,
        usize,
        u32,
        StumpKind,
        u32,
        u32,
        u64,
        u64,
        u64,
        u64,
        u64,
        String,
    )> {
        v.iter()
            .map(|c| {
                (
                    c.feature,
                    c.bin,
                    c.threshold.to_bits(),
                    c.kind,
                    c.left_correction.to_bits(),
                    c.right_correction.to_bits(),
                    c.gain.to_bits(),
                    c.left_records.to_bits(),
                    c.right_records.to_bits(),
                    c.affected_records.to_bits(),
                    c.affected_fraction.to_bits(),
                    c.backend.clone(),
                )
            })
            .collect()
    }

    /// Compare the live search with the frozen reference across the matrix.
    /// Returns whether a gain tie spans a cutoff for the full-kinds, uncapped case.
    fn assert_matches_reference(
        set: &HistogramSet,
        thresholds: &dyn Fn(usize, usize) -> Option<f32>,
        label: &str,
    ) -> bool {
        let kind_sets: Vec<Vec<StumpKind>> = {
            let mut k = vec![vec![]];
            k.extend(StumpKind::ALL.iter().map(|&x| vec![x]));
            k.push(StumpKind::ALL.to_vec());
            k.push(vec![
                StumpKind::TwoLeaf,
                StumpKind::LeftOnly,
                StumpKind::TwoLeaf,
            ]);
            k
        };
        let bases = [(1.0, 0.0), (3.0, 0.0), (1.0, 2.0), (0.5, 20.0)];
        let mut tie_spans_cutoff = false;
        for kinds in &kind_sets {
            for &(min_leaf_records, min_gain) in &bases {
                for max_per_feature in [0, 1, 2, 3, 7, usize::MAX] {
                    let base = SearchControls {
                        min_leaf_records,
                        min_gain,
                        kinds: kinds.clone(),
                        top_k: usize::MAX,
                        max_per_feature,
                        ..Default::default()
                    };
                    let full = reference::search_stumps(set, thresholds, &base, "cpu");
                    let n = full.len();
                    let ties: Vec<usize> = (0..n.saturating_sub(1))
                        .filter(|&i| full[i].gain == full[i + 1].gain)
                        .map(|i| i + 1)
                        .collect();
                    if kinds.len() == StumpKind::ALL.len()
                        && max_per_feature == 0
                        && !ties.is_empty()
                    {
                        tie_spans_cutoff = true;
                    }
                    let mut top_ks =
                        vec![0, 1, 2, 5, 32, n.saturating_sub(1), n, n + 1, usize::MAX];
                    top_ks.extend(ties);
                    for top_k in top_ks {
                        let controls = SearchControls {
                            top_k,
                            ..base.clone()
                        };
                        assert_eq!(
                            bits(&search_stumps(set, thresholds, &controls, "cpu")),
                            bits(&reference::search_stumps(set, thresholds, &controls, "cpu")),
                            "{label}: {controls:?}"
                        );
                    }
                }
            }
        }
        tie_spans_cutoff
    }

    /// Issue #189 — selection must reproduce the stable-sort baseline exactly,
    /// including exact gain ties (empty bins, duplicated features).
    #[test]
    fn selection_matches_the_reference_on_a_synthetic_histogram() {
        let mut seed = 1890u64;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 40) as f64 / (1u64 << 24) as f64
        };
        let bin_counts = [1usize, 8, 12, 9, 16, 5, 10, 10, 3, 20];
        let mut features: Vec<FeatureHistogram> = Vec::new();
        for (f, &bins) in bin_counts.iter().enumerate() {
            let mut h = FeatureHistogram::new(bins);
            for b in 0..bins {
                let empty = f == 1 && b != 3 || (f >= 2 && next() < 0.3);
                if empty {
                    continue;
                }
                let n = (next() * 20.0).floor() + 1.0;
                let s = (next() * 2.0 - 1.0) * n * 0.5;
                h.count[b] = n;
                h.sum[b] = s;
                h.sum_sq[b] = s * s / n + n * 0.01;
            }
            features.push(h);
        }
        // Features 6 and 7 are identical: exact cross-feature ties.
        features[7] = features[6].clone();
        let total = |h: &FeatureHistogram| {
            (
                h.count.iter().sum::<f64>(),
                h.sum.iter().sum::<f64>(),
                h.sum_sq.iter().sum::<f64>(),
            )
        };
        let (total_count, total_sum, total_sum_sq) = total(&features[4]);
        let set = HistogramSet {
            features,
            records: total_count as u64,
            total_sum_sq,
            total_sum,
            total_count,
        };
        let thresholds = |f: usize, b: usize| {
            (!(f + b).is_multiple_of(7) || f == 6).then_some(b as f32 * 0.5 + f as f32)
        };
        assert!(
            assert_matches_reference(&set, &thresholds, "synthetic"),
            "positive control: a gain tie must span a top_k cutoff"
        );
    }

    /// Issue #189 — the same, through the real accumulation path.
    #[test]
    fn selection_matches_the_reference_on_accumulated_histograms() {
        let mut seed = 77u64;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) / (1u64 << 24) as f32
        };
        let values: Vec<Vec<f32>> = (0..600)
            .map(|_| {
                let a = next();
                vec![
                    a,
                    (next() * 8.0).floor(),
                    (next() * 3.0).floor(),
                    a,
                    next(),
                    (next() * 20.0).floor(),
                ]
            })
            .collect();
        let residual: Vec<f32> = values
            .iter()
            .map(|v| (v[0] - 0.5) * 0.4 + (v[1] - 4.0) * 0.05 + next() * 0.1)
            .collect();
        let cache = cache_for(&values, 16);
        let src = source(&cache, &values, &residual);
        let bins: Vec<usize> = (0..6).map(|f| cache.bins(f)).collect();
        let set = HistogramSet::from_source(&src, &bins).unwrap();
        assert_matches_reference(&set, &|f, b| cache.threshold(f, b), "accumulated");
        for w in [1usize, 2, 4] {
            let threaded = HistogramSet::from_source_threads(&src, &bins, w).unwrap();
            assert!(threaded == set, "threaded set differs for {w} workers");
            assert_matches_reference(
                &threaded,
                &|f, b| cache.threshold(f, b),
                &format!("accumulated, {w} workers"),
            );
        }
    }
}
