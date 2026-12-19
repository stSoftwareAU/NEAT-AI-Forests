//! Frozen pre-Issue-#189 `search_stumps`, kept as the differential oracle for
//! the unit tests and `stump_select_bench`. Never edit it to follow the live
//! code.

use super::{HistogramSet, SearchControls, StumpCandidate, StumpKind, rank_order};

fn clamp_correction(s: f64, n: f64, max_abs: f64) -> (f64, f64) {
    if n <= 0.0 {
        return (0.0, 0.0);
    }
    let c = (s / n).clamp(-max_abs, max_abs);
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
    let (cl, gl) = clamp_correction(sl, nl, controls.max_correction);
    let (cr, gr) = clamp_correction(sr, nr, controls.max_correction);
    let (left, right, gain, affected) = kind.combine((cl, gl, nl), (cr, gr, nr));
    let ok = kind.meets_min_records(nl, nr, controls.min_leaf_records);
    if !ok || !gain.is_finite() || gain < controls.min_gain || gain <= 0.0 {
        return None;
    }
    Some((left, right, gain, affected))
}

/// Evaluate every threshold of every feature and return the top-K stumps.
///
/// `thresholds(f, bin)` maps a bin boundary to its threshold value; features
/// with fewer than two bins are skipped.
pub fn search_stumps(
    set: &HistogramSet,
    thresholds: &dyn Fn(usize, usize) -> Option<f32>,
    controls: &SearchControls,
    backend: &str,
) -> Vec<StumpCandidate> {
    let mut out: Vec<StumpCandidate> = Vec::new();
    let total = set.total_count;
    for (f, h) in set.features.iter().enumerate() {
        let bins = h.count.len();
        if bins < 2 {
            continue;
        }
        let mut per_feature: Vec<StumpCandidate> = Vec::new();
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
                    per_feature.push(StumpCandidate {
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
                    });
                }
            }
        }
        per_feature.sort_by(rank_order);
        if controls.max_per_feature > 0 {
            per_feature.truncate(controls.max_per_feature);
        }
        out.extend(per_feature);
    }
    out.sort_by(rank_order);
    out.truncate(controls.top_k);
    out
}
