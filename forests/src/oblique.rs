//! Oblique (multi-feature linear) `IF` splits (Issue #14).
//!
//! `w1·x1 + w2·x2 (+ w3·x3) > threshold`. Candidates are generated from a
//! promising axis-aligned split plus a second feature, or as random sparse
//! combinations, with coefficients normalised by each feature's robust scale.
//! Evaluation is brute force on the raw sample (project, sort, prefix scan) and
//! a few rounds of coordinate jitter refine the hyperplane. All of it is a
//! heuristic proposal; the scorer judges.

use rand::Rng;
use rand::rngs::StdRng;
use serde::{Deserialize, Serialize};

use crate::histogram::{SearchControls, leaf_estimate};
use crate::patch::{Condition, Node, Term};
use crate::strategies::RawSample;

/// An oblique split proposal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ObliqueCandidate {
    /// Root split.
    pub root: Node,
    /// Predicted SSE reduction.
    pub gain: f64,
    /// Records corrected.
    pub affected_records: f64,
    /// Records in the sample.
    pub total_records: f64,
    /// How it was generated (`axis+1`, `random-sparse`, `jitter`).
    pub origin: String,
}

/// Oblique search controls.
#[derive(Debug, Clone, PartialEq)]
pub struct ObliqueControls {
    /// Stump controls (min leaf, clamp).
    pub stump: SearchControls,
    /// Candidates to return.
    pub count: usize,
    /// Random sparse combinations to try.
    pub random_combos: usize,
    /// Coordinate-jitter rounds per hyperplane.
    pub jitter_rounds: usize,
    /// Maximum terms (2 or 3).
    pub max_terms: usize,
    /// Quantisation factor (Issue #177): every coefficient, relative to the
    /// hyperplane's largest, and the threshold are grid points of it.
    pub factor: f64,
}

/// Best threshold for the projection `p = Σ w·x` (one-sided and two-leaf kinds).
fn best_threshold(
    p: &[f32],
    residual: &[f32],
    weight: &[f32],
    controls: &SearchControls,
) -> Option<(f32, f32, f32, f64, f64)> {
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_by(|&a, &b| p[a].total_cmp(&p[b]));
    let total_n: f64 = weight.iter().map(|&w| f64::from(w)).sum();
    let total_s: f64 = residual
        .iter()
        .zip(weight)
        .map(|(&r, &w)| f64::from(r) * f64::from(w))
        .sum();
    let (mut nl, mut sl) = (0.0, 0.0);
    let mut best: Option<(f32, f32, f32, f64, f64)> = None;
    for (k, &i) in idx.iter().enumerate() {
        nl += f64::from(weight[i]);
        sl += f64::from(residual[i]) * f64::from(weight[i]);
        let t = p[i];
        if !t.is_finite() || idx.get(k + 1).is_some_and(|&j| p[j] == t) {
            continue;
        }
        let (nr, sr) = (total_n - nl, total_s - sl);
        if nl < controls.min_leaf_records || nr < controls.min_leaf_records {
            continue;
        }
        let estimate =
            |s: f64, n: f64| leaf_estimate(s, n, controls.leaf_prior, controls.max_correction);
        let ((cl, gl), (cr, gr)) = (estimate(sl, nl), estimate(sr, nr));
        for kind in &controls.kinds {
            let (l, r, g, a) = kind.combine((cl, gl, nl), (cr, gr, nr));
            if g > 0.0 && best.as_ref().is_none_or(|b| g > b.3) {
                best = Some((t, l as f32, r as f32, g, a));
            }
        }
    }
    best
}

fn project(sample: &RawSample, cols: &[usize], weights: &[f32], out: &mut Vec<f32>) {
    let k = sample.features.len();
    out.clear();
    out.extend(sample.values.chunks_exact(k).map(|row| {
        let mut s = 0.0f32;
        for (&c, &w) in cols.iter().zip(weights) {
            s += row[c] * w;
        }
        s
    }));
}

/// Evaluate the hyperplane `weights` over `cols` **as it will be grafted**
/// (Issue #177): the coefficients are quantised first
/// ([`crate::quantise::quantise_hyperplane`]), the projection is the `f32` sum
/// the `IF` kernel computes in term order, and the threshold is searched over
/// grid points only — each record's projection is moved up to the grid point
/// closing its cell, which partitions the records exactly as `p > t` does for
/// a grid point `t`. The leaves are fitted on that partition. `None` when
/// fewer than two terms survive quantisation.
fn evaluate(
    sample: &RawSample,
    cols: &[usize],
    weights: &[f32],
    controls: &ObliqueControls,
    origin: &str,
    buf: &mut Vec<f32>,
) -> Option<ObliqueCandidate> {
    let kept = crate::quantise::quantise_hyperplane(weights, controls.factor)?;
    let cols: Vec<usize> = kept.iter().map(|&(i, _)| cols[i]).collect();
    let weights: Vec<f32> = kept.iter().map(|&(_, w)| w).collect();
    project(sample, &cols, &weights, buf);
    for p in buf.iter_mut() {
        *p = crate::quantise::ceil_to_grid(*p, controls.factor);
    }
    let (t, l, r, gain, affected) =
        best_threshold(buf, &sample.residual, &sample.weight, &controls.stump)?;
    let root = Node::Split {
        condition: Condition {
            terms: cols
                .iter()
                .zip(&weights)
                .map(|(&c, &w)| Term::input(sample.features[c], w))
                .collect(),
            threshold: t,
        },
        left: Box::new(Node::leaf(l)),
        right: Box::new(Node::leaf(r)),
    };
    Some(ObliqueCandidate {
        root,
        gain,
        affected_records: affected,
        total_records: sample.residual.len() as f64,
        origin: origin.into(),
    })
}

/// Order candidates by gain (descending) and keep the best `k`; equal gains
/// keep their generation order.
#[doc(hidden)]
pub fn rank_by_gain(found: Vec<ObliqueCandidate>, k: usize) -> Vec<ObliqueCandidate> {
    #[cfg(test)]
    if crate::select::use_reference_ranking() {
        return crate::select::reference::rank_by_gain(found, k);
    }
    crate::select::top_k_stable_by(found, k, |a, b| b.gain.total_cmp(&a.gain))
}

/// Search oblique splits over `sample`. `scales[c]` is the robust scale of
/// column `c`; `seed_axis` optionally names a column whose axis split is the
/// starting point.
pub fn search_oblique(
    sample: &RawSample,
    scales: &[f32],
    controls: &ObliqueControls,
    seed_axis: Option<usize>,
    rng: &mut StdRng,
) -> Vec<ObliqueCandidate> {
    let k = sample.features.len();
    if k < 2 || sample.records() == 0 {
        return Vec::new();
    }
    let mut buf = Vec::with_capacity(sample.records());
    let mut found: Vec<ObliqueCandidate> = Vec::new();
    let norm = |c: usize, w: f32| w / scales[c].max(1e-12);
    // 1. axis split + one correlated/random second feature.
    if let Some(a) = seed_axis {
        for b in 0..k {
            if b == a {
                continue;
            }
            for sign in [1.0f32, -1.0] {
                let cols = [a, b];
                let w = [norm(a, 1.0), norm(b, 0.5 * sign)];
                if let Some(c) = evaluate(sample, &cols, &w, controls, "axis+1", &mut buf) {
                    found.push(c);
                }
            }
        }
    }
    // 2. random sparse combinations.
    let max_terms = controls.max_terms.clamp(2, 3).min(k);
    for _ in 0..controls.random_combos {
        let terms = rng.random_range(2..=max_terms);
        let mut cols: Vec<usize> = Vec::new();
        while cols.len() < terms {
            let c = rng.random_range(0..k);
            if !cols.contains(&c) {
                cols.push(c);
            }
        }
        let w: Vec<f32> = cols
            .iter()
            .map(|&c| norm(c, rng.random_range(-1.0f32..1.0)))
            .collect();
        if let Some(c) = evaluate(sample, &cols, &w, controls, "random-sparse", &mut buf) {
            found.push(c);
        }
    }
    // 3. coordinate jitter around the best so far.
    let found = rank_by_gain(found, controls.count.max(1));
    let mut refined = Vec::new();
    for cand in &found {
        let Node::Split { condition, .. } = &cand.root else {
            continue;
        };
        let cols: Vec<usize> = condition
            .terms
            .iter()
            .map(|t| {
                sample
                    .features
                    .iter()
                    .position(|&f| f == t.feature)
                    .unwrap()
            })
            .collect();
        let mut weights: Vec<f32> = condition.terms.iter().map(|t| t.weight).collect();
        let mut best = cand.clone();
        for _ in 0..controls.jitter_rounds {
            for i in 0..weights.len() {
                for delta in [0.8f32, 1.25] {
                    let mut w = weights.clone();
                    w[i] *= delta;
                    if let Some(c) = evaluate(sample, &cols, &w, controls, "jitter", &mut buf)
                        && c.gain > best.gain
                    {
                        best = c;
                        weights = w;
                    }
                }
            }
        }
        refined.push(best);
    }
    rank_by_gain(refined, controls.count)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Issue #202 — the oblique search fits its leaves with the shared
    /// estimate, before the clamp.
    #[test]
    fn oblique_leaves_use_the_shared_leaf_estimate() {
        let p = [0.0f32, 0.0, 1.0, 1.0, 1.0, 1.0];
        let residual = [-0.5f32, -0.5, 0.25, 0.25, 0.25, 0.25];
        let controls = |leaf_prior: f64| SearchControls {
            min_leaf_records: 1.0,
            kinds: vec![crate::histogram::StumpKind::TwoLeaf],
            leaf_prior,
            ..Default::default()
        };
        let weight = [1.0f32; 6];
        assert_eq!(
            best_threshold(&p, &residual, &weight, &controls(0.0)).unwrap(),
            (0.0, -0.5, 0.25, 0.75, 6.0)
        );
        // K = 2: −1/(2+2) and 1/(4+2).
        let (_, l, r, g, _) = best_threshold(&p, &residual, &weight, &controls(2.0)).unwrap();
        assert_eq!((l, r), (-0.25, (1.0f64 / 6.0) as f32));
        let expected = (0.5 - 2.0 * 0.0625) + (2.0 / 6.0 - 4.0 / 36.0);
        assert!((g - expected).abs() < 1e-12, "{g} vs {expected}");
    }
    use crate::histogram::brute_force_best_stump;
    use rand::SeedableRng;

    #[test]
    fn oblique_boundary_beats_every_single_feature_stump() {
        // residual = 0.5 if x0 + x1 > 0 else -0.5
        let mut seed = 3u64;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) / (1u64 << 24) as f32 * 2.0 - 1.0
        };
        let mut values = Vec::new();
        let mut residual = Vec::new();
        for _ in 0..1500 {
            let (a, b, c) = (next(), next(), next());
            values.push(vec![a, b, c]);
            residual.push(if a + b > 0.0 { 0.5 } else { -0.5 });
        }
        let sample = RawSample {
            features: vec![0, 1, 2],
            values: values.iter().flatten().copied().collect(),
            residual: residual.clone(),
            weight: vec![1.0; 1500],
        };
        let controls = SearchControls {
            min_leaf_records: 20.0,
            ..Default::default()
        };
        let sse: f64 = residual.iter().map(|r| f64::from(*r) * f64::from(*r)).sum();
        let best_stump = (0..3)
            .filter_map(|f| brute_force_best_stump(&values, &residual, f, &controls))
            .map(|c| c.gain)
            .fold(0.0, f64::max);
        let ob = ObliqueControls {
            stump: controls,
            count: 3,
            random_combos: 20,
            jitter_rounds: 3,
            max_terms: 2,
            factor: 0.05,
        };
        let mut rng = StdRng::seed_from_u64(1);
        let found = search_oblique(&sample, &[1.0, 1.0, 1.0], &ob, Some(0), &mut rng);
        let top = &found[0];
        assert!(
            top.gain > 1.5 * best_stump,
            "oblique {} vs stump {best_stump}",
            top.gain
        );
        assert!(top.gain > 0.7 * sse);
        let hits = values
            .iter()
            .zip(&residual)
            .filter(|(v, r)| (top.root.evaluate(v) - **r).abs() < 0.25)
            .count();
        assert!(hits > 1300, "{hits}");
        // Reproducible with the seed.
        let mut rng2 = StdRng::seed_from_u64(1);
        assert_eq!(
            found,
            search_oblique(&sample, &[1.0, 1.0, 1.0], &ob, Some(0), &mut rng2)
        );
        // Issue #177: every hyperplane is on the grid, relative to its
        // largest coefficient, and its leaves are the means of the partition
        // the grafted condition actually makes.
        for cand in &found {
            let Node::Split {
                condition,
                left,
                right,
            } = &cand.root
            else {
                panic!("an oblique candidate is a split");
            };
            assert!(crate::quantise::condition_on_grid(condition, 0.05));
            let max = condition
                .terms
                .iter()
                .map(|t| t.weight.abs())
                .fold(0.0f32, f32::max);
            assert_eq!(max, 1.0, "normalised by its largest coefficient");
            let (mut nl, mut sl, mut nr, mut sr) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for (v, r) in values.iter().zip(&residual) {
                if condition.goes_right(v) {
                    (nr, sr) = (nr + 1.0, sr + f64::from(*r));
                } else {
                    (nl, sl) = (nl + 1.0, sl + f64::from(*r));
                }
            }
            for (leaf, n, s) in [(left, nl, sl), (right, nr, sr)] {
                let Node::Leaf { correction, .. } = **leaf else {
                    panic!("leaves")
                };
                assert!(
                    correction == 0.0 || (f64::from(correction) - s / n).abs() < 1e-4,
                    "leaf {correction} vs partition mean {}",
                    s / n
                );
            }
        }
    }

    #[test]
    fn a_hyperplane_that_quantises_to_one_term_is_not_offered() {
        // The second coefficient rounds to zero on the 0.1 grid.
        let sample = RawSample {
            features: vec![0, 1],
            values: (0..200)
                .flat_map(|i| [i as f32 / 100.0 - 1.0, 0.5])
                .collect(),
            residual: (0..200).map(|i| if i < 100 { -0.2 } else { 0.2 }).collect(),
            weight: vec![1.0; 200],
        };
        let ob = ObliqueControls {
            stump: SearchControls {
                min_leaf_records: 5.0,
                ..Default::default()
            },
            count: 2,
            random_combos: 0,
            jitter_rounds: 0,
            max_terms: 2,
            factor: 0.1,
        };
        let mut buf = Vec::new();
        assert!(evaluate(&sample, &[0, 1], &[1.0, 0.04], &ob, "t", &mut buf).is_none());
        let kept = evaluate(&sample, &[0, 1], &[1.0, -0.5], &ob, "t", &mut buf).unwrap();
        let Node::Split { condition, .. } = &kept.root else {
            panic!()
        };
        assert_eq!(condition.terms.len(), 2);
        assert!(crate::quantise::on_f32_grid(condition.threshold, 0.1));
    }
}
