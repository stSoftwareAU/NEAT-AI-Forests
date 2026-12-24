//! Depth-2/3 residual trees (Issue #11).
//!
//! Trees are grown on the same quantised search set and histogram machinery
//! as stumps. Child-region statistics are recomputed only for records that
//! reach the branch (a per-record membership walk over the path), either
//! level-wise (one pass per depth) or best-first (one pass per split).
//! Leaf corrections are the clamped region mean, or its shrunken form under
//! `--leaf-shrinkage` (Issue #202); the reported gain is the total SSE
//! reduction over leaves at the correction applied — a proxy, never an
//! acceptance metric.

use serde::{Deserialize, Serialize};

use crate::config::GrowthPolicy;
use crate::histogram::{
    ChunkSource, HistogramSet, SearchControls, StumpCandidate, StumpKind, leaf_estimate,
    rank_order, search_stumps,
};
use crate::patch::{Condition, Node};

/// Tree-growth controls.
#[derive(Debug, Clone, PartialEq)]
pub struct TreeSearchControls {
    /// Stump controls (min leaf, clamp, kinds…).
    pub stump: SearchControls,
    /// Maximum depth (≤ 3).
    pub max_depth: usize,
    /// Growth policy.
    pub growth: GrowthPolicy,
}

/// A grown tree with diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TreeCandidate {
    /// Root.
    pub root: Node,
    /// Predicted SSE reduction.
    pub gain: f64,
    /// Records with non-zero correction.
    pub affected_records: f64,
    /// Records in the search set.
    pub total_records: f64,
    /// Depth.
    pub depth: usize,
    /// Growth policy label.
    pub growth: String,
}

/// One path condition in set-feature space.
#[derive(Debug, Clone, PartialEq)]
struct PathStep {
    feature: usize,
    bin: usize,
    right: bool,
}

#[derive(Debug, Clone)]
struct Leaf {
    path: Vec<PathStep>,
    count: f64,
    sum: f64,
    /// Best split found for this leaf in the last pass.
    best: Option<StumpCandidate>,
    frozen: bool,
    /// This leaf's histogram, carried down the tree rather than re-accumulated
    /// (Issue #69). `None` until the pass that fills it.
    hist: Option<HistogramSet>,
}

/// A split whose second child's histogram is its parent's minus its sibling's
/// (Issue #69), recorded until the sibling has been accumulated.
struct PendingSibling {
    /// Index in the new leaf list of the child that is accumulated.
    accumulated: usize,
    /// Index of the child derived by subtraction.
    derived: usize,
    /// The parent's histogram, consumed to make the derived child's.
    parent: Option<HistogramSet>,
}

fn reaches(path: &[PathStep], bins: &[u8]) -> bool {
    path.iter()
        .all(|s| (usize::from(bins[s.feature]) > s.bin) == s.right)
}

fn leaf_correction(sum: f64, count: f64, controls: &SearchControls) -> f32 {
    leaf_estimate(sum, count, controls.leaf_prior, controls.max_correction).0 as f32
}

/// Accumulate the histograms of the named leaves in a single pass over the
/// source (Issue #69).
///
/// A leaf keeps its histogram for as long as it stays open, and a split gives
/// one child its histogram by subtraction, so `todo` normally names exactly one
/// leaf per split — the smaller of the sibling pair.
fn accumulate_leaves(
    source: &dyn ChunkSource,
    bins_per_feature: &[usize],
    leaves: &mut [Leaf],
    todo: &[usize],
) -> Result<(), String> {
    if todo.is_empty() {
        return Ok(());
    }
    let mut sets: Vec<HistogramSet> = todo
        .iter()
        .map(|_| HistogramSet::new(bins_per_feature))
        .collect();
    let mut mask = Vec::new();
    source.for_each_chunk(&mut |chunk| {
        let nf = chunk.features;
        for (slot, &i) in todo.iter().enumerate() {
            let path = &leaves[i].path;
            if path.is_empty() {
                sets[slot].accumulate(chunk, None);
                continue;
            }
            mask.clear();
            mask.extend(
                (0..chunk.records).map(|r| reaches(path, &chunk.bins[r * nf..(r + 1) * nf])),
            );
            sets[slot].accumulate(chunk, Some(&mask));
        }
        Ok(())
    })?;
    for (slot, &i) in todo.iter().enumerate() {
        leaves[i].hist = Some(std::mem::replace(&mut sets[slot], HistogramSet::new(&[])));
    }
    Ok(())
}

fn build_node(
    leaf_paths: &[(Vec<PathStep>, f32)],
    prefix: &[PathStep],
    thresholds: &dyn Fn(usize, usize) -> Option<f32>,
    feature_map: &dyn Fn(usize) -> usize,
) -> Node {
    // Leaves whose path extends `prefix`.
    let mine: Vec<&(Vec<PathStep>, f32)> = leaf_paths
        .iter()
        .filter(|(p, _)| p.starts_with(prefix))
        .collect();
    if mine.len() == 1 && mine[0].0.len() == prefix.len() {
        return Node::leaf(mine[0].1);
    }
    let step = &mine[0].0[prefix.len()];
    let mut left_prefix = prefix.to_vec();
    left_prefix.push(PathStep {
        feature: step.feature,
        bin: step.bin,
        right: false,
    });
    let mut right_prefix = prefix.to_vec();
    right_prefix.push(PathStep {
        feature: step.feature,
        bin: step.bin,
        right: true,
    });
    Node::Split {
        condition: Condition::axis(
            feature_map(step.feature),
            thresholds(step.feature, step.bin).unwrap_or(0.0),
        ),
        left: Box::new(build_node(
            leaf_paths,
            &left_prefix,
            thresholds,
            feature_map,
        )),
        right: Box::new(build_node(
            leaf_paths,
            &right_prefix,
            thresholds,
            feature_map,
        )),
    }
}

/// The `(feature, bin)` roots to grow trees from: the best-ranked stumps, one
/// per distinct feature, at most `limit` of them.
///
/// Growing two trees from the same feature would explore the same region twice
/// — a deeper tree on that feature already covers what the second stump found —
/// so distinct features are what the limit counts.
///
/// The limit is worth tuning rather than fixing. Measured across 23 production
/// runs and roughly 3,600 full-corpus scorer calls, a depth-3 tree returned
/// `3.5e-5` of score per call against `2.1e-6` for a stump: trees are the most
/// valuable thing a scorer call can be spent on, and how many of them exist to
/// spend it on is decided here.
pub fn root_features(stumps: &[StumpCandidate], limit: usize) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for s in stumps {
        if out.len() >= limit {
            break;
        }
        if !out.iter().any(|(f, _)| *f == s.feature) {
            out.push((s.feature, s.bin));
        }
    }
    out
}

/// Grow a tree. `root` optionally fixes the first split (feature, bin) in
/// set-feature space; `feature_map` converts set features to creature inputs.
///
/// Returns one candidate per depth reached (depth 1 … `max_depth`) so the
/// caller can compare shallow and deep versions under the scorer.
pub fn grow_tree(
    source: &dyn ChunkSource,
    bins_per_feature: &[usize],
    thresholds: &dyn Fn(usize, usize) -> Option<f32>,
    feature_map: &dyn Fn(usize) -> usize,
    controls: &TreeSearchControls,
    root: Option<(usize, usize)>,
) -> Result<Vec<TreeCandidate>, String> {
    grow_tree_with(
        &search_stumps,
        source,
        bins_per_feature,
        thresholds,
        feature_map,
        controls,
        root,
    )
}

/// The stump search a tree grows with: [`search_stumps`] in production, the
/// frozen pre-Issue-#189 copy in the differential tests.
type StumpSearch = dyn Fn(
    &HistogramSet,
    &dyn Fn(usize, usize) -> Option<f32>,
    &SearchControls,
    &str,
) -> Vec<StumpCandidate>;

/// [`grow_tree`] with the stump search supplied by the caller.
fn grow_tree_with(
    search: &StumpSearch,
    source: &dyn ChunkSource,
    bins_per_feature: &[usize],
    thresholds: &dyn Fn(usize, usize) -> Option<f32>,
    feature_map: &dyn Fn(usize) -> usize,
    controls: &TreeSearchControls,
    root: Option<(usize, usize)>,
) -> Result<Vec<TreeCandidate>, String> {
    let max_depth = controls.max_depth.clamp(1, 3);
    let two_leaf = SearchControls {
        kinds: vec![StumpKind::TwoLeaf],
        top_k: usize::MAX,
        max_per_feature: 0,
        ..controls.stump.clone()
    };
    let mut leaves = vec![Leaf {
        path: Vec::new(),
        count: 0.0,
        sum: 0.0,
        best: None,
        frozen: false,
        hist: None,
    }];
    let mut out = Vec::new();
    let max_splits = (1usize << max_depth) - 1;
    let mut splits = 0;
    let mut current_depth = 0;
    loop {
        // Evaluate every open leaf. Only the leaves without a histogram cost a
        // pass over the source; the rest carried theirs down (Issue #69).
        let todo: Vec<usize> = leaves
            .iter()
            .enumerate()
            .filter(|(_, l)| !l.frozen && l.hist.is_none())
            .map(|(i, _)| i)
            .collect();
        accumulate_leaves(source, bins_per_feature, &mut leaves, &todo)?;
        let total_records = leaves
            .iter()
            .filter_map(|l| l.hist.as_ref().map(|h| h.total_count))
            .sum::<f64>()
            .max(leaves.iter().map(|l| l.count).sum());
        for leaf in leaves.iter_mut() {
            if leaf.frozen {
                continue;
            }
            let Some(set) = leaf.hist.as_ref() else {
                continue;
            };
            leaf.count = set.total_count;
            leaf.sum = set.total_sum;
            let mut found = if let (true, Some((f, b))) = (leaf.path.is_empty(), root) {
                search(set, thresholds, &two_leaf, "tree")
                    .into_iter()
                    .find(|c| c.feature == f && c.bin == b)
            } else {
                search(set, thresholds, &two_leaf, "tree")
                    .into_iter()
                    .next()
            };
            if let Some(c) = &found
                && c.left_records < controls.stump.min_leaf_records
            {
                found = None;
            }
            leaf.best = found;
        }
        // Choose which leaves to expand.
        let expand: Vec<usize> = match controls.growth {
            GrowthPolicy::LevelWise => leaves
                .iter()
                .enumerate()
                .filter(|(_, l)| !l.frozen && l.best.is_some())
                .map(|(i, _)| i)
                .collect(),
            GrowthPolicy::BestFirst => {
                let mut best: Option<(usize, &StumpCandidate)> = None;
                for (i, l) in leaves.iter().enumerate() {
                    if let Some(c) = &l.best
                        && best.is_none_or(|(_, b)| rank_order(c, b) == std::cmp::Ordering::Less)
                    {
                        best = Some((i, c));
                    }
                }
                best.map(|(i, _)| vec![i]).unwrap_or_default()
            }
        };
        if expand.is_empty() {
            break;
        }
        let mut next = Vec::new();
        let mut pending: Vec<PendingSibling> = Vec::new();
        for (i, leaf) in leaves.into_iter().enumerate() {
            if expand.contains(&i) && splits < max_splits && leaf.path.len() < max_depth {
                let c = leaf.best.clone().unwrap();
                splits += 1;
                // The children partition this leaf's rows, so only one of them
                // needs accumulating: the smaller, whose sibling is then this
                // leaf's histogram minus it (Issue #69). Doing the smaller one
                // does the least work and keeps the cancellation small.
                let accumulate_right = c.right_records <= c.left_records;
                let parent_hist = leaf.hist;
                for right in [false, true] {
                    let mut path = leaf.path.clone();
                    path.push(PathStep {
                        feature: c.feature,
                        bin: c.bin,
                        right,
                    });
                    // The split reports each side's correction, not its sum;
                    // undo the prior too, or the leaf is shrunk twice.
                    let (count, correction) = if right {
                        (c.right_records, c.right_correction)
                    } else {
                        (c.left_records, c.left_correction)
                    };
                    let sum = f64::from(correction) * (count + controls.stump.leaf_prior);
                    next.push(Leaf {
                        path,
                        count,
                        sum,
                        best: None,
                        frozen: false,
                        // The derived child is filled in below, once its
                        // sibling has been accumulated.
                        hist: None,
                    });
                }
                let n = next.len();
                pending.push(PendingSibling {
                    accumulated: if accumulate_right { n - 1 } else { n - 2 },
                    derived: if accumulate_right { n - 2 } else { n - 1 },
                    parent: parent_hist,
                });
            } else {
                next.push(Leaf {
                    frozen: true,
                    ..leaf
                });
            }
        }
        leaves = next;
        // Accumulate only the smaller sibling of every split made this round;
        // the larger one gets what is left of its parent.
        let todo: Vec<usize> = pending.iter().map(|p| p.accumulated).collect();
        accumulate_leaves(source, bins_per_feature, &mut leaves, &todo)?;
        for p in pending {
            let Some(mut derived) = p.parent else {
                continue;
            };
            if let Some(done) = leaves[p.accumulated].hist.as_ref() {
                derived.subtract(done);
                leaves[p.derived].hist = Some(derived);
            }
        }
        let depth = leaves.iter().map(|l| l.path.len()).max().unwrap_or(0);
        if depth > current_depth || matches!(controls.growth, GrowthPolicy::BestFirst) {
            current_depth = depth;
            out.push(snapshot(
                &leaves,
                thresholds,
                feature_map,
                controls,
                total_records,
            ));
        }
        if depth >= max_depth || splits >= max_splits {
            break;
        }
    }
    // Best-first may snapshot the same depth repeatedly; keep the last per depth.
    let mut by_depth: Vec<TreeCandidate> = Vec::new();
    for c in out {
        if let Some(existing) = by_depth.iter_mut().find(|e| e.depth == c.depth) {
            *existing = c;
        } else {
            by_depth.push(c);
        }
    }
    Ok(by_depth)
}

fn snapshot(
    leaves: &[Leaf],
    thresholds: &dyn Fn(usize, usize) -> Option<f32>,
    feature_map: &dyn Fn(usize) -> usize,
    controls: &TreeSearchControls,
    total: f64,
) -> TreeCandidate {
    let leaf_paths: Vec<(Vec<PathStep>, f32)> = leaves
        .iter()
        .map(|l| {
            (
                l.path.clone(),
                leaf_correction(l.sum, l.count, &controls.stump),
            )
        })
        .collect();
    let root = build_node(&leaf_paths, &[], thresholds, feature_map);
    let gain: f64 = leaves
        .iter()
        .map(|l| {
            let c = f64::from(leaf_correction(l.sum, l.count, &controls.stump));
            2.0 * c * l.sum - l.count * c * c
        })
        .sum();
    let affected: f64 = leaves
        .iter()
        .filter(|l| leaf_correction(l.sum, l.count, &controls.stump) != 0.0)
        .map(|l| l.count)
        .sum();
    TreeCandidate {
        depth: root.depth(),
        root,
        gain,
        affected_records: affected,
        total_records: total,
        growth: match controls.growth {
            GrowthPolicy::LevelWise => "level-wise".into(),
            GrowthPolicy::BestFirst => "best-first".into(),
        },
    }
}

#[cfg(test)]
mod tests {
    /// Issue #63 — how many distinct features get grown into trees. Depth-3
    /// trees returned 3.5e-5 of score per full-corpus scorer call over 23
    /// production runs against 2.1e-6 for a stump, so the supply of tree roots
    /// is worth controlling rather than hard-coding.
    #[test]
    fn tree_roots_takes_the_best_distinct_features_up_to_the_limit() {
        let stump = |feature: usize, gain: f64| StumpCandidate {
            feature,
            bin: 3,
            threshold: 0.0,
            kind: StumpKind::TwoLeaf,
            left_correction: -0.1,
            right_correction: 0.1,
            gain,
            left_records: 5.0,
            right_records: 5.0,
            affected_records: 10.0,
            affected_fraction: 1.0,
            backend: "cpu".into(),
        };
        // Ranked best first, with feature 2 repeated: a second stump on a
        // feature already grown adds nothing a deeper tree on it would not.
        let stumps = vec![
            stump(2, 9.0),
            stump(2, 8.0),
            stump(5, 7.0),
            stump(1, 6.0),
            stump(7, 5.0),
        ];
        assert_eq!(root_features(&stumps, 3), vec![(2, 3), (5, 3), (1, 3)]);
        assert_eq!(root_features(&stumps, 1), vec![(2, 3)]);
        assert_eq!(
            root_features(&stumps, 99),
            vec![(2, 3), (5, 3), (1, 3), (7, 3)],
            "never more roots than there are distinct features"
        );
        assert!(root_features(&stumps, 0).is_empty());
    }

    use super::*;
    use crate::bins::{BinCache, BinMeta, quantile_edges};
    use crate::histogram::{BinnedChunk, MemorySource};

    fn and_fixture() -> (BinCache, MemorySource, Vec<Vec<f32>>, Vec<f32>) {
        // residual = 0.6 when x0 > 0 AND x1 > 0, else 0. The best stump can
        // capture at most half of the SSE; a depth-2 tree captures it all.
        // (Pure XOR is deliberately not used: greedy growth cannot find it —
        // a known limitation of CART-style search, not a Forests bug.)
        let mut values = Vec::new();
        let mut residual = Vec::new();
        let mut seed = 11u64;
        for _ in 0..2000 {
            let mut next = || {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((seed >> 40) as f32) / (1u64 << 24) as f32 * 2.0 - 1.0
            };
            let (a, b, c) = (next(), next(), next());
            values.push(vec![a, b, c]);
            residual.push(if a > 0.0 && b > 0.0 { 0.6 } else { 0.0 });
        }
        let edges: Vec<Vec<f32>> = (0..3)
            .map(|f| quantile_edges(&mut values.iter().map(|v| v[f]).collect(), 64))
            .collect();
        let cache = BinCache {
            meta: BinMeta {
                format_version: 1,
                algorithm_version: 1,
                input_count: 3,
                output_count: 1,
                record_count: 2000,
                corpus_identity: "t".into(),
                requested_bins: 64,
                effective_bins: edges.iter().map(|e| (e.len() + 1) as u16).collect(),
                non_finite_counts: vec![0; 3],
                non_finite_policy: String::new(),
                sample_records: 2000,
                sample_stride: 1,
                created_at_unix: 0,
                grid: None,
            },
            edges,
        };
        let flat: Vec<f32> = values.iter().flatten().copied().collect();
        let mut bins = Vec::new();
        cache.bin_rows(&flat, 3, &mut bins);
        let src = MemorySource {
            chunks: vec![BinnedChunk {
                records: 2000,
                features: 3,
                bins,
                residual: residual.clone(),
                weight: None,
                first_index: 0,
            }],
            label: "t".into(),
        };
        (cache, src, values, residual)
    }

    /// Issue #69 — the tree a run actually gets must not move when the
    /// histograms behind it are reused instead of re-accumulated. Pinned on a
    /// deterministic fixture at both growth policies and every depth, so the
    /// optimisation has to prove it changed only the cost.
    #[test]
    fn reusing_histograms_leaves_the_grown_trees_unchanged() {
        let (cache, src, _, _) = and_fixture();
        let bins: Vec<usize> = (0..3).map(|f| cache.bins(f)).collect();
        let stump = SearchControls {
            min_leaf_records: 20.0,
            top_k: 5,
            ..Default::default()
        };
        let mut seen = Vec::new();
        for growth in [GrowthPolicy::LevelWise, GrowthPolicy::BestFirst] {
            for max_depth in 1..=3 {
                let controls = TreeSearchControls {
                    stump: stump.clone(),
                    max_depth,
                    growth,
                };
                for root in [None, Some((0usize, 31usize))] {
                    let got = grow_tree(
                        &src,
                        &bins,
                        &|f, b| cache.threshold(f, b),
                        &|f| f,
                        &controls,
                        root,
                    )
                    .unwrap();
                    seen.push(
                        got.iter()
                            .map(|c| {
                                format!(
                                    "{}:{:.9}:{:.1}:{:?}",
                                    c.depth, c.gain, c.affected_records, c.root
                                )
                            })
                            .collect::<Vec<_>>()
                            .join(" | "),
                    );
                }
            }
        }
        let fingerprint = crate::incumbent::sha256_hex(seen.join("\n").as_bytes());
        assert_eq!(
            fingerprint,
            "b7319de43691c966d8ee2bc0f4dcae428c2f90298498bc41fb481b91cc002e7f",
            "grown trees changed:\n{}",
            seen.join("\n")
        );
    }

    /// Issue #189 — grown trees must not move when stump selection stops
    /// sorting every candidate. Digest captured from the pre-#189
    /// `search_stumps` at commit e71d4b3, on a fixture with a constant column
    /// and a duplicated column so gain ties exist.
    #[test]
    fn grown_trees_match_the_pre_issue_189_digest() {
        let (records, features) = (3000usize, 12usize);
        let mut seed = 189u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) / (1u64 << 24) as f32 * 2.0 - 1.0
        };
        let mut values: Vec<Vec<f32>> = Vec::new();
        for _ in 0..records {
            let mut row: Vec<f32> = (0..features).map(|_| next()).collect();
            row[10] = 0.5;
            row[11] = row[0];
            values.push(row);
        }
        let residual: Vec<f32> = values
            .iter()
            .map(|v| {
                let mut r = next() * 0.05;
                if v[0] > 0.0 {
                    r += 0.6;
                }
                if v[1] > 0.2 {
                    r -= 0.4;
                }
                if v[2] > -0.3 && v[3] > 0.0 {
                    r += 0.3;
                }
                r
            })
            .collect();
        let edges: Vec<Vec<f32>> = (0..features)
            .map(|f| quantile_edges(&mut values.iter().map(|v| v[f]).collect(), 32))
            .collect();
        let per_feature: Vec<usize> = edges.iter().map(|e| e.len() + 1).collect();
        let mut bins = Vec::with_capacity(records * features);
        for v in &values {
            for f in 0..features {
                bins.push(edges[f].partition_point(|&e| e <= v[f]) as u8);
            }
        }
        let src = MemorySource {
            chunks: vec![BinnedChunk {
                records,
                features,
                bins,
                residual,
                weight: None,
                first_index: 0,
            }],
            label: "digest".into(),
        };
        let plain = SearchControls {
            min_leaf_records: 20.0,
            ..Default::default()
        };
        let repeated = SearchControls {
            kinds: vec![StumpKind::TwoLeaf, StumpKind::LeftOnly, StumpKind::TwoLeaf],
            max_per_feature: 2,
            top_k: 5,
            ..plain.clone()
        };
        let mut digest_input = String::new();
        let mut deepest = 0;
        for max_depth in 1..=3 {
            for growth in [GrowthPolicy::LevelWise, GrowthPolicy::BestFirst] {
                for root in [None, Some((0usize, 15usize)), Some((11, 15))] {
                    for stump in [&plain, &repeated] {
                        let controls = TreeSearchControls {
                            stump: stump.clone(),
                            max_depth,
                            growth,
                        };
                        let got = grow_tree(
                            &src,
                            &per_feature,
                            &|f, b| edges[f].get(b).copied(),
                            &|f| f,
                            &controls,
                            root,
                        );
                        match got {
                            Ok(trees) => {
                                deepest =
                                    deepest.max(trees.iter().map(|t| t.depth).max().unwrap_or(0));
                                digest_input.push_str(&serde_json::to_string(&trees).unwrap());
                            }
                            Err(e) => digest_input.push_str(&serde_json::to_string(&e).unwrap()),
                        }
                        digest_input.push('\n');
                    }
                }
            }
        }
        assert!(deepest >= 2, "positive control: no tree reached depth 2");
        assert_eq!(
            crate::incumbent::sha256_hex(digest_input.as_bytes()),
            // Captured from the pre-#189 `search_stumps` at commit e71d4b3.
            "0b5066585122c60c97df09249eff0b81f9ca17be42198057e55aa910acf66154"
        );
    }

    /// Issue #202 — every leaf of a grown tree is its rows' residual sum over
    /// `n + K`: shrunk once, however deep the leaf and however its statistics
    /// were derived.
    #[test]
    fn tree_leaves_are_shrunk_exactly_once() {
        let (cache, src, values, residual) = and_fixture();
        let bins: Vec<usize> = (0..3).map(|f| cache.bins(f)).collect();
        let mut leaves_checked = 0;
        for growth in [GrowthPolicy::LevelWise, GrowthPolicy::BestFirst] {
            for prior in [0.0, 100.0, 1000.0] {
                let controls = TreeSearchControls {
                    stump: SearchControls {
                        min_leaf_records: 20.0,
                        leaf_prior: prior,
                        ..Default::default()
                    },
                    max_depth: 3,
                    growth,
                };
                let trees = grow_tree(
                    &src,
                    &bins,
                    &|f, b| cache.threshold(f, b),
                    &|f| f,
                    &controls,
                    None,
                )
                .unwrap();
                assert!(trees.iter().any(|t| t.depth >= 2));
                for t in &trees {
                    // Rows grouped by the correction they receive; two leaves
                    // never share one on this fixture.
                    let mut groups: std::collections::BTreeMap<u32, (f64, f64)> =
                        std::collections::BTreeMap::new();
                    for (v, r) in values.iter().zip(&residual) {
                        let g = groups.entry(t.root.evaluate(v).to_bits()).or_default();
                        g.0 += 1.0;
                        g.1 += f64::from(*r);
                    }
                    let mut gain = 0.0;
                    for (c, (n, s)) in groups {
                        let c = f64::from(f32::from_bits(c));
                        assert!((c - s / (n + prior)).abs() < 1e-6, "K={prior}: {c} n={n}");
                        gain += 2.0 * c * s - n * c * c;
                        leaves_checked += 1;
                    }
                    assert!((gain - t.gain).abs() < 1e-3, "{gain} vs {}", t.gain);
                }
            }
        }
        assert!(leaves_checked >= 24);
    }

    #[test]
    fn depth2_finds_interaction_a_stump_cannot() {
        let (cache, src, values, residual) = and_fixture();
        let bins: Vec<usize> = (0..3).map(|f| cache.bins(f)).collect();
        let stump_controls = SearchControls {
            min_leaf_records: 20.0,
            top_k: 5,
            ..Default::default()
        };
        let set = HistogramSet::from_source(&src, &bins).unwrap();
        let stumps = search_stumps(&set, &|f, b| cache.threshold(f, b), &stump_controls, "cpu");
        let sse: f64 = residual.iter().map(|r| f64::from(*r) * f64::from(*r)).sum();
        let stump_gain = stumps.first().map_or(0.0, |s| s.gain);
        assert!(stump_gain < 0.6 * sse, "stump gain {stump_gain} of {sse}");
        for growth in [GrowthPolicy::LevelWise, GrowthPolicy::BestFirst] {
            let controls = TreeSearchControls {
                stump: stump_controls.clone(),
                max_depth: 2,
                growth,
            };
            let trees = grow_tree(
                &src,
                &bins,
                &|f, b| cache.threshold(f, b),
                &|f| f,
                &controls,
                None,
            )
            .unwrap();
            let deep = trees.iter().find(|t| t.depth == 2).expect("depth-2 tree");
            assert!(
                deep.gain > 0.85 * sse,
                "{growth:?} gain {} of {sse}",
                deep.gain
            );
            assert!(deep.gain > 1.5 * stump_gain);
            // Abstract evaluator reproduces most records.
            let hits = values
                .iter()
                .zip(&residual)
                .filter(|(v, r)| (deep.root.evaluate(v) - **r).abs() < 0.15)
                .count();
            assert!(hits > 1850, "{growth:?} hits {hits}");
            assert_eq!(deep.root.features().len(), 2);
        }
    }

    #[test]
    fn depth3_obeys_leaf_and_depth_limits() {
        let (cache, src, _, _) = and_fixture();
        let bins: Vec<usize> = (0..3).map(|f| cache.bins(f)).collect();
        let controls = TreeSearchControls {
            stump: SearchControls {
                min_leaf_records: 150.0,
                ..Default::default()
            },
            max_depth: 3,
            growth: GrowthPolicy::LevelWise,
        };
        let trees = grow_tree(
            &src,
            &bins,
            &|f, b| cache.threshold(f, b),
            &|f| f,
            &controls,
            None,
        )
        .unwrap();
        for t in &trees {
            assert!(t.depth <= 3);
            assert!(t.root.split_count() <= 7);
        }
        // With a huge leaf minimum nothing can split.
        let strict = TreeSearchControls {
            stump: SearchControls {
                min_leaf_records: 5000.0,
                ..Default::default()
            },
            ..controls
        };
        assert!(
            grow_tree(
                &src,
                &bins,
                &|f, b| cache.threshold(f, b),
                &|f| f,
                &strict,
                None
            )
            .unwrap()
            .is_empty()
        );
    }

    /// A source whose every pass fails, so the error path is compared too.
    struct FailingSource;

    impl ChunkSource for FailingSource {
        fn for_each_chunk(
            &self,
            _f: &mut dyn FnMut(&BinnedChunk) -> Result<(), String>,
        ) -> Result<(), String> {
            Err("injected read failure".into())
        }
        fn features(&self) -> usize {
            8
        }
        fn records(&self) -> u64 {
            0
        }
        fn label(&self) -> String {
            "failing".into()
        }
    }

    /// Every value of a stump, floats as bit patterns.
    fn stump_bits(v: &[StumpCandidate]) -> Vec<String> {
        v.iter()
            .map(|c| {
                format!(
                    "{} {} {:08x} {:?} {:08x} {:08x} {:016x} {:016x} {:016x} {:016x} {:016x} {}",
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
                    c.backend
                )
            })
            .collect()
    }

    /// Every float in a JSON value, as the bit pattern of the `f64` it parses
    /// to, in document order. `serde_json` writes the shortest round-trip
    /// form, so this recovers each serialised float's bits exactly.
    fn json_float_bits(v: &serde_json::Value, out: &mut Vec<u64>) {
        match v {
            serde_json::Value::Number(n) => out.push(n.as_f64().unwrap().to_bits()),
            serde_json::Value::Array(a) => a.iter().for_each(|x| json_float_bits(x, out)),
            serde_json::Value::Object(o) => o.values().for_each(|x| json_float_bits(x, out)),
            _ => {}
        }
    }

    /// Serialised form plus float bit patterns: equal only when every field,
    /// every ordering and every float bit pattern is equal.
    fn exact<T: Serialize + std::fmt::Debug>(v: &T) -> (String, String, Vec<u64>) {
        let value = serde_json::to_value(v).unwrap();
        let mut floats = Vec::new();
        json_float_bits(&value, &mut floats);
        (format!("{v:?}"), value.to_string(), floats)
    }

    /// Issue #189 — live old-against-new differential for the whole pipeline
    /// a run drives: stumps, grown trees (and their errors), expanded patches,
    /// grafted candidates and their scores. Each stage runs once with the live
    /// `search_stumps` and once with the frozen pre-#189 reference on the same
    /// inputs, seed, worker count and backend, and must agree bit for bit.
    #[test]
    fn trees_patches_and_scores_match_the_reference_live() {
        use crate::candidates::{
            CandidateConfig, Discovery, expand_discoveries, generate_candidates,
        };
        use crate::graft::fixtures::identity_creature;
        use crate::histogram::reference;
        use crate::incumbent::Incumbent;

        let (records, features) = (1200usize, 8usize);
        let mut seed = 18_189u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) / (1u64 << 24) as f32 * 2.0 - 1.0
        };
        // Column 6 is constant; column 7 duplicates column 0 (exact gain ties);
        // column 5 takes five values, so it has few bins (empty child bins arise
        // as the tree partitions rows; explicit empty bins are covered by the
        // synthetic histogram test in `histogram.rs`).
        let values: Vec<Vec<f32>> = (0..records)
            .map(|_| {
                let mut row: Vec<f32> = (0..features).map(|_| next()).collect();
                row[5] = (row[5] * 2.0).round();
                row[6] = 0.25;
                row[7] = row[0];
                row
            })
            .collect();
        let residual: Vec<f32> = values
            .iter()
            .map(|v| {
                let mut r = next() * 0.05;
                if v[0] > 0.1 {
                    r += 0.5;
                }
                if v[1] > -0.2 && v[2] > 0.0 {
                    r -= 0.3;
                }
                r + v[5] * 0.1
            })
            .collect();
        let edges: Vec<Vec<f32>> = (0..features)
            .map(|f| quantile_edges(&mut values.iter().map(|v| v[f]).collect(), 24))
            .collect();
        let cache = BinCache {
            meta: BinMeta {
                format_version: 1,
                algorithm_version: 1,
                input_count: features,
                output_count: 1,
                record_count: records as u64,
                corpus_identity: "issue-189".into(),
                requested_bins: 24,
                effective_bins: edges.iter().map(|e| (e.len() + 1) as u16).collect(),
                non_finite_counts: vec![0; features],
                non_finite_policy: String::new(),
                sample_records: records as u64,
                sample_stride: 1,
                created_at_unix: 0,
                grid: None,
            },
            edges,
        };
        let flat: Vec<f32> = values.iter().flatten().copied().collect();
        let mut bins = Vec::new();
        cache.bin_rows(&flat, features, &mut bins);
        let src = MemorySource {
            chunks: vec![BinnedChunk {
                records,
                features,
                bins,
                residual: residual.clone(),
                weight: None,
                first_index: 0,
            }],
            label: "issue-189".into(),
        };
        let per_feature: Vec<usize> = (0..features).map(|f| cache.bins(f)).collect();
        let thresholds = |f: usize, b: usize| cache.threshold(f, b);

        let incumbent = Incumbent::from_creature(identity_creature(features, 1), "t").unwrap();
        let cfg = CandidateConfig {
            magnitude_scales: vec![1.0, 0.5],
            random_candidates: 0,
            max_candidates: 24,
            backend: "cpu".into(),
            search_records: records as u64,
            max_correction: 1.0,
            random_scale: 0.2,
            threshold_jitter: 1,
            notes: vec![],
            graft_constants: Default::default(),
            if_correction: crate::config::IfCorrection::Relay,
        };
        // Score: SSE of the grafted creature against target = input-0 + residual
        // (the identity incumbent outputs input-0), accumulated in f64.
        let score = |creature: &neat_core::CreatureExport| -> u64 {
            let mut net = neat_core::compile_creature(creature).unwrap();
            let mut sse = 0.0f64;
            for (v, r) in values.iter().zip(&residual) {
                let out = crate::graft::activate(&mut net, v, 1)[0];
                let e = out as f64 - (v[0] + r) as f64;
                sse += e * e;
            }
            sse.to_bits()
        };

        let repeated = vec![StumpKind::TwoLeaf, StumpKind::LeftOnly, StumpKind::TwoLeaf];
        let mut compared = (0usize, 0usize, 0usize, 0usize);
        for workers in [1usize, 2, 4] {
            let set = HistogramSet::from_source_threads(&src, &per_feature, workers).unwrap();
            for kinds in [StumpKind::ALL.to_vec(), repeated.clone()] {
                for max_per_feature in [0usize, 1, 2, usize::MAX] {
                    // `top_k` 32 is the default; 1 and 3 cut through ties.
                    for top_k in [32usize, 1, 3, usize::MAX] {
                        let stump = SearchControls {
                            min_leaf_records: 20.0,
                            kinds: kinds.clone(),
                            top_k,
                            max_per_feature,
                            ..Default::default()
                        };
                        let label = format!("workers {workers}, {stump:?}");
                        let live = search_stumps(&set, &thresholds, &stump, "cpu");
                        let old = reference::search_stumps(&set, &thresholds, &stump, "cpu");
                        assert_eq!(stump_bits(&live), stump_bits(&old), "stumps: {label}");
                        compared.0 += 1;

                        let roots = root_features(&live, 3);
                        assert_eq!(roots, root_features(&old, 3), "roots: {label}");
                        let mut live_d: Vec<Discovery> = live
                            .iter()
                            .map(|s| Discovery::from_stump(s, s.feature, "cpu"))
                            .collect();
                        let mut old_d: Vec<Discovery> = old
                            .iter()
                            .map(|s| Discovery::from_stump(s, s.feature, "cpu"))
                            .collect();
                        for growth in [GrowthPolicy::LevelWise, GrowthPolicy::BestFirst] {
                            let controls = TreeSearchControls {
                                stump: stump.clone(),
                                max_depth: 3,
                                growth,
                            };
                            let roots: Vec<Option<(usize, usize)>> = std::iter::once(None)
                                .chain(roots.iter().copied().map(Some))
                                .chain([Some((6, 0)), Some((5, 1))])
                                .collect();
                            for root in roots {
                                let grow = |search: &StumpSearch, source: &dyn ChunkSource| {
                                    grow_tree_with(
                                        search,
                                        source,
                                        &per_feature,
                                        &thresholds,
                                        &|f| f,
                                        &controls,
                                        root,
                                    )
                                };
                                let new_trees = grow(&search_stumps, &src);
                                let old_trees = grow(&reference::search_stumps, &src);
                                assert_eq!(
                                    exact(&new_trees),
                                    exact(&old_trees),
                                    "trees: {label}, {growth:?}, {root:?}"
                                );
                                assert_eq!(
                                    grow(&search_stumps, &FailingSource),
                                    grow(&reference::search_stumps, &FailingSource),
                                    "errors: {label}, {growth:?}, {root:?}"
                                );
                                compared.1 += 1;
                                for t in new_trees.unwrap().iter().filter(|t| t.depth > 1) {
                                    live_d.push(Discovery::from_tree(t, "cpu"));
                                }
                                for t in old_trees.unwrap().iter().filter(|t| t.depth > 1) {
                                    old_d.push(Discovery::from_tree(t, "cpu"));
                                }
                            }
                        }

                        let live_p =
                            expand_discoveries(&live_d, &cache, 0, &incumbent.checksum, 189, &cfg);
                        let old_p =
                            expand_discoveries(&old_d, &cache, 0, &incumbent.checksum, 189, &cfg);
                        assert_eq!(exact(&live_p), exact(&old_p), "patches: {label}");
                        compared.2 += live_p.len();

                        let (live_c, live_x) = generate_candidates(&incumbent, live_p, &cfg);
                        let (old_c, old_x) = generate_candidates(&incumbent, old_p, &cfg);
                        assert_eq!(live_x, old_x, "discarded: {label}");
                        let summary = |c: &[crate::candidates::Candidate]| -> Vec<(String, u64)> {
                            c.iter()
                                .map(|c| (c.id.clone(), score(&c.creature)))
                                .collect()
                        };
                        let live_s = summary(&live_c);
                        assert_eq!(live_s, summary(&old_c), "scores: {label}");
                        compared.3 += live_s.len();
                    }
                }
            }
        }
        // Positive controls: the matrix really reached trees, patches and scores.
        assert!(compared.0 == 96 && compared.1 > 0, "{compared:?}");
        assert!(compared.2 > 0 && compared.3 > 0, "{compared:?}");
    }
}
