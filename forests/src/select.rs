//! Partial selection for the ranking steps (Issue #190) and the residual
//! quantiles (Issue #188).
//!
//! Several stages rank every candidate and then keep a prefix: a full sort of
//! `n` items to keep `k`. Partitioning around the `k`-th item is `O(n)` and
//! only the kept prefix then needs ordering. These helpers are the one owner
//! of that rule; each reproduces the output of the full stable sort followed
//! by `truncate(k)` that it replaced, on the terms stated per function.

use std::cmp::Ordering;

#[cfg(test)]
use crate::oblique::ObliqueCandidate;

/// Keep the best `k` items of `v` under `cmp`, in unspecified order.
///
/// The kept *set* is deterministic only when `cmp` is a total order on
/// distinct items: when it ties two distinguishable items across the cutoff,
/// which of them survives is unspecified.
pub(crate) fn keep_best_by<T>(v: &mut Vec<T>, k: usize, cmp: impl FnMut(&T, &T) -> Ordering) {
    if v.len() <= k {
        return;
    }
    if k == 0 {
        v.clear();
        return;
    }
    v.select_nth_unstable_by(k - 1, cmp);
    v.truncate(k);
}

/// Keep the best `k` items of `v` and order them: [`keep_best_by`], then an
/// unstable sort of the kept prefix.
///
/// Equals `v.sort_by(cmp); v.truncate(k)` when `cmp` never ties two
/// distinguishable items. Use [`top_k_stable_by`] when it can.
pub(crate) fn top_k_by<T>(v: &mut Vec<T>, k: usize, mut cmp: impl FnMut(&T, &T) -> Ordering) {
    keep_best_by(v, k, &mut cmp);
    v.sort_unstable_by(cmp);
}

/// Exactly `v.sort_by(cmp); v.truncate(k)` for any comparator: ties keep their
/// input order, including across the cutoff.
pub(crate) fn top_k_stable_by<T>(
    mut v: Vec<T>,
    k: usize,
    mut cmp: impl FnMut(&T, &T) -> Ordering,
) -> Vec<T> {
    if v.len() <= k {
        v.sort_by(cmp);
        return v;
    }
    let mut indexed: Vec<(usize, T)> = v.into_iter().enumerate().collect();
    top_k_by(&mut indexed, k, |a, b| cmp(&a.1, &b.1).then(a.0.cmp(&b.0)));
    indexed.into_iter().map(|(_, t)| t).collect()
}

/// Put the items a full `v.sort_by(cmp)` puts at `v[..prefix]` there in
/// order, and the item it puts at each rank in `ranks` at that index
/// (Issue #188).
///
/// `ranks` must be ascending and below `v.len()`; a rank may repeat or fall
/// inside the prefix. The ranks past the prefix are selected largest first,
/// each inside the part of `v` the previous one left in front of it, so every
/// pass covers a disjoint, shrinking range ending at the previous rank, and
/// the prefix is cut from what is left in front of the smallest. Only
/// `v[..prefix]` and the ranked indices are placed afterwards; the rest is in
/// unspecified order. Under a comparator that never ties two distinguishable
/// items, every placed index then holds exactly what the full sort puts
/// there.
pub(crate) fn order_prefix_and_ranks_by<T>(
    v: &mut [T],
    prefix: usize,
    ranks: &[usize],
    mut cmp: impl FnMut(&T, &T) -> Ordering,
) {
    debug_assert!(ranks.is_sorted(), "ranks must ascend: {ranks:?}");
    let prefix = prefix.min(v.len());
    let mut hi = v.len();
    for &r in ranks.iter().rev() {
        debug_assert!(r < v.len(), "rank {r} of {}", v.len());
        if r < prefix || r >= hi {
            // Placed by the prefix sort below, or a repeat of the rank just
            // placed.
            continue;
        }
        v[..hi].select_nth_unstable_by(r, &mut cmp);
        hi = r;
    }
    if prefix == 0 {
        return;
    }
    if prefix < hi {
        v[..hi].select_nth_unstable_by(prefix - 1, &mut cmp);
    }
    v[..prefix].sort_unstable_by(cmp);
}

/// The frozen pre-#190 ranking code: the differential oracle.
#[cfg(test)]
#[path = "../examples/support/ranking_reference.rs"]
pub(crate) mod reference;

// Opt in only on the downstream differential test's calling thread. The
// reference selection is unavailable in non-test builds, and other tests
// running concurrently always exercise the live ranking.
#[cfg(test)]
std::thread_local! {
    static REFERENCE_RANKING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn use_reference_ranking() -> bool {
    REFERENCE_RANKING.get()
}

#[cfg(test)]
mod tests {
    use std::fmt::Debug;
    use std::path::Path;

    use neat_core::CreatureExport;
    use neat_core::training_data::TrainingDataConfig;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use crate::bins::{BinBuildOptions, BinCache, build_bin_cache};
    use crate::config::{FeatureSelection, ForestsConfig};
    use crate::corpus::{CorpusInfo, corpus_info, write_bin_file};
    use crate::graft::fixtures::{identity_creature, small_mlp};
    use crate::graft::graft_patch;
    use crate::histogram::{HistogramSet, SearchControls, search_stumps};
    use crate::incumbent::{Incumbent, sha256_hex};
    use crate::linear::{condition_pool, search_linear_stumps};
    use crate::oblique::{ObliqueControls, search_oblique};
    use crate::patch::{Node, Patch, Provenance};
    use crate::refine::{ForestView, RefineControls, search_refinements};
    use crate::residuals::{ResidualCache, compute_residuals};
    use crate::strategies::{RawSample, SearchSet, build_search_set};

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32) / (1u64 << 23) as f32 - 1.0
    }

    struct World {
        tmp: tempfile::TempDir,
        corpus: CorpusInfo,
        bins: BinCache,
    }

    impl World {
        fn new(recs: &[(Vec<f32>, Vec<f32>)], inputs: usize, outputs: usize, bins: usize) -> Self {
            let tmp = tempfile::tempdir().unwrap();
            write_bin_file(&tmp.path().join("0.bin"), recs).unwrap();
            let tcfg = TrainingDataConfig::new(inputs, outputs);
            let corpus = corpus_info(tmp.path(), &tcfg).unwrap();
            let cache = build_bin_cache(
                tmp.path(),
                &tcfg,
                &corpus,
                &BinBuildOptions {
                    bins,
                    ..Default::default()
                },
            )
            .unwrap();
            Self {
                tmp,
                corpus,
                bins: cache,
            }
        }

        fn residuals(&self, creature: &CreatureExport) -> ResidualCache {
            let inc = Incumbent::from_creature(creature.clone(), "t").unwrap();
            compute_residuals(&inc, self.tmp.path(), &self.corpus, 512, 1).unwrap()
        }

        fn mse(&self, creature: &CreatureExport) -> f64 {
            self.residuals(creature).meta.local_mse
        }
    }

    /// Accumulates a labelled, bit-exact transcript of a pipeline's output.
    #[derive(Default)]
    struct Transcript(String);

    impl Transcript {
        fn debug(&mut self, label: &str, value: &impl Debug) {
            self.0.push_str(&format!("{label}={value:?}\n"));
        }
        fn f64s(&mut self, label: &str, values: &[f64]) {
            let bits: Vec<u64> = values.iter().map(|v| v.to_bits()).collect();
            self.0.push_str(&format!("{label}.bits={bits:?}\n"));
        }
        fn f32s(&mut self, label: &str, values: &[f32]) {
            let bits: Vec<u32> = values.iter().map(|v| v.to_bits()).collect();
            self.0.push_str(&format!("{label}.bits={bits:?}\n"));
        }
        fn digest(&self) -> String {
            sha256_hex(self.0.as_bytes())
        }
    }

    fn set_transcript(t: &mut Transcript, label: &str, set: &SearchSet) {
        t.debug(&format!("{label}.feature_map"), &set.feature_map);
        t.debug(&format!("{label}.notes"), &set.notes);
        for (i, chunk) in set.source.chunks.iter().enumerate() {
            t.debug(&format!("{label}.chunk{i}.bins"), &chunk.bins);
            t.f32s(&format!("{label}.chunk{i}.residual"), &chunk.residual);
        }
    }

    /// Error-ranked and random feature selection over eight features: two are
    /// constant (an explained score of exactly zero, so ties straddle the
    /// cutoff) and one duplicates another.
    fn strategies_digest() -> (String, usize) {
        let mut seed = 190u64;
        let recs: Vec<(Vec<f32>, Vec<f32>)> = (0..600)
            .map(|_| {
                let mut x: Vec<f32> = (0..8).map(|_| lcg(&mut seed)).collect();
                x[5] = x[0];
                x[6] = 0.25;
                x[7] = -0.5;
                let y = x[0] + if x[1] > 0.2 { 0.5 } else { 0.0 } + 0.1 * x[2];
                (x, vec![y])
            })
            .collect();
        let world = World::new(&recs, 8, 1, 16);
        let res = world.residuals(&identity_creature(8, 1));
        let mut t = Transcript::default();
        let mut kept_lengths = Vec::new();
        for fraction in [0.1, 0.3, 0.5, 0.75, 0.8, 1.0] {
            let cfg = ForestsConfig {
                search_records: 0,
                feature_selection: FeatureSelection::ErrorRanked,
                feature_fraction: fraction,
                ..Default::default()
            };
            let set = build_search_set(&cfg, &world.bins, &res, world.tmp.path(), 0, 1).unwrap();
            kept_lengths.push(set.feature_map.len());
            set_transcript(&mut t, &format!("ranked{fraction}"), &set);
        }
        for seed in [7u64, 8] {
            let cfg = ForestsConfig {
                search_records: 0,
                feature_selection: FeatureSelection::Random,
                feature_fraction: 0.5,
                ..Default::default()
            };
            let set = build_search_set(&cfg, &world.bins, &res, world.tmp.path(), 0, seed).unwrap();
            set_transcript(&mut t, &format!("random{seed}"), &set);
        }
        // A cap below the feature count binds, and keeping all does not.
        let bound = kept_lengths.iter().filter(|&&k| k < 8).count();
        assert!(
            bound >= 4 && kept_lengths.last() == Some(&8),
            "{kept_lengths:?}"
        );
        (t.digest(), kept_lengths[1])
    }

    /// A target of `sign(x1) · x2` plus noise, so linear stumps exist.
    fn linear_digest() -> String {
        let mut seed = 5u64;
        let recs: Vec<(Vec<f32>, Vec<f32>)> = (0..4000)
            .map(|_| {
                let x: Vec<f32> = (0..5).map(|_| lcg(&mut seed)).collect();
                let flip = if x[1] > 0.0 { x[2] } else { -x[2] };
                let y = x[0] + 0.5 * flip + 0.05 * lcg(&mut seed);
                (x, vec![y])
            })
            .collect();
        let world = World::new(&recs, 5, 1, 32);
        let cfg = ForestsConfig {
            search_records: 0,
            min_leaf_records: 50.0,
            ..Default::default()
        };
        let base = identity_creature(5, 1);
        let res = world.residuals(&base);
        let set = build_search_set(&cfg, &world.bins, &res, world.tmp.path(), 0, 1).unwrap();
        let controls = cfg.search_controls();
        let hist =
            HistogramSet::from_source(&set.source, &set.bins_per_feature(&world.bins)).unwrap();
        let stumps = search_stumps(&hist, &set.threshold(&world.bins), &controls, "cpu");
        let mut rng = StdRng::seed_from_u64(3);
        let pool = condition_pool(&stumps, &[], &set, &world.bins, 24, &mut rng);
        let mut t = Transcript::default();
        let all =
            search_linear_stumps(&set, &world.bins, &pool, &controls, 5, 1, usize::MAX).unwrap();
        assert!(all.len() > 3, "positive control: {} stumps", all.len());
        for keep in [0usize, 1, 3, usize::MAX] {
            let found =
                search_linear_stumps(&set, &world.bins, &pool, &controls, 5, 1, keep).unwrap();
            assert_eq!(found.len(), keep.min(all.len()));
            t.debug(&format!("keep{keep}.stumps"), &found);
            for (i, s) in found.iter().enumerate() {
                t.f64s(
                    &format!("keep{keep}.stump{i}"),
                    &[
                        s.gain,
                        s.constant_gain,
                        s.left.0,
                        s.left.1,
                        s.right.0,
                        s.right.1,
                        s.records.0,
                        s.records.1,
                    ],
                );
            }
            if let Some(best) = found.first() {
                let d = &best.discoveries(&set, &world.bins, true)[0];
                let patch = Patch::new(0, d.root.clone(), Provenance::default());
                let grafted = graft_patch(&base, &patch).unwrap().creature;
                t.f64s(&format!("keep{keep}.grafted_mse"), &[world.mse(&grafted)]);
            }
        }
        t.digest()
    }

    fn oblique_digest() -> String {
        let mut seed = 14u64;
        let mut values = Vec::new();
        let mut residual = Vec::new();
        for _ in 0..1200 {
            let x: Vec<f32> = (0..4).map(|_| lcg(&mut seed)).collect();
            residual.push(if x[0] + x[1] > 0.0 { 0.5 } else { -0.5 } + 0.05 * x[2]);
            values.extend(x);
        }
        let sample = RawSample {
            features: vec![0, 1, 2, 3],
            values,
            residual,
            weight: vec![1.0; 1200],
        };
        let mut t = Transcript::default();
        let mut lengths = Vec::new();
        for seed in [1u64, 2] {
            for count in [0usize, 1, 3, 1000] {
                let controls = ObliqueControls {
                    stump: SearchControls {
                        min_leaf_records: 20.0,
                        ..Default::default()
                    },
                    count,
                    random_combos: 12,
                    jitter_rounds: 2,
                    max_terms: 3,
                    factor: 0.05,
                };
                let mut rng = StdRng::seed_from_u64(seed);
                let found = search_oblique(&sample, &[1.0; 4], &controls, Some(0), &mut rng);
                lengths.push((count, found.len()));
                for (i, c) in found.iter().enumerate() {
                    t.debug(&format!("s{seed}.c{count}.{i}.root"), &c.root);
                    t.debug(&format!("s{seed}.c{count}.{i}.origin"), &c.origin);
                    t.f64s(
                        &format!("s{seed}.c{count}.{i}"),
                        &[c.gain, c.affected_records, c.total_records],
                    );
                }
            }
        }
        for (count, len) in &lengths {
            match count {
                0 => assert_eq!(*len, 0),
                1 => assert_eq!(*len, 1),
                3 => assert_eq!(*len, 3),
                _ => assert!(*len > 3, "positive control: {len} candidates"),
            }
        }
        t.digest()
    }

    fn depth2() -> Node {
        Node::Split {
            condition: crate::patch::Condition::axis(0, 0.5),
            left: Box::new(Node::stump(1, 0.25, -0.1, 0.2)),
            right: Box::new(Node::stump(2, 0.75, 0.3, -0.4)),
        }
    }

    fn refine_digest() -> String {
        let mut seed = 140u64;
        let recs: Vec<(Vec<f32>, Vec<f32>)> = (0..4000)
            .map(|_| {
                let x: Vec<f32> = (0..4).map(|_| (lcg(&mut seed) + 1.0) / 2.0).collect();
                let y = if x[3] > 0.5 { 0.6 } else { -0.4 } + if x[1] > 0.3 { 0.2 } else { 0.0 };
                (x, vec![y])
            })
            .collect();
        let world = World::new(&recs, 4, 1, 16);
        let cfg = ForestsConfig {
            search_records: 0,
            min_leaf_records: 20.0,
            ..Default::default()
        };
        let planted = graft_patch(
            &identity_creature(4, 1),
            &Patch::new(0, depth2(), Provenance::default()),
        )
        .unwrap()
        .creature;
        let res = world.residuals(&planted);
        let set = build_search_set(&cfg, &world.bins, &res, world.tmp.path(), 0, 1).unwrap();
        let view = ForestView::read(&planted, 0).unwrap();
        let mut t = Transcript::default();
        for leaves in [0usize, 1, 2, 1000] {
            let out = search_refinements(
                &view,
                &set,
                None,
                &world.bins,
                world.tmp.path(),
                1,
                512,
                &RefineControls {
                    leaves,
                    max_total_depth: 6,
                    max_depth: 3,
                    stump: cfg.search_controls(),
                    growth: cfg.growth,
                    threads: 1,
                },
            )
            .unwrap();
            assert_eq!(out.searched, leaves.min(4), "positive control");
            if leaves > 0 {
                assert!(!out.discoveries.is_empty());
            }
            t.debug(
                &format!("leaves{leaves}.counts"),
                &(out.trees, out.leaves, out.searched),
            );
            for (i, d) in out.discoveries.iter().enumerate() {
                // `leaf_prior` is newer than the digest (Issue #202): the
                // control's zero is asserted, then left out of the text.
                assert_eq!(d.leaf_prior, 0.0);
                let text = format!("{d:?}").replace(" leaf_prior: 0.0,", "");
                t.0.push_str(&format!("leaves{leaves}.d{i}={text}\n"));
                t.f64s(&format!("leaves{leaves}.d{i}"), &[d.gain]);
            }
        }
        t.digest()
    }

    fn hidden_digest() -> String {
        let mut seed = 139u64;
        let recs: Vec<(Vec<f32>, Vec<f32>)> = (0..1500)
            .map(|_| {
                let x: Vec<f32> = (0..3).map(|_| (lcg(&mut seed) + 1.0) / 2.0).collect();
                let y = x[0] + if x[1] + x[2] > 1.0 { 0.5 } else { 0.0 };
                (x, vec![y])
            })
            .collect();
        let world = World::new(&recs, 3, 1, 32);
        let cfg = ForestsConfig {
            search_records: 0,
            min_leaf_records: 20.0,
            ..Default::default()
        };
        let creature = small_mlp(3);
        let res = world.residuals(&creature);
        let mut t = Transcript::default();
        for max in [0usize, 1, 2, 1000] {
            let mut set =
                build_search_set(&cfg, &world.bins, &res, world.tmp.path(), 0, 1).unwrap();
            let mut extended = world.bins.clone();
            let columns = crate::hidden::append_hidden_columns(
                &mut set,
                &mut extended,
                &creature,
                0,
                world.tmp.path(),
                512,
                max,
                32,
            )
            .unwrap();
            assert_eq!(columns.uuids.len(), max.min(3), "positive control");
            t.debug(&format!("max{max}.columns"), &columns);
            set_transcript(&mut t, &format!("max{max}"), &set);
            for (i, e) in extended.edges.iter().enumerate() {
                t.f32s(&format!("max{max}.edges{i}"), e);
            }
        }
        t.digest()
    }

    /// Issue #190 — the five ranking pipelines must not move when ranking
    /// switches to partial selection. Digests captured from the unchanged
    /// pre-#190 code (full stable sort, then truncate), before any production
    /// edit.
    #[test]
    fn ranked_outputs_match_the_pre_issue_190_digest() {
        let (strategies, _) = strategies_digest();
        let got = [
            ("strategies", strategies),
            ("linear", linear_digest()),
            ("oblique", oblique_digest()),
            ("refine", refine_digest()),
            ("hidden", hidden_digest()),
        ];
        let want = [
            (
                "strategies",
                "56d2249e779186f7e6cc1be89e8c4346d97f248729d94b6a366fe935be586eca",
            ),
            (
                "linear",
                "8b485656f5521bc9429d0f7d771e8e2c7be2d083059aa943f949deb3b3180864",
            ),
            (
                "oblique",
                "0d73bce2b9e28f248daaba733ed2cb2d5dd64e2eb75d4a4daedf9c323ac11fc4",
            ),
            (
                "refine",
                "21daeb92f9a85e774208beb5737df28a50c825b9c0402684295761f2e856eb52",
            ),
            (
                "hidden",
                "fb8e908a494b2508223de4195ba66e8fefaa99b03b7c487316cadb4780337b49",
            ),
        ];
        for ((name, digest), (want_name, want_digest)) in got.iter().zip(want) {
            assert_eq!(*name, want_name);
            assert_eq!(digest, want_digest, "{name}");
        }
    }

    /// Graft the best stump of `set` (on `bins`) onto `base`; its discovery is
    /// recorded in the transcript with the grafted MSE. `None` without stumps.
    #[allow(clippy::too_many_arguments)]
    fn best_stump_graft(
        t: &mut Transcript,
        label: &str,
        world: &World,
        set: &SearchSet,
        bins: &BinCache,
        controls: &SearchControls,
        base: &CreatureExport,
        columns: Option<&crate::hidden::HiddenColumns>,
    ) -> Option<f64> {
        let hist = HistogramSet::from_source(&set.source, &set.bins_per_feature(bins)).unwrap();
        let stumps = search_stumps(&hist, &set.threshold(bins), controls, "cpu");
        let Some(best) = stumps.first() else {
            t.debug(&format!("{label}.stump"), &"none");
            return None;
        };
        let d =
            crate::candidates::Discovery::from_stump(best, set.feature_map[best.feature], "cpu");
        let mut patch = Patch::new(0, d.root.clone(), Provenance::default());
        if let Some(columns) = columns {
            columns.resolve(&mut patch);
        }
        t.debug(&format!("{label}.root"), &patch.root);
        t.f64s(&format!("{label}.gain"), &[best.gain]);
        let grafted = graft_patch(base, &patch).unwrap().creature;
        let mse = world.mse(&grafted);
        t.f64s(&format!("{label}.mse"), &[mse]);
        Some(mse)
    }

    /// Error-ranked feature selection: the best stump on each kept set,
    /// grafted and scored, and the set built from a missing corpus.
    fn features_downstream_transcript(missing: &Path) -> String {
        let mut seed = 190u64;
        let recs: Vec<(Vec<f32>, Vec<f32>)> = (0..600)
            .map(|_| {
                let mut x: Vec<f32> = (0..8).map(|_| lcg(&mut seed)).collect();
                x[5] = x[0];
                x[6] = 0.25;
                x[7] = -0.5;
                let y = x[0] + if x[1] > 0.2 { 0.5 } else { 0.0 } + 0.1 * x[2];
                (x, vec![y])
            })
            .collect();
        let world = World::new(&recs, 8, 1, 16);
        let base = identity_creature(8, 1);
        let res = world.residuals(&base);
        let mut t = Transcript::default();
        let mut grafts = 0;
        for fraction in [0.1, 0.3, 0.5, 0.75, 0.8, 1.0] {
            let cfg = ForestsConfig {
                search_records: 0,
                feature_selection: FeatureSelection::ErrorRanked,
                feature_fraction: fraction,
                ..Default::default()
            };
            let set = build_search_set(&cfg, &world.bins, &res, world.tmp.path(), 0, 1).unwrap();
            let label = format!("ranked{fraction}");
            set_transcript(&mut t, &label, &set);
            if let Some(mse) = best_stump_graft(
                &mut t,
                &label,
                &world,
                &set,
                &world.bins,
                &cfg.search_controls(),
                &base,
                None,
            ) {
                assert!(mse.is_finite());
                grafts += 1;
            }
            // A missing directory lists as empty, so this builds an empty set
            // (every score ties at zero) rather than failing.
            let empty = build_search_set(&cfg, &world.bins, &res, missing, 0, 1);
            t.debug(&format!("{label}.missing"), &empty.as_ref().err());
            let empty = empty.expect("a missing corpus directory lists as empty");
            set_transcript(&mut t, &format!("{label}.missing"), &empty);
        }
        assert!(grafts >= 4, "positive control: {grafts} grafts");
        t.0
    }

    /// Hidden columns: the best stump on the extended set, grafted and scored,
    /// and the failure on a missing corpus.
    fn hidden_downstream_transcript(missing: &Path) -> String {
        let mut seed = 139u64;
        let recs: Vec<(Vec<f32>, Vec<f32>)> = (0..1500)
            .map(|_| {
                let x: Vec<f32> = (0..3).map(|_| (lcg(&mut seed) + 1.0) / 2.0).collect();
                let y = x[0] + if x[1] + x[2] > 1.0 { 0.5 } else { 0.0 };
                (x, vec![y])
            })
            .collect();
        let world = World::new(&recs, 3, 1, 32);
        let cfg = ForestsConfig {
            search_records: 0,
            min_leaf_records: 20.0,
            ..Default::default()
        };
        let creature = small_mlp(3);
        let res = world.residuals(&creature);
        let mut t = Transcript::default();
        let mut grafts = 0;
        for max in [0usize, 1, 2, 1000] {
            let mut set =
                build_search_set(&cfg, &world.bins, &res, world.tmp.path(), 0, 1).unwrap();
            let mut extended = world.bins.clone();
            let columns = crate::hidden::append_hidden_columns(
                &mut set,
                &mut extended,
                &creature,
                0,
                world.tmp.path(),
                512,
                max,
                32,
            )
            .unwrap();
            let label = format!("max{max}");
            t.debug(&format!("{label}.columns"), &columns);
            set_transcript(&mut t, &label, &set);
            if let Some(mse) = best_stump_graft(
                &mut t,
                &label,
                &world,
                &set,
                &extended,
                &cfg.search_controls(),
                &creature,
                Some(&columns),
            ) {
                assert!(mse.is_finite());
                grafts += 1;
            }
            let mut set2 =
                build_search_set(&cfg, &world.bins, &res, world.tmp.path(), 0, 1).unwrap();
            let mut extended2 = world.bins.clone();
            let failed = crate::hidden::append_hidden_columns(
                &mut set2,
                &mut extended2,
                &creature,
                0,
                missing,
                512,
                max,
                32,
            );
            // `max == 0` returns before reading the corpus.
            assert_eq!(failed.is_err(), max > 0, "positive control");
            t.debug(&format!("{label}.missing"), &failed);
        }
        assert!(grafts >= 3, "positive control: {grafts} grafts");
        t.0
    }

    /// Oblique candidates grafted onto the identity creature, on rows whose
    /// target puts identity's residual at the sample's. `search_oblique`
    /// returns no `Result`, so there is no error path.
    fn oblique_downstream_transcript() -> String {
        let mut seed = 14u64;
        let (mut values, mut residual) = (Vec::new(), Vec::new());
        let mut recs: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
        for _ in 0..1200 {
            let x: Vec<f32> = (0..4).map(|_| lcg(&mut seed)).collect();
            let r = if x[0] + x[1] > 0.0 { 0.5 } else { -0.5 } + 0.05 * x[2];
            // Identity outputs `input-0`, so its residual is `target - x0`.
            recs.push((x.clone(), vec![x[0] + r]));
            residual.push(r);
            values.extend(x);
        }
        let sample = RawSample {
            features: vec![0, 1, 2, 3],
            values,
            residual,
            weight: vec![1.0; 1200],
        };
        let world = World::new(&recs, 4, 1, 16);
        let base = identity_creature(4, 1);
        let mut t = Transcript::default();
        let mut grafts = 0;
        for seed in [1u64, 2] {
            for count in [0usize, 1, 3, 1000] {
                let controls = ObliqueControls {
                    stump: SearchControls {
                        min_leaf_records: 20.0,
                        ..Default::default()
                    },
                    count,
                    random_combos: 12,
                    jitter_rounds: 2,
                    max_terms: 3,
                    factor: 0.05,
                };
                let mut rng = StdRng::seed_from_u64(seed);
                let found = search_oblique(&sample, &[1.0; 4], &controls, Some(0), &mut rng);
                t.debug(&format!("s{seed}.c{count}.candidates"), &found);
                let mut mses = Vec::new();
                for c in &found {
                    let patch = Patch::new(0, c.root.clone(), Provenance::default());
                    let grafted = graft_patch(&base, &patch).unwrap().creature;
                    mses.push(world.mse(&grafted));
                    grafts += 1;
                }
                assert!(mses.iter().all(|m| m.is_finite()));
                t.f64s(&format!("s{seed}.c{count}.mse"), &mses);
            }
        }
        assert!(grafts > 10, "positive control: {grafts} grafts");
        t.0
    }

    /// Refinements grafted under their leaves and scored, and the failure on a
    /// missing corpus.
    fn refine_downstream_transcript(missing_training_dir: &Path) -> String {
        let mut seed = 140u64;
        let recs: Vec<(Vec<f32>, Vec<f32>)> = (0..4000)
            .map(|_| {
                let x: Vec<f32> = (0..4).map(|_| (lcg(&mut seed) + 1.0) / 2.0).collect();
                let y = if x[3] > 0.5 { 0.6 } else { -0.4 } + if x[1] > 0.3 { 0.2 } else { 0.0 };
                (x, vec![y])
            })
            .collect();
        let world = World::new(&recs, 4, 1, 16);
        let cfg = ForestsConfig {
            search_records: 0,
            min_leaf_records: 20.0,
            ..Default::default()
        };
        let planted = graft_patch(
            &identity_creature(4, 1),
            &Patch::new(0, depth2(), Provenance::default()),
        )
        .unwrap()
        .creature;
        let res = world.residuals(&planted);
        let set = build_search_set(&cfg, &world.bins, &res, world.tmp.path(), 0, 1).unwrap();
        let view = ForestView::read(&planted, 0).unwrap();
        let mut t = Transcript::default();
        let mut grafts = 0;
        for leaves in [0usize, 1, 2, 1000] {
            let controls = RefineControls {
                leaves,
                max_total_depth: 6,
                max_depth: 3,
                stump: cfg.search_controls(),
                growth: cfg.growth,
                threads: 1,
            };
            let out = search_refinements(
                &view,
                &set,
                None,
                &world.bins,
                world.tmp.path(),
                1,
                512,
                &controls,
            )
            .unwrap();
            t.debug(&format!("leaves{leaves}.outcome"), &out);
            let mut mses = Vec::new();
            for d in &out.discoveries {
                let parent = d.parent.clone().expect("a refinement has a parent leaf");
                let patch = Patch::refinement(0, parent, d.root.clone(), Provenance::default());
                let grafted = graft_patch(&planted, &patch).unwrap().creature;
                mses.push(world.mse(&grafted));
                grafts += 1;
            }
            assert!(mses.iter().all(|m| m.is_finite()));
            t.f64s(&format!("leaves{leaves}.mse"), &mses);
            let failed = search_refinements(
                &view,
                &set,
                None,
                &world.bins,
                missing_training_dir,
                1,
                512,
                &controls,
            );
            assert_eq!(failed.is_err(), leaves > 0, "positive control");
            t.debug(&format!("leaves{leaves}.missing"), &failed);
        }
        assert!(grafts >= 3, "positive control: {grafts} grafts");
        t.0
    }

    /// Issue #190 — compare the complete downstream transcripts with the
    /// frozen pre-change rankings, on the same host. A hash captured on
    /// another architecture is not an oracle for grafted floating-point
    /// scores. Compare the actual score bits, patches and error strings.
    #[test]
    fn downstream_scores_and_errors_match_the_pre_issue_190_reference() {
        // Use one guaranteed absent path for both runs, including any error
        // text that might mention the path.
        let temp = tempfile::tempdir().unwrap();
        let missing = temp.path().join("missing");
        let transcripts = || {
            [
                ("features", features_downstream_transcript(&missing)),
                ("hidden", hidden_downstream_transcript(&missing)),
                ("oblique", oblique_downstream_transcript()),
                ("refine", refine_downstream_transcript(&missing)),
            ]
        };
        let got = transcripts();
        // Restore the thread-local mode even if a reference assertion panics.
        struct ResetReference;
        impl Drop for ResetReference {
            fn drop(&mut self) {
                super::REFERENCE_RANKING.set(false);
            }
        }
        let want = {
            assert!(!super::REFERENCE_RANKING.replace(true));
            let _reset = ResetReference;
            transcripts()
        };
        for ((name, live), (want_name, reference)) in got.iter().zip(want) {
            assert_eq!(*name, want_name);
            assert_eq!(live, &reference, "{name}");
        }
    }
}

#[cfg(test)]
mod differential {
    use super::*;
    use crate::patch::Node;

    /// Deterministic generator for the differential cases.
    struct Gen(u64);

    impl Gen {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 24
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
        /// A score: `0` distinct, `1` two values, `2` three values including
        /// both zeros, so ties are heavy and `-0.0` meets `0.0`.
        fn score(&mut self, kind: usize) -> f64 {
            match kind {
                0 => (self.next() % 1_000_003) as f64 / 7.0 - 50_000.0,
                1 => [0.5, 1.5][self.below(2)],
                _ => [-0.0, 0.0, 2.0][self.below(3)],
            }
        }
    }

    const SIZES: [usize; 11] = [0, 1, 2, 3, 5, 8, 17, 64, 129, 257, 400];
    const SEEDS: [u64; 4] = [1, 2, 3, 4];

    fn limits(len: usize) -> Vec<usize> {
        let mut l = vec![0, 1, len.saturating_sub(1), len, len + 1, usize::MAX];
        l.dedup();
        l
    }

    /// Run `case(gen, len, kind, limit)` over every size, seed, score kind and
    /// limit.
    fn each_case(mut case: impl FnMut(&mut Gen, usize, usize, usize)) {
        for &seed in &SEEDS {
            for &len in &SIZES {
                for kind in 0..3 {
                    for limit in limits(len) {
                        // The same input for every limit of one (seed, size, kind).
                        let mut g = Gen(seed * 1_000 + len as u64 * 10 + kind as u64);
                        case(&mut g, len, kind, limit);
                    }
                }
            }
        }
    }

    #[test]
    fn error_ranked_selection_matches_the_reference() {
        let mut spanning = 0;
        let mut compared = 0;
        each_case(|g, len, kind, keep| {
            let mut scored: Vec<(f64, usize)> = (0..len).map(|f| (g.score(kind), f)).collect();
            // Callers pass ascending indices; the order must not matter.
            for round in 0..2 {
                if round == 1 {
                    for i in (1..scored.len()).rev() {
                        let j = g.below(i + 1);
                        scored.swap(i, j);
                    }
                }
                if keep > len {
                    // Unreachable in production (`keep` is clamped to
                    // `1..=len`): the reference indexes past the end, the live
                    // function simply returns every index.
                    let input = scored.clone();
                    assert!(
                        std::panic::catch_unwind(|| reference::error_ranked_selection(input, keep))
                            .is_err()
                    );
                    let all: Vec<usize> = (0..len).collect();
                    assert_eq!(
                        crate::strategies::error_ranked_selection(scored.clone(), keep),
                        all
                    );
                    continue;
                }
                let want = reference::error_ranked_selection(scored.clone(), keep);
                let got = crate::strategies::error_ranked_selection(scored.clone(), keep);
                assert_eq!(got, want, "len {len} kind {kind} keep {keep}");
                compared += 1;
                let mut order = scored.clone();
                order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                if keep > 0 && keep < len && order[keep - 1].0.to_bits() == order[keep].0.to_bits()
                {
                    spanning += 1;
                }
            }
        });
        assert!(compared > 500, "{compared}");
        assert!(
            spanning > 50,
            "positive control: {spanning} cutoffs inside a tie"
        );
    }

    #[test]
    fn rank_hidden_columns_matches_the_reference() {
        let mut spanning = 0;
        each_case(|g, len, kind, max| {
            // Few distinct UUIDs, so duplicate ranks tie on score *and* name
            // and only the eligible index breaks them.
            let eligible: Vec<(usize, String)> = (0..len)
                .map(|k| (k * 2, format!("n{}", g.below(1 + len / 3))))
                .collect();
            // Ascending `k`, some neurons dropped (no edges), as in production.
            let ranked: Vec<(f64, usize, Vec<f32>)> = (0..len)
                .filter_map(|k| {
                    if g.below(5) == 0 {
                        return None;
                    }
                    let edges = (0..g.below(4)).map(|_| g.score(0) as f32).collect();
                    Some((g.score(kind), k, edges))
                })
                .collect();
            let mut want = ranked.clone();
            reference::rank_hidden_columns(&mut want, &eligible, max);
            let mut got = ranked.clone();
            crate::hidden::rank_hidden_columns(&mut got, &eligible, max);
            let bits = |v: &[(f64, usize, Vec<f32>)]| {
                v.iter()
                    .map(|(s, k, e)| {
                        (
                            s.to_bits(),
                            *k,
                            e.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        )
                    })
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(&got), bits(&want), "len {len} kind {kind} max {max}");
            let mut order = ranked;
            order.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| eligible[a.1].1.cmp(&eligible[b.1].1))
            });
            if max > 0
                && max < order.len()
                && order[max - 1].0.to_bits() == order[max].0.to_bits()
                && eligible[order[max - 1].1].1 == eligible[order[max].1].1
            {
                spanning += 1;
            }
        });
        assert!(
            spanning > 20,
            "positive control: {spanning} full ties at the cutoff"
        );
    }

    #[test]
    fn rank_leaves_matches_the_reference() {
        let mut spanning = 0;
        each_case(|g, len, kind, leaves| {
            let spread: Vec<f64> = (0..len).map(|_| g.score(kind)).collect();
            let names: Vec<String> = (0..len)
                .map(|_| format!("leaf{}", g.below(1 + len / 3)))
                .collect();
            let uuid: Vec<&str> = names.iter().map(String::as_str).collect();
            let ranked: Vec<usize> = (0..len).filter(|_| g.below(4) != 0).collect();
            let mut want = ranked.clone();
            reference::rank_leaves(&mut want, leaves, |x| spread[x], |x| uuid[x]);
            let mut got = ranked.clone();
            crate::refine::rank_leaves(&mut got, leaves, |x| spread[x], |x| uuid[x]);
            assert_eq!(got, want, "len {len} kind {kind} leaves {leaves}");
            let mut order = ranked;
            order.sort_by(|&a, &b| {
                spread[b]
                    .total_cmp(&spread[a])
                    .then_with(|| uuid[a].cmp(uuid[b]))
            });
            if leaves > 0
                && leaves < order.len()
                && spread[order[leaves - 1]].to_bits() == spread[order[leaves]].to_bits()
                && uuid[order[leaves - 1]] == uuid[order[leaves]]
            {
                spanning += 1;
            }
        });
        assert!(
            spanning > 20,
            "positive control: {spanning} full ties at the cutoff"
        );
    }

    fn candidate(g: &mut Gen, kind: usize, id: usize) -> ObliqueCandidate {
        ObliqueCandidate {
            // Equal gains with different roots and origins: a wrong tie
            // order shows.
            root: Node::stump(g.below(4), id as f32, -0.5, id as f32 * 0.25),
            gain: g.score(kind),
            affected_records: id as f64,
            total_records: 100.0,
            origin: ["axis+1", "random-sparse", "jitter"][g.below(3)].into(),
        }
    }

    #[test]
    fn rank_by_gain_matches_the_reference() {
        let mut spanning = 0;
        each_case(|g, len, kind, k| {
            let found: Vec<ObliqueCandidate> = (0..len).map(|i| candidate(g, kind, i)).collect();
            let want = reference::rank_by_gain(found.clone(), k);
            let got = crate::oblique::rank_by_gain(found.clone(), k);
            let bits = |v: &[ObliqueCandidate]| {
                v.iter()
                    .map(|c| (c.gain.to_bits(), c.affected_records.to_bits()))
                    .collect::<Vec<_>>()
            };
            assert_eq!(format!("{got:?}"), format!("{want:?}"));
            assert_eq!(bits(&got), bits(&want), "len {len} kind {kind} k {k}");
            let mut order = found;
            order.sort_by(|a, b| b.gain.total_cmp(&a.gain));
            if k > 0 && k < order.len() && order[k - 1].gain.to_bits() == order[k].gain.to_bits() {
                spanning += 1;
            }
        });
        assert!(
            spanning > 50,
            "positive control: {spanning} cutoffs inside a tie"
        );
    }

    #[test]
    fn keep_best_by_keeps_the_best_set_and_handles_the_edges() {
        for len in [0usize, 1, 2, 5, 40] {
            for k in [0usize, 1, len.saturating_sub(1), len, len + 1, usize::MAX] {
                let original: Vec<u32> = (0..len as u32).map(|i| (i * 7919) % 31).rev().collect();
                let mut v = original.clone();
                keep_best_by(&mut v, k, |a, b| a.cmp(b));
                assert_eq!(v.len(), k.min(len));
                if k >= len {
                    assert_eq!(v, original, "len {len} k {k}: untouched");
                }
                v.sort_unstable();
                let mut sorted = original;
                sorted.sort_unstable();
                sorted.truncate(k);
                assert_eq!(v, sorted, "len {len} k {k}");
            }
        }
    }

    #[test]
    fn top_k_by_equals_a_stable_sort_under_a_total_order() {
        for len in [0usize, 1, 2, 5, 40, 200] {
            for k in [0usize, 1, len.saturating_sub(1), len, len + 1, usize::MAX] {
                let original: Vec<(u32, usize)> =
                    (0..len).map(|i| (((i * 7919) % 5) as u32, i)).collect();
                // Total: ends in the unique index.
                let cmp = |a: &(u32, usize), b: &(u32, usize)| b.0.cmp(&a.0).then(a.1.cmp(&b.1));
                let mut want = original.clone();
                want.sort_by(cmp);
                want.truncate(k);
                let mut got = original;
                top_k_by(&mut got, k, cmp);
                assert_eq!(got, want, "len {len} k {k}");
            }
        }
    }

    #[test]
    fn top_k_stable_by_keeps_input_order_of_equal_keys() {
        for len in [0usize, 1, 2, 5, 40, 200] {
            for k in [
                0usize,
                1,
                3,
                len.saturating_sub(1),
                len,
                len + 1,
                usize::MAX,
            ] {
                // The comparator sees only the key, so every tie is between
                // distinguishable items (the id) and must keep input order.
                let original: Vec<(u32, usize)> =
                    (0..len).map(|i| (((i * 7919) % 3) as u32, i)).collect();
                let cmp = |a: &(u32, usize), b: &(u32, usize)| b.0.cmp(&a.0);
                let mut want = original.clone();
                want.sort_by(cmp);
                want.truncate(k);
                let got = top_k_stable_by(original, k, cmp);
                assert_eq!(got, want, "len {len} k {k}");
            }
        }
        // A tie spanning the cutoff keeps the earliest arrivals.
        let got = top_k_stable_by(vec![(1, 'a'), (2, 'b'), (1, 'c'), (1, 'd')], 2, |a, b| {
            b.0.cmp(&a.0)
        });
        assert_eq!(got, vec![(2, 'b'), (1, 'a')]);
    }

    /// Heavily tied keys made total by a trailing unique index, as
    /// `residuals::stats_for` ranks them.
    fn tied(len: usize) -> Vec<(u32, usize)> {
        (0..len).map(|i| (((i * 7919) % 5) as u32, i)).collect()
    }

    fn by_key_desc(a: &(u32, usize), b: &(u32, usize)) -> Ordering {
        b.0.cmp(&a.0).then(a.1.cmp(&b.1))
    }

    #[test]
    fn order_prefix_and_ranks_by_places_what_a_full_sort_does() {
        let mut past_prefix = 0;
        for len in [1usize, 2, 3, 7, 40, 200, 1001] {
            let original = tied(len);
            let mut sorted = original.clone();
            sorted.sort_by(by_key_desc);
            for from in [0usize, 1, 3, 32, len] {
                let from = from.min(len);
                let last = len - 1;
                // Ascending, with repeats, inside and past the prefix.
                let mut ranks = vec![
                    0,
                    0,
                    from.saturating_sub(1),
                    from,
                    from,
                    last / 2,
                    last,
                    last,
                ];
                ranks.iter_mut().for_each(|r| *r = (*r).min(last));
                ranks.sort_unstable();
                let mut got = original.clone();
                order_prefix_and_ranks_by(&mut got, from, &ranks, by_key_desc);
                assert_eq!(&got[..from], &sorted[..from], "len {len} from {from}");
                for &r in &ranks {
                    assert_eq!(got[r], sorted[r], "len {len} from {from} rank {r}");
                    if r >= from {
                        past_prefix += 1;
                    }
                }
            }
        }
        assert!(past_prefix > 50, "positive control: {past_prefix}");
        // Random ascending rank lists, and the empty input.
        let mut seed = 188u64;
        for len in [2usize, 9, 33, 500] {
            let original = tied(len);
            let mut sorted = original.clone();
            sorted.sort_by(by_key_desc);
            for _ in 0..20 {
                let mut draw = || {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (seed >> 33) as usize
                };
                let prefix = draw() % (len + 2);
                let mut ranks: Vec<usize> = (0..draw() % 6).map(|_| draw() % len).collect();
                ranks.sort_unstable();
                let mut got = original.clone();
                order_prefix_and_ranks_by(&mut got, prefix, &ranks, by_key_desc);
                let kept = prefix.min(len);
                assert_eq!(&got[..kept], &sorted[..kept], "len {len} prefix {prefix}");
                for &r in &ranks {
                    assert_eq!(got[r], sorted[r], "len {len} prefix {prefix} {ranks:?}");
                }
                got.sort_by(by_key_desc);
                assert_eq!(got, sorted, "same items");
            }
        }
        let mut empty: Vec<(u32, usize)> = Vec::new();
        order_prefix_and_ranks_by(&mut empty, 32, &[], by_key_desc);
        assert!(empty.is_empty());
    }
}
