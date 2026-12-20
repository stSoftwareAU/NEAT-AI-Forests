//! Frozen pre-Issue-#190 ranking logic (full stable sort, then truncate),
//! kept as the differential oracle for the unit tests and the ranking
//! benchmarks. These are the pre-change comparators for the four ranking sites
//! (linear-stump ranking was evaluated and kept as is, so it has no copy
//! here). The sort and truncate steps are verbatim; the one difference is that
//! `rank_hidden_columns` takes `eligible` as a slice, and `rank_leaves` takes
//! closures for each leaf's `spread()` and `attach.uuid`, called inside the
//! comparator as the old code did.
//! They must not be edited to track live code.

use super::ObliqueCandidate;

/// `strategies::select_features`, error-ranked arm: the `keep` best features
/// by explained score (ties to the lower index), returned in index order.
pub fn error_ranked_selection(mut scored: Vec<(f64, usize)>, keep: usize) -> Vec<usize> {
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut s: Vec<usize> = scored[..keep].iter().map(|x| x.1).collect();
    s.sort_unstable();
    s
}

/// `hidden::append_hidden_columns`: rank by explained score, ties to the
/// lower UUID, and cap at `max`.
pub fn rank_hidden_columns(
    ranked: &mut Vec<(f64, usize, Vec<f32>)>,
    eligible: &[(usize, String)],
    max: usize,
) {
    ranked.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| eligible[a.1].1.cmp(&eligible[b.1].1))
    });
    ranked.truncate(max);
}

/// `refine::search_refinements`: leaves by residual spread, then UUID, then
/// index, capped at `leaves`. `spread(x)` is `stats[x].spread()` and `uuid(x)`
/// is `view.leaves[x].attach.uuid`.
pub fn rank_leaves<'a>(
    ranked: &mut Vec<usize>,
    leaves: usize,
    spread: impl Fn(usize) -> f64,
    uuid: impl Fn(usize) -> &'a str,
) {
    ranked.sort_by(|&a, &b| {
        spread(b)
            .total_cmp(&spread(a))
            .then_with(|| uuid(a).cmp(uuid(b)))
            .then_with(|| a.cmp(&b))
    });
    ranked.truncate(leaves);
}

/// `oblique::search_oblique`, both stages: gain descending, capped at `k`.
pub fn rank_by_gain(mut found: Vec<ObliqueCandidate>, k: usize) -> Vec<ObliqueCandidate> {
    found.sort_by(|a, b| b.gain.total_cmp(&a.gain));
    found.truncate(k);
    found
}
