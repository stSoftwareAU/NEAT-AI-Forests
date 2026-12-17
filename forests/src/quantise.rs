//! Quantised conditions (Issue #177).
//!
//! Every `IF` condition a run **creates** sits on a numerical grid: the
//! threshold of an axis or hidden-neuron split, and every coefficient and the
//! threshold of an oblique split, is a whole multiple of one factor. This is
//! regularisation, not JSON rounding: the grid is applied *before* the split
//! search and the leaf fit, so the partition the search scores and the leaves
//! are fitted on is exactly the partition the grafted `IF` computes.
//!
//! We do not yet know which factor generalises best, so the factor is an
//! experiment. Each run draws **one** factor from
//! [`CONDITION_QUANTISE_FACTORS`] with equal probability, from the run seed on
//! its own salted stream (so it never shifts the arm draw or candidate
//! generation), and uses it for every condition it makes. `--quantise-factor`
//! overrides the draw with any factor in `(0, 1]` for a reproducible
//! experiment; there is no "off" setting, and neither `--no-random-arms` nor
//! `--enhancements` changes it.
//!
//! ## The grid
//!
//! The grid convention (factor list, scheme name, factor validation and the
//! rounding rule) is neat-core's `condition_quantise`. Forests keeps its own
//! policy: the seeded draw, `--quantise-factor`, which conditions it creates,
//! and the `f32` storage.
//!
//! The grid is anchored at zero: the points are `k · factor` for integer `k`,
//! computed in `f64` and stored as the exact `f32` the creature carries
//! ([`grid_point`]). The points never move with the sample. Which of them the
//! search offers is taken from the corpus: a point is offered when the grid
//! cell ending at it, `(previous point, point]`, holds a sampled quantile
//! ([`grid_edges`]). Every quantile edge is a sampled value, so every offered
//! cell is occupied and no two offered points give the same partition. Input
//! observations and hidden-neuron activations use the same absolute scale —
//! one unit of the value itself — so a hidden split at `0.35` means the same
//! thing in every run with that factor, whatever range the activation has.
//!
//! An oblique hyperplane `Σ wᵢ·xᵢ > t` is first divided by its positive
//! canonical scale `max |wᵢ|` (which keeps the partition and the direction),
//! then each relative coefficient is rounded to the nearest grid point, terms
//! that round to zero are dropped (term order is kept), and the threshold is
//! searched over grid points of the quantised projection
//! ([`quantise_hyperplane`]).
//!
//! ## Provenance
//!
//! The factor a condition was made under travels with its patch
//! ([`crate::patch::Provenance::quantise`]) and is written on every condition
//! neuron the patch adds as the neuron tag [`QUANTISE_TAG`]. A replayed patch
//! keeps the factor of the run that made it; it is never relabelled with the
//! current run's factor. The run itself is recorded in the journal header
//! whether or not it accepts anything, and an accepted creature carries the
//! last run's factor as a creature-level [`QUANTISE_TAG`]. See
//! `docs/strategies.md` for the tag format.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

use neat_core::condition_quantise::{
    CONDITION_QUANTISE_FACTORS, CONDITION_QUANTISE_SCHEME, round_to_condition_grid,
    validate_condition_factor,
};

use crate::patch::{Condition, Node, Patch};

/// Neuron tag on every condition neuron a run adds, and creature-level tag on
/// an accepted creature (the last run's factor).
pub const QUANTISE_TAG: &str = "forests-quantise-factor";

/// Salt on the run seed for the factor draw.
const QUANTISE_SEED_SALT: u64 = 0x9a71_5e17_177f_ac70;

/// How the run's factor was decided.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FactorSource {
    /// Drawn from [`CONDITION_QUANTISE_FACTORS`] by the run seed.
    Drawn,
    /// Given with `--quantise-factor`.
    Set,
}

impl FactorSource {
    /// The word the run tag and logs use for this source.
    pub fn label(self) -> &'static str {
        match self {
            Self::Drawn => "drawn",
            Self::Set => "set",
        }
    }
}

/// The run's quantisation policy.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QuantisePolicy {
    /// The factor every new condition is quantised to.
    pub factor: f64,
    /// How it was decided.
    pub source: FactorSource,
}

/// The factor and origin a condition was made under, carried on its patch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QuantiseProvenance {
    /// The factor.
    pub factor: f64,
    /// [`CONDITION_QUANTISE_SCHEME`] at the time.
    pub scheme: String,
    /// How the run decided the factor.
    pub source: FactorSource,
    /// Seed of the run that made the condition.
    pub run_seed: u64,
    /// Identity of the training data the condition was made on.
    pub corpus: String,
}

impl QuantiseProvenance {
    /// The [`QUANTISE_TAG`] value for a condition neuron of patch `patch_id`:
    /// comma separated `key=value`, e.g.
    /// `factor=0.025,scheme=grid-v1,source=drawn,seed=7,corpus=ab12,patch=0f3c…`.
    pub fn neuron_tag(&self, patch_id: &str) -> String {
        format!("{},patch={patch_id}", self.run_tag())
    }

    /// The creature-level [`QUANTISE_TAG`] value: the run summary alone.
    pub fn run_tag(&self) -> String {
        format!(
            "factor={},scheme={},source={},seed={},corpus={}",
            canonical(self.factor),
            self.scheme,
            self.source.label(),
            self.run_seed,
            self.corpus
        )
    }
}

impl QuantisePolicy {
    /// Provenance for a condition this run makes.
    pub fn provenance(&self, run_seed: u64, corpus: &str) -> QuantiseProvenance {
        QuantiseProvenance {
            factor: self.factor,
            scheme: CONDITION_QUANTISE_SCHEME.into(),
            source: self.source,
            run_seed,
            corpus: corpus.into(),
        }
    }
}

/// The factor as written in tags and logs: the shortest decimal that reads
/// back as the same `f64` (`0.1`, not `0.10000000000000001`).
pub fn canonical(factor: f64) -> String {
    format!("{factor}")
}

/// Resolve the run's factor: the override when given, otherwise one draw from
/// [`CONDITION_QUANTISE_FACTORS`] on the salted seed stream. The draw is taken
/// either way, so an override shifts nothing else.
pub fn resolve(factor: Option<f64>, seed: u64) -> Result<QuantisePolicy, String> {
    let mut rng = StdRng::seed_from_u64(seed ^ QUANTISE_SEED_SALT);
    let drawn = CONDITION_QUANTISE_FACTORS[rng.random_range(0..CONDITION_QUANTISE_FACTORS.len())];
    match factor {
        Some(f) => {
            validate_condition_factor(f).map_err(|e| format!("--quantise-factor: {e}"))?;
            Ok(QuantisePolicy {
                factor: f,
                source: FactorSource::Set,
            })
        }
        None => Ok(QuantisePolicy {
            factor: drawn,
            source: FactorSource::Drawn,
        }),
    }
}

/// Grid steps beyond which an `f32` is coarser than the grid: every value
/// that far out is treated as its own grid point, so the step count never
/// overflows.
const FINE_LIMIT: f64 = 4_503_599_627_370_496.0; // 2^52

fn beyond_grid(x: f32, factor: f64) -> bool {
    (f64::from(x) / factor).abs() >= FINE_LIMIT
}

/// Grid point `k · factor`, as the `f32` the creature carries.
pub fn grid_point(k: i64, factor: f64) -> f32 {
    (k as f64 * factor) as f32
}

/// The smallest grid point `>= x`. Non-finite values are returned unchanged.
pub fn ceil_to_grid(x: f32, factor: f64) -> f32 {
    if !x.is_finite() || beyond_grid(x, factor) {
        return x;
    }
    let mut k = (f64::from(x) / factor).ceil() as i64;
    while grid_point(k - 1, factor) >= x {
        k -= 1;
    }
    while grid_point(k, factor) < x {
        k += 1;
    }
    grid_point(k, factor)
}

/// The largest grid point strictly `< x`. Non-finite values are returned
/// unchanged.
pub fn grid_below(x: f32, factor: f64) -> f32 {
    if !x.is_finite() {
        return x;
    }
    if beyond_grid(x, factor) {
        return x.next_down();
    }
    let mut k = (f64::from(x) / factor).ceil() as i64 - 1;
    while grid_point(k, factor) >= x {
        k -= 1;
    }
    while grid_point(k + 1, factor) < x {
        k += 1;
    }
    grid_point(k, factor)
}

/// Core's nearest grid point ([`round_to_condition_grid`]) as the `f32` a
/// condition carries.
fn snap(x: f32, factor: f64) -> f32 {
    round_to_condition_grid(f64::from(x), factor) as f32
}

/// Whether a stored `f32` is exactly core's grid point cast to `f32`. Core's
/// [`on_condition_grid`](neat_core::condition_quantise::on_condition_grid)
/// tolerance is for `f64`; an `f32` grid point can sit further than that from
/// core's `f64` point (`0.35f32`), so an `f32` is checked exactly.
pub fn on_f32_grid(x: f32, factor: f64) -> bool {
    x.is_finite() && snap(x, factor) == x
}

/// The grid points offered for one feature, from its quantile edges: each
/// edge moved up to the grid point that closes its cell, duplicates removed.
/// Every point is a grid point; every offered cell holds a sampled value.
pub fn grid_edges(quantile_edges: &[f32], factor: f64) -> Vec<f32> {
    let mut out: Vec<f32> = Vec::with_capacity(quantile_edges.len());
    for &e in quantile_edges {
        let g = ceil_to_grid(e, factor);
        // `ceil_to_grid` is monotone, so equal neighbours are the only
        // duplicates; `-0.0` cannot occur (`0 · factor` is `+0.0`).
        if g.is_finite() && out.last().is_none_or(|&last| g > last) {
            out.push(g);
        }
    }
    out
}

/// Quantise an oblique hyperplane's coefficients: divide by `max |w|`, round
/// each to the grid, drop the terms that round to zero. Returns the kept
/// `(position, coefficient)` pairs in term order, or `None` when fewer than
/// two terms survive (an axis split is searched elsewhere) or the weights are
/// not finite.
pub fn quantise_hyperplane(weights: &[f32], factor: f64) -> Option<Vec<(usize, f32)>> {
    let scale = weights.iter().map(|w| w.abs()).fold(0.0f32, f32::max);
    if !scale.is_finite() || scale <= 0.0 || weights.iter().any(|w| !w.is_finite()) {
        return None;
    }
    let kept: Vec<(usize, f32)> = weights
        .iter()
        .enumerate()
        .map(|(i, &w)| (i, snap(w / scale, factor)))
        .filter(|&(_, w)| w != 0.0)
        .collect();
    (kept.len() >= 2).then_some(kept)
}

/// Whether `condition` sits on the grid of `factor`: a single unit-weight term
/// (input or hidden neuron) needs its threshold on the grid; any other
/// condition needs every coefficient non-zero and on the grid as well.
pub fn condition_on_grid(condition: &Condition, factor: f64) -> bool {
    if !on_f32_grid(condition.threshold, factor) || condition.terms.is_empty() {
        return false;
    }
    let unit = condition.terms.len() == 1 && condition.terms[0].weight == 1.0;
    unit || condition
        .terms
        .iter()
        .all(|t| t.weight != 0.0 && on_f32_grid(t.weight, factor))
}

fn first_off_grid(node: &Node, factor: f64) -> Option<&Condition> {
    match node {
        Node::Leaf { .. } => None,
        Node::Split {
            condition,
            left,
            right,
        } => {
            if condition_on_grid(condition, factor) {
                first_off_grid(left, factor).or_else(|| first_off_grid(right, factor))
            } else {
                Some(condition)
            }
        }
    }
}

/// Whether the patch makes any condition at all.
pub fn has_conditions(patch: &Patch) -> bool {
    matches!(patch.root, Node::Split { .. })
}

/// The gate every generated patch passes before it is grafted: a patch that
/// makes conditions must say which factor it was made under, and every one of
/// its conditions must be on that factor's grid. Never a silent fallback to an
/// unquantised split: the reason is journalled with the discard.
pub fn check_patch(patch: &Patch) -> Result<(), String> {
    if !has_conditions(patch) {
        return Ok(());
    }
    let Some(q) = &patch.provenance.quantise else {
        return Err(
            "unquantised condition: the patch records no quantisation factor (Issue #177)".into(),
        );
    };
    if validate_condition_factor(q.factor).is_err() {
        return Err(format!(
            "unquantised condition: recorded factor {} is not a valid factor (Issue #177)",
            q.factor
        ));
    }
    match first_off_grid(&patch.root, q.factor) {
        None => Ok(()),
        Some(c) => Err(format!(
            "unquantised condition: threshold {} (coefficients {:?}) is off the {} grid (Issue #177)",
            c.threshold,
            c.terms.iter().map(|t| t.weight).collect::<Vec<_>>(),
            canonical(q.factor)
        )),
    }
}

/// Strategy label of a patch replayed from the learnings cache: it keeps the
/// factor its own run recorded.
const REPLAY_STRATEGY: &str = "replay";

/// Stamp `run` on every generated patch that makes conditions and records no
/// factor yet, then keep only what passes [`check_patch`]. A replayed patch
/// is never stamped: it carries the factor of the run that made it, or none,
/// and one without a valid factor of its own is refused rather than relabelled
/// (historical replay stays separate from generation). A combination is
/// refused whole when any of its patches is. Returns `(id, reason)` for every
/// refusal, for the journal's discard list.
pub fn stamp_and_gate(
    patches: &mut Vec<Patch>,
    groups: &mut Vec<Vec<Patch>>,
    run: &QuantiseProvenance,
) -> Vec<(String, String)> {
    let stamp = |p: &mut Patch| {
        if p.provenance.quantise.is_none()
            && has_conditions(p)
            && p.provenance.strategy != REPLAY_STRATEGY
        {
            p.provenance.quantise = Some(run.clone());
        }
    };
    let mut refused = Vec::new();
    patches.iter_mut().for_each(stamp);
    patches.retain(|p| match check_patch(p) {
        Ok(()) => true,
        Err(why) => {
            refused.push((p.id(), why));
            false
        }
    });
    for g in groups.iter_mut() {
        g.iter_mut().for_each(stamp);
    }
    groups.retain(|g| match g.iter().find_map(|p| check_patch(p).err()) {
        None => true,
        Some(why) => {
            refused.push((crate::candidates::combo_id(g), why));
            false
        }
    });
    refused
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::patch::{Provenance, Term};

    #[test]
    fn the_draw_is_reproducible_reaches_every_factor_and_has_no_off_arm() {
        for seed in 0..64 {
            assert_eq!(resolve(None, seed), resolve(None, seed), "seed replays");
        }
        let drawn: std::collections::BTreeSet<String> = (0..256)
            .map(|s| canonical(resolve(None, s).unwrap().factor))
            .collect();
        let all: std::collections::BTreeSet<String> = CONDITION_QUANTISE_FACTORS
            .iter()
            .map(|&f| canonical(f))
            .collect();
        assert_eq!(drawn, all, "all four factors are reachable");
        assert!(
            CONDITION_QUANTISE_FACTORS.iter().all(|&f| f > 0.0),
            "no zero arm"
        );
        for s in 0..64 {
            assert_eq!(resolve(None, s).unwrap().source, FactorSource::Drawn);
        }
    }

    #[test]
    fn the_seeded_draw_is_pinned_to_literal_factors() {
        // This table pins the salted seed draw so moving the factor list to neat-core
        // (Issue #185) cannot shift which factor a seed gets.
        let expected: [(u64, f64); 12] = [
            (0, 0.1),
            (1, 0.1),
            (2, 0.025),
            (3, 0.025),
            (4, 0.05),
            (5, 0.025),
            (6, 0.01),
            (7, 0.1),
            (8, 0.025),
            (9, 0.025),
            (10, 0.025),
            (11, 0.025),
        ];
        for (seed, factor) in expected {
            let p = resolve(None, seed).unwrap();
            assert_eq!(p.factor, factor, "seed {seed} draws {factor}");
            assert_eq!(
                p.source,
                FactorSource::Drawn,
                "seed {seed} is a drawn factor"
            );
        }
    }

    #[test]
    fn an_override_is_validated_and_used_as_given() {
        let p = resolve(Some(0.2), 9).unwrap();
        assert_eq!((p.factor, p.source), (0.2, FactorSource::Set));
        for bad in [0.0, -0.01, f64::NAN, f64::INFINITY, 1.5] {
            assert!(resolve(Some(bad), 9).is_err(), "{bad} must be refused");
        }
        assert!(resolve(Some(1.0), 9).is_ok());
        let e = resolve(Some(1.5), 9).unwrap_err();
        assert!(e.starts_with("--quantise-factor: "), "{e}");
        assert!(e.contains("at most 1"), "{e}");
        let e = resolve(Some(0.0), 9).unwrap_err();
        assert!(e.contains("greater than 0"), "{e}");
    }

    #[test]
    fn grid_points_are_anchored_at_zero_and_stable() {
        for &f in &CONDITION_QUANTISE_FACTORS {
            assert_eq!(grid_point(0, f), 0.0);
            assert!(grid_point(0, f).is_sign_positive());
            for k in -150..150 {
                let g = grid_point(k, f);
                assert!(on_f32_grid(g, f), "{g} on the {f} grid");
                assert_eq!(ceil_to_grid(g, f), g, "a grid point is its own ceiling");
                assert!(grid_below(g, f) < g);
                assert!(on_f32_grid(grid_below(g, f), f));
            }
        }
        assert_eq!(grid_point(-3, 0.025), -0.075f64 as f32);
    }

    #[test]
    fn ceiling_and_floor_bracket_negative_tie_and_edge_values() {
        let f = 0.05;
        assert_eq!(ceil_to_grid(0.01, f), 0.05f64 as f32);
        assert_eq!(ceil_to_grid(-0.01, f), 0.0);
        assert_eq!(ceil_to_grid(-0.06, f), -0.05f64 as f32);
        assert_eq!(ceil_to_grid(-0.0, f), 0.0);
        assert_eq!(grid_below(0.05f64 as f32, f), 0.0);
        assert_eq!(grid_below(0.0, f), -0.05f64 as f32);
        assert!(ceil_to_grid(f32::NAN, f).is_nan());
        // Every value lies in the cell its ceiling closes.
        let mut x = -1.3f32;
        while x < 1.3 {
            let c = ceil_to_grid(x, f);
            assert!(c >= x && grid_below(c, f) < x, "{x} → {c}");
            x += 0.0037;
        }
    }

    #[test]
    fn values_beyond_the_grid_resolution_are_their_own_grid_points() {
        for &x in &[1.0e20f32, -3.0e38, f32::MAX] {
            assert_eq!(ceil_to_grid(x, 0.01), x);
            assert!(on_f32_grid(x, 0.01));
            let below = grid_below(x, 0.01);
            assert!(below < x && on_f32_grid(below, 0.01));
        }
    }

    #[test]
    fn grid_edges_are_on_the_grid_ascending_and_deduplicated() {
        let quantiles = [-0.93, -0.5, -0.49, -0.01, 0.0, 0.004, 0.2, 0.21, 0.9];
        for &f in &CONDITION_QUANTISE_FACTORS {
            let edges = grid_edges(&quantiles, f);
            assert!(edges.windows(2).all(|w| w[0] < w[1]));
            assert!(edges.iter().all(|&e| on_f32_grid(e, f)));
            assert!(edges.len() <= quantiles.len());
        }
        assert_eq!(
            grid_edges(&quantiles, 0.1),
            vec![-0.9, -0.5, -0.4, 0.0, 0.1, 0.2, 0.3, 0.9]
                .into_iter()
                .map(|v: f64| v as f32)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn a_hyperplane_keeps_direction_and_order_and_drops_zero_terms() {
        let f = 0.1;
        let q = quantise_hyperplane(&[2.0, -1.03, 0.04], f).unwrap();
        assert_eq!(q, vec![(0, 1.0), (1, -0.5)]);
        // Scaling by a positive constant changes nothing.
        assert_eq!(quantise_hyperplane(&[20.0, -10.3, 0.4], f).unwrap(), q);
        // One surviving term is not an oblique split.
        assert!(quantise_hyperplane(&[1.0, 0.01], f).is_none());
        assert!(quantise_hyperplane(&[0.0, 0.0], f).is_none());
        assert!(quantise_hyperplane(&[1.0, f32::NAN], f).is_none());
    }

    fn stamped(root: Node, factor: f64) -> Patch {
        let mut p = Patch::new(0, root, Provenance::default());
        p.provenance.quantise = Some(
            QuantisePolicy {
                factor,
                source: FactorSource::Drawn,
            }
            .provenance(1, "corpus"),
        );
        p
    }

    #[test]
    fn the_gate_refuses_unstamped_and_off_grid_conditions() {
        let on = Node::stump(0, 0.25, -0.1, 0.1);
        assert!(check_patch(&stamped(on.clone(), 0.05)).is_ok());
        assert!(
            check_patch(&stamped(on.clone(), 0.1)).is_err(),
            "0.25 is off 0.1"
        );
        assert!(check_patch(&Patch::new(0, on, Provenance::default())).is_err());
        // A leaf-only patch makes no condition.
        assert!(check_patch(&Patch::new(0, Node::leaf(0.1), Provenance::default())).is_ok());
        // A deeper node off the grid is found.
        let deep = Node::Split {
            condition: Condition::axis(0, 0.5),
            left: Box::new(Node::stump(1, 0.123, 0.0, 0.1)),
            right: Box::new(Node::leaf(0.2)),
        };
        assert!(check_patch(&stamped(deep, 0.05)).is_err());
        // Oblique: coefficients must be on the grid too.
        let oblique = |w: f32| Node::Split {
            condition: Condition {
                terms: vec![Term::input(0, 1.0), Term::input(1, w)],
                threshold: 0.3,
            },
            left: Box::new(Node::leaf(0.0)),
            right: Box::new(Node::leaf(0.1)),
        };
        assert!(check_patch(&stamped(oblique(-0.4), 0.1)).is_ok());
        assert!(check_patch(&stamped(oblique(-0.43), 0.1)).is_err());
    }

    #[test]
    fn generation_is_stamped_replays_keep_their_own_factor_and_off_grid_is_refused() {
        let run = QuantisePolicy {
            factor: 0.05,
            source: FactorSource::Drawn,
        }
        .provenance(3, "now");
        let fresh = Patch::new(0, Node::stump(0, 0.25, 0.0, 0.1), Provenance::default());
        let off = Patch::new(0, Node::stump(1, 0.26, 0.0, 0.1), Provenance::default());
        let leaf = Patch::new(0, Node::leaf(0.1), Provenance::default());
        // A replay made under 0.025 elsewhere keeps 0.025, not the run's 0.05.
        let mut old = stamped(Node::stump(2, 0.025f64 as f32, 0.0, 0.1), 0.025);
        old.provenance.strategy = "replay".into();
        // A replay filed before quantisation is refused, never relabelled.
        let mut unquantised = Patch::new(0, Node::stump(3, 0.3, 0.0, 0.1), Provenance::default());
        unquantised.provenance.strategy = "replay".into();
        let mut patches = vec![fresh, off.clone(), leaf, old, unquantised.clone()];
        let mut groups = vec![
            vec![patches[0].clone(), patches[3].clone()],
            vec![patches[0].clone(), off.clone()],
        ];
        let refused = stamp_and_gate(&mut patches, &mut groups, &run);
        assert_eq!(patches.len(), 3);
        assert_eq!(patches[0].provenance.quantise.as_ref(), Some(&run));
        assert_eq!(
            patches[1].provenance.quantise, None,
            "a leaf-only patch makes no condition"
        );
        assert_eq!(
            patches[2].provenance.quantise.as_ref().unwrap().factor,
            0.025
        );
        assert_eq!(
            groups.len(),
            1,
            "a combination with an off-grid patch is refused whole"
        );
        let ids: Vec<&str> = refused.iter().map(|(id, _)| id.as_str()).collect();
        assert!(ids.contains(&off.id().as_str()));
        assert!(ids.contains(&unquantised.id().as_str()));
        assert!(refused.iter().all(|(_, why)| why.contains("Issue #177")));
    }

    #[test]
    fn tags_are_machine_readable_and_name_the_patch() {
        let q = QuantisePolicy {
            factor: 0.1,
            source: FactorSource::Set,
        }
        .provenance(42, "abc");
        assert_eq!(
            q.run_tag(),
            "factor=0.1,scheme=grid-v1,source=set,seed=42,corpus=abc"
        );
        assert_eq!(
            q.neuron_tag("p1"),
            "factor=0.1,scheme=grid-v1,source=set,seed=42,corpus=abc,patch=p1"
        );
    }
}
