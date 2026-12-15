//! The readout `IF`'s live branch and the clamp that feeds it (Issue #161).
//!
//! The `IF` computes `positive_sum + bias` when its condition sum is above
//! zero and `negative_sum + bias` otherwise, so only one side's synapses move
//! its output on any row. When the condition keeps one sign on every cached
//! row, that side is the live branch. This module establishes it (and refuses,
//! recording why, rather than guessing when the sign changes), then offers two
//! candidates, each followed by a second chain refit (the `taken` child module
//! adds a third, Issue #163, from the branch established here):
//!
//! - a one-sided step on the live branch's synapses, leaving the dead side and
//!   every equal positive/negative pair alone; and
//! - a refit of each live `MINIMUM`/`MAXIMUM` clamp (two untyped inbound
//!   synapses, one from a raw creature input and one from a computed,
//!   non-input source) that feeds the live branch alone, over its two inbound
//!   weights and its bias, after the clamp's formula is checked row by row
//!   against the compiled network.
//!
//! Only existing weights and biases are overwritten. Acceptance stays the
//! run's full-corpus scorer gate.

use neat_core::{SquashType, apply_limit_range};

use super::taken;
use super::{
    Fit, WEIGHT_LIMIT, accumulate, chain_eval, chain_forward_into, column_of, fit_chain,
    input_index, lm_fit, project, project_bias, short_id, squash_of, sse, to_f32, write_theta,
};
use crate::candidates::Candidate;
use crate::readout::ReadoutSummary;

/// The `IF` branch that fires on every cached row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Branch {
    Positive,
    Negative,
}

impl Branch {
    pub(super) fn name(self) -> &'static str {
        match self {
            Branch::Positive => "positive",
            Branch::Negative => "negative",
        }
    }

    /// `true` when a synapse with this role feeds the branch. The kernel sums
    /// untyped synapses with the positive ones.
    pub(super) fn owns(self, role: Option<&str>) -> bool {
        match self {
            Branch::Positive => matches!(role, Some("positive") | None),
            Branch::Negative => role == Some("negative"),
        }
    }
}

/// Decide which branch fires on every cached row. The inner `Err` is a refusal
/// reason; the outer one is a corpus failure.
fn live_branch(fit: &Fit) -> Result<Result<Branch, String>, String> {
    let if_uuid = fit.creature.neurons[fit.chain.if_neuron].uuid.as_str();
    let mut terms: Vec<(usize, f64)> = Vec::new();
    for s in &fit.creature.synapses {
        if s.to_uuid == if_uuid && s.synapse_type.as_deref() == Some("condition") {
            let Some(col) = column_of(fit.creature, &s.from_uuid) else {
                return Ok(Err(format!(
                    "a condition synapse from {} has no activation column",
                    s.from_uuid
                )));
            };
            terms.push((col, s.weight));
        }
    }
    if terms.is_empty() {
        return Ok(Err("the IF has no condition synapses".into()));
    }
    let columns: Vec<usize> = terms.iter().map(|t| t.0).collect();
    let weights: Vec<f64> = terms.iter().map(|t| t.1).collect();
    let mut tally = SignTally::default();
    fit.corpus.scan(&columns, |_, block| {
        for r in block.chunks_exact(columns.len() + 1) {
            tally.add_row(&weights, r);
        }
        Ok(())
    })?;
    Ok(tally.verdict())
}

/// The one rule for "an `IF` condition keeps one sign on every row", shared by
/// the live-branch steps (Issue #161) and the dead-branch sweep (Issue #164).
///
/// Per row the condition is `Σ w·a` over its terms, with `mass = Σ|w·a|` and a
/// tolerance of `1e-6·(1 + mass)`: positive when the sum is above the
/// tolerance, negative when below its negation. A sum inside the tolerance is
/// neither, so it counts as a sign change.
#[derive(Debug, Clone, Copy)]
pub(super) struct SignTally {
    all_positive: bool,
    all_negative: bool,
    finite: bool,
}

impl Default for SignTally {
    fn default() -> Self {
        Self {
            all_positive: true,
            all_negative: true,
            finite: true,
        }
    }
}

impl SignTally {
    /// Fold one row in: `activations` holds one value per weight (any trailing
    /// values, such as the target, are ignored).
    pub(super) fn add_row(&mut self, weights: &[f64], activations: &[f32]) {
        let (mut cond, mut mass) = (0.0f64, 0.0f64);
        for (&w, &a) in weights.iter().zip(activations) {
            let t = w * f64::from(a);
            if !t.is_finite() {
                self.finite = false;
            }
            cond += t;
            mass += t.abs();
        }
        let tol = 1e-6 * (1.0 + mass);
        self.all_positive &= cond > tol;
        self.all_negative &= cond < -tol;
    }

    /// The branch every row took, or why none could be named.
    pub(super) fn verdict(&self) -> Result<Branch, String> {
        if !self.finite {
            Err("a condition term is not finite on the cached rows".into())
        } else if self.all_positive {
            Ok(Branch::Positive)
        } else if self.all_negative {
            Ok(Branch::Negative)
        } else {
            Err("the IF condition changes sign on the cached rows".into())
        }
    }
}

/// Synapses into the `IF` on the live branch, other than members of an equal
/// pair.
fn branch_synapses(fit: &Fit, branch: Branch) -> Vec<usize> {
    let if_uuid = fit.creature.neurons[fit.chain.if_neuron].uuid.as_str();
    fit.creature
        .synapses
        .iter()
        .enumerate()
        .filter(|(i, s)| {
            s.to_uuid == if_uuid
                && branch.owns(s.synapse_type.as_deref())
                && !fit
                    .pairs
                    .iter()
                    .any(|p| p.positive == *i || p.negative == *i)
        })
        .map(|(i, _)| i)
        .collect()
}

/// `true` when stepping every live weight by `-eta·g` leaves it finite, inside
/// [`WEIGHT_LIMIT`], off zero as the network reads it and on its old sign.
pub(super) fn keeps_live_weights(old: &[f64], eta: f64, g: &[f64]) -> bool {
    old.iter().zip(g).all(|(&w, &gs)| {
        let new = w - eta * gs;
        new.is_finite()
            && new.abs() <= WEIGHT_LIMIT
            && (new as f32) != 0.0
            && (new < 0.0) == (w < 0.0)
    })
}

/// A clamp that feeds the live branch and nothing else: a two-input untyped
/// `MINIMUM`/`MAXIMUM` of one raw creature input and one computed (non-input)
/// source, with a single outward synapse into the `IF`.
struct Clamp {
    uuid: String,
    squash: SquashType,
    /// Its two inbound synapses, in creature order.
    inbound: [usize; 2],
    /// Their source activation columns.
    sources: [usize; 2],
    /// Its own activation column.
    column: usize,
    /// Its neuron index.
    neuron: usize,
    /// Weight of its single outward synapse into the `IF`.
    out_weight: f64,
}

fn find_clamp(fit: &Fit, synapse: usize) -> Option<Clamp> {
    let c = fit.creature;
    let s = &c.synapses[synapse];
    let neuron = c.neurons.iter().position(|n| n.uuid == s.from_uuid)?;
    let squash = squash_of(c, neuron)?;
    if !matches!(squash, SquashType::Minimum | SquashType::Maximum)
        || c.neurons[neuron].neuron_type == "constant"
        || !s.weight.is_finite()
        || s.weight == 0.0
    {
        return None;
    }
    let uuid = c.neurons[neuron].uuid.as_str();
    if c.synapses.iter().filter(|t| t.from_uuid == uuid).count() != 1 {
        return None;
    }
    let inbound: Vec<usize> = c
        .synapses
        .iter()
        .enumerate()
        .filter(|(_, t)| t.to_uuid == uuid)
        .map(|(i, _)| i)
        .collect();
    let [i1, i2] = inbound[..] else { return None };
    let (a, b) = (&c.synapses[i1], &c.synapses[i2]);
    if a.synapse_type.is_some() || b.synapse_type.is_some() || a.from_uuid == b.from_uuid {
        return None;
    }
    // Exactly one raw input, clamped against something computed.
    if input_index(c, &a.from_uuid).is_some() == input_index(c, &b.from_uuid).is_some() {
        return None;
    }
    Some(Clamp {
        uuid: uuid.to_string(),
        squash,
        inbound: [i1, i2],
        sources: [column_of(c, &a.from_uuid)?, column_of(c, &b.from_uuid)?],
        column: c.input + neuron,
        neuron,
        out_weight: s.weight,
    })
}

/// The clamp as the network computes it.
fn clamp_value(squash: SquashType, a1: f32, a2: f32, w1: f32, w2: f32, b: f32) -> f32 {
    let (u, v) = (a1 * w1, a2 * w2);
    let lo = if squash == SquashType::Minimum {
        if v < u { v } else { u }
    } else if v > u {
        v
    } else {
        u
    };
    apply_limit_range(squash, lo + b)
}

/// Add the live-branch candidates to `candidates`/`discarded` and record what
/// was done in `summary`.
pub(super) fn live_candidates(
    fit: &Fit,
    summary: &mut ReadoutSummary,
    candidates: &mut Vec<Candidate>,
    discarded: &mut Vec<(String, String)>,
) -> Result<(), String> {
    let taken = taken::find(fit);
    if branch_synapses(fit, Branch::Positive).is_empty()
        && branch_synapses(fit, Branch::Negative).is_empty()
        && taken.is_empty()
    {
        return Ok(());
    }
    let branch = match live_branch(fit)? {
        Ok(b) => b,
        Err(why) => {
            summary.branch_skipped = Some(why);
            return Ok(());
        }
    };
    summary.live_branch = Some(branch.name().to_string());
    let on_branch = branch_synapses(fit, branch);
    one_sided(fit, &on_branch, branch, summary, candidates, discarded)?;
    for &syn in &on_branch {
        if let Some(clamp) = find_clamp(fit, syn) {
            summary.clamps += 1;
            refit_clamp(fit, &clamp, summary, candidates, discarded)?;
        }
    }
    taken::taken_step(fit, &taken, branch, summary, candidates, discarded)
}

fn one_sided(
    fit: &Fit,
    on_branch: &[usize],
    branch: Branch,
    summary: &mut ReadoutSummary,
    candidates: &mut Vec<Candidate>,
    discarded: &mut Vec<(String, String)>,
) -> Result<(), String> {
    let live: Vec<(usize, usize)> = on_branch
        .iter()
        .filter_map(|&i| {
            let s = &fit.creature.synapses[i];
            (s.weight != 0.0 && s.weight.is_finite() && !s.is_frozen())
                .then(|| column_of(fit.creature, &s.from_uuid).map(|col| (i, col)))
                .flatten()
        })
        .collect();
    summary.one_sided = live.len();
    if live.is_empty() {
        return Ok(());
    }
    let old: Vec<f64> = live
        .iter()
        .map(|&(i, _)| fit.creature.synapses[i].weight)
        .collect();
    let sources: Vec<usize> = live.iter().map(|&(_, col)| col).collect();
    let search = fit.shared_step(&sources, &|eta, g| keeps_live_weights(&old, eta, g))?;
    let n = live.len();
    let Some(step) = search.step else {
        if search.refused {
            discarded.push((
                format!(
                    "{} (readout one-sided)",
                    short_id(format!(
                        "{}|{}|{}|one-sided|refused",
                        fit.checksum, fit.output, fit.corpus_identity
                    ))
                ),
                "no step kept every live weight finite, inside ±1e6, off zero and on its sign"
                    .into(),
            ));
        }
        return Ok(());
    };
    let edits: Vec<(usize, f64)> = live
        .iter()
        .zip(&old)
        .zip(&step.g)
        .map(|((&(i, _), w), g)| (i, w - step.eta * g))
        .collect();
    let head = vec![
        "step=one-sided".into(),
        format!("branch={}", branch.name()),
        format!("synapses={n}"),
    ];
    summary.sse_one_sided =
        Some(fit.offer_step("one-sided", head, &step, &edits, candidates, discarded));
    Ok(())
}

fn refit_clamp(
    fit: &Fit,
    clamp: &Clamp,
    summary: &mut ReadoutSummary,
    candidates: &mut Vec<Candidate>,
    discarded: &mut Vec<(String, String)>,
) -> Result<(), String> {
    let c = fit.creature;
    let squash = clamp.squash;
    let [i1, i2] = clamp.inbound;
    let phi0 = [
        c.synapses[i1].weight,
        c.synapses[i2].weight,
        c.neurons[clamp.neuron].bias,
    ];
    let phi0_32 = [phi0[0] as f32, phi0[1] as f32, phi0[2] as f32];
    // Cache (a1, a2, cached activation) and check the formula row by row.
    let mut cache: Vec<[f32; 3]> = Vec::with_capacity(fit.rows);
    let (mut mismatch, mut max_error) = (false, 0.0f64);
    let columns = [clamp.sources[0], clamp.sources[1], clamp.column];
    fit.corpus.scan(&columns, |_, block| {
        for r in block.as_chunks::<4>().0 {
            let (a1, a2, act) = (r[0], r[1], r[2]);
            let ours = clamp_value(squash, a1, a2, phi0_32[0], phi0_32[1], phi0_32[2]);
            if a1.is_nan() || a2.is_nan() || act.is_nan() || ours.is_nan() || ours != act {
                mismatch = true;
                let d = f64::from((ours - act).abs());
                max_error = max_error.max(if d.is_nan() { f64::INFINITY } else { d });
            }
            cache.push([a1, a2, act]);
        }
        Ok(())
    })?;
    if mismatch {
        summary.clamp_skipped.push(format!(
            "clamp {}: the min/max formula does not match the compiled network (max abs error {max_error})",
            clamp.uuid
        ));
        return Ok(());
    }
    let wm = clamp.out_weight;
    let theta1 = fit.theta1;
    let theta1_32 = to_f32(theta1);
    let second_wins = |a1: f32, a2: f32, w1: f32, w2: f32| {
        let (u, v) = (a1 * w1, a2 * w2);
        if squash == SquashType::Minimum {
            v < u
        } else {
            v > u
        }
    };
    let shifted = |phi: &[f64], row: &[f32; 3], z: f32| -> f32 {
        let v = clamp_value(
            squash,
            row[0],
            row[1],
            phi[0] as f32,
            phi[1] as f32,
            phi[2] as f32,
        );
        (f64::from(z) + wm * (f64::from(v) - f64::from(row[2]))) as f32
    };
    let mut grad = vec![0.0; theta1.len()];
    let phi = lm_fit(
        &phi0,
        &[
            c.synapses[i1].is_frozen(),
            c.synapses[i2].is_frozen(),
            false,
        ],
        fit.max_iterations,
        |phi| {
            cache
                .iter()
                .zip(fit.xs)
                .zip(fit.zs)
                .zip(fit.ys)
                .map(|(((row, &x), &z), &y)| {
                    let e =
                        f64::from(y) - f64::from(chain_eval(&theta1_32, x, shifted(phi, row, z)));
                    e * e
                })
                .sum()
        },
        |phi, jtj, jtr| {
            for (((row, &x), &z), &y) in cache.iter().zip(fit.xs).zip(fit.zs).zip(fit.ys) {
                let (f, dz) = chain_forward_into(theta1, x, shifted(phi, row, z), &mut grad);
                let scale = dz * wm;
                let dv = if second_wins(row[0], row[1], phi[0] as f32, phi[1] as f32) {
                    [0.0, f64::from(row[1]), 1.0]
                } else {
                    [f64::from(row[0]), 0.0, 1.0]
                };
                let jac = [scale * dv[0], scale * dv[1], scale * dv[2]];
                accumulate(jtj, jtr, &jac, f64::from(y) - f64::from(f));
            }
        },
        |new, prev| {
            vec![
                project(new[0], prev[0]),
                project(new[1], prev[1]),
                project_bias(new[2], prev[2]),
            ]
        },
    );
    let z2: Vec<f32> = cache
        .iter()
        .zip(fit.zs)
        .map(|(row, &z)| shifted(&phi, row, z))
        .collect();
    let theta2 = fit_chain(theta1, fit.fixed, fit.xs, &z2, fit.ys, fit.max_iterations);
    let sse2 = sse(&theta2, fit.xs, &z2, fit.ys);
    if sse2 >= fit.sse1 {
        return Ok(());
    }
    summary.sse_clamp = Some(summary.sse_clamp.map_or(sse2, |b| b.min(sse2)));
    let mut cand = c.clone();
    write_theta(&mut cand, fit.chain, &theta2);
    cand.synapses[i1].weight = phi[0];
    cand.synapses[i2].weight = phi[1];
    cand.neurons[clamp.neuron].bias = phi[2];
    let id = short_id(format!(
        "{}|{}|{}|clamp|{}|{theta2:?}|{phi:?}",
        fit.checksum, fit.output, fit.corpus_identity, clamp.uuid
    ));
    let notes = vec![
        "step=clamp".into(),
        format!("clamp={}", clamp.uuid),
        format!(
            "squash={}",
            if squash == SquashType::Minimum {
                "MINIMUM"
            } else {
                "MAXIMUM"
            }
        ),
        format!("links={}", fit.chain.links.len()),
        format!("rows={}", fit.rows),
        format!("corpus={}", fit.corpus_identity),
    ];
    fit.offer(cand, id, "clamp", sse2, notes, candidates, discarded);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tally(rows: &[[f32; 2]]) -> Result<Branch, String> {
        let mut t = SignTally::default();
        for r in rows {
            t.add_row(&[1.0, -0.5], r);
        }
        t.verdict()
    }

    #[test]
    fn the_sign_tally_names_the_branch_every_row_takes() {
        // 1.0*a - 0.5*b: 1.5, 0.5 are positive; -1.5, -0.5 are negative.
        assert_eq!(tally(&[[2.0, 1.0], [1.0, 1.0]]), Ok(Branch::Positive));
        assert_eq!(tally(&[[-1.0, 1.0], [0.0, 1.0]]), Ok(Branch::Negative));
    }

    #[test]
    fn the_sign_tally_refuses_mixed_rows_and_a_zero_condition() {
        let changes = Err("the IF condition changes sign on the cached rows".to_string());
        assert_eq!(tally(&[[2.0, 1.0], [-1.0, 1.0]]), changes);
        // Exactly zero is inside the tolerance: neither sign.
        assert_eq!(tally(&[[0.5, 1.0]]), changes);
    }

    #[test]
    fn the_sign_tally_refuses_a_non_finite_term() {
        let mut t = SignTally::default();
        t.add_row(&[1.0], &[f32::INFINITY]);
        assert_eq!(
            t.verdict(),
            Err("a condition term is not finite on the cached rows".to_string())
        );
    }
}
