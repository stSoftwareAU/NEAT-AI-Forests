//! The taken branch of readout-only constant `IF`s (Issue #163).
//!
//! A neuron whose only job is to feed the readout `IF` can itself be an `IF`
//! over an observed input and constants: a condition of one raw input plus one
//! constant, and a positive and a negative branch that are each one constant.
//! Per row only one of its two branch weights moves its activation, so only the
//! branch that row takes carries any gradient. This step moves those two
//! weights by one gradient step with an exact line search, scaled by the
//! outward weights that the readout `IF`'s live branch owns, and leaves the
//! outgoing synapses, the condition weights and the bias alone.
//!
//! The `IF` formula is first checked, row by row, against the compiled
//! network. A single mismatch (a `NaN`, say) drops that `IF` and no other.

use neat_core::{SquashType, apply_limit_range};

use super::live::Branch;
use super::{Fit, ReadoutSummary, column_of, input_index, project, squash_of};
use crate::candidates::Candidate;

/// A readout-only constant `IF`.
pub(super) struct TakenIf {
    uuid: String,
    /// Activation columns: the observed input, the condition constant, the
    /// positive-branch constant, the negative-branch constant and the `IF`.
    columns: [usize; 5],
    /// Synapse indices of the positive and negative branch weights.
    branch_synapses: [usize; 2],
    /// Weights: observed condition, constant condition, positive, negative.
    weights: [f64; 4],
    bias: f64,
    /// `(weight, role)` of each outward synapse into the readout `IF`.
    outward: Vec<(f64, Option<String>)>,
}

/// Every readout-only constant `IF`, whatever branch the readout `IF` takes.
pub(super) fn find(fit: &Fit) -> Vec<TakenIf> {
    let c = fit.creature;
    let readout = fit.chain.if_neuron;
    let readout_uuid = c.neurons[readout].uuid.as_str();
    let is_constant = |uuid: &str| {
        c.neurons
            .iter()
            .any(|n| n.uuid == uuid && n.neuron_type == "constant")
    };
    let mut found = Vec::new();
    for (ni, n) in c.neurons.iter().enumerate() {
        if ni == readout
            || n.neuron_type == "constant"
            || squash_of(c, ni) != Some(SquashType::If)
            || !n.bias.is_finite()
        {
            continue;
        }
        let outward: Vec<_> = c
            .synapses
            .iter()
            .filter(|s| s.from_uuid == n.uuid)
            .collect();
        if outward.is_empty()
            || outward.iter().any(|s| {
                s.to_uuid != readout_uuid || s.synapse_type.as_deref() == Some("condition")
            })
        {
            continue;
        }
        let inward: Vec<(usize, _)> = c
            .synapses
            .iter()
            .enumerate()
            .filter(|(_, s)| s.to_uuid == n.uuid)
            .collect();
        if inward.len() != 4 || inward.iter().any(|(_, s)| !s.weight.is_finite()) {
            continue;
        }
        let of_role = |role: &str| -> Vec<&(usize, _)> {
            inward
                .iter()
                .filter(|(_, s)| s.synapse_type.as_deref() == Some(role))
                .collect()
        };
        let (cond, pos, neg) = (
            of_role("condition"),
            of_role("positive"),
            of_role("negative"),
        );
        let ([a, b], [p], [q]) = (&cond[..], &pos[..], &neg[..]) else {
            continue;
        };
        let (obs, cc) = if input_index(c, &a.1.from_uuid).is_some() && is_constant(&b.1.from_uuid) {
            (a, b)
        } else if input_index(c, &b.1.from_uuid).is_some() && is_constant(&a.1.from_uuid) {
            (b, a)
        } else {
            continue;
        };
        if !is_constant(&p.1.from_uuid)
            || !is_constant(&q.1.from_uuid)
            || p.1.weight == 0.0
            || q.1.weight == 0.0
        {
            continue;
        }
        let cols = [
            column_of(c, &obs.1.from_uuid),
            column_of(c, &cc.1.from_uuid),
            column_of(c, &p.1.from_uuid),
            column_of(c, &q.1.from_uuid),
        ];
        let [Some(o), Some(k), Some(pc), Some(nc)] = cols else {
            continue;
        };
        found.push(TakenIf {
            uuid: n.uuid.clone(),
            columns: [o, k, pc, nc, c.input + ni],
            branch_synapses: [p.0, q.0],
            weights: [obs.1.weight, cc.1.weight, p.1.weight, q.1.weight],
            bias: n.bias,
            outward: outward
                .iter()
                .map(|s| (s.weight, s.synapse_type.clone()))
                .collect(),
        });
    }
    found
}

/// What the `IF` computes on one row, as the network's `f32`, and whether the
/// positive branch is taken.
fn evaluate(t: &TakenIf, row: &[f32]) -> (f32, bool) {
    let cond = row[0] * t.weights[0] as f32 + row[1] * t.weights[1] as f32;
    let positive = cond > 0.0;
    let sum = if positive {
        row[2] * t.weights[2] as f32
    } else {
        row[3] * t.weights[3] as f32
    };
    (
        apply_limit_range(SquashType::If, sum + t.bias as f32),
        positive,
    )
}

/// One verified `IF`: its factor and its two parameters' gradient.
struct Live<'a> {
    iff: &'a TakenIf,
    factor: f64,
    g: [f64; 2],
}

/// Offer the taken-branch step on the readout `IF`'s live `branch`.
pub(super) fn taken_step(
    fit: &Fit,
    found: &[TakenIf],
    branch: Branch,
    summary: &mut ReadoutSummary,
    candidates: &mut Vec<Candidate>,
    discarded: &mut Vec<(String, String)>,
) -> Result<(), String> {
    let mut ifs: Vec<(&TakenIf, f64)> = Vec::new();
    for t in found {
        let factor: f64 = t
            .outward
            .iter()
            .filter(|(_, role)| branch.owns(role.as_deref()))
            .map(|(w, _)| w)
            .sum();
        if factor != 0.0 && factor.is_finite() {
            ifs.push((t, factor));
        }
    }
    summary.taken_ifs = ifs.len();
    if ifs.is_empty() {
        return Ok(());
    }
    let columns: Vec<usize> = ifs.iter().flat_map(|(t, _)| t.columns).collect();
    let width = columns.len();
    let (w, dzs) = fit.residual_weights();

    // Scan 1: check the formula and accumulate the gradient.
    let mut grads = vec![[0.0f64; 2]; ifs.len()];
    let mut max_error = vec![None::<f64>; ifs.len()];
    fit.corpus.scan(&columns, |first, block| {
        for (j, r) in block.chunks_exact(width + 1).enumerate() {
            for (k, (t, factor)) in ifs.iter().enumerate() {
                let row = &r[5 * k..5 * k + 5];
                let (v, positive) = evaluate(t, row);
                let act = row[4];
                if row[..4].iter().any(|x| x.is_nan()) || v.is_nan() || act.is_nan() || v != act {
                    let d = f64::from((v - act).abs());
                    let d = if d.is_nan() { f64::INFINITY } else { d };
                    max_error[k] = Some(max_error[k].map_or(d, |m| m.max(d)));
                    continue;
                }
                let wr = w[first + j];
                if positive {
                    grads[k][0] -= 2.0 * wr * factor * f64::from(row[2]);
                } else {
                    grads[k][1] -= 2.0 * wr * factor * f64::from(row[3]);
                }
            }
        }
        Ok(())
    })?;
    let mut verified: Vec<Live> = Vec::new();
    for (k, (t, factor)) in ifs.iter().enumerate() {
        let frozen = t
            .branch_synapses
            .map(|i| fit.creature.synapses[i].is_frozen());
        if max_error[k].is_none() {
            // A frozen branch synapse must not move: no gradient for it.
            for (g, f) in grads[k].iter_mut().zip(frozen) {
                if f {
                    *g = 0.0;
                }
            }
            if frozen == [true, true] {
                continue;
            }
        }
        match max_error[k] {
            Some(e) => summary.taken_skipped.push(format!(
                "IF {}: the taken-branch formula does not match the compiled network (max abs error {e})",
                t.uuid
            )),
            None => verified.push(Live {
                iff: t,
                factor: *factor,
                g: grads[k],
            }),
        }
    }
    if verified.is_empty() {
        return Ok(());
    }

    // Scan 2: the per-row change in the readout per unit step.
    let columns: Vec<usize> = verified.iter().flat_map(|l| l.iff.columns).collect();
    let width = columns.len();
    let mut q = vec![0.0f64; fit.rows];
    fit.corpus.scan(&columns, |first, block| {
        for (j, r) in block.chunks_exact(width + 1).enumerate() {
            q[first + j] = verified
                .iter()
                .enumerate()
                .map(|(k, l)| {
                    let row = &r[5 * k..5 * k + 5];
                    let (_, positive) = evaluate(l.iff, row);
                    if positive {
                        l.g[0] * l.factor * f64::from(row[2])
                    } else {
                        l.g[1] * l.factor * f64::from(row[3])
                    }
                })
                .sum();
        }
        Ok(())
    })?;

    let old: Vec<f64> = verified
        .iter()
        .flat_map(|l| [l.iff.weights[2], l.iff.weights[3]])
        .collect();
    let g: Vec<f64> = verified.iter().flat_map(|l| l.g).collect();
    let valid = |eta: f64, g: &[f64]| {
        old.iter().zip(g).all(|(&w, &gs)| {
            let n = w - eta * gs;
            project(n, w) == n
        })
    };
    let search = fit.line_search(g, q, &dzs, &valid);
    let Some(step) = search.step else {
        if search.refused {
            discarded.push((
                format!(
                    "{} (readout taken)",
                    super::short_id(format!(
                        "{}|{}|{}|taken|refused",
                        fit.checksum, fit.output, fit.corpus_identity
                    ))
                ),
                "no step kept every taken-branch weight finite, inside ±1e6 and off zero".into(),
            ));
        }
        return Ok(());
    };
    let edits: Vec<(usize, f64)> = verified
        .iter()
        .flat_map(|l| l.iff.branch_synapses)
        .zip(old.iter().zip(&step.g))
        .filter(|&(i, _)| !fit.creature.synapses[i].is_frozen())
        .map(|(i, (w, g))| (i, w - step.eta * g))
        .collect();
    let head = vec![
        "step=taken".into(),
        format!("branch={}", branch.name()),
        format!("ifs={}", verified.len()),
    ];
    summary.sse_taken = Some(fit.offer_step("taken", head, &step, &edits, candidates, discarded));
    Ok(())
}
