//! The readout pass (Issue #158): refit the `MINIMUM` clamp chain, and equal
//! `IF` pairs, ahead of the grafts.
//!
//! Production prediction is a chain of two-input untyped `MINIMUM` clamps of
//! one input (`input-183`) and one `IF` activation.
//! `resolve_anchor` (in `crate::graft`) walks past those clamps to the `IF`,
//! and the leaf refit zeroes the rows where a clamp binds, so nothing ever retunes
//! the chain's own weights and biases. This pass does. It also takes one
//! shared step on equal positive/negative `IF` pairs (the same source feeding
//! the `IF` with the same weight on both branches), which moves the `IF`
//! output by the same amount whichever branch fires.
//!
//! Issue #161 adds two steps on the `IF`'s live branch (see the `live` child
//! module). Where the `IF` feeds only the chain and its condition has the same
//! sign on every cached row, only one of its branches ever fires, so the
//! synapses on that branch (other than equal pairs, which stay equal) take a
//! one-sided step, and a `MINIMUM`/`MAXIMUM` clamp of one raw input and one
//! computed source that feeds that branch has
//! its two inbound weights and bias refitted. Where the condition changes
//! sign, neither step is offered.
//!
//! Issue #163 adds a third step on the same live branch (see the `taken` child
//! module): a readout-only constant `IF` (an observed-input-and-constant
//! condition, a constant on each branch, and outward synapses only into the
//! readout `IF`) has the two branch weights its rows actually take refitted,
//! scaled by the outward weights the live branch owns.
//!
//! Issue #164 adds a dead-branch step (see the `dead` child module) that runs
//! whether or not a chain exists: an `IF` whose condition keeps one sign on
//! every record of a full (unsampled) corpus is flattened through neat-core's
//! `flatten_corpus_decided_ifs` to the identity sum of the branch that fires,
//! and the neurons that only fed the dead branch go with it. That step removes
//! neurons and synapses, and is offered only when the flattened creature's
//! outputs match the original's bit for bit on every record.
//!
//! Every other step only overwrites existing weights and biases: no neuron or
//! synapse is added, removed or reordered. Every candidate is judged by the
//! run's ordinary full-corpus scorer gate, like a refit; the least-squares
//! work here only proposes.
//!
//! The chain is fitted against a cached `(x, z, y)` triple per row (the
//! clamped input, the `IF` activation and the target) with a nested-min
//! formula that is first checked, row by row, to reproduce the compiled
//! network exactly. A single mismatch (for example a `NaN` input, which the
//! network's `MINIMUM` skips) skips the pass rather than fitting a model that
//! disagrees with the network.

use std::collections::HashMap;
use std::path::Path;

use neat_core::training_data::TrainingDataConfig;
use neat_core::{CreatureExport, SquashType, apply_limit_range, compile_creature};

use crate::candidates::Candidate;
use crate::corpus::for_each_chunk;
use crate::graft::{gate_candidate, output_uuid, resolve_anchor};
use crate::patch::{Node, Patch, Provenance};

mod dead;
mod live;
mod taken;

/// Default records the readout pass fits on (`0` = the whole corpus).
pub const DEFAULT_READOUT_RECORDS: u64 = 0;

/// Strategy label carried by every readout candidate's placeholder patch.
pub const READOUT_STRATEGY: &str = "readout";

/// The bound this pass keeps every weight and bias inside. Validation only
/// demands finite values; a fit that runs away is pulled back to here.
pub const WEIGHT_LIMIT: f64 = 1e6;

/// Most `MINIMUM` links the chain walk follows.
const MAX_LINKS: usize = 8;

/// Controls for one readout pass.
#[derive(Debug, Clone)]
pub struct ReadoutControls {
    /// Corpus rows fitted on (stride-sampled; 0 = all).
    pub records: u64,
    /// Worker threads for the corpus scans.
    pub threads: usize,
    /// Levenberg-Marquardt outer iteration cap.
    pub max_iterations: usize,
}

/// What a readout pass looked at.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReadoutSummary {
    /// Links in the `MINIMUM` chain.
    pub links: usize,
    /// Equal positive/negative `IF` pairs found.
    pub pairs: usize,
    /// Rows fitted on.
    pub rows: usize,
    /// Why the pass did nothing, if it did nothing.
    pub skipped: Option<String>,
    /// Sum of squared errors of the incumbent on the rows.
    pub sse_before: f64,
    /// Sum of squared errors after the chain refit.
    pub sse_chain: Option<f64>,
    /// Sum of squared errors after the pair step and a second chain refit.
    pub sse_pairs: Option<f64>,
    /// The `IF` branch every cached row takes (`positive` or `negative`), when
    /// it could be established.
    pub live_branch: Option<String>,
    /// Why the live branch could not be established, so the one-sided and clamp
    /// steps were skipped.
    pub branch_skipped: Option<String>,
    /// Live-branch synapses into the `IF` that the one-sided step moves (equal
    /// pairs excluded).
    pub one_sided: usize,
    /// Sum of squared errors after the one-sided step and a second chain refit.
    pub sse_one_sided: Option<f64>,
    /// Live-branch `MINIMUM`/`MAXIMUM` clamps the pass recognised.
    pub clamps: usize,
    /// One reason per recognised clamp that was not refitted.
    pub clamp_skipped: Vec<String>,
    /// Best sum of squared errors after a clamp refit and a second chain refit.
    pub sse_clamp: Option<f64>,
    /// Readout-only constant `IF`s whose taken branch feeds the live branch
    /// (Issue #163).
    pub taken_ifs: usize,
    /// One reason per such `IF` whose taken-branch formula did not match the
    /// compiled network.
    pub taken_skipped: Vec<String>,
    /// Sum of squared errors after the taken-branch step and a second chain
    /// refit.
    pub sse_taken: Option<f64>,
    /// `IF`s flattened to their live branch because their condition keeps one
    /// sign on every record (Issue #164).
    pub dead_ifs: usize,
    /// Why the dead-branch step refused. Every `IF` whose condition changes
    /// sign shares one entry ("N IF(s) change sign ..."); each other refusal
    /// gets one entry per `IF`. A step that could not run at all (for example
    /// on a sampled corpus) records a single reason.
    pub dead_skipped: Vec<String>,
    /// Neurons the dead-branch candidate removes.
    pub dead_neurons_removed: usize,
    /// Synapses the dead-branch candidate removes.
    pub dead_synapses_removed: usize,
}

/// What [`readout_candidates`] returns.
#[derive(Debug, Clone)]
pub struct ReadoutBatch {
    /// Candidates that cleared the gate.
    pub candidates: Vec<Candidate>,
    /// `(id, reason)` for each one that did not.
    pub discarded: Vec<(String, String)>,
    /// What the pass looked at.
    pub summary: ReadoutSummary,
}

/// One `MINIMUM` link of the chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChainLink {
    /// Index of the link's neuron in `creature.neurons`.
    pub neuron: usize,
    /// Index of the synapse carrying the clamped input into the link.
    pub input_synapse: usize,
    /// Index of the synapse carrying the inner neuron into the link.
    pub inner_synapse: usize,
}

/// The `MINIMUM` readout chain between an output and its `IF`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadoutChain {
    /// The clamped input `k` (`input-k`).
    pub input: usize,
    /// Links, innermost first; the last is the output neuron.
    pub links: Vec<ChainLink>,
    /// Index of the `IF` neuron in `creature.neurons`.
    pub if_neuron: usize,
    /// `true` when the `IF` feeds nothing but the innermost link.
    pub if_feeds_chain_only: bool,
}

/// `true` for a candidate [`readout_candidates`] built.
pub fn is_readout(candidate: &Candidate) -> bool {
    is_readout_patch(&candidate.patch)
}

/// `true` for the placeholder patch a readout candidate carries.
pub fn is_readout_patch(patch: &Patch) -> bool {
    matches!(patch.root, Node::Leaf { .. }) && patch.provenance.strategy == READOUT_STRATEGY
}

fn squash_of(creature: &CreatureExport, neuron: usize) -> Option<SquashType> {
    let name = creature.neurons[neuron]
        .squash
        .as_deref()
        .unwrap_or("IDENTITY");
    neat_core::parse_squash_name(name).ok()
}

/// The `input-k` index a uuid names, when it is a creature input rather than a
/// neuron.
fn input_index(creature: &CreatureExport, uuid: &str) -> Option<usize> {
    let k: usize = uuid.strip_prefix("input-")?.parse().ok()?;
    (k < creature.input && !creature.neurons.iter().any(|n| n.uuid == uuid)).then_some(k)
}

/// Find the `MINIMUM` chain that ends at `output` and the `IF` it reads.
pub fn find_chain(creature: &CreatureExport, output: usize) -> Option<ReadoutChain> {
    let out_uuid = output_uuid(creature, output).ok()?;
    let index: HashMap<&str, usize> = creature
        .neurons
        .iter()
        .enumerate()
        .map(|(i, n)| (n.uuid.as_str(), i))
        .collect();
    let mut outer_first: Vec<ChainLink> = Vec::new();
    let mut input: Option<usize> = None;
    let mut if_neuron = None;
    let mut current = *index.get(out_uuid.as_str())?;
    for depth in 0..MAX_LINKS {
        if squash_of(creature, current)? != SquashType::Minimum {
            return None;
        }
        let uuid = creature.neurons[current].uuid.as_str();
        if depth > 0
            && creature
                .synapses
                .iter()
                .filter(|s| s.from_uuid == uuid)
                .count()
                != 1
        {
            return None;
        }
        let inward: Vec<(usize, &neat_core::SynapseExport)> = creature
            .synapses
            .iter()
            .enumerate()
            .filter(|(_, s)| s.to_uuid == uuid)
            .collect();
        if inward.len() != 2 || inward.iter().any(|(_, s)| s.synapse_type.is_some()) {
            return None;
        }
        let from_input: Vec<_> = inward
            .iter()
            .filter_map(|&(i, s)| input_index(creature, &s.from_uuid).map(|k| (i, k)))
            .collect();
        let [(input_synapse, k)] = from_input[..] else {
            return None;
        };
        if *input.get_or_insert(k) != k {
            return None;
        }
        let (inner_synapse, inner_edge) = *inward.iter().find(|(i, _)| *i != input_synapse)?;
        let inner = *index.get(inner_edge.from_uuid.as_str())?;
        if creature.neurons[inner].neuron_type == "constant" {
            return None;
        }
        outer_first.push(ChainLink {
            neuron: current,
            input_synapse,
            inner_synapse,
        });
        match squash_of(creature, inner)? {
            SquashType::Minimum => current = inner,
            SquashType::If => {
                if_neuron = Some(inner);
                break;
            }
            _ => return None,
        }
    }
    let if_neuron = if_neuron?;
    let anchor = resolve_anchor(creature, &out_uuid).ok()?;
    if anchor.uuid != creature.neurons[if_neuron].uuid {
        return None;
    }
    let if_uuid = creature.neurons[if_neuron].uuid.as_str();
    let if_feeds_chain_only = creature
        .synapses
        .iter()
        .filter(|s| s.from_uuid == if_uuid)
        .count()
        == 1;
    outer_first.reverse();
    Some(ReadoutChain {
        input: input?,
        links: outer_first,
        if_neuron,
        if_feeds_chain_only,
    })
}

/// Chain parameters `[a, b, c]` per link, innermost first: the input synapse's
/// weight, the inner synapse's weight and the link neuron's bias.
fn read_theta(creature: &CreatureExport, chain: &ReadoutChain) -> Vec<f64> {
    chain
        .links
        .iter()
        .flat_map(|l| {
            [
                creature.synapses[l.input_synapse].weight,
                creature.synapses[l.inner_synapse].weight,
                creature.neurons[l.neuron].bias,
            ]
        })
        .collect()
}

/// Which of [`read_theta`]'s parameters are frozen synapses and must not move.
/// Core does not freeze a bias, so the `c` of every link is always free.
fn frozen_theta(creature: &CreatureExport, chain: &ReadoutChain) -> Vec<bool> {
    chain
        .links
        .iter()
        .flat_map(|l| {
            [
                creature.synapses[l.input_synapse].is_frozen(),
                creature.synapses[l.inner_synapse].is_frozen(),
                false,
            ]
        })
        .collect()
}

fn write_theta(creature: &mut CreatureExport, chain: &ReadoutChain, theta: &[f64]) {
    for (k, l) in chain.links.iter().enumerate() {
        creature.synapses[l.input_synapse].weight = theta[3 * k];
        creature.synapses[l.inner_synapse].weight = theta[3 * k + 1];
        creature.neurons[l.neuron].bias = theta[3 * k + 2];
    }
}

fn to_f32(theta: &[f64]) -> Vec<f32> {
    theta.iter().map(|&v| v as f32).collect()
}

/// The chain as the network computes it: per link, the smaller of
/// `x·a` and `m·b`, plus the bias, limited to the `MINIMUM` range.
///
/// A `NaN` `x` is deliberately not reproduced (the network's `MINIMUM` skips
/// a `NaN` term); the exactness check refuses such corpora.
fn chain_eval(theta32: &[f32], x: f32, z: f32) -> f32 {
    let mut m = z;
    for p in theta32.chunks(3) {
        let u = x * p[0];
        let v = m * p[1];
        let lo = if v < u { v } else { u };
        m = apply_limit_range(SquashType::Minimum, lo + p[2]);
    }
    m
}

/// [`chain_eval`] with `∂f/∂θ` written into `grad` and `∂f/∂z` returned.
fn chain_forward_into(theta: &[f64], x: f32, z: f32, grad: &mut [f64]) -> (f32, f64) {
    grad.iter_mut().for_each(|g| *g = 0.0);
    let mut m = z;
    let mut dz = 1.0f64;
    for (k, p) in theta.chunks(3).enumerate() {
        let (a, b, c) = (p[0] as f32, p[1] as f32, p[2] as f32);
        let u = x * a;
        let v = m * b;
        if v < u {
            for g in grad.iter_mut() {
                *g *= p[1];
            }
            grad[3 * k + 1] = f64::from(m);
            dz *= p[1];
        } else {
            grad.iter_mut().for_each(|g| *g = 0.0);
            grad[3 * k] = f64::from(x);
            dz = 0.0;
        }
        grad[3 * k + 2] = 1.0;
        let lo = if v < u { v } else { u };
        m = apply_limit_range(SquashType::Minimum, lo + c);
    }
    (m, dz)
}

/// The chain's value and its derivatives with respect to every parameter and
/// to the `IF` activation `z`.
#[cfg(test)]
fn chain_forward(theta: &[f64], x: f32, z: f32) -> (f32, Vec<f64>, f64) {
    let mut grad = vec![0.0; theta.len()];
    let (f, dz) = chain_forward_into(theta, x, z, &mut grad);
    (f, grad, dz)
}

fn sse(theta: &[f64], x: &[f32], z: &[f32], y: &[f32]) -> f64 {
    let t = to_f32(theta);
    x.iter()
        .zip(z)
        .zip(y)
        .map(|((&x, &z), &y)| {
            let e = f64::from(y) - f64::from(chain_eval(&t, x, z));
            e * e
        })
        .sum()
}

/// Keep a weight finite, inside [`WEIGHT_LIMIT`] and never exactly zero as the
/// network reads it (a zero weight would make the synapse inert and the
/// derivative blind to it).
fn project(new: f64, prev: f64) -> f64 {
    if !new.is_finite() {
        return prev;
    }
    let w = new.clamp(-WEIGHT_LIMIT, WEIGHT_LIMIT);
    if (w as f32) == 0.0 {
        if prev < 0.0 { -1e-6 } else { 1e-6 }
    } else {
        w
    }
}

fn project_bias(new: f64, prev: f64) -> f64 {
    if new.is_finite() {
        new.clamp(-WEIGHT_LIMIT, WEIGHT_LIMIT)
    } else {
        prev
    }
}

fn project_theta(new: &[f64], prev: &[f64]) -> Vec<f64> {
    new.iter()
        .zip(prev)
        .enumerate()
        .map(|(i, (&n, &p))| {
            if i % 3 == 2 {
                project_bias(n, p)
            } else {
                project(n, p)
            }
        })
        .collect()
}

/// Solve `A δ = b` by Gaussian elimination with partial pivoting.
fn solve_dense(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let pivot = (col..n).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[pivot][col].abs() < 1e-300 || !a[pivot][col].is_finite() {
            return None;
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in col + 1..n {
            let f = a[row][col] / a[col][col];
            if f != 0.0 {
                let pivot_row = a[col].clone();
                for (target, p) in a[row].iter_mut().zip(&pivot_row).skip(col) {
                    *target -= f * p;
                }
                b[row] -= f * b[col];
            }
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let tail: f64 = (row + 1..n).map(|k| a[row][k] * x[k]).sum();
        x[row] = (b[row] - tail) / a[row][row];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// Add one row's contribution to the normal equations `JᵀJ` and `Jᵀr`.
fn accumulate(jtj: &mut [Vec<f64>], jtr: &mut [f64], jac: &[f64], r: f64) {
    for i in 0..jac.len() {
        if jac[i] == 0.0 {
            continue;
        }
        jtr[i] += jac[i] * r;
        for j in 0..jac.len() {
            jtj[i][j] += jac[i] * jac[j];
        }
    }
}

/// Levenberg-Marquardt over any parameter vector. `sse_of` is the exact
/// objective, `normal_equations` fills a zeroed `JᵀJ` and `Jᵀr` at a point, and
/// `project` pulls a stepped point back inside the bounds. A step is kept only
/// when the exact SSE falls. A `fixed` parameter never moves: its row and column
/// of `JᵀJ` and its `Jᵀr` are zeroed and its value is copied back bit for bit.
fn lm_fit(
    theta0: &[f64],
    fixed: &[bool],
    max_iterations: usize,
    sse_of: impl Fn(&[f64]) -> f64,
    mut normal_equations: impl FnMut(&[f64], &mut Vec<Vec<f64>>, &mut Vec<f64>),
    project: impl Fn(&[f64], &[f64]) -> Vec<f64>,
) -> Vec<f64> {
    let p = theta0.len();
    let mut theta = theta0.to_vec();
    let mut current = sse_of(&theta);
    let mut lambda = 1e-3f64;
    for _ in 0..max_iterations {
        if current.is_nan() || current <= 0.0 || !current.is_finite() {
            break;
        }
        let mut jtj = vec![vec![0.0; p]; p];
        let mut jtr = vec![0.0; p];
        normal_equations(&theta, &mut jtj, &mut jtr);
        for i in (0..p).filter(|&i| fixed[i]) {
            jtj[i].iter_mut().for_each(|v| *v = 0.0);
            jtj.iter_mut().for_each(|row| row[i] = 0.0);
            jtr[i] = 0.0;
        }
        let max_diag = (0..p).map(|i| jtj[i][i]).fold(0.0, f64::max).max(1e-12);
        let mut improved = None;
        while lambda <= 1e12 {
            let mut a = jtj.clone();
            for i in 0..p {
                a[i][i] += lambda * jtj[i][i] + 1e-12 * max_diag;
            }
            if let Some(delta) = solve_dense(a, jtr.clone()) {
                let stepped: Vec<f64> = theta.iter().zip(&delta).map(|(t, d)| t + d).collect();
                let mut cand = project(&stepped, &theta);
                for i in (0..p).filter(|&i| fixed[i]) {
                    cand[i] = theta[i];
                }
                let s = sse_of(&cand);
                if s < current {
                    improved = Some((cand, s));
                    break;
                }
            }
            lambda *= 10.0;
        }
        let Some((cand, s)) = improved else { break };
        let relative = (current - s) / current;
        theta = cand;
        current = s;
        lambda = (lambda / 10.0).max(1e-12);
        if relative < 1e-12 {
            break;
        }
    }
    theta
}

/// Levenberg-Marquardt on the chain's SSE.
fn fit_chain(
    theta0: &[f64],
    fixed: &[bool],
    x: &[f32],
    z: &[f32],
    y: &[f32],
    max_iterations: usize,
) -> Vec<f64> {
    let mut grad = vec![0.0; theta0.len()];
    lm_fit(
        theta0,
        fixed,
        max_iterations,
        |theta| sse(theta, x, z, y),
        |theta, jtj, jtr| {
            for ((&x, &z), &y) in x.iter().zip(z).zip(y) {
                let (f, _) = chain_forward_into(theta, x, z, &mut grad);
                accumulate(jtj, jtr, &grad, f64::from(y) - f64::from(f));
            }
        },
        project_theta,
    )
}

/// Stream the corpus and hand `on_rows` the kept rows of each chunk: for every
/// kept record, the activations at `columns` followed by the target for
/// `output`. Returns the number of kept rows.
#[allow(clippy::too_many_arguments)]
fn scan<F>(
    creature: &CreatureExport,
    output: usize,
    training_dir: &Path,
    chunk_records: usize,
    threads: usize,
    stride: usize,
    columns: &[usize],
    mut on_rows: F,
) -> Result<usize, String>
where
    F: FnMut(usize, &[f32]) -> Result<(), String>,
{
    let template = compile_creature(creature).map_err(|e| e.to_string())?;
    let config = TrainingDataConfig::new(creature.input, creature.output);
    let (inputs, outputs) = (creature.input, creature.output);
    let width = columns.len() + 1;
    let stride = stride.max(1);
    let threads = threads.max(1);
    let mut kept_total = 0usize;
    for_each_chunk(training_dir, &config, chunk_records, |chunk| {
        let first = chunk.first_index as usize;
        let kept: Vec<usize> = (0..chunk.records)
            .filter(|r| (first + r).is_multiple_of(stride))
            .collect();
        if kept.is_empty() {
            return Ok(());
        }
        let mut rows = vec![0f32; kept.len() * width];
        let per = kept.len().div_ceil(threads).max(1);
        let (chunk_inputs, chunk_targets) = (chunk.inputs, chunk.targets);
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (t, part) in rows.chunks_mut(per * width).enumerate() {
                let mine = &kept[t * per..];
                let mut net = template.clone();
                handles.push(scope.spawn(move || {
                    for (slot, &r) in part.chunks_mut(width).zip(mine) {
                        net.activate(&chunk_inputs[r * inputs..(r + 1) * inputs], outputs);
                        let acts = net.activations();
                        for (c, &col) in columns.iter().enumerate() {
                            slot[c] = acts[col];
                        }
                        slot[width - 1] = chunk_targets[r * outputs + output];
                    }
                }));
            }
            for h in handles {
                h.join()
                    .map_err(|_| "readout worker panicked".to_string())?;
            }
            Ok::<(), String>(())
        })?;
        on_rows(kept_total, &rows)?;
        kept_total += kept.len();
        Ok(())
    })?;
    Ok(kept_total)
}

/// An `IF` source that feeds both branches with the same weight.
#[derive(Debug, Clone, PartialEq, Eq)]
struct EqualPair {
    /// Activation index of the source.
    source: usize,
    /// Synapse index of the positive-branch edge.
    positive: usize,
    /// Synapse index of the negative-branch edge.
    negative: usize,
}

/// The activation column of a source uuid: `k` for `input-k`, otherwise the
/// creature's input count plus the neuron's position.
fn column_of(creature: &CreatureExport, uuid: &str) -> Option<usize> {
    input_index(creature, uuid).or_else(|| {
        creature
            .neurons
            .iter()
            .position(|n| n.uuid == uuid)
            .map(|pos| creature.input + pos)
    })
}

fn equal_pairs(creature: &CreatureExport, if_neuron: usize) -> Vec<EqualPair> {
    let if_uuid = creature.neurons[if_neuron].uuid.as_str();
    let mut used: Vec<usize> = Vec::new();
    let mut seen: Vec<&str> = Vec::new();
    let mut pairs = Vec::new();
    for (pi, p) in creature.synapses.iter().enumerate() {
        if p.to_uuid != if_uuid || p.synapse_type.as_deref() != Some("positive") || p.weight == 0.0
        {
            continue;
        }
        if seen.contains(&p.from_uuid.as_str()) {
            continue;
        }
        let Some(ni) = creature.synapses.iter().enumerate().find_map(|(ni, n)| {
            (n.to_uuid == if_uuid
                && n.synapse_type.as_deref() == Some("negative")
                && n.from_uuid == p.from_uuid
                && n.weight == p.weight
                && !used.contains(&ni))
            .then_some(ni)
        }) else {
            continue;
        };
        let Some(source) = column_of(creature, &p.from_uuid) else {
            continue;
        };
        used.push(ni);
        seen.push(p.from_uuid.as_str());
        pairs.push(EqualPair {
            source,
            positive: pi,
            negative: ni,
        });
    }
    pairs
}

fn placeholder(
    creature: CreatureExport,
    id: String,
    output: usize,
    checksum: &str,
    gain: f64,
    rows: usize,
    notes: Vec<String>,
) -> Candidate {
    Candidate {
        id,
        patch: Patch::new(
            output,
            Node::leaf(0.0),
            Provenance {
                strategy: READOUT_STRATEGY.into(),
                backend: "cpu-lm".into(),
                predicted_gain: gain,
                affected_records: rows as u64,
                search_records: rows as u64,
                incumbent_checksum: checksum.to_string(),
                seed: None,
                quantise: None,
                notes,
            },
        ),
        combo: Vec::new(),
        creature,
        added_uuids: vec![Vec::new()],
    }
}

fn short_id(text: String) -> String {
    crate::incumbent::sha256_hex(text.as_bytes())[..16].to_string()
}

fn skipped(
    mut summary: ReadoutSummary,
    why: String,
    candidates: Vec<Candidate>,
    discarded: Vec<(String, String)>,
) -> ReadoutBatch {
    summary.skipped = Some(why);
    ReadoutBatch {
        candidates,
        discarded,
        summary,
    }
}

/// Readout candidates for `output`: a refit of the `MINIMUM` chain's weights
/// and biases, where equal `IF` pairs exist a shared step on them and, where
/// the `IF` condition keeps one sign on every cached row, a one-sided step on
/// the live branch's other synapses, a refit of each live `MINIMUM` or
/// `MAXIMUM` clamp feeding it (Issue #161) and a step on the taken-branch
/// weights of each readout-only constant `IF` (Issue #163). Each is followed by
/// a second chain refit. Ahead of all of them, and with or without a chain, a
/// dead-branch candidate flattens every `IF` whose condition keeps one sign on
/// every record of an unsampled corpus (Issue #164); it removes structure, so
/// it is offered only when its outputs match the original's exactly.
///
/// Like a refit, a candidate carries a placeholder patch (a bare leaf whose
/// provenance says `readout`); it is journalled and judged like any other
/// candidate but never carried forward or replayed.
///
/// # Errors
///
/// A corpus read or compile failure. Candidates the gate refuses are returned
/// as discards.
#[allow(clippy::too_many_arguments)]
pub fn readout_candidates(
    creature: &CreatureExport,
    checksum: &str,
    output: usize,
    training_dir: &Path,
    chunk_records: usize,
    record_count: u64,
    controls: &ReadoutControls,
    corpus_identity: &str,
) -> Result<ReadoutBatch, String> {
    let mut summary = ReadoutSummary::default();
    let stride = if controls.records == 0 || controls.records >= record_count {
        1
    } else {
        record_count.div_ceil(controls.records) as usize
    };
    let corpus = Corpus {
        creature,
        output,
        training_dir,
        chunk_records,
        threads: controls.threads,
        stride,
    };
    let mut candidates = Vec::new();
    let mut discarded = Vec::new();

    // Dead branches: any IF on the creature qualifies, chain or no chain.
    dead::dead_branch_candidates(
        creature,
        checksum,
        output,
        &corpus,
        corpus_identity,
        &mut summary,
        &mut candidates,
        &mut discarded,
    )?;

    let Some(chain) = find_chain(creature, output) else {
        return Ok(skipped(
            summary,
            format!("no MINIMUM readout chain on output {output}"),
            candidates,
            discarded,
        ));
    };
    let k = chain.links.len();
    summary.links = k;
    let pairs = equal_pairs(creature, chain.if_neuron);
    summary.pairs = pairs.len();
    let n_neurons = creature.neurons.len();
    let out_column = creature.input + n_neurons - creature.output + output;
    let theta0 = read_theta(creature, &chain);
    let fixed = frozen_theta(creature, &chain);
    let theta0_32 = to_f32(&theta0);

    // Pass 1: cache (x, z, y) and check the formula against the network.
    let (mut xs, mut zs, mut ys) = (Vec::new(), Vec::new(), Vec::new());
    let mut max_error = 0.0f64;
    let mut mismatch = false;
    let columns = [chain.input, creature.input + chain.if_neuron, out_column];
    let rows = scan(
        creature,
        output,
        training_dir,
        chunk_records,
        controls.threads,
        stride,
        &columns,
        |_, block| {
            for r in block.chunks(4) {
                let (x, z, net_out, y) = (r[0], r[1], r[2], r[3]);
                let ours = chain_eval(&theta0_32, x, z);
                if x.is_nan() || z.is_nan() || ours.is_nan() || net_out.is_nan() || ours != net_out
                {
                    mismatch = true;
                    let d = f64::from((ours - net_out).abs());
                    max_error = max_error.max(if d.is_nan() { f64::INFINITY } else { d });
                }
                xs.push(x);
                zs.push(z);
                ys.push(y);
            }
            Ok(())
        },
    )?;
    summary.rows = rows;
    if rows == 0 {
        return Ok(skipped(
            summary,
            "the corpus has no rows".into(),
            candidates,
            discarded,
        ));
    }
    if mismatch {
        return Ok(skipped(
            summary,
            format!(
                "the nested-min formula does not match the compiled network (max abs error {max_error}); pass skipped"
            ),
            candidates,
            discarded,
        ));
    }
    let sse0 = sse(&theta0, &xs, &zs, &ys);
    summary.sse_before = sse0;
    if !sse0.is_finite() {
        return Ok(skipped(
            summary,
            "the incumbent's error is not finite".into(),
            candidates,
            discarded,
        ));
    }

    // Chain refit.
    let theta1 = fit_chain(&theta0, &fixed, &xs, &zs, &ys, controls.max_iterations);
    let sse1 = sse(&theta1, &xs, &zs, &ys);
    summary.sse_chain = Some(sse1);
    if sse1 < sse0 {
        let mut c = creature.clone();
        write_theta(&mut c, &chain, &theta1);
        let id = short_id(format!(
            "{checksum}|{output}|{corpus_identity}|chain|{theta1:?}"
        ));
        match gate_candidate(creature, &c) {
            Ok(()) => candidates.push(placeholder(
                c,
                id,
                output,
                checksum,
                sse0 - sse1,
                rows,
                vec![
                    "step=chain".into(),
                    format!("links={k}"),
                    format!("rows={rows}"),
                    format!("corpus={corpus_identity}"),
                ],
            )),
            Err(e) => discarded.push((format!("{id} (readout chain)"), e.to_string())),
        }
    }

    let fit = Fit {
        creature,
        checksum,
        output,
        corpus,
        chain: &chain,
        pairs: &pairs,
        fixed: &fixed,
        theta1: &theta1,
        xs: &xs,
        zs: &zs,
        ys: &ys,
        sse0,
        sse1,
        rows,
        corpus_identity,
        max_iterations: controls.max_iterations,
    };

    // Shared step on equal IF pairs.
    let steppable: Vec<&EqualPair> = pairs
        .iter()
        .filter(|p| {
            !creature.synapses[p.positive].is_frozen() && !creature.synapses[p.negative].is_frozen()
        })
        .collect();
    if chain.if_feeds_chain_only && !steppable.is_empty() {
        let sources: Vec<usize> = steppable.iter().map(|q| q.source).collect();
        if let Some(Step { eta, g, q }) = fit.shared_step(&sources, &|_, _| true)?.step {
            let new_weights: Vec<f64> = steppable
                .iter()
                .zip(&g)
                .map(|(pair, gs)| creature.synapses[pair.positive].weight - eta * gs)
                .collect();
            let moved = steppable
                .iter()
                .zip(&new_weights)
                .any(|(pair, &w)| project(w, creature.synapses[pair.positive].weight) != w);
            let id = short_id(format!(
                "{checksum}|{output}|{corpus_identity}|pairs|{eta}|{new_weights:?}"
            ));
            if moved {
                discarded.push((
                    format!("{id} (readout pairs)"),
                    "the shared step left the weight bounds or reached zero".into(),
                ));
            } else {
                let z2 = fit.shifted(&q, eta);
                let theta2 = fit_chain(&theta1, &fixed, &xs, &z2, &ys, controls.max_iterations);
                let sse2 = sse(&theta2, &xs, &z2, &ys);
                summary.sse_pairs = Some(sse2);
                let mut c = creature.clone();
                write_theta(&mut c, &chain, &theta2);
                for (pair, &w) in steppable.iter().zip(&new_weights) {
                    c.synapses[pair.positive].weight = w;
                    c.synapses[pair.negative].weight = w;
                }
                let id = short_id(format!(
                    "{checksum}|{output}|{corpus_identity}|pairs|{theta2:?}|{new_weights:?}"
                ));
                match gate_candidate(creature, &c) {
                    Ok(()) => candidates.push(placeholder(
                        c,
                        id,
                        output,
                        checksum,
                        sse0 - sse2,
                        rows,
                        vec![
                            "step=pairs".into(),
                            format!("pairs={}", steppable.len()),
                            format!("eta={eta}"),
                            format!("links={k}"),
                            format!("rows={rows}"),
                            format!("corpus={corpus_identity}"),
                        ],
                    )),
                    Err(e) => discarded.push((format!("{id} (readout pairs)"), e.to_string())),
                }
            }
        }
    }

    // Live branch: the one-sided step and the clamp refit.
    if chain.if_feeds_chain_only {
        live::live_candidates(&fit, &mut summary, &mut candidates, &mut discarded)?;
    }
    Ok(ReadoutBatch {
        candidates,
        discarded,
        summary,
    })
}

/// Where the corpus lives and how it is sampled, for the scans each step makes.
struct Corpus<'a> {
    creature: &'a CreatureExport,
    output: usize,
    training_dir: &'a Path,
    chunk_records: usize,
    threads: usize,
    stride: usize,
}

impl Corpus<'_> {
    /// [`scan`] over this corpus.
    fn scan<F>(&self, columns: &[usize], on_rows: F) -> Result<usize, String>
    where
        F: FnMut(usize, &[f32]) -> Result<(), String>,
    {
        scan(
            self.creature,
            self.output,
            self.training_dir,
            self.chunk_records,
            self.threads,
            self.stride,
            columns,
            on_rows,
        )
    }
}

/// Everything a step after the chain refit needs: the incumbent, the cached
/// `(x, z, y)` rows and the refitted chain.
struct Fit<'a> {
    creature: &'a CreatureExport,
    checksum: &'a str,
    output: usize,
    corpus: Corpus<'a>,
    chain: &'a ReadoutChain,
    pairs: &'a [EqualPair],
    /// Chain parameters that must not move (frozen synapses).
    fixed: &'a [bool],
    theta1: &'a [f64],
    xs: &'a [f32],
    zs: &'a [f32],
    ys: &'a [f32],
    sse0: f64,
    sse1: f64,
    rows: usize,
    corpus_identity: &'a str,
    max_iterations: usize,
}

/// A step along the gradient of the `IF` activation.
struct Step {
    /// Step length.
    eta: f64,
    /// Gradient of the SSE with respect to each source's weight.
    g: Vec<f64>,
    /// Per-row change in the `IF` activation per unit `eta` (`Σ g·a`).
    q: Vec<f64>,
}

/// What [`Fit::line_search`] found.
struct StepSearch {
    /// The best step the predicate allowed that beats the chain refit.
    step: Option<Step>,
    /// `true` when some step beat the chain refit but the predicate refused it.
    refused: bool,
}

impl Fit<'_> {
    /// The `IF` activation moved by `-eta·q`, as the network's `f32`.
    fn shifted(&self, q: &[f64], eta: f64) -> Vec<f32> {
        self.zs
            .iter()
            .zip(q)
            .map(|(&z, q)| (f64::from(z) - eta * q) as f32)
            .collect()
    }

    /// The per-row residual weight `(y − f)·∂f/∂z` of the refitted chain, and
    /// `∂f/∂z` itself.
    fn residual_weights(&self) -> (Vec<f64>, Vec<f64>) {
        let mut grad = vec![0.0; self.theta1.len()];
        let mut w = Vec::with_capacity(self.rows);
        let mut dzs = Vec::with_capacity(self.rows);
        for ((&x, &z), &y) in self.xs.iter().zip(self.zs).zip(self.ys) {
            let (f, dz) = chain_forward_into(self.theta1, x, z, &mut grad);
            w.push((f64::from(y) - f64::from(f)) * dz);
            dzs.push(dz);
        }
        (w, dzs)
    }

    /// The exact line search over `eta` for a step along `g`, where `q` is the
    /// per-row change in the `IF` activation per unit `eta` and `dzs` the
    /// chain's `∂f/∂z`. `valid(eta, &g)` says which etas may be chosen.
    fn line_search(
        &self,
        g: Vec<f64>,
        q: Vec<f64>,
        dzs: &[f64],
        valid: &dyn Fn(f64, &[f64]) -> bool,
    ) -> StepSearch {
        let g2: f64 = g.iter().map(|v| v * v).sum();
        let curvature: f64 = dzs.iter().zip(&q).map(|(d, q)| (d * q) * (d * q)).sum();
        let eta_star = (g2 / 2.0) / curvature;
        let mut best: Option<(f64, f64)> = None;
        let mut refused = false;
        if eta_star.is_finite() && eta_star > 0.0 {
            for m in [0.25, 0.5, 1.0, 2.0] {
                let eta = eta_star * m;
                let z2 = self.shifted(&q, eta);
                let s = sse(self.theta1, self.xs, &z2, self.ys);
                if s < self.sse1 {
                    if !valid(eta, &g) {
                        refused = true;
                    } else if best.is_none_or(|(_, b)| s < b) {
                        best = Some((eta, s));
                    }
                }
            }
        }
        StepSearch {
            step: best.map(|(eta, _)| Step { eta, g, q }),
            refused,
        }
    }

    /// One gradient step on the weights of `sources` (activation columns),
    /// with an exact line search over `eta`. `valid(eta, &g)` says which etas
    /// may be chosen.
    fn shared_step(
        &self,
        sources: &[usize],
        valid: &dyn Fn(f64, &[f64]) -> bool,
    ) -> Result<StepSearch, String> {
        let (w, dzs) = self.residual_weights();
        let mut g = vec![0.0f64; sources.len()];
        self.corpus.scan(sources, |first, block| {
            for (j, r) in block.chunks_exact(sources.len() + 1).enumerate() {
                for (s, gs) in g.iter_mut().enumerate() {
                    *gs -= 2.0 * w[first + j] * f64::from(r[s]);
                }
            }
            Ok(())
        })?;
        let mut q = vec![0.0f64; self.rows];
        self.corpus.scan(sources, |first, block| {
            for (j, r) in block.chunks_exact(sources.len() + 1).enumerate() {
                q[first + j] = g
                    .iter()
                    .enumerate()
                    .map(|(s, gs)| gs * f64::from(r[s]))
                    .sum();
            }
            Ok(())
        })?;
        Ok(self.line_search(g, q, &dzs, valid))
    }

    /// Finish a step: write `edits` (synapse index, new weight) after a second
    /// chain refit on the shifted `IF` activation, and offer the result under
    /// `label` with `head` notes followed by `eta`, `links`, `rows` and
    /// `corpus`. Returns the second SSE.
    fn offer_step(
        &self,
        label: &str,
        head: Vec<String>,
        step: &Step,
        edits: &[(usize, f64)],
        candidates: &mut Vec<Candidate>,
        discarded: &mut Vec<(String, String)>,
    ) -> f64 {
        let new_weights: Vec<f64> = edits.iter().map(|&(_, w)| w).collect();
        let z2 = self.shifted(&step.q, step.eta);
        let theta2 = fit_chain(
            self.theta1,
            self.fixed,
            self.xs,
            &z2,
            self.ys,
            self.max_iterations,
        );
        let sse2 = sse(&theta2, self.xs, &z2, self.ys);
        let mut c = self.creature.clone();
        write_theta(&mut c, self.chain, &theta2);
        for &(i, w) in edits {
            c.synapses[i].weight = w;
        }
        let id = short_id(format!(
            "{}|{}|{}|{label}|{theta2:?}|{new_weights:?}",
            self.checksum, self.output, self.corpus_identity
        ));
        let mut notes = head;
        notes.extend([
            format!("eta={}", step.eta),
            format!("links={}", self.chain.links.len()),
            format!("rows={}", self.rows),
            format!("corpus={}", self.corpus_identity),
        ]);
        self.offer(c, id, label, sse2, notes, candidates, discarded);
        sse2
    }

    /// Gate `c` and file it as a candidate, or as a discard labelled `label`.
    #[allow(clippy::too_many_arguments)]
    fn offer(
        &self,
        c: CreatureExport,
        id: String,
        label: &str,
        sse2: f64,
        notes: Vec<String>,
        candidates: &mut Vec<Candidate>,
        discarded: &mut Vec<(String, String)>,
    ) {
        match gate_candidate(self.creature, &c) {
            Ok(()) => candidates.push(placeholder(
                c,
                id,
                self.output,
                self.checksum,
                self.sse0 - sse2,
                self.rows,
                notes,
            )),
            Err(e) => discarded.push((format!("{id} (readout {label})"), e.to_string())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::corpus::write_bin_file;
    use crate::graft::fixtures::{identity_creature, if_output_creature, min_clamped_if_creature};
    use crate::graft::gate_structure;
    use neat_core::{NeuronExport, SynapseExport};

    fn controls() -> ReadoutControls {
        ReadoutControls {
            records: 0,
            threads: 2,
            max_iterations: 100,
        }
    }

    fn inputs(n: usize) -> Vec<Vec<f32>> {
        inputs_wide(n, 4)
    }

    fn inputs_wide(n: usize, width: usize) -> Vec<Vec<f32>> {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        (0..n)
            .map(|_| {
                (0..width)
                    .map(|i| {
                        seed = seed
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        let u = ((seed >> 40) as f32) / (1u64 << 24) as f32;
                        if i == 3 { u * 3.0 - 1.5 } else { u * 2.0 - 1.0 }
                    })
                    .collect()
            })
            .collect()
    }

    fn outputs_of(creature: &CreatureExport, x: &[Vec<f32>]) -> Vec<f32> {
        let mut net = compile_creature(creature).unwrap();
        x.iter().map(|r| net.activate(r, 1)[0]).collect()
    }

    fn corpus_sse(creature: &CreatureExport, recs: &[(Vec<f32>, Vec<f32>)]) -> f64 {
        let mut net = compile_creature(creature).unwrap();
        recs.iter()
            .map(|(x, y)| {
                let e = f64::from(y[0]) - f64::from(net.activate(x, 1)[0]);
                e * e
            })
            .sum()
    }

    type Records = Vec<(Vec<f32>, Vec<f32>)>;

    fn corpus_for(target: &CreatureExport, x: Vec<Vec<f32>>) -> (tempfile::TempDir, Records) {
        let y = outputs_of(target, &x);
        let recs: Vec<(Vec<f32>, Vec<f32>)> =
            x.into_iter().zip(y).map(|(x, y)| (x, vec![y])).collect();
        let tmp = tempfile::tempdir().unwrap();
        write_bin_file(&tmp.path().join("0.bin"), &recs).unwrap();
        (tmp, recs)
    }

    /// Put the synapses in `(from, to, role)` order, which the validation gate
    /// demands and the shared fixture does not keep.
    fn sorted(mut c: CreatureExport) -> CreatureExport {
        let at = |c: &CreatureExport, uuid: &str| {
            input_index(c, uuid)
                .or_else(|| {
                    c.neurons
                        .iter()
                        .position(|n| n.uuid == uuid)
                        .map(|p| c.input + p)
                })
                .unwrap()
        };
        let role = |t: &Option<String>| match t.as_deref() {
            None => 0,
            Some("condition") => 1,
            Some("negative") => 2,
            _ => 3,
        };
        let mut keyed: Vec<_> = c
            .synapses
            .iter()
            .map(|s| {
                (
                    at(&c, &s.from_uuid),
                    at(&c, &s.to_uuid),
                    role(&s.synapse_type),
                )
            })
            .zip(c.synapses.clone())
            .collect();
        keyed.sort_by_key(|(k, _)| *k);
        c.synapses = keyed.into_iter().map(|(_, s)| s).collect();
        c
    }

    fn fixture() -> CreatureExport {
        sorted(min_clamped_if_creature(4))
    }

    /// Index of the synapse `from -> to` (first, when repeated).
    fn edge(c: &CreatureExport, from: &str, to: &str) -> usize {
        c.synapses
            .iter()
            .position(|s| s.from_uuid == from && s.to_uuid == to)
            .unwrap()
    }

    fn shifted_chain() -> CreatureExport {
        let mut c = fixture();
        let i = edge(&c, "input-3", "clamp-0");
        c.synapses[i].weight = 0.9;
        let i = edge(&c, "body-if", "clamp-0");
        c.synapses[i].weight = 0.62;
        c.neurons[1].bias = 0.03;
        c.neurons[2].bias = -0.02;
        c
    }

    fn with_pair(c: CreatureExport, weight: f64) -> CreatureExport {
        let mut c = c;
        let i = edge(&c, "input-1", "body-if");
        c.synapses[i].weight = weight;
        let mut dup = c.synapses[i].clone();
        dup.synapse_type = Some("negative".into());
        c.synapses.push(dup);
        sorted(c)
    }

    fn shape(c: &CreatureExport) -> Vec<(String, String, Option<String>)> {
        c.synapses
            .iter()
            .map(|s| {
                (
                    s.from_uuid.clone(),
                    s.to_uuid.clone(),
                    s.synapse_type.clone(),
                )
            })
            .collect()
    }

    fn run(c: &CreatureExport, dir: &Path, n: u64) -> ReadoutBatch {
        readout_candidates(c, "abc", 0, dir, 128, n, &controls(), "corpus").unwrap()
    }

    #[test]
    fn find_chain_reads_the_two_clamps_and_the_if() {
        let chain = find_chain(&fixture(), 0).unwrap();
        assert_eq!(chain.links.len(), 2);
        assert_eq!(chain.input, 3);
        assert_eq!(chain.if_neuron, 0);
        assert_eq!(chain.links[1].neuron, 2);
        assert_eq!(chain.links[0].neuron, 1);
        assert!(chain.if_feeds_chain_only);
    }

    #[test]
    fn find_chain_refuses_other_shapes() {
        assert!(find_chain(&identity_creature(4, 1), 0).is_none());
        assert!(find_chain(&if_output_creature(4), 0).is_none());
        let mut typed = fixture();
        let i = edge(&typed, "input-3", "output-0");
        typed.synapses[i].synapse_type = Some("positive".into());
        assert!(find_chain(&typed, 0).is_none());
        let mut other = fixture();
        let i = edge(&other, "input-3", "output-0");
        other.synapses[i].from_uuid = "input-2".into();
        assert!(find_chain(&other, 0).is_none());
    }

    #[test]
    fn the_chain_refit_lowers_the_corpus_error_and_changes_only_values() {
        let original = fixture();
        let (tmp, recs) = corpus_for(&shifted_chain(), inputs(400));
        let batch = run(&original, tmp.path(), 400);
        assert_eq!(batch.summary.skipped, None, "{:?}", batch.summary);
        assert!(batch.discarded.is_empty(), "{:?}", batch.discarded);
        let chain = batch
            .candidates
            .iter()
            .find(|c| c.patch.provenance.notes.contains(&"step=chain".to_string()))
            .expect("a chain candidate");
        assert!(is_readout(chain));
        let c = &chain.creature;
        assert_eq!(c.neurons.len(), original.neurons.len());
        assert_eq!(c.synapses.len(), original.synapses.len());
        assert_eq!(shape(c), shape(&original));
        let ids = |c: &CreatureExport| c.neurons.iter().map(|n| n.uuid.clone()).collect::<Vec<_>>();
        assert_eq!(ids(c), ids(&original));
        for i in 0..3 {
            assert_eq!(c.synapses[i], original.synapses[i]);
        }
        assert_eq!(c.neurons[0], original.neurons[0]);
        assert_ne!(c.synapses, original.synapses);
        let (before, after) = (corpus_sse(&original, &recs), corpus_sse(c, &recs));
        assert!(after < before, "{after} not below {before}");
        assert!(batch.summary.sse_chain.unwrap() < batch.summary.sse_before);
        assert_eq!(batch.summary.links, 2);
    }

    /// The frozen synapse keeps its bits and its mark in a candidate.
    fn assert_held(c: &CreatureExport, original: &CreatureExport, from: &str, to: &str) {
        let (a, b) = (
            &c.synapses[edge(c, from, to)],
            &original.synapses[edge(original, from, to)],
        );
        assert_eq!(a.weight.to_bits(), b.weight.to_bits(), "{from}->{to}");
        assert!(a.is_frozen(), "{from}->{to} lost its mark");
    }

    fn moved(c: &CreatureExport, original: &CreatureExport, from: &str, to: &str) -> bool {
        weight_of(c, from, to).to_bits() != weight_of(original, from, to).to_bits()
    }

    /// Issue #182: a frozen chain synapse is held fixed while the rest of the
    /// chain refits, so the step is still offered.
    #[test]
    fn a_frozen_chain_synapse_holds_while_the_chain_refits() {
        let mut original = fixture();
        freeze(&mut original, "input-3", "clamp-0", None);
        let (tmp, _) = corpus_for(&shifted_chain(), inputs(400));
        let batch = run(&original, tmp.path(), 400);
        let cand = batch
            .candidates
            .iter()
            .find(|c| note(c, "step=chain"))
            .unwrap_or_else(|| panic!("a chain candidate: {:?}", batch.discarded));
        assert_held(&cand.creature, &original, "input-3", "clamp-0");
        assert!(moved(&cand.creature, &original, "body-if", "clamp-0"));
        assert!(!frozen_discard(&batch), "{:?}", batch.discarded);
    }

    #[test]
    fn a_nan_input_is_refused_as_a_formula_mismatch() {
        let original = fixture();
        let mut x = inputs(100);
        for r in x.iter_mut().step_by(7) {
            r[3] = f32::NAN;
        }
        let (tmp, _) = corpus_for(&shifted_chain(), x);
        let batch = run(&original, tmp.path(), 100);
        assert!(batch.candidates.is_empty());
        assert!(
            batch
                .summary
                .skipped
                .as_deref()
                .unwrap()
                .contains("does not match"),
            "{:?}",
            batch.summary.skipped
        );
    }

    #[test]
    fn no_chain_means_a_skipped_empty_batch() {
        let tmp = tempfile::tempdir().unwrap();
        let batch = run(&identity_creature(4, 1), tmp.path(), 0);
        assert!(batch.candidates.is_empty());
        assert!(
            batch
                .summary
                .skipped
                .unwrap()
                .contains("no MINIMUM readout chain")
        );
    }

    #[test]
    fn equal_pairs_take_one_shared_step() {
        let original = with_pair(fixture(), 2.0);
        let (tmp, recs) = corpus_for(&with_pair(fixture(), 2.6), inputs(400));
        let batch = run(&original, tmp.path(), 400);
        assert_eq!(batch.summary.skipped, None);
        assert_eq!(batch.summary.pairs, 1);
        let cand = batch
            .candidates
            .iter()
            .find(|c| c.patch.provenance.notes.contains(&"step=pairs".to_string()))
            .unwrap_or_else(|| panic!("a pairs candidate: {:?}", batch.discarded));
        let c = &cand.creature;
        let pair: Vec<f64> = c
            .synapses
            .iter()
            .filter(|s| s.from_uuid == "input-1" && s.to_uuid == "body-if")
            .map(|s| s.weight)
            .collect();
        assert_eq!(pair.len(), 2);
        assert!(pair[0] == pair[1]);
        assert!(pair[0] != 2.0);
        assert_eq!(c.neurons.len(), original.neurons.len());
        assert_eq!(shape(c), shape(&original));
        assert!(corpus_sse(c, &recs) < corpus_sse(&original, &recs));
    }

    /// Issue #176: the batch journals a discard naming a frozen mark.
    fn frozen_discard(batch: &ReadoutBatch) -> bool {
        batch
            .discarded
            .iter()
            .any(|(_, why)| why.contains("frozen"))
    }

    fn freeze(c: &mut CreatureExport, from: &str, to: &str, role: Option<&str>) {
        let i = c
            .synapses
            .iter()
            .position(|s| {
                s.from_uuid == from && s.to_uuid == to && s.synapse_type.as_deref() == role
            })
            .unwrap();
        c.synapses[i].frozen = Some(true);
    }

    /// Issue #182: a frozen chain synapse is held while the pairs step runs.
    #[test]
    fn a_frozen_chain_synapse_holds_while_the_pairs_step_runs() {
        let (tmp, _) = corpus_for(&with_pair(fixture(), 2.6), inputs(400));
        let mut original = with_pair(fixture(), 2.0);
        freeze(&mut original, "input-3", "clamp-0", None);
        let batch = run(&original, tmp.path(), 400);
        let cand = batch
            .candidates
            .iter()
            .find(|c| note(c, "step=pairs"))
            .unwrap_or_else(|| panic!("a pairs candidate: {:?}", batch.discarded));
        let c = &cand.creature;
        assert_held(c, &original, "input-3", "clamp-0");
        assert!(moved(c, &original, "input-1", "body-if"));
        assert!(!frozen_discard(&batch), "{:?}", batch.discarded);
    }

    /// Issue #182: a frozen pair is left out of the pairs step, not refused.
    #[test]
    fn a_frozen_pair_synapse_leaves_the_pairs_step_out() {
        let (tmp, _) = corpus_for(&with_pair(fixture(), 2.6), inputs(400));
        let mut original = with_pair(fixture(), 2.0);
        freeze(&mut original, "input-1", "body-if", Some("negative"));
        let batch = run(&original, tmp.path(), 400);
        assert_eq!(batch.summary.pairs, 1);
        assert!(
            batch.candidates.iter().all(|c| !note(c, "step=pairs")),
            "no pairs candidate"
        );
        assert!(!frozen_discard(&batch), "{:?}", batch.discarded);
    }

    #[test]
    fn project_never_writes_a_zero_weight_or_a_non_finite_one() {
        assert_eq!(project(0.0, 0.5), 1e-6);
        assert_eq!(project(0.0, -0.5), -1e-6);
        assert_eq!(project(0.0, 0.0), 1e-6);
        assert_eq!(project(1e-50, -0.3), -1e-6);
        assert_eq!(project(f64::NAN, 0.7), 0.7);
        assert_eq!(project(f64::INFINITY, 0.7), 0.7);
        assert_eq!(project(1e9, 1.0), WEIGHT_LIMIT);
        assert_eq!(project(-1e9, 1.0), -WEIGHT_LIMIT);
        assert_eq!(project(0.25, 1.0), 0.25);
    }

    #[test]
    fn only_a_readout_placeholder_is_a_readout_patch() {
        let mk = |strategy: &str| {
            Patch::new(
                0,
                Node::leaf(0.0),
                Provenance {
                    strategy: strategy.into(),
                    ..Provenance::default()
                },
            )
        };
        assert!(is_readout_patch(&mk(READOUT_STRATEGY)));
        assert!(!is_readout_patch(&mk("refit")));
    }

    #[test]
    fn chain_forward_matches_a_finite_difference() {
        let theta = [0.9, 0.62, 0.03, 1.0, 0.95, -0.02];
        let (f, grad, dz) = chain_forward(&theta, 0.8, 0.4);
        let t32 = to_f32(&theta);
        assert_eq!(f, chain_eval(&t32, 0.8, 0.4));
        let h = 1e-3;
        for i in 0..theta.len() {
            let mut up = theta;
            up[i] += h;
            let d = (f64::from(chain_eval(&to_f32(&up), 0.8, 0.4)) - f64::from(f)) / h;
            assert!((d - grad[i]).abs() < 1e-3, "{i}: {d} vs {}", grad[i]);
        }
        let d = (f64::from(chain_eval(&t32, 0.8, 0.4 + h as f32)) - f64::from(f)) / h;
        assert!((d - dz).abs() < 1e-3);
    }

    fn note(c: &Candidate, n: &str) -> bool {
        c.patch.provenance.notes.contains(&n.to_string())
    }

    /// The fixture with a constant-fed positive condition and a live `MINIMUM`
    /// clamp (`min(0.8·input-2, feat) + 0.1`) feeding the `IF` untyped.
    #[allow(clippy::needless_update)]
    fn live_fixture() -> CreatureExport {
        let mut c = fixture();
        let neuron = |uuid: &str, kind: &str, bias: f64, squash: Option<&str>| NeuronExport {
            id: None,
            neuron_type: kind.into(),
            uuid: uuid.into(),
            bias,
            squash: squash.map(str::to_string),
            ..Default::default()
        };
        let syn = |from: &str, to: &str, weight: f64, role: Option<&str>| SynapseExport {
            from_uuid: from.into(),
            to_uuid: to.into(),
            weight,
            synapse_type: role.map(str::to_string),
            ..Default::default()
        };
        let i = edge(&c, "input-0", "body-if");
        c.synapses[i].weight = 0.1;
        let mut neurons = vec![
            neuron("one", "constant", 1.0, None),
            neuron("feat", "hidden", 0.0, Some("IDENTITY")),
            neuron("live-clamp", "hidden", 0.1, Some("MINIMUM")),
        ];
        neurons.append(&mut c.neurons);
        c.neurons = neurons;
        c.synapses.extend([
            syn("one", "body-if", 0.5, Some("condition")),
            syn("input-1", "feat", 1.0, None),
            syn("input-2", "live-clamp", 0.8, None),
            syn("feat", "live-clamp", 1.0, None),
            syn("live-clamp", "body-if", 0.7, None),
        ]);
        let c = sorted(c);
        gate_structure(&c).unwrap();
        c
    }

    fn changed_target(f: impl Fn(&mut CreatureExport)) -> CreatureExport {
        changed_target_from(live_fixture(), f)
    }

    fn changed_target_from(
        mut t: CreatureExport,
        f: impl Fn(&mut CreatureExport),
    ) -> CreatureExport {
        f(&mut t);
        t
    }

    fn weight_of(c: &CreatureExport, from: &str, to: &str) -> f64 {
        c.synapses[edge(c, from, to)].weight
    }

    fn uuids(c: &CreatureExport) -> Vec<String> {
        c.neurons.iter().map(|n| n.uuid.clone()).collect()
    }

    #[test]
    fn the_one_sided_step_moves_only_the_live_branch() {
        let original = live_fixture();
        let target = changed_target(|t| {
            let i = edge(t, "input-1", "body-if");
            t.synapses[i].weight = 2.5;
        });
        let (tmp, recs) = corpus_for(&target, inputs(400));
        let batch = run(&original, tmp.path(), 400);
        assert_eq!(batch.summary.skipped, None, "{:?}", batch.summary);
        assert_eq!(batch.summary.live_branch.as_deref(), Some("positive"));
        assert_eq!(batch.summary.branch_skipped, None);
        let cand = batch
            .candidates
            .iter()
            .find(|c| note(c, "step=one-sided"))
            .unwrap_or_else(|| panic!("one-sided: {:?}", batch.discarded));
        assert!(note(cand, "branch=positive"));
        let c = &cand.creature;
        let (old, new) = (
            weight_of(&original, "input-1", "body-if"),
            weight_of(c, "input-1", "body-if"),
        );
        assert!(new != old && new > 0.0, "{new} vs {old}");
        let dead = |c: &CreatureExport| {
            c.synapses[c
                .synapses
                .iter()
                .position(|s| s.from_uuid == "input-2" && s.to_uuid == "body-if")
                .unwrap()]
            .weight
        };
        assert_eq!(dead(c), dead(&original));
        assert_eq!(c.neurons.len(), original.neurons.len());
        assert_eq!(shape(c), shape(&original));
        assert_eq!(uuids(c), uuids(&original));
        assert!(corpus_sse(c, &recs) < corpus_sse(&original, &recs));
        assert_eq!(batch.summary.one_sided, 2);
        assert!(batch.summary.sse_one_sided.is_some());
    }

    /// Issue #182: frozen chain and live-branch synapses are held while the
    /// one-sided step moves the rest.
    #[test]
    fn a_frozen_live_branch_synapse_holds_while_the_one_sided_step_runs() {
        let target = changed_target(|t| {
            let i = edge(t, "input-1", "body-if");
            t.synapses[i].weight = 2.5;
        });
        let (tmp, _) = corpus_for(&target, inputs(400));
        let mut original = live_fixture();
        freeze(&mut original, "input-3", "clamp-0", None);
        freeze(&mut original, "live-clamp", "body-if", None);
        let batch = run(&original, tmp.path(), 400);
        let cand = batch
            .candidates
            .iter()
            .find(|c| note(c, "step=one-sided"))
            .unwrap_or_else(|| panic!("one-sided: {:?} {:?}", batch.summary, batch.discarded));
        let c = &cand.creature;
        assert_held(c, &original, "input-3", "clamp-0");
        assert_held(c, &original, "live-clamp", "body-if");
        assert!(moved(c, &original, "input-1", "body-if"));
        assert!(!frozen_discard(&batch), "{:?}", batch.discarded);
    }

    #[test]
    fn a_condition_that_takes_both_branches_offers_no_live_step() {
        let original = fixture();
        let (tmp, _) = corpus_for(&shifted_chain(), inputs(300));
        let batch = run(&original, tmp.path(), 300);
        assert!(
            batch
                .candidates
                .iter()
                .all(|c| !note(c, "step=one-sided") && !note(c, "step=clamp"))
        );
        assert!(
            batch
                .summary
                .branch_skipped
                .as_deref()
                .unwrap()
                .contains("changes sign"),
            "{:?}",
            batch.summary
        );
        assert_eq!(batch.summary.live_branch, None);
        assert!(batch.candidates.iter().any(|c| note(c, "step=chain")));
    }

    #[test]
    fn the_live_clamp_refit_changes_only_the_clamp_and_the_chain() {
        let original = live_fixture();
        let target = changed_target(|t| {
            let i = edge(t, "input-2", "live-clamp");
            t.synapses[i].weight = 0.6;
            let i = edge(t, "feat", "live-clamp");
            t.synapses[i].weight = 1.2;
            let p = t
                .neurons
                .iter()
                .position(|n| n.uuid == "live-clamp")
                .unwrap();
            t.neurons[p].bias = -0.05;
        });
        let (tmp, recs) = corpus_for(&target, inputs(400));
        let batch = run(&original, tmp.path(), 400);
        assert_eq!(batch.summary.clamps, 1);
        let cand = batch
            .candidates
            .iter()
            .find(|c| note(c, "step=clamp"))
            .unwrap_or_else(|| panic!("clamp: {:?} {:?}", batch.summary, batch.discarded));
        assert!(note(cand, "clamp=live-clamp"));
        assert!(note(cand, "squash=MINIMUM"));
        let c = &cand.creature;
        assert_eq!(shape(c), shape(&original));
        assert_eq!(uuids(c), uuids(&original));
        let chain = find_chain(&original, 0).unwrap();
        let mut allowed_syn: Vec<usize> = chain
            .links
            .iter()
            .flat_map(|l| [l.input_synapse, l.inner_synapse])
            .collect();
        allowed_syn.push(edge(&original, "input-2", "live-clamp"));
        allowed_syn.push(edge(&original, "feat", "live-clamp"));
        let mut allowed_neuron: Vec<usize> = chain.links.iter().map(|l| l.neuron).collect();
        allowed_neuron.push(
            original
                .neurons
                .iter()
                .position(|n| n.uuid == "live-clamp")
                .unwrap(),
        );
        for (i, (a, b)) in c.synapses.iter().zip(&original.synapses).enumerate() {
            if !allowed_syn.contains(&i) {
                assert_eq!(a, b, "synapse {i}");
            }
        }
        for (i, (a, b)) in c.neurons.iter().zip(&original.neurons).enumerate() {
            if !allowed_neuron.contains(&i) {
                assert_eq!(a, b, "neuron {i}");
            }
        }
        assert_ne!(
            weight_of(c, "input-2", "live-clamp"),
            weight_of(&original, "input-2", "live-clamp")
        );
        assert!(corpus_sse(c, &recs) < corpus_sse(&original, &recs));
        assert!(batch.summary.sse_clamp.unwrap() < batch.summary.sse_before);
    }

    /// Issue #182: a frozen clamp synapse and a frozen chain synapse are held
    /// while the clamp refits its other parameters.
    #[test]
    fn a_frozen_clamp_synapse_holds_while_the_clamp_refits() {
        let target = changed_target(|t| {
            let i = edge(t, "input-2", "live-clamp");
            t.synapses[i].weight = 0.6;
            let i = edge(t, "feat", "live-clamp");
            t.synapses[i].weight = 1.2;
            let p = t
                .neurons
                .iter()
                .position(|n| n.uuid == "live-clamp")
                .unwrap();
            t.neurons[p].bias = -0.05;
        });
        let (tmp, _) = corpus_for(&target, inputs(400));
        let mut original = live_fixture();
        freeze(&mut original, "feat", "live-clamp", None);
        freeze(&mut original, "input-3", "clamp-0", None);
        let batch = run(&original, tmp.path(), 400);
        let cand = batch
            .candidates
            .iter()
            .find(|c| note(c, "step=clamp"))
            .unwrap_or_else(|| panic!("clamp: {:?} {:?}", batch.summary, batch.discarded));
        let c = &cand.creature;
        assert_held(c, &original, "feat", "live-clamp");
        assert_held(c, &original, "input-3", "clamp-0");
        assert!(moved(c, &original, "input-2", "live-clamp"));
        assert!(!frozen_discard(&batch), "{:?}", batch.discarded);
    }

    #[test]
    fn a_clamp_formula_mismatch_skips_only_the_clamp() {
        let original = live_fixture();
        let target = changed_target(|t| {
            let i = edge(t, "input-2", "live-clamp");
            t.synapses[i].weight = 0.6;
            let i = edge(t, "input-1", "body-if");
            t.synapses[i].weight = 2.5;
        });
        let mut x = inputs(210);
        for r in x.iter_mut().step_by(7) {
            r[2] = f32::NAN;
        }
        let (tmp, _) = corpus_for(&target, x);
        let batch = run(&original, tmp.path(), 210);
        assert_eq!(batch.summary.skipped, None, "{:?}", batch.summary);
        assert!(batch.candidates.iter().all(|c| !note(c, "step=clamp")));
        assert!(
            batch
                .summary
                .clamp_skipped
                .iter()
                .any(|r| r.contains("does not match")),
            "{:?}",
            batch.summary
        );
        assert!(batch.candidates.iter().any(|c| note(c, "step=one-sided")));
    }

    #[test]
    fn equal_partners_stay_equal_under_the_one_sided_step() {
        let original = with_pair(live_fixture(), 2.0);
        gate_structure(&original).unwrap();
        let target = with_pair(live_fixture(), 2.0);
        let target = changed_target_from(target, |t| {
            let i = edge(t, "live-clamp", "body-if");
            t.synapses[i].weight = 1.1;
        });
        let (tmp, _) = corpus_for(&target, inputs(400));
        let batch = run(&original, tmp.path(), 400);
        assert_eq!(batch.summary.pairs, 1);
        assert_eq!(batch.summary.one_sided, 1);
        let cand = batch
            .candidates
            .iter()
            .find(|c| note(c, "step=one-sided"))
            .unwrap_or_else(|| panic!("one-sided: {:?} {:?}", batch.summary, batch.discarded));
        let pair: Vec<f64> = cand
            .creature
            .synapses
            .iter()
            .filter(|s| s.from_uuid == "input-1" && s.to_uuid == "body-if")
            .map(|s| s.weight)
            .collect();
        assert_eq!(pair, vec![2.0, 2.0]);
        assert_ne!(
            weight_of(&cand.creature, "live-clamp", "body-if"),
            weight_of(&original, "live-clamp", "body-if")
        );
    }

    #[test]
    fn a_clamp_of_two_raw_inputs_is_refused() {
        let mut c = live_fixture();
        let i = edge(&c, "feat", "live-clamp");
        c.synapses[i].from_uuid = "input-1".into();
        // `feat` now feeds nothing, so drop it and its inbound synapse.
        c.neurons.retain(|n| n.uuid != "feat");
        c.synapses.retain(|s| s.to_uuid != "feat");
        let c = sorted(c);
        gate_structure(&c).unwrap();
        let (tmp, _) = corpus_for(&c, inputs(300));
        let batch = run(&c, tmp.path(), 300);
        assert_eq!(batch.summary.clamps, 0);
        assert!(!batch.candidates.iter().any(|c| note(c, "step=clamp")));
    }

    #[test]
    fn a_maximum_clamp_is_recognised() {
        let mut c = live_fixture();
        let p = c
            .neurons
            .iter()
            .position(|n| n.uuid == "live-clamp")
            .unwrap();
        c.neurons[p].squash = Some("MAXIMUM".into());
        let target = changed_target_from(c.clone(), |t| {
            let i = edge(t, "feat", "live-clamp");
            t.synapses[i].weight = 1.3;
        });
        let (tmp, _) = corpus_for(&target, inputs(300));
        let batch = run(&c, tmp.path(), 300);
        assert_eq!(batch.summary.clamps, 1);
        let cand = batch
            .candidates
            .iter()
            .find(|c| note(c, "step=clamp"))
            .unwrap_or_else(|| panic!("clamp: {:?} {:?}", batch.summary, batch.discarded));
        assert!(note(cand, "squash=MAXIMUM"));
    }

    #[test]
    fn the_one_sided_predicate_refuses_unsafe_weights() {
        use live::keeps_live_weights;
        assert!(keeps_live_weights(&[1.0, -2.0], 0.5, &[0.5, -0.5]));
        assert!(!keeps_live_weights(&[1.0], 1.0, &[2.0]), "sign flip");
        assert!(!keeps_live_weights(&[1.0], 1.0, &[1.0]), "zero");
        assert!(!keeps_live_weights(&[1.0], 1.0, &[-2e6]), "out of range");
        assert!(!keeps_live_weights(&[1.0], 1.0, &[f64::NAN]), "not finite");
        assert!(!keeps_live_weights(&[-1.0], 1.0, &[-2.0]), "negative flip");
    }

    #[allow(clippy::needless_update)]
    fn neuron_of(uuid: &str, kind: &str, bias: f64, squash: Option<&str>) -> NeuronExport {
        NeuronExport {
            id: None,
            neuron_type: kind.into(),
            uuid: uuid.into(),
            bias,
            squash: squash.map(str::to_string),
            ..Default::default()
        }
    }

    #[allow(clippy::needless_update)]
    fn synapse_of(from: &str, to: &str, weight: f64, role: Option<&str>) -> SynapseExport {
        SynapseExport {
            from_uuid: from.into(),
            to_uuid: to.into(),
            weight,
            synapse_type: role.map(str::to_string),
            ..Default::default()
        }
    }

    /// The readout `IF` is live positive on every row and is fed, among other
    /// things, by `sub-if`: a readout-only constant `IF` with an observed
    /// condition, constant branch sources and an equal outgoing pair.
    fn taken_fixture() -> CreatureExport {
        let mut c = sorted(min_clamped_if_creature(5));
        let i = edge(&c, "input-0", "body-if");
        c.synapses[i].weight = 0.1;
        let mut neurons = vec![
            neuron_of("one", "constant", 1.0, None),
            neuron_of("c-cond", "constant", 1.0, None),
            neuron_of("c-pos", "constant", 1.0, None),
            neuron_of("c-neg", "constant", 1.0, None),
            neuron_of("sub-if", "hidden", 0.0, Some("IF")),
        ];
        neurons.append(&mut c.neurons);
        c.neurons = neurons;
        c.synapses.extend([
            synapse_of("one", "body-if", 0.5, Some("condition")),
            synapse_of("input-4", "sub-if", 1.0, Some("condition")),
            synapse_of("c-cond", "sub-if", -0.2, Some("condition")),
            synapse_of("c-pos", "sub-if", 0.3, Some("positive")),
            synapse_of("c-neg", "sub-if", -0.4, Some("negative")),
            synapse_of("sub-if", "body-if", 0.6, Some("positive")),
            synapse_of("sub-if", "body-if", 0.6, Some("negative")),
        ]);
        let c = sorted(c);
        gate_structure(&c).unwrap();
        c
    }

    fn taken_run(
        original: &CreatureExport,
        target: &CreatureExport,
        x: Vec<Vec<f32>>,
    ) -> (tempfile::TempDir, Records, ReadoutBatch) {
        let n = x.len() as u64;
        let (tmp, recs) = corpus_for(target, x);
        let batch = run(original, tmp.path(), n);
        (tmp, recs, batch)
    }

    #[test]
    fn the_taken_branch_step_moves_only_the_branch_weights() {
        let original = taken_fixture();
        let target = changed_target_from(taken_fixture(), |t| {
            let i = edge(t, "c-pos", "sub-if");
            t.synapses[i].weight = 0.8;
            let i = edge(t, "c-neg", "sub-if");
            t.synapses[i].weight = -0.1;
        });
        let (_tmp, recs, batch) = taken_run(&original, &target, inputs_wide(400, 5));
        assert_eq!(batch.summary.skipped, None, "{:?}", batch.summary);
        assert_eq!(batch.summary.taken_ifs, 1, "{:?}", batch.summary);
        assert!(batch.summary.taken_skipped.is_empty());
        assert!(batch.summary.sse_taken.is_some());
        let cand = batch
            .candidates
            .iter()
            .find(|c| note(c, "step=taken"))
            .unwrap_or_else(|| panic!("taken: {:?} {:?}", batch.summary, batch.discarded));
        assert!(note(cand, "branch=positive"));
        assert!(note(cand, "ifs=1"));
        let c = &cand.creature;
        // The residual is taken against the refitted chain, which has already
        // absorbed part of the negative branch's offset, so only the positive
        // branch is held to move toward the target; the negative one must move.
        let new = weight_of(c, "c-pos", "sub-if");
        assert!(new > 0.3, "c-pos: {new}");
        assert_ne!(weight_of(c, "c-neg", "sub-if"), -0.4);
        let pair: Vec<f64> = c
            .synapses
            .iter()
            .filter(|s| s.from_uuid == "sub-if" && s.to_uuid == "body-if")
            .map(|s| s.weight)
            .collect();
        assert_eq!(pair, vec![0.6, 0.6]);
        for from in ["input-4", "c-cond"] {
            assert_eq!(
                weight_of(c, from, "sub-if"),
                weight_of(&original, from, "sub-if")
            );
        }
        let p = |c: &CreatureExport| c.neurons.iter().position(|n| n.uuid == "sub-if").unwrap();
        assert_eq!(c.neurons[p(c)], original.neurons[p(&original)]);
        assert_eq!(shape(c), shape(&original));
        assert_eq!(uuids(c), uuids(&original));
        assert!(corpus_sse(c, &recs) < corpus_sse(&original, &recs));
    }

    /// Issue #182: a frozen branch synapse and a frozen chain synapse are held
    /// while the other branch weight steps.
    #[test]
    fn a_frozen_branch_synapse_holds_while_the_taken_step_runs() {
        let target = changed_target_from(taken_fixture(), |t| {
            let i = edge(t, "c-pos", "sub-if");
            t.synapses[i].weight = 0.8;
            let i = edge(t, "c-neg", "sub-if");
            t.synapses[i].weight = -0.1;
        });
        let mut original = taken_fixture();
        freeze(&mut original, "c-pos", "sub-if", Some("positive"));
        freeze(&mut original, "input-3", "clamp-0", None);
        let (_tmp, _, batch) = taken_run(&original, &target, inputs_wide(400, 5));
        let cand = batch
            .candidates
            .iter()
            .find(|c| note(c, "step=taken"))
            .unwrap_or_else(|| panic!("taken: {:?} {:?}", batch.summary, batch.discarded));
        let c = &cand.creature;
        assert_held(c, &original, "c-pos", "sub-if");
        assert_held(c, &original, "input-3", "clamp-0");
        assert!(moved(c, &original, "c-neg", "sub-if"));
        assert!(!frozen_discard(&batch), "{:?}", batch.discarded);
    }

    #[test]
    fn a_branch_no_record_takes_is_not_stepped() {
        let always_positive = |t: &mut CreatureExport| {
            let i = edge(t, "c-cond", "sub-if");
            t.synapses[i].weight = 2.0;
        };
        let original = changed_target_from(taken_fixture(), always_positive);
        let target = changed_target_from(original.clone(), |t| {
            let i = edge(t, "c-pos", "sub-if");
            t.synapses[i].weight = 0.8;
            let i = edge(t, "c-neg", "sub-if");
            t.synapses[i].weight = -0.1;
        });
        let (_tmp, _, batch) = taken_run(&original, &target, inputs_wide(400, 5));
        let cand = batch
            .candidates
            .iter()
            .find(|c| note(c, "step=taken"))
            .unwrap_or_else(|| panic!("taken: {:?} {:?}", batch.summary, batch.discarded));
        let c = &cand.creature;
        assert_ne!(
            weight_of(c, "c-pos", "sub-if"),
            weight_of(&original, "c-pos", "sub-if")
        );
        assert_eq!(
            weight_of(c, "c-neg", "sub-if").to_bits(),
            weight_of(&original, "c-neg", "sub-if").to_bits()
        );
    }

    #[test]
    fn a_taken_branch_formula_mismatch_skips_only_that_if() {
        let original = taken_fixture();
        let target = changed_target_from(taken_fixture(), |t| {
            let i = edge(t, "c-pos", "sub-if");
            t.synapses[i].weight = 0.8;
        });
        let mut x = inputs_wide(210, 5);
        for r in x.iter_mut().step_by(7) {
            r[4] = f32::NAN;
        }
        let (_tmp, _, batch) = taken_run(&original, &target, x);
        assert_eq!(batch.summary.skipped, None, "{:?}", batch.summary);
        assert_eq!(batch.summary.taken_skipped.len(), 1, "{:?}", batch.summary);
        assert!(
            batch.summary.taken_skipped[0].contains("does not match the compiled network"),
            "{:?}",
            batch.summary
        );
        assert!(batch.candidates.iter().all(|c| !note(c, "step=taken")));
    }

    #[test]
    fn the_taken_step_runs_when_the_readout_if_has_only_equal_pairs() {
        let strip = |c: &mut CreatureExport| {
            c.synapses.retain(|s| {
                !(s.to_uuid == "body-if"
                    && s.from_uuid.starts_with("input-")
                    && s.from_uuid != "input-0")
            });
        };
        let original = changed_target_from(taken_fixture(), strip);
        gate_structure(&original).unwrap();
        let target = changed_target_from(original.clone(), |t| {
            let i = edge(t, "c-pos", "sub-if");
            t.synapses[i].weight = 0.8;
        });
        let (_tmp, _, batch) = taken_run(&original, &target, inputs_wide(400, 5));
        assert_eq!(batch.summary.taken_ifs, 1, "{:?}", batch.summary);
        assert!(
            batch.candidates.iter().any(|c| note(c, "step=taken")),
            "{:?} {:?}",
            batch.summary,
            batch.discarded
        );
    }

    #[test]
    fn other_if_shapes_are_not_stepped() {
        let check = |original: CreatureExport| {
            let (_tmp, _, batch) = taken_run(&original, &original, inputs_wide(300, 5));
            assert_eq!(batch.summary.taken_ifs, 0, "{:?}", batch.summary);
            assert!(batch.candidates.iter().all(|c| !note(c, "step=taken")));
            batch
        };
        // (a) a raw input on the branch.
        let mut a = taken_fixture();
        let i = edge(&a, "c-pos", "sub-if");
        a.synapses[i].from_uuid = "input-3".into();
        a.synapses[i].weight = 0.3;
        a.neurons.retain(|n| n.uuid != "c-pos");
        let a = sorted(a);
        gate_structure(&a).unwrap();
        check(a);
        // (b) an extra outward condition synapse.
        let mut b = taken_fixture();
        b.synapses
            .push(synapse_of("sub-if", "body-if", 0.1, Some("condition")));
        let b = sorted(b);
        gate_structure(&b).unwrap();
        check(b);
        // (c) a readout condition that changes sign.
        let mut c = taken_fixture();
        c.synapses.retain(|s| s.from_uuid != "one");
        c.neurons.retain(|n| n.uuid != "one");
        let c = sorted(c);
        gate_structure(&c).unwrap();
        let batch = check(c);
        assert!(
            batch.summary.branch_skipped.is_some(),
            "{:?}",
            batch.summary
        );
    }

    /// No MINIMUM chain: `IF` condition `input-0 - 0.5·one`, positive branch
    /// `h-a` (identity of `input-1`), negative branch `h-b` (logistic of
    /// `input-1`), both also biased by the constant (so it survives), read straight by an identity output.
    fn dead_fixture() -> CreatureExport {
        let c = CreatureExport {
            input: 2,
            output: 1,
            neurons: vec![
                neuron_of("one", "constant", 1.0, None),
                neuron_of("h-a", "hidden", 0.0, Some("IDENTITY")),
                neuron_of("h-b", "hidden", 0.0, Some("LOGISTIC")),
                neuron_of("dead-if", "hidden", 0.25, Some("IF")),
                neuron_of("output-0", "output", 0.0, Some("IDENTITY")),
            ],
            synapses: vec![
                synapse_of("input-0", "dead-if", 1.0, Some("condition")),
                synapse_of("one", "dead-if", -0.5, Some("condition")),
                synapse_of("input-1", "h-a", 1.0, None),
                synapse_of("input-1", "h-b", 1.0, None),
                synapse_of("one", "h-a", 0.25, None),
                synapse_of("one", "h-b", 0.125, None),
                synapse_of("h-a", "dead-if", 1.5, Some("positive")),
                synapse_of("h-b", "dead-if", 0.75, Some("negative")),
                synapse_of("dead-if", "output-0", 1.0, None),
            ],
            semantic_version: Some("4.0.0".into()),
            forward_only: true,
            memetic: None,
        };
        let c = sorted(c);
        gate_structure(&c).unwrap();
        c
    }

    fn dead_inputs(n: usize, input0: impl Fn(usize) -> f32) -> Vec<Vec<f32>> {
        (0..n)
            .map(|i| vec![input0(i), (i as f32) * 0.05 - 1.0])
            .collect()
    }

    fn dead_run(
        c: &CreatureExport,
        x: Vec<Vec<f32>>,
        controls: &ReadoutControls,
    ) -> (ReadoutBatch, Vec<Vec<f32>>) {
        let n = x.len() as u64;
        let (tmp, _) = corpus_for(c, x.clone());
        let batch =
            readout_candidates(c, "abc", 0, tmp.path(), 128, n, controls, "corpus").unwrap();
        (batch, x)
    }

    fn dead_candidates(batch: &ReadoutBatch) -> Vec<&Candidate> {
        batch
            .candidates
            .iter()
            .filter(|c| note(c, "step=dead-branch"))
            .collect()
    }

    #[test]
    fn a_constant_positive_condition_drops_the_negative_branch() {
        let original = dead_fixture();
        let (batch, x) = dead_run(&original, dead_inputs(60, |_| 2.0), &controls());
        let found = dead_candidates(&batch);
        assert_eq!(found.len(), 1, "{:?}", batch.discarded);
        assert_eq!(batch.candidates.len(), 1);
        let c = &found[0].creature;
        assert!(!uuids(c).contains(&"h-b".to_string()));
        assert!(uuids(c).contains(&"h-a".to_string()));
        assert!(c.synapses.iter().all(|s| s.to_uuid != "dead-if"
            || !matches!(s.synapse_type.as_deref(), Some("negative" | "condition"))));
        assert_eq!(weight_of(c, "h-a", "dead-if"), 1.5);
        let (a, b) = (outputs_of(&original, &x), outputs_of(c, &x));
        assert_eq!(a.len(), 60);
        assert!(a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()));
        assert_eq!(batch.summary.dead_ifs, 1);
        assert_eq!(batch.summary.dead_neurons_removed, 1);
        assert!(note(found[0], "ifs=1"));
        assert!(note(found[0], "removed_neurons=1"));
        assert!(note(found[0], "rows=60"));
        assert!(
            batch
                .summary
                .skipped
                .as_deref()
                .unwrap()
                .contains("no MINIMUM readout chain")
        );
    }

    /// Issue #176: the dead-branch flatten is gated against the original, so
    /// a frozen `IF` (refused by `gate_candidate`) or a frozen branch neuron it
    /// would remove (refused already by core's cleanup) blocks it.
    #[test]
    fn a_frozen_if_or_branch_neuron_blocks_the_dead_branch_flatten() {
        for frozen in ["dead-if", "h-b"] {
            let mut original = dead_fixture();
            let p = original
                .neurons
                .iter()
                .position(|n| n.uuid == frozen)
                .unwrap();
            original.neurons[p].frozen = Some(true);
            let (batch, _) = dead_run(&original, dead_inputs(60, |_| 2.0), &controls());
            assert!(dead_candidates(&batch).is_empty(), "{frozen}");
            assert!(frozen_discard(&batch), "{frozen}: {:?}", batch.discarded);
        }
    }

    /// `dead_fixture` with a second, independent `IF` (`other-if`) whose
    /// condition also keeps one sign under `dead_inputs(60, |_| 2.0)`.
    fn two_dead_ifs_fixture() -> CreatureExport {
        let mut c = dead_fixture();
        let out = c.neurons.pop().unwrap();
        c.neurons.extend([
            neuron_of("h-c", "hidden", 0.0, Some("IDENTITY")),
            neuron_of("h-d", "hidden", 0.0, Some("LOGISTIC")),
            neuron_of("other-if", "hidden", 0.5, Some("IF")),
            out,
        ]);
        c.synapses.extend([
            synapse_of("input-0", "other-if", 1.0, Some("condition")),
            synapse_of("one", "other-if", -0.25, Some("condition")),
            synapse_of("input-1", "h-c", 1.0, None),
            synapse_of("input-1", "h-d", 1.0, None),
            synapse_of("one", "h-c", 0.5, None),
            synapse_of("one", "h-d", 0.25, None),
            synapse_of("h-c", "other-if", 1.25, Some("positive")),
            synapse_of("h-d", "other-if", 0.5, Some("negative")),
            synapse_of("other-if", "output-0", 1.0, None),
        ]);
        let c = sorted(c);
        gate_structure(&c).unwrap();
        c
    }

    /// Issue #182: with two decided `IF`s and one frozen, the frozen one is
    /// left out of the flatten and journalled, and the other is flattened.
    #[test]
    fn a_frozen_if_is_left_out_while_the_other_if_flattens() {
        let mut original = two_dead_ifs_fixture();
        let p = original
            .neurons
            .iter()
            .position(|n| n.uuid == "dead-if")
            .unwrap();
        original.neurons[p].frozen = Some(true);
        let (batch, _) = dead_run(&original, dead_inputs(60, |_| 2.0), &controls());
        let found = dead_candidates(&batch);
        assert_eq!(found.len(), 1, "{:?} {:?}", batch.discarded, batch.summary);
        assert!(note(found[0], "ifs=1"));
        let c = &found[0].creature;
        let squash = |c: &CreatureExport, u: &str| {
            c.neurons
                .iter()
                .find(|n| n.uuid == u)
                .map(|n| n.squash.clone())
        };
        assert_eq!(squash(c, "dead-if"), squash(&original, "dead-if"));
        assert_ne!(squash(c, "other-if"), squash(&original, "other-if"));
        assert!(
            batch
                .discarded
                .iter()
                .any(|(_, why)| why.contains("frozen") && why.contains("dead-if")),
            "{:?}",
            batch.discarded
        );
    }

    #[test]
    fn a_constant_negative_condition_drops_the_positive_branch() {
        let original = dead_fixture();
        // input-0 = 0 leaves -0.5 on every record.
        let (batch, x) = dead_run(&original, dead_inputs(40, |_| 0.0), &controls());
        let found = dead_candidates(&batch);
        assert_eq!(found.len(), 1, "{:?}", batch.discarded);
        let c = &found[0].creature;
        assert!(!uuids(c).contains(&"h-a".to_string()));
        assert!(uuids(c).contains(&"h-b".to_string()));
        assert_eq!(weight_of(c, "h-b", "dead-if"), 0.75);
        let (a, b) = (outputs_of(&original, &x), outputs_of(c, &x));
        assert!(a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()));
    }

    #[test]
    fn a_condition_that_changes_sign_keeps_both_branches() {
        let original = dead_fixture();
        let (batch, _) = dead_run(
            &original,
            dead_inputs(40, |i| if i % 2 == 0 { 0.2 } else { 0.9 }),
            &controls(),
        );
        assert!(dead_candidates(&batch).is_empty());
        assert_eq!(batch.summary.dead_ifs, 0);
        assert!(
            batch
                .summary
                .dead_skipped
                .iter()
                .any(|r| r.contains("change sign")),
            "{:?}",
            batch.summary.dead_skipped
        );
    }

    #[test]
    fn a_sampled_corpus_cannot_prove_a_dead_branch() {
        let original = dead_fixture();
        let sampled = ReadoutControls {
            records: 10,
            ..controls()
        };
        let (batch, _) = dead_run(&original, dead_inputs(60, |_| 2.0), &sampled);
        assert!(dead_candidates(&batch).is_empty());
        assert!(
            batch
                .summary
                .dead_skipped
                .iter()
                .any(|r| r.contains("stride")),
            "{:?}",
            batch.summary.dead_skipped
        );
    }
}
