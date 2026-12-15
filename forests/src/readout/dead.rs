//! Drop an `IF`'s dead branch when its condition never changes sign (Issue
//! #164).
//!
//! An `IF` computes its positive sum when the condition sum is above zero and
//! its negative sum otherwise. When the condition keeps one sign on every
//! training record, the other branch (and whatever fed only it) never touches
//! a prediction. This step finds those `IF`s on the whole creature, not only
//! the readout `IF`, and hands neat-core the proof through
//! `flatten_corpus_decided_ifs` (NEAT-AI-core#898): the `IF` becomes the
//! `IDENTITY` sum of the branch that fires, its condition edges and the dead
//! branch go, and the core cleanup cascade removes the neurons that only fed
//! the dead branch.
//!
//! The proof must cover every record, so a sampled corpus (stride above one)
//! offers nothing. Core cannot check the corpus, so this module verifies the
//! outcome instead: the flattened creature must give bit-identical outputs on
//! every record before it is offered. Acceptance stays the run's full-corpus
//! scorer gate, which takes it only on a strictly higher score.

use neat_core::{
    CreatureExport, SquashType, StaticIfRewrite, SynapseType, flatten_corpus_decided_ifs,
};

use super::{
    Corpus, ReadoutSummary, column_of,
    live::{Branch, SignTally},
    placeholder, scan, short_id, squash_of,
};
use crate::{candidates::Candidate, graft::gate_candidate};

/// One `IF` whose condition the scan will tally.
struct Watched {
    uuid: String,
    /// Offset of its first column within the union column list.
    first: usize,
    weights: Vec<f64>,
}

/// Offer one candidate that flattens every `IF` whose condition keeps one sign
/// on every record. The `Err` comes only from scanning the original creature
/// or the corpus; every refusal is recorded in `summary.dead_skipped` or
/// `discarded`.
#[allow(clippy::too_many_arguments)]
pub(super) fn dead_branch_candidates(
    creature: &CreatureExport,
    checksum: &str,
    output: usize,
    corpus: &Corpus<'_>,
    corpus_identity: &str,
    summary: &mut ReadoutSummary,
    candidates: &mut Vec<Candidate>,
    discarded: &mut Vec<(String, String)>,
) -> Result<(), String> {
    if corpus.stride != 1 {
        summary.dead_skipped.push(format!(
            "sampled rows (stride {}) cannot prove a sign on every record",
            corpus.stride
        ));
        return Ok(());
    }

    let mut watched: Vec<Watched> = Vec::new();
    let mut columns: Vec<usize> = Vec::new();
    for (n, neuron) in creature.neurons.iter().enumerate() {
        if squash_of(creature, n) != Some(SquashType::If) {
            continue;
        }
        let own_column = creature.input + n;
        let mut terms: Vec<(usize, f64)> = Vec::new();
        let mut refusal: Option<String> = None;
        for s in &creature.synapses {
            if s.to_uuid != neuron.uuid || s.synapse_type.as_deref() != Some("condition") {
                continue;
            }
            match column_of(creature, &s.from_uuid) {
                None => {
                    refusal = Some(format!(
                        "a condition synapse from {} has no activation column",
                        s.from_uuid
                    ));
                }
                Some(col) if col >= own_column => {
                    refusal = Some(format!(
                        "the condition reads {}, a back edge the scan does not see",
                        s.from_uuid
                    ));
                }
                Some(col) => terms.push((col, s.weight)),
            }
        }
        if let Some(why) = refusal {
            summary
                .dead_skipped
                .push(format!("IF {}: {why}", neuron.uuid));
            continue;
        }
        if terms.is_empty() {
            continue;
        }
        watched.push(Watched {
            uuid: neuron.uuid.clone(),
            first: columns.len(),
            weights: terms.iter().map(|t| t.1).collect(),
        });
        columns.extend(terms.iter().map(|t| t.0));
    }
    if watched.is_empty() {
        return Ok(());
    }

    let mut tallies = vec![SignTally::default(); watched.len()];
    let scanned = corpus.scan(&columns, |_, block| {
        for r in block.chunks_exact(columns.len() + 1) {
            for (w, tally) in watched.iter().zip(tallies.iter_mut()) {
                tally.add_row(&w.weights, &r[w.first..]);
            }
        }
        Ok(())
    })?;
    if scanned == 0 {
        summary
            .dead_skipped
            .push("the corpus has no rows, so no sign is proved".into());
        return Ok(());
    }

    let mut decided: Vec<StaticIfRewrite> = Vec::new();
    let mut changing = 0usize;
    for (w, tally) in watched.iter().zip(&tallies) {
        match tally.verdict() {
            Ok(branch) => decided.push(StaticIfRewrite {
                uuid: w.uuid.clone(),
                branch: match branch {
                    Branch::Positive => SynapseType::Positive,
                    Branch::Negative => SynapseType::Negative,
                },
            }),
            Err(why) if why.contains("changes sign") => changing += 1,
            Err(why) => summary.dead_skipped.push(format!("IF {}: {why}", w.uuid)),
        }
    }
    if changing > 0 {
        summary.dead_skipped.push(format!(
            "{changing} IF(s) change sign on the corpus, so keep both branches"
        ));
    }
    if decided.is_empty() {
        return Ok(());
    }

    let uuids: Vec<&str> = decided.iter().map(|d| d.uuid.as_str()).collect();
    let id = short_id(format!(
        "{checksum}|{output}|{corpus_identity}|dead-branch|{uuids:?}"
    ));
    let label = format!("{id} (readout dead-branch)");
    let outcome = match flatten_corpus_decided_ifs(creature, &decided, false) {
        Ok(o) => o,
        Err(e) => {
            discarded.push((label, e.to_string()));
            return Ok(());
        }
    };
    if !outcome.changed {
        return Ok(());
    }
    let flat = outcome.creature;

    if let Err(e) = gate_candidate(creature, &flat) {
        discarded.push((label, e.to_string()));
        return Ok(());
    }

    // Core trusts the proof; check the error did not move, record by record.
    let before = output_bits(creature, corpus)?;
    let flat_corpus = Corpus {
        creature: &flat,
        output: corpus.output,
        training_dir: corpus.training_dir,
        chunk_records: corpus.chunk_records,
        threads: corpus.threads,
        stride: 1,
    };
    let after = match output_bits(&flat, &flat_corpus) {
        Ok(a) => a,
        Err(e) => {
            discarded.push((
                label,
                format!("the flattened creature could not be scanned: {e}"),
            ));
            return Ok(());
        }
    };
    if before.len() != after.len() {
        discarded.push((
            label,
            format!(
                "the flattened creature scanned {} output values, the original {}",
                after.len(),
                before.len()
            ),
        ));
        return Ok(());
    }
    let width = creature.output.max(1);
    let (mut differing, mut max_diff) = (0usize, 0.0f64);
    for (a, b) in before.chunks(width).zip(after.chunks(width)) {
        let mut row_differs = false;
        for (&x, &y) in a.iter().zip(b) {
            if x != y {
                row_differs = true;
                let d = (f64::from(f32::from_bits(x)) - f64::from(f32::from_bits(y))).abs();
                max_diff = max_diff.max(if d.is_nan() { f64::INFINITY } else { d });
            }
        }
        differing += usize::from(row_differs);
    }
    if differing > 0 {
        discarded.push((
            label,
            format!(
                "the flattened creature differs on {differing} record(s) (max abs difference {max_diff})"
            ),
        ));
        return Ok(());
    }

    let rows = before.len() / width;
    let removed_neurons = creature.neurons.len().saturating_sub(flat.neurons.len());
    let removed_synapses = creature.synapses.len().saturating_sub(flat.synapses.len());
    summary.dead_ifs = decided.len();
    summary.dead_neurons_removed = removed_neurons;
    summary.dead_synapses_removed = removed_synapses;
    candidates.push(placeholder(
        flat,
        id,
        output,
        checksum,
        0.0,
        rows,
        vec![
            "step=dead-branch".into(),
            format!("ifs={}", decided.len()),
            format!("removed_neurons={removed_neurons}"),
            format!("removed_synapses={removed_synapses}"),
            format!("rows={rows}"),
            format!("corpus={corpus_identity}"),
        ],
    ));
    Ok(())
}

/// Every output activation of `creature` on every record, as `f32` bits, row
/// by row.
fn output_bits(creature: &CreatureExport, corpus: &Corpus<'_>) -> Result<Vec<u32>, String> {
    let first = creature.input + creature.neurons.len() - creature.output;
    let columns: Vec<usize> = (0..creature.output).map(|o| first + o).collect();
    let mut bits = Vec::new();
    scan(
        creature,
        corpus.output,
        corpus.training_dir,
        corpus.chunk_records,
        corpus.threads,
        1,
        &columns,
        |_, block| {
            for r in block.chunks_exact(columns.len() + 1) {
                bits.extend(r[..columns.len()].iter().map(|v| v.to_bits()));
            }
            Ok(())
        },
    )?;
    Ok(bits)
}
