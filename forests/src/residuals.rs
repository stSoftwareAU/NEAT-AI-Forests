//! Incumbent residual extraction and regional diagnostics (Issue #4).
//!
//! ## Sign convention
//!
//! `residual = target − prediction` in **output space**. A positive residual
//! means the incumbent predicts too low, so a positive correction helps.
//!
//! ## Correction space
//!
//! A graft adds to the output neuron's *pre-squash* sum, so the search needs
//! the residual expressed there. For each output with squash `s` and pre-squash
//! value `h` (the "hint" NEAT-AI-core traces), the correction-space residual is
//! `unsquash_s(target, h) − h`, using NEAT-AI-core's own `apply_unsquash`. For
//! an `IDENTITY` output — and for aggregate outputs such as an `IF` output
//! neuron, whose activation is linear in the winning branch sum — the two
//! residuals coincide. Both are stored; the
//! correction-space one drives histogram search, the output-space one drives
//! the MSE parity check against the scorer.
//!
//! Residual statistics are **search signals**, never acceptance metrics.
//!
//! ## Sidecar format (`forests-residuals-<checksum12>.cache`)
//!
//! ```text
//! magic "NFRS" | u32 format | u32 json_len | json ResidualMeta
//! residual    records×outputs f32 LE
//! correction  records×outputs f32 LE
//! ```
//!
//! Every value written is finite (Issue #194). JSON cannot carry NaN or
//! infinity, so [`ResidualCache::write`] refuses a non-finite residual,
//! correction or header statistic with [`ResidualError::NonFinite`], naming the
//! record and output or the header field, and writes nothing;
//! [`ResidualCache::read`] rejects a non-finite payload as corrupt.

use std::fmt;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use neat_core::training_data::TrainingDataConfig;
use neat_core::unsquash::apply_unsquash;
use neat_core::{CompiledNetwork, CreatureExport, SquashType, compile_creature};
use serde::{Deserialize, Serialize};

use crate::corpus::{CorpusInfo, for_each_chunk};
use crate::incumbent::Incumbent;

/// Sidecar format version.
pub const FORMAT_VERSION: u32 = 1;
/// Residual algorithm version.
pub const ALGORITHM_VERSION: u32 = 1;
const MAGIC: &[u8; 4] = b"NFRS";
/// Largest-|residual| records retained for concentration diagnostics.
pub const TOP_TAIL_RECORDS: usize = 32;

/// Per-output residual statistics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ResidualStats {
    /// Records.
    pub count: u64,
    /// Mean of `target − prediction`.
    pub mean: f64,
    /// Population variance of the residual.
    pub variance: f64,
    /// Mean absolute residual.
    pub mae: f64,
    /// Sum of squared residuals (output space).
    pub sse: f64,
    /// `sse / count`.
    pub mse: f64,
    /// Mean of squared correction-space residual.
    pub correction_mse: f64,
    /// Smallest residual.
    pub min: f64,
    /// Largest residual.
    pub max: f64,
    /// |residual| quantiles p50/p90/p99/p999.
    pub abs_quantiles: [f64; 4],
    /// Records with |residual| > 2σ and > 3σ.
    pub tail_counts: [u64; 2],
    /// Share of total SSE contributed by the worst 1 % of records.
    pub top_percent_sse_share: f64,
    /// Records with the largest |residual| (`record index`, `residual`).
    pub top_records: Vec<(u64, f32)>,
    /// Records where the incumbent output or target was non-finite.
    pub non_finite: u64,
}

/// Sidecar header.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResidualMeta {
    /// Format version.
    pub format_version: u32,
    /// Algorithm version.
    pub algorithm_version: u32,
    /// Incumbent checksum.
    pub incumbent_checksum: String,
    /// Corpus identity.
    pub corpus_identity: String,
    /// Records.
    pub record_count: u64,
    /// Outputs per record.
    pub output_count: usize,
    /// Output squash names (correction space depends on them).
    pub output_squashes: Vec<String>,
    /// Whole-corpus statistics per output.
    pub stats: Vec<ResidualStats>,
    /// Mean per-record MSE exactly as NEAT-AI-core defines it (parity proxy).
    /// Non-finite when any residual is; such a cache is never written.
    pub local_mse: f64,
    /// `true` when the training format supplied sample weights (it never does today).
    pub has_sample_weights: bool,
    /// Unix seconds.
    pub created_at_unix: u64,
}

impl ResidualMeta {
    /// The first header value that is NaN or infinite, by its JSON path.
    fn non_finite_field(&self) -> Option<(String, f64)> {
        let mut fields = vec![("localMse".to_string(), self.local_mse)];
        for (j, s) in self.stats.iter().enumerate() {
            for (name, v) in [
                ("mean", s.mean),
                ("variance", s.variance),
                ("mae", s.mae),
                ("sse", s.sse),
                ("mse", s.mse),
                ("correctionMse", s.correction_mse),
                ("min", s.min),
                ("max", s.max),
                ("topPercentSseShare", s.top_percent_sse_share),
            ] {
                fields.push((format!("stats[{j}].{name}"), v));
            }
            for (k, &q) in s.abs_quantiles.iter().enumerate() {
                fields.push((format!("stats[{j}].absQuantiles[{k}]"), q));
            }
            for (k, &(_, r)) in s.top_records.iter().enumerate() {
                fields.push((format!("stats[{j}].topRecords[{k}]"), f64::from(r)));
            }
        }
        fields.into_iter().find(|(_, v)| !v.is_finite())
    }
}

/// Residuals for every record of the corpus under one incumbent.
#[derive(Debug, Clone, PartialEq)]
pub struct ResidualCache {
    /// Header.
    pub meta: ResidualMeta,
    /// Output-space residuals, `records × outputs`.
    pub residual: Vec<f32>,
    /// Correction-space residuals, `records × outputs`.
    pub correction: Vec<f32>,
}

/// Errors.
#[derive(Debug)]
pub enum ResidualError {
    /// I/O.
    Io(PathBuf, std::io::Error),
    /// Corrupt sidecar.
    Corrupt(String),
    /// Sidecar for a different incumbent/corpus.
    Stale(String),
    /// A residual or header value that is NaN or infinite (Issue #194).
    /// The sidecar's JSON header cannot carry one, so it is refused, not written.
    NonFinite(String),
    /// Creature/corpus failure.
    Other(String),
}

impl fmt::Display for ResidualError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(p, e) => write!(f, "{}: {e}", p.display()),
            Self::Corrupt(m) => write!(f, "residual cache corrupt: {m}"),
            Self::Stale(m) => write!(f, "residual cache stale: {m}"),
            Self::NonFinite(m) => write!(f, "residual cache refused: {m}"),
            Self::Other(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for ResidualError {}

/// Output squash types of a compiled creature (last `outputs` neurons).
pub fn output_squashes(network: &CompiledNetwork, outputs: usize) -> Vec<SquashType> {
    let n = network.neurons().len();
    network.neurons()[n - outputs..]
        .iter()
        .map(|x| SquashType::from(x.squash_type))
        .collect()
}

/// Per-record residuals in output and correction space.
fn record_residuals(
    network: &mut CompiledNetwork,
    squashes: &[SquashType],
    inputs: &[f32],
    targets: &[f32],
    residual: &mut [f32],
    correction: &mut [f32],
) {
    let outputs = targets.len();
    let traced = network.activate_and_trace(inputs, outputs);
    let non_input = network.num_neurons() - network.num_inputs();
    let hints_start = outputs + non_input + (non_input - outputs);
    for j in 0..outputs {
        let prediction = traced[j];
        let hint = traced[hints_start + j];
        let target = targets[j];
        residual[j] = target - prediction;
        // Aggregate outputs (e.g. an `IF` output neuron) apply no squash:
        // the activation is linear in the winning branch sum, so the
        // correction space is the output space. `unsquash` has no inverse for
        // them and must not be used.
        correction[j] = if squashes[j].is_aggregate() {
            residual[j]
        } else {
            let pre = apply_unsquash(squashes[j], target, hint);
            if pre.is_finite() { pre - hint } else { 0.0 }
        };
    }
}

/// Compute residuals for the whole corpus (streaming, `threads` workers per chunk).
pub fn compute_residuals(
    incumbent: &Incumbent,
    training_dir: &Path,
    corpus: &CorpusInfo,
    chunk_records: usize,
    threads: usize,
) -> Result<ResidualCache, ResidualError> {
    let creature: &CreatureExport = &incumbent.creature;
    let config = TrainingDataConfig::new(creature.input, creature.output);
    let template = compile_creature(creature).map_err(|e| ResidualError::Other(e.to_string()))?;
    let squashes = output_squashes(&template, creature.output);
    let outputs = creature.output;
    let inputs = creature.input;
    let total = corpus.record_count as usize;
    let mut residual = vec![0f32; total * outputs];
    let mut correction = vec![0f32; total * outputs];
    let threads = threads.max(1);
    for_each_chunk(training_dir, &config, chunk_records, |chunk| {
        let base = chunk.first_index as usize * outputs;
        let res_out = &mut residual[base..base + chunk.records * outputs];
        let cor_out = &mut correction[base..base + chunk.records * outputs];
        let per = chunk.records.div_ceil(threads).max(1);
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for ((r_part, c_part), t) in res_out
                .chunks_mut(per * outputs)
                .zip(cor_out.chunks_mut(per * outputs))
                .zip(0..)
            {
                let start = t * per;
                let rows = r_part.len() / outputs;
                let in_slice = &chunk.inputs[start * inputs..(start + rows) * inputs];
                let tg_slice = &chunk.targets[start * outputs..(start + rows) * outputs];
                let mut net = template.clone();
                let squashes = &squashes;
                handles.push(scope.spawn(move || {
                    for r in 0..rows {
                        record_residuals(
                            &mut net,
                            squashes,
                            &in_slice[r * inputs..(r + 1) * inputs],
                            &tg_slice[r * outputs..(r + 1) * outputs],
                            &mut r_part[r * outputs..(r + 1) * outputs],
                            &mut c_part[r * outputs..(r + 1) * outputs],
                        );
                    }
                }));
            }
            for h in handles {
                h.join()
                    .map_err(|_| "residual worker panicked".to_string())?;
            }
            Ok(())
        })
    })
    .map_err(ResidualError::Other)?;
    let stats: Vec<ResidualStats> = (0..outputs)
        .map(|j| stats_for(&residual, &correction, outputs, j))
        .collect();
    let local_mse = if total == 0 {
        0.0
    } else {
        residual
            .chunks_exact(outputs)
            .map(|row| {
                row.iter()
                    .map(|&d| f64::from(d) * f64::from(d))
                    .sum::<f64>()
                    / outputs as f64
            })
            .sum::<f64>()
            / total as f64
    };
    let meta = ResidualMeta {
        format_version: FORMAT_VERSION,
        algorithm_version: ALGORITHM_VERSION,
        incumbent_checksum: incumbent.checksum.clone(),
        corpus_identity: corpus.identity.clone(),
        record_count: corpus.record_count,
        output_count: outputs,
        output_squashes: squashes
            .iter()
            .map(|s| neat_core::squash_name_from(*s).to_string())
            .collect(),
        stats,
        local_mse,
        has_sample_weights: false,
        created_at_unix: crate::incumbent::now_unix(),
    };
    Ok(ResidualCache {
        meta,
        residual,
        correction,
    })
}

/// Per-output statistics of column `j` of the `records × outputs` arrays.
///
/// The |residual| ranking (descending magnitude, ties to the lower record
/// index) is never sorted in full (Issue #188). Each quantile rank past the
/// retained prefix is selected, largest rank first, inside the range the
/// previous selection left in front of it; the prefix the top records and the
/// top-1 % SSE share read is then cut and ordered. Every field is
/// bit-identical to the full sort it replaced, which
/// `examples/support/residual_stats_reference.rs` keeps as the oracle.
#[doc(hidden)]
pub fn stats_for(residual: &[f32], correction: &[f32], outputs: usize, j: usize) -> ResidualStats {
    let vals: Vec<f32> = residual.iter().skip(j).step_by(outputs).copied().collect();
    let cors: Vec<f32> = correction
        .iter()
        .skip(j)
        .step_by(outputs)
        .copied()
        .collect();
    let mut st = ResidualStats {
        count: vals.len() as u64,
        min: f64::INFINITY,
        max: f64::NEG_INFINITY,
        ..Default::default()
    };
    if vals.is_empty() {
        st.min = 0.0;
        st.max = 0.0;
        return st;
    }
    let mut sum = 0.0;
    let mut sse = 0.0;
    let mut mae = 0.0;
    let mut csse = 0.0;
    for (&v, &c) in vals.iter().zip(&cors) {
        if !v.is_finite() {
            st.non_finite += 1;
            continue;
        }
        let v = f64::from(v);
        sum += v;
        sse += v * v;
        mae += v.abs();
        csse += f64::from(c) * f64::from(c);
        st.min = st.min.min(v);
        st.max = st.max.max(v);
    }
    let n = (vals.len() as u64 - st.non_finite).max(1) as f64;
    st.mean = sum / n;
    st.variance = (sse / n - st.mean * st.mean).max(0.0);
    st.mae = mae / n;
    st.sse = sse;
    st.mse = sse / n;
    st.correction_mse = csse / n;
    let sigma = st.variance.sqrt();
    // Sized up front: a filtered collect would regrow and copy the vector.
    let mut abs: Vec<(f32, u64)> = Vec::with_capacity(vals.len() - st.non_finite as usize);
    abs.extend(
        vals.iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .map(|(i, v)| (v.abs(), i as u64)),
    );
    // A total order: magnitudes are finite and non-negative, record indices
    // unique, so selection reproduces the stable full sort exactly.
    let by_magnitude = |a: &(f32, u64), b: &(f32, u64)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
    let m = abs.len();
    let top1 = (m / 100).max(1);
    let prefix = m.min(top1.max(TOP_TAIL_RECORDS));
    let rank = |p: f64| -> usize {
        let k = ((1.0 - p) * (m - 1) as f64).round() as usize;
        k.min(m - 1)
    };
    if m > 0 {
        // Ascending ranks: p999 is nearest the largest magnitude.
        let ranks = [0.999, 0.99, 0.9, 0.5].map(rank);
        crate::select::order_prefix_and_ranks_by(&mut abs, prefix, &ranks, by_magnitude);
    }
    let q = |p: f64| -> f64 {
        if m == 0 {
            return 0.0;
        }
        f64::from(abs[rank(p)].0)
    };
    st.abs_quantiles = [q(0.5), q(0.9), q(0.99), q(0.999)];
    st.tail_counts = [
        abs.iter()
            .filter(|(a, _)| f64::from(*a) > 2.0 * sigma)
            .count() as u64,
        abs.iter()
            .filter(|(a, _)| f64::from(*a) > 3.0 * sigma)
            .count() as u64,
    ];
    let top_sse: f64 = abs
        .iter()
        .take(top1)
        .map(|(a, _)| f64::from(*a) * f64::from(*a))
        .sum();
    st.top_percent_sse_share = if sse > 0.0 { top_sse / sse } else { 0.0 };
    st.top_records = abs
        .iter()
        .take(TOP_TAIL_RECORDS)
        .map(|&(_, i)| (i, vals[i as usize]))
        .collect();
    st
}

impl ResidualCache {
    /// Residual (output space) of `record` for `output`.
    pub fn residual_at(&self, record: usize, output: usize) -> f32 {
        self.residual[record * self.meta.output_count + output]
    }

    /// Correction-space residual of `record` for `output`.
    pub fn correction_at(&self, record: usize, output: usize) -> f32 {
        self.correction[record * self.meta.output_count + output]
    }

    /// Correction-space residuals for one output as a contiguous vector.
    pub fn correction_column(&self, output: usize) -> Vec<f32> {
        self.correction
            .iter()
            .skip(output)
            .step_by(self.meta.output_count)
            .copied()
            .collect()
    }

    /// The first residual or correction that is NaN or infinite, named by
    /// record and output, with how many records of each output have one.
    fn non_finite_payload(&self) -> Option<String> {
        let outputs = self.meta.output_count.max(1);
        let (i, (array, value)) = self
            .residual
            .iter()
            .zip(&self.correction)
            .enumerate()
            .flat_map(|(i, (&r, &c))| [(i, ("residual", r)), (i, ("correction", c))])
            .find(|(_, (_, v))| !v.is_finite())?;
        let mut per_output = vec![0u64; outputs];
        for (k, (r, c)) in self.residual.iter().zip(&self.correction).enumerate() {
            if !r.is_finite() || !c.is_finite() {
                per_output[k % outputs] += 1;
            }
        }
        let records = self.residual.len() / outputs;
        let counts: Vec<String> = per_output
            .iter()
            .enumerate()
            .filter(|&(_, &n)| n > 0)
            .map(|(j, n)| format!("{n} of {records} records on output {j}"))
            .collect();
        Some(format!(
            "record {} output {}: {array} {value} is not finite; a non-finite residual or \
             correction in {} (a target, an incumbent output or its pre-squash value is NaN \
             or infinite)",
            i / outputs,
            i % outputs,
            counts.join(", ")
        ))
    }

    /// Serialise to `path` atomically.
    ///
    /// Refuses with [`ResidualError::NonFinite`], writing nothing, when any
    /// residual, correction or header statistic is NaN or infinite (Issue
    /// #194): the JSON header cannot carry such a value, so the sidecar could
    /// never be read back, and the authoritative scorer refuses a non-finite
    /// error too.
    pub fn write(&self, path: &Path) -> Result<(), ResidualError> {
        let refused = self.non_finite_payload().or_else(|| {
            self.meta
                .non_finite_field()
                .map(|(field, v)| format!("header field {field} is {v}, which JSON cannot carry"))
        });
        if let Some(m) = refused {
            return Err(ResidualError::NonFinite(format!(
                "{m}; not writing {}",
                path.display()
            )));
        }
        let tmp = path.with_extension("cache.tmp");
        let json =
            serde_json::to_vec(&self.meta).map_err(|e| ResidualError::Corrupt(e.to_string()))?;
        let mut out = std::io::BufWriter::new(
            std::fs::File::create(&tmp).map_err(|e| ResidualError::Io(tmp.clone(), e))?,
        );
        let io = |e: std::io::Error| ResidualError::Io(tmp.clone(), e);
        out.write_all(MAGIC).map_err(io)?;
        out.write_all(&FORMAT_VERSION.to_le_bytes()).map_err(io)?;
        out.write_all(&(json.len() as u32).to_le_bytes())
            .map_err(io)?;
        out.write_all(&json).map_err(io)?;
        for v in self.residual.iter().chain(&self.correction) {
            out.write_all(&v.to_le_bytes()).map_err(io)?;
        }
        out.flush().map_err(io)?;
        drop(out);
        std::fs::rename(&tmp, path).map_err(|e| ResidualError::Io(path.to_path_buf(), e))
    }

    /// Read from `path`.
    pub fn read(path: &Path) -> Result<Self, ResidualError> {
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .and_then(|mut f| f.read_to_end(&mut bytes))
            .map_err(|e| ResidualError::Io(path.to_path_buf(), e))?;
        let corrupt = |m: &str| ResidualError::Corrupt(m.to_string());
        if bytes.len() < 12 || &bytes[..4] != MAGIC {
            return Err(corrupt("bad magic"));
        }
        let format = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if format != FORMAT_VERSION {
            return Err(ResidualError::Stale(format!("format {format}")));
        }
        let json_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let json = bytes
            .get(12..12 + json_len)
            .ok_or_else(|| corrupt("truncated header"))?;
        let meta: ResidualMeta =
            serde_json::from_slice(json).map_err(|e| corrupt(&e.to_string()))?;
        let n = meta.record_count as usize * meta.output_count;
        let body = bytes
            .get(12 + json_len..)
            .ok_or_else(|| corrupt("truncated"))?;
        if body.len() != n * 8 {
            return Err(corrupt(&format!(
                "expected {} payload bytes, found {}",
                n * 8,
                body.len()
            )));
        }
        // Rust 1.98's clippy::chunks_exact_to_as_chunks — see bins.rs: the
        // fixed-size chunks drop the fallible conversion entirely.
        let read = |s: &[u8]| {
            s.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect::<Vec<f32>>()
        };
        let cache = Self {
            meta,
            residual: read(&body[..n * 4]),
            correction: read(&body[n * 4..]),
        };
        // `write` never persists one (Issue #194); a sidecar that holds one
        // anyway is not reused.
        if let Some(m) = cache.non_finite_payload() {
            return Err(corrupt(&m));
        }
        Ok(cache)
    }

    /// Check the sidecar belongs to `incumbent` × `corpus`.
    pub fn check_compatible(
        &self,
        incumbent: &Incumbent,
        corpus: &CorpusInfo,
    ) -> Result<(), ResidualError> {
        if self.meta.algorithm_version != ALGORITHM_VERSION {
            return Err(ResidualError::Stale("algorithm version".into()));
        }
        if self.meta.incumbent_checksum != incumbent.checksum {
            return Err(ResidualError::Stale("incumbent checksum differs".into()));
        }
        if self.meta.corpus_identity != corpus.identity
            || self.meta.record_count != corpus.record_count
        {
            return Err(ResidualError::Stale("corpus differs".into()));
        }
        Ok(())
    }
}

/// Sidecar path for an incumbent.
pub fn cache_path(cache_dir: &Path, incumbent: &Incumbent) -> PathBuf {
    cache_dir.join(format!(
        "forests-residuals-{}.cache",
        incumbent.short_checksum()
    ))
}

/// Load a compatible residual sidecar or compute and persist one.
pub fn ensure_residual_cache(
    incumbent: &Incumbent,
    training_dir: &Path,
    cache_dir: &Path,
    corpus: &CorpusInfo,
    chunk_records: usize,
    threads: usize,
) -> Result<ResidualCache, ResidualError> {
    let path = cache_path(cache_dir, incumbent);
    if path.exists() {
        match ResidualCache::read(&path)
            .and_then(|c| c.check_compatible(incumbent, corpus).map(|()| c))
        {
            Ok(c) => {
                crate::log::detail(&format!("reusing residual cache {}", path.display()));
                return Ok(c);
            }
            Err(e @ (ResidualError::Stale(_) | ResidualError::Corrupt(_))) => {
                crate::log::warn(&format!("{e}; recomputing residuals"));
            }
            Err(e) => return Err(e),
        }
    }
    let cache = compute_residuals(incumbent, training_dir, corpus, chunk_records, threads)?;
    std::fs::create_dir_all(cache_dir)
        .map_err(|e| ResidualError::Io(cache_dir.to_path_buf(), e))?;
    cache.write(&path)?;
    Ok(cache)
}

/// The frozen pre-#188 `stats_for`: the differential oracle.
#[cfg(test)]
#[path = "../examples/support/residual_stats_reference.rs"]
mod reference;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::corpus::{corpus_info, write_bin_file};
    use crate::graft::fixtures::{identity_creature, small_mlp};

    #[test]
    fn identity_residuals_match_hand_calculation() {
        let tmp = tempfile::tempdir().unwrap();
        let recs = vec![
            (vec![1.0f32, 0.0], vec![1.5f32]),
            (vec![2.0, 0.0], vec![1.0]),
            (vec![-1.0, 0.0], vec![-1.0]),
            (vec![0.5, 0.0], vec![0.0]),
        ];
        write_bin_file(&tmp.path().join("0.bin"), &recs).unwrap();
        let inc = Incumbent::from_creature(identity_creature(2, 1), "t").unwrap();
        let cfg = TrainingDataConfig::new(2, 1);
        let corpus = corpus_info(tmp.path(), &cfg).unwrap();
        let cache = compute_residuals(&inc, tmp.path(), &corpus, 3, 2).unwrap();
        assert_eq!(cache.residual, vec![0.5, -1.0, 0.0, -0.5]);
        assert_eq!(cache.correction, cache.residual);
        let s = &cache.meta.stats[0];
        assert_eq!(s.count, 4);
        assert!((s.mean + 0.25).abs() < 1e-9);
        assert!((s.sse - 1.5).abs() < 1e-9);
        assert!((cache.meta.local_mse - 0.375).abs() < 1e-9);
        assert_eq!(s.top_records[0], (1, -1.0));
        assert_eq!(s.max, 0.5);
        assert_eq!(s.min, -1.0);
    }

    #[test]
    fn logistic_output_yields_pre_squash_correction() {
        let tmp = tempfile::tempdir().unwrap();
        let recs: Vec<(Vec<f32>, Vec<f32>)> = (0..20)
            .map(|i| {
                (
                    vec![i as f32 / 10.0 - 1.0, 0.3],
                    vec![if i % 2 == 0 { 0.8 } else { 0.2 }],
                )
            })
            .collect();
        write_bin_file(&tmp.path().join("0.bin"), &recs).unwrap();
        let inc = Incumbent::from_creature(small_mlp(2), "t").unwrap();
        let cfg = TrainingDataConfig::new(2, 1);
        let corpus = corpus_info(tmp.path(), &cfg).unwrap();
        let cache = compute_residuals(&inc, tmp.path(), &corpus, 7, 1).unwrap();
        assert_eq!(cache.meta.output_squashes, ["LOGISTIC"]);
        let mut net = compile_creature(&inc.creature).unwrap();
        for (i, (x, t)) in recs.iter().enumerate() {
            let traced = net.activate_and_trace(x, 1);
            let non_input = net.num_neurons() - net.num_inputs();
            let hint = traced[1 + non_input + non_input - 1];
            let pred = traced[0];
            assert!((cache.residual_at(i, 0) - (t[0] - pred)).abs() < 1e-6);
            // Applying the correction pre-squash reproduces the target.
            let fixed = neat_core::squash::apply_squash(
                SquashType::Logistic,
                hint + cache.correction_at(i, 0),
            );
            assert!((fixed - t[0]).abs() < 1e-4, "{fixed} vs {}", t[0]);
            assert_ne!(cache.residual_at(i, 0), cache.correction_at(i, 0));
        }
    }

    #[test]
    fn if_output_uses_output_space_as_correction_space() {
        let tmp = tempfile::tempdir().unwrap();
        let recs: Vec<(Vec<f32>, Vec<f32>)> = (0..12)
            .map(|i| (vec![i as f32 - 6.0, 0.5, 0.25], vec![i as f32 * 0.1]))
            .collect();
        write_bin_file(&tmp.path().join("0.bin"), &recs).unwrap();
        let inc =
            Incumbent::from_creature(crate::graft::fixtures::if_output_creature(3), "t").unwrap();
        let cfg = TrainingDataConfig::new(3, 1);
        let corpus = corpus_info(tmp.path(), &cfg).unwrap();
        let cache = compute_residuals(&inc, tmp.path(), &corpus, 5, 2).unwrap();
        assert_eq!(cache.meta.output_squashes, ["IF"]);
        assert_eq!(cache.residual, cache.correction);
        assert!(cache.correction.iter().any(|&c| c != 0.0));
        assert!(cache.meta.stats[0].correction_mse > 0.0);
    }

    #[test]
    fn sidecar_round_trips_and_invalidates() {
        let tmp = tempfile::tempdir().unwrap();
        let recs: Vec<(Vec<f32>, Vec<f32>)> = (0..9)
            .map(|i| (vec![i as f32], vec![i as f32 * 0.5]))
            .collect();
        write_bin_file(&tmp.path().join("0.bin"), &recs).unwrap();
        let inc = Incumbent::from_creature(identity_creature(1, 1), "t").unwrap();
        let cfg = TrainingDataConfig::new(1, 1);
        let corpus = corpus_info(tmp.path(), &cfg).unwrap();
        let cache_dir = tmp.path().join("cache");
        let a = ensure_residual_cache(&inc, tmp.path(), &cache_dir, &corpus, 4, 1).unwrap();
        let b = ensure_residual_cache(&inc, tmp.path(), &cache_dir, &corpus, 4, 1).unwrap();
        assert_eq!(a, b);
        let other = Incumbent::from_creature(identity_creature(1, 1), "other").unwrap();
        let mut c2 = other.creature.clone();
        c2.neurons[0].bias = 0.1;
        let other = Incumbent::from_creature(c2, "other").unwrap();
        assert!(matches!(
            a.check_compatible(&other, &corpus),
            Err(ResidualError::Stale(_))
        ));
        write_bin_file(&tmp.path().join("1.bin"), &[(vec![1.0], vec![1.0])]).unwrap();
        let corpus2 = corpus_info(tmp.path(), &cfg).unwrap();
        assert!(matches!(
            a.check_compatible(&inc, &corpus2),
            Err(ResidualError::Stale(_))
        ));
        let path = cache_path(&cache_dir, &inc);
        let bytes = std::fs::read(&path).unwrap();
        assert!(matches!(
            ResidualCache::read(&{
                std::fs::write(&path, &bytes[..bytes.len() - 4]).unwrap();
                path.clone()
            }),
            Err(ResidualError::Corrupt(_))
        ));
    }
}

/// Issue #188 — the live statistics must equal the frozen full-sort reference
/// bit for bit.
#[cfg(test)]
mod differential {
    use super::*;
    use crate::corpus::{corpus_info, write_bin_file};
    use crate::graft::fixtures::identity_creature;

    /// Every field of `s` as integers, floats as their bit patterns.
    fn bits(s: &ResidualStats) -> Vec<u64> {
        let mut v = vec![
            s.count,
            s.mean.to_bits(),
            s.variance.to_bits(),
            s.mae.to_bits(),
            s.sse.to_bits(),
            s.mse.to_bits(),
            s.correction_mse.to_bits(),
            s.min.to_bits(),
            s.max.to_bits(),
        ];
        v.extend(s.abs_quantiles.iter().map(|q| q.to_bits()));
        v.extend(s.tail_counts);
        v.push(s.top_percent_sse_share.to_bits());
        v.push(s.top_records.len() as u64);
        for &(i, r) in &s.top_records {
            v.push(i);
            v.push(u64::from(r.to_bits()));
        }
        v.push(s.non_finite);
        v
    }

    struct Gen(u64);

    impl Gen {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 24
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
        fn unit(&mut self) -> f32 {
            (self.below(1 << 24) as f32) / (1u64 << 23) as f32 - 1.0
        }
        /// One residual of `kind`.
        fn value(&mut self, kind: usize) -> f32 {
            match kind {
                // Distinct.
                0 => self.unit() * 3.0,
                // Heavy ties, both zeros, both signs.
                1 => [-1.0, 1.0, 0.5, -0.5, 0.0, -0.0][self.below(6) as usize],
                // Skewed: mostly tiny, a heavy tail, many exact repeats.
                2 => {
                    let u = self.unit();
                    if self.below(50) == 0 {
                        u * 1e3
                    } else {
                        (u * u * u * u * u * 16.0).round() / 16.0
                    }
                }
                // Distinct with NaNs and infinities sprinkled in.
                3 => match self.below(7) {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => f32::NEG_INFINITY,
                    _ => self.unit(),
                },
                // Nothing valid.
                4 => [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][self.below(3) as usize],
                // Signed zeros against two ties.
                5 => [0.0, -0.0, 2.0, -2.0][self.below(4) as usize],
                // Forty binary orders of magnitude, so the order the top-1 %
                // SSE is summed in shows in its bits.
                _ => self.unit() * (2f32).powi(self.below(40) as i32 - 20),
            }
        }
    }

    const KINDS: usize = 7;

    /// `records × outputs` residuals and corrections, one kind per output.
    fn columns(g: &mut Gen, records: usize, outputs: usize, kind: usize) -> (Vec<f32>, Vec<f32>) {
        let mut residual = Vec::with_capacity(records * outputs);
        let mut correction = Vec::with_capacity(records * outputs);
        for _ in 0..records {
            for j in 0..outputs {
                let r = g.value((kind + j) % KINDS);
                residual.push(r);
                correction.push(if g.below(3) == 0 { r } else { g.unit() });
            }
        }
        (residual, correction)
    }

    /// Lengths around the 32-record floor, the 1 % share (100, 3200) and the
    /// point where a quantile rank first falls past the retained prefix.
    /// The last two leave the top-1 % share hundreds of ranks past the 32
    /// top records.
    const LENGTHS: [usize; 35] = [
        0, 1, 2, 3, 4, 5, 7, 31, 32, 33, 63, 64, 65, 99, 100, 101, 199, 200, 201, 316, 317, 1000,
        3199, 3200, 3201, 3250, 3251, 3252, 3299, 3300, 3301, 6401, 12_345, 25_600, 51_234,
    ];

    fn quantile_rank(m: usize, p: f64) -> usize {
        ((1.0 - p) * (m - 1) as f64).round() as usize
    }

    #[test]
    fn stats_match_the_pre_issue_188_reference() {
        let mut compared = 0;
        let mut rank_past_prefix = 0;
        let mut repeated_rank = 0;
        let mut tie_across_prefix = 0;
        let mut share_past_floor = 0;
        let mut share_order_visible = 0;
        let mut mixed_invalid = 0;
        let mut all_invalid = 0;
        for seed in [1u64, 2] {
            for &len in &LENGTHS {
                for outputs in [1usize, 2, 3] {
                    for kind in 0..KINDS {
                        if len > 3300 && (outputs > 1 || seed > 1) {
                            continue;
                        }
                        let mut g = Gen(seed * 1_000_003 + len as u64 * 31 + kind as u64);
                        let (residual, correction) = columns(&mut g, len, outputs, kind);
                        for j in 0..outputs {
                            let want = reference::stats_for(&residual, &correction, outputs, j);
                            let got = stats_for(&residual, &correction, outputs, j);
                            assert_eq!(
                                bits(&got),
                                bits(&want),
                                "seed {seed} len {len} outputs {outputs} kind {kind} output {j}"
                            );
                            compared += 1;

                            let mut abs: Vec<(f32, u64)> = residual
                                .iter()
                                .skip(j)
                                .step_by(outputs)
                                .enumerate()
                                .filter(|(_, v)| v.is_finite())
                                .map(|(i, v)| (v.abs(), i as u64))
                                .collect();
                            let m = abs.len();
                            if want.non_finite > 0 && m > 0 {
                                mixed_invalid += 1;
                            }
                            if want.non_finite > 0 && m == 0 {
                                all_invalid += 1;
                            }
                            if m == 0 {
                                continue;
                            }
                            abs.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                            let prefix = m.min((m / 100).max(TOP_TAIL_RECORDS));
                            let ranks = [0.5, 0.9, 0.99, 0.999].map(|p| quantile_rank(m, p));
                            if ranks.iter().any(|&k| k >= prefix) {
                                rank_past_prefix += 1;
                            }
                            if ranks.windows(2).any(|w| w[0] == w[1]) {
                                repeated_rank += 1;
                            }
                            if prefix < m && abs[prefix - 1].0 == abs[prefix].0 {
                                tie_across_prefix += 1;
                            }
                            let top1 = (m / 100).max(1);
                            if top1 > TOP_TAIL_RECORDS {
                                share_past_floor += 1;
                                // The same squares summed in another order
                                // give other bits, so the test sees order.
                                let square = |&(a, _): &(f32, u64)| f64::from(a) * f64::from(a);
                                let forward: f64 = abs[..top1].iter().map(square).sum();
                                let backward: f64 = abs[..top1].iter().rev().map(square).sum();
                                if forward.to_bits() != backward.to_bits() {
                                    share_order_visible += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        // Positive controls: every branch of the selection was exercised.
        assert!(compared > 2_000, "{compared}");
        assert!(rank_past_prefix > 100, "{rank_past_prefix}");
        assert!(repeated_rank > 100, "{repeated_rank}");
        assert!(tie_across_prefix > 50, "{tie_across_prefix}");
        assert!(share_past_floor > 5, "{share_past_floor}");
        assert!(share_order_visible > 2, "{share_order_visible}");
        assert!(mixed_invalid > 100, "{mixed_invalid}");
        assert!(all_invalid > 50, "{all_invalid}");
    }

    /// A three-output corpus in two files: ties, signed-zero residuals and,
    /// with `invalid`, NaN and infinite targets.
    fn corpus_dir(invalid: bool) -> (tempfile::TempDir, Incumbent, CorpusInfo) {
        let mut g = Gen(188);
        let outputs = 3;
        let recs: Vec<(Vec<f32>, Vec<f32>)> = (0..3_301)
            .map(|i| {
                let mut x: Vec<f32> = (0..outputs).map(|_| g.unit()).collect();
                let t: Vec<f32> = (0..outputs)
                    .map(|j| match (i + j) % 97 {
                        0 if invalid => f32::NAN,
                        1 if invalid => f32::INFINITY,
                        // `-0.0 - 0.0`: a residual of exactly -0.0.
                        2 => {
                            x[j] = 0.0;
                            -0.0
                        }
                        3..=40 => x[j] + [0.5, -0.5, 0.25][j],
                        _ => x[j] + g.unit(),
                    })
                    .collect();
                (x, t)
            })
            .collect();
        let tmp = tempfile::tempdir().unwrap();
        write_bin_file(&tmp.path().join("0.bin"), &recs[..1_700]).unwrap();
        write_bin_file(&tmp.path().join("1.bin"), &recs[1_700..]).unwrap();
        let inc = Incumbent::from_creature(identity_creature(outputs, outputs), "t").unwrap();
        let cfg = TrainingDataConfig::new(outputs, outputs);
        let corpus = corpus_info(tmp.path(), &cfg).unwrap();
        (tmp, inc, corpus)
    }

    fn reference_bits(cache: &ResidualCache) -> Vec<Vec<u64>> {
        let outputs = cache.meta.output_count;
        (0..outputs)
            .map(|j| {
                bits(&reference::stats_for(
                    &cache.residual,
                    &cache.correction,
                    outputs,
                    j,
                ))
            })
            .collect()
    }

    fn live_bits(cache: &ResidualCache) -> Vec<Vec<u64>> {
        cache.meta.stats.iter().map(bits).collect()
    }

    /// Through the corpus, with NaN, infinite and signed-zero residuals on
    /// several outputs: every chunking and worker count gives the reference
    /// statistics, and the same ones.
    #[test]
    fn residual_cache_matches_the_reference_for_any_worker_count() {
        let (tmp, inc, corpus) = corpus_dir(true);
        let mut seen: Option<Vec<Vec<u64>>> = None;
        for (chunk, threads) in [(512, 1), (100, 3), (4_096, 4)] {
            let cache = compute_residuals(&inc, tmp.path(), &corpus, chunk, threads).unwrap();
            let got = live_bits(&cache);
            assert_eq!(
                got,
                reference_bits(&cache),
                "chunk {chunk} threads {threads}"
            );
            assert!(cache.meta.stats.iter().all(|s| s.non_finite > 0));
            assert!(
                cache
                    .residual
                    .iter()
                    .any(|r| r.to_bits() == (-0.0f32).to_bits()),
                "positive control: a -0.0 residual"
            );
            if let Some(prev) = &seen {
                assert_eq!(&got, prev, "chunk {chunk} threads {threads}");
            }
            seen = Some(got);
        }
    }

    /// The sidecar written from a cold build reads back with the same
    /// statistics, bit for bit, and a warm hit returns them unchanged.
    /// (Finite residuals only: a non-finite residual is refused when the
    /// sidecar is written, Issue #194, which the `non_finite` tests cover.)
    #[test]
    fn residual_cache_round_trips_the_reference_statistics() {
        let (tmp, inc, corpus) = corpus_dir(false);
        let cache_dir = tmp.path().join("cache");
        let built = ensure_residual_cache(&inc, tmp.path(), &cache_dir, &corpus, 512, 2).unwrap();
        let want = reference_bits(&built);
        assert_eq!(live_bits(&built), want);
        let reused = ensure_residual_cache(&inc, tmp.path(), &cache_dir, &corpus, 512, 2).unwrap();
        let reread = ResidualCache::read(&cache_path(&cache_dir, &inc)).unwrap();
        for c in [&reused, &reread] {
            assert_eq!(live_bits(c), want);
            assert!(c.residual == built.residual && c.correction == built.correction);
        }
    }
}

/// Issue #194 — a non-finite residual or header value is refused when the
/// sidecar is written, and refused again if one is ever read, so no sidecar
/// that cannot be read back is ever persisted.
#[cfg(test)]
mod non_finite {
    use super::*;
    use crate::corpus::{corpus_info, write_bin_file};
    use crate::graft::fixtures::identity_creature;

    /// Eight records, two outputs, identity creature: residual = target − input.
    /// `target(record, output)` overrides the finite default target.
    fn corpus(
        target: impl Fn(usize, usize) -> Option<f32>,
    ) -> (tempfile::TempDir, Incumbent, CorpusInfo) {
        let recs: Vec<(Vec<f32>, Vec<f32>)> = (0..8)
            .map(|i| {
                let x = vec![i as f32 * 0.5, 1.0 - i as f32 * 0.25];
                let t = (0..2)
                    .map(|j| target(i, j).unwrap_or(x[j] + 0.125 * (j as f32 + 1.0)))
                    .collect();
                (x, t)
            })
            .collect();
        let tmp = tempfile::tempdir().unwrap();
        write_bin_file(&tmp.path().join("0.bin"), &recs).unwrap();
        let inc = Incumbent::from_creature(identity_creature(2, 2), "t").unwrap();
        let corpus = corpus_info(tmp.path(), &TrainingDataConfig::new(2, 2)).unwrap();
        (tmp, inc, corpus)
    }

    fn refusal(r: Result<ResidualCache, ResidualError>) -> String {
        match r {
            Err(ResidualError::NonFinite(m)) => m,
            Err(e) => panic!("expected a non-finite refusal, got {e}"),
            Ok(c) => panic!(
                "expected a non-finite refusal, got a cache (localMse {})",
                c.meta.local_mse
            ),
        }
    }

    /// Every repeated `ensure_residual_cache` call refuses with the same
    /// named record, and nothing is left on disk for a later call to trip on.
    fn assert_refused_twice(
        target: impl Fn(usize, usize) -> Option<f32>,
        wants: &[&str],
    ) -> (tempfile::TempDir, Incumbent, CorpusInfo) {
        let (tmp, inc, corpus) = corpus(target);
        let cache_dir = tmp.path().join("cache");
        let path = cache_path(&cache_dir, &inc);
        let first = refusal(ensure_residual_cache(
            &inc,
            tmp.path(),
            &cache_dir,
            &corpus,
            3,
            2,
        ));
        for want in wants {
            assert!(first.contains(want), "`{want}` missing from: {first}");
        }
        assert!(!path.exists(), "an unreadable sidecar was persisted");
        assert!(!path.with_extension("cache.tmp").exists());
        let second = refusal(ensure_residual_cache(
            &inc,
            tmp.path(),
            &cache_dir,
            &corpus,
            3,
            2,
        ));
        assert_eq!(second, first);
        assert!(!path.exists());
        (tmp, inc, corpus)
    }

    #[test]
    fn mixed_finite_and_non_finite_residuals_are_refused_by_name() {
        let (tmp, inc, corpus) = assert_refused_twice(
            |i, j| match (i, j) {
                (3, 0) => Some(f32::NAN),
                (5, 0) => Some(f32::INFINITY),
                (6, 1) => Some(f32::NEG_INFINITY),
                _ => None,
            },
            &[
                "record 3 output 0",
                "residual NaN",
                "2 of 8 records on output 0",
                "1 of 8 records on output 1",
            ],
        );
        // The in-memory diagnostics still count the records the write refuses.
        let cache = compute_residuals(&inc, tmp.path(), &corpus, 3, 2).unwrap();
        assert_eq!(cache.meta.stats[0].non_finite, 2);
        assert_eq!(cache.meta.stats[1].non_finite, 1);
        assert!(!cache.meta.local_mse.is_finite());
    }

    #[test]
    fn an_all_invalid_output_is_refused_by_name() {
        let (tmp, inc, corpus) = assert_refused_twice(
            |i, j| (j == 1).then_some(if i % 2 == 0 { f32::NAN } else { f32::INFINITY }),
            &[
                "record 0 output 1",
                "residual NaN",
                "8 of 8 records on output 1",
            ],
        );
        let cache = compute_residuals(&inc, tmp.path(), &corpus, 3, 2).unwrap();
        assert_eq!(cache.meta.stats[0].non_finite, 0);
        assert_eq!(cache.meta.stats[1].non_finite, 8);
        assert!(!cache.meta.stats[1].min.is_finite());
    }

    /// The finite control: the same corpus round-trips and is reused.
    fn finite_cache() -> (tempfile::TempDir, ResidualCache) {
        let (tmp, inc, corpus) = corpus(|_, _| None);
        let cache_dir = tmp.path().join("cache");
        let built = ensure_residual_cache(&inc, tmp.path(), &cache_dir, &corpus, 3, 2).unwrap();
        let path = cache_path(&cache_dir, &inc);
        assert_eq!(ResidualCache::read(&path).unwrap(), built);
        assert_eq!(
            ensure_residual_cache(&inc, tmp.path(), &cache_dir, &corpus, 3, 2).unwrap(),
            built
        );
        (tmp, built)
    }

    #[test]
    fn write_refuses_a_non_finite_payload_value_by_record() {
        let (tmp, built) = finite_cache();
        // (array, index, value, wanted fragments); the residual is named first
        // when both arrays are bad at one index.
        let cases: [(&str, usize, f32, [&str; 2]); 3] = [
            (
                "residual",
                5,
                f32::NAN,
                [
                    "record 2 output 1: residual NaN",
                    "in 1 of 8 records on output 1 (",
                ],
            ),
            (
                "correction",
                6,
                f32::INFINITY,
                [
                    "record 3 output 0: correction inf",
                    "in 1 of 8 records on output 0 (",
                ],
            ),
            (
                "both",
                3,
                f32::NEG_INFINITY,
                [
                    "record 1 output 1: residual -inf",
                    "in 1 of 8 records on output 1 (",
                ],
            ),
        ];
        for (array, index, value, wants) in cases {
            let mut bad = built.clone();
            if array != "correction" {
                bad.residual[index] = value;
            }
            if array != "residual" {
                bad.correction[index] = value;
            }
            let path = tmp.path().join(format!("{array}.cache"));
            let m = refusal(bad.write(&path).map(|()| bad.clone()));
            for want in wants {
                assert!(m.contains(want), "`{want}` missing from: {m}");
            }
            assert!(!path.exists() && !path.with_extension("cache.tmp").exists());
        }
    }

    #[test]
    fn write_refuses_every_non_finite_header_field_by_name() {
        let (tmp, built) = finite_cache();
        type Set = fn(&mut ResidualMeta);
        let cases: [(&str, Set); 16] = [
            ("localMse", |m| m.local_mse = f64::NAN),
            ("stats[1].mean", |m| m.stats[1].mean = f64::NAN),
            ("stats[1].variance", |m| m.stats[1].variance = f64::INFINITY),
            ("stats[1].mae", |m| m.stats[1].mae = f64::NAN),
            ("stats[1].sse", |m| m.stats[1].sse = f64::INFINITY),
            ("stats[1].mse", |m| m.stats[1].mse = f64::NAN),
            ("stats[1].correctionMse", |m| {
                m.stats[1].correction_mse = f64::INFINITY
            }),
            ("stats[1].min", |m| m.stats[1].min = f64::INFINITY),
            ("stats[1].max", |m| m.stats[1].max = f64::NEG_INFINITY),
            ("stats[1].absQuantiles[0]", |m| {
                m.stats[1].abs_quantiles[0] = f64::NAN
            }),
            ("stats[1].absQuantiles[1]", |m| {
                m.stats[1].abs_quantiles[1] = f64::NAN
            }),
            ("stats[1].absQuantiles[2]", |m| {
                m.stats[1].abs_quantiles[2] = f64::NAN
            }),
            ("stats[1].absQuantiles[3]", |m| {
                m.stats[1].abs_quantiles[3] = f64::NAN
            }),
            ("stats[1].topPercentSseShare", |m| {
                m.stats[1].top_percent_sse_share = f64::NAN
            }),
            ("stats[1].topRecords[2]", |m| {
                m.stats[1].top_records[2].1 = f32::NAN
            }),
            ("stats[0].min", |m| m.stats[0].min = f64::NEG_INFINITY),
        ];
        for (field, set) in cases {
            let mut bad = built.clone();
            set(&mut bad.meta);
            let path = tmp.path().join("field.cache");
            let m = refusal(bad.write(&path).map(|()| bad.clone()));
            assert!(
                m.contains(&format!("header field {field} ")),
                "{field}: {m}"
            );
            assert!(!path.exists() && !path.with_extension("cache.tmp").exists());
        }
    }

    #[test]
    fn read_rejects_a_non_finite_payload_as_corrupt() {
        let (tmp, built) = finite_cache();
        let path = tmp.path().join("ok.cache");
        built.write(&path).unwrap();
        let mut bytes = std::fs::read(&path).unwrap();
        let json_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let n = built.residual.len();
        // Correction of record 4, output 1.
        let at = 12 + json_len + (n + 4 * 2 + 1) * 4;
        bytes[at..at + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        std::fs::write(&path, &bytes).unwrap();
        match ResidualCache::read(&path) {
            Err(ResidualError::Corrupt(m)) => {
                assert!(m.contains("record 4 output 1: correction NaN"), "{m}");
            }
            other => panic!("expected Corrupt, got {other:?}"),
        }
    }
}
