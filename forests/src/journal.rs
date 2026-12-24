//! Append-only `experiments.jsonl` journal (Issue #10).
//!
//! Every line is one JSON object with a `record` discriminator. Lines are
//! written with a single `write_all` of the complete line so an interrupted
//! run leaves a valid prefix. A malformed line is an error on read — a broken
//! journal must never be read as an empty run.

use std::io::{BufRead, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::baseline::AuthoritativeBaseline;
use crate::patch::Patch;

/// The share of the search set a candidate corrects (Issue #64).
///
/// `affected` and `weighted_total` must be on the **same scale**. Under
/// `--row-sampling residual-weighted` each kept row carries an importance
/// weight — stratum population over stratum sample — so the histogram counts,
/// and therefore `affected`, estimate a count over the whole corpus rather than
/// over the rows actually searched. Dividing that by the row count produced
/// fractions above 1 (up to 11.67 in a production run); dividing by the
/// weighted total is the like-for-like comparison and lands back in `[0, 1]`.
///
/// `records` is the fallback for a search set with no weighted total.
pub fn affected_fraction(affected: f64, weighted_total: f64, records: u64) -> f64 {
    let total = if weighted_total > 0.0 {
        weighted_total
    } else {
        records as f64
    };
    if total > 0.0 {
        (affected / total).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Per-candidate journal entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CandidateRecord {
    /// Candidate id (patch id).
    pub id: String,
    /// Strategy label.
    pub strategy: String,
    /// Search backend.
    pub backend: String,
    /// Tree depth.
    pub depth: usize,
    /// Features referenced.
    pub features: Vec<usize>,
    /// Hidden neurons referenced by UUID (Issue #139), ascending.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hidden_sources: Vec<String>,
    /// Predicted proxy gain.
    pub predicted_gain: f64,
    /// Rows the patch corrects. Under `--row-sampling residual-weighted` each
    /// searched row carries an importance weight, so this is an **estimate of
    /// the count over the whole corpus**, not over the rows searched — compare
    /// it against `affectedFraction`, never against `searchRecords` (#64).
    pub affected_records: u64,
    /// `affected_records` over the search set's weighted total, so it stays in
    /// `[0, 1]` whatever the sampling scheme (#64).
    pub affected_fraction: f64,
    /// Screen (sampled, non-authoritative) score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_score: Option<f64>,
    /// Screen score minus the screen baseline score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_delta: Option<f64>,
    /// Hypothetical sampled rank (one-based, candidate id breaks ties).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_rank: Option<u64>,
    /// What the diagnostic screen would have promoted in exact mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_promoted: Option<bool>,
    /// Whether the seeded diagnostic bypass would have selected this candidate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_bypass: Option<bool>,
    /// Exact cohort score used for ranking, never for acceptance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exact_score: Option<f64>,
    /// Exact score minus the cohort incumbent's score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exact_delta: Option<f64>,
    /// Exact candidate rank (one-based, candidate id breaks ties).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exact_rank: Option<u64>,
    /// Promoted to full scoring by the screen.
    pub promoted: bool,
    /// Sent to full scoring by the exploratory bypass quota.
    pub bypass: bool,
    /// Authoritative full-corpus score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_score: Option<f64>,
    /// Full score minus the same-call full baseline score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_delta: Option<f64>,
    /// The patch itself (complete provenance).
    pub patch: Patch,
    /// Further patches stacked on `patch` for a combination candidate.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub combo: Vec<Patch>,
}

/// A candidate that never reached scoring, and why (Issue #39).
///
/// The reject-and-journal failure policy depends on this: a candidate the graft
/// refuses — including one `neat_core::creature_validate` rejected — must stay
/// visible in the journal with the verbatim reason, never be dropped silently.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiscardRecord {
    /// Candidate id (patch id, or combination id).
    pub id: String,
    /// The `GraftError` text, verbatim — for a validation failure this carries
    /// the class, `reason`, `message` and the offending neuron/synapse index.
    pub reason: String,
}

/// Screen stage summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScreenSummary {
    /// Decisions are hypothetical and cannot exclude candidates from exact ranking.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub diagnostic_only: bool,
    /// Sample rate.
    pub sample_rate: f64,
    /// Sample phase.
    pub sample_phase: u64,
    /// Baseline score under the sample.
    pub baseline_score: f64,
    /// Candidates screened.
    pub screened: u64,
    /// Candidates promoted.
    pub promoted: u64,
    /// Bypass candidates.
    pub bypass: u64,
    /// Scorer wall time (ms).
    pub scorer_ms: u64,
}

/// Full-corpus stage summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FullSummary {
    /// Same-call baseline score.
    pub baseline_score: f64,
    /// `baseline_score − authoritative baseline` (must be within drift epsilon).
    pub baseline_drift: f64,
    /// Candidates scored.
    pub scored: u64,
    /// Scorer wall time (ms).
    pub scorer_ms: u64,
}

/// Exact ranking stage; absent from older journals and legacy iterations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RankingSummary {
    /// Incumbent's exact score in the ranking call.
    pub baseline_score: f64,
    /// Candidates scored exactly (excludes the incumbent).
    pub scored: u64,
    /// Total creatures sent to the scorer, including the incumbent.
    pub cohort_size: u64,
    /// Hosted cohort or documented fallback, with reason.
    pub execution: crate::scorer::CohortExecution,
    /// Ranking scorer wall time (ms).
    pub scorer_ms: u64,
    /// Diagnostic screen promotes that did not clear the exact threshold.
    pub screen_false_positives: u64,
    /// Seeded diagnostic bypasses that cleared the exact threshold.
    pub screen_false_negatives: u64,
}

/// One evolution iteration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExperimentRecord {
    /// Resolved ranking policy (`legacy` or `exact`); absent in older journals.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ranking_mode: Option<String>,
    /// Exact full-corpus ranking, separate from ordinary full verification.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ranking: Option<RankingSummary>,
    /// Ordinary winner/parent verification wall time, including a failed call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification_ms: Option<u64>,
    /// Complete promotion wall time, including cohort I/O and failed calls.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scoring_ms: Option<u64>,
    /// 1-based iteration.
    pub iteration: u64,
    /// Unix seconds.
    pub timestamp_unix: u64,
    /// Incumbent searched.
    pub incumbent_checksum: String,
    /// Authoritative baseline score of that incumbent.
    pub baseline_score: f64,
    /// Backend that produced split statistics (`cpu` / `gpu`).
    pub search_backend: String,
    /// Search set label (`memory-sample`, `streaming-full`).
    pub search_set: String,
    /// Records searched.
    pub search_records: u64,
    /// Features searched.
    pub search_features: u64,
    /// Strategy labels used this iteration.
    pub strategies: Vec<String>,
    /// Search wall time (ms).
    pub search_ms: u64,
    /// Graft wall time (ms).
    pub graft_ms: u64,
    /// Candidates generated (before graft validation).
    pub candidates_generated: u64,
    /// Candidates discarded by graft validation.
    pub candidates_discarded: u64,
    /// Why each discarded candidate was rejected (Issue #39).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub discarded: Vec<DiscardRecord>,
    /// Candidate details.
    pub candidates: Vec<CandidateRecord>,
    /// Screen stage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen: Option<ScreenSummary>,
    /// Full stage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full: Option<FullSummary>,
    /// Winner id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub winner: Option<String>,
    /// Authoritative improvement of the winner.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub improvement: Option<f64>,
    /// Whether a winner was accepted.
    pub accepted: bool,
    /// Checksum of the new incumbent when accepted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub new_incumbent_checksum: Option<String>,
    /// Promoted candidates whose full delta did not clear the threshold.
    pub screen_false_positives: u64,
    /// Bypass candidates (rejected by the screen) whose full delta cleared the threshold.
    pub screen_false_negatives: u64,
    /// Scorer error, if the iteration failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scorer_error: Option<String>,
}

impl ExperimentRecord {
    /// Record both promotion entry points with identical score semantics.
    pub(crate) fn record_scoring(&mut self, outcome: &crate::promote::PromotionOutcome) {
        self.verification_ms = outcome.verification_ms;
        self.screen = outcome.screen.as_ref().map(|s| ScreenSummary {
            diagnostic_only: outcome.ranking.is_some(),
            sample_rate: s.rate,
            sample_phase: s.phase,
            baseline_score: s.baseline_score,
            screened: (s.scores.len() - 1) as u64,
            promoted: s.promoted.len() as u64,
            bypass: s.bypass.len() as u64,
            scorer_ms: s.scorer_ms,
        });
        self.ranking = outcome.ranking.as_ref().map(|r| RankingSummary {
            baseline_score: r.baseline_score,
            scored: (r.scores.len() - 1) as u64,
            cohort_size: r.scores.len() as u64,
            execution: r.execution.clone(),
            scorer_ms: r.scorer_ms,
            screen_false_positives: r.screen_false_positives,
            screen_false_negatives: r.screen_false_negatives,
        });
        self.full = outcome.full.as_ref().map(|f| FullSummary {
            baseline_score: f.baseline_score,
            baseline_drift: f.baseline_drift,
            scored: (f.scores.len() - 1) as u64,
            scorer_ms: f.scorer_ms,
        });
        for c in &mut self.candidates {
            if let Some(s) = &outcome.screen {
                c.screen_score = s.scores.get(&c.id).map(|r| r.score);
                c.screen_delta = c.screen_score.map(|score| score - s.baseline_score);
                c.screen_rank = s.ranks.get(&c.id).copied();
                if outcome.ranking.is_some() {
                    c.screen_promoted = Some(s.promoted.contains(&c.id));
                    c.screen_bypass = Some(s.bypass.contains(&c.id));
                }
                c.promoted = s.promoted.contains(&c.id);
                c.bypass = s.bypass.contains(&c.id);
            } else {
                c.promoted = true;
            }
            if let Some(r) = &outcome.ranking {
                c.exact_score = r.scores.get(&c.id).map(|s| s.score);
                c.exact_delta = c.exact_score.map(|score| score - r.baseline_score);
                c.exact_rank = r.ranks.get(&c.id).copied();
                c.promoted = c.exact_rank == Some(1) && outcome.verification_ms.is_some();
                c.bypass = false;
            }
            if let Some(f) = &outcome.full {
                c.full_score = f.scores.get(&c.id).map(|r| r.score);
                c.full_delta = c.full_score.map(|score| score - f.baseline_score);
            }
        }
        self.screen_false_positives = outcome.false_positives;
        self.screen_false_negatives = outcome.false_negatives;
        self.scorer_error = outcome
            .verification_error
            .as_ref()
            .map(ToString::to_string)
            .or_else(|| outcome.veto.clone());
    }
}

/// Run summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SummaryRecord {
    /// Unix seconds.
    pub timestamp_unix: u64,
    /// Why the run stopped.
    pub stop_reason: String,
    /// Iterations run.
    pub iterations: u64,
    /// Accepted winners.
    pub acceptances: u64,
    /// Opening authoritative score.
    pub opening_score: f64,
    /// Final authoritative score.
    pub final_score: f64,
    /// Wall time (ms).
    pub wall_ms: u64,
    /// Final incumbent checksum.
    pub final_checksum: String,
    /// What the run's shrunken leaves came to (Issue #202), zeroes included.
    /// `None` in journals from older builds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_shrinkage: Option<crate::shrinkage::LeafShrinkageOutcome>,
}

/// Whether each cache file already existed when a run started (Issue #155).
///
/// A cache present at start is reused when still compatible, so a run that
/// finds them warm skips the cold build its wall budget would otherwise pay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheState {
    /// `<cache-dir>/forests-bins.cache` existed at start.
    pub bin_cache_present: bool,
    /// The incumbent's `forests-residuals-<checksum>.cache` existed at start.
    pub residual_cache_present: bool,
}

/// Journal line.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "record", rename_all = "camelCase")]
pub enum JournalLine {
    /// First line of a run.
    RunHeader {
        /// Unix seconds.
        timestamp_unix: u64,
        /// Seed used.
        seed: u64,
        /// `supplied` or `drawn`.
        seed_source: String,
        /// Forests version.
        version: String,
        /// Source creature path.
        source_creature: String,
        /// Incumbent checksum.
        incumbent_checksum: String,
        /// Corpus identity.
        corpus_identity: String,
        /// Bin cache identity (`corpus identity:bins`).
        bin_cache: String,
        /// Effective configuration.
        config: serde_json::Value,
        /// How each candidate-family arm was decided (Issue #147): the
        /// `forests-arms` tag value. Empty in journals from older builds.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        arms: String,
        /// Cache state at run start (Issue #155). `None` in journals from
        /// older builds.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_state: Option<CacheState>,
        /// The cache directory's resolved (absolute, symlink-free) path,
        /// recorded by the run itself while its working directory was known
        /// (Issue #155). `None` in journals from older builds.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_dir_resolved: Option<String>,
        /// The run's quantisation factor, how it was decided, the seed and
        /// the training data (Issue #177). Written on every run, accepting or
        /// not, so acceptance rates per factor have a denominator. `None` in
        /// journals from older builds.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        quantise: Option<crate::quantise::QuantiseProvenance>,
        /// The leaf-shrinkage experiment as this run resolved it (Issue
        /// #202), the control included. `None` in journals from older builds.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        leaf_shrinkage: Option<Box<crate::shrinkage::LeafShrinkageRun>>,
    },
    /// Authoritative baseline (also written after each acceptance).
    Baseline(AuthoritativeBaseline),
    /// One iteration.
    Experiment(Box<ExperimentRecord>),
    /// Final summary.
    Summary(SummaryRecord),
}

/// Append one line.
pub fn append_journal_line(path: &Path, line: &JournalLine) -> Result<(), String> {
    let mut text = serde_json::to_string(line).map_err(|e| e.to_string())?;
    text.push('\n');
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    f.write_all(text.as_bytes())
        .map_err(|e| format!("{}: {e}", path.display()))?;
    f.flush().map_err(|e| e.to_string())
}

/// Read every line; any malformed line is an error.
pub fn read_journal(path: &Path) -> Result<Vec<JournalLine>, String> {
    let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = Vec::new();
    for (i, line) in std::io::BufReader::new(file).lines().enumerate() {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        out.push(serde_json::from_str(&line).map_err(|e| format!("journal line {}: {e}", i + 1))?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Issue #64 — a weighted search set estimates counts over the corpus, so
    /// the denominator has to be weighted too or the share exceeds 1.
    #[test]
    fn the_affected_share_stays_within_zero_and_one_under_weighting() {
        // Stride sampling: every weight 1, so the weighted total is the row
        // count and nothing changes.
        assert!((affected_fraction(50.0, 200.0, 200) - 0.25).abs() < 1e-12);
        // Residual-weighted: 200 rows standing for 2000 corpus records. A
        // patch touching a quarter of them reports 500 against 2000, not
        // against 200.
        assert!((affected_fraction(500.0, 2000.0, 200) - 0.25).abs() < 1e-12);
        // The shape that produced 11.67 in production: a weighted numerator
        // over a row-count denominator.
        assert!(affected_fraction(2_249_060.0, 2_266_178.0, 199_777) <= 1.0);
        // No weighted total recorded: fall back to the row count.
        assert!((affected_fraction(50.0, 0.0, 200) - 0.25).abs() < 1e-12);
        // Degenerate inputs never produce NaN or a negative share.
        assert_eq!(affected_fraction(1.0, 0.0, 0), 0.0);
        assert_eq!(affected_fraction(-1.0, 10.0, 10), 0.0);
    }

    #[test]
    fn lines_round_trip_and_malformed_is_error() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("experiments.jsonl");
        let (_, shrinkage) =
            crate::shrinkage::resolve(&crate::ForestsConfig::default(), 2, "abc", "def").unwrap();
        let header = JournalLine::RunHeader {
            timestamp_unix: 1,
            seed: 2,
            seed_source: "supplied".into(),
            version: "x".into(),
            source_creature: "c.json".into(),
            incumbent_checksum: "abc".into(),
            corpus_identity: "def".into(),
            bin_cache: "def:256".into(),
            config: serde_json::json!({"a": 1}),
            arms: "refine-leaves=8:drawn".into(),
            cache_state: Some(CacheState {
                bin_cache_present: true,
                residual_cache_present: false,
            }),
            cache_dir_resolved: Some("/tmp/cache".into()),
            quantise: Some(
                crate::quantise::QuantisePolicy {
                    factor: 0.025,
                    source: crate::quantise::FactorSource::Drawn,
                }
                .provenance(2, "def"),
            ),
            leaf_shrinkage: Some(Box::new(shrinkage.clone())),
        };
        append_journal_line(&p, &header).unwrap();
        let summary = JournalLine::Summary(SummaryRecord {
            timestamp_unix: 3,
            stop_reason: "timeout".into(),
            iterations: 1,
            acceptances: 0,
            opening_score: 0.5,
            final_score: 0.5,
            wall_ms: 10,
            final_checksum: "abc".into(),
            leaf_shrinkage: Some(crate::shrinkage::LeafShrinkageOutcome::new(&shrinkage)),
        });
        append_journal_line(&p, &summary).unwrap();
        assert_eq!(read_journal(&p).unwrap(), vec![header, summary]);
        std::fs::OpenOptions::new()
            .append(true)
            .open(&p)
            .unwrap()
            .write_all(b"{\"record\":\"exp")
            .unwrap();
        assert!(read_journal(&p).unwrap_err().contains("journal line 3"));
    }

    /// Issue #155 — a run header written before the cache state was recorded
    /// still reads, with no cache state.
    #[test]
    fn old_run_header_without_cache_state_still_reads() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("experiments.jsonl");
        let line = r#"{"record":"runHeader","timestamp_unix":1,"seed":2,"seed_source":"supplied","version":"x","source_creature":"c.json","incumbent_checksum":"abc","corpus_identity":"def","bin_cache":"def:256","config":{"a":1},"arms":"refine-leaves=8:drawn"}"#;
        std::fs::write(&p, format!("{line}\n")).unwrap();
        let lines = read_journal(&p).unwrap();
        assert_eq!(lines.len(), 1);
        let JournalLine::RunHeader {
            cache_state,
            cache_dir_resolved,
            seed,
            quantise,
            leaf_shrinkage,
            ..
        } = &lines[0]
        else {
            panic!("expected a run header");
        };
        assert_eq!(*seed, 2);
        assert_eq!(*cache_state, None);
        assert_eq!(*cache_dir_resolved, None);
        assert_eq!(*quantise, None, "Issue #177: older headers carry no factor");
        assert_eq!(*leaf_shrinkage, None, "Issue #202: nor leaf shrinkage");
    }

    /// Issue #39 — a rejected candidate stays visible in the journal, reason
    /// and all, and an older journal without the field still reads.
    #[test]
    fn discard_reasons_survive_the_journal() {
        let record = ExperimentRecord {
            ranking_mode: None,
            ranking: None,
            verification_ms: None,
            scoring_ms: None,
            iteration: 1,
            timestamp_unix: 1,
            incumbent_checksum: "abc".into(),
            baseline_score: 0.5,
            search_backend: "cpu".into(),
            search_set: "memory-full".into(),
            search_records: 1,
            search_features: 1,
            strategies: vec![],
            search_ms: 0,
            graft_ms: 0,
            candidates_generated: 1,
            candidates_discarded: 1,
            discarded: vec![DiscardRecord {
                id: "cafe".into(),
                reason: "grafted creature is invalid: ValidationError (NEURON_ORDER): \
                         const-1) type constant after hidden neuron [neuron index 4]"
                    .into(),
            }],
            candidates: vec![],
            screen: None,
            full: None,
            winner: None,
            improvement: None,
            accepted: false,
            new_incumbent_checksum: None,
            screen_false_positives: 0,
            screen_false_negatives: 0,
            scorer_error: None,
        };
        let line = JournalLine::Experiment(Box::new(record));
        let text = serde_json::to_string(&line).unwrap();
        assert!(text.contains("NEURON_ORDER"), "{text}");
        assert!(text.contains("\"discarded\""), "{text}");
        assert_eq!(serde_json::from_str::<JournalLine>(&text).unwrap(), line);
        // A journal written before the field existed still reads.
        let mut older: serde_json::Value = serde_json::from_str(&text).unwrap();
        older.as_object_mut().unwrap().remove("discarded");
        let JournalLine::Experiment(back) = serde_json::from_value(older).unwrap() else {
            panic!("expected an experiment record");
        };
        assert!(back.discarded.is_empty());
    }
}
