//! NEAT-AI-scorer integration — the final judge.
//!
//! The external `rust_scorer` binary is invoked in directory mode:
//! `rust_scorer [--cohort | --sample-rate R --sample-phase P] <creatures> <training-dir>`
//! and prints one JSON object keyed by creature file stem. Any failure —
//! non-zero exit, malformed JSON, missing `baseline` entry, non-finite score —
//! is an error. Nothing here ever guesses a score.
//!
//! Running the binary and parsing its output belong to `neat_cli::scorer` in
//! NEAT-AI-core (NEAT-AI-core#1104). The reserved flags, the cohort contract
//! and the full-corpus checks belong here.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};

use neat_cli::scorer as core_scorer;
pub use neat_cli::scorer::{ScoreResult, ScorerMode};

/// How the scorer executed an exact cohort request (its documented stderr contract).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "camelCase")]
pub enum CohortExecution {
    /// The scorer shared computation across the cohort.
    Hosted,
    /// The scorer could not host the cohort and scored the directory normally.
    DirectoryFallback {
        /// Scorer-reported reason for falling back.
        reason: String,
    },
}

/// Exact ranking scores and their execution provenance; these never authorise acceptance.
#[derive(Debug, Clone, PartialEq)]
pub struct CohortScores {
    /// Full-corpus scores keyed by creature stem.
    pub scores: BTreeMap<String, ScoreResult>,
    /// Hosted or documented fallback.
    pub execution: CohortExecution,
}

/// Scorer failure — always fail closed.
#[derive(Debug, Clone, PartialEq)]
pub enum ScorerError {
    /// Cohort scoring was requested from an implementation that lacks it.
    UnsupportedCohort,
    /// Could not spawn the binary.
    Spawn(String),
    /// Non-zero exit.
    Failed {
        /// Exit status description.
        status: String,
        /// Tail of stderr.
        stderr: String,
    },
    /// Output was not the expected JSON.
    Malformed(String),
    /// Reserved `baseline` stem missing from output.
    MissingBaseline,
    /// A score/error was NaN/∞.
    NonFinite(String),
}

impl fmt::Display for ScorerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedCohort => write!(f, "scorer does not support --cohort"),
            Self::Spawn(m) => write!(f, "cannot run scorer: {m}"),
            Self::Failed { status, stderr } => write!(f, "scorer failed ({status}): {stderr}"),
            Self::Malformed(m) => write!(f, "scorer output malformed: {m}"),
            Self::MissingBaseline => write!(f, "scorer output has no `baseline` entry"),
            Self::NonFinite(k) => write!(f, "scorer returned a non-finite result for `{k}`"),
        }
    }
}

impl std::error::Error for ScorerError {}

impl From<core_scorer::ScorerError> for ScorerError {
    fn from(e: core_scorer::ScorerError) -> Self {
        use core_scorer::ScorerError as Core;
        match e {
            Core::Spawn(m) => Self::Spawn(m),
            Core::Failed { status, stderr } => Self::Failed { status, stderr },
            Core::Malformed(m) => Self::Malformed(m),
            Core::MissingBaseline => Self::MissingBaseline,
            Core::NonFinite(k) => Self::NonFinite(k),
        }
    }
}

/// Scores a directory of creature JSON files in one corpus pass.
pub trait DirectoryScorer {
    /// Probe once per exact run; older implementations retain the legacy pipeline.
    fn supports_cohort(&self) -> Result<bool, ScorerError> {
        Ok(false)
    }

    /// Rank a directory on the full corpus using the scorer's cohort mode.
    fn score_cohort(
        &self,
        _creature_dir: &Path,
        _training_dir: &Path,
    ) -> Result<CohortScores, ScorerError> {
        Err(ScorerError::UnsupportedCohort)
    }

    /// Score every `*.json` in `creature_dir` against `training_dir`.
    fn score_directory(
        &self,
        creature_dir: &Path,
        training_dir: &Path,
        mode: ScorerMode,
    ) -> Result<BTreeMap<String, ScoreResult>, ScorerError>;

    /// Stable identity of the scorer (binary digest or test label) for the
    /// baseline record.
    fn identity(&self) -> String;
}

/// The real `rust_scorer` binary.
#[derive(Debug, Clone)]
pub struct ExternalScorer {
    /// Path (or `$PATH` name) of the scorer binary.
    pub binary: PathBuf,
    /// Backend/cost arguments passed verbatim; cohort, sampling and protocol flags are reserved.
    pub extra_args: Vec<String>,
}

impl ExternalScorer {
    /// Scorer at `binary` with no extra arguments.
    pub fn new(binary: impl Into<PathBuf>) -> Self {
        Self {
            binary: binary.into(),
            extra_args: Vec::new(),
        }
    }

    /// Core's runner for this binary and these arguments.
    fn runner(&self) -> core_scorer::ExternalScorer {
        core_scorer::ExternalScorer {
            binary: self.binary.clone(),
            extra_args: self.extra_args.clone(),
        }
    }

    fn invoke(
        &self,
        creatures: &Path,
        training: &Path,
        mode: ScorerMode,
    ) -> Result<core_scorer::ScorerRun, ScorerError> {
        // These flags belong to this adapter: extra arguments must not turn a
        // verification into a sample, cohort, or a different scorer protocol.
        for arg in &self.extra_args {
            let flag = arg.split('=').next().unwrap_or(arg);
            if matches!(
                flag,
                "--cohort"
                    | "--sample-rate"
                    | "--sample-phase"
                    | "--race-stdio"
                    | "--creature-stdin"
                    | "--ensemble"
                    | "--perturb-sigma"
            ) {
                return Err(ScorerError::Malformed(format!(
                    "scorer argument {flag} is controlled by Forests"
                )));
            }
        }
        Ok(self.runner().score_directory(creatures, training, mode)?)
    }
}

/// Reject incomplete, unexpected, non-finite or sampled full-corpus results.
pub(crate) fn validate_scores<'a>(
    scores: &BTreeMap<String, ScoreResult>,
    candidate_ids: impl IntoIterator<Item = &'a str>,
    full_records: Option<u64>,
) -> Result<(), ScorerError> {
    if !scores.contains_key("baseline") {
        return Err(ScorerError::MissingBaseline);
    }
    let mut expected: BTreeSet<&str> = candidate_ids.into_iter().collect();
    expected.insert("baseline");
    for id in &expected {
        if !scores.contains_key(*id) {
            return Err(ScorerError::Malformed(format!("missing result for `{id}`")));
        }
    }
    for id in scores.keys() {
        if !expected.contains(id.as_str()) {
            return Err(ScorerError::Malformed(format!(
                "unexpected result for `{id}`"
            )));
        }
    }
    core_scorer::check_finite(scores)?;
    if let Some(records) = full_records {
        for (id, result) in scores {
            if result.sample_rate.is_some() || records == 0 || result.record_count != records {
                return Err(ScorerError::Malformed(format!(
                    "`{id}` did not score the full corpus: expected {records} records without sampling, got {} (sample rate {:?})",
                    result.record_count, result.sample_rate
                )));
            }
        }
    }
    Ok(())
}

fn cohort_execution(stderr: &str) -> Result<CohortExecution, ScorerError> {
    let mut notes = stderr.lines().filter(|line| line.starts_with("[cohort] "));
    let note = notes
        .next()
        .ok_or_else(|| ScorerError::Malformed("missing cohort execution note".into()))?;
    if notes.next().is_some() {
        return Err(ScorerError::Malformed(
            "multiple cohort execution notes".into(),
        ));
    }
    if let Some(reason) = note.strip_prefix("[cohort] fallback to directory mode: ")
        && !reason.trim().is_empty()
    {
        return Ok(CohortExecution::DirectoryFallback {
            reason: reason.to_string(),
        });
    }
    if note.starts_with("[cohort] hosted ") {
        return Ok(CohortExecution::Hosted);
    }
    Err(ScorerError::Malformed(
        "unrecognised cohort execution note".into(),
    ))
}

impl DirectoryScorer for ExternalScorer {
    fn supports_cohort(&self) -> Result<bool, ScorerError> {
        let mut cmd = Command::new(&self.binary);
        cmd.arg("--help");
        let out = self.runner().run(&mut cmd)?;
        Ok(String::from_utf8_lossy(&out.stdout)
            .split_whitespace()
            .any(|word| word == "--cohort"))
    }

    fn score_cohort(
        &self,
        creature_dir: &Path,
        training_dir: &Path,
    ) -> Result<CohortScores, ScorerError> {
        let run = self.invoke(creature_dir, training_dir, ScorerMode::Cohort)?;
        Ok(CohortScores {
            scores: run.results,
            execution: cohort_execution(&run.stderr)?,
        })
    }

    fn score_directory(
        &self,
        creature_dir: &Path,
        training_dir: &Path,
        mode: ScorerMode,
    ) -> Result<BTreeMap<String, ScoreResult>, ScorerError> {
        // A cohort run always goes through the method that checks its note.
        if mode == ScorerMode::Cohort {
            return Ok(self.score_cohort(creature_dir, training_dir)?.scores);
        }
        Ok(self.invoke(creature_dir, training_dir, mode)?.results)
    }

    fn identity(&self) -> String {
        match std::fs::read(&self.binary) {
            Ok(bytes) => format!("sha256:{}", &crate::incumbent::sha256_hex(&bytes)[..16]),
            Err(_) => format!("path:{}", self.binary.display()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neat_cli::scorer::parse_scorer_output;

    #[test]
    fn every_runner_failure_keeps_its_meaning_and_message() {
        use core_scorer::ScorerError as Core;
        let failed = Core::Failed {
            status: "exit 1".into(),
            stderr: "bad flag".into(),
        };
        for (core, expected) in [
            (Core::Spawn("x".into()), ScorerError::Spawn("x".into())),
            (
                failed,
                ScorerError::Failed {
                    status: "exit 1".into(),
                    stderr: "bad flag".into(),
                },
            ),
            (
                Core::Malformed("x".into()),
                ScorerError::Malformed("x".into()),
            ),
            (Core::MissingBaseline, ScorerError::MissingBaseline),
            (
                Core::NonFinite("c".into()),
                ScorerError::NonFinite("c".into()),
            ),
        ] {
            let message = core.to_string();
            let mapped = ScorerError::from(core);
            assert_eq!(mapped, expected);
            assert_eq!(mapped.to_string(), message);
        }
    }

    #[test]
    fn spawn_failure_is_reported() {
        let sc = ExternalScorer::new("/definitely/not/a/scorer");
        let tmp = tempfile::tempdir().unwrap();
        assert!(matches!(
            sc.score_directory(tmp.path(), tmp.path(), ScorerMode::Full),
            Err(ScorerError::Spawn(_))
        ));
    }

    #[test]
    fn complete_full_results_require_the_expected_stems_and_unsampled_record_counts() {
        let valid = parse_scorer_output(
            r#"{
            "baseline":{"score":0.9,"error":0.1,"recordCount":4},
            "candidate":{"score":0.95,"error":0.05,"recordCount":4}}
        "#,
        )
        .unwrap();
        validate_scores(&valid, ["candidate"], Some(4)).unwrap();
        let mut missing = valid.clone();
        missing.remove("candidate");
        assert!(matches!(validate_scores(&missing, ["candidate"], Some(4)),
            Err(ScorerError::Malformed(ref m)) if m.contains("missing result for `candidate`")));
        let mut unexpected = valid.clone();
        unexpected.insert("other".into(), valid["candidate"].clone());
        assert!(
            matches!(validate_scores(&unexpected, ["candidate"], Some(4)),
            Err(ScorerError::Malformed(ref m)) if m.contains("unexpected result for `other`"))
        );
        let mut missing_baseline = valid.clone();
        missing_baseline.remove("baseline");
        assert_eq!(
            validate_scores(&missing_baseline, ["candidate"], Some(4)),
            Err(ScorerError::MissingBaseline)
        );
        for sample_rate in [None, Some(0.05)] {
            let mut partial = valid.clone();
            let candidate = partial.get_mut("candidate").unwrap();
            candidate.sample_rate = sample_rate;
            candidate.record_count = if sample_rate.is_some() { 4 } else { 3 };
            assert!(matches!(validate_scores(&partial, ["candidate"], Some(4)),
                Err(ScorerError::Malformed(ref m)) if m.contains("did not score the full corpus")));
            validate_scores(&partial, ["candidate"], None).unwrap();
        }
        assert!(matches!(
            validate_scores(&valid, ["candidate"], Some(0)),
            Err(ScorerError::Malformed(_))
        ));
        let mut non_finite = valid.clone();
        non_finite.get_mut("candidate").unwrap().error = f64::INFINITY;
        assert_eq!(
            validate_scores(&non_finite, ["candidate"], Some(4)),
            Err(ScorerError::NonFinite("candidate".into()))
        );
    }

    #[test]
    fn cohort_execution_notes_distinguish_hosting_fallback_and_unknown_output() {
        assert_eq!(
            cohort_execution(
                "noise\n[cohort] hosted 5 creatures: 9 neuron activations per record\n"
            )
            .unwrap(),
            CohortExecution::Hosted
        );
        assert_eq!(
            cohort_execution("[cohort] fallback to directory mode: cost MAE is not hosted\n")
                .unwrap(),
            CohortExecution::DirectoryFallback {
                reason: "cost MAE is not hosted".into()
            }
        );
        for (stderr, cause) in [
            ("no cohort note", "missing"),
            ("[cohort] fallback to directory mode: ", "unrecognised"),
            ("[cohort] unknown result", "unrecognised"),
            (
                "[cohort] hosted 5 creatures\n[cohort] fallback to directory mode: MAE",
                "multiple",
            ),
            ("prefix [cohort] hosted 5 creatures", "missing"),
        ] {
            assert!(
                matches!(cohort_execution(stderr), Err(ScorerError::Malformed(ref m)) if m.contains(cause)),
                "{stderr}"
            );
        }
    }
}
