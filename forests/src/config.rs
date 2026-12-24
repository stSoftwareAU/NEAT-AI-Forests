//! Run configuration — every knob the CLI exposes, with defaults.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::histogram::StumpKind;

/// Default wall-clock budget (45 minutes, matching Lamarck's stale-champion economics).
pub const DEFAULT_TIMEOUT_SECONDS: u64 = 45 * 60;
/// Default strict minimum authoritative improvement (NEAT-AI / Lamarck convention).
pub const DEFAULT_MIN_IMPROVEMENT: f64 = 1e-6;
/// Default screen sample rate.
pub const DEFAULT_SCREEN_SAMPLE_RATE: f64 = 0.05;
/// Default records streamed per chunk.
pub const DEFAULT_CHUNK_RECORDS: usize = 4096;
/// Default in-memory search sample (records). `0` streams the full corpus.
pub const DEFAULT_SEARCH_RECORDS: u64 = 200_000;

/// Candidate ranking policy. Exact ranking is experimental until the production A/B passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum RankingMode {
    /// Sample screen followed by ordinary full-corpus promotion.
    #[default]
    Legacy,
    /// Full-corpus cohort ranking, then ordinary winner/parent verification.
    Exact,
}

/// Default cap on the total depth of a refined path (Issue #140).
pub const DEFAULT_REFINE_MAX_DEPTH: usize = 6;

fn default_refine_max_depth() -> usize {
    DEFAULT_REFINE_MAX_DEPTH
}

fn default_true() -> bool {
    true
}

fn default_readout_records() -> u64 {
    crate::readout::DEFAULT_READOUT_RECORDS
}

fn default_refit_records() -> u64 {
    crate::refit::DEFAULT_REFIT_RECORDS
}

/// Default refit step multipliers (Issue #137).
pub const DEFAULT_REFIT_STEPS: [f64; 3] = [0.25, 0.5, 1.0];
/// Default refit ridge strengths (Issue #137).
pub const DEFAULT_REFIT_RIDGES: [f64; 2] = [1.0, 0.1];

fn is_default_policy(p: &crate::arms::ArmPolicy) -> bool {
    *p == crate::arms::ArmPolicy::Default
}

fn default_leaf_policy() -> crate::arms::ArmPolicy {
    crate::arms::ArmPolicy::Default
}

fn default_refit_steps() -> Vec<f64> {
    DEFAULT_REFIT_STEPS.to_vec()
}

fn default_refit_ridges() -> Vec<f64> {
    DEFAULT_REFIT_RIDGES.to_vec()
}

/// Tree growth policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum GrowthPolicy {
    /// Expand every leaf at the current depth in one pass.
    #[default]
    LevelWise,
    /// Expand only the leaf with the best split each pass.
    BestFirst,
}

/// Row sampling for the in-memory search set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum RowSampling {
    /// Deterministic stride (every k-th record).
    #[default]
    Stride,
    /// Uniform random subset (seeded).
    Uniform,
    /// Stratified by residual sign/magnitude quantile (seeded).
    Stratified,
    /// Probability ∝ |residual| (seeded) — records carry importance weights.
    ResidualWeighted,
}

/// Which bias-1 constants a graft's `IF` nodes hang off (Issue #56); defined
/// once in Rebase (Issue #184).
pub use neat_ai_rebase::forest::GraftConstants;

/// Feature subset selection per search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum FeatureSelection {
    /// All features.
    #[default]
    All,
    /// Random subset (seeded).
    Random,
    /// Top features by |correlation(feature bin, residual)| on the search set.
    ErrorRanked,
}

/// How a correction reaches both branches of an `IF` anchor (Issue #68).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
#[clap(rename_all = "kebab-case")]
pub enum IfCorrection {
    /// The root feeds the `positive` branch and an IDENTITY relay carries the
    /// same value into the `negative` one.
    ///
    /// One neuron per graft. Kept for creatures that must load under
    /// @stsoftware/neat-ai older than 6.6.40, which silently drops one of a
    /// typed pair.
    Relay,
    /// The root feeds both branches directly, as two synapses of different
    /// roles between the same ordered pair.
    ///
    /// Mathematically identical and one neuron cheaper — about `1.1e-7` of
    /// score per accepted patch, and the complexity penalty stops growing a
    /// neuron at a time with every graft.
    ///
    /// The default since every engine agrees on it: `neat_core` 0.10.6 keys
    /// uniqueness by `(fromUUID, toUUID, type)` (NEAT-AI-core#577),
    /// `rust_scorer` sums both roles, and @stsoftware/neat-ai **6.6.40** keeps
    /// both on load (NEAT-AI#3873). Anything older silently keeps one — a
    /// six-synapse creature loading as five, with no error — so a creature
    /// emitted this way must not be given to an engine behind that version.
    TypedPair,
}

/// Complete configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ForestsConfig {
    /// Source creature path (read-only).
    pub creature: PathBuf,
    /// Training corpus directory.
    pub training_data: PathBuf,
    /// Output directory (`best.json`, `experiments.jsonl`, `winners/`, `workspace/`).
    pub output_dir: PathBuf,
    /// Where caches live (defaults to the training directory).
    pub cache_dir: Option<PathBuf>,
    /// Scorer binary.
    pub scorer_path: PathBuf,
    /// Extra scorer arguments.
    pub scorer_args: Vec<String>,
    /// Wall-clock budget.
    pub timeout: Duration,
    /// Maximum iterations (`None` = until timeout).
    pub max_iterations: Option<u64>,
    /// RNG seed (`None` = drawn).
    pub seed: Option<u64>,
    /// Quantisation factor every new condition is put on (Issue #177).
    /// `None` = drawn per run from
    /// [`neat_core::condition_quantise::CONDITION_QUANTISE_FACTORS`] by the
    /// seed; there is no unquantised setting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantise_factor: Option<f64>,
    /// Strict minimum authoritative improvement.
    pub min_improvement: f64,
    /// Bins per observation.
    pub bins: usize,
    /// Bin-cache sample records.
    pub bin_sample_records: u64,
    /// Bin-cache memory budget (bytes).
    pub bin_memory_budget_bytes: usize,
    /// Records per streaming chunk.
    pub chunk_records: usize,
    /// Threads for residual extraction and CPU histogram accumulation.
    pub analysis_threads: usize,
    /// In-memory search records (`0` = stream the full corpus each pass).
    pub search_records: u64,
    /// Row sampling scheme for the search set.
    pub row_sampling: RowSampling,
    /// Feature selection scheme.
    pub feature_selection: FeatureSelection,
    /// Fraction of features kept under `random` / `error-ranked` selection.
    pub feature_fraction: f64,
    /// Minimum records per corrected leaf.
    pub min_leaf_records: f64,
    /// Clamp on |leaf correction|.
    pub max_correction: f64,
    /// Minimum proxy gain.
    pub min_gain: f64,
    /// Stump kinds searched.
    pub stump_kinds: Vec<StumpKind>,
    /// Top-K stumps taken from each search.
    pub top_k: usize,
    /// Diversity cap per feature (0 = unlimited).
    pub max_per_feature: usize,
    /// Maximum tree depth (1 = stumps only).
    pub max_depth: usize,
    /// Growth policy for depth > 1.
    pub growth: GrowthPolicy,
    /// How a correction reaches both branches of an `IF` anchor (Issue #68).
    pub if_correction: IfCorrection,
    /// Distinct stump features grown into trees each iteration, on top of the
    /// unconstrained best-first tree (Issue #63).
    ///
    /// Trees are the most valuable thing a full-corpus scorer call can be spent
    /// on — `3.5e-5` of score per call at depth 3 against `2.1e-6` for a stump,
    /// measured over 23 production runs — so the supply of them is worth
    /// tuning. More roots means more trees competing for the same capped
    /// cohort.
    pub tree_roots: usize,
    /// Leaf magnitude scales tried around the analytical optimum.
    pub magnitude_scales: Vec<f32>,
    /// Threshold jitter: neighbouring bin offsets tried around each top stump.
    pub threshold_jitter: usize,
    /// Random stump candidates per iteration (first-class controls).
    pub random_candidates: usize,
    /// Oblique (2–3 feature) candidates per iteration (0 = off).
    pub oblique_candidates: usize,
    /// Leaves already on the creature split per iteration (Issue #140; 0 =
    /// off).
    ///
    /// The trees are read back from the creature's structure, so patches from
    /// every host and every earlier run are candidates. Each chosen leaf gets
    /// a stump and, where the depth cap leaves room, a deeper subtree, fed into
    /// the leaf's own branch sum.
    #[serde(default)]
    pub refine_leaves: usize,
    /// Largest total depth a refined path may reach (Issue #140).
    #[serde(default = "default_refine_max_depth")]
    pub refine_max_depth: usize,
    /// Conditions in the linear-leaf pool per iteration (Issue #138; 0 =
    /// off). Each gets an intercept and a slope on its best second input per
    /// side; the best `R` pairs become candidates.
    #[serde(default)]
    pub linear_leaf_conditions: usize,
    /// Hidden neurons offered to the search as extra split columns per
    /// iteration (Issue #139; 0 = off).
    #[serde(default)]
    pub hidden_features: usize,
    /// Refit every leaf on the creature in one solve every this many
    /// iterations on each output, counted per output (Issue #137; 0 = off).
    ///
    /// Whatever the cadence, a refit also runs on each output's first
    /// iteration when the incumbent was last refitted on another corpus (or
    /// never), since that is when every leaf is slightly stale at once.
    #[serde(default)]
    pub refit_every: u64,
    /// Search-set rows held in memory for the refit solve (0 = all).
    #[serde(default = "default_refit_records")]
    pub refit_records: u64,
    /// Step multipliers tried on the refit's least-squares step.
    #[serde(default = "default_refit_steps")]
    pub refit_steps: Vec<f64>,
    /// Ridge strengths tried, relative to each leaf's own curvature (the
    /// zero step is the incumbent).
    #[serde(default = "default_refit_ridges")]
    pub refit_ridges: Vec<f64>,
    /// Refit the MINIMUM readout chain and equal IF pairs, offered each iteration ahead of the grafts
    /// (Issue #158). On by default so existing Forests runs pick it up with
    /// no new scheduler; skipped under `--enhancements`, since a weight edit
    /// is not a patch Rebase can replay.
    #[serde(default = "default_true")]
    pub readout_refit: bool,
    /// Corpus records the readout pass fits on, stride-sampled (0 = whole
    /// corpus). Ranking on a sample never accepts — the scorer gate does.
    #[serde(default = "default_readout_records")]
    pub readout_records: u64,
    /// Boosting rounds on the in-memory sample: after the best patch is chosen
    /// its correction is subtracted from the sample residuals and the search
    /// repeats, producing a bundle whose prefixes are verified in one scorer
    /// call (1 = off).
    pub boost_rounds: usize,
    /// Combination candidates: stack the top-2…top-N distinct-feature
    /// discoveries on one clone, and carry forward the previous iteration's
    /// near-winners (0 = off).
    pub combo_candidates: usize,
    /// Maximum candidates grafted per iteration.
    pub candidates: usize,
    /// Who owns a graft's three bias-1 constants (Issue #56).
    pub graft_constants: GraftConstants,
    /// Candidate ranking policy; older configurations retain the legacy path.
    #[serde(default)]
    pub ranking_mode: RankingMode,
    /// Screen sample rate (`None` disables it); diagnostic only under exact ranking.
    pub screen_sample_rate: Option<f64>,
    /// Screen promotion threshold on sampled Δscore.
    pub screen_threshold: f64,
    /// Maximum candidates promoted to full scoring.
    pub promote_count: usize,
    /// Legacy bypass quota; in exact mode enables diagnostic screening and seeded bypass measurement.
    pub explore_quota: usize,
    /// Tolerated |same-call full baseline − authoritative baseline|.
    pub baseline_drift_epsilon: f64,
    /// Parity abs tolerance (`None` = skip parity).
    pub parity_abs: Option<f64>,
    /// Parity rel tolerance.
    pub parity_rel: f64,
    /// Keep per-iteration candidate directories.
    pub preserve_candidates: bool,
    /// Consecutive scorer failures tolerated before aborting.
    pub max_consecutive_scorer_failures: u32,
    /// File every accepted patch as a Rebase enhancement bundle beside
    /// `best.json` (stSoftwareAU/NEAT-AI-Rebase#65).
    ///
    /// Off by default: it changes how a run *publishes*, never what it
    /// searches for or accepts. With it on, `enhancements.json` is written when
    /// the run accepted anything, and the caller rebases it onto a freshly
    /// fetched champion rather than publishing this run's own descendant.
    #[serde(default)]
    pub enhancements: bool,
    /// Candidate-family flags the caller left unset (Issue #147): drawn at
    /// random from the run seed ([`crate::arms::ArmPolicy::Draw`]) or left
    /// off under `--no-random-arms`. An arm missing here was given
    /// explicitly. Empty — nothing drawn — for a programmatic config, and
    /// emptied once [`crate::arms::resolve`] has run.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub arm_policy: BTreeMap<crate::arms::Arm, crate::arms::ArmPolicy>,
    /// How constant residual leaves are fitted (Issue #202). `None` = decided
    /// by `leaf_shrinkage_policy`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_shrinkage: Option<crate::shrinkage::LeafShrinkageMode>,
    /// Prior strength `K` in search records (Issue #202). `None` = drawn when
    /// shrinkage is on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_prior_strength: Option<f64>,
    /// What an unset `leaf_shrinkage` means: drawn from the run seed, or off
    /// (Issue #202). Off for a programmatic config.
    #[serde(
        default = "default_leaf_policy",
        skip_serializing_if = "is_default_policy"
    )]
    pub leaf_shrinkage_policy: crate::arms::ArmPolicy,
    /// Shared learnings cache root (`None` = the cache is off, Issue #60).
    ///
    /// What worked and what failed is written here as one append-only file per
    /// host, and every host's file is read back, so a fleet that shares the
    /// directory — through a git repository, say — re-applies each other's wins
    /// even after the fittest creature has moved on.
    pub learnings_dir: Option<PathBuf>,
    /// Name this machine files its learnings under (`None` = the hostname).
    pub learnings_host: Option<String>,
    /// Cached candidates replayed per iteration (0 = write only, never read).
    pub learnings_replay: usize,
    /// How long a candidate that only ever failed is left alone before it is
    /// offered again.
    pub learnings_retry_after_secs: u64,
}

impl Default for ForestsConfig {
    fn default() -> Self {
        Self {
            creature: "creature.json".into(),
            training_data: "training".into(),
            output_dir: ".".into(),
            cache_dir: None,
            scorer_path: "rust_scorer".into(),
            scorer_args: Vec::new(),
            timeout: Duration::from_secs(DEFAULT_TIMEOUT_SECONDS),
            max_iterations: None,
            seed: None,
            quantise_factor: None,
            min_improvement: DEFAULT_MIN_IMPROVEMENT,
            bins: crate::bins::DEFAULT_BINS,
            bin_sample_records: crate::bins::DEFAULT_BIN_SAMPLE_RECORDS,
            bin_memory_budget_bytes: crate::bins::DEFAULT_BIN_MEMORY_BUDGET_BYTES,
            chunk_records: DEFAULT_CHUNK_RECORDS,
            analysis_threads: 4,
            search_records: DEFAULT_SEARCH_RECORDS,
            row_sampling: RowSampling::Stride,
            feature_selection: FeatureSelection::All,
            feature_fraction: 0.25,
            min_leaf_records: 50.0,
            max_correction: 1.0,
            min_gain: 0.0,
            stump_kinds: StumpKind::ALL.to_vec(),
            top_k: 16,
            max_per_feature: 2,
            max_depth: 3,
            growth: GrowthPolicy::BestFirst,
            if_correction: IfCorrection::TypedPair,
            tree_roots: 8,
            magnitude_scales: vec![1.0, 0.5, 0.25],
            threshold_jitter: 0,
            random_candidates: 4,
            oblique_candidates: 0,
            refine_leaves: 0,
            refine_max_depth: DEFAULT_REFINE_MAX_DEPTH,
            linear_leaf_conditions: 0,
            hidden_features: 0,
            refit_every: 0,
            refit_records: crate::refit::DEFAULT_REFIT_RECORDS,
            refit_steps: default_refit_steps(),
            refit_ridges: default_refit_ridges(),
            readout_refit: true,
            readout_records: crate::readout::DEFAULT_READOUT_RECORDS,
            combo_candidates: 4,
            boost_rounds: 1,
            candidates: 64,
            ranking_mode: RankingMode::Legacy,
            graft_constants: GraftConstants::Shared,
            screen_sample_rate: Some(DEFAULT_SCREEN_SAMPLE_RATE),
            screen_threshold: 0.0,
            promote_count: 8,
            explore_quota: 1,
            baseline_drift_epsilon: 1e-6,
            parity_abs: Some(1e-7),
            parity_rel: 1e-4,
            preserve_candidates: false,
            max_consecutive_scorer_failures: 3,
            enhancements: false,
            arm_policy: BTreeMap::new(),
            leaf_shrinkage: None,
            leaf_prior_strength: None,
            leaf_shrinkage_policy: default_leaf_policy(),
            learnings_dir: None,
            learnings_host: None,
            learnings_replay: 8,
            learnings_retry_after_secs: crate::learnings::DEFAULT_RETRY_AFTER_SECS,
        }
    }
}

impl ForestsConfig {
    /// Validate cross-field constraints; error messages name the flag.
    pub fn validate(&self) -> Result<(), String> {
        if let Some(f) = self.quantise_factor {
            neat_core::condition_quantise::validate_condition_factor(f)
                .map_err(|e| format!("--quantise-factor: {e}"))?;
        }
        if let Some(k) = self.leaf_prior_strength {
            crate::shrinkage::validate_prior_strength(k)?;
        }
        if self.bins < 2 || self.bins > crate::bins::MAX_BINS {
            return Err(format!("--bins must be in 2..={}", crate::bins::MAX_BINS));
        }
        if let Some(r) = self.screen_sample_rate
            && !(r > 0.0 && r < 1.0)
        {
            return Err("--screen-sample-rate must be in (0, 1); use 0 to disable".into());
        }
        if self.min_improvement <= 0.0 || self.min_improvement.is_nan() {
            return Err("--min-improvement must be > 0".into());
        }
        if self.max_depth == 0 || self.max_depth > 3 {
            return Err("--max-depth must be 1, 2 or 3".into());
        }
        if self.boost_rounds == 0 || self.boost_rounds > 8 {
            return Err("--boost-rounds must be in 1..=8".into());
        }
        if self.candidates == 0 {
            return Err("--candidates must be > 0".into());
        }
        if self.analysis_threads == 0 {
            return Err("--analysis-threads must be > 0".into());
        }
        if !(self.feature_fraction > 0.0 && self.feature_fraction <= 1.0) {
            return Err("--feature-fraction must be in (0, 1]".into());
        }
        if self.stump_kinds.is_empty() {
            return Err("--stump-kinds must name at least one kind".into());
        }
        if self.magnitude_scales.is_empty() || self.magnitude_scales.iter().any(|s| !s.is_finite())
        {
            return Err("--magnitude-scales must be finite and non-empty".into());
        }
        if self.max_correction <= 0.0 || self.max_correction.is_nan() {
            return Err("--max-correction must be > 0".into());
        }
        if self.refine_max_depth < 2 || self.refine_max_depth > 16 {
            return Err("--refine-max-depth must be in 2..=16".into());
        }
        if self.refine_leaves > 0 && self.enhancements {
            // A refinement attaches to a parent by UUID; NEAT-AI-Rebase's
            // adapter cannot replay that yet, and a bundle missing an accepted
            // patch is refused, so the two cannot be on together.
            return Err(
                "--refine-leaves cannot be combined with --enhancements until NEAT-AI-Rebase can replay refinements"
                    .into(),
            );
        }
        if self.refit_steps.is_empty()
            || self
                .refit_steps
                .iter()
                .any(|s| !(s.is_finite() && *s > 0.0))
        {
            return Err("--refit-steps must be finite, positive and non-empty".into());
        }
        if self.refit_ridges.is_empty()
            || self
                .refit_ridges
                .iter()
                .any(|r| !(r.is_finite() && *r >= 0.0))
        {
            return Err("--refit-ridges must be finite, non-negative and non-empty".into());
        }
        if self.linear_leaf_conditions > 0 && self.enhancements {
            // A linear leaf carries input edges in its branch sums;
            // NEAT-AI-Rebase's adapter cannot replay that yet.
            return Err(
                "--linear-leaf-conditions cannot be combined with --enhancements until NEAT-AI-Rebase can replay linear leaves"
                    .into(),
            );
        }
        if self.hidden_features > 0 && self.enhancements {
            // A hidden-source term names a neuron by UUID; NEAT-AI-Rebase's
            // adapter cannot replay that yet.
            return Err(
                "--hidden-features cannot be combined with --enhancements until NEAT-AI-Rebase can replay hidden-source patches"
                    .into(),
            );
        }
        if self.refit_every > 0 && self.enhancements {
            // A refit changes weights, not structure, so there is no patch for
            // NEAT-AI-Rebase to carry; re-run it on the moved champion instead.
            return Err(
                "--refit-every cannot be combined with --enhancements: a refit is not a patch Rebase can replay; re-run it on the champion instead"
                    .into(),
            );
        }
        Ok(())
    }

    /// Cache directory (defaults to the training directory).
    pub fn cache_dir(&self) -> PathBuf {
        self.cache_dir
            .clone()
            .unwrap_or_else(|| self.training_data.clone())
    }

    /// Search controls derived from the config.
    pub fn search_controls(&self) -> crate::histogram::SearchControls {
        crate::histogram::SearchControls {
            min_leaf_records: self.min_leaf_records,
            max_correction: self.max_correction,
            min_gain: self.min_gain,
            kinds: self.stump_kinds.clone(),
            top_k: self.top_k,
            max_per_feature: self.max_per_feature,
            leaf_prior: match self.leaf_shrinkage {
                Some(crate::shrinkage::LeafShrinkageMode::Bayes) => {
                    self.leaf_prior_strength.unwrap_or(0.0)
                }
                _ => 0.0,
            },
        }
    }

    /// Parity policy derived from the config.
    pub fn parity_policy(&self) -> crate::baseline::ParityPolicy {
        match self.parity_abs {
            Some(abs) => crate::baseline::ParityPolicy::Abort {
                abs,
                rel: self.parity_rel,
            },
            None => crate::baseline::ParityPolicy::Skip,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn old_configurations_keep_legacy_ranking_and_exact_mode_requires_an_explicit_choice() {
        let mut value = serde_json::to_value(ForestsConfig::default()).unwrap();
        value.as_object_mut().unwrap().remove("rankingMode");
        let old: ForestsConfig = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(old.ranking_mode, RankingMode::Legacy);
        assert_eq!(
            (old.candidates, old.tree_roots, old.combo_candidates),
            (64, 8, 4)
        );
        assert_eq!(old.magnitude_scales, vec![1.0, 0.5, 0.25]);
        value["rankingMode"] = serde_json::json!("exact");
        assert_eq!(
            serde_json::from_value::<ForestsConfig>(value.clone())
                .unwrap()
                .ranking_mode,
            RankingMode::Exact
        );
        value["rankingMode"] = serde_json::json!("unknown");
        assert!(
            serde_json::from_value::<ForestsConfig>(value)
                .unwrap_err()
                .to_string()
                .contains("unknown variant")
        );
    }

    #[test]
    fn defaults_validate_and_bad_values_name_the_flag() {
        let c = ForestsConfig::default();
        c.validate().unwrap();
        let bad = ForestsConfig {
            screen_sample_rate: Some(1.5),
            ..c.clone()
        };
        assert!(bad.validate().unwrap_err().contains("--screen-sample-rate"));
        let err = ForestsConfig {
            quantise_factor: Some(1.5),
            ..c.clone()
        }
        .validate()
        .unwrap_err();
        assert!(err.starts_with("--quantise-factor: "), "{err}");
        assert!(err.contains("at most 1"), "{err}");
        let bad = ForestsConfig {
            max_depth: 4,
            ..c.clone()
        };
        assert!(bad.validate().unwrap_err().contains("--max-depth"));
        let bad = ForestsConfig {
            refine_max_depth: 1,
            ..c.clone()
        };
        assert!(bad.validate().unwrap_err().contains("--refine-max-depth"));
        let bad = ForestsConfig {
            refine_leaves: 4,
            enhancements: true,
            ..c.clone()
        };
        assert!(bad.validate().unwrap_err().contains("--refine-leaves"));
        let bad = ForestsConfig {
            refit_steps: vec![0.0],
            ..c.clone()
        };
        assert!(bad.validate().unwrap_err().contains("--refit-steps"));
        let bad = ForestsConfig {
            refit_ridges: vec![-1.0],
            ..c.clone()
        };
        assert!(bad.validate().unwrap_err().contains("--refit-ridges"));
        let bad = ForestsConfig {
            refit_every: 5,
            enhancements: true,
            ..c.clone()
        };
        assert!(bad.validate().unwrap_err().contains("--refit-every"));
        let bad = ForestsConfig {
            hidden_features: 8,
            enhancements: true,
            ..c.clone()
        };
        assert!(bad.validate().unwrap_err().contains("--hidden-features"));
        let bad = ForestsConfig {
            linear_leaf_conditions: 8,
            enhancements: true,
            ..c.clone()
        };
        assert!(
            bad.validate()
                .unwrap_err()
                .contains("--linear-leaf-conditions")
        );
        let bad = ForestsConfig { bins: 1, ..c };
        assert!(bad.validate().unwrap_err().contains("--bins"));
    }
}
