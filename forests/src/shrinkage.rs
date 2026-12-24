//! Support-aware leaf shrinkage (Issue #202).
//!
//! A constant leaf fitted as the plain residual mean `S/n` trusts 50 records as
//! much as 50,000. This experiment puts a zero-centred normal prior on the leaf
//! and fits its posterior mean instead:
//!
//! ```text
//! residual ~ N(c, σ²),  c ~ N(0, σ²/K)   ⇒   c = S / (n + K)
//! ```
//!
//! `K` is the prior strength in **search records**: a leaf with `n = K` records
//! is halved, one with `n ≫ K` is left almost alone. `K = 0` is the plain mean,
//! bit for bit. The correction is clamped afterwards exactly as before, and the
//! reported proxy gain is what the applied `c` really buys, `2cS − nc²`, not
//! the posterior's own objective. The estimator itself is
//! [`crate::histogram::leaf_estimate`], shared by the stump, tree, oblique,
//! refinement and boosting searches. Because every gain is evaluated at the
//! shrunk `c`, a rare noisy split loses rank to one with more support.
//!
//! This is a leaf-shrinkage experiment, not full BART: there is no prior on
//! tree structure, no posterior sampling and no estimated σ. The prior assumes
//! independent residuals with one variance.
//!
//! ## Support
//!
//! `n` is the (importance-weighted) record count of the search set. Records
//! next to each other in a corpus are usually correlated, so the *effective*
//! independent support of a leaf is smaller than `n` and `K` shrinks less than
//! its face value suggests. The corpus format carries no group or time key, so
//! no group-aware count can be computed: the run record says so
//! ([`SUPPORT_BASIS`]) instead of implying independence. Importance weights
//! rescale `n` to the corpus, so the run rescales `K` by the mean weight and
//! `K` keeps meaning search records under every `--row-sampling`.
//!
//! ## Which settings a run uses
//!
//! `--leaf-shrinkage off|bayes` and `--leaf-prior-strength K` are used as given,
//! `off` and `0` included. Each one left unset is decided once per run, from the
//! run seed on its own salted stream: `off` (today's behaviour, the control) or
//! `bayes` with equal probability, and `K` from [`LEAF_PRIOR_STRENGTHS`].
//! `--no-random-arms` draws neither: an unset mode is off, and an unset `K`
//! under an explicit `bayes` is [`DEFAULT_LEAF_PRIOR_STRENGTH`]. The produced patches are
//! ordinary constant-leaf `IF` patches, so `--enhancements` carries them.
//!
//! ## Provenance
//!
//! The journal's run header always records the experiment, the control
//! included; the summary records what came of it. Three states are kept apart:
//! *enabled* (the run's mode), *contributed* (candidates whose leaves were
//! fitted this way) and *verified winner* (one of those was accepted by the
//! full-corpus scorer). A contributing patch carries a provenance note, which
//! survives combination, carry-forward and replay and is no part of the patch
//! id; its neurons carry the tag [`LEAF_SHRINKAGE_TAG`].

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::arms::ArmPolicy;
use crate::config::ForestsConfig;
use crate::journal::ExperimentRecord;
use crate::patch::Patch;

/// Neuron tag on every neuron a shrunken-leaf patch adds.
pub const LEAF_SHRINKAGE_TAG: &str = "forests-leaf-shrinkage";

/// The arm's name in the `forests-arms` tag; its value is the effective `K`.
pub const LEAF_SHRINKAGE_ARM: &str = "leaf-shrinkage";

/// Prior strengths an unset `--leaf-prior-strength` is drawn from.
pub const LEAF_PRIOR_STRENGTHS: [f64; 3] = [10.0, 100.0, 1000.0];

/// Prior strength of an explicit `bayes` run that may draw nothing.
pub const DEFAULT_LEAF_PRIOR_STRENGTH: f64 = 100.0;

/// Version of the estimator and the draw. Bump it when either changes, so
/// journals from different versions are never pooled.
pub const LEAF_SHRINKAGE_VERSION: u32 = 1;

/// What `n` counts in this version, and what it does not know.
pub const SUPPORT_BASIS: &str = "search-records; no group key, so correlation is not corrected";

/// Salt on the run seed for this draw. Its own stream, so it shifts neither the
/// other arms, nor the quantisation factor, nor candidate generation.
const SEED_SALT: u64 = 0x1eaf_5421_6b1a_2020;

const NOTE_PREFIX: &str = "leaf-shrinkage=bayes K=";

/// How constant residual leaves are fitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum LeafShrinkageMode {
    /// The plain residual mean `S/n`: the control.
    Off,
    /// The posterior mean `S/(n + K)`.
    Bayes,
}

impl LeafShrinkageMode {
    /// The value as written on the command line.
    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Bayes => "bayes",
        }
    }
}

/// Where a setting's value came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SettingSource {
    /// Given explicitly.
    Set,
    /// Drawn from the run seed.
    Drawn,
    /// Unset with random arms off: the documented default.
    Default,
    /// The prior strength of a run whose mode is off: nothing reads it.
    Inapplicable,
}

impl SettingSource {
    /// Kebab-case label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Set => "set",
            Self::Drawn => "drawn",
            Self::Default => "default",
            Self::Inapplicable => "inapplicable",
        }
    }
}

/// `K` as written in tags, notes and logs.
fn canonical(prior: f64) -> String {
    format!("{prior}")
}

/// Reject a prior strength the estimator cannot use.
pub fn validate_prior_strength(prior: f64) -> Result<(), String> {
    if prior.is_finite() && prior >= 0.0 {
        Ok(())
    } else {
        Err(format!(
            "--leaf-prior-strength must be finite and >= 0 (got {prior})"
        ))
    }
}

/// The experiment as one run resolved it, journalled in the run header.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LeafShrinkageRun {
    /// Experiment version ([`LEAF_SHRINKAGE_VERSION`]).
    pub version: u32,
    /// Compact run id, joining notes and tags back to this record. A digest of
    /// the seed, the settings and both input identities, so a replay of the
    /// same run on the same inputs has the same id.
    pub run_id: String,
    /// The run seed both draws derive from.
    pub seed: u64,
    /// Mode.
    pub mode: LeafShrinkageMode,
    /// How the mode was decided.
    pub mode_source: SettingSource,
    /// Effective prior strength in search records; 0 when the mode is off.
    pub prior_strength: f64,
    /// How the prior strength was decided.
    pub prior_strength_source: SettingSource,
    /// An explicit `--leaf-prior-strength` that the mode made inapplicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unused_prior_strength: Option<f64>,
    /// Checksum of the creature the run started from.
    pub incumbent: String,
    /// Corpus identity.
    pub corpus: String,
    /// Wall-clock budget in seconds.
    pub budget_seconds: u64,
    /// Iteration budget, when there is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_iterations: Option<u64>,
    /// What the support count means ([`SUPPORT_BASIS`]).
    pub support_basis: String,
}

impl LeafShrinkageRun {
    /// Whether leaves are actually shrunk: `bayes` with `K = 0` is the control.
    pub fn is_active(&self) -> bool {
        self.prior_strength > 0.0
    }

    /// The arm as listed in the `forests-arms` tag, e.g.
    /// `leaf-shrinkage=100:drawn`; `0` is the control.
    pub fn arm_item(&self) -> String {
        format!(
            "{LEAF_SHRINKAGE_ARM}={}:{}",
            canonical(self.prior_strength),
            self.mode_source.label()
        )
    }

    /// Provenance note for a patch whose leaves this run shrank.
    pub fn note(&self) -> Option<String> {
        self.is_active().then(|| {
            format!(
                "{NOTE_PREFIX}{} run={}",
                canonical(self.prior_strength),
                self.run_id
            )
        })
    }

    /// One log line.
    pub fn describe(&self) -> String {
        let mut out = format!(
            "leaf shrinkage: {} ({}), prior strength {} ({}), run {}",
            self.mode.label(),
            self.mode_source.label(),
            canonical(self.prior_strength),
            self.prior_strength_source.label(),
            self.run_id
        );
        if let Some(k) = self.unused_prior_strength {
            out.push_str(&format!(
                "; --leaf-prior-strength {} has no effect with shrinkage off",
                canonical(k)
            ));
        }
        out
    }
}

/// Whether a provenance note is a [`LeafShrinkageRun::note`].
pub fn is_shrinkage_note(note: &str) -> bool {
    note.starts_with(NOTE_PREFIX)
}

/// The strength and run id in a patch's shrinkage note; `None` when its leaves
/// are plain means. A replayed patch answers with its origin's.
pub fn patch_shrinkage(patch: &Patch) -> Option<(f64, &str)> {
    patch.provenance.notes.iter().find_map(|n| {
        let (prior, run) = n.strip_prefix(NOTE_PREFIX)?.split_once(" run=")?;
        Some((prior.parse().ok()?, run))
    })
}

/// Value of [`LEAF_SHRINKAGE_TAG`] for the neurons of `patch`.
pub fn neuron_tag(patch: &Patch) -> Option<String> {
    let (prior, run) = patch_shrinkage(patch)?;
    Some(format!(
        "bayes K={} run={run} patch={}",
        canonical(prior),
        patch.id()
    ))
}

/// Resolve the run's settings: what the caller gave, otherwise one draw per
/// setting. Both draws are taken whatever is given, so an override of one
/// shifts nothing else. Returns the config the run searches with and the record.
pub fn resolve(
    cfg: &ForestsConfig,
    seed: u64,
    incumbent: &str,
    corpus: &str,
) -> Result<(ForestsConfig, LeafShrinkageRun), String> {
    if let Some(k) = cfg.leaf_prior_strength {
        validate_prior_strength(k)?;
    }
    let mut rng = StdRng::seed_from_u64(seed ^ SEED_SALT);
    let drawn_mode = if rng.random_bool(0.5) {
        LeafShrinkageMode::Bayes
    } else {
        LeafShrinkageMode::Off
    };
    let drawn_prior = LEAF_PRIOR_STRENGTHS[rng.random_range(0..LEAF_PRIOR_STRENGTHS.len())];
    let (mode, mode_source) = match (cfg.leaf_shrinkage, cfg.leaf_shrinkage_policy) {
        (Some(m), _) => (m, SettingSource::Set),
        (None, ArmPolicy::Draw) => (drawn_mode, SettingSource::Drawn),
        (None, ArmPolicy::Default) => (LeafShrinkageMode::Off, SettingSource::Default),
    };
    let (prior_strength, prior_strength_source, unused_prior_strength) =
        match (mode, cfg.leaf_prior_strength) {
            (LeafShrinkageMode::Off, given) => (0.0, SettingSource::Inapplicable, given),
            (LeafShrinkageMode::Bayes, Some(k)) => (k, SettingSource::Set, None),
            (LeafShrinkageMode::Bayes, None) => match cfg.leaf_shrinkage_policy {
                ArmPolicy::Draw => (drawn_prior, SettingSource::Drawn, None),
                ArmPolicy::Default => (DEFAULT_LEAF_PRIOR_STRENGTH, SettingSource::Default, None),
            },
        };
    let digest = crate::incumbent::sha256_hex(
        format!(
            "{LEAF_SHRINKAGE_VERSION}|{seed}|{}|{}|{incumbent}|{corpus}",
            mode.label(),
            canonical(prior_strength)
        )
        .as_bytes(),
    );
    let run = LeafShrinkageRun {
        version: LEAF_SHRINKAGE_VERSION,
        run_id: digest[..12].to_string(),
        seed,
        mode,
        mode_source,
        prior_strength,
        prior_strength_source,
        unused_prior_strength,
        incumbent: incumbent.into(),
        corpus: corpus.into(),
        budget_seconds: cfg.timeout.as_secs(),
        budget_iterations: cfg.max_iterations,
        support_basis: SUPPORT_BASIS.into(),
    };
    let mut out = cfg.clone();
    // Resolved: resolving this config again draws nothing.
    out.leaf_shrinkage = Some(mode);
    out.leaf_prior_strength = Some(prior_strength);
    out.leaf_shrinkage_policy = ArmPolicy::Default;
    Ok((out, run))
}

/// What a run's shrunken leaves came to, journalled in the summary.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LeafShrinkageOutcome {
    /// The run these counts belong to.
    pub run_id: String,
    /// Leaves were shrunk (`bayes` with `K > 0`).
    pub enabled: bool,
    /// Full-corpus candidate evaluations of the whole run, the denominator
    /// for comparing it with a control run.
    pub evaluations: u64,
    /// Candidates with a leaf this run shrank.
    pub contributed: u64,
    /// Of those, the ones evaluated on the full corpus.
    pub evaluated: u64,
    /// Of those, the ones accepted. A win here means the winning patch carries
    /// shrunken leaves, not that shrinkage was the reason it won.
    pub verified_wins: u64,
    /// Score gained by `verified_wins`.
    pub verified_gain: f64,
    /// Accepted winners whose shrunken leaves came from another run (replays).
    pub replayed_wins: u64,
}

impl LeafShrinkageOutcome {
    /// Nothing seen yet.
    pub fn new(run: &LeafShrinkageRun) -> Self {
        Self {
            run_id: run.run_id.clone(),
            enabled: run.is_active(),
            ..Self::default()
        }
    }

    /// Count one journalled iteration.
    pub fn observe(&mut self, e: &ExperimentRecord) {
        for c in &e.candidates {
            let runs: Vec<&str> = std::iter::once(&c.patch)
                .chain(&c.combo)
                .filter_map(|p| patch_shrinkage(p).map(|(_, run)| run))
                .collect();
            let scored = c.full_score.is_some() || c.exact_score.is_some();
            self.evaluations += u64::from(scored);
            let won = e.accepted && e.winner.as_deref() == Some(c.id.as_str());
            if runs.contains(&self.run_id.as_str()) {
                self.contributed += 1;
                self.evaluated += u64::from(scored);
                if won {
                    self.verified_wins += 1;
                    self.verified_gain += e.improvement.unwrap_or(0.0);
                }
            } else if won && !runs.is_empty() {
                self.replayed_wins += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::patch::{Node, Provenance};

    fn draw() -> ForestsConfig {
        ForestsConfig {
            leaf_shrinkage_policy: ArmPolicy::Draw,
            ..Default::default()
        }
    }

    fn run(cfg: &ForestsConfig, seed: u64) -> LeafShrinkageRun {
        resolve(cfg, seed, "inc", "corpus").unwrap().1
    }

    #[test]
    fn the_draw_replays_is_balanced_and_reaches_every_strength() {
        let cfg = draw();
        let runs: Vec<_> = (0..600).map(|s| run(&cfg, s)).collect();
        for (s, r) in runs.iter().enumerate() {
            assert_eq!(*r, run(&cfg, s as u64), "seed {s} replays");
            assert_eq!(r.mode_source, SettingSource::Drawn);
            assert_eq!(r.is_active(), r.mode == LeafShrinkageMode::Bayes);
        }
        let on = runs.iter().filter(|r| r.is_active()).count();
        assert!((240..=360).contains(&on), "{on} of 600 runs drew bayes");
        for k in LEAF_PRIOR_STRENGTHS {
            let n = runs.iter().filter(|r| r.prior_strength == k).count();
            assert!(n >= 60, "K={k} drawn {n} times");
        }
    }

    #[test]
    fn a_partial_override_leaves_the_other_draw_alone() {
        for seed in 0..64 {
            let free = run(&draw(), seed);
            let on = run(
                &ForestsConfig {
                    leaf_shrinkage: Some(LeafShrinkageMode::Bayes),
                    ..draw()
                },
                seed,
            );
            assert_eq!(on.mode_source, SettingSource::Set);
            assert_eq!(on.prior_strength_source, SettingSource::Drawn);
            if free.is_active() {
                assert_eq!(free.prior_strength, on.prior_strength);
            }
            let strength = run(
                &ForestsConfig {
                    leaf_prior_strength: Some(7.5),
                    ..draw()
                },
                seed,
            );
            assert_eq!(strength.mode, free.mode, "the mode is still the draw's");
            if strength.is_active() {
                assert_eq!(strength.prior_strength, 7.5);
                assert_eq!(strength.prior_strength_source, SettingSource::Set);
            } else {
                assert_eq!(strength.prior_strength, 0.0);
                assert_eq!(strength.prior_strength_source, SettingSource::Inapplicable);
                assert_eq!(strength.unused_prior_strength, Some(7.5));
                assert!(strength.describe().contains("no effect"));
            }
        }
    }

    #[test]
    fn explicit_off_and_zero_win_and_nothing_is_drawn_without_random_arms() {
        let off = ForestsConfig {
            leaf_shrinkage: Some(LeafShrinkageMode::Off),
            ..draw()
        };
        let zero = ForestsConfig {
            leaf_shrinkage: Some(LeafShrinkageMode::Bayes),
            leaf_prior_strength: Some(0.0),
            ..draw()
        };
        for seed in 0..32 {
            assert_eq!(run(&off, seed).arm_item(), "leaf-shrinkage=0:set");
            let z = run(&zero, seed);
            assert_eq!(z.mode, LeafShrinkageMode::Bayes);
            assert!(!z.is_active(), "K = 0 is the control");
            assert_eq!(z.note(), None);
            let d = run(&ForestsConfig::default(), seed);
            assert_eq!(d.arm_item(), "leaf-shrinkage=0:default");
            let fixed = run(
                &ForestsConfig {
                    leaf_shrinkage: Some(LeafShrinkageMode::Bayes),
                    ..Default::default()
                },
                seed,
            );
            assert_eq!(fixed.prior_strength, DEFAULT_LEAF_PRIOR_STRENGTH);
            assert_eq!(fixed.prior_strength_source, SettingSource::Default);
        }
        // The resolved config resolves to itself.
        let (cfg, first) = resolve(&draw(), 3, "inc", "corpus").unwrap();
        let again = run(&cfg, 99);
        assert_eq!(
            (first.mode, first.prior_strength),
            (again.mode, again.prior_strength)
        );
    }

    #[test]
    fn an_unusable_strength_is_refused_by_name() {
        for bad in [-1.0, f64::NAN, f64::INFINITY] {
            let cfg = ForestsConfig {
                leaf_prior_strength: Some(bad),
                ..Default::default()
            };
            let e = resolve(&cfg, 1, "inc", "corpus").unwrap_err();
            assert!(e.starts_with("--leaf-prior-strength"), "{e}");
            assert_eq!(cfg.validate().unwrap_err(), e);
        }
    }

    #[test]
    fn the_note_identifies_the_patch_without_changing_its_id() {
        let r = run(
            &ForestsConfig {
                leaf_shrinkage: Some(LeafShrinkageMode::Bayes),
                leaf_prior_strength: Some(100.0),
                ..Default::default()
            },
            5,
        );
        let plain = Patch::new(0, Node::stump(1, 0.5, 0.0, 0.25), Provenance::default());
        let mut noted = plain.clone();
        noted.provenance.notes = vec!["other".into(), r.note().unwrap()];
        assert_eq!(plain.id(), noted.id(), "provenance is not identity");
        assert_eq!(patch_shrinkage(&plain), None);
        assert_eq!(patch_shrinkage(&noted), Some((100.0, r.run_id.as_str())));
        assert_eq!(
            neuron_tag(&noted).unwrap(),
            format!("bayes K=100 run={} patch={}", r.run_id, noted.id())
        );
        // Shrinking a leaf makes a different patch, so no cache confuses them.
        let shrunk = Patch::new(0, Node::stump(1, 0.5, 0.0, 0.2), Provenance::default());
        assert_ne!(plain.id(), shrunk.id());
    }
}
