//! Predeclared A/B verdict for exact cohort ranking (Issue #136).
//!
//! The rule lives here and nowhere else: treatment (`--ranking-mode exact`)
//! must reach at least [`REQUIRED_RATIO`] times the control's
//! (`--ranking-mode legacy`) improvement per wall hour. Arms that differ in
//! seed, incumbent checksum, corpus identity, `arms`, or a config key outside
//! `MAY_DIFFER` (the ranking mode, the cohort-width knobs the protocol widens
//! and the four path keys), whose control does not use today's width
//! defaults, that hit scorer failures or baseline vetoes, or whose run headers
//! record differing cache states (or none, Issue #155), or that resolve to the
//! same cache directory, are refused rather than scored. A warm cache skips the
//! cold build a wall budget would otherwise pay, and residual caches built after
//! each acceptance stay in the directory, so arms sharing a cache directory are
//! not comparable even when both start warm.

use crate::config::ForestsConfig;
use crate::journal::{CacheState, JournalLine, read_journal};
use crate::report::report_from_lines;
use serde::Serialize;
use std::path::Path;

/// Minimum treatment/control improvement-per-wall-hour ratio to pass.
pub const REQUIRED_RATIO: f64 = 1.5;

/// Outcome of the A/B rule.
#[derive(Serialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum AbVerdict {
    /// Ratio met the required threshold.
    Pass,
    /// Ratio measured but below the threshold.
    Miss,
    /// A ratio cannot be measured (for example zero control improvement).
    Unmeasurable,
    /// The arms are not a clean comparison.
    Invalid,
}

impl AbVerdict {
    /// Kebab-case name, identical to the serde representation.
    pub fn as_str(self) -> &'static str {
        match self {
            AbVerdict::Pass => "pass",
            AbVerdict::Miss => "miss",
            AbVerdict::Unmeasurable => "unmeasurable",
            AbVerdict::Invalid => "invalid",
        }
    }

    /// True when the rule produced a measured result (`Pass` or `Miss`).
    ///
    /// The CLI exits non-zero when this is false.
    pub fn is_decided(self) -> bool {
        matches!(self, AbVerdict::Pass | AbVerdict::Miss)
    }
}

/// Apply the ratio rule: the single owner of the threshold decision.
pub fn decide(
    control_per_hour: Option<f64>,
    treatment_per_hour: Option<f64>,
) -> (AbVerdict, Option<f64>) {
    let Some(c) = control_per_hour.filter(|c| c.is_finite() && *c > 0.0) else {
        return (AbVerdict::Unmeasurable, None);
    };
    let Some(t) = treatment_per_hour.filter(|t| t.is_finite()) else {
        return (AbVerdict::Unmeasurable, None);
    };
    let ratio = t / c;
    let verdict = if ratio >= REQUIRED_RATIO {
        AbVerdict::Pass
    } else {
        AbVerdict::Miss
    };
    (verdict, Some(ratio))
}

/// One arm's figures, taken from its journal report and run header.
#[derive(Serialize, Debug, Clone, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ArmSummary {
    /// Ranking mode from the run header's config.
    pub ranking_mode: Option<String>,
    /// Seed.
    pub seed: Option<u64>,
    /// Source creature checksum.
    pub incumbent_checksum: Option<String>,
    /// Corpus identity.
    pub corpus_identity: Option<String>,
    /// Wall time (ms).
    pub wall_ms: u64,
    /// Iterations.
    pub iterations: u64,
    /// Accepted winners.
    pub acceptances: u64,
    /// Final minus opening score.
    pub cumulative_improvement: Option<f64>,
    /// Improvement per wall hour.
    pub improvement_per_wall_hour: Option<f64>,
    /// Mean exact candidates scored per iteration.
    pub mean_exact_candidates_per_iteration: Option<f64>,
    /// Iterations that failed on the scorer.
    pub scorer_failures: u64,
    /// Iterations vetoed by baseline disagreement.
    pub baseline_vetoes: u64,
    /// Cohort calls that used the directory fallback.
    pub cohort_fallbacks: u64,
    /// Stop reason.
    pub stop_reason: Option<String>,
    /// Cache state at run start, from the run header; recorded alongside the
    /// A/B figures (Issue #155).
    pub cache_state: Option<CacheState>,
}

/// The A/B verdict with its evidence.
#[derive(Serialize, Debug, Clone, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct AbComparison {
    /// Verdict.
    pub verdict: AbVerdict,
    /// Treatment/control ratio when measurable and valid.
    pub ratio: Option<f64>,
    /// Threshold applied.
    pub required_ratio: f64,
    /// Why the comparison is invalid or unmeasurable.
    pub reasons: Vec<String>,
    /// Control arm.
    pub control: ArmSummary,
    /// Treatment arm.
    pub treatment: ArmSummary,
}

struct Header<'a> {
    seed: u64,
    checksum: &'a str,
    corpus: &'a str,
    config: &'a serde_json::Value,
    arms: &'a str,
    cache_state: Option<CacheState>,
    cache_dir_resolved: Option<&'a str>,
}

fn header(lines: &[JournalLine]) -> Option<Header<'_>> {
    lines.iter().find_map(|l| match l {
        JournalLine::RunHeader {
            seed,
            incumbent_checksum,
            corpus_identity,
            config,
            arms,
            cache_state,
            cache_dir_resolved,
            ..
        } => Some(Header {
            seed: *seed,
            checksum: incumbent_checksum,
            corpus: corpus_identity,
            config,
            arms,
            cache_state: *cache_state,
            cache_dir_resolved: cache_dir_resolved.as_deref(),
        }),
        _ => None,
    })
}

fn count_summaries(lines: &[JournalLine]) -> usize {
    lines
        .iter()
        .filter(|l| matches!(l, JournalLine::Summary(_)))
        .count()
}

fn count_headers(lines: &[JournalLine]) -> usize {
    lines
        .iter()
        .filter(|l| matches!(l, JournalLine::RunHeader { .. }))
        .count()
}

/// Cohort-width knobs the control must leave at today's defaults
/// (`ForestsConfig::default()`); the treatment may widen them.
const CONTROL_DEFAULT_KEYS: &[&str] = &[
    "candidates",
    "treeRoots",
    "topK",
    "magnitudeScales",
    "comboCandidates",
];

/// Config keys allowed to differ between arms: the five cohort-width knobs the
/// protocol widens, the mode (checked separately), and paths (identity is
/// checked through the incumbent checksum and corpus identity instead).
const MAY_DIFFER: &[&str] = &[
    "rankingMode",
    "candidates",
    "treeRoots",
    "topK",
    "magnitudeScales",
    "comboCandidates",
    "creature",
    "trainingData",
    "outputDir",
    "cacheDir",
];

fn summarise(lines: &[JournalLine]) -> ArmSummary {
    let r = report_from_lines(lines);
    let h = header(lines);
    let scored = &r.exact_candidates_per_iteration;
    ArmSummary {
        ranking_mode: h
            .as_ref()
            .and_then(|h| h.config["rankingMode"].as_str().map(str::to_string)),
        seed: h.as_ref().map(|h| h.seed),
        incumbent_checksum: h.as_ref().map(|h| h.checksum.to_string()),
        corpus_identity: h.as_ref().map(|h| h.corpus.to_string()),
        wall_ms: r.wall_ms,
        iterations: r.iterations,
        acceptances: r.acceptances,
        cumulative_improvement: r.cumulative_improvement,
        improvement_per_wall_hour: r.improvement_per_wall_hour,
        mean_exact_candidates_per_iteration: (!scored.is_empty())
            .then(|| scored.iter().map(|s| s.scored as f64).sum::<f64>() / scored.len() as f64),
        scorer_failures: r.scorer_failures,
        baseline_vetoes: r.baseline_vetoes,
        cohort_fallbacks: r.cohort_fallbacks,
        stop_reason: r.stop_reason,
        cache_state: h.as_ref().and_then(|h| h.cache_state),
    }
}

/// Apply the predeclared A/B rule to a control and a treatment journal.
pub fn compare_lines(control: &[JournalLine], treatment: &[JournalLine]) -> AbComparison {
    let c = summarise(control);
    let t = summarise(treatment);
    let mut reasons: Vec<String> = Vec::new();
    let (ch, th) = (header(control), header(treatment));
    if ch.is_none() {
        reasons.push("control journal has no run header".into());
    }
    if th.is_none() {
        reasons.push("treatment journal has no run header".into());
    }
    for (name, lines) in [("control", control), ("treatment", treatment)] {
        let (h, s) = (count_headers(lines), count_summaries(lines));
        if h > 1 || s > 1 {
            reasons.push(format!(
                "{name} journal holds {} runs; use a fresh output directory per arm",
                h.max(s)
            ));
        }
    }
    if count_summaries(control) == 0 {
        reasons.push("control journal has no summary line (run did not finish)".into());
    }
    if count_summaries(treatment) == 0 {
        reasons.push("treatment journal has no summary line (run did not finish)".into());
    }
    if let (Some(ch), Some(th)) = (&ch, &th) {
        if ch.seed != th.seed {
            reasons.push(format!(
                "seed differs: control {} vs treatment {}",
                ch.seed, th.seed
            ));
        }
        if ch.checksum != th.checksum {
            reasons.push(format!(
                "incumbent checksum (source creature) differs: control {} vs treatment {}",
                ch.checksum, th.checksum
            ));
        }
        if ch.corpus != th.corpus {
            reasons.push(format!(
                "corpus identity differs: control {} vs treatment {}",
                ch.corpus, th.corpus
            ));
        }
        match (ch.config.as_object(), th.config.as_object()) {
            (Some(cc), Some(tc)) => {
                let keys: std::collections::BTreeSet<&String> =
                    cc.keys().chain(tc.keys()).collect();
                for key in keys {
                    if MAY_DIFFER.contains(&key.as_str()) {
                        continue;
                    }
                    let (cv, tv) = (cc.get(key), tc.get(key));
                    if cv != tv {
                        let show = |v: Option<&serde_json::Value>| {
                            v.map_or("absent".to_string(), |v| v.to_string())
                        };
                        reasons.push(format!(
                            "config {key} differs: control {} vs treatment {}",
                            show(cv),
                            show(tv)
                        ));
                    }
                }
            }
            _ => reasons.push("a run header config is not a JSON object".into()),
        }
        if ch.arms != th.arms {
            reasons.push(format!(
                "arms differ: control {:?} vs treatment {:?}",
                ch.arms, th.arms
            ));
        }
        for (name, state) in [("control", ch.cache_state), ("treatment", th.cache_state)] {
            if state.is_none() {
                reasons.push(format!(
                    "{name} run header does not record its cache state (journal predates \
                     Issue #155); rerun the arm with its own fresh --cache-dir"
                ));
            }
        }
        for (name, dir) in [
            ("control", ch.cache_dir_resolved),
            ("treatment", th.cache_dir_resolved),
        ] {
            if dir.is_none() {
                reasons.push(format!(
                    "{name} run header does not record its resolved cache directory \
                     (journal predates Issue #155); rerun the arm with its own fresh \
                     --cache-dir"
                ));
            }
        }
        // Each run recorded its own resolved path, so a relative `--cache-dir`
        // used from two working directories is never mistaken for one directory.
        if let (Some(c), Some(t)) = (ch.cache_dir_resolved, th.cache_dir_resolved)
            && c == t
        {
            reasons.push(format!(
                "both arms use the same cache directory {c}; the second arm reuses the \
                 residual caches the first built after each acceptance, so give each arm \
                 its own fresh --cache-dir"
            ));
        }
        if let (Some(c), Some(t)) = (ch.cache_state, th.cache_state)
            && c != t
        {
            let show = |s: CacheState| {
                let word = |warm: bool| if warm { "warm" } else { "cold" };
                format!(
                    "bin cache {}, residual cache {}",
                    word(s.bin_cache_present),
                    word(s.residual_cache_present)
                )
            };
            reasons.push(format!(
                "cache state differs: control {} vs treatment {}; give each arm its own fresh --cache-dir",
                show(c),
                show(t)
            ));
        }
    }
    if let Some(ch) = &ch
        && ch.config["rankingMode"].as_str() != Some("legacy")
    {
        reasons.push(format!(
            "control rankingMode is {} but must be \"legacy\"",
            ch.config["rankingMode"]
        ));
    }
    if let Some(ch) = &ch {
        let defaults = serde_json::to_value(ForestsConfig::default()).unwrap_or_default();
        for key in CONTROL_DEFAULT_KEYS {
            if ch.config.get(key) != defaults.get(key) {
                reasons.push(format!(
                    "control config {key} is {} but today's default is {}",
                    ch.config
                        .get(key)
                        .map_or("absent".to_string(), |v| v.to_string()),
                    defaults
                        .get(key)
                        .map_or("absent".to_string(), |v| v.to_string())
                ));
            }
        }
    }
    if let Some(th) = &th
        && th.config["rankingMode"].as_str() != Some("exact")
    {
        reasons.push(format!(
            "treatment rankingMode is {} but must be \"exact\"",
            th.config["rankingMode"]
        ));
    }
    let modes = |lines: &[JournalLine]| -> Vec<Option<String>> {
        lines
            .iter()
            .filter_map(|l| match l {
                JournalLine::Experiment(e) => Some(e.ranking_mode.clone()),
                _ => None,
            })
            .collect()
    };
    if modes(control).iter().any(|m| m.as_deref() == Some("exact")) {
        reasons.push("control experiment records ran exact ranking".into());
    }
    if modes(treatment)
        .iter()
        .any(|m| m.as_deref() != Some("exact"))
    {
        reasons.push(
            "treatment experiment records did not all run exact ranking (the scorer may lack cohort support and silently ran the legacy loop)"
                .into(),
        );
    }
    for (name, arm) in [("control", &c), ("treatment", &t)] {
        if arm.scorer_failures > 0 {
            reasons.push(format!(
                "{name} had {} scorer failure(s)",
                arm.scorer_failures
            ));
        }
        if arm.baseline_vetoes > 0 {
            reasons.push(format!(
                "{name} had {} baseline veto(es)",
                arm.baseline_vetoes
            ));
        }
    }
    let (verdict, ratio) = if reasons.is_empty() {
        let (verdict, ratio) = decide(c.improvement_per_wall_hour, t.improvement_per_wall_hour);
        if verdict == AbVerdict::Unmeasurable {
            if c.improvement_per_wall_hour
                .is_none_or(|v| !v.is_finite() || v <= 0.0)
            {
                reasons.push(
                    "control improvement per wall hour is zero, negative or absent, so no ratio can be measured"
                        .into(),
                );
            } else {
                reasons.push("treatment improvement per wall hour is absent".into());
            }
        }
        (verdict, ratio)
    } else {
        (AbVerdict::Invalid, None)
    };
    AbComparison {
        verdict,
        ratio,
        required_ratio: REQUIRED_RATIO,
        reasons,
        control: c,
        treatment: t,
    }
}

/// Read two journals and apply the predeclared A/B rule.
pub fn compare_journals(control: &Path, treatment: &Path) -> Result<AbComparison, String> {
    let c =
        read_journal(control).map_err(|e| format!("control journal {}: {e}", control.display()))?;
    let t = read_journal(treatment)
        .map_err(|e| format!("treatment journal {}: {e}", treatment.display()))?;
    Ok(compare_lines(&c, &t))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verdict_names_and_decided_flag() {
        for (v, name, decided) in [
            (AbVerdict::Pass, "pass", true),
            (AbVerdict::Miss, "miss", true),
            (AbVerdict::Unmeasurable, "unmeasurable", false),
            (AbVerdict::Invalid, "invalid", false),
        ] {
            assert_eq!(v.as_str(), name);
            assert_eq!(v.is_decided(), decided);
            assert_eq!(serde_json::to_value(v).unwrap(), name);
        }
    }
    use crate::baseline::fake::CohortScorer;
    use crate::cancel::CancelToken;
    use crate::config::RankingMode;
    use crate::run::run_forests;
    use crate::run::tests::fixture;

    #[test]
    fn decide_boundaries() {
        assert_eq!(decide(Some(2.0), Some(3.0)), (AbVerdict::Pass, Some(1.5)));
        assert_eq!(decide(Some(100.0), Some(149.0)).0, AbVerdict::Miss);
        assert_eq!(
            decide(Some(0.0), Some(1.0)),
            (AbVerdict::Unmeasurable, None)
        );
        assert_eq!(
            decide(Some(-1.0), Some(1.0)),
            (AbVerdict::Unmeasurable, None)
        );
        assert_eq!(decide(None, Some(1.0)), (AbVerdict::Unmeasurable, None));
        assert_eq!(decide(Some(1.0), None), (AbVerdict::Unmeasurable, None));
        let (v, r) = decide(Some(1.0), Some(-1.0));
        assert_eq!(v, AbVerdict::Miss);
        assert_eq!(r, Some(-1.0));
    }

    fn run_arm(mode: RankingMode, scorer: &CohortScorer) -> (tempfile::TempDir, Vec<JournalLine>) {
        let (tmp, _cache_dir, lines) = run_arm_in(mode, scorer, None);
        (tmp, lines)
    }

    /// Run one arm, optionally against an existing cache directory. Returns the
    /// cache directory the run used.
    fn run_arm_in(
        mode: RankingMode,
        scorer: &CohortScorer,
        cache_dir: Option<&Path>,
    ) -> (tempfile::TempDir, std::path::PathBuf, Vec<JournalLine>) {
        let (tmp, mut cfg) = fixture();
        cfg.cache_dir = cache_dir.map(Path::to_path_buf);
        cfg.ranking_mode = mode;
        cfg.max_iterations = Some(2);
        if mode == RankingMode::Legacy {
            // The control runs today's width defaults.
            let d = ForestsConfig::default();
            cfg.candidates = d.candidates;
            cfg.tree_roots = d.tree_roots;
            cfg.top_k = d.top_k;
            cfg.magnitude_scales = d.magnitude_scales;
            cfg.combo_candidates = d.combo_candidates;
        }
        run_forests(&cfg, scorer, &CancelToken::new()).unwrap();
        let lines = read_journal(&cfg.output_dir.join("experiments.jsonl")).unwrap();
        (tmp, cfg.cache_dir(), lines)
    }

    fn pair() -> (Vec<JournalLine>, Vec<JournalLine>) {
        let (_a, c) = run_arm(RankingMode::Legacy, &CohortScorer::default());
        let (_b, t) = run_arm(RankingMode::Exact, &CohortScorer::default());
        (c, t)
    }

    fn header_mut(lines: &mut [JournalLine]) -> &mut JournalLine {
        lines
            .iter_mut()
            .find(|l| matches!(l, JournalLine::RunHeader { .. }))
            .unwrap()
    }

    fn assert_one_reason(cmp: &AbComparison, needle: &str) {
        assert_eq!(cmp.verdict, AbVerdict::Invalid, "{:?}", cmp.reasons);
        assert_eq!(cmp.ratio, None);
        assert_eq!(cmp.reasons.len(), 1, "{:?}", cmp.reasons);
        assert!(cmp.reasons[0].contains(needle), "{:?}", cmp.reasons);
    }

    #[test]
    fn valid_pair_is_decided_by_the_ratio_rule() {
        let (c, t) = pair();
        let cmp = compare_lines(&c, &t);
        assert!(cmp.reasons.is_empty(), "{:?}", cmp.reasons);
        assert_ne!(cmp.verdict, AbVerdict::Invalid);
        assert_eq!(cmp.control.seed, cmp.treatment.seed);
        assert!(cmp.control.seed.is_some());
        assert_eq!(
            cmp.control.incumbent_checksum,
            cmp.treatment.incumbent_checksum
        );
        assert_eq!(cmp.control.corpus_identity, cmp.treatment.corpus_identity);
        assert_eq!(cmp.control.ranking_mode.as_deref(), Some("legacy"));
        assert_eq!(cmp.treatment.ranking_mode.as_deref(), Some("exact"));
        assert!(
            cmp.treatment
                .mean_exact_candidates_per_iteration
                .is_some_and(|m| m > 0.0)
        );
    }

    #[test]
    fn refuses_differing_seed() {
        let (c, mut t) = pair();
        if let JournalLine::RunHeader { seed, .. } = header_mut(&mut t) {
            *seed += 1;
        }
        assert_one_reason(&compare_lines(&c, &t), "seed differs");
    }

    #[test]
    fn refuses_differing_checksum() {
        let (c, mut t) = pair();
        if let JournalLine::RunHeader {
            incumbent_checksum, ..
        } = header_mut(&mut t)
        {
            incumbent_checksum.push('x');
        }
        assert_one_reason(&compare_lines(&c, &t), "incumbent checksum");
    }

    #[test]
    fn refuses_differing_corpus() {
        let (c, mut t) = pair();
        if let JournalLine::RunHeader {
            corpus_identity, ..
        } = header_mut(&mut t)
        {
            corpus_identity.push('x');
        }
        assert_one_reason(&compare_lines(&c, &t), "corpus identity differs");
    }

    #[test]
    fn refuses_differing_timeout() {
        let (c, mut t) = pair();
        if let JournalLine::RunHeader { config, .. } = header_mut(&mut t) {
            config["timeout"] = serde_json::json!({"secs": 1, "nanos": 0});
        }
        assert_one_reason(&compare_lines(&c, &t), "config timeout differs");
    }

    #[test]
    fn refuses_swapped_modes() {
        let (c, t) = pair();
        let cmp = compare_lines(&t, &c);
        assert_eq!(cmp.verdict, AbVerdict::Invalid);
        assert!(
            cmp.reasons
                .iter()
                .any(|r| r.contains("control rankingMode"))
        );
        assert!(
            cmp.reasons
                .iter()
                .any(|r| r.contains("treatment rankingMode"))
        );
        assert!(cmp.reasons.iter().any(|r| r.contains("ran exact ranking")));
    }

    #[test]
    fn refuses_missing_summary() {
        let (c, mut t) = pair();
        t.retain(|l| !matches!(l, JournalLine::Summary(_)));
        assert_one_reason(&compare_lines(&c, &t), "treatment journal has no summary");
    }

    #[test]
    fn refuses_treatment_that_fell_back_to_legacy() {
        let (c, _) = pair();
        let scorer = CohortScorer {
            supported: false,
            ..Default::default()
        };
        let (_tmp, t) = run_arm(RankingMode::Exact, &scorer);
        assert_one_reason(&compare_lines(&c, &t), "silently ran the legacy loop");
    }

    #[test]
    fn refuses_scorer_failure() {
        let (c, mut t) = pair();
        for l in &mut t {
            if let JournalLine::Experiment(e) = l {
                e.scorer_error = Some("boom".into());
                break;
            }
        }
        assert_one_reason(&compare_lines(&c, &t), "scorer failure");
    }

    #[test]
    fn zero_control_improvement_is_unmeasurable() {
        let (mut c, t) = pair();
        for l in &mut c {
            if let JournalLine::Summary(s) = l {
                s.final_score = s.opening_score;
            }
        }
        let cmp = compare_lines(&c, &t);
        assert_eq!(cmp.verdict, AbVerdict::Unmeasurable, "{:?}", cmp.reasons);
        assert_eq!(cmp.ratio, None);
        assert_eq!(cmp.reasons.len(), 1);
        assert!(cmp.reasons[0].contains("control improvement per wall hour"));
    }

    #[test]
    fn compare_journals_reports_unreadable_path() {
        let missing = Path::new("/nonexistent/forests-compare/control.jsonl");
        let err = compare_journals(missing, missing).unwrap_err();
        assert!(
            err.starts_with("control journal /nonexistent/forests-compare/control.jsonl"),
            "{err}"
        );
    }

    /// Drop baselines and pin both summaries so the figures are exact.
    fn with_gains(c: &mut Vec<JournalLine>, t: &mut Vec<JournalLine>, cx: f64, tx: f64) {
        for (lines, x) in [(c, cx), (t, tx)] {
            lines.retain(|l| !matches!(l, JournalLine::Baseline(_)));
            for l in lines.iter_mut() {
                if let JournalLine::Summary(s) = l {
                    s.wall_ms = 3_600_000;
                    s.opening_score = 0.0;
                    s.final_score = x;
                }
            }
        }
    }

    #[test]
    fn one_and_a_half_times_passes() {
        let (mut c, mut t) = pair();
        with_gains(&mut c, &mut t, 0.002, 0.003);
        let cmp = compare_lines(&c, &t);
        assert_eq!(cmp.verdict, AbVerdict::Pass, "{:?}", cmp.reasons);
        assert!((cmp.ratio.unwrap() - 1.5).abs() < 1e-9, "{:?}", cmp.ratio);
    }

    #[test]
    fn just_under_one_and_a_half_times_misses() {
        let (mut c, mut t) = pair();
        with_gains(&mut c, &mut t, 0.002, 0.0029);
        let cmp = compare_lines(&c, &t);
        assert_eq!(cmp.verdict, AbVerdict::Miss, "{:?}", cmp.reasons);
        assert!(cmp.ratio.unwrap() < 1.5);
    }

    #[test]
    fn absent_treatment_improvement_is_unmeasurable() {
        let (mut c, mut t) = pair();
        with_gains(&mut c, &mut t, 0.002, 0.003);
        // `report` falls back to the timestamp span when `wall_ms` is zero, and the
        // real run's whole-second timestamps may straddle a boundary. Pin them all.
        for l in &mut t {
            match l {
                JournalLine::Summary(s) => s.wall_ms = 0,
                JournalLine::RunHeader { timestamp_unix, .. } => *timestamp_unix = 1,
                JournalLine::Experiment(e) => e.timestamp_unix = 1,
                _ => {}
            }
        }
        let cmp = compare_lines(&c, &t);
        assert_eq!(cmp.verdict, AbVerdict::Unmeasurable, "{:?}", cmp.reasons);
        assert_eq!(cmp.reasons.len(), 1, "{:?}", cmp.reasons);
        assert!(cmp.reasons[0].contains("treatment improvement"));
    }

    #[test]
    fn refuses_differing_scorer_args() {
        let (c, mut t) = pair();
        if let JournalLine::RunHeader { config, .. } = header_mut(&mut t) {
            config["scorerArgs"] = serde_json::json!(["--different"]);
        }
        assert_one_reason(&compare_lines(&c, &t), "config scorerArgs differs");
    }

    #[test]
    fn refuses_unlisted_config_difference_but_allows_cohort_width() {
        let (c, mut t) = pair();
        if let JournalLine::RunHeader { config, .. } = header_mut(&mut t) {
            config["topK"] = serde_json::json!(999);
            config["candidates"] = serde_json::json!(999);
        }
        assert!(compare_lines(&c, &t).reasons.is_empty());
        if let JournalLine::RunHeader { config, .. } = header_mut(&mut t) {
            config["minGain"] = serde_json::json!(123.0);
        }
        assert_one_reason(&compare_lines(&c, &t), "config minGain differs");
    }

    #[test]
    fn refuses_control_that_is_not_todays_defaults() {
        let (c, t) = pair();
        for (key, value) in [
            ("candidates", serde_json::json!(256)),
            ("treeRoots", serde_json::json!(32)),
            ("topK", serde_json::json!(64)),
            ("magnitudeScales", serde_json::json!([1.0])),
            ("comboCandidates", serde_json::json!(9)),
        ] {
            let mut c = c.clone();
            if let JournalLine::RunHeader { config, .. } = header_mut(&mut c) {
                config[key] = value;
            }
            // Widening the control alone is also a difference from the treatment
            // only when the treatment keeps the default, so match the treatment.
            let mut t = t.clone();
            if let (
                JournalLine::RunHeader { config: cc, .. },
                JournalLine::RunHeader { config: tc, .. },
            ) = (header_mut(&mut c), header_mut(&mut t))
            {
                tc[key] = cc[key].clone();
            }
            assert_one_reason(&compare_lines(&c, &t), &format!("control config {key} is"));
        }
    }

    #[test]
    fn refuses_non_object_config() {
        let (c, mut t) = pair();
        if let JournalLine::RunHeader { config, .. } = header_mut(&mut t) {
            *config = serde_json::json!("nope");
        }
        let cmp = compare_lines(&c, &t);
        assert_eq!(cmp.verdict, AbVerdict::Invalid);
        assert!(cmp.reasons.iter().any(|r| r.contains("not a JSON object")));
    }

    #[test]
    fn refuses_differing_arms() {
        let (c, mut t) = pair();
        if let JournalLine::RunHeader { arms, .. } = header_mut(&mut t) {
            arms.push_str("-other");
        }
        assert_one_reason(&compare_lines(&c, &t), "arms differ");
    }

    #[test]
    fn refuses_baseline_veto() {
        let (c, mut t) = pair();
        for l in &mut t {
            if let JournalLine::Experiment(e) = l {
                e.scorer_error = Some("baseline disagrees with local MSE".into());
                break;
            }
        }
        let cmp = compare_lines(&c, &t);
        assert_eq!(cmp.verdict, AbVerdict::Invalid);
        assert!(cmp.reasons.iter().any(|r| r.contains("scorer failure")));
        assert!(cmp.reasons.iter().any(|r| r.contains("baseline veto")));
    }

    #[test]
    fn refuses_missing_control_summary() {
        let (mut c, t) = pair();
        c.retain(|l| !matches!(l, JournalLine::Summary(_)));
        assert_one_reason(&compare_lines(&c, &t), "control journal has no summary");
    }

    #[test]
    fn refuses_appended_journal() {
        let (c, t) = pair();
        let mut doubled = c.clone();
        doubled.extend(c);
        assert_one_reason(&compare_lines(&doubled, &t), "fresh output directory");
    }

    fn cache_reasons(cmp: &AbComparison) -> Vec<&String> {
        cmp.reasons.iter().filter(|r| r.contains("cache")).collect()
    }

    #[test]
    fn treatment_reusing_the_control_cache_dir_is_invalid() {
        let (_a, control_cache, c) =
            run_arm_in(RankingMode::Legacy, &CohortScorer::default(), None);
        let (_b, _, t) = run_arm_in(
            RankingMode::Exact,
            &CohortScorer::default(),
            Some(&control_cache),
        );
        let cmp = compare_lines(&c, &t);
        assert_eq!(cmp.verdict, AbVerdict::Invalid, "{:?}", cmp.reasons);
        assert!(
            cmp.reasons
                .iter()
                .any(|r| r.contains("cache state differs")),
            "{:?}",
            cmp.reasons
        );
        assert_eq!(
            cmp.control.cache_state,
            Some(CacheState {
                bin_cache_present: false,
                residual_cache_present: false
            })
        );
        assert_eq!(
            cmp.treatment.cache_state,
            Some(CacheState {
                bin_cache_present: true,
                residual_cache_present: true
            })
        );
    }

    /// Two arms that start equally warm but share one cache directory are still
    /// refused: the second reuses residual caches the first built after its
    /// acceptances.
    #[test]
    fn both_arms_sharing_a_prewarmed_cache_dir_is_invalid() {
        // Warm a shared cache directory with a throwaway run first.
        let (_w, shared, _) = run_arm_in(RankingMode::Legacy, &CohortScorer::default(), None);
        let (_a, _, c) = run_arm_in(RankingMode::Legacy, &CohortScorer::default(), Some(&shared));
        let (_b, _, t) = run_arm_in(RankingMode::Exact, &CohortScorer::default(), Some(&shared));
        let cmp = compare_lines(&c, &t);
        let warm = Some(CacheState {
            bin_cache_present: true,
            residual_cache_present: true,
        });
        assert_eq!(cmp.control.cache_state, warm);
        assert_eq!(cmp.treatment.cache_state, warm);
        assert_one_reason(&cmp, "same cache directory");
    }

    /// The same directory reached through a different path spelling is still
    /// one directory: each run records its resolved path.
    #[test]
    fn arms_sharing_a_cache_dir_through_different_spellings_are_invalid() {
        let (_w, shared, _) = run_arm_in(RankingMode::Legacy, &CohortScorer::default(), None);
        std::fs::create_dir_all(shared.join("detour")).unwrap();
        let respelled = shared.join("detour").join("..");
        assert_ne!(shared, respelled);
        let (_a, _, c) = run_arm_in(RankingMode::Legacy, &CohortScorer::default(), Some(&shared));
        let (_b, _, t) = run_arm_in(
            RankingMode::Exact,
            &CohortScorer::default(),
            Some(&respelled),
        );
        assert_one_reason(&compare_lines(&c, &t), "same cache directory");
    }

    /// The default case of the issue: neither arm sets `--cache-dir`, both
    /// fall back to one training directory, and the pair is refused.
    #[test]
    fn refuses_arms_falling_back_to_one_training_dir() {
        let (mut c, mut t) = pair();
        let training = header(&c).unwrap().config["trainingData"].clone();
        for lines in [&mut c, &mut t] {
            if let JournalLine::RunHeader {
                config,
                cache_dir_resolved,
                ..
            } = header_mut(lines)
            {
                assert!(config["cacheDir"].is_null());
                config["trainingData"] = training.clone();
                *cache_dir_resolved = Some(training.as_str().unwrap().to_string());
            }
        }
        assert_one_reason(&compare_lines(&c, &t), "same cache directory");
    }

    /// Two runs given the same relative `--cache-dir` from different working
    /// directories used two separate directories; equal strings in the
    /// recorded config must not be mistaken for one directory.
    #[test]
    fn same_relative_cache_arg_from_different_working_dirs_is_valid() {
        let (mut c, mut t) = pair();
        for (lines, resolved) in [
            (&mut c, "/tmp/control/cache"),
            (&mut t, "/tmp/treatment/cache"),
        ] {
            if let JournalLine::RunHeader {
                config,
                cache_dir_resolved,
                ..
            } = header_mut(lines)
            {
                config["cacheDir"] = serde_json::json!("cache");
                *cache_dir_resolved = Some(resolved.into());
            }
        }
        let cmp = compare_lines(&c, &t);
        assert!(cache_reasons(&cmp).is_empty(), "{:?}", cmp.reasons);
    }

    #[test]
    fn refuses_an_unrecorded_cache_dir() {
        let (c, mut t) = pair();
        let saved = if let JournalLine::RunHeader {
            cache_dir_resolved, ..
        } = header_mut(&mut t)
        {
            cache_dir_resolved.take()
        } else {
            None
        };
        assert!(saved.is_some());
        assert_one_reason(
            &compare_lines(&c, &t),
            "does not record its resolved cache directory",
        );
    }

    /// Each arm warmed in its own directory is symmetric and carries no cache
    /// reason.
    #[test]
    fn both_arms_warm_in_their_own_dirs_is_not_a_cache_reason() {
        let (_w1, control_cache, _) =
            run_arm_in(RankingMode::Legacy, &CohortScorer::default(), None);
        let (_w2, treatment_cache, _) =
            run_arm_in(RankingMode::Legacy, &CohortScorer::default(), None);
        assert_ne!(control_cache, treatment_cache);
        let (_a, _, c) = run_arm_in(
            RankingMode::Legacy,
            &CohortScorer::default(),
            Some(&control_cache),
        );
        let (_b, _, t) = run_arm_in(
            RankingMode::Exact,
            &CohortScorer::default(),
            Some(&treatment_cache),
        );
        let cmp = compare_lines(&c, &t);
        let warm = Some(CacheState {
            bin_cache_present: true,
            residual_cache_present: true,
        });
        assert_eq!(cmp.control.cache_state, warm);
        assert_eq!(cmp.treatment.cache_state, warm);
        assert!(cache_reasons(&cmp).is_empty(), "{:?}", cmp.reasons);
    }

    #[test]
    fn refuses_an_unrecorded_cache_state() {
        let (c, mut t) = pair();
        assert!(cache_reasons(&compare_lines(&c, &t)).is_empty());
        let saved = if let JournalLine::RunHeader { cache_state, .. } = header_mut(&mut t) {
            cache_state.take()
        } else {
            None
        };
        assert!(saved.is_some());
        assert_one_reason(&compare_lines(&c, &t), "does not record its cache state");
        if let JournalLine::RunHeader { cache_state, .. } = header_mut(&mut t) {
            *cache_state = saved;
        }
        assert!(cache_reasons(&compare_lines(&c, &t)).is_empty());
    }
}
