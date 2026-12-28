//! The iterative Forest evolution loop (Issue #10).
//!
//! ```text
//! load + copy immutable incumbent → bin cache → authoritative baseline
//!   ┌─▶ residuals → search set → histogram (GPU/CPU) → stumps / trees / oblique
//!   │     → candidate population → legacy screen or exact cohort rank → verification
//!   │     → accepted?  yes: promote clone to experimental incumbent, recompute
//!   └─────────────────  residuals, journal;  no: journal and continue
//! until timeout / max iterations / cancellation / repeated scorer failure
//! ```
//!
//! `best.json` starts as a byte-for-byte copy of the source creature and is
//! only ever replaced by a creature the scorer verified on the full corpus in
//! the same call as its parent.

use std::path::{Path, PathBuf};
use std::time::Instant;

use neat_core::training_data::TrainingDataConfig;
use rand::rngs::StdRng;
use rand::{RngCore, SeedableRng};

use crate::baseline::{AuthoritativeBaseline, establish_baseline};
use crate::bins::{BinBuildOptions, BinCache, ensure_bin_cache};
use crate::cancel::CancelToken;
use crate::candidates::{
    Candidate, CandidateConfig, Discovery, expand_discoveries, generate_candidates, random_stumps,
};
use crate::config::ForestsConfig;
use crate::corpus::{CorpusInfo, corpus_info};
use crate::enhancements::EnhancementLog;
use crate::histogram::{HistogramSet, search_stumps};
use crate::incumbent::{Incumbent, now_unix};
use crate::journal::{
    CacheState, CandidateRecord, ExperimentRecord, JournalLine, SummaryRecord, append_journal_line,
};
use crate::log;
use crate::meta::{CreatureMeta, Tag};
use crate::oblique::{ObliqueControls, search_oblique};
use crate::patch::Patch;
use crate::promote::{PromoteConfig, resolve_exact_ranking, screen_and_promote};
use crate::residuals::{ResidualCache, ensure_residual_cache};
use crate::scorer::DirectoryScorer;
use crate::strategies::{build_search_set, raw_sample};
use crate::tree::{TreeSearchControls, grow_tree};

/// Why the loop stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// Wall-clock budget exhausted.
    Timeout,
    /// `--max-iterations` reached.
    MaxIterations,
    /// SIGINT/SIGTERM.
    Cancelled,
    /// Too many consecutive scorer failures.
    ScorerFailures,
}

impl StopReason {
    /// Journal label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Timeout => "timeout",
            Self::MaxIterations => "max-iterations",
            Self::Cancelled => "cancelled",
            Self::ScorerFailures => "scorer-failures",
        }
    }
}

/// Outcome of a run.
#[derive(Debug, Clone)]
pub struct RunResult {
    /// `best.json`.
    pub best_path: PathBuf,
    /// `experiments.jsonl`.
    pub journal_path: PathBuf,
    /// Opening authoritative score.
    pub opening_score: f64,
    /// Final authoritative score.
    pub best_score: f64,
    /// Iterations run.
    pub iterations: u64,
    /// Accepted winners.
    pub acceptances: u64,
    /// Stop reason.
    pub stop_reason: StopReason,
    /// Seed used.
    pub seed: u64,
    /// Wall ms.
    pub wall_ms: u64,
    /// Final incumbent checksum.
    pub final_checksum: String,
    /// Iterations that failed on the scorer.
    pub scorer_failures: u64,
    /// The enhancement bundle written for Rebase, when `--enhancements` is on
    /// and the run accepted something. `None` means there is nothing to rebase
    /// and Rebase must not be invoked.
    pub enhancements_path: Option<PathBuf>,
}

struct State {
    incumbent: Incumbent,
    baseline: AuthoritativeBaseline,
    residuals: ResidualCache,
    meta: CreatureMeta,
    /// Strategy of the last accepted candidate.
    last_strategy: String,
    /// Output neuron uuid of the last accepted candidate.
    last_target: String,
    /// Full-scored non-winners with a positive authoritative Δ from the last
    /// iteration, carried forward as combination material.
    runner_ups: Vec<Patch>,
}

/// Commit **subject**: one score and one signed delta, nothing else (#98).
///
/// The delta is Rust's scientific rendering (`+1.27e-4`) — the format the whole
/// fleet is standardising on, so the same run reads the same way whichever tool
/// published it. Everything the old subject also carried lives in
/// [`forests_detail`], which belongs in the commit body.
/// The absolute, symlink-free path of `dir` as seen from this process's
/// working directory. Falls back to the absolute spelling when the directory
/// cannot be canonicalised.
fn resolve_cache_dir(dir: &Path) -> String {
    std::fs::canonicalize(dir)
        .or_else(|_| std::path::absolute(dir))
        .unwrap_or_else(|_| dir.to_path_buf())
        .display()
        .to_string()
}

fn forests_tag(opening: f64, score: f64) -> String {
    format!("🌳 Forests · score: {score:.6} ({:+.2e})", score - opening)
}

/// Commit **body** detail: what the subject no longer says (#98).
fn forests_detail(
    acceptances: u64,
    iterations: u64,
    last_strategy: &str,
    last_target: &str,
) -> String {
    let or_none = |s: &str| if s.is_empty() { "none" } else { s }.to_string();
    format!(
        "{acceptances} accepts / {iterations} iters · last: {} · 🎯 {}",
        or_none(last_strategy),
        or_none(last_target)
    )
}

fn write_best(
    path: &Path,
    state: &State,
    opening: f64,
    acceptances: u64,
    iterations: u64,
    arms: &str,
    quantise: &str,
) -> Result<(), String> {
    let mut meta = state.meta.clone();
    // Only a creature this run changed reaches here (acceptance only), so the
    // arms tag always describes the run that produced it (Issue #147). A run
    // that accepts nothing leaves `best.json` as the source text, inherited
    // `forests-arms` included.
    meta.upsert(crate::arms::ARMS_TAG, arms.to_string());
    // The last run's factor (Issue #177), on the same terms as the arms tag.
    // Per-condition provenance lives on each condition neuron and is never
    // rewritten here.
    meta.upsert(crate::quantise::QUANTISE_TAG, quantise.to_string());
    meta.upsert("score", format!("{}", state.baseline.score));
    meta.upsert("error", format!("{}", state.baseline.error));
    meta.upsert("forests", forests_tag(opening, state.baseline.score));
    meta.upsert(
        "forests-detail",
        forests_detail(
            acceptances,
            iterations,
            &state.last_strategy,
            &state.last_target,
        ),
    );
    let text = meta.serialize_with(&state.incumbent.creature, true)?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, text).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))
}

/// The winner tag's description of a tree that is not one axis-aligned
/// stump: its depth and every source it reads, hidden neurons by UUID
/// (Issue #139).
fn describe_tree(root: &crate::patch::Node) -> String {
    let hidden = root.hidden_sources();
    let mut out = format!(
        "depth {} tree over inputs {:?}",
        root.depth(),
        root.features()
    );
    if !hidden.is_empty() {
        out.push_str(&format!(" and hidden neurons {hidden:?}"));
    }
    out
}

/// Whether output's refit is due on its `visit`-th iteration (1-based, counted
/// per output, Issue #137): on its first visit when the incumbent was last
/// refitted on another corpus (`stale`), then every `every` visits. `every`
/// of 0 turns refits off.
fn refit_due(every: u64, stale: bool, visit: u64) -> bool {
    every > 0 && ((stale && visit == 1) || visit.is_multiple_of(every))
}

/// File this iteration's full-corpus verdicts in the shared cache (Issue #60).
///
/// Only candidates an ordinary full scorer call actually judged are filed:
/// sampled and cohort-ranking opinions are not verdicts, and a graft refusal belongs to the
/// creature rather than to the patch (see `crate::learnings`). `known` is
/// extended with whatever was filed, so a later iteration of the same run does
/// not file it again.
fn file_learnings(
    store: Option<&crate::learnings::LearningsStore>,
    known: &mut Vec<crate::learnings::Learning>,
    record: &ExperimentRecord,
    incumbent: &Incumbent,
    corpus: &CorpusInfo,
) {
    let Some(store) = store else { return };
    if record.scorer_error.is_some() {
        return;
    }
    let verdicts: Vec<crate::learnings::Verdict<'_>> = record
        .candidates
        .iter()
        // A refit is not a patch: nothing to replay elsewhere (Issue #137).
        .filter(|c| !crate::refit::is_refit_patch(&c.patch))
        // Nor is a readout refit (Issue #158).
        .filter(|c| !crate::readout::is_readout_patch(&c.patch))
        .filter_map(|c| {
            let delta = c.full_delta?;
            let accepted = record.winner.as_deref() == Some(c.id.as_str());
            // `patch` is the first of the stack and `combo` the rest of it,
            // empty for a single-patch candidate.
            let mut patches = vec![c.patch.clone()];
            patches.extend(c.combo.iter().cloned());
            Some(crate::learnings::Verdict {
                id: c.id.as_str(),
                patches,
                outcome: if accepted {
                    crate::learnings::Outcome::Accepted
                } else {
                    crate::learnings::Outcome::Rejected
                },
                delta,
            })
        })
        .collect();
    if verdicts.is_empty() {
        return;
    }
    let ctx = crate::learnings::Context {
        corpus: corpus.identity.clone(),
        inputs: incumbent.creature.input,
        outputs: incumbent.creature.output,
        incumbent: record.incumbent_checksum.clone(),
        incumbent_score: record.baseline_score,
        host: String::new(),
        at_unix: now_unix(),
    };
    let mut ctx = ctx;
    ctx.host = store.host().to_string();
    let filed = crate::learnings::file_verdicts(&verdicts, &ctx, known);
    if filed.is_empty() {
        return;
    }
    match store.append(&filed) {
        Ok(()) => {
            log::detail(&format!(
                "learnings: filed {} verdict(s) to {}",
                filed.len(),
                store.file().display()
            ));
            known.extend(filed);
        }
        // Never fail a run over the cache: the creature and the journal are the
        // deliverables, the cache is an optimisation.
        Err(e) => log::warn(&format!("learnings not written: {e}")),
    }
}

/// Label journalled as the search backend that produced a split (Issue #67).
///
/// Kept as a field rather than dropped: every discovery records how it was
/// found, so a second search path added later can be told apart from this one
/// in journals written before it existed.
const SEARCH_BACKEND: &str = "cpu";

/// Run the complete optimiser.
pub fn run_forests(
    cfg: &ForestsConfig,
    scorer: &dyn DirectoryScorer,
    cancel: &CancelToken,
) -> Result<RunResult, String> {
    cfg.validate()?;
    let started = Instant::now();
    let exact_ranking =
        resolve_exact_ranking(cfg.ranking_mode, scorer).map_err(|e| e.to_string())?;
    // Load before anything is written: a bad creature produces no output dir.
    let incumbent = Incumbent::load(&cfg.creature).map_err(|e| e.to_string())?;
    let creature_cfg = TrainingDataConfig::new(incumbent.creature.input, incumbent.creature.output);
    let corpus: CorpusInfo = corpus_info(&cfg.training_data, &creature_cfg)?;
    log::info(&format!(
        "incumbent {} ({} in / {} out, {} neurons, {} synapses); corpus {} records in {} files",
        incumbent.short_checksum(),
        incumbent.creature.input,
        incumbent.creature.output,
        incumbent.creature.neurons.len(),
        incumbent.creature.synapses.len(),
        corpus.record_count,
        corpus.file_count
    ));

    std::fs::create_dir_all(&cfg.output_dir)
        .map_err(|e| format!("{}: {e}", cfg.output_dir.display()))?;
    let workspace = cfg.output_dir.join("workspace");
    incumbent
        .write_workspace(&workspace)
        .map_err(|e| e.to_string())?;
    let best_path = cfg.output_dir.join("best.json");
    let journal_path = cfg.output_dir.join("experiments.jsonl");
    let winners_dir = cfg.output_dir.join("winners");
    std::fs::write(&best_path, &incumbent.text)
        .map_err(|e| format!("{}: {e}", best_path.display()))?;

    // The fleet's shared cache of what has been tried (Issue #60). Loaded once
    // — the directory is a git checkout the caller pulls between runs — and
    // extended in memory as this run reaches its own verdicts, so the dedupe
    // sees them too.
    let learnings_store = cfg.learnings_dir.as_ref().map(|dir| {
        crate::learnings::LearningsStore::new(
            dir.clone(),
            crate::learnings::CorpusId::new(corpus.identity.clone()),
            crate::learnings::HostName::new(
                cfg.learnings_host
                    .clone()
                    .unwrap_or_else(crate::learnings::default_host),
            ),
        )
    });
    let mut known: Vec<crate::learnings::Learning> = match &learnings_store {
        Some(store) => match store.load() {
            Ok(all) => {
                log::info(&format!(
                    "learnings: {} record(s) for this corpus in {}",
                    all.len(),
                    store.corpus_dir().display()
                ));
                all
            }
            Err(e) => {
                // A cache that cannot be read is a cache miss, never a reason
                // to abandon a run that would otherwise improve the creature.
                log::warn(&format!("learnings unreadable ({e}); continuing without"));
                Vec::new()
            }
        },
        None => Vec::new(),
    };

    let (seed, seed_source) = match cfg.seed {
        Some(s) => (s, "supplied"),
        None => (rand::rng().next_u64(), "drawn"),
    };
    log::info(&format!(
        "seed {seed} ({seed_source}); replay with --seed {seed}"
    ));
    // Candidate-family arms (Issue #147): draw what the caller left unset,
    // from the seed, before anything reads a family flag. The resolved config
    // is what the rest of the run, and the journal, see.
    let (resolved_cfg, arms) = crate::arms::resolve(cfg, seed);
    let cfg = &resolved_cfg;
    cfg.validate()?;
    // How constant leaves are fitted (Issue #202): its own draw, its own
    // stream, recorded whatever comes of the run.
    let (shrinkage_cfg, shrinkage) =
        crate::shrinkage::resolve(cfg, seed, &incumbent.checksum, &corpus.identity)?;
    let cfg = &shrinkage_cfg;
    let shrinkage_note = shrinkage.note();
    let mut shrinkage_outcome = crate::shrinkage::LeafShrinkageOutcome::new(&shrinkage);
    log::info(&shrinkage.describe());
    let arms_tag = arms.tag_with(&shrinkage.arm_item());
    if arms
        .0
        .iter()
        .any(|c| c.source != crate::arms::ArmSource::Set)
    {
        log::info(&format!("arms: {arms_tag}"));
    }
    // Quantisation (Issue #177): one factor for the whole run, drawn from the
    // seed on its own stream unless `--quantise-factor` gives it. Every run
    // quantises: random arms and `--enhancements` do not change that.
    let quantise = crate::quantise::resolve(cfg.quantise_factor, seed)?;
    let run_quantise = quantise.provenance(seed, &corpus.identity);
    log::info(&format!(
        "quantise: every new condition on the {} grid ({}{})",
        crate::quantise::canonical(quantise.factor),
        run_quantise.run_tag(),
        if quantise.source == crate::quantise::FactorSource::Drawn {
            format!(
                "; replay with --seed {seed} or --quantise-factor {}",
                crate::quantise::canonical(quantise.factor)
            )
        } else {
            String::new()
        }
    ));
    let quantise_tag = run_quantise.run_tag();
    let mut rng = StdRng::seed_from_u64(seed);

    let cache_dir = cfg.cache_dir();
    // Recorded before any cache is built so the A/B comparison can refuse arms
    // that did not start from the same cache state (Issue #155).
    let cache_state = CacheState {
        bin_cache_present: crate::bins::cache_path(&cache_dir).exists(),
        residual_cache_present: crate::residuals::cache_path(&cache_dir, &incumbent).exists(),
    };
    log::info(&format!(
        "cache state at start: bin cache {}, residual cache {}",
        if cache_state.bin_cache_present {
            "warm"
        } else {
            "cold"
        },
        if cache_state.residual_cache_present {
            "warm"
        } else {
            "cold"
        },
    ));
    let bin_opts = BinBuildOptions {
        bins: cfg.bins,
        sample_records: cfg.bin_sample_records,
        memory_budget_bytes: cfg.bin_memory_budget_bytes,
        chunk_records: cfg.chunk_records,
    };
    let quantile_bins: BinCache = ensure_bin_cache(
        &cfg.training_data,
        &cache_dir,
        &creature_cfg,
        &corpus,
        &bin_opts,
    )
    .map_err(|e| e.to_string())?;
    // The search only ever sees the grid (Issue #177): rows are binned, splits
    // searched and leaves fitted on edges that are grid points, so the split a
    // candidate carries is the split it was scored on.
    let bins: BinCache = quantile_bins
        .quantised(quantise.factor)
        .map_err(|e| e.to_string())?;

    // `ensure_bin_cache` has created the directory, so this resolves to the
    // real location whatever relative path or symlink named it. Recorded here
    // because `compare` runs later, from another working directory.
    let cache_dir_resolved = resolve_cache_dir(&cache_dir);

    append_journal_line(
        &journal_path,
        &JournalLine::RunHeader {
            timestamp_unix: now_unix(),
            seed,
            seed_source: seed_source.into(),
            version: env!("CARGO_PKG_VERSION").into(),
            source_creature: cfg.creature.display().to_string(),
            incumbent_checksum: incumbent.checksum.clone(),
            corpus_identity: corpus.identity.clone(),
            bin_cache: format!("{}:{}", bins.meta.corpus_identity, bins.meta.requested_bins),
            config: serde_json::to_value(cfg).map_err(|e| e.to_string())?,
            arms: arms_tag.clone(),
            cache_state: Some(cache_state),
            cache_dir_resolved: Some(cache_dir_resolved),
            quantise: Some(run_quantise.clone()),
            leaf_shrinkage: Some(Box::new(shrinkage.clone())),
        },
    )?;

    let residuals = ensure_residual_cache(
        &incumbent,
        &cfg.training_data,
        &cache_dir,
        &corpus,
        cfg.chunk_records,
        cfg.analysis_threads,
    )
    .map_err(|e| e.to_string())?;
    log::info(&format!(
        "local MSE {:.6e}; establishing authoritative baseline…",
        residuals.meta.local_mse
    ));
    let baseline = establish_baseline(
        &incumbent,
        &cfg.training_data,
        &corpus,
        scorer,
        &workspace,
        cfg.parity_policy(),
        Some(residuals.meta.local_mse),
    )?;
    log::ok(&format!(
        "baseline score {:.9} error {:.6e} ({}) — parity {}",
        baseline.score,
        baseline.error,
        baseline.scorer_backend.clone().unwrap_or_default(),
        baseline.parity
    ));
    append_journal_line(&journal_path, &JournalLine::Baseline(baseline.clone()))?;
    let opening_score = baseline.score;
    // Producer side of population re-entry (stSoftwareAU/NEAT-AI-Rebase#65).
    // Opened on the creature the run starts from and on the score just
    // established, because those are the facts every filed patch is stamped
    // with — rebuilding them later would name a creature nobody else has.
    let bundle_path = cfg.output_dir.join("enhancements.json");
    let mut enhancements = if cfg.enhancements {
        let log = EnhancementLog::open(&incumbent.creature, opening_score, &corpus.identity)?;
        log::info(&format!(
            "re-entry: filing accepted patches for Rebase (--enhancements) → {}",
            bundle_path.display()
        ));
        log
    } else {
        log::info("re-entry: direct path; --enhancements is off, no bundle will be written");
        EnhancementLog::off()
    };
    let meta = CreatureMeta::from_json(&incumbent.text);
    let mut state = State {
        incumbent,
        baseline,
        residuals,
        meta,
        last_strategy: String::new(),
        last_target: String::new(),
        runner_ups: Vec::new(),
    };

    // Refit (Issue #137): due on each output's first iteration when the
    // incumbent was last refitted on another corpus, then every
    // `--refit-every` iterations.
    let stale_refit = state
        .meta
        .tags
        .iter()
        .find(|t| t.name == crate::refit::REFIT_CORPUS_TAG)
        .is_none_or(|t| t.value != corpus.identity);
    // Each output's own visit count: the cadence is per output, so a
    // `--refit-every` that is a multiple of the output count cannot land on
    // the same output every time.
    let mut output_visits: Vec<u64> = vec![0; state.incumbent.creature.output];
    // The incumbent checksum the readout pass last ran on, per output
    // (Issue #158).
    let mut readout_ran_on: Vec<Option<String>> = vec![None; state.incumbent.creature.output];
    let mut iterations = 0u64;
    let mut acceptances = 0u64;
    let mut scorer_failures = 0u64;
    let mut consecutive_failures = 0u32;
    let stop_reason;
    loop {
        if cancel.is_cancelled() {
            stop_reason = StopReason::Cancelled;
            break;
        }
        if started.elapsed() >= cfg.timeout {
            stop_reason = StopReason::Timeout;
            break;
        }
        if cfg.max_iterations.is_some_and(|m| iterations >= m) {
            stop_reason = StopReason::MaxIterations;
            break;
        }
        if consecutive_failures >= cfg.max_consecutive_scorer_failures {
            stop_reason = StopReason::ScorerFailures;
            break;
        }
        iterations += 1;
        let iteration_seed = seed ^ iterations.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let output = ((iterations - 1) % state.incumbent.creature.output as u64) as usize;
        output_visits[output] += 1;
        log::info(&format!(
            "iteration {iterations}: incumbent {} output {output} (score {:.9})",
            state.incumbent.short_checksum(),
            state.baseline.score
        ));
        // Where this iteration's corrections can enter (Issue #58). On a
        // creature whose output is clamped by `MINIMUM`/`MAXIMUM` aggregates
        // that is a hidden neuron behind the clamps, not the output itself; an
        // output nothing can be grafted onto is worth saying before a whole
        // iteration of search is spent finding candidates that cannot be used.
        match neat_ai_rebase::forest::graft_anchor(&state.incumbent.creature, output) {
            Ok((uuid, gain)) if gain != 1.0 => log::detail(&format!(
                "corrections enter at `{uuid}` behind the output's clamps (gain {gain:.6})"
            )),
            Ok(_) => {}
            Err(e) => log::warn(&format!("output {output} cannot take a graft: {e}")),
        }

        // ---- search -------------------------------------------------------
        let search_started = Instant::now();
        let mut set = build_search_set(
            cfg,
            &bins,
            &state.residuals,
            &cfg.training_data,
            output,
            iteration_seed,
        )?;
        // Hidden-neuron columns (Issue #139): the incumbent's own learned
        // features, binned and appended after the inputs. The search then
        // uses a per-iteration copy of the bin cache that carries their edges.
        let mut hidden_bins: Option<BinCache> = None;
        let hidden_columns = if cfg.hidden_features > 0 {
            let mut extended = bins.clone();
            match crate::hidden::append_hidden_columns(
                &mut set,
                &mut extended,
                &state.incumbent.creature,
                output,
                &cfg.training_data,
                cfg.chunk_records,
                cfg.hidden_features,
                cfg.bins,
            ) {
                Ok(columns) => {
                    log::detail(&format!(
                        "hidden features: {} of {} eligible neuron(s) appended",
                        columns.uuids.len(),
                        columns.eligible
                    ));
                    hidden_bins = Some(extended);
                    (!columns.uuids.is_empty()).then_some(columns)
                }
                Err(e) => {
                    log::warn(&format!("hidden features: {e}"));
                    None
                }
            }
        } else {
            None
        };
        let search_bins: &BinCache = hidden_bins.as_ref().unwrap_or(&bins);
        let bins_per_feature = set.bins_per_feature(search_bins);
        let hist = HistogramSet::from_source_threads(
            &set.source,
            &bins_per_feature,
            cfg.analysis_threads,
        )?;
        // Journalled against every discovery, so a future second search path
        // can be told apart from this one after the fact (Issue #67).
        let backend_label = SEARCH_BACKEND.to_string();
        // Σ of the search set's importance weights — the denominator any
        // weighted count has to be compared against (Issue #64). Equal to the
        // row count when every weight is 1, which is every stride-sampled set.
        let searched_weight = hist.total_count;
        let mut controls = cfg.search_controls();
        // `K` is in search records; the counts are in importance-weight units
        // (Issue #202). The mean weight is exactly 1 for an unweighted set.
        controls.leaf_prior *= searched_weight / set.records().max(1) as f64;
        let controls = controls;
        let threshold = set.threshold(search_bins);
        let stumps = search_stumps(&hist, &threshold, &controls, &backend_label);
        let mut discoveries: Vec<Discovery> = stumps
            .iter()
            .map(|s| Discovery::from_stump(s, set.feature_map[s.feature], &backend_label))
            .collect();
        let mut strategies: Vec<String> = vec!["histogram-stump".into()];
        if cfg.max_depth > 1 {
            let tree_controls = TreeSearchControls {
                stump: controls.clone(),
                max_depth: cfg.max_depth,
                growth: cfg.growth,
            };
            // `None` is the unconstrained best-first tree; the rest fix the
            // first split to one of the best-ranked stumps, one per distinct
            // feature (Issue #63).
            let mut roots: Vec<Option<(usize, usize)>> = vec![None];
            roots.extend(
                crate::tree::root_features(&stumps, cfg.tree_roots)
                    .into_iter()
                    .map(Some),
            );
            for root in roots {
                for t in grow_tree(
                    &set.source,
                    &bins_per_feature,
                    &threshold,
                    &|f| set.feature_map[f],
                    &tree_controls,
                    root,
                )? {
                    if t.depth > 1 {
                        discoveries.push(Discovery::from_tree(&t, &backend_label));
                    }
                }
            }
            strategies.push(format!("histogram-tree-depth{}", cfg.max_depth));
        }
        if cfg.oblique_candidates > 0 {
            let mut feats: Vec<usize> = Vec::new();
            for s in &stumps {
                let f = set.feature_map[s.feature];
                // Oblique search re-reads raw input values; a hidden column
                // has none (Issue #139).
                if f >= state.incumbent.creature.input {
                    continue;
                }
                if !feats.contains(&f) {
                    feats.push(f);
                }
                if feats.len() >= 6 {
                    break;
                }
            }
            if feats.len() >= 2 {
                let raw = raw_sample(
                    &set,
                    &feats,
                    &cfg.training_data,
                    &bins,
                    state.incumbent.creature.output,
                    cfg.chunk_records,
                )?;
                let scales: Vec<f32> = feats.iter().map(|&f| bins.scale(f)).collect();
                let ob = ObliqueControls {
                    stump: controls.clone(),
                    count: cfg.oblique_candidates,
                    random_combos: cfg.oblique_candidates * 4,
                    jitter_rounds: 2,
                    max_terms: 3,
                    factor: quantise.factor,
                };
                for o in search_oblique(&raw, &scales, &ob, Some(0), &mut rng) {
                    discoveries.push(Discovery::from_oblique(&o));
                }
                strategies.push("oblique-split".into());
            }
        }
        // Refinements (Issue #140): split leaves already on the creature, read
        // back from its structure, on the rows that reach each one.
        if cfg.refine_leaves > 0 {
            match crate::refine::ForestView::read(&state.incumbent.creature, output) {
                Ok(view) => {
                    let refined = crate::refine::search_refinements(
                        &view,
                        &set,
                        hidden_columns.as_ref(),
                        search_bins,
                        &cfg.training_data,
                        state.incumbent.creature.output,
                        cfg.chunk_records,
                        &crate::refine::RefineControls {
                            leaves: cfg.refine_leaves,
                            max_total_depth: cfg.refine_max_depth,
                            max_depth: cfg.max_depth,
                            stump: controls.clone(),
                            growth: cfg.growth,
                            threads: cfg.analysis_threads,
                        },
                    )?;
                    log::detail(&format!(
                        "refine: {} tree(s), {} leaves on the anchor; {} searched, {} discoveries",
                        refined.trees,
                        refined.leaves,
                        refined.searched,
                        refined.discoveries.len()
                    ));
                    if !refined.discoveries.is_empty() {
                        strategies.push("refine".into());
                    }
                    discoveries.extend(refined.discoveries);
                }
                Err(e) => log::warn(&format!("refine: cannot read the trees: {e}")),
            }
        }
        // Everything found so far has constant leaves fitted by the shared
        // estimator; linear leaves below have their own fit (Issue #202).
        if let Some(note) = &shrinkage_note {
            for d in &mut discoveries {
                d.mark_shrunk(controls.leaf_prior, note);
            }
        }
        // Linear leaves (Issue #138): an intercept and a slope on a second
        // input per side, for a pool that is not ranked by constant gain alone.
        if cfg.linear_leaf_conditions > 0 {
            let existing: Vec<crate::patch::Condition> =
                crate::refine::ForestView::read(&state.incumbent.creature, output)
                    .map(|v| v.nodes.into_iter().map(|n| n.condition).collect())
                    .unwrap_or_default();
            let pool = crate::linear::condition_pool(
                &stumps,
                &existing,
                &set,
                search_bins,
                cfg.linear_leaf_conditions,
                &mut rng,
            );
            let found = crate::linear::search_linear_stumps(
                &set,
                search_bins,
                &pool,
                &controls,
                state.incumbent.creature.input,
                cfg.analysis_threads,
                cfg.linear_leaf_conditions,
            )?;
            log::detail(&format!(
                "linear leaves: {} condition(s) in the pool, {} beat their constant leaves",
                pool.len(),
                found.len()
            ));
            if !found.is_empty() {
                strategies.push("linear-leaf".into());
            }
            for (rank, stump) in found.iter().enumerate() {
                discoveries.extend(stump.discoveries(&set, search_bins, rank < 2));
            }
        }
        let search_ms = search_started.elapsed().as_millis() as u64;

        // ---- candidates ---------------------------------------------------
        let graft_started = Instant::now();
        let sigma = state.residuals.meta.stats[output].correction_mse.sqrt() as f32;
        let cand_cfg = CandidateConfig {
            magnitude_scales: cfg.magnitude_scales.clone(),
            random_candidates: cfg.random_candidates,
            max_candidates: cfg.candidates,
            backend: backend_label.clone(),
            search_records: set.records(),
            max_correction: cfg.max_correction as f32,
            random_scale: if sigma.is_finite() && sigma > 0.0 {
                sigma
            } else {
                0.01
            },
            threshold_jitter: cfg.threshold_jitter,
            notes: set.notes.clone(),
            graft_constants: cfg.graft_constants,
            if_correction: cfg.if_correction,
        };
        let mut patches = expand_discoveries(
            &discoveries,
            search_bins,
            output,
            &state.incumbent.checksum,
            iteration_seed,
            &cand_cfg,
        );
        if cfg.random_candidates > 0 {
            patches.extend(random_stumps(
                &bins,
                output,
                &state.incumbent.checksum,
                iteration_seed,
                &mut rng,
                &cand_cfg,
            ));
            strategies.push("random-stump".into());
        }
        // A discovery on a hidden column names it by extended index; the
        // patch names the neuron by UUID, so it stays portable (Issue #139).
        if let Some(columns) = &hidden_columns {
            let resolved = patches
                .iter_mut()
                .map(|p| columns.resolve(p))
                .filter(|&c| c)
                .count();
            if resolved > 0 {
                strategies.push("hidden-features".into());
            }
        }
        // Combinations: stack the top-k distinct discoveries, and carry the
        // previous iteration's near-winners forward onto the new incumbent
        // (alone, together, and together with this iteration's best).
        let mut combo_groups: Vec<Vec<Patch>> = Vec::new();
        // What the fleet already knows (Issue #60), ahead of this iteration's
        // own discoveries: a patch another host got past the full scorer is
        // better evidence than a proxy gain, and it is the only way a win
        // survives the fittest creature moving on before we could re-apply it.
        if !known.is_empty() {
            // Only what can graft here, and under `--enhancements` only what
            // NEAT-AI-Rebase can replay: `--refine-leaves` and
            // `--hidden-features` are refused there, and the shared cache must
            // not bring their patches in by the back door, where Rebase would
            // refuse them and fail the bundle.
            let replayable =
                crate::learnings::replayable(&known, &state.incumbent.creature, cfg.enhancements);
            let chosen = crate::learnings::choose(
                &replayable,
                &state.incumbent.checksum,
                state.incumbent.creature.input,
                state.incumbent.creature.output,
                &crate::learnings::grafted_patch_ids(&state.incumbent.creature),
                &crate::learnings::ReplayConfig {
                    max: cfg.learnings_replay,
                    retry_after_secs: cfg.learnings_retry_after_secs,
                    now_unix: now_unix(),
                },
            );
            if !chosen.is_empty() {
                let (mut wins, mut retries) = (0, 0);
                let mut replayed = Vec::new();
                for learning in &chosen {
                    match learning.outcome {
                        crate::learnings::Outcome::Accepted => wins += 1,
                        crate::learnings::Outcome::Rejected => retries += 1,
                    }
                    let group = learning.replay(&state.incumbent.checksum);
                    if group.len() == 1 {
                        replayed.extend(group);
                    } else {
                        combo_groups.push(group);
                    }
                }
                log::detail(&format!(
                    "replaying {} cached candidate(s): {wins} the fleet accepted elsewhere, {retries} due another try",
                    chosen.len()
                ));
                // Ahead of this iteration's own discoveries: the cohort is
                // capped, and known-good beats predicted-good.
                replayed.append(&mut patches);
                patches = replayed;
                strategies.push("replay".into());
            }
            // The other half of the cheat: drop what the fleet has already
            // proved does not work, so the slot goes to the next discovery
            // rather than to a scorer call whose answer is on file. A patch
            // that ever cleared the full scorer is never dropped, and after
            // the retry window the mistake is worth making again.
            let avoid = crate::learnings::known_failures(
                &known,
                &crate::learnings::ReplayConfig {
                    max: cfg.learnings_replay,
                    retry_after_secs: cfg.learnings_retry_after_secs,
                    now_unix: now_unix(),
                },
            );
            if !avoid.is_empty() {
                let before = patches.len() + combo_groups.len();
                patches.retain(|p| !avoid.contains(&p.id()));
                combo_groups.retain(|g| !avoid.contains(&crate::candidates::combo_id(g)));
                let dropped = before - (patches.len() + combo_groups.len());
                if dropped > 0 {
                    log::detail(&format!(
                        "skipping {dropped} candidate(s) the fleet has already scored and turned down"
                    ));
                    strategies.push("avoid-known-failures".into());
                }
            }
        }
        // Boosting rounds (#40): subtract the best patch from the sample
        // residuals, search again, and verify the bundle's prefixes together.
        // A refinement applies on one leaf's rows only, and a linear leaf's
        // slope is not a bin-space correction: the boosting residual update
        // can express neither, so neither seeds a bundle.
        if cfg.boost_rounds > 1
            && let Some(first) = patches.first().cloned()
            && first.parent.is_none()
            && !first.root.has_slopes()
        {
            let boost_started = Instant::now();
            let mut boosted = set.clone();
            let mut bundle = vec![first];
            for round in 2..=cfg.boost_rounds {
                let Some(last) = bundle.last() else { break };
                // The bundle holds resolved patches (hidden terms by UUID);
                // the residual update needs the tree on the extended columns.
                let on_columns = match &hidden_columns {
                    Some(columns) => columns.unresolved(&last.root),
                    None => last.root.clone(),
                };
                if let Err(e) =
                    crate::strategies::apply_patch_residuals(&mut boosted, search_bins, &on_columns)
                {
                    log::detail(&format!("boosting stopped after round {}: {e}", round - 1));
                    break;
                }
                let h = HistogramSet::from_source_threads(
                    &boosted.source,
                    &bins_per_feature,
                    cfg.analysis_threads,
                )?;
                let Some(best) = search_stumps(&h, &threshold, &controls, &backend_label)
                    .into_iter()
                    .next()
                else {
                    break;
                };
                let d =
                    Discovery::from_stump(&best, boosted.feature_map[best.feature], &backend_label);
                let mut p = Patch::new(
                    output,
                    d.root.clone(),
                    crate::patch::Provenance {
                        strategy: "boost-round".into(),
                        backend: d.backend.clone(),
                        predicted_gain: d.gain,
                        affected_records: d.affected as u64,
                        search_records: boosted.records(),
                        incumbent_checksum: state.incumbent.checksum.clone(),
                        seed: Some(iteration_seed),
                        quantise: None,
                        notes: vec![format!("boost-round={round}")],
                    },
                );
                p.provenance.notes.extend(boosted.notes.iter().cloned());
                p.provenance.notes.extend(shrinkage_note.iter().cloned());
                if let Some(columns) = &hidden_columns {
                    columns.resolve(&mut p);
                }
                bundle.push(p);
            }
            for k in 2..=bundle.len() {
                combo_groups.push(bundle[..k].to_vec());
            }
            if bundle.len() > 1 {
                strategies.push(format!("boost-rounds/{}", bundle.len()));
                log::detail(&format!(
                    "boosting: {} rounds in {} ms",
                    bundle.len(),
                    boost_started.elapsed().as_millis()
                ));
            }
        }
        if cfg.combo_candidates > 0 {
            let ranked: Vec<Patch> = patches.iter().take(discoveries.len()).cloned().collect();
            combo_groups.extend(crate::candidates::top_k_groups(
                &ranked,
                cfg.combo_candidates.max(2),
            ));
            if !state.runner_ups.is_empty() {
                let carried: Vec<Patch> = state
                    .runner_ups
                    .iter()
                    .map(|p| {
                        let mut p = p.clone();
                        p.provenance.strategy = format!("carry-forward:{}", p.provenance.strategy);
                        p.provenance
                            .notes
                            .push(format!("carried from iteration {}", iterations - 1));
                        p
                    })
                    .collect();
                // Each runner-up alone on the new incumbent.
                patches.extend(carried.iter().cloned());
                if carried.len() >= 2 {
                    combo_groups.push(carried.clone());
                }
                if let Some(best) = ranked.first() {
                    let mut g = vec![best.clone()];
                    g.extend(carried.iter().cloned());
                    combo_groups.push(g);
                }
                strategies.push("carry-forward".into());
            }
            strategies.push("combo".into());
        }
        let generated = (patches.len() + combo_groups.len()) as u64;
        // Issue #177: what this run made carries its factor; a replay keeps
        // the factor of the run that made it. Nothing reaches a graft with a
        // condition off its declared grid.
        let quantise_rejected =
            crate::quantise::stamp_and_gate(&mut patches, &mut combo_groups, &run_quantise);
        for (id, why) in &quantise_rejected {
            log::warn(&format!("discarded {id}: {why}"));
        }
        let (mut candidates, mut discarded): (Vec<Candidate>, Vec<(String, String)>) =
            crate::candidates::generate_combos(
                &state.incumbent,
                combo_groups,
                "combination",
                cfg.graft_constants,
            );
        let combos_kept = candidates.len();
        let room = cfg.candidates.saturating_sub(candidates.len());
        let single_cfg = CandidateConfig {
            max_candidates: room,
            ..cand_cfg.clone()
        };
        discarded.extend(quantise_rejected);
        let (singles, single_discarded) =
            generate_candidates(&state.incumbent, patches, &single_cfg);
        // Singles first (rank order), then combinations.
        let combos: Vec<Candidate> = std::mem::take(&mut candidates);
        candidates = singles;
        candidates.extend(combos);
        discarded.extend(single_discarded);
        if refit_due(cfg.refit_every, stale_refit, output_visits[output]) {
            let refit_started = Instant::now();
            match crate::refit::refit_candidates(
                &state.incumbent.creature,
                &state.incumbent.checksum,
                output,
                &set,
                &cfg.training_data,
                cfg.chunk_records,
                &crate::refit::RefitControls {
                    records: cfg.refit_records,
                    steps: cfg.refit_steps.clone(),
                    ridges: cfg.refit_ridges.clone(),
                    max_iterations: 200,
                },
                &corpus.identity,
            ) {
                Ok(crate::refit::RefitBatch {
                    candidates: refits,
                    discarded: refit_discarded,
                    summary,
                }) => {
                    log::detail(&format!(
                        "refit: {} leaves on {} rows ({} clamped) → {} candidate(s) in {} ms",
                        summary.leaves,
                        summary.rows,
                        summary.clamped_rows,
                        refits.len(),
                        refit_started.elapsed().as_millis()
                    ));
                    if !refits.is_empty() {
                        strategies.push("refit".into());
                    }
                    // Ahead of the grafts: few, and nothing else reaches every
                    // leaf at once.
                    let mut ordered = refits;
                    ordered.append(&mut candidates);
                    candidates = ordered;
                    discarded.extend(refit_discarded);
                }
                Err(e) => log::warn(&format!("refit: {e}")),
            }
        }
        // The pass is skipped once a full-corpus scorer call has judged every
        // one of its candidates on this incumbent, and reruns after the
        // incumbent changes. A sample-screen drop does not count: it ranks, it
        // does not accept (Issue #158).
        let mut readout_ids: Vec<String> = Vec::new();
        let mut readout_ran_checksum = String::new();
        if cfg.readout_refit
            && !cfg.enhancements
            && readout_ran_on[output].as_deref() != Some(state.incumbent.checksum.as_str())
        {
            readout_ran_checksum = state.incumbent.checksum.clone();
            let readout_started = Instant::now();
            match crate::readout::readout_candidates(
                &state.incumbent.creature,
                &state.incumbent.checksum,
                output,
                &cfg.training_data,
                cfg.chunk_records,
                corpus.record_count,
                &crate::readout::ReadoutControls {
                    records: cfg.readout_records,
                    threads: cfg.analysis_threads,
                    max_iterations: 50,
                },
                &corpus.identity,
            ) {
                Ok(crate::readout::ReadoutBatch {
                    candidates: readouts,
                    discarded: readout_discarded,
                    summary,
                }) => {
                    if let Some(why) = &summary.skipped {
                        log::detail(&format!("readout: skipped: {why}"));
                    } else {
                        let show =
                            |v: Option<f64>| v.map_or("-".to_string(), |x| format!("{x:.6}"));
                        log::detail(&format!(
                            "readout: {} clamp(s), {} equal IF pair(s) on {} rows: SSE {:.6} → chain {} / pairs {} → live branch {}, {} one-sided synapse(s) {}, {} live clamp(s) {}, {} taken-branch IF(s) {} → {} candidate(s) in {} ms",
                            summary.links,
                            summary.pairs,
                            summary.rows,
                            summary.sse_before,
                            show(summary.sse_chain),
                            show(summary.sse_pairs),
                            summary.live_branch.as_deref().unwrap_or("-"),
                            summary.one_sided,
                            show(summary.sse_one_sided),
                            summary.clamps,
                            show(summary.sse_clamp),
                            summary.taken_ifs,
                            show(summary.sse_taken),
                            readouts.len(),
                            readout_started.elapsed().as_millis()
                        ));
                        if let Some(why) = &summary.branch_skipped {
                            log::detail(&format!("readout: live branch skipped: {why}"));
                        }
                        for why in &summary.clamp_skipped {
                            log::detail(&format!("readout: clamp skipped: {why}"));
                        }
                        for why in &summary.taken_skipped {
                            log::detail(&format!("readout: taken-branch IF skipped: {why}"));
                        }
                    }
                    log::detail(&format!(
                        "readout: dead-branch: {} IF(s) flattened, {} neuron(s) and {} synapse(s) removed",
                        summary.dead_ifs,
                        summary.dead_neurons_removed,
                        summary.dead_synapses_removed
                    ));
                    for why in &summary.dead_skipped {
                        log::detail(&format!("readout: dead-branch skipped: {why}"));
                    }
                    if readouts.is_empty() {
                        readout_ran_on[output] = Some(readout_ran_checksum.clone());
                    } else {
                        strategies.push("readout".into());
                        readout_ids = readouts.iter().map(|c| c.id.clone()).collect();
                    }
                    let mut ordered = readouts;
                    ordered.append(&mut candidates);
                    candidates = ordered;
                    discarded.extend(readout_discarded);
                }
                Err(e) => {
                    readout_ran_on[output] = Some(readout_ran_checksum.clone());
                    log::warn(&format!("readout: {e}"));
                }
            }
        }
        for (id, why) in &discarded {
            log::detail(&format!("discarded {id}: {why}"));
        }
        log::detail(&format!("{combos_kept} combination candidate(s)"));
        let graft_ms = graft_started.elapsed().as_millis() as u64;
        log::detail(&format!(
            "search {search_ms} ms on {} records × {} features via {backend_label}: {} stumps, {} discoveries, {} candidates ({} discarded)",
            set.records(),
            set.features(),
            stumps.len(),
            discoveries.len(),
            candidates.len(),
            discarded.len()
        ));

        // ---- score --------------------------------------------------------
        let mut record = ExperimentRecord {
            ranking_mode: Some(if exact_ranking { "exact" } else { "legacy" }.into()),
            ranking: None,
            verification_ms: None,
            scoring_ms: None,
            iteration: iterations,
            timestamp_unix: now_unix(),
            incumbent_checksum: state.incumbent.checksum.clone(),
            baseline_score: state.baseline.score,
            search_backend: backend_label.clone(),
            search_set: set.label(),
            search_records: set.records(),
            search_features: set.features() as u64,
            strategies,
            search_ms,
            graft_ms,
            candidates_generated: generated,
            candidates_discarded: discarded.len() as u64,
            discarded: discarded
                .iter()
                .map(|(id, why)| crate::journal::DiscardRecord {
                    id: id.clone(),
                    reason: why.clone(),
                })
                .collect(),
            candidates: candidates
                .iter()
                .map(|c| CandidateRecord {
                    id: c.id.clone(),
                    strategy: c.strategy(),
                    backend: c.patch.provenance.backend.clone(),
                    depth: c.depth(),
                    features: c.features(),
                    hidden_sources: c.hidden_sources(),
                    predicted_gain: c.predicted_gain(),
                    affected_records: c.affected_records(),
                    // The weighted total, not the row count: under
                    // residual-weighted sampling the numerator estimates a
                    // corpus-wide count and the two must be on one scale
                    // (Issue #64).
                    affected_fraction: crate::journal::affected_fraction(
                        c.affected_records() as f64,
                        searched_weight,
                        set.records(),
                    ),
                    screen_score: None,
                    screen_delta: None,
                    screen_rank: None,
                    screen_promoted: None,
                    screen_bypass: None,
                    exact_score: None,
                    exact_delta: None,
                    exact_rank: None,
                    promoted: false,
                    bypass: false,
                    full_score: None,
                    full_delta: None,
                    patch: c.patch.clone(),
                    combo: c.combo.clone(),
                })
                .collect(),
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
        if candidates.is_empty() {
            log::warn("no valid candidates this iteration");
            shrinkage_outcome.observe(&record);
            append_journal_line(&journal_path, &JournalLine::Experiment(Box::new(record)))?;
            continue;
        }
        if cancel.is_cancelled() {
            // Abandon before any scorer work; the iteration is not counted.
            iterations -= 1;
            stop_reason = StopReason::Cancelled;
            break;
        }
        // Frugal screen (#40): the screen exists to choose `promote_count`
        // candidates; when the cohort already fits, go straight to the full call.
        let screen_rate = if !exact_ranking && candidates.len() <= cfg.promote_count {
            None
        } else {
            cfg.screen_sample_rate
        };
        let promote_cfg = PromoteConfig {
            exact_ranking,
            corpus_records: corpus.record_count,
            screen_sample_rate: screen_rate,
            screen_phase: iterations,
            screen_threshold: cfg.screen_threshold,
            promote_count: cfg.promote_count,
            explore_quota: cfg.explore_quota,
            min_improvement: cfg.min_improvement,
            authoritative_baseline: state.baseline.score,
            baseline_drift_epsilon: cfg.baseline_drift_epsilon,
            preserve_dirs: cfg.preserve_candidates,
        };
        let work_dir = workspace.join(format!("iteration-{iterations:04}"));
        let scoring_started = Instant::now();
        let outcome = match screen_and_promote(
            &candidates,
            &state.incumbent.creature,
            &cfg.training_data,
            scorer,
            &work_dir,
            &promote_cfg,
            &mut rng,
        ) {
            Ok(o) => o,
            Err(e) => {
                scorer_failures += 1;
                consecutive_failures += 1;
                log::warn(&format!("scorer failure: {e}"));
                record.scoring_ms = Some(scoring_started.elapsed().as_millis() as u64);
                record.scorer_error = Some(e.to_string());
                shrinkage_outcome.observe(&record);
                append_journal_line(&journal_path, &JournalLine::Experiment(Box::new(record)))?;
                continue;
            }
        };
        if !cfg.preserve_candidates {
            let _ = std::fs::remove_dir_all(&work_dir);
        }
        record.scoring_ms = Some(scoring_started.elapsed().as_millis() as u64);
        record.record_scoring(&outcome);
        if let Some(e) = &outcome.verification_error {
            scorer_failures += 1;
            consecutive_failures += 1;
            log::warn(&format!("standalone verification failure: {e}"));
            shrinkage_outcome.observe(&record);
            append_journal_line(&journal_path, &JournalLine::Experiment(Box::new(record)))?;
            continue;
        }
        consecutive_failures = 0;
        if let Some(v) = &outcome.veto {
            log::warn(v);
        }
        // Exact ranking scores the entire cohort on the full corpus; its
        // standalone verification scores at most one candidate. Ranking is
        // sufficient to spend the pass, never to accept a winner. In legacy
        // mode every readout must survive the screen and be fully scored.
        // Scorer failures and baseline vetoes must not spend it (Issue #158).
        let readout_scores = outcome
            .ranking
            .as_ref()
            .map(|ranking| &ranking.scores)
            .or_else(|| outcome.full.as_ref().map(|full| &full.scores));
        if outcome.veto.is_none()
            && let Some(scores) = readout_scores
            && !readout_ids.is_empty()
            && readout_ids.iter().all(|id| scores.contains_key(id))
        {
            readout_ran_on[output] = Some(readout_ran_checksum.clone());
        }
        match (&outcome.winner, &outcome.full) {
            (Some((id, improvement)), Some(full)) => {
                let winner = candidates
                    .iter()
                    .find(|c| &c.id == id)
                    .ok_or("winner id not in cohort")?;
                let result = &full.scores[id];
                let new_incumbent = Incumbent::from_creature(
                    winner.creature.clone(),
                    &format!("winner-{acceptances:04}"),
                )
                .map_err(|e| e.to_string())?;
                acceptances += 1;
                log::ok(&format!(
                    "iteration {iterations}: accepted {id} ({}) Δscore {improvement:+.3e} → {:.9}; affected {} of {} search records",
                    winner.strategy(),
                    result.score,
                    winner.patch.provenance.affected_records,
                    set.records()
                ));
                // File what was authoritatively accepted, in the order the
                // winner applies it: `patch` then `combo`. A combo that grew
                // from an already-filed single appends only its new members, so
                // the bundle's prefix of that length reproduces exactly the
                // creature `result.score` was measured on.
                let accepted_patches: Vec<Patch> = winner.patches().cloned().collect();
                match enhancements.accept(&accepted_patches, result.score) {
                    Ok(filed) if filed > 0 => log::detail(&format!(
                        "enhancements: filed {filed} patch(es) ({} total)",
                        enhancements.filed()
                    )),
                    Ok(_) => {}
                    // Loud here, and fatal at the end: a bundle missing an
                    // accepted patch would claim scores its prefixes do not
                    // reproduce, so no bundle is written at all.
                    Err(e) => log::warn(&format!("enhancement not filed: {e}")),
                }
                record.winner = Some(id.clone());
                record.improvement = Some(*improvement);
                record.accepted = true;
                record.new_incumbent_checksum = Some(new_incumbent.checksum.clone());
                let new_baseline = AuthoritativeBaseline {
                    incumbent_checksum: new_incumbent.checksum.clone(),
                    score: result.score,
                    error: result.error,
                    complexity_penalty: result.complexity_penalty,
                    record_count: result.record_count,
                    scorer_identity: scorer.identity(),
                    cost_name: result.cost_name.clone(),
                    scorer_backend: result.gpu_backend.clone(),
                    corpus_identity: corpus.identity.clone(),
                    corpus_record_count: corpus.record_count,
                    local_mse: None,
                    parity: "inherited: scored in the same authoritative call as its parent".into(),
                    scorer_ms: full.scorer_ms,
                    created_at_unix: now_unix(),
                };
                file_learnings(
                    learnings_store.as_ref(),
                    &mut known,
                    &record,
                    &state.incumbent,
                    &corpus,
                );
                shrinkage_outcome.observe(&record);
                append_journal_line(&journal_path, &JournalLine::Experiment(Box::new(record)))?;
                append_journal_line(&journal_path, &JournalLine::Baseline(new_baseline.clone()))?;
                // Promote atomically: write winner file, then best.json.
                std::fs::create_dir_all(&winners_dir).map_err(|e| e.to_string())?;
                // Tag every neuron this winner appended with its provenance.
                let target_uuid = {
                    let n = state.incumbent.creature.neurons.len();
                    state.incumbent.creature.neurons
                        [n - state.incumbent.creature.output + winner.patch.output]
                        .uuid
                        .clone()
                };
                for (p, uuids) in winner.patches().zip(&winner.added_uuids) {
                    let describe = match &p.root {
                        crate::patch::Node::Split {
                            condition,
                            left,
                            right,
                        } if condition.is_axis_aligned() => format!(
                            "input-{} > {} ? {} : {}",
                            condition.terms[0].feature,
                            condition.threshold,
                            match &**right {
                                crate::patch::Node::Leaf { correction, slopes }
                                    if slopes.is_empty() =>
                                    correction.to_string(),
                                crate::patch::Node::Leaf { .. } => "linear leaf".into(),
                                _ => "subtree".into(),
                            },
                            match &**left {
                                crate::patch::Node::Leaf { correction, slopes }
                                    if slopes.is_empty() =>
                                    correction.to_string(),
                                crate::patch::Node::Leaf { .. } => "linear leaf".into(),
                                _ => "subtree".into(),
                            },
                        ),
                        _ => describe_tree(&p.root),
                    };
                    // Issue #177: each condition neuron the patch added says
                    // which factor it was made under — the patch's own, so a
                    // replayed condition keeps its origin.
                    let condition_neurons: std::collections::HashSet<&str> = winner
                        .creature
                        .neurons
                        .iter()
                        .filter(|n| n.squash.as_deref() == Some("IF"))
                        .map(|n| n.uuid.as_str())
                        .collect();
                    for uuid in uuids {
                        if let Some(q) = &p.provenance.quantise
                            && condition_neurons.contains(uuid.as_str())
                        {
                            state.meta.tag_neuron(
                                uuid,
                                vec![Tag::new(
                                    crate::quantise::QUANTISE_TAG,
                                    q.neuron_tag(&p.id()),
                                )],
                            );
                        }
                        if let Some(value) = crate::shrinkage::neuron_tag(p) {
                            state.meta.tag_neuron(
                                uuid,
                                vec![Tag::new(crate::shrinkage::LEAF_SHRINKAGE_TAG, value)],
                            );
                        }
                        state.meta.tag_neuron(
                            uuid,
                            vec![
                                Tag::new(
                                    "forests",
                                    format!(
                                        "neat_ai_forests v{} iteration {iterations} patch {} ({}, {}) → {target_uuid}: {describe}; Δscore {improvement:+.3e} verified by NEAT-AI-scorer",
                                        env!("CARGO_PKG_VERSION"),
                                        p.id(),
                                        p.provenance.strategy,
                                        p.provenance.backend
                                    ),
                                ),
                                Tag::new("forests-patch", p.id()),
                            ],
                        );
                    }
                }
                if crate::refit::is_refit(winner) {
                    state
                        .meta
                        .upsert(crate::refit::REFIT_CORPUS_TAG, corpus.identity.clone());
                }
                state.last_strategy = winner.strategy();
                state.last_target = target_uuid;
                // Near-winners: fully scored, positive Δ, not the winner → carry forward.
                state.runner_ups = candidates
                    .iter()
                    .filter(|c| &c.id != id && c.combo.is_empty())
                    .filter(|c| !crate::refit::is_refit(c) && !crate::readout::is_readout(c))
                    .filter(|c| {
                        full.scores
                            .get(&c.id)
                            .is_some_and(|r| r.score - full.baseline_score > 0.0)
                    })
                    .take(cfg.combo_candidates)
                    .map(|c| c.patch.clone())
                    .collect();
                state.incumbent = new_incumbent;
                state.baseline = new_baseline;
                let winner_path = winners_dir.join(format!("winner-{acceptances:04}.json"));
                write_best(
                    &winner_path,
                    &state,
                    opening_score,
                    acceptances,
                    iterations,
                    &arms_tag,
                    &quantise_tag,
                )?;
                write_best(
                    &best_path,
                    &state,
                    opening_score,
                    acceptances,
                    iterations,
                    &arms_tag,
                    &quantise_tag,
                )?;
                // Incumbent changed: residual caches keyed by checksum are now stale by construction.
                state.residuals = ensure_residual_cache(
                    &state.incumbent,
                    &cfg.training_data,
                    &cache_dir,
                    &corpus,
                    cfg.chunk_records,
                    cfg.analysis_threads,
                )
                .map_err(|e| e.to_string())?;
            }
            _ => {
                state.runner_ups = outcome
                    .full
                    .as_ref()
                    .filter(|_| outcome.veto.is_none())
                    .map(|f| {
                        candidates
                            .iter()
                            .filter(|c| c.combo.is_empty())
                            .filter(|c| {
                                !crate::refit::is_refit(c) && !crate::readout::is_readout(c)
                            })
                            .filter(|c| {
                                f.scores
                                    .get(&c.id)
                                    .is_some_and(|r| r.score - f.baseline_score > 0.0)
                            })
                            .take(cfg.combo_candidates)
                            .map(|c| c.patch.clone())
                            .collect()
                    })
                    .unwrap_or_default();
                let best_delta = outcome.full.as_ref().and_then(|f| {
                    f.scores
                        .iter()
                        .filter(|(k, _)| k.as_str() != "baseline")
                        .map(|(_, v)| v.score - f.baseline_score)
                        .fold(None, |m: Option<f64>, d| Some(m.map_or(d, |m| m.max(d))))
                });
                log::detail(&format!(
                    "iteration {iterations}: no winner (best full Δ {}, screen FP {} FN {})",
                    best_delta.map_or("n/a".to_string(), |d| format!("{d:+.3e}")),
                    outcome.false_positives,
                    outcome.false_negatives
                ));
                file_learnings(
                    learnings_store.as_ref(),
                    &mut known,
                    &record,
                    &state.incumbent,
                    &corpus,
                );
                shrinkage_outcome.observe(&record);
                append_journal_line(&journal_path, &JournalLine::Experiment(Box::new(record)))?;
            }
        }
    }
    let wall_ms = started.elapsed().as_millis() as u64;
    append_journal_line(
        &journal_path,
        &JournalLine::Summary(SummaryRecord {
            timestamp_unix: now_unix(),
            stop_reason: stop_reason.label().into(),
            iterations,
            acceptances,
            opening_score,
            final_score: state.baseline.score,
            wall_ms,
            final_checksum: state.incumbent.checksum.clone(),
            leaf_shrinkage: Some(shrinkage_outcome),
        }),
    )?;
    // After the journal, so a filing failure cannot cost the run its record of
    // what happened — and before the result, so it cannot be reported as a
    // success the caller then rebases nothing from.
    let enhancements_path = if enhancements.write_bundle(&bundle_path)? {
        log::ok(&format!(
            "enhancements: {} patch(es) filed to {}; rebase them onto a freshly fetched champion",
            enhancements.filed(),
            bundle_path.display()
        ));
        Some(bundle_path)
    } else {
        if enhancements.is_on() {
            log::info("enhancements: nothing was accepted, so no bundle and nothing to rebase");
        }
        None
    };
    Ok(RunResult {
        best_path,
        journal_path,
        opening_score,
        best_score: state.baseline.score,
        iterations,
        acceptances,
        stop_reason,
        seed,
        wall_ms,
        final_checksum: state.incumbent.checksum.clone(),
        scorer_failures,
        enhancements_path,
    })
}

/// Print the end-of-run summary to stderr.
pub fn print_run_summary(r: &RunResult) {
    log::info(&format!(
        "done: {} iteration(s), {} accepted, {} scorer failure(s), stopped on {} after {:.1} s",
        r.iterations,
        r.acceptances,
        r.scorer_failures,
        r.stop_reason.label(),
        r.wall_ms as f64 / 1000.0
    ));
    log::info(&format!(
        "score {:.9} → {:.9} (Δ {:+.3e}); seed {}",
        r.opening_score,
        r.best_score,
        r.best_score - r.opening_score,
        r.seed
    ));
    log::info(&format!(
        "best: {}  journal: {}",
        r.best_path.display(),
        r.journal_path.display()
    ));
    if let Some(bundle) = &r.enhancements_path {
        log::info(&format!("enhancements: {}", bundle.display()));
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::baseline::fake::{CohortScorer, LocalMseScorer, Verification};
    use crate::config::RankingMode;
    use crate::corpus::write_bin_file;
    use crate::graft::fixtures::identity_creature_json;
    use crate::journal::read_journal;
    use std::time::Duration;

    /// target = x0 + 0.3·[x1 > 0] + 0.2·[x2 > 0.5]; identity incumbent leaves two
    /// stump-shaped residual regions for sequential boosting to find.
    pub(crate) fn fixture() -> (tempfile::TempDir, ForestsConfig) {
        let tmp = tempfile::tempdir().unwrap();
        let train = tmp.path().join("train");
        std::fs::create_dir_all(&train).unwrap();
        let mut recs = Vec::new();
        for i in 0..600u32 {
            let x0 = (i % 17) as f32 / 17.0;
            let x1 = if (i * 7) % 5 < 2 { 1.0 } else { -1.0 };
            let x2 = ((i * 13) % 11) as f32 / 11.0;
            recs.push((
                vec![x0, x1, x2],
                vec![x0 + if x1 > 0.0 { 0.3 } else { 0.0 } + if x2 > 0.5 { 0.2 } else { 0.0 }],
            ));
        }
        write_bin_file(&train.join("0.bin"), &recs[..300]).unwrap();
        write_bin_file(&train.join("1.bin"), &recs[300..]).unwrap();
        let creature = tmp.path().join("creature.json");
        std::fs::write(&creature, identity_creature_json(3, 1)).unwrap();
        let cfg = ForestsConfig {
            creature,
            training_data: train,
            output_dir: tmp.path().join("out"),
            seed: Some(5),
            max_iterations: Some(4),
            timeout: Duration::from_secs(600),
            search_records: 0,
            min_leaf_records: 10.0,
            bins: 32,
            screen_sample_rate: Some(0.5),
            promote_count: 4,
            candidates: 24,
            random_candidates: 2,
            ..Default::default()
        };
        (tmp, cfg)
    }

    #[test]
    fn exact_loop_ranks_every_valid_candidate_but_files_only_verified_verdicts() {
        let (tmp, mut cfg) = fixture();
        cfg.ranking_mode = RankingMode::Exact;
        cfg.max_iterations = Some(2);
        cfg.learnings_dir = Some(tmp.path().join("learnings"));
        cfg.learnings_host = Some("exact-test".into());
        cfg.learnings_replay = 0;
        let scorer = CohortScorer::default();
        let result = run_forests(&cfg, &scorer, &CancelToken::new()).unwrap();
        assert!(result.acceptances > 0);
        assert_eq!(scorer.probes.get(), 1);
        let experiments = experiments_of(&result);
        assert_eq!(scorer.cohorts.get(), experiments.len());
        let mut ranked_only_positive = false;
        for e in &experiments {
            let ranking = e.ranking.as_ref().unwrap();
            assert_eq!(e.ranking_mode.as_deref(), Some("exact"));
            assert_eq!(ranking.scored, e.candidates.len() as u64);
            assert_eq!(ranking.cohort_size, e.candidates.len() as u64 + 1);
            assert!(
                e.candidates
                    .iter()
                    .all(|c| c.exact_score.is_some() && c.exact_rank.is_some())
            );
            assert_eq!(
                e.candidates
                    .iter()
                    .filter(|c| c.full_score.is_some())
                    .count(),
                1
            );
            assert!(e.screen.as_ref().unwrap().diagnostic_only);
            let winner = e
                .candidates
                .iter()
                .find(|c| Some(&c.id) == e.winner.as_ref())
                .unwrap();
            assert_eq!(winner.exact_rank, Some(1));
            assert_eq!(winner.full_delta, e.improvement);
            ranked_only_positive |= e.candidates.iter().any(|c| {
                c.combo.is_empty()
                    && c.exact_delta.is_some_and(|d| d > 0.0)
                    && c.full_score.is_none()
            });
            assert!(
                e.candidates
                    .iter()
                    .flat_map(|c| std::iter::once(&c.patch).chain(&c.combo))
                    .all(|p| !p.provenance.strategy.starts_with("carry-forward:"))
            );
        }
        assert!(
            ranked_only_positive,
            "fixture must offer positive ranking-only near-winners"
        );
        let corpus = corpus_info(&cfg.training_data, &TrainingDataConfig::new(3, 1)).unwrap();
        let store = crate::learnings::LearningsStore::new(
            cfg.learnings_dir.unwrap(),
            crate::learnings::CorpusId::new(corpus.identity),
            crate::learnings::HostName::new("exact-test"),
        );
        let filed = store.load().unwrap();
        assert!(!filed.is_empty());
        for learning in filed {
            let experiment = experiments
                .iter()
                .find(|e| e.incumbent_checksum == learning.incumbent)
                .unwrap();
            let verified = experiment
                .candidates
                .iter()
                .find(|c| c.id == learning.id)
                .unwrap();
            assert_eq!(verified.full_delta, Some(learning.delta));
            assert_eq!(experiment.winner.as_deref(), Some(learning.id.as_str()));
        }
    }

    #[test]
    fn exact_loop_never_replaces_best_or_files_rankings_when_verification_fails() {
        for verification in [
            Verification::Failed,
            Verification::Drift,
            Verification::Regression,
        ] {
            let (tmp, mut cfg) = fixture();
            cfg.ranking_mode = RankingMode::Exact;
            cfg.max_iterations = Some(2);
            cfg.max_consecutive_scorer_failures = 1;
            cfg.learnings_dir = Some(tmp.path().join("learnings"));
            cfg.learnings_host = Some("exact-test".into());
            let original = std::fs::read(&cfg.creature).unwrap();
            let scorer = CohortScorer {
                verification,
                ..Default::default()
            };
            let result = run_forests(&cfg, &scorer, &CancelToken::new()).unwrap();
            assert_eq!(result.acceptances, 0);
            assert_eq!(std::fs::read(&result.best_path).unwrap(), original);
            if matches!(verification, Verification::Regression) {
                let corpus =
                    corpus_info(&cfg.training_data, &TrainingDataConfig::new(3, 1)).unwrap();
                let store = crate::learnings::LearningsStore::new(
                    cfg.learnings_dir.clone().unwrap(),
                    crate::learnings::CorpusId::new(corpus.identity),
                    crate::learnings::HostName::new("exact-test"),
                );
                let filed = store.load().unwrap();
                assert_eq!(filed.len(), result.iterations as usize);
                assert!(
                    filed
                        .iter()
                        .all(|l| l.outcome == crate::learnings::Outcome::Rejected && l.delta < 0.0)
                );
            } else {
                assert!(!cfg.learnings_dir.as_ref().unwrap().exists());
            }
            let experiments = experiments_of(&result);
            assert!(experiments[0].ranking.is_some());
            assert!(experiments.iter().all(|e| !e.accepted));
            assert!(
                experiments
                    .iter()
                    .flat_map(|e| &e.candidates)
                    .all(|c| !c.strategy.starts_with("carry-forward:"))
            );
            match verification {
                Verification::Failed => {
                    assert_eq!(result.stop_reason, StopReason::ScorerFailures);
                    assert_eq!(result.scorer_failures, 1);
                    assert!(
                        experiments[0]
                            .scorer_error
                            .as_ref()
                            .unwrap()
                            .contains("verification fixture failure")
                    );
                    assert!(experiments[0].verification_ms.is_some());
                    assert!(experiments[0].full.is_none());
                }
                Verification::Drift => assert!(
                    experiments[0]
                        .scorer_error
                        .as_ref()
                        .unwrap()
                        .contains("disagrees")
                ),
                Verification::Regression => assert!(
                    experiments[0]
                        .candidates
                        .iter()
                        .any(|c| c.full_delta.is_some_and(|d| d < 0.0))
                ),
                _ => unreachable!(),
            }
        }
    }

    #[test]
    fn exact_request_with_an_older_scorer_runs_the_legacy_loop() {
        let (_tmp, mut cfg) = fixture();
        cfg.ranking_mode = RankingMode::Exact;
        cfg.max_iterations = Some(2);
        let scorer = CohortScorer {
            supported: false,
            ..Default::default()
        };
        let result = run_forests(&cfg, &scorer, &CancelToken::new()).unwrap();
        assert!(result.acceptances > 0);
        assert_eq!(scorer.probes.get(), 1);
        assert_eq!(scorer.cohorts.get(), 0);
        let experiments = experiments_of(&result);
        assert!(
            experiments
                .iter()
                .all(|e| e.ranking_mode.as_deref() == Some("legacy") && e.ranking.is_none())
        );
        assert!(
            experiments
                .iter()
                .any(|e| e.screen.as_ref().is_some_and(|s| !s.diagnostic_only))
        );
    }

    /// Issue #56 — end to end under `--graft-constants per-patch`: the accepted
    /// creature's bias-1 constants are all named for the patch that made them,
    /// and every constant is read only by `IF` nodes of that same patch. That
    /// is the blast-radius property on a creature the loop actually produced,
    /// not a hand-built fixture.
    #[test]
    fn per_patch_constants_survive_the_loop_and_stay_within_their_patch() {
        let (_tmp, mut cfg) = fixture();
        cfg.graft_constants = crate::config::GraftConstants::PerPatch;
        let scorer = LocalMseScorer::new();
        let r = run_forests(&cfg, &scorer, &CancelToken::new()).unwrap();
        assert!(r.acceptances >= 2, "acceptances {}", r.acceptances);
        let best = std::fs::read_to_string(&r.best_path).unwrap();
        let c = neat_core::parse_creature_json(&best).unwrap();
        let ones: Vec<&str> = c
            .neurons
            .iter()
            .filter(|n| n.neuron_type == "constant" && n.bias == 1.0)
            .map(|n| n.uuid.as_str())
            .collect();
        assert!(ones.len() >= 6, "expected constants per patch: {ones:?}");
        // `forest-<patch id>-one-<letter>` — the id is what bounds the radius.
        let patch_of = |uuid: &str, sep: &str| -> Option<String> {
            uuid.strip_prefix("forest-")
                .and_then(|rest| rest.split_once(sep))
                .map(|(id, _)| id.to_string())
        };
        for one in &ones {
            let owner = patch_of(one, "-one-")
                .unwrap_or_else(|| panic!("constant {one} is not named for a patch"));
            for s in c.synapses.iter().filter(|s| s.from_uuid == **one) {
                let reader = patch_of(&s.to_uuid, "-if").unwrap_or_else(|| {
                    panic!("{one} feeds {}, which is not a grafted IF node", s.to_uuid)
                });
                assert_eq!(
                    reader, owner,
                    "{one} is read by a node of another patch ({})",
                    s.to_uuid
                );
            }
        }
    }

    /// Issue #60 — end to end: one run files what the full scorer decided, and
    /// a second run on a *different* creature replays it. That second half is
    /// the whole point: by the time the fleet gets back to a win, the fittest
    /// creature has usually moved on, and the patch is portable precisely
    /// because it names feature indices rather than neuron uuids.
    #[test]
    fn the_fleet_cache_records_verdicts_and_replays_them_onto_another_creature() {
        let (tmp, mut cfg) = fixture();
        let shared = tmp.path().join("shared/learnings");
        cfg.learnings_dir = Some(shared.clone());
        cfg.learnings_host = Some("host-a".into());
        let scorer = LocalMseScorer::new();
        let first = run_forests(&cfg, &scorer, &CancelToken::new()).unwrap();
        assert!(first.acceptances >= 1);

        let store = crate::learnings::LearningsStore::new(
            &shared,
            crate::learnings::CorpusId::new(String::new()),
            crate::learnings::HostName::new("host-a"),
        );
        let corpus_dirs: Vec<std::path::PathBuf> = std::fs::read_dir(&shared)
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.path())
            .collect();
        assert_eq!(
            corpus_dirs.len(),
            1,
            "one directory per corpus: {corpus_dirs:?}"
        );
        let _ = store;
        let files: Vec<String> = std::fs::read_dir(&corpus_dirs[0])
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.file_name().to_string_lossy().to_string())
            .collect();
        assert_eq!(files, vec!["host-a.jsonl"], "one file per host");

        let filed: Vec<crate::learnings::Learning> =
            std::fs::read_to_string(corpus_dirs[0].join("host-a.jsonl"))
                .unwrap()
                .lines()
                .map(|l| serde_json::from_str(l).unwrap())
                .collect();
        assert!(
            filed
                .iter()
                .any(|l| l.outcome == crate::learnings::Outcome::Accepted),
            "the winner is filed"
        );
        assert!(
            filed
                .iter()
                .any(|l| l.outcome == crate::learnings::Outcome::Rejected),
            "so is what the full scorer turned down"
        );
        assert!(
            filed.iter().all(|l| l.host == "host-a" && l.inputs == 3),
            "every line says who filed it and how wide the creature was"
        );

        // A second host on a *sibling* creature — same widths, same corpus, no
        // ancestry, so it carries none of the first run's patches. That is the
        // case the cache exists for: the win would otherwise be lost with the
        // creature it was found on. Its own search is switched off, so anything
        // it grafts can only have come from the cache.
        let sibling = tmp.path().join("sibling.json");
        let mut c = neat_core::parse_creature_json(&identity_creature_json(3, 1)).unwrap();
        c.neurons.last_mut().unwrap().bias = 1e-4;
        std::fs::write(&sibling, neat_core::creature_to_json_pretty(&c).unwrap()).unwrap();
        let mut second = cfg.clone();
        second.output_dir = tmp.path().join("out2");
        second.learnings_host = Some("host-b".into());
        second.creature = sibling;
        second.max_iterations = Some(1);
        second.top_k = 0;
        second.random_candidates = 0;
        second.combo_candidates = 0;
        let r2 = run_forests(&second, &scorer, &CancelToken::new()).unwrap();
        let journal = read_journal(&r2.journal_path).unwrap();
        let replayed: Vec<&crate::journal::CandidateRecord> = journal
            .iter()
            .filter_map(|l| match l {
                JournalLine::Experiment(e) => Some(&e.candidates),
                _ => None,
            })
            .flatten()
            .filter(|c| c.patch.provenance.strategy == "replay")
            .collect();
        assert!(
            !replayed.is_empty(),
            "nothing was replayed onto the sibling creature"
        );
        assert!(
            replayed.iter().any(|c| filed
                .iter()
                .any(|l| l.id == c.id && l.outcome == crate::learnings::Outcome::Accepted)),
            "the win the other host found is among them"
        );
        assert!(
            replayed
                .iter()
                .all(|c| c.patch.provenance.backend == "learnings"),
            "a replayed candidate says where it came from"
        );
        // The mistakes the first host paid for are not made again: nothing the
        // full scorer turned down there is scored here.
        let turned_down: std::collections::HashSet<&str> = filed
            .iter()
            .filter(|l| l.outcome == crate::learnings::Outcome::Rejected)
            .map(|l| l.id.as_str())
            .collect();
        assert!(!turned_down.is_empty(), "the fixture must reject something");
        let scored_again: Vec<&str> = journal
            .iter()
            .filter_map(|l| match l {
                JournalLine::Experiment(e) => Some(&e.candidates),
                _ => None,
            })
            .flatten()
            .filter(|c| c.full_score.is_some())
            .map(|c| c.id.as_str())
            .filter(|id| turned_down.contains(id))
            .collect();
        assert!(
            scored_again.is_empty(),
            "spent a scorer call on what the fleet already turned down: {scored_again:?}"
        );

        // And the second host wrote its own file rather than touching the first's.
        let files: Vec<String> = std::fs::read_dir(&corpus_dirs[0])
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.file_name().to_string_lossy().to_string())
            .collect();
        assert!(files.contains(&"host-b.jsonl".to_string()), "{files:?}");
    }

    /// The cache is opt-in, and switched off it must leave the optimiser
    /// exactly as it was: nothing written anywhere, and — with the cache
    /// writing but neither replaying nor avoiding — the same candidates in the
    /// same order. Recording a verdict must never perturb the search that
    /// produced it; only *acting* on one may.
    #[test]
    fn with_no_learnings_directory_nothing_changes_and_nothing_is_written() {
        let ids = |journal: &std::path::Path| -> Vec<String> {
            read_journal(journal)
                .unwrap()
                .iter()
                .filter_map(|l| match l {
                    JournalLine::Experiment(e) => Some(e.candidates.clone()),
                    _ => None,
                })
                .flatten()
                .map(|c| c.id)
                .collect()
        };
        let (tmp, cfg) = fixture();
        let scorer = LocalMseScorer::new();
        let off = run_forests(&cfg, &scorer, &CancelToken::new()).unwrap();

        let mut writing = cfg.clone();
        writing.output_dir = tmp.path().join("out-writing");
        writing.learnings_dir = Some(tmp.path().join("shared/learnings"));
        writing.learnings_host = Some("host-a".into());
        writing.learnings_replay = 0;
        // Nothing is old enough to avoid or to retry, so the cache is
        // write-only for the length of this run.
        writing.learnings_retry_after_secs = 0;
        let on = run_forests(&writing, &scorer, &CancelToken::new()).unwrap();

        assert_eq!(
            ids(&off.journal_path),
            ids(&on.journal_path),
            "writing verdicts changed which candidates were tried"
        );
        assert_eq!(off.best_score, on.best_score);
        assert!(
            !tmp.path().join("shared").exists() || tmp.path().join("shared/learnings").exists(),
            "the writing run owns that directory"
        );
        // The run with the option off touched nothing outside its output dir.
        let stray: Vec<std::path::PathBuf> = std::fs::read_dir(cfg.output_dir.parent().unwrap())
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.file_name().is_some_and(|n| n == "learnings"))
            .collect();
        assert!(stray.is_empty(), "{stray:?}");
    }

    /// The ids of every patch the run authoritatively accepted, in acceptance
    /// order, read back out of the journal — the independent account of what
    /// the bundle is supposed to contain.
    fn accepted_patch_ids(journal: &std::path::Path) -> Vec<String> {
        let mut ids: Vec<String> = Vec::new();
        for line in read_journal(journal).unwrap() {
            let JournalLine::Experiment(e) = line else {
                continue;
            };
            let Some(winner) = e.winner.as_deref() else {
                continue;
            };
            let Some(c) = e.candidates.iter().find(|c| c.id == winner) else {
                continue;
            };
            for p in std::iter::once(&c.patch).chain(c.combo.iter()) {
                // A combo that grew from an already-filed single files only
                // its new members, so first acceptance wins.
                if !ids.contains(&p.id()) {
                    ids.push(p.id());
                }
            }
        }
        ids
    }

    /// stSoftwareAU/NEAT-AI-Rebase#65 — the call site: every patch the full
    /// scorer accepted is filed, in acceptance order, stamped with the facts of
    /// the creature the run opened on, and the bundle grafts onto a champion
    /// this run never produced. That last half is the whole point: by the time
    /// a 45-minute run ends the fleet's champion has moved on, and publishing
    /// this run's own descendant would throw away everybody else's work.
    #[test]
    fn accepted_patches_are_filed_and_the_bundle_rebases_onto_a_champion_the_run_never_saw() {
        let (tmp, mut cfg) = fixture();
        cfg.enhancements = true;
        // Boosting verifies prefixes of a bundle in one scorer call, so a
        // winner here can be a combo — the case `accept_combo` exists for.
        cfg.boost_rounds = 3;
        let scorer = LocalMseScorer::new();
        let r = run_forests(&cfg, &scorer, &CancelToken::new()).unwrap();
        assert!(r.acceptances >= 1, "the fixture must accept something");

        let bundle_path = r
            .enhancements_path
            .clone()
            .expect("a run that accepted a patch files a bundle");
        assert_eq!(bundle_path, cfg.output_dir.join("enhancements.json"));
        let bundle = neat_ai_rebase::enhancement::EnhancementBundle::parse_json(
            &std::fs::read_to_string(&bundle_path).unwrap(),
        )
        .unwrap();

        let expected = accepted_patch_ids(&r.journal_path);
        assert!(!expected.is_empty());
        let filed: Vec<String> = bundle
            .enhancements
            .iter()
            .map(|e| e.meta.id.clone())
            .collect();
        assert_eq!(filed, expected, "acceptance order, and nothing else");

        // Every enhancement names the creature the run opened on — not the
        // descendant it reached — and the corpus both scores were measured on.
        let opening =
            neat_core::parse_creature_json(&std::fs::read_to_string(&cfg.creature).unwrap())
                .unwrap();
        let opening_checksum = neat_ai_rebase::creature::creature_checksum(&opening).unwrap();
        let identity = corpus_info(
            &cfg.training_data,
            &TrainingDataConfig::new(opening.input, opening.output),
        )
        .unwrap()
        .identity;
        for e in &bundle.enhancements {
            assert_eq!(e.meta.base_checksum, opening_checksum);
            assert!((e.meta.base_score - r.opening_score).abs() < 1e-12);
            assert_eq!(e.meta.corpus_identity, identity);
            assert_eq!(e.meta.input_count, opening.input);
            assert!(e.meta.producer.starts_with("neat-ai-forests/"));
            assert!(e.id_is_consistent(), "a filed id must match its payload");
        }

        // A champion the fleet reached independently: same widths, no ancestry
        // with this run's descendant, so it carries none of these patches.
        let mut champion = opening.clone();
        champion.neurons.last_mut().unwrap().bias = 1e-4;
        let outcome = neat_ai_rebase::engine::rebase(&neat_ai_rebase::engine::RebaseRequest {
            champion: &champion,
            enhancements: &bundle.enhancements,
            corpus_identity: &identity,
            max_candidates: 0,
        })
        .unwrap();
        for report in &outcome.reports {
            assert_eq!(
                report.outcome,
                neat_ai_rebase::engine::EnhancementOutcome::Applied,
                "{report:?}"
            );
        }
        let full = outcome
            .cohort
            .iter()
            .find(|c| c.label == "bundle")
            .expect("every patch applied, so the full bundle is a candidate");
        assert_eq!(full.applied_ids.len(), bundle.enhancements.len());
        let _ = tmp;
    }

    /// The switch is the contract: with it off the optimiser must be exactly
    /// what it was — same candidates, same score — and nothing is written.
    /// Recording what was accepted must never perturb what gets accepted.
    #[test]
    fn with_enhancements_off_nothing_is_written_and_the_run_is_unchanged() {
        let ids = |journal: &std::path::Path| -> Vec<String> {
            read_journal(journal)
                .unwrap()
                .iter()
                .filter_map(|l| match l {
                    JournalLine::Experiment(e) => Some(e.candidates.clone()),
                    _ => None,
                })
                .flatten()
                .map(|c| c.id)
                .collect()
        };
        let (tmp, cfg) = fixture();
        let scorer = LocalMseScorer::new();
        let off = run_forests(&cfg, &scorer, &CancelToken::new()).unwrap();
        assert!(off.enhancements_path.is_none());
        assert!(
            !cfg.output_dir.join("enhancements.json").exists(),
            "the switch is off: no bundle"
        );

        let mut on = cfg.clone();
        on.output_dir = tmp.path().join("out-filing");
        on.enhancements = true;
        let on = run_forests(&on, &scorer, &CancelToken::new()).unwrap();
        assert!(on.enhancements_path.is_some());
        assert_eq!(
            ids(&off.journal_path),
            ids(&on.journal_path),
            "filing changed which candidates were tried"
        );
        assert_eq!(off.best_score, on.best_score);
        assert_eq!(off.acceptances, on.acceptances);
        assert_eq!(off.final_checksum, on.final_checksum);
    }

    #[test]
    fn loop_accepts_sequentially_and_keeps_source_untouched() {
        let (tmp, cfg) = fixture();
        let original = std::fs::read_to_string(&cfg.creature).unwrap();
        let scorer = LocalMseScorer::new();
        let r = run_forests(&cfg, &scorer, &CancelToken::new()).unwrap();
        assert_eq!(std::fs::read_to_string(&cfg.creature).unwrap(), original);
        assert_eq!(r.iterations, 4);
        assert!(r.acceptances >= 2, "acceptances {}", r.acceptances);
        assert!(r.best_score > r.opening_score);
        assert_eq!(r.stop_reason, StopReason::MaxIterations);
        // best.json is the final incumbent, loadable, and carries tags.
        let best = std::fs::read_to_string(&r.best_path).unwrap();
        let c = neat_core::parse_creature_json(&best).unwrap();
        assert!(c.neurons.iter().any(|n| n.squash.as_deref() == Some("IF")));
        assert!(best.contains("\"forests\""));
        let meta = crate::meta::CreatureMeta::from_json(&best);
        // #98: the subject is one score and one signed scientific delta; the
        // run detail moved to `forests-detail` for the commit body.
        assert!(meta.tags.iter().any(|t| t.name == "forests"
            && t.value.starts_with("🌳 Forests · score: ")
            && t.value.contains(" (+")));
        assert!(
            meta.tags
                .iter()
                .any(|t| t.name == "forests-detail" && t.value.contains(" accepts / "))
        );
        assert!(
            meta.tagged_neurons() >= 2,
            "grafted neurons must carry provenance tags"
        );
        assert!(
            meta.neuron_tags
                .values()
                .flatten()
                .any(|t| t.name == "forests" && t.value.contains("verified by NEAT-AI-scorer"))
        );
        assert!(tmp.path().join("out/winners/winner-0001.json").exists());
        // Journal: header, baseline, experiments, baselines after accepts, summary.
        let lines = read_journal(&r.journal_path).unwrap();
        assert!(matches!(lines[0], JournalLine::RunHeader { .. }));
        assert!(matches!(lines[1], JournalLine::Baseline(_)));
        assert!(matches!(lines.last().unwrap(), JournalLine::Summary(_)));
        let exps: Vec<&ExperimentRecord> = lines
            .iter()
            .filter_map(|l| {
                if let JournalLine::Experiment(e) = l {
                    Some(&**e)
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(exps.len(), 4);
        // An accepted winner becomes the parent of the next search.
        let first_accept = exps.iter().position(|e| e.accepted).unwrap();
        let next = exps.get(first_accept + 1).unwrap();
        assert_eq!(
            Some(&next.incumbent_checksum),
            exps[first_accept].new_incumbent_checksum.as_ref()
        );
        assert!(next.baseline_score > exps[first_accept].baseline_score);
        // Screen and full results are recorded separately.
        let a = exps[first_accept];
        assert!(a.screen.is_some() && a.full.is_some());
        let w = a
            .candidates
            .iter()
            .find(|c| Some(&c.id) == a.winner.as_ref())
            .unwrap();
        assert!(w.screen_score.is_some() && w.full_score.is_some());
        assert!(w.full_delta.unwrap() > cfg.min_improvement);
        // Full-corpus verification: the fake scorer recorded a "full" call containing the winner.
        assert!(
            scorer
                .calls
                .borrow()
                .iter()
                .any(|(m, stems)| m == "full" && stems.contains(&w.id))
        );
        // Report consumes the journal.
        let rep = crate::report::report_from_journal(&r.journal_path).unwrap();
        assert_eq!(rep.acceptances, r.acceptances);
        assert!(rep.improvement_per_wall_hour.is_some());
    }

    /// The fleet refuses a check-in that lost the source champion's provenance
    /// (GRQ #4216). Its three rules, asserted on the creature a whole run
    /// publishes rather than on `serialize_with` alone:
    ///
    /// 1. every creature-level tag **name** on the source is still there
    ///    (values move — `score` and `error` are re-stamped every run);
    /// 2. every source neuron that carried tags still carries them, and the
    ///    neurons the graft appended carry their own on top;
    /// 3. the creature-level `uuid` and `memetic` are **gone** — both describe
    ///    a structure that no longer exists once a patch is grafted in.
    #[test]
    fn published_creature_keeps_source_provenance_and_drops_stale_identity() {
        let (_tmp, cfg) = fixture();
        // Re-write the source with the metadata a mature champion carries.
        let mut source: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg.creature).unwrap()).unwrap();
        source["uuid"] = serde_json::json!("6ec3d0b6-0f4c-4a0e-9f4a-2a5f9f7c1b23");
        source["memetic"] = serde_json::json!({"biases": {"1": 0.25}});
        source["tags"] = serde_json::json!([
            {"name": "score", "value": "0.100000"},
            {"name": "error", "value": "0.900000"},
            {"name": "lamarck", "value": "🧬 Lamarck · 3 accepts / 9 iters"},
        ]);
        source["neurons"][0]["tags"] = serde_json::json!([
            {"name": "discovered", "value": "ReLU6"},
            {"name": "intelligentDesign", "value": "STEP -> ELU"},
        ]);
        std::fs::write(
            &cfg.creature,
            serde_json::to_string_pretty(&source).unwrap(),
        )
        .unwrap();

        let r = run_forests(&cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
        assert!(
            r.acceptances >= 1,
            "the run must publish a grafted creature"
        );
        let published = std::fs::read_to_string(&r.best_path).unwrap();
        let value: serde_json::Value = serde_json::from_str(&published).unwrap();
        neat_core::parse_creature_json(&published).unwrap();

        // Rule 1 — no creature-level tag name lost.
        let meta = CreatureMeta::from_json(&published);
        for name in ["score", "error", "lamarck"] {
            assert!(
                meta.tags.iter().any(|t| t.name == name),
                "creature tag `{name}` lost: {:?}",
                meta.tags
            );
        }
        assert_ne!(
            meta.tags
                .iter()
                .find(|t| t.name == "score")
                .map(|t| t.value.as_str()),
            Some("0.100000"),
            "the run must re-stamp its own score"
        );

        // Rule 2 — no per-neuron tag set lost, and the graft adds its own.
        let output_tags = &meta.neuron_tags["output-0"];
        assert_eq!(
            output_tags
                .iter()
                .find(|t| t.name == "intelligentDesign")
                .map(|t| t.value.as_str()),
            Some("STEP -> ELU")
        );
        assert!(output_tags.iter().any(|t| t.name == "discovered"));
        assert!(meta.neuron_tags.iter().any(
            |(uuid, tags)| uuid != "output-0" && tags.iter().any(|t| t.name == "forests-patch")
        ));

        // Rule 3 — the stale identity of a structure that changed is gone.
        assert!(
            value.get("uuid").is_none(),
            "a grafted creature must not carry the source `uuid`"
        );
        assert!(
            value.get("memetic").is_none(),
            "a grafted creature must not carry the source `memetic`: the graft \
             inserts neurons, so id-keyed memetic entries now name other neurons"
        );
    }

    /// The commit subject is one score and one delta, in Rust's scientific
    /// rendering with an explicit sign, and nothing else (#98).
    #[test]
    fn commit_subject_is_one_score_and_one_signed_scientific_delta() {
        assert_eq!(
            forests_tag(0.4069110716468155, 0.407038264798196),
            "🌳 Forests · score: 0.407038 (+1.27e-4)"
        );
        // A run that accepted nothing still reads the same way.
        assert_eq!(
            forests_tag(0.25, 0.25),
            "🌳 Forests · score: 0.250000 (+0.00e0)"
        );
        // A smaller final score is reported, never hidden behind prose.
        assert_eq!(
            forests_tag(0.25, 0.2499),
            "🌳 Forests · score: 0.249900 (-1.00e-4)"
        );
        // No detail leaks back into the subject.
        let subject = forests_tag(0.1, 0.2);
        for noise in ["accepts", "iters", "last:", "🎯", "improved by"] {
            assert!(
                !subject.contains(noise),
                "subject must stay short, found `{noise}` in `{subject}`"
            );
        }
    }

    /// What the subject dropped is not lost: it moves to the body detail (#98).
    #[test]
    fn commit_body_detail_carries_accepts_iterations_strategy_and_target() {
        assert_eq!(
            forests_detail(7, 9, "histogram-tree-depth3/scale", "output-0"),
            "7 accepts / 9 iters · last: histogram-tree-depth3/scale · 🎯 output-0"
        );
        // Nothing accepted yet: no empty fields, no dangling separators.
        assert_eq!(
            forests_detail(0, 3, "", ""),
            "0 accepts / 3 iters · last: none · 🎯 none"
        );
    }

    /// A published creature carries both halves: the short subject on
    /// `forests`, the detail on `forests-detail` (#98).
    #[test]
    fn published_creature_carries_subject_and_detail_tags() {
        let (_tmp, cfg) = fixture();
        let r = run_forests(&cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
        assert!(
            r.acceptances >= 1,
            "the run must publish a grafted creature"
        );
        let meta = CreatureMeta::from_json(&std::fs::read_to_string(&r.best_path).unwrap());
        let tag = |name: &str| {
            meta.tags
                .iter()
                .find(|t| t.name == name)
                .unwrap_or_else(|| panic!("creature tag `{name}` missing: {:?}", meta.tags))
                .value
                .clone()
        };
        assert_eq!(
            tag("forests"),
            forests_tag(r.opening_score, r.best_score),
            "the subject must describe the run that was published"
        );
        // `best.json` is written at each acceptance, so the detail counts the
        // run as at the last one: every acceptance, and the iteration it
        // happened on.
        let detail = tag("forests-detail");
        assert!(
            detail.starts_with(&format!("{} accepts / ", r.acceptances)),
            "detail must count the acceptances that were published: {detail}"
        );
        let iters: u64 = detail
            .split(" / ")
            .nth(1)
            .and_then(|s| s.split(' ').next())
            .unwrap()
            .parse()
            .unwrap();
        assert!(iters >= 1 && iters <= r.iterations, "{detail}");
        // After an acceptance the strategy and the target are both real.
        assert!(!detail.contains("last: none"), "{detail}");
        assert!(detail.ends_with("· 🎯 output-0"), "{detail}");
    }

    #[test]
    fn no_winner_keeps_incumbent_and_scorer_failures_stop_the_run() {
        let (_tmp, mut cfg) = fixture();
        // Impossible threshold: nothing can ever be accepted.
        cfg.min_improvement = 10.0;
        cfg.max_iterations = Some(2);
        let scorer = LocalMseScorer::new();
        let r = run_forests(&cfg, &scorer, &CancelToken::new()).unwrap();
        assert_eq!(r.acceptances, 0);
        assert_eq!(r.best_score, r.opening_score);
        assert_eq!(
            std::fs::read_to_string(&r.best_path).unwrap(),
            std::fs::read_to_string(&cfg.creature).unwrap()
        );
        let lines = read_journal(&r.journal_path).unwrap();
        assert!(
            lines
                .iter()
                .all(|l| !matches!(l, JournalLine::Experiment(e) if e.accepted))
        );

        // A scorer that fails after the baseline stops the run after N failures.
        let mut cfg2 = cfg.clone();
        cfg2.output_dir = cfg.output_dir.join("fail");
        cfg2.max_iterations = None;
        cfg2.min_improvement = 1e-6;
        let flaky = FailAfterBaseline::default();
        let r = run_forests(&cfg2, &flaky, &CancelToken::new()).unwrap();
        assert_eq!(r.stop_reason, StopReason::ScorerFailures);
        assert_eq!(r.scorer_failures, 3);
        assert_eq!(r.acceptances, 0);
    }

    #[test]
    fn cancellation_is_honoured_and_journal_stays_valid() {
        let (_tmp, cfg) = fixture();
        let cancel = CancelToken::new();
        cancel.cancel();
        let r = run_forests(&cfg, &LocalMseScorer::new(), &cancel).unwrap();
        assert_eq!(r.stop_reason, StopReason::Cancelled);
        assert_eq!(r.iterations, 0);
        assert!(matches!(
            read_journal(&r.journal_path).unwrap().last().unwrap(),
            JournalLine::Summary(_)
        ));
    }

    #[test]
    fn boost_rounds_produce_verified_bundles() {
        let (_tmp, mut cfg) = fixture();
        cfg.max_iterations = Some(1);
        cfg.boost_rounds = 3;
        cfg.screen_sample_rate = None;
        let r = run_forests(&cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
        let lines = read_journal(&r.journal_path).unwrap();
        let exp = lines
            .iter()
            .find_map(|l| {
                if let JournalLine::Experiment(e) = l {
                    Some(e)
                } else {
                    None
                }
            })
            .unwrap();
        assert!(
            exp.strategies
                .iter()
                .any(|s| s.starts_with("boost-rounds/")),
            "{:?}",
            exp.strategies
        );
        let bundles: Vec<_> = exp
            .candidates
            .iter()
            .filter(|c| {
                c.combo
                    .iter()
                    .any(|p| p.provenance.strategy == "boost-round")
            })
            .collect();
        assert!(!bundles.is_empty());
        assert!(
            bundles.iter().all(|c| c.full_score.is_some()),
            "bundles must be fully scored"
        );
        // The two planted stumps are found by successive rounds.
        assert!(bundles.iter().any(|c| c.features.len() >= 2));
        assert!(r.acceptances >= 1);
    }

    /// Issue #140 — with `--refine-leaves` on, once the loop has accepted a
    /// tree it reads it back and offers refinements of its leaves, which are
    /// grafted and scored like any other candidate.
    #[test]
    fn the_loop_offers_refinements_of_the_trees_it_accepted() {
        let (_tmp, mut cfg) = fixture();
        cfg.refine_leaves = 4;
        cfg.screen_sample_rate = None;
        let r = run_forests(&cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
        let lines = read_journal(&r.journal_path).unwrap();
        let refinements: Vec<&CandidateRecord> = lines
            .iter()
            .filter_map(|l| match l {
                JournalLine::Experiment(e) => Some(e),
                _ => None,
            })
            .flat_map(|e| e.candidates.iter())
            .filter(|c| c.patch.parent.is_some())
            .collect();
        assert!(r.acceptances >= 1);
        assert!(!refinements.is_empty(), "no refinement was offered");
        assert!(
            refinements
                .iter()
                .all(|c| c.strategy.starts_with("refine-") && c.full_score.is_some()),
            "refinements are scored like everything else"
        );
    }

    /// Issue #140 — `--refine-leaves` is refused with `--enhancements`, and
    /// the shared cache must not bring a refinement in anyway: with an
    /// accepted refinement of a leaf the opening creature carries on file, an
    /// `--enhancements` run never offers it and still writes its bundle.
    #[test]
    fn an_enhancements_run_does_not_replay_a_refinement() {
        use crate::learnings::{CorpusId, HostName, Learning, LearningsStore, Outcome};
        use crate::patch::{Attach, BranchRole, Node, Provenance};
        let (tmp, mut cfg) = fixture();
        let planted = crate::graft::graft_patch(
            &crate::graft::fixtures::identity_creature(3, 1),
            &Patch::new(0, Node::stump(0, 0.5, 0.0, 0.1), Provenance::default()),
        )
        .unwrap()
        .creature;
        std::fs::write(&cfg.creature, serde_json::to_string(&planted).unwrap()).unwrap();
        let view = crate::refine::ForestView::read(&planted, 0).unwrap();
        let leaf = view.leaves[0].attach.clone();
        let refinement = Patch::refinement(
            0,
            Attach {
                uuid: leaf.uuid,
                role: BranchRole::Negative,
            },
            Node::stump(1, 0.0, 0.0, 0.3),
            Provenance {
                strategy: "refine-stump".into(),
                ..Provenance::default()
            },
        );
        let shared = tmp.path().join("shared/learnings");
        cfg.learnings_dir = Some(shared.clone());
        cfg.learnings_host = Some("host-b".into());
        cfg.enhancements = true;
        cfg.max_iterations = Some(2);
        let identity = corpus_info(&cfg.training_data, &TrainingDataConfig::new(3, 1))
            .unwrap()
            .identity;
        let filed = Learning {
            version: crate::learnings::LEARNINGS_FORMAT_VERSION,
            id: refinement.id(),
            patch: refinement.clone(),
            combo: None,
            outcome: Outcome::Accepted,
            delta: 1e-2,
            corpus: identity.clone(),
            inputs: 3,
            outputs: 1,
            incumbent: "another-creature".into(),
            incumbent_score: 0.5,
            host: "host-a".into(),
            at_unix: 1,
            tool_version: "test".into(),
            notes: Vec::new(),
        };
        LearningsStore::new(&shared, CorpusId::new(identity), HostName::new("host-a"))
            .append(&[filed])
            .unwrap();

        let r = run_forests(&cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
        for l in &read_journal(&r.journal_path).unwrap() {
            if let JournalLine::Experiment(e) = l {
                assert!(
                    e.candidates
                        .iter()
                        .all(|c| c.patch.parent.is_none()
                            && c.combo.iter().all(|p| p.parent.is_none())),
                    "a refinement was replayed under --enhancements"
                );
            }
        }
        assert!(r.acceptances >= 1, "the fixture must accept something");
        assert!(r.enhancements_path.is_some(), "and the bundle is written");
    }

    /// Issue #137 — with `--refit-every` on, once the loop has accepted a tree
    /// it offers joint refits of every leaf, scored like everything else and
    /// never carried forward as a patch.
    #[test]
    fn the_loop_offers_refits_of_the_leaves_it_accepted() {
        let (_tmp, mut cfg) = fixture();
        cfg.refit_every = 1;
        cfg.screen_sample_rate = None;
        let r = run_forests(&cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
        let lines = read_journal(&r.journal_path).unwrap();
        let experiments: Vec<&ExperimentRecord> = lines
            .iter()
            .filter_map(|l| match l {
                JournalLine::Experiment(e) => Some(&**e),
                _ => None,
            })
            .collect();
        let refits: Vec<&CandidateRecord> = experiments
            .iter()
            .flat_map(|e| e.candidates.iter())
            .filter(|c| c.strategy == "refit")
            .collect();
        assert!(r.acceptances >= 1);
        assert!(!refits.is_empty(), "no refit was offered");
        assert!(refits.iter().all(|c| c.full_score.is_some()));
        // A refit's placeholder patch is a bare leaf. Were it carried
        // forward, the next iteration would try to graft it, alone or in a
        // combination, and discard it as a split-free graft — the one shape
        // no search produces.
        assert!(
            experiments
                .iter()
                .flat_map(|e| e.discarded.iter())
                .all(|d| !d.reason.contains("root is a leaf")),
            "a refit placeholder was carried forward: {:?}",
            experiments
                .iter()
                .flat_map(|e| e.discarded.iter())
                .collect::<Vec<_>>()
        );
    }

    /// Issue #137 — the cadence is counted per output: on a 2-output creature
    /// with an even `--refit-every`, both outputs are refitted on the cadence,
    /// not just the one the global counter keeps landing on.
    #[test]
    fn the_refit_cadence_reaches_every_output() {
        for (outputs, every) in [(2usize, 10u64), (2, 4), (3, 6), (1, 5)] {
            let mut visits = vec![0u64; outputs];
            let mut refits = vec![0u32; outputs];
            for iteration in 1..=(every * outputs as u64 * 3) {
                let output = ((iteration - 1) % outputs as u64) as usize;
                visits[output] += 1;
                if refit_due(every, false, visits[output]) {
                    refits[output] += 1;
                }
            }
            assert_eq!(refits, vec![3; outputs], "{outputs} outputs, every {every}");
        }
        // Stale: each output's first visit too, once.
        assert!(refit_due(1000, true, 1));
        assert!(!refit_due(1000, true, 2));
        assert!(!refit_due(1000, false, 1));
        assert!(!refit_due(0, true, 1), "0 turns refits off");
    }

    /// A fixture whose creature already carries trees, so a refit has leaves
    /// to move on the first iteration; `tag` is written as the creature's
    /// `forests-refit-corpus` tag when given.
    fn planted_fixture(tag: Option<&str>) -> (tempfile::TempDir, ForestsConfig) {
        let (tmp, mut cfg) = fixture();
        let planted =
            crate::refit::fixtures::planted(&crate::graft::fixtures::identity_creature(3, 1), 0.5);
        let mut json = serde_json::to_value(&planted).unwrap();
        if let Some(value) = tag {
            json["tags"] = serde_json::json!([
                {"name": crate::refit::REFIT_CORPUS_TAG, "value": value}
            ]);
        }
        std::fs::write(&cfg.creature, serde_json::to_string(&json).unwrap()).unwrap();
        cfg.refit_every = 1000;
        cfg.screen_sample_rate = None;
        cfg.max_iterations = Some(1);
        (tmp, cfg)
    }

    fn experiments_of(r: &RunResult) -> Vec<ExperimentRecord> {
        read_journal(&r.journal_path)
            .unwrap()
            .into_iter()
            .filter_map(|l| match l {
                JournalLine::Experiment(e) => Some(*e),
                _ => None,
            })
            .collect()
    }

    /// A scorer that finds every candidate no better than the baseline.
    struct NoBetterScorer(LocalMseScorer);

    impl crate::scorer::DirectoryScorer for NoBetterScorer {
        fn identity(&self) -> String {
            self.0.identity()
        }

        fn score_directory(
            &self,
            creature_dir: &std::path::Path,
            training_dir: &std::path::Path,
            mode: crate::scorer::ScorerMode,
        ) -> Result<
            std::collections::BTreeMap<String, crate::scorer::ScoreResult>,
            crate::scorer::ScorerError,
        > {
            let mut scores = self.0.score_directory(creature_dir, training_dir, mode)?;
            let baseline = scores.get("baseline").cloned();
            if let Some(b) = baseline {
                for (stem, r) in scores.iter_mut() {
                    if stem != "baseline" {
                        *r = b.clone();
                    }
                }
            }
            Ok(scores)
        }
    }

    /// A corpus over four inputs whose targets come from the chain fixture
    /// with other chain weights and biases, so a readout refit has something
    /// to recover.
    fn readout_fixture() -> (tempfile::TempDir, ForestsConfig, neat_core::CreatureExport) {
        readout_fixture_with(false)
    }

    /// `paired` adds a `negative` partner to `input-1 → body-if` at the
    /// `positive` weight, and moves both to 2.6 in the target, so the pass
    /// emits a pairs candidate beside the chain one.
    fn readout_fixture_with(
        paired: bool,
    ) -> (tempfile::TempDir, ForestsConfig, neat_core::CreatureExport) {
        let (tmp, mut cfg) = fixture();
        let mut original = crate::graft::fixtures::min_clamped_if_creature(4);
        if paired {
            let i = original
                .synapses
                .iter()
                .position(|s| s.from_uuid == "input-1" && s.to_uuid == "body-if")
                .unwrap();
            let mut dup = original.synapses[i].clone();
            dup.synapse_type = Some("negative".into());
            original.synapses.push(dup);
        }
        let role = |t: &Option<String>| match t.as_deref() {
            None => 0,
            Some("condition") => 1,
            Some("negative") => 2,
            _ => 3,
        };
        // Production creatures keep their synapses in canonical (from, to)
        // order, which the fixture does not.
        let rank = |uuid: &str| match uuid {
            "body-if" => 4,
            "clamp-0" => 5,
            "output-0" => 6,
            other => other.trim_start_matches("input-").parse().unwrap(),
        };
        original
            .synapses
            .sort_by_key(|s| (rank(&s.from_uuid), rank(&s.to_uuid), role(&s.synapse_type)));
        let mut target = original.clone();
        for s in target.synapses.iter_mut() {
            match (s.from_uuid.as_str(), s.to_uuid.as_str()) {
                ("input-3", "clamp-0") => s.weight = 0.9,
                ("body-if", "clamp-0") => s.weight = 0.62,
                ("input-1", "body-if") if paired => s.weight = 2.6,
                _ => {}
            }
        }
        for n in target.neurons.iter_mut() {
            match n.uuid.as_str() {
                "clamp-0" => n.bias = 0.03,
                "output-0" => n.bias = -0.02,
                _ => {}
            }
        }
        let mut net = neat_core::compile_creature(&target).unwrap();
        let recs: Vec<(Vec<f32>, Vec<f32>)> = (0..600u32)
            .map(|i| {
                let x = vec![
                    if i % 3 == 0 { 1.0 } else { -1.0 },
                    ((i * 7) % 13) as f32 / 13.0,
                    ((i * 5) % 11) as f32 / 11.0,
                    ((i * 3) % 19) as f32 / 9.0 - 0.5,
                ];
                let y = net.activate(&x, 1);
                (x, y)
            })
            .collect();
        let train = tmp.path().join("train-readout");
        std::fs::create_dir_all(&train).unwrap();
        write_bin_file(&train.join("0.bin"), &recs).unwrap();
        let creature = tmp.path().join("chain.json");
        std::fs::write(
            &creature,
            neat_core::creature_to_json_pretty(&original).unwrap(),
        )
        .unwrap();
        cfg.creature = creature;
        cfg.training_data = train;
        cfg.output_dir = tmp.path().join("out-readout");
        cfg.max_iterations = Some(2);
        cfg.screen_sample_rate = None;
        (tmp, cfg, original)
    }

    fn readout_offered(r: &RunResult) -> usize {
        experiments_of(r)
            .iter()
            .flat_map(|e| e.candidates.iter())
            .filter(|c| c.strategy == "readout")
            .count()
    }

    #[test]
    fn the_loop_offers_and_accepts_a_readout_refit() {
        let (_tmp, mut cfg, original) = readout_fixture();
        // One iteration: the readout is the winner before any graft grows the shape.
        cfg.max_iterations = Some(1);
        let r = run_forests(&cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
        let experiments = experiments_of(&r);
        assert!(
            experiments
                .iter()
                .flat_map(|e| e.candidates.iter())
                .any(|c| c.strategy == "readout" && c.full_score.is_some()),
            "a readout candidate is fully scored"
        );
        assert!(
            experiments.iter().any(|e| {
                e.winner.as_ref().is_some_and(|w| {
                    e.candidates
                        .iter()
                        .any(|c| &c.id == w && c.strategy == "readout")
                })
            }),
            "a readout candidate wins an experiment"
        );
        let best = neat_core::parse_creature_json(&std::fs::read_to_string(&r.best_path).unwrap())
            .unwrap();
        assert_eq!(best.neurons.len(), original.neurons.len());
        let shape = |c: &neat_core::CreatureExport| {
            c.synapses
                .iter()
                .map(|s| {
                    (
                        s.from_uuid.clone(),
                        s.to_uuid.clone(),
                        s.synapse_type.clone(),
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(shape(&best), shape(&original));
        let changed = best
            .synapses
            .iter()
            .zip(&original.synapses)
            .any(|(a, b)| a.weight != b.weight)
            || best
                .neurons
                .iter()
                .zip(&original.neurons)
                .any(|(a, b)| a.bias != b.bias);
        assert!(changed, "a chain weight or bias moved");
    }

    #[test]
    fn readout_refit_off_offers_none() {
        let (_tmp, mut cfg, _) = readout_fixture();
        cfg.readout_refit = false;
        let r = run_forests(&cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
        assert_eq!(readout_offered(&r), 0);
    }

    #[test]
    fn the_readout_pass_skips_a_creature_without_the_chain() {
        let (_tmp, cfg) = fixture();
        let r = run_forests(&cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
        assert_eq!(readout_offered(&r), 0);
    }

    #[test]
    fn a_losing_readout_candidate_is_not_written() {
        let (_tmp, cfg, original) = readout_fixture();
        let r = run_forests(
            &cfg,
            &NoBetterScorer(LocalMseScorer::new()),
            &CancelToken::new(),
        )
        .unwrap();
        assert!(readout_offered(&r) > 0, "the readout was offered");
        assert_eq!(r.acceptances, 0);
        let best = neat_core::parse_creature_json(&std::fs::read_to_string(&r.best_path).unwrap())
            .unwrap();
        assert_eq!(
            neat_core::creature_to_json(&best).unwrap(),
            neat_core::creature_to_json(&original).unwrap()
        );
    }

    #[test]
    fn a_readout_that_lost_on_the_full_corpus_is_not_offered_again() {
        let (_tmp, mut cfg, _) = readout_fixture();
        cfg.max_iterations = Some(3);
        cfg.screen_sample_rate = None;
        let r = run_forests(
            &cfg,
            &NoBetterScorer(LocalMseScorer::new()),
            &CancelToken::new(),
        )
        .unwrap();
        let mut experiments = experiments_of(&r);
        experiments.sort_by_key(|e| e.iteration);
        assert!(experiments.len() >= 2, "more than one experiment ran");
        let offered = |e: &ExperimentRecord| {
            e.candidates
                .iter()
                .filter(|c| c.strategy == "readout" && c.full_score.is_some())
                .count()
        };
        assert!(offered(&experiments[0]) > 0, "first experiment offers it");
        for e in &experiments[1..] {
            assert_eq!(offered(e), 0, "iteration {} offers no readout", e.iteration);
        }
    }

    #[test]
    fn exact_readout_rejections_spend_the_pass_on_the_same_incumbent() {
        for below_threshold in [true, false] {
            let (_tmp, mut cfg, _) = readout_fixture_with(true);
            cfg.max_iterations = Some(2);
            cfg.ranking_mode = RankingMode::Exact;
            let verification = if below_threshold {
                cfg.min_improvement = 1.0;
                Verification::Normal
            } else {
                Verification::Regression
            };
            let scorer = CohortScorer {
                verification,
                ..Default::default()
            };
            let r = run_forests(&cfg, &scorer, &CancelToken::new()).unwrap();
            assert_eq!(r.acceptances, 0);
            let mut experiments = experiments_of(&r);
            experiments.sort_by_key(|e| e.iteration);
            assert_eq!(experiments.len(), 2);
            assert_eq!(scorer.cohorts.get(), 2);
            assert_eq!(
                experiments[0].incumbent_checksum,
                experiments[1].incumbent_checksum
            );
            let first: Vec<_> = experiments[0]
                .candidates
                .iter()
                .filter(|c| c.strategy == "readout")
                .collect();
            assert_eq!(first.len(), 2, "chain and pairs candidates");
            assert!(first.iter().all(|c| c.exact_score.is_some()));
            assert_eq!(
                experiments[0]
                    .candidates
                    .iter()
                    .filter(|c| c.full_score.is_some())
                    .count(),
                usize::from(!below_threshold)
            );
            assert!(
                experiments[1]
                    .candidates
                    .iter()
                    .all(|c| c.strategy != "readout"),
                "a fully ranked, rejected readout must not be offered again"
            );
        }
    }

    /// Honest on the sample screen, so readouts rank as improvements and
    /// one is promoted; on the full corpus every candidate equals the
    /// baseline, so nothing wins and the incumbent stays put.
    struct ScreenHonestFullFlatScorer(LocalMseScorer);

    impl crate::scorer::DirectoryScorer for ScreenHonestFullFlatScorer {
        fn identity(&self) -> String {
            self.0.identity()
        }

        fn score_directory(
            &self,
            creature_dir: &std::path::Path,
            training_dir: &std::path::Path,
            mode: crate::scorer::ScorerMode,
        ) -> Result<
            std::collections::BTreeMap<String, crate::scorer::ScoreResult>,
            crate::scorer::ScorerError,
        > {
            match mode {
                crate::scorer::ScorerMode::Full | crate::scorer::ScorerMode::Cohort => {
                    NoBetterScorer(LocalMseScorer::new()).score_directory(
                        creature_dir,
                        training_dir,
                        mode,
                    )
                }
                _ => self.0.score_directory(creature_dir, training_dir, mode),
            }
        }
    }

    /// Issue #158 — one readout scored on the full corpus does not spend the
    /// pass while another from the same iteration was dropped by the legacy
    /// screen: the next iteration, on the same incumbent, offers it again.
    #[test]
    fn a_readout_dropped_by_the_screen_is_offered_again() {
        let (_tmp, mut cfg, _) = readout_fixture_with(true);
        cfg.max_iterations = Some(2);
        cfg.ranking_mode = RankingMode::Legacy;
        cfg.screen_sample_rate = Some(0.5);
        cfg.promote_count = 1;
        cfg.explore_quota = 0;
        let r = run_forests(
            &cfg,
            &ScreenHonestFullFlatScorer(LocalMseScorer::new()),
            &CancelToken::new(),
        )
        .unwrap();
        let mut experiments = experiments_of(&r);
        experiments.sort_by_key(|e| e.iteration);
        assert_eq!(experiments.len(), 2, "two experiments ran");
        assert!(
            experiments.iter().all(|e| e.winner.is_none()),
            "nothing wins, so the incumbent never changes"
        );
        let readouts = |e: &ExperimentRecord| {
            e.candidates
                .iter()
                .filter(|c| c.strategy == "readout")
                .map(|c| c.full_score.is_some())
                .collect::<Vec<bool>>()
        };
        let first = readouts(&experiments[0]);
        assert_eq!(first.len(), 2, "chain and pairs candidates: {first:?}");
        assert_eq!(
            first.iter().filter(|full| **full).count(),
            1,
            "exactly one readout reaches the full corpus: {first:?}"
        );
        assert_eq!(
            readouts(&experiments[1]).len(),
            2,
            "the pass reruns on the same incumbent"
        );
    }

    /// Issue #137 — the schedule: with no refit tag, or another corpus's, the
    /// first iteration offers refits even though `--refit-every` is far off;
    /// with the tag naming this corpus it offers none; and a refit that wins
    /// writes the tag naming this corpus into `best.json`.
    #[test]
    fn the_refit_tag_decides_the_opening_refit() {
        let offered = |r: &RunResult| {
            experiments_of(r)[0]
                .candidates
                .iter()
                .filter(|c| c.strategy == "refit")
                .count()
        };
        let corpus = {
            let (_tmp, cfg) = planted_fixture(None);
            let tcfg = neat_core::training_data::TrainingDataConfig::new(3, 1);
            corpus_info(&cfg.training_data, &tcfg).unwrap().identity
        };

        let (_a, cfg) = planted_fixture(None);
        let untagged = run_forests(&cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
        assert!(offered(&untagged) > 0, "no tag: the opening refit runs");

        let (_b, cfg) = planted_fixture(Some("another-corpus"));
        let elsewhere = run_forests(&cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
        assert!(offered(&elsewhere) > 0, "another corpus's tag: it runs");

        let (_c, cfg) = planted_fixture(Some(&corpus));
        let here = run_forests(&cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
        assert_eq!(offered(&here), 0, "this corpus's tag: no opening refit");
        assert!(
            !experiments_of(&here)[0]
                .strategies
                .iter()
                .any(|s| s == "refit"),
            "and the strategy is not run"
        );

        // A refit that wins tags the incumbent with this corpus.
        let (_d, mut cfg) = planted_fixture(Some("another-corpus"));
        cfg.candidates = 1;
        cfg.random_candidates = 0;
        cfg.combo_candidates = 0;
        let won = run_forests(&cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
        let first = &experiments_of(&won)[0];
        let winner = first.winner.as_ref().expect("a refit wins on its own");
        assert!(
            first
                .candidates
                .iter()
                .any(|c| &c.id == winner && c.strategy == "refit"),
            "the winner is a refit"
        );
        let best = std::fs::read_to_string(&won.best_path).unwrap();
        let meta = crate::meta::CreatureMeta::from_json(&best);
        assert!(
            meta.tags
                .iter()
                .any(|t| t.name == crate::refit::REFIT_CORPUS_TAG && t.value == corpus),
            "best.json carries {}={corpus}: {:?}",
            crate::refit::REFIT_CORPUS_TAG,
            meta.tags
        );
    }

    /// `sum_creature` on a corpus with a step on its hidden neuron
    /// (`x1 + x2 > 1`), the one thing the output does not already use.
    fn hidden_step_fixture() -> (tempfile::TempDir, ForestsConfig) {
        let (tmp, mut cfg) = fixture();
        let train = tmp.path().join("train-hidden");
        std::fs::create_dir_all(&train).unwrap();
        let recs: Vec<(Vec<f32>, Vec<f32>)> = (0..800u32)
            .map(|i| {
                let x = vec![
                    (i % 13) as f32 / 13.0,
                    (i * 7 % 17) as f32 / 17.0,
                    (i * 5 % 19) as f32 / 19.0,
                ];
                let step = if x[1] + x[2] > 1.0 { 0.4 } else { 0.0 };
                let y = x[0] + 0.001 * (x[1] + x[2]) + step;
                (x, vec![y])
            })
            .collect();
        write_bin_file(&train.join("0.bin"), &recs).unwrap();
        let creature = tmp.path().join("sum.json");
        std::fs::write(
            &creature,
            neat_core::creature_to_json(&crate::hidden::fixtures::sum_creature()).unwrap(),
        )
        .unwrap();
        cfg.creature = creature;
        cfg.training_data = train;
        cfg.output_dir = tmp.path().join("out-hidden");
        cfg.hidden_features = 2;
        cfg.max_depth = 1;
        cfg.max_iterations = Some(1);
        cfg.screen_sample_rate = None;
        (tmp, cfg)
    }

    /// Issue #139 — boosting sees hidden columns like inputs: when round 1 is
    /// a stump on the hidden neuron, later rounds still run on the residual
    /// it leaves, and a `boost-rounds/k` bundle is offered.
    #[test]
    fn boosting_continues_past_a_hidden_stump() {
        let (_tmp, mut cfg) = hidden_step_fixture();
        cfg.boost_rounds = 3;
        let r = run_forests(&cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
        let lines = read_journal(&r.journal_path).unwrap();
        let exp = lines
            .iter()
            .find_map(|l| match l {
                JournalLine::Experiment(e) => Some(e),
                _ => None,
            })
            .unwrap();
        let bundles: Vec<&CandidateRecord> = exp
            .candidates
            .iter()
            .filter(|c| !c.combo.is_empty() && c.patch.root.hidden_sources() == ["sum"])
            .filter(|c| {
                c.combo
                    .iter()
                    .any(|p| p.provenance.strategy.starts_with("boost-round"))
            })
            .collect();
        assert!(
            exp.strategies
                .iter()
                .any(|s| s.starts_with("boost-rounds/")),
            "no boost bundle: {:?}",
            exp.strategies
        );
        assert!(
            !bundles.is_empty(),
            "a bundle seeded by the hidden stump: {:?}",
            exp.candidates
                .iter()
                .map(|c| (&c.strategy, c.combo.len()))
                .collect::<Vec<_>>()
        );
    }

    /// Issue #139 — with `--hidden-features` on, the loop splits on the
    /// creature's own learned feature when that is where the residual steps,
    /// and the accepted patch names the neuron by UUID.
    #[test]
    fn the_loop_accepts_a_split_on_a_hidden_neuron() {
        let (_tmp, cfg) = hidden_step_fixture();
        let r = run_forests(&cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
        let lines = read_journal(&r.journal_path).unwrap();
        let exp = lines
            .iter()
            .find_map(|l| match l {
                JournalLine::Experiment(e) => Some(e),
                _ => None,
            })
            .unwrap();
        assert!(exp.strategies.iter().any(|s| s == "hidden-features"));
        let winner = exp.winner.as_deref().expect("a winner");
        let w = exp.candidates.iter().find(|c| c.id == winner).unwrap();
        assert!(w.strategy.contains("+hidden"), "{}", w.strategy);
        assert_eq!(w.patch.root.hidden_sources(), vec!["sum".to_string()]);
    }

    /// A refinement hangs under a node of an existing tree, so it can only read
    /// hidden neurons evaluated before that node. One evaluated after it, but
    /// before the anchor, still serves a new tree at the anchor and is never
    /// offered to the refinement, which NEAT-AI-core would refuse to place.
    #[test]
    fn refinements_never_split_on_a_neuron_evaluated_after_their_tree() {
        use crate::patch::{Node, Provenance};
        for sum_first in [true, false] {
            let (_tmp, mut cfg) = hidden_step_fixture();
            let mut planted = crate::graft::graft_patch(
                &crate::hidden::fixtures::sum_creature(),
                &Patch::new(0, Node::stump(0, 0.5, 0.0, 0.001), Provenance::default()),
            )
            .unwrap()
            .creature;
            let tree = planted
                .neurons
                .iter()
                .position(|n| n.uuid.starts_with("forest-") && n.neuron_type == "hidden")
                .unwrap();
            let sum = planted
                .neurons
                .iter()
                .position(|n| n.uuid == "sum")
                .unwrap();
            if (sum < tree) != sum_first {
                planted.neurons.swap(sum, tree);
            }
            std::fs::write(
                &cfg.creature,
                neat_core::creature_to_json(&planted).unwrap(),
            )
            .unwrap();
            cfg.refine_leaves = 2;
            let r = run_forests(&cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
            let lines = read_journal(&r.journal_path).unwrap();
            let exp = lines
                .iter()
                .find_map(|l| match l {
                    JournalLine::Experiment(e) => Some(e),
                    _ => None,
                })
                .unwrap();
            assert!(
                exp.discarded.is_empty(),
                "sum first: {sum_first}: {:?}",
                exp.discarded
            );
            let splits_on_sum = |refinement: bool| {
                exp.candidates.iter().any(|c| {
                    c.patch.parent.is_some() == refinement
                        && c.patch.root.hidden_sources() == ["sum"]
                })
            };
            assert!(exp.candidates.iter().any(|c| c.patch.parent.is_some()));
            assert!(splits_on_sum(false), "a new tree may read it either way");
            assert_eq!(splits_on_sum(true), sum_first);
        }
    }

    /// Issue #139 — `--hidden-features` is refused with `--enhancements`, and
    /// the shared cache must not bring a hidden-source patch in anyway: with
    /// one accepted elsewhere on file, an `--enhancements` run does not
    /// replay it and still writes its bundle.
    #[test]
    fn an_enhancements_run_does_not_replay_a_hidden_source_learning() {
        use crate::learnings::{CorpusId, HostName, Learning, LearningsStore, Outcome};
        use crate::patch::{Condition, Node, Provenance};
        let (tmp, mut cfg) = fixture();
        std::fs::write(
            &cfg.creature,
            serde_json::to_string(&crate::hidden::fixtures::sum_creature()).unwrap(),
        )
        .unwrap();
        let shared = tmp.path().join("shared/learnings");
        cfg.learnings_dir = Some(shared.clone());
        cfg.learnings_host = Some("host-b".into());
        cfg.enhancements = true;
        cfg.max_iterations = Some(2);
        let identity = corpus_info(&cfg.training_data, &TrainingDataConfig::new(3, 1))
            .unwrap()
            .identity;
        let hidden = Patch::new(
            0,
            Node::Split {
                condition: Condition::hidden("sum", 0.5),
                left: Box::new(Node::leaf(-0.05)),
                right: Box::new(Node::leaf(0.05)),
            },
            Provenance {
                strategy: "histogram-stump+hidden".into(),
                ..Provenance::default()
            },
        );
        let filed = Learning {
            version: crate::learnings::LEARNINGS_FORMAT_VERSION,
            id: hidden.id(),
            patch: hidden.clone(),
            combo: None,
            outcome: Outcome::Accepted,
            delta: 1e-3,
            corpus: identity.clone(),
            inputs: 3,
            outputs: 1,
            incumbent: "another-creature".into(),
            incumbent_score: 0.5,
            host: "host-a".into(),
            at_unix: 1,
            tool_version: "test".into(),
            notes: Vec::new(),
        };
        LearningsStore::new(&shared, CorpusId::new(identity), HostName::new("host-a"))
            .append(&[filed])
            .unwrap();

        let r = run_forests(&cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
        let lines = read_journal(&r.journal_path).unwrap();
        for l in &lines {
            if let JournalLine::Experiment(e) = l {
                assert!(
                    e.candidates
                        .iter()
                        .all(|c| c.id != hidden.id() && c.patch.root.hidden_sources().is_empty()),
                    "a hidden-source learning was replayed under --enhancements"
                );
            }
        }
        assert!(r.acceptances >= 1, "the fixture must accept something");
        assert!(r.enhancements_path.is_some(), "and the bundle is written");
    }

    /// Issue #139 — a winner's tag names the hidden neurons its tree reads.
    #[test]
    fn the_winner_tag_names_hidden_sources() {
        use crate::patch::{Condition, Node};
        let root = Node::Split {
            condition: Condition::hidden("sum", 0.5),
            left: Box::new(Node::leaf(-0.1)),
            right: Box::new(Node::stump(1, 0.3, 0.0, 0.2)),
        };
        assert_eq!(
            describe_tree(&root),
            "depth 2 tree over inputs [1] and hidden neurons [\"sum\"]"
        );
        assert_eq!(
            describe_tree(&Node::stump(2, 0.5, 0.0, 0.1)),
            "depth 1 tree over inputs [2]"
        );
    }

    /// Issue #138 — with `--linear-leaf-conditions` on, the loop accepts a
    /// linear leaf where the residual's slope on one input flips sign with
    /// another, which no constant-leaf stump can express.
    #[test]
    fn the_loop_accepts_a_linear_leaf() {
        let (tmp, mut cfg) = fixture();
        let train = tmp.path().join("train-linear");
        std::fs::create_dir_all(&train).unwrap();
        let recs: Vec<(Vec<f32>, Vec<f32>)> = (0..900u32)
            .map(|i| {
                let x = vec![
                    (i % 13) as f32 / 13.0,
                    (i * 7 % 17) as f32 / 8.5 - 1.0,
                    (i * 5 % 19) as f32 / 9.5 - 1.0,
                ];
                let flip = if x[1] > 0.0 { x[2] } else { -x[2] };
                (x.clone(), vec![x[0] + 0.5 * flip])
            })
            .collect();
        write_bin_file(&train.join("0.bin"), &recs).unwrap();
        cfg.training_data = train;
        cfg.output_dir = tmp.path().join("out-linear");
        cfg.linear_leaf_conditions = 12;
        cfg.max_depth = 1;
        cfg.max_iterations = Some(1);
        cfg.screen_sample_rate = None;
        cfg.promote_count = 64;
        let r = run_forests(&cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
        let lines = read_journal(&r.journal_path).unwrap();
        let exp = lines
            .iter()
            .find_map(|l| match l {
                JournalLine::Experiment(e) => Some(e),
                _ => None,
            })
            .unwrap();
        assert!(exp.strategies.iter().any(|s| s == "linear-leaf"));
        let winner = exp.winner.as_deref().expect("a winner");
        let w = exp.candidates.iter().find(|c| c.id == winner).unwrap();
        assert!(w.strategy.starts_with("linear-leaf"), "{}", w.strategy);
        assert!(w.patch.root.has_slopes());
        assert_eq!(
            w.patch.version,
            crate::patch::LINEAR_LEAF_PATCH_FORMAT_VERSION
        );
    }

    /// Issue #147 — every unset family flag is drawn from the seed; the run
    /// header, the resolved config it journals and the `forests-arms` tag on
    /// the accepted creature all agree, and the same seed draws the same.
    #[test]
    fn an_accepting_run_stamps_its_arms_on_the_creature() {
        use crate::arms::{Arm, ArmPolicy, ArmSource};
        let tags = |cfg: &ForestsConfig| {
            let r = run_forests(cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
            assert!(r.acceptances >= 1, "the fixture must accept something");
            let best = std::fs::read_to_string(&r.best_path).unwrap();
            let meta = crate::meta::CreatureMeta::from_json(&best);
            let tag = meta
                .tags
                .iter()
                .find(|t| t.name == crate::arms::ARMS_TAG)
                .map(|t| t.value.clone())
                .expect("forests-arms on the accepted creature");
            let JournalLine::RunHeader { arms, config, .. } =
                &read_journal(&r.journal_path).unwrap()[0]
            else {
                panic!("first line is the header")
            };
            assert_eq!(arms, &tag, "header and tag agree");
            (tag, config.clone())
        };
        let (tmp, mut cfg) = fixture();
        cfg.max_iterations = Some(1);
        cfg.arm_policy = Arm::ALL.iter().map(|a| (*a, ArmPolicy::Draw)).collect();
        let (tag, config) = tags(&cfg);
        let (_, record) = crate::arms::resolve(&cfg, 5);
        assert_eq!(
            tag,
            record.tag_with("leaf-shrinkage=0:default"),
            "the seed decides the draw"
        );
        assert!(record.0.iter().all(|c| c.source == ArmSource::Drawn));
        for c in &record.0 {
            let key = match c.arm {
                Arm::HiddenFeatures => "hiddenFeatures",
                Arm::LinearLeafConditions => "linearLeafConditions",
                Arm::RefineLeaves => "refineLeaves",
                Arm::RefitEvery => "refitEvery",
            };
            assert_eq!(
                config[key].as_u64(),
                Some(c.value),
                "journalled config: {key}"
            );
        }
        assert!(config.get("armPolicy").is_none(), "journalled resolved");

        // An explicit flag is reported as set.
        cfg.arm_policy.remove(&Arm::RefineLeaves);
        cfg.refine_leaves = 0;
        cfg.output_dir = tmp.path().join("out-set");
        let (tag, _) = tags(&cfg);
        assert!(tag.contains("refine-leaves=0:set"), "{tag}");
    }

    /// Issue #147 — a run that accepts nothing leaves `best.json` as the
    /// source creature, its inherited `forests-arms` tag byte for byte.
    #[test]
    fn a_run_that_accepts_nothing_keeps_the_inherited_arms_tag() {
        use crate::arms::{Arm, ArmPolicy};
        let (_tmp, mut cfg) = fixture();
        let mut json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg.creature).unwrap()).unwrap();
        json["tags"] = serde_json::json!([
            {"name": crate::arms::ARMS_TAG, "value": "refine-leaves=8:drawn"}
        ]);
        let source = serde_json::to_string(&json).unwrap();
        std::fs::write(&cfg.creature, &source).unwrap();
        cfg.arm_policy = Arm::ALL.iter().map(|a| (*a, ArmPolicy::Draw)).collect();
        cfg.max_iterations = Some(1);
        cfg.min_improvement = 1e9;
        let r = run_forests(&cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
        assert_eq!(r.acceptances, 0);
        assert_eq!(std::fs::read_to_string(&r.best_path).unwrap(), source);
    }

    /// Issue #177 — the seed draws the factor; the header records it whether
    /// or not anything is accepted; the published creature and each condition
    /// neuron an accepted patch added carry it; every accepted condition is on
    /// the grid.
    #[test]
    fn every_run_records_its_quantise_factor_and_accepted_conditions_carry_it() {
        use crate::quantise::{FactorSource, QUANTISE_TAG};
        let header = |path: &Path| {
            let JournalLine::RunHeader { seed, quantise, .. } = &read_journal(path).unwrap()[0]
            else {
                panic!("first line is the header")
            };
            (*seed, quantise.clone().expect("header records the factor"))
        };
        let (tmp, mut cfg) = fixture();
        cfg.max_iterations = Some(1);
        let r = run_forests(&cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
        assert!(r.acceptances >= 1, "the fixture must accept a graft");
        let (seed, q) = header(&r.journal_path);
        let drawn = crate::quantise::resolve(None, seed).unwrap();
        assert_eq!((q.factor, q.source), (drawn.factor, FactorSource::Drawn));
        assert!(neat_core::condition_quantise::CONDITION_QUANTISE_FACTORS.contains(&q.factor));

        let published = std::fs::read_to_string(&r.best_path).unwrap();
        let meta = CreatureMeta::from_json(&published);
        let run_tag = meta
            .tags
            .iter()
            .find(|t| t.name == QUANTISE_TAG)
            .map(|t| t.value.clone())
            .expect("the published creature carries the run's factor");
        assert_eq!(run_tag, q.run_tag());
        let creature = neat_core::parse_creature_json(&published).unwrap();
        let mut conditions = 0;
        for n in creature
            .neurons
            .iter()
            .filter(|n| n.squash.as_deref() == Some("IF"))
        {
            let Some(tags) = meta.neuron_tags.get(&n.uuid) else {
                continue;
            };
            let patch = tags.iter().find(|t| t.name == "forests-patch").unwrap();
            let tag = tags.iter().find(|t| t.name == QUANTISE_TAG).unwrap();
            assert_eq!(tag.value, q.neuron_tag(&patch.value));
            conditions += 1;
        }
        assert!(conditions >= 1, "an accepted condition neuron is tagged");
        for line in read_journal(&r.journal_path).unwrap() {
            if let JournalLine::Experiment(e) = line {
                for c in e
                    .candidates
                    .iter()
                    .filter(|c| Some(&c.id) == e.winner.as_ref())
                {
                    crate::quantise::check_patch(&c.patch).unwrap();
                    assert_eq!(c.patch.provenance.quantise.as_ref(), Some(&q));
                }
            }
        }

        // Nothing accepted: the factor is still journalled.
        cfg.min_improvement = 1e9;
        cfg.output_dir = tmp.path().join("out-none");
        let r = run_forests(&cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
        assert_eq!(r.acceptances, 0);
        assert_eq!(header(&r.journal_path).1, q, "same seed, same factor");

        // An explicit factor is used as given and reported as set.
        cfg.quantise_factor = Some(0.1);
        cfg.output_dir = tmp.path().join("out-set");
        let r = run_forests(&cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
        let (_, q) = header(&r.journal_path);
        assert_eq!((q.factor, q.source), (0.1, FactorSource::Set));
    }

    fn shrinkage_header(path: &Path) -> crate::shrinkage::LeafShrinkageRun {
        let JournalLine::RunHeader { leaf_shrinkage, .. } = &read_journal(path).unwrap()[0] else {
            panic!("first line is the header")
        };
        leaf_shrinkage
            .as_deref()
            .cloned()
            .expect("the header records it")
    }

    /// Issue #202 — end to end with shrinkage on: the header, summary, arms
    /// tag, patch notes, neuron tags and report agree on one run id, and
    /// enabled, contributed and won are counted apart. A run that accepts
    /// nothing is recorded in full too.
    #[test]
    fn a_shrunken_winner_is_attributed_and_a_rejected_run_is_recorded() {
        use crate::shrinkage::{LEAF_SHRINKAGE_TAG, LeafShrinkageMode, patch_shrinkage};
        let (tmp, mut cfg) = fixture();
        cfg.max_iterations = Some(2);
        cfg.leaf_shrinkage = Some(LeafShrinkageMode::Bayes);
        cfg.leaf_prior_strength = Some(50.0);
        let r = run_forests(&cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
        assert!(r.acceptances >= 1);
        let run = shrinkage_header(&r.journal_path);
        assert_eq!(run.prior_strength, 50.0);
        let report = crate::report_from_journal(&r.journal_path).unwrap();
        assert_eq!(report.leaf_shrinkage.as_ref(), Some(&run));
        assert!(report.arms.contains("leaf-shrinkage=50:set"));

        let experiments = experiments_of(&r);
        let (mut contributed, mut evaluated, mut wins, mut gain) = (0, 0, 0, 0.0);
        for e in &experiments {
            for c in &e.candidates {
                let noted: Vec<_> = std::iter::once(&c.patch)
                    .chain(&c.combo)
                    .filter_map(patch_shrinkage)
                    .collect();
                assert!(noted.iter().all(|n| *n == (50.0, run.run_id.as_str())));
                assert!(
                    !c.strategy.contains("random") || noted.is_empty(),
                    "a random stump was not fitted: {}",
                    c.strategy
                );
                if noted.is_empty() {
                    continue;
                }
                contributed += 1;
                evaluated += u64::from(c.full_score.is_some() || c.exact_score.is_some());
                if e.winner.as_ref() == Some(&c.id) {
                    wins += 1;
                    gain += e.improvement.unwrap();
                }
            }
        }
        let outcome = report.leaf_shrinkage_outcome.clone().unwrap();
        assert!(outcome.enabled);
        assert_eq!(outcome.run_id, run.run_id);
        assert_eq!(
            (
                outcome.contributed,
                outcome.evaluated,
                outcome.verified_wins
            ),
            (contributed, evaluated, wins)
        );
        assert!(outcome.contributed > outcome.evaluated && wins >= 1);
        assert!((outcome.verified_gain - gain).abs() < 1e-15);
        assert_eq!(outcome.replayed_wins, 0);

        let published = std::fs::read_to_string(&r.best_path).unwrap();
        let meta = CreatureMeta::from_json(&published);
        let value = |n: &str| {
            let t = meta.tags.iter().find(|t| t.name == n).unwrap();
            t.value.clone()
        };
        assert_eq!(value(crate::arms::ARMS_TAG), report.arms);
        let tagged: Vec<&str> = meta
            .neuron_tags
            .values()
            .flatten()
            .filter(|t| t.name == LEAF_SHRINKAGE_TAG)
            .map(|t| t.value.as_str())
            .collect();
        assert!(!tagged.is_empty());
        assert!(
            tagged
                .iter()
                .all(|v| v.starts_with(&format!("bayes K=50 run={} patch=", run.run_id)))
        );

        // Nothing accepted: still enabled, still counted, no win claimed, and
        // the published creature is the source untouched.
        cfg.min_improvement = 1e9;
        cfg.output_dir = tmp.path().join("out-none");
        let r = run_forests(&cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
        assert_eq!(r.acceptances, 0);
        let report = crate::report_from_journal(&r.journal_path).unwrap();
        assert_eq!(report.leaf_shrinkage, Some(run), "same inputs, same id");
        let outcome = report.leaf_shrinkage_outcome.unwrap();
        assert!(outcome.enabled && outcome.contributed > 0 && outcome.evaluated > 0);
        assert_eq!((outcome.verified_wins, outcome.verified_gain), (0, 0.0));
        assert_eq!(
            std::fs::read_to_string(&r.best_path).unwrap(),
            std::fs::read_to_string(&cfg.creature).unwrap()
        );
    }

    /// Issue #202 — `off` and `bayes` with `K = 0` are today's run: the same
    /// candidates and predicted gains, nothing attributed. A positive `K`
    /// changes the candidates, so the comparison can fail.
    #[test]
    fn the_shrinkage_control_reproduces_the_unshrunk_run() {
        use crate::shrinkage::LeafShrinkageMode::{Bayes, Off};
        let (tmp, mut cfg) = fixture();
        cfg.max_iterations = Some(2);
        cfg.max_depth = 2;
        cfg.oblique_candidates = 2;
        cfg.boost_rounds = 2;
        let run = |cfg: &ForestsConfig| {
            let r = run_forests(cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
            let record = shrinkage_header(&r.journal_path);
            let seen: Vec<_> = experiments_of(&r)
                .iter()
                .flat_map(|e| &e.candidates)
                .map(|c| (c.id.clone(), c.predicted_gain.to_bits(), c.patch.clone()))
                .collect();
            (record, seen, std::fs::read_to_string(&r.best_path).unwrap())
        };
        let (record, unset, best) = run(&cfg);
        assert_eq!(record.arm_item(), "leaf-shrinkage=0:default");
        assert!(!best.contains(crate::shrinkage::LEAF_SHRINKAGE_TAG));
        for (i, (mode, k)) in [(Off, None), (Bayes, Some(0.0)), (Bayes, Some(100.0))]
            .into_iter()
            .enumerate()
        {
            cfg.leaf_shrinkage = Some(mode);
            cfg.leaf_prior_strength = k;
            cfg.output_dir = tmp.path().join(format!("out-{i}"));
            let (record, seen, _) = run(&cfg);
            assert_eq!(record.is_active(), k == Some(100.0));
            assert_eq!(seen == unset, !record.is_active(), "{mode:?} {k:?}");
        }
    }

    /// Issue #202 — a winner replayed from another run keeps that run's
    /// attribution and is not counted as this run's.
    #[test]
    fn a_replayed_shrunken_patch_keeps_its_origins_run() {
        use crate::learnings::{CorpusId, HostName, LearningsStore, Outcome};
        use crate::shrinkage::{LeafShrinkageMode, patch_shrinkage};
        let (tmp, mut cfg) = fixture();
        let shared = tmp.path().join("learnings");
        cfg.learnings_dir = Some(shared.clone());
        cfg.learnings_host = Some("host-a".into());
        cfg.max_iterations = Some(1);
        cfg.combo_candidates = 0;
        cfg.leaf_shrinkage = Some(LeafShrinkageMode::Bayes);
        cfg.leaf_prior_strength = Some(1.0);
        let first = run_forests(&cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
        assert_eq!(first.acceptances, 1);
        let origin = shrinkage_header(&first.journal_path);
        // What the first run filed, as another host would have: measured on
        // some other creature, so this one is still due a try.
        let store = |dir: &Path, host: &str| {
            LearningsStore::new(
                dir,
                CorpusId::new(origin.corpus.clone()),
                HostName::new(host),
            )
        };
        let mut won: Vec<_> = store(&shared, "host-a")
            .load()
            .unwrap()
            .into_iter()
            .filter(|l| l.outcome == Outcome::Accepted)
            .collect();
        assert_eq!(won.len(), 1);
        won[0].incumbent = "another-creature".into();
        let other = tmp.path().join("other-learnings");
        store(&other, "host-a").append(&won).unwrap();
        cfg.learnings_dir = Some(other);
        cfg.learnings_host = Some("host-b".into());

        cfg.output_dir = tmp.path().join("out-replay");
        cfg.leaf_shrinkage = Some(LeafShrinkageMode::Off);
        // A replay must win: leave it nothing better to lose to.
        cfg.candidates = 1;
        let second = run_forests(&cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
        assert_eq!(second.acceptances, 1);
        let e = &experiments_of(&second)[0];
        let w = &e.candidates[0];
        assert_eq!(w.strategy, "replay");
        assert_eq!(
            patch_shrinkage(&w.patch),
            Some((1.0, origin.run_id.as_str()))
        );
        let report = crate::report_from_journal(&second.journal_path).unwrap();
        assert_eq!(report.accepted[0].leaf_prior_strength, Some(1.0));
        let outcome = report.leaf_shrinkage_outcome.unwrap();
        assert!(!outcome.enabled);
        assert_eq!((outcome.contributed, outcome.verified_wins), (0, 0));
        assert_eq!(outcome.replayed_wins, 1);
    }

    #[test]
    fn same_seed_reproduces_the_candidate_set() {
        let (_tmp, mut cfg) = fixture();
        cfg.max_iterations = Some(1);
        cfg.row_sampling = crate::config::RowSampling::Uniform;
        cfg.search_records = 300;
        let a = run_forests(&cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
        cfg.output_dir = cfg.output_dir.join("again");
        let b = run_forests(&cfg, &LocalMseScorer::new(), &CancelToken::new()).unwrap();
        let ids = |p: &Path| {
            read_journal(p)
                .unwrap()
                .into_iter()
                .filter_map(|l| {
                    if let JournalLine::Experiment(e) = l {
                        Some(
                            e.candidates
                                .iter()
                                .map(|c| c.id.clone())
                                .collect::<Vec<_>>(),
                        )
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(ids(&a.journal_path), ids(&b.journal_path));
    }

    /// Scores the baseline call, then fails every later call.
    #[derive(Default)]
    struct FailAfterBaseline {
        calls: std::cell::Cell<u32>,
    }

    impl DirectoryScorer for FailAfterBaseline {
        fn score_directory(
            &self,
            dir: &Path,
            training: &Path,
            mode: crate::scorer::ScorerMode,
        ) -> Result<
            std::collections::BTreeMap<String, crate::scorer::ScoreResult>,
            crate::scorer::ScorerError,
        > {
            let n = self.calls.get();
            self.calls.set(n + 1);
            if n == 0 {
                LocalMseScorer::new().score_directory(dir, training, mode)
            } else {
                Err(crate::scorer::ScorerError::Failed {
                    status: "exit 1".into(),
                    stderr: "simulated".into(),
                })
            }
        }
        fn identity(&self) -> String {
            "fake:fail-after-baseline".into()
        }
    }
}
