//! Paired leaf-shrinkage runs through the real evolution loop (Issue #202).
//!
//! Every arm of one pair starts from the same creature, corpus, seed and
//! iteration budget and differs in the leaf settings alone. Winners are chosen
//! by the real scorer on the training corpus; the held-out column re-measures
//! the finished creature on records no run ever saw. The `noise` scenario is
//! the negative control: nothing in it can be learned.
//!
//! cargo run --release --example leaf_shrinkage_bench -- --scorer rust_scorer
//!
//! Generated data on a shared host: it cannot replace a production A/B.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use clap::Parser;
use neat_ai_forests::config::ForestsConfig;
use neat_ai_forests::corpus::{corpus_info, write_bin_file};
use neat_ai_forests::graft::fixtures::identity_creature_json;
use neat_ai_forests::report::report_from_journal;
use neat_ai_forests::residuals::compute_residuals;
use neat_ai_forests::scorer::ExternalScorer;
use neat_ai_forests::shrinkage::LeafShrinkageMode;
use neat_ai_forests::{CancelToken, load_incumbent, run_forests};
use neat_core::training_data::TrainingDataConfig;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const INPUTS: usize = 12;

#[derive(Parser)]
struct Args {
    /// The rust_scorer binary.
    #[arg(long)]
    scorer: PathBuf,
    /// Training records per pair.
    #[arg(long, default_value_t = 3_000)]
    records: usize,
    /// Pairs, each with its own data and run seed.
    #[arg(long, default_value_t = 8)]
    seeds: u64,
    /// Iterations per run.
    #[arg(long, default_value_t = 4)]
    iterations: u64,
    /// Smallest corrected leaf, low so that rare leaves are on offer.
    #[arg(long, default_value_t = 10.0)]
    min_leaf_records: f64,
}

struct Arm {
    name: &'static str,
    prior: f64,
    scales: &'static [f32],
    refit_every: u64,
}

const PLAIN: &[f32] = &[1.0];
const SCALES: &[f32] = &[1.0, 0.5, 0.25];

const ARMS: [Arm; 7] = [
    arm("control", 0.0, PLAIN, 0),
    arm("K=10", 10.0, PLAIN, 0),
    arm("K=100", 100.0, PLAIN, 0),
    arm("K=1000", 1000.0, PLAIN, 0),
    arm("scales", 0.0, SCALES, 0),
    arm("scales+K=100", 100.0, SCALES, 0),
    arm("refit", 0.0, PLAIN, 1),
];

const fn arm(name: &'static str, prior: f64, scales: &'static [f32], refit_every: u64) -> Arm {
    Arm {
        name,
        prior,
        scales,
        refit_every,
    }
}

/// `y = x0 + effects + noise`: three effects with thousands of records behind
/// them, or none at all.
fn records(n: usize, signal: bool, rng: &mut StdRng) -> Vec<(Vec<f32>, Vec<f32>)> {
    (0..n)
        .map(|_| {
            let x: Vec<f32> = (0..INPUTS).map(|_| rng.random_range(-1.0..1.0)).collect();
            let mut y = x[0];
            if signal {
                y += if x[1] > 0.1 { 0.06 } else { -0.04 };
                y += if x[2] > 0.0 && x[3] < 0.3 { 0.08 } else { 0.0 };
                y -= if x[4] > 0.6 { 0.07 } else { 0.0 };
            }
            // Mean of four uniforms: bell-shaped, standard deviation 0.29.
            let noise: f32 = (0..4).map(|_| rng.random_range(-1.0..1.0f32)).sum::<f32>() / 4.0;
            (x, vec![y + noise])
        })
        .collect()
}

fn write_corpus(dir: &Path, recs: &[(Vec<f32>, Vec<f32>)]) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    write_bin_file(&dir.join("0.bin"), recs).map_err(|e| e.to_string())
}

fn mse(creature: &Path, corpus: &Path) -> Result<f64, String> {
    let incumbent = load_incumbent(creature).map_err(|e| e.to_string())?;
    let info =
        corpus_info(corpus, &TrainingDataConfig::new(INPUTS, 1)).map_err(|e| e.to_string())?;
    let cache = compute_residuals(&incumbent, corpus, &info, 4096, 2).map_err(|e| e.to_string())?;
    Ok(cache.meta.local_mse)
}

#[derive(Default)]
struct Total {
    runs: u64,
    zero_win_runs: u64,
    evaluations: u64,
    wins: u64,
    gain: f64,
    wall_ms: u64,
    search_ms: u64,
    train_mse: f64,
    held_out: Vec<f64>,
}

fn run(args: &Args) -> Result<(), String> {
    if args.records < 400 || args.seeds == 0 || args.iterations == 0 {
        return Err("records must be >= 400; seeds and iterations must be positive".into());
    }
    let scorer = ExternalScorer {
        binary: args.scorer.clone(),
        extra_args: vec!["--gpu=off".into()],
    };
    let root = tempfile::tempdir().map_err(|e| e.to_string())?;
    let source = root.path().join("creature.json");
    std::fs::write(&source, identity_creature_json(INPUTS, 1)).map_err(|e| e.to_string())?;

    for scenario in ["signal", "noise"] {
        let mut totals: BTreeMap<usize, Total> = BTreeMap::new();
        for seed in 1..=args.seeds {
            let dir = root.path().join(format!("{scenario}-{seed}"));
            let mut rng = StdRng::seed_from_u64(seed);
            let train = dir.join("train");
            write_corpus(
                &train,
                &records(args.records, scenario == "signal", &mut rng),
            )?;
            let held = dir.join("held-out");
            write_corpus(&held, &records(20_000, scenario == "signal", &mut rng))?;
            let opening = mse(&source, &held)?;
            let opening_train = mse(&source, &train)?;
            // Rotate the order, so no arm always runs on a warm or a cold host.
            for i in 0..ARMS.len() {
                let index = (i + seed as usize) % ARMS.len();
                let arm = &ARMS[index];
                let out = dir.join(arm.name);
                let cfg = ForestsConfig {
                    creature: source.clone(),
                    training_data: train.clone(),
                    output_dir: out.clone(),
                    cache_dir: Some(out.join("cache")),
                    leaf_shrinkage: Some(if arm.prior > 0.0 {
                        LeafShrinkageMode::Bayes
                    } else {
                        LeafShrinkageMode::Off
                    }),
                    leaf_prior_strength: (arm.prior > 0.0).then_some(arm.prior),
                    magnitude_scales: arm.scales.to_vec(),
                    refit_every: arm.refit_every,
                    min_leaf_records: args.min_leaf_records,
                    seed: Some(seed),
                    max_iterations: Some(args.iterations),
                    timeout: Duration::from_secs(600),
                    ..Default::default()
                };
                let result = run_forests(&cfg, &scorer, &CancelToken::new())?;
                let report = report_from_journal(&result.journal_path)?;
                if report.scorer_failures > 0 || report.baseline_vetoes > 0 {
                    return Err(format!("{}: scorer failure or baseline veto", arm.name));
                }
                let best = out.join("best.json");
                let (finished, finished_train) = if report.acceptances > 0 {
                    (mse(&best, &held)?, mse(&best, &train)?)
                } else {
                    (opening, opening_train)
                };
                let t = totals.entry(index).or_default();
                t.runs += 1;
                t.zero_win_runs += u64::from(report.acceptances == 0);
                t.evaluations += report.candidates_full_scored;
                t.wins += report.acceptances;
                t.gain += report.cumulative_improvement.unwrap_or(0.0);
                t.wall_ms += report.wall_ms;
                t.search_ms += report.search_ms;
                t.train_mse += opening_train - finished_train;
                t.held_out.push(opening - finished);
            }
        }
        println!("\n### {scenario}\n");
        println!(
            "| arm | runs | zero-win | full evaluations | wins | gain/run | gain/hour | wall s/run | search ms/run | train MSE drop/run | held-out MSE drop/run | held-out better than control |"
        );
        println!("|---|---|---|---|---|---|---|---|---|---|---|---|");
        for (index, t) in &totals {
            let n = t.runs as f64;
            let ahead = t
                .held_out
                .iter()
                .zip(&totals[&0].held_out)
                .filter(|(a, b)| a > b)
                .count();
            println!(
                "| {} | {} | {} | {} | {} | {:.3e} | {:.3e} | {:.2} | {:.1} | {:.3e} | {:.3e} | {} |",
                ARMS[*index].name,
                t.runs,
                t.zero_win_runs,
                t.evaluations,
                t.wins,
                t.gain / n,
                t.gain / (t.wall_ms as f64 / 3_600_000.0),
                t.wall_ms as f64 / n / 1000.0,
                t.search_ms as f64 / n,
                t.train_mse / n,
                t.held_out.iter().sum::<f64>() / n,
                if *index == 0 {
                    "—".into()
                } else {
                    format!("{ahead}/{}", t.runs)
                },
            );
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run(&Args::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("leaf shrinkage benchmark: {error}");
            ExitCode::FAILURE
        }
    }
}
