//! Enclosing-workload benchmark for the ranking and selection strategies
//! (Issue #190).
//!
//! Each section times one whole public strategy call per configuration on a
//! synthetic, fixed-seed fixture: `features` (`build_search_set` with
//! error-ranked feature selection), `linear` (`search_linear_stumps`),
//! `oblique` (`search_oblique`), `refine` (`search_refinements`) and `hidden`
//! (`append_hidden_columns`). The `full` section times the full search for one
//! output, stage by stage, on one fixed-seed corpus: `build_search_set`,
//! `append_hidden_columns`, the stump search, tree growth (`grow_tree` for
//! the unconstrained root plus each `tree_roots` root, as `run.rs` does when
//! `max_depth > 1`), `raw_sample`, `condition_pool` plus
//! `search_linear_stumps`, `search_oblique` and `search_refinements`.
//! Only public APIs that exist on the base branch are used, so the identical
//! file runs before and after a change. Fixture building
//! and per-run setup sit outside the timed region, and allocations are counted
//! for one extra timed-call-only run. Timings are indicative, depend on the
//! machine, and never gate CI.
//!
//! ```text
//! cargo run --release --example ranking_workload_bench -- --repeats 5
//! cargo run --release --example ranking_workload_bench -- --quick
//! cargo run --release --example ranking_workload_bench -- --raw
//! ```
//!
//! The toolchain is whatever `rustc -V` reports; the available parallelism is
//! printed at the top of the output.

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use clap::{Parser, ValueEnum};
use neat_ai_forests::bins::{BinBuildOptions, BinCache, build_bin_cache};
use neat_ai_forests::config::{FeatureSelection, ForestsConfig};
use neat_ai_forests::corpus::{CorpusInfo, corpus_info, write_bin_file};
use neat_ai_forests::graft::fixtures::{identity_creature, small_mlp};
use neat_ai_forests::graft::graft_patch;
use neat_ai_forests::hidden::append_hidden_columns;
use neat_ai_forests::histogram::{HistogramSet, SearchControls, search_stumps};
use neat_ai_forests::incumbent::Incumbent;
use neat_ai_forests::linear::{condition_pool, search_linear_stumps};
use neat_ai_forests::oblique::{ObliqueControls, search_oblique};
use neat_ai_forests::patch::{Condition, Node, Patch, Provenance};
use neat_ai_forests::refine::{ForestView, RefineControls, search_refinements};
use neat_ai_forests::residuals::{ResidualCache, compute_residuals};
use neat_ai_forests::strategies::{SearchSet, build_search_set, raw_sample};
use neat_ai_forests::tree::{TreeSearchControls, grow_tree, root_features};
use neat_core::training_data::TrainingDataConfig;
use rand::SeedableRng;
use rand::rngs::StdRng;

struct Counting;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
/// Set by `--raw`: append every timed sample (ms) to each row.
static RAW: AtomicBool = AtomicBool::new(false);

fn note_alloc(size: usize) {
    ALLOCS.fetch_add(1, Relaxed);
    BYTES.fetch_add(size, Relaxed);
    let live = LIVE.fetch_add(size, Relaxed) + size;
    PEAK.fetch_max(live, Relaxed);
}

// SAFETY: delegates every operation to `System` and only adds atomic counters.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note_alloc(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note_alloc(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        if new_size >= layout.size() {
            let grow = new_size - layout.size();
            BYTES.fetch_add(grow, Relaxed);
            let live = LIVE.fetch_add(grow, Relaxed) + grow;
            PEAK.fetch_max(live, Relaxed);
        } else {
            LIVE.fetch_sub(layout.size() - new_size, Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

#[derive(Clone, Copy, Default)]
struct AllocStats {
    allocs: usize,
    bytes: usize,
    peak_above: usize,
}

/// Run `f`, returning its value and its allocation statistics.
fn measure<T>(f: impl FnOnce() -> T) -> (T, AllocStats) {
    let a0 = ALLOCS.load(Relaxed);
    let b0 = BYTES.load(Relaxed);
    let live0 = LIVE.load(Relaxed);
    PEAK.store(live0, Relaxed);
    let value = f();
    let stats = AllocStats {
        allocs: ALLOCS.load(Relaxed) - a0,
        bytes: BYTES.load(Relaxed) - b0,
        peak_above: PEAK.load(Relaxed).saturating_sub(live0),
    };
    (value, stats)
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Section {
    All,
    Features,
    Linear,
    Oblique,
    Refine,
    Hidden,
    Full,
}

#[derive(Parser)]
#[command(about = "Ranking / selection enclosing-workload benchmark (Issue #190)")]
struct Cli {
    /// Timed repeats per configuration.
    #[arg(long, default_value_t = 5)]
    repeats: usize,
    /// Which section to run.
    #[arg(long, value_enum, default_value = "all")]
    section: Section,
    /// Reduced sweep and smaller fixtures.
    #[arg(long)]
    quick: bool,
    /// Append every timed sample, in ms, as a final column of each row.
    #[arg(long)]
    raw: bool,
}

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    /// Uniform in [-1, 1).
    fn unit(&mut self) -> f32 {
        self.next() as f32 / (1u64 << 30) as f32 - 1.0
    }
}

struct Summary {
    median: f64,
    min: f64,
    max: f64,
    rel_sd: f64,
}

fn summarise(samples: &[f64]) -> Summary {
    let mut s = samples.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len();
    let median = if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    };
    let mean = s.iter().sum::<f64>() / n as f64;
    let var = s.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64;
    Summary {
        median,
        min: s[0],
        max: s[n - 1],
        rel_sd: if mean > 0.0 { var.sqrt() / mean } else { 0.0 },
    }
}

fn fail(msg: &str) -> ! {
    eprintln!("FAIL: {msg}");
    std::process::exit(1);
}

/// Warm up once, time `repeats` runs of `run` (each on a fresh `setup()`
/// value, built outside the timed region), then count allocations on one more.
/// Prints one Markdown row.
fn bench<S, T>(
    repeats: usize,
    label: &str,
    mut setup: impl FnMut() -> S,
    mut run: impl FnMut(S) -> T,
    describe: impl Fn(&T) -> String,
) {
    let _ = run(setup());
    let mut times = Vec::with_capacity(repeats);
    let mut last = None;
    for _ in 0..repeats {
        let s = setup();
        let t = Instant::now();
        let r = run(s);
        times.push(t.elapsed().as_secs_f64() * 1e3);
        last = Some(r);
    }
    let s = setup();
    let (r, a) = measure(|| run(s));
    drop(r);
    let sm = summarise(&times);
    print!(
        "| {label} | {} | {:.2} | {:.2} | {:.2} | {:.1}% | {} | {} | {} |",
        last.as_ref().map(describe).unwrap_or_default(),
        sm.median,
        sm.min,
        sm.max,
        sm.rel_sd * 100.0,
        a.allocs,
        a.bytes,
        a.peak_above
    );
    print_raw(&times);
}

/// With `--raw`, finish the row with its samples; always end the line.
fn print_raw(times: &[f64]) {
    if RAW.load(Relaxed) {
        let v: Vec<String> = times.iter().map(|t| format!("{t:.4}")).collect();
        print!(" {} |", v.join(" "));
    }
    println!();
}

fn header(title: &str, cols: &str) {
    println!("## {title}\n");
    let raw = RAW.load(Relaxed);
    println!(
        "| {cols} | result | med ms | min ms | max ms | rsd | allocs | bytes | peak |{}",
        if raw { " samples ms |" } else { "" }
    );
    let n = cols.matches('|').count() + 1;
    println!(
        "|{}---|---|---|---|---|---|---|---|{}",
        "---|".repeat(n),
        if raw { "---|" } else { "" }
    );
}

/// A written corpus plus its bin cache.
struct Fixture {
    _tmp: tempfile::TempDir,
    corpus: CorpusInfo,
    bins: BinCache,
}

impl Fixture {
    fn dir(&self) -> &Path {
        self._tmp.path()
    }
    fn residuals(&self, creature: &neat_core::CreatureExport) -> ResidualCache {
        let inc = Incumbent::from_creature(creature.clone(), "bench").unwrap();
        compute_residuals(&inc, self.dir(), &self.corpus, 512, 1).unwrap()
    }
}

/// `records` rows of `features` uniform inputs; the target is a few planted
/// steps and a sign-flipped slope plus noise, so rankings are not degenerate.
fn fixture(records: usize, features: usize, bins: usize, seed: u64) -> Fixture {
    let mut rng = Lcg(seed);
    let recs: Vec<(Vec<f32>, Vec<f32>)> = (0..records)
        .map(|_| {
            let x: Vec<f32> = (0..features).map(|_| rng.unit()).collect();
            let at = |i: usize| x[i % features];
            let flip = if at(1) > 0.0 { at(2) } else { -at(2) };
            let step = if at(3) + at(4) > 0.3 { 0.4 } else { 0.0 };
            let y = at(0) + 0.5 * flip + step + 0.1 * rng.unit();
            (x, vec![y])
        })
        .collect();
    let tmp = tempfile::tempdir().unwrap();
    write_bin_file(&tmp.path().join("0.bin"), &recs).unwrap();
    let tcfg = TrainingDataConfig::new(features, 1);
    let corpus = corpus_info(tmp.path(), &tcfg).unwrap();
    let bins = build_bin_cache(
        tmp.path(),
        &tcfg,
        &corpus,
        &BinBuildOptions {
            bins,
            ..Default::default()
        },
    )
    .unwrap();
    Fixture {
        _tmp: tmp,
        corpus,
        bins,
    }
}

fn base_cfg() -> ForestsConfig {
    ForestsConfig {
        search_records: 0,
        min_leaf_records: 20.0,
        ..Default::default()
    }
}

fn keep_label(k: usize) -> String {
    if k == usize::MAX {
        "all".into()
    } else {
        k.to_string()
    }
}

/// An identity creature carrying a depth-3 tree with eight leaves on output 0.
fn tree_creature(features: usize) -> neat_core::CreatureExport {
    let tree = Node::Split {
        condition: Condition::axis(0, 0.0),
        left: Box::new(Node::Split {
            condition: Condition::axis(1, 0.0),
            left: Box::new(Node::stump(2, 0.0, 0.1, -0.1)),
            right: Box::new(Node::stump(3, 0.0, -0.2, 0.2)),
        }),
        right: Box::new(Node::Split {
            condition: Condition::axis(4, 0.0),
            left: Box::new(Node::stump(5, 0.0, 0.05, -0.05)),
            right: Box::new(Node::stump(6, 0.0, -0.1, 0.1)),
        }),
    };
    graft_patch(
        &identity_creature(features, 1),
        &Patch::new(0, tree, Provenance::default()),
    )
    .unwrap()
    .creature
}

fn features_section(cli: &Cli) {
    header(
        "Features: build_search_set, error-ranked",
        "features | records | fraction",
    );
    let counts: &[usize] = if cli.quick {
        &[8, 256]
    } else {
        &[8, 64, 256, 1024]
    };
    let records = if cli.quick { 1500 } else { 10_000 };
    for &features in counts {
        let fx = fixture(records, features, 32, 11);
        let res = fx.residuals(&identity_creature(features, 1));
        for fraction in [0.05, 0.5, 1.0] {
            let cfg = ForestsConfig {
                feature_selection: FeatureSelection::ErrorRanked,
                feature_fraction: fraction,
                ..base_cfg()
            };
            bench(
                cli.repeats,
                &format!("{features} | {records} | {fraction}"),
                || (),
                |()| build_search_set(&cfg, &fx.bins, &res, fx.dir(), 0, 1).unwrap(),
                |s: &SearchSet| format!("{} features kept", s.features()),
            );
        }
    }
    println!();
}

fn linear_section(cli: &Cli) {
    header(
        "Linear: search_linear_stumps",
        "features | records | pool | keep",
    );
    let (features, records) = if cli.quick { (16, 2000) } else { (32, 20_000) };
    let fx = fixture(records, features, 32, 21);
    let creature = identity_creature(features, 1);
    let res = fx.residuals(&creature);
    let cfg = base_cfg();
    let set = build_search_set(&cfg, &fx.bins, &res, fx.dir(), 0, 1).unwrap();
    let controls = cfg.search_controls();
    let hist = HistogramSet::from_source(&set.source, &set.bins_per_feature(&fx.bins)).unwrap();
    let stumps = search_stumps(&hist, &set.threshold(&fx.bins), &controls, "cpu");
    let pools: &[usize] = if cli.quick { &[4, 24] } else { &[4, 24, 96] };
    for &pool_size in pools {
        let mut rng = StdRng::seed_from_u64(3);
        let pool = condition_pool(&stumps, &[], &set, &fx.bins, pool_size, &mut rng);
        for keep in [1usize, 8, usize::MAX] {
            bench(
                cli.repeats,
                &format!(
                    "{features} | {records} | {} (asked {pool_size}) | {}",
                    pool.len(),
                    keep_label(keep)
                ),
                || (),
                |()| {
                    search_linear_stumps(&set, &fx.bins, &pool, &controls, features, 1, keep)
                        .unwrap()
                },
                |v| format!("{} stumps", v.len()),
            );
        }
    }
    println!();
}

fn oblique_section(cli: &Cli) {
    header(
        "Oblique: search_oblique",
        "features | records | combos | count",
    );
    let (features, records) = if cli.quick { (12, 2000) } else { (16, 20_000) };
    let fx = fixture(records, features, 32, 31);
    let creature = identity_creature(features, 1);
    let res = fx.residuals(&creature);
    let cfg = base_cfg();
    let set = build_search_set(&cfg, &fx.bins, &res, fx.dir(), 0, 1).unwrap();
    let cols: Vec<usize> = (0..features).collect();
    let sample = raw_sample(&set, &cols, fx.dir(), &fx.bins, 1, 512).unwrap();
    let scales = vec![0.6f32; features];
    let combos: &[usize] = if cli.quick { &[8, 64] } else { &[8, 64, 256] };
    for &random_combos in combos {
        for count in [1usize, 4, usize::MAX] {
            let controls = ObliqueControls {
                stump: SearchControls {
                    min_leaf_records: 20.0,
                    ..Default::default()
                },
                count,
                random_combos,
                jitter_rounds: 2,
                max_terms: 3,
                factor: 0.05,
            };
            bench(
                cli.repeats,
                &format!(
                    "{features} | {records} | {random_combos} | {}",
                    keep_label(count)
                ),
                || StdRng::seed_from_u64(7),
                |mut rng| search_oblique(&sample, &scales, &controls, Some(0), &mut rng),
                |v| format!("{} candidates", v.len()),
            );
        }
    }
    println!();
}

fn refine_section(cli: &Cli) {
    header(
        "Refine: search_refinements",
        "features | records | tree leaves | leaf cap",
    );
    let (features, records) = if cli.quick { (8, 3000) } else { (8, 30_000) };
    let fx = fixture(records, features, 16, 41);
    let creature = tree_creature(features);
    let res = fx.residuals(&creature);
    let cfg = base_cfg();
    let set = build_search_set(&cfg, &fx.bins, &res, fx.dir(), 0, 1).unwrap();
    let view = ForestView::read(&creature, 0).unwrap();
    for leaves in [1usize, 4, usize::MAX] {
        let controls = RefineControls {
            leaves,
            max_total_depth: 6,
            max_depth: 2,
            stump: cfg.search_controls(),
            growth: cfg.growth,
            threads: 1,
        };
        bench(
            cli.repeats,
            &format!(
                "{features} | {records} | {} | {}",
                view.leaves.len(),
                keep_label(leaves)
            ),
            || (),
            |()| {
                search_refinements(&view, &set, None, &fx.bins, fx.dir(), 1, 512, &controls)
                    .unwrap()
            },
            |o| {
                format!(
                    "{} searched, {} discoveries",
                    o.searched,
                    o.discoveries.len()
                )
            },
        );
    }
    println!();
}

fn hidden_section(cli: &Cli) {
    header(
        "Hidden: append_hidden_columns",
        "inputs | records | hidden neurons | max",
    );
    let (features, records) = if cli.quick { (6, 3000) } else { (6, 40_000) };
    let fx = fixture(records, features, 32, 51);
    let creature = small_mlp(features);
    let res = fx.residuals(&creature);
    let cfg = base_cfg();
    let set = build_search_set(&cfg, &fx.bins, &res, fx.dir(), 0, 1).unwrap();
    for max in [1usize, 2, usize::MAX] {
        bench(
            cli.repeats,
            &format!("{features} | {records} | 3 | {}", keep_label(max)),
            || (set.clone(), fx.bins.clone()),
            |(mut s, mut b)| {
                let h = append_hidden_columns(&mut s, &mut b, &creature, 0, fx.dir(), 512, max, 32)
                    .unwrap();
                (h.uuids.len(), s, b)
            },
            |(n, _, _)| format!("{n} columns"),
        );
    }
    println!();
}

/// Condition-pool cap (and keep) for the full-search linear stage.
const LINEAR_POOL: usize = 24;

fn full_section(cli: &Cli) {
    println!("## Full: full search for one output, stage by stage\n");
    let raw = RAW.load(Relaxed);
    println!(
        "| features | records | kept | build_search_set ms | append_hidden_columns ms | stumps ms | grow_tree (1 + tree_roots roots) ms | raw_sample ms | condition_pool + search_linear_stumps ms | search_oblique ms | search_refinements ms | total med ms | total min ms | total max ms | rsd |{}",
        if raw { " total samples ms |" } else { "" }
    );
    println!(
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|{}",
        if raw { "---|" } else { "" }
    );
    let counts: &[usize] = if cli.quick { &[16, 64] } else { &[16, 64, 256] };
    let records = if cli.quick { 1500 } else { 10_000 };
    for &features in counts {
        let fx = fixture(records, features, 32, 61);
        let cfg = ForestsConfig {
            feature_selection: FeatureSelection::ErrorRanked,
            feature_fraction: 0.25,
            ..base_cfg()
        };
        let controls = cfg.search_controls();
        // Per-stage fixtures: each stage needs its own creature's residuals.
        let res = fx.residuals(&identity_creature(features, 1));
        let mlp = small_mlp(features);
        let mlp_set =
            build_search_set(&cfg, &fx.bins, &fx.residuals(&mlp), fx.dir(), 0, 1).unwrap();
        let tree = tree_creature(features);
        let tree_set =
            build_search_set(&cfg, &fx.bins, &fx.residuals(&tree), fx.dir(), 0, 1).unwrap();
        let view = ForestView::read(&tree, 0).unwrap();
        let refine_controls = RefineControls {
            leaves: 4,
            max_total_depth: 6,
            max_depth: 2,
            stump: controls.clone(),
            growth: cfg.growth,
            threads: 1,
        };
        let oblique_controls = ObliqueControls {
            stump: SearchControls {
                min_leaf_records: 20.0,
                ..Default::default()
            },
            count: 4,
            random_combos: 16,
            jitter_rounds: 2,
            max_terms: 3,
            factor: 0.05,
        };
        let tree_controls = TreeSearchControls {
            stump: controls.clone(),
            max_depth: cfg.max_depth,
            growth: cfg.growth,
        };
        let mut kept = 0;
        let mut iteration = || {
            let (mut hs, mut hb) = (mlp_set.clone(), fx.bins.clone());
            let mut rng = StdRng::seed_from_u64(7);
            let mut stages = [0f64; 8];
            let t = Instant::now();
            let set = build_search_set(&cfg, &fx.bins, &res, fx.dir(), 0, 1).unwrap();
            stages[0] = t.elapsed().as_secs_f64() * 1e3;
            kept = set.features();
            let t = Instant::now();
            let h = append_hidden_columns(&mut hs, &mut hb, &mlp, 0, fx.dir(), 512, 8, 32).unwrap();
            stages[1] = t.elapsed().as_secs_f64() * 1e3;
            std::hint::black_box((&h, &hs, &hb));
            let t = Instant::now();
            let bins_per_feature = set.bins_per_feature(&fx.bins);
            let hist = HistogramSet::from_source(&set.source, &bins_per_feature).unwrap();
            let threshold = set.threshold(&fx.bins);
            let stumps = search_stumps(&hist, &threshold, &controls, "cpu");
            stages[2] = t.elapsed().as_secs_f64() * 1e3;
            std::hint::black_box(&stumps);
            // Tree growth as `run.rs` does by default (`max_depth > 1`).
            let t = Instant::now();
            let mut roots: Vec<Option<(usize, usize)>> = vec![None];
            roots.extend(root_features(&stumps, cfg.tree_roots).into_iter().map(Some));
            let mut grown = Vec::new();
            for root in roots {
                grown.push(
                    grow_tree(
                        &set.source,
                        &bins_per_feature,
                        &threshold,
                        &|f| set.feature_map[f],
                        &tree_controls,
                        root,
                    )
                    .unwrap(),
                );
            }
            stages[3] = t.elapsed().as_secs_f64() * 1e3;
            std::hint::black_box(&grown);
            let t = Instant::now();
            let sample = raw_sample(&set, &set.feature_map, fx.dir(), &fx.bins, 1, 512).unwrap();
            stages[4] = t.elapsed().as_secs_f64() * 1e3;
            // Production shape: keep equals the pool cap.
            let t = Instant::now();
            let pool = condition_pool(&stumps, &[], &set, &fx.bins, LINEAR_POOL, &mut rng);
            let linear = search_linear_stumps(
                &set,
                &fx.bins,
                &pool,
                &controls,
                set.features(),
                1,
                LINEAR_POOL,
            )
            .unwrap();
            stages[5] = t.elapsed().as_secs_f64() * 1e3;
            std::hint::black_box(&linear);
            let scales = vec![0.6f32; set.feature_map.len()];
            let t = Instant::now();
            let cands = search_oblique(&sample, &scales, &oblique_controls, Some(0), &mut rng);
            stages[6] = t.elapsed().as_secs_f64() * 1e3;
            std::hint::black_box(&cands);
            let t = Instant::now();
            let out = search_refinements(
                &view,
                &tree_set,
                None,
                &fx.bins,
                fx.dir(),
                1,
                512,
                &refine_controls,
            )
            .unwrap();
            stages[7] = t.elapsed().as_secs_f64() * 1e3;
            std::hint::black_box(&out);
            stages
        };
        let _ = iteration();
        let runs: Vec<[f64; 8]> = (0..cli.repeats).map(|_| iteration()).collect();
        let med = |i: usize| summarise(&runs.iter().map(|r| r[i]).collect::<Vec<_>>()).median;
        let totals: Vec<f64> = runs.iter().map(|r| r.iter().sum()).collect();
        let sm = summarise(&totals);
        print!(
            "| {features} | {records} | {kept} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.1}% |",
            med(0),
            med(1),
            med(2),
            med(3),
            med(4),
            med(5),
            med(6),
            med(7),
            sm.median,
            sm.min,
            sm.max,
            sm.rel_sd * 100.0
        );
        print_raw(&totals);
    }
    println!();
}

fn main() {
    let cli = Cli::parse();
    if cli.repeats == 0 {
        fail("--repeats must be at least 1");
    }
    RAW.store(cli.raw, Relaxed);
    let cores = std::thread::available_parallelism().map_or(0, |n| n.get());
    println!("# Ranking / selection workload benchmark (Issue #190)\n");
    println!(
        "Available parallelism: {cores}. Toolchain: see `rustc -V`. Repeats: {}{}. Timings are indicative and never gate CI.\n",
        cli.repeats,
        if cli.quick { " (quick)" } else { "" }
    );
    let run = |s: Section| matches!(cli.section, Section::All) || cli.section == s;
    if run(Section::Features) {
        features_section(&cli);
    }
    if run(Section::Linear) {
        linear_section(&cli);
    }
    if run(Section::Oblique) {
        oblique_section(&cli);
    }
    if run(Section::Refine) {
        refine_section(&cli);
    }
    if run(Section::Hidden) {
        hidden_section(&cli);
    }
    if run(Section::Full) {
        full_section(&cli);
    }
}
