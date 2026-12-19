//! Selection-versus-sort benchmark for `search_stumps` (Issue #189).
//!
//! Three sections: `operation` (live `search_stumps` against the frozen
//! pre-change reference on synthetic histograms), `workload` (histogram build
//! plus search on a `MemorySource`) and `tree` (repeated `grow_tree`, which only
//! sees the live search, so before/after comes from running this example on the
//! base commit). Timings are indicative and nothing gates on them; the only
//! hard failure is the new and old outputs differing.
//!
//! Run with `cargo run --release --example stump_select_bench -- --repeats 5`.
//!
//! ```text
//! cargo run --release --example stump_select_bench -- --repeats 5
//! ```

use std::alloc::{GlobalAlloc, Layout, System};
use std::cmp::Ordering;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use clap::{Parser, ValueEnum};
use neat_ai_forests::bins::quantile_edges;
use neat_ai_forests::config::GrowthPolicy;
use neat_ai_forests::histogram::{
    BinnedChunk, FeatureHistogram, HistogramSet, MemorySource, SearchControls, StumpCandidate,
    StumpKind, rank_order, search_stumps,
};
use neat_ai_forests::tree::{TreeSearchControls, grow_tree};

#[path = "support/search_stumps_reference.rs"]
mod reference;

// Keep the reference's `use super::{..}` imports referenced from the root.
#[allow(dead_code)]
fn _root_imports(a: &StumpCandidate, b: &StumpCandidate) -> Ordering {
    rank_order(a, b)
}

struct Counting;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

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
    Operation,
    Workload,
    Tree,
}

#[derive(Parser)]
#[command(about = "search_stumps selection benchmark (Issue #189)")]
struct Cli {
    /// Timed repeats per configuration.
    #[arg(long, default_value_t = 5)]
    repeats: usize,
    /// Which section to run.
    #[arg(long, value_enum, default_value = "all")]
    section: Section,
    /// Reduced sweep: features {8, 256}, bins {16, 256}.
    #[arg(long)]
    quick: bool,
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
    fn unit(&mut self) -> f64 {
        self.next() as f64 / (1u64 << 31) as f64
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

fn synthetic_set(features: usize, bins: usize, rng: &mut Lcg) -> HistogramSet {
    let mut total_count = 0.0;
    let mut total_sum = 0.0;
    let mut total_sum_sq = 0.0;
    let mut hists = Vec::with_capacity(features);
    for f in 0..features {
        let mut h = FeatureHistogram::new(bins);
        for b in 0..bins {
            // Roughly one bin in seven is empty.
            let count = if rng.next().is_multiple_of(7) {
                0.0
            } else {
                (1 + rng.next() % 40) as f64
            };
            let mean = rng.unit() - 0.5;
            let var = 0.05 + rng.unit() * 0.2;
            h.count[b] = count;
            h.sum[b] = count * mean;
            h.sum_sq[b] = count * (mean * mean + var);
        }
        if f == 0 {
            total_count = h.count.iter().sum();
            total_sum = h.sum.iter().sum();
            total_sum_sq = h.sum_sq.iter().sum();
        }
        hists.push(h);
    }
    HistogramSet {
        features: hists,
        records: total_count as u64,
        total_sum_sq,
        total_sum,
        total_count,
    }
}

fn same(a: &[StumpCandidate], b: &[StumpCandidate]) -> bool {
    a == b
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.gain.to_bits() == y.gain.to_bits())
}

fn fail(msg: &str) -> ! {
    eprintln!("FAIL: {msg}");
    std::process::exit(1);
}

fn kinds_label(k: &[StumpKind]) -> &'static str {
    match k {
        [StumpKind::LeftOnly] => "left",
        [StumpKind::RightOnly] => "right",
        [StumpKind::TwoLeaf] => "two-leaf",
        _ => "all",
    }
}

fn operation(cli: &Cli) {
    let (feature_set, bin_set): (&[usize], &[usize]) = if cli.quick {
        (&[8, 256], &[16, 256])
    } else {
        (&[8, 64, 256, 1024], &[16, 64, 256])
    };
    let kind_sets: [Vec<StumpKind>; 4] = [
        vec![StumpKind::LeftOnly],
        vec![StumpKind::RightOnly],
        vec![StumpKind::TwoLeaf],
        StumpKind::ALL.to_vec(),
    ];
    let thresholds = |_: usize, b: usize| Some(b as f32);
    println!("## Operation: search_stumps old (sort) vs new (select)\n");
    println!(
        "| features | bins | kinds | per-feat | top_k | n | old med us | new med us | speed-up | old rsd | new rsd | old allocs | new allocs | old bytes | new bytes | old peak | new peak |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    let mut rng = Lcg(0x1234_5678_9abc_def0);
    for &features in feature_set {
        for &bins in bin_set {
            let set = synthetic_set(features, bins, &mut rng);
            for kinds in &kind_sets {
                for max_per_feature in [0usize, 2] {
                    let mut c = SearchControls {
                        min_leaf_records: 5.0,
                        kinds: kinds.clone(),
                        top_k: usize::MAX,
                        max_per_feature,
                        ..Default::default()
                    };
                    let n = reference::search_stumps(&set, &thresholds, &c, "cpu").len();
                    if n < 2 {
                        continue;
                    }
                    for (label, top_k) in [("32", 32usize), ("n-1", n - 1)] {
                        c.top_k = top_k;
                        let mut old_t = Vec::new();
                        let mut new_t = Vec::new();
                        let _ = reference::search_stumps(&set, &thresholds, &c, "cpu");
                        let _ = search_stumps(&set, &thresholds, &c, "cpu");
                        let mut run_old = || {
                            let t = Instant::now();
                            let r = reference::search_stumps(&set, &thresholds, &c, "cpu");
                            old_t.push(t.elapsed().as_secs_f64() * 1e6);
                            r
                        };
                        let mut last_old = Vec::new();
                        let mut last_new = Vec::new();
                        for rep in 0..cli.repeats {
                            let mut do_new = || {
                                let t = Instant::now();
                                let r = search_stumps(&set, &thresholds, &c, "cpu");
                                new_t.push(t.elapsed().as_secs_f64() * 1e6);
                                r
                            };
                            if rep % 2 == 0 {
                                last_old = run_old();
                                last_new = do_new();
                            } else {
                                last_new = do_new();
                                last_old = run_old();
                            }
                        }
                        if !same(&last_old, &last_new) {
                            fail(&format!(
                                "outputs differ: features {features} bins {bins} kinds {} per-feature {max_per_feature} top_k {top_k}",
                                kinds_label(kinds)
                            ));
                        }
                        let (_, oa) =
                            measure(|| reference::search_stumps(&set, &thresholds, &c, "cpu"));
                        let (_, na) = measure(|| search_stumps(&set, &thresholds, &c, "cpu"));
                        let o = summarise(&old_t);
                        let nw = summarise(&new_t);
                        println!(
                            "| {features} | {bins} | {} | {max_per_feature} | {label} | {n} | {:.1} | {:.1} | {:.2}x | {:.1}% | {:.1}% | {} | {} | {} | {} | {} | {} |",
                            kinds_label(kinds),
                            o.median,
                            nw.median,
                            o.median / nw.median,
                            o.rel_sd * 100.0,
                            nw.rel_sd * 100.0,
                            oa.allocs,
                            na.allocs,
                            oa.bytes,
                            na.bytes,
                            oa.peak_above,
                            na.peak_above
                        );
                    }
                }
            }
        }
    }
    println!();
}

fn synthetic_source(records: usize, features: usize, bins: usize) -> MemorySource {
    let mut rng = Lcg(42);
    let chunk = 8192usize;
    let mut chunks = Vec::new();
    let mut done = 0;
    while done < records {
        let n = chunk.min(records - done);
        let mut b = Vec::with_capacity(n * features);
        let mut r = Vec::with_capacity(n);
        for _ in 0..n {
            for _ in 0..features {
                b.push((rng.next() % bins as u32) as u8);
            }
            let signal = if b[b.len() - features + 3] as usize > bins / 2 {
                0.05
            } else {
                0.0
            };
            r.push((rng.unit() as f32 - 0.5) * 0.2 + signal);
        }
        chunks.push(BinnedChunk {
            records: n,
            features,
            bins: b,
            residual: r,
            weight: None,
            first_index: done as u64,
        });
        done += n;
    }
    MemorySource {
        chunks,
        label: "bench".into(),
    }
}

fn workload(cli: &Cli) {
    println!("## Workload: from_source + search_stumps, old vs new\n");
    println!(
        "| records | features | bins | per-feat | top_k | old med ms | old min | old max | old rsd | new med ms | new min | new max | new rsd | speed-up |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    let thresholds = |_: usize, b: usize| Some(b as f32);
    let records = 50_000;
    let bins = 64;
    let feature_set: &[usize] = if cli.quick { &[64] } else { &[64, 256] };
    for &features in feature_set {
        let src = synthetic_source(records, features, bins);
        let per_feature = vec![bins; features];
        for max_per_feature in [0usize, 2] {
            let c = SearchControls {
                min_leaf_records: 50.0,
                top_k: 32,
                max_per_feature,
                ..Default::default()
            };
            let mut old_t = Vec::new();
            let mut new_t = Vec::new();
            let mut outs = (Vec::new(), Vec::new());
            for rep in 0..cli.repeats {
                let mut run = |old: bool| {
                    let t = Instant::now();
                    let set = HistogramSet::from_source(&src, &per_feature).unwrap();
                    let r = if old {
                        reference::search_stumps(&set, &thresholds, &c, "cpu")
                    } else {
                        search_stumps(&set, &thresholds, &c, "cpu")
                    };
                    let ms = t.elapsed().as_secs_f64() * 1e3;
                    if old {
                        old_t.push(ms);
                        outs.0 = r;
                    } else {
                        new_t.push(ms);
                        outs.1 = r;
                    }
                };
                if rep % 2 == 0 {
                    run(true);
                    run(false);
                } else {
                    run(false);
                    run(true);
                }
            }
            if !same(&outs.0, &outs.1) {
                fail(&format!(
                    "workload outputs differ: features {features} per-feature {max_per_feature}"
                ));
            }
            let o = summarise(&old_t);
            let n = summarise(&new_t);
            println!(
                "| {records} | {features} | {bins} | {max_per_feature} | 32 | {:.2} | {:.2} | {:.2} | {:.1}% | {:.2} | {:.2} | {:.2} | {:.1}% | {:.3}x |",
                o.median,
                o.min,
                o.max,
                o.rel_sd * 100.0,
                n.median,
                n.min,
                n.max,
                n.rel_sd * 100.0,
                o.median / n.median
            );
        }
    }
    println!();
}

fn tree(cli: &Cli) {
    let records = 50_000usize;
    let features = 64usize;
    let roots = 4usize;
    let mut rng = Lcg(42);
    let mut values = vec![0f32; records * features];
    for v in values.iter_mut() {
        *v = rng.unit() as f32 * 2.0 - 1.0;
    }
    let signal = roots + 2;
    let mut residual = vec![0f32; records];
    for (r, res) in residual.iter_mut().enumerate() {
        let row = &values[r * features..(r + 1) * features];
        let mut v = rng.unit() as f32 * 0.05;
        for (k, x) in row.iter().take(signal).enumerate() {
            if *x > 0.0 {
                v += 0.6 / (k + 1) as f32;
            }
        }
        *res = v;
    }
    let mut edges = Vec::with_capacity(features);
    for f in 0..features {
        let mut col: Vec<f32> = (0..records).map(|r| values[r * features + f]).collect();
        edges.push(quantile_edges(&mut col, 64));
    }
    let mut bins = vec![0u8; records * features];
    for r in 0..records {
        for f in 0..features {
            bins[r * features + f] =
                edges[f].partition_point(|&e| e <= values[r * features + f]) as u8;
        }
    }
    let per_feature: Vec<usize> = edges.iter().map(|e| e.len() + 1).collect();
    let src = MemorySource {
        chunks: bins
            .chunks(8192 * features)
            .enumerate()
            .map(|(i, b)| BinnedChunk {
                records: b.len() / features,
                features,
                bins: b.to_vec(),
                residual: residual[i * 8192..(i * 8192 + b.len() / features)].to_vec(),
                weight: None,
                first_index: (i * 8192) as u64,
            })
            .collect(),
        label: "bench".into(),
    };
    let controls = TreeSearchControls {
        stump: SearchControls {
            min_leaf_records: 50.0,
            top_k: usize::MAX,
            ..Default::default()
        },
        max_depth: 3,
        growth: GrowthPolicy::BestFirst,
    };
    let run = || {
        let mut grown = 0;
        for root in std::iter::once(None).chain((0..roots).map(|f| Some((f, 31)))) {
            grown += grow_tree(
                &src,
                &per_feature,
                &|f, b| edges[f].get(b).copied(),
                &|f| f,
                &controls,
                root,
            )
            .unwrap()
            .len();
        }
        grown
    };
    println!("## Tree: grow_tree (live search only)\n");
    println!(
        "| records | features | bins | roots | trees | med ms | min ms | max ms | rsd | allocs | bytes | peak |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|");
    let _ = run();
    let mut times = Vec::new();
    let mut trees = 0;
    for _ in 0..cli.repeats {
        let t = Instant::now();
        trees = run();
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let (_, a) = measure(run);
    let s = summarise(&times);
    println!(
        "| {records} | {features} | 64 | None+{roots} | {trees} | {:.1} | {:.1} | {:.1} | {:.1}% | {} | {} | {} |\n",
        s.median,
        s.min,
        s.max,
        s.rel_sd * 100.0,
        a.allocs,
        a.bytes,
        a.peak_above
    );
}

fn main() {
    let cli = Cli::parse();
    if cli.repeats == 0 {
        fail("--repeats must be at least 1");
    }
    if matches!(cli.section, Section::All | Section::Operation) {
        operation(&cli);
    }
    if matches!(cli.section, Section::All | Section::Workload) {
        workload(&cli);
    }
    if matches!(cli.section, Section::All | Section::Tree) {
        tree(&cli);
    }
}
