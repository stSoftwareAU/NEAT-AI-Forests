//! Operation-level benchmark for the four Issue #190 ranking sites.
//!
//! Each live `#[doc(hidden)]` function (`error_ranked_selection`,
//! `rank_hidden_columns`, `rank_leaves`, `rank_by_gain`)
//! is timed against the frozen pre-change sort-then-truncate reference in
//! `support/ranking_reference.rs` on synthetic fixed-seed inputs, across pool
//! sizes and keep ratios, with tied scores throughout. Timings are indicative
//! and nothing gates on them; the only hard failure is a live output that
//! differs from the reference (floats compared as bits). The leaf arms both
//! compute each leaf's spread from per-leaf sums inside the comparator, as
//! `search_refinements` does.
//!
//! Timing: each sample runs a batch of calls on inputs cloned before the timer
//! starts, so clone cost is excluded for both arms; dropping each result is
//! inside the timer for both arms. Old and new samples are interleaved ABBA.
//! Allocation figures come from one extra untimed call per arm on a fresh
//! clone, and the peak is bytes above the live bytes at call start.
//!
//! ```text
//! cargo run --release --example ranking_select_bench -- --repeats 5
//! cargo run --release --example ranking_select_bench -- --quick
//! ```

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use clap::{Parser, ValueEnum};
use neat_ai_forests::hidden::rank_hidden_columns;
use neat_ai_forests::oblique::ObliqueCandidate;
use neat_ai_forests::oblique::rank_by_gain;
use neat_ai_forests::patch::{Condition, Node, Term};
use neat_ai_forests::refine::rank_leaves;
use neat_ai_forests::strategies::error_ranked_selection;

#[path = "support/ranking_reference.rs"]
mod reference;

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
    Features,
    Hidden,
    Leaves,
    Oblique,
}

#[derive(Parser)]
#[command(about = "Ranking selection operation benchmark (Issue #190)")]
struct Cli {
    /// Timed repeats per configuration.
    #[arg(long, default_value_t = 5)]
    repeats: usize,
    /// Which ranking path to run.
    #[arg(long, value_enum, default_value = "all")]
    section: Section,
    /// Reduced sweep: pool sizes {8, 512} (features {8, 256}).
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
    /// A score where roughly a third of draws land on one of four shared
    /// levels, so ties are common.
    fn score(&mut self) -> f64 {
        if self.next().is_multiple_of(3) {
            (self.next() % 4) as f64 * 0.25
        } else {
            self.unit()
        }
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

/// Keep counts to try for a pool of `n`: 1, about 5%, about 50%, `n - 1`, `n`
/// and (when the function truncates rather than slices) an oversized cap.
fn keeps(n: usize, oversized: bool) -> Vec<usize> {
    let mut k = vec![
        1,
        (n / 20).max(1),
        (n / 2).max(1),
        n.saturating_sub(1).max(1),
        n,
    ];
    if oversized {
        k.push(n * 2);
    }
    k.sort_unstable();
    k.dedup();
    k
}

/// Calls per timed sample, so a sample is well above timer resolution.
fn batch_for(n: usize) -> usize {
    (400_000 / n.max(1)).clamp(8, 4000)
}

fn print_header(title: &str) {
    println!("## {title}\n");
    println!(
        "| n | keep | batch | old med us/call | new med us/call | speed-up | old min | old max | new min | new max | old rsd | new rsd | old allocs | new allocs | old bytes | new bytes | old peak | new peak |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
}

/// Check old against new, time both ABBA, and print one table row.
fn row<I: Clone, O>(
    cli: &Cli,
    (label, n, keep): (&str, usize, usize),
    input: &I,
    old: impl Fn(I) -> O,
    new: impl Fn(I) -> O,
    same: impl Fn(&O, &O) -> bool,
) {
    if !same(&old(input.clone()), &new(input.clone())) {
        fail(&format!("outputs differ: {label} n {n} keep {keep}"));
    }
    let batch = batch_for(n);
    let time = |f: &dyn Fn(I) -> O| -> f64 {
        let inputs: Vec<I> = (0..batch).map(|_| input.clone()).collect();
        let t = Instant::now();
        for x in inputs {
            black_box(f(x));
        }
        t.elapsed().as_secs_f64() * 1e6 / batch as f64
    };
    let _ = (time(&old), time(&new));
    let mut old_t = Vec::new();
    let mut new_t = Vec::new();
    for rep in 0..cli.repeats {
        if rep % 2 == 0 {
            old_t.push(time(&old));
            new_t.push(time(&new));
        } else {
            new_t.push(time(&new));
            old_t.push(time(&old));
        }
    }
    let x = input.clone();
    let (_, oa) = measure(|| old(x));
    let x = input.clone();
    let (_, na) = measure(|| new(x));
    let o = summarise(&old_t);
    let nw = summarise(&new_t);
    println!(
        "| {n} | {keep} | {batch} | {:.3} | {:.3} | {:.2}x | {:.3} | {:.3} | {:.3} | {:.3} | {:.1}% | {:.1}% | {} | {} | {} | {} | {} | {} |",
        o.median,
        nw.median,
        o.median / nw.median,
        o.min,
        o.max,
        nw.min,
        nw.max,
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

fn sizes(cli: &Cli, wide: &[usize]) -> Vec<usize> {
    if cli.quick {
        vec![8, 512]
    } else {
        wide.to_vec()
    }
}

fn features(cli: &Cli) {
    let ns: Vec<usize> = if cli.quick {
        vec![8, 256]
    } else {
        vec![4, 8, 64, 256, 1024]
    };
    print_header("error_ranked_selection (feature count n, keep <= n)");
    let mut rng = Lcg(0x1234_5678_9abc_def0);
    for n in ns {
        let scored: Vec<(f64, usize)> = (0..n).map(|i| (rng.score(), i)).collect();
        for keep in keeps(n, false) {
            row(
                cli,
                ("features", n, keep),
                &scored,
                |s| reference::error_ranked_selection(s, keep),
                |s| error_ranked_selection(s, keep),
                |a, b| a == b,
            );
        }
    }
    println!();
}

type HiddenRow = (f64, usize, Vec<f32>);

fn hidden(cli: &Cli) {
    print_header("rank_hidden_columns (eligible n, cap max)");
    let mut rng = Lcg(0x0bad_cafe_1234_5678);
    for n in sizes(cli, &[4, 8, 64, 512, 4096]) {
        // Some UUIDs repeat, so the index tiebreak decides those ranks.
        let eligible: Vec<(usize, String)> = (0..n)
            .map(|i| (i, format!("{:08x}", rng.next() % (n as u32 / 2 + 1))))
            .collect();
        let ranked: Vec<HiddenRow> = (0..n)
            .map(|k| (rng.score(), k, vec![rng.unit() as f32; 8]))
            .collect();
        for max in keeps(n, true) {
            row(
                cli,
                ("hidden", n, max),
                &ranked,
                |mut r| {
                    reference::rank_hidden_columns(&mut r, &eligible, max);
                    r
                },
                |mut r| {
                    rank_hidden_columns(&mut r, &eligible, max);
                    r
                },
                |a: &Vec<HiddenRow>, b: &Vec<HiddenRow>| {
                    a == b && a.iter().zip(b).all(|(x, y)| x.0.to_bits() == y.0.to_bits())
                },
            );
        }
    }
    println!();
}

/// Per-leaf residual sums, as `LeafStats` keeps them.
struct LeafStat {
    weight: f64,
    sum: f64,
    sum_sq: f64,
}

fn leaves(cli: &Cli) {
    print_header("rank_leaves (leaf count n, cap leaves)");
    let mut rng = Lcg(0x5eed_5eed_0000_0001);
    for n in sizes(cli, &[4, 8, 64, 512, 4096]) {
        let stats: Vec<LeafStat> = (0..n)
            .map(|_| LeafStat {
                weight: rng.score() * 8.0,
                sum: rng.score(),
                sum_sq: rng.score(),
            })
            .collect();
        let owned: Vec<String> = (0..n)
            .map(|_| format!("{:08x}", rng.next() % (n as u32 / 2 + 1)))
            .collect();
        let ranked: Vec<usize> = (0..n).collect();
        // `LeafStats::spread`, computed inline in both arms.
        let spread = |x: usize| {
            let s = &stats[x];
            if s.weight <= 0.0 {
                0.0
            } else {
                s.sum_sq - s.sum * s.sum / s.weight
            }
        };
        for cap in keeps(n, true) {
            row(
                cli,
                ("leaves", n, cap),
                &ranked,
                |mut r| {
                    reference::rank_leaves(&mut r, cap, spread, |x| owned[x].as_str());
                    r
                },
                |mut r| {
                    rank_leaves(&mut r, cap, spread, |x| owned[x].as_str());
                    r
                },
                |a, b| a == b,
            );
        }
    }
    println!();
}

fn oblique(cli: &Cli) {
    print_header("rank_by_gain (candidate count n, keep k)");
    let mut rng = Lcg(0x0b11_0b11_0000_0003);
    for n in sizes(cli, &[4, 8, 64, 512, 4096]) {
        let found: Vec<ObliqueCandidate> = (0..n)
            .map(|i| ObliqueCandidate {
                root: Node::Split {
                    condition: Condition {
                        terms: vec![Term::input(1, 0.5), Term::input(2, -0.5)],
                        threshold: rng.unit() as f32,
                    },
                    left: Box::new(Node::leaf(0.1)),
                    right: Box::new(Node::leaf(-0.1)),
                },
                gain: rng.score(),
                affected_records: i as f64,
                total_records: 100.0,
                // The generation index, so a reordering of ties is detected.
                origin: format!("random-sparse-{i}"),
            })
            .collect();
        for k in keeps(n, true) {
            row(
                cli,
                ("oblique", n, k),
                &found,
                |f| reference::rank_by_gain(f, k),
                |f| rank_by_gain(f, k),
                |a: &Vec<ObliqueCandidate>, b: &Vec<ObliqueCandidate>| {
                    a == b
                        && a.iter()
                            .zip(b)
                            .all(|(x, y)| x.gain.to_bits() == y.gain.to_bits())
                },
            );
        }
    }
    println!();
}

fn main() {
    let cli = Cli::parse();
    if cli.repeats == 0 {
        fail("--repeats must be at least 1");
    }
    println!("# Ranking selection operation benchmark (Issue #190)\n");
    println!(
        "Repeats: {}. Old is the frozen sort-then-truncate reference, new is the live function. Times are microseconds per call; peaks are bytes above the live bytes at call start. Timings are indicative and never gate CI.\n",
        cli.repeats
    );
    let all = cli.section == Section::All;
    if all || cli.section == Section::Features {
        features(&cli);
    }
    if all || cli.section == Section::Hidden {
        hidden(&cli);
    }
    if all || cli.section == Section::Leaves {
        leaves(&cli);
    }
    if all || cli.section == Section::Oblique {
        oblique(&cli);
    }
}
