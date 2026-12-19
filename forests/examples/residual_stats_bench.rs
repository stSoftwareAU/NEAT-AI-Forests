//! Operation-level benchmark for Issue #188: per-output residual statistics.
//!
//! The live `residuals::stats_for` (ordered prefix plus disjoint-suffix
//! quantile selection) is timed against the frozen full-sort copy in
//! `support/residual_stats_reference.rs` on synthetic fixed-seed columns of
//! 1K, 100K, 1M and 10M records per output, with distinct, tied and skewed
//! residuals. Every live result is compared with the reference field by field,
//! floats as bits, and any difference exits non-zero. Timings are indicative
//! and nothing gates on them.
//!
//! Samples interleave ABBA (old, new, new, old, ...). Allocation figures come
//! from one extra untimed call per arm; the peak is bytes above the live bytes
//! at call start, so it is the call's own working memory.
//!
//! ```text
//! cargo run --release --example residual_stats_bench -- --repeats 5
//! cargo run --release --example residual_stats_bench -- --quick
//! ```

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use clap::Parser;
use neat_ai_forests::residuals::{ResidualStats, TOP_TAIL_RECORDS, stats_for};

#[path = "support/residual_stats_reference.rs"]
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

#[derive(Parser)]
#[command(about = "Residual statistics operation benchmark (Issue #188)")]
struct Cli {
    /// Timed samples per arm and configuration.
    #[arg(long, default_value_t = 5)]
    repeats: usize,
    /// Reduced sweep: 1K and 100K records only.
    #[arg(long)]
    quick: bool,
}

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 24
    }
    fn unit(&mut self) -> f32 {
        (self.next() % (1 << 24)) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

#[derive(Clone, Copy)]
enum Shape {
    /// Uniform, practically no ties.
    Distinct,
    /// Eight levels with both signs and both zeros: ties everywhere.
    Tied,
    /// A narrow core rounded to 1/1024 with a 2 % heavy tail.
    Skewed,
}

impl Shape {
    fn name(self) -> &'static str {
        match self {
            Self::Distinct => "distinct",
            Self::Tied => "tied",
            Self::Skewed => "skewed",
        }
    }
    fn value(self, g: &mut Lcg) -> f32 {
        match self {
            Self::Distinct => g.unit(),
            Self::Tied => [-1.0, 1.0, 0.5, -0.5, 0.25, -0.25, 0.0, -0.0][(g.next() % 8) as usize],
            Self::Skewed => {
                let u = g.unit();
                if g.next().is_multiple_of(50) {
                    u * 1e3
                } else {
                    (u * u * u * 1024.0).round() / 1024.0
                }
            }
        }
    }
}

fn bits(s: &ResidualStats) -> Vec<u64> {
    let mut v = vec![
        s.count,
        s.mean.to_bits(),
        s.variance.to_bits(),
        s.mae.to_bits(),
        s.sse.to_bits(),
        s.mse.to_bits(),
        s.correction_mse.to_bits(),
        s.min.to_bits(),
        s.max.to_bits(),
    ];
    v.extend(s.abs_quantiles.iter().map(|q| q.to_bits()));
    v.extend(s.tail_counts);
    v.push(s.top_percent_sse_share.to_bits());
    for &(i, r) in &s.top_records {
        v.push(i);
        v.push(u64::from(r.to_bits()));
    }
    v.push(s.non_finite);
    v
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

fn mib(bytes: usize) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn main() {
    let cli = Cli::parse();
    let repeats = cli.repeats.max(1);
    let sizes: &[usize] = if cli.quick {
        &[1_000, 100_000]
    } else {
        &[1_000, 100_000, 1_000_000, 10_000_000]
    };
    println!("residual_stats_bench: repeats {repeats}, top records {TOP_TAIL_RECORDS}, one output");
    println!(
        "| records | shape | old ms (min-max, rsd) | new ms (min-max, rsd) | speed-up | old allocs / MiB / peak MiB | new allocs / MiB / peak MiB |"
    );
    println!("|---|---|---|---|---|---|---|");
    for &n in sizes {
        for shape in [Shape::Distinct, Shape::Tied, Shape::Skewed] {
            let mut g = Lcg(188 ^ n as u64);
            let residual: Vec<f32> = (0..n).map(|_| shape.value(&mut g)).collect();
            let correction: Vec<f32> = (0..n).map(|_| g.unit()).collect();
            let (want, old_alloc) = measure(|| reference::stats_for(&residual, &correction, 1, 0));
            let (got, new_alloc) = measure(|| stats_for(&residual, &correction, 1, 0));
            if bits(&got) != bits(&want) {
                eprintln!("FAIL: live differs from reference at {n} {}", shape.name());
                std::process::exit(1);
            }
            let mut old = Vec::with_capacity(repeats);
            let mut new = Vec::with_capacity(repeats);
            for r in 0..repeats {
                let mut time_old = || {
                    let t = Instant::now();
                    black_box(reference::stats_for(
                        black_box(&residual),
                        &correction,
                        1,
                        0,
                    ));
                    old.push(t.elapsed().as_secs_f64() * 1e3);
                };
                let time_new = || {
                    let t = Instant::now();
                    black_box(stats_for(black_box(&residual), &correction, 1, 0));
                    t.elapsed().as_secs_f64() * 1e3
                };
                if r % 2 == 0 {
                    time_old();
                    new.push(time_new());
                } else {
                    new.push(time_new());
                    time_old();
                }
            }
            let (o, w) = (summarise(&old), summarise(&new));
            println!(
                "| {n} | {} | {:.3} ({:.3}-{:.3}, {:.1}%) | {:.3} ({:.3}-{:.3}, {:.1}%) | {:.2}x | {} / {:.1} / {:.1} | {} / {:.1} / {:.1} |",
                shape.name(),
                o.median,
                o.min,
                o.max,
                o.rel_sd * 100.0,
                w.median,
                w.min,
                w.max,
                w.rel_sd * 100.0,
                o.median / w.median,
                old_alloc.allocs,
                mib(old_alloc.bytes),
                mib(old_alloc.peak_above),
                new_alloc.allocs,
                mib(new_alloc.bytes),
                mib(new_alloc.peak_above),
            );
        }
    }
    println!("all live results bit-identical to the reference");
}
