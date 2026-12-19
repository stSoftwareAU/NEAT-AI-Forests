//! Enclosing-workload benchmark for Issue #188: building and reusing the
//! residual sidecar.
//!
//! `cold` times `ensure_residual_cache` into an empty cache directory (every
//! record is activated, the per-output statistics are computed and the
//! sidecar is written); `compute` times `compute_residuals` alone (no sidecar
//! I/O); `warm` times `ensure_residual_cache` when a compatible sidecar
//! already exists (read and check, no statistics). Fixtures are fixed-seed
//! one-input, one-output corpora of 1K, 100K, 1M and 10M records under an
//! identity creature, with distinct, tied and skewed residuals. Only public
//! APIs that exist on the base branch are used, so the identical file runs
//! before and after the change. Timings are indicative and never gate CI.
//! Each row also prints a digest of the statistics, so base and head can be
//! checked for identical output.
//!
//! ```text
//! cargo run --release --example residual_workload_bench -- --repeats 5
//! cargo run --release --example residual_workload_bench -- --quick
//! ```

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use clap::Parser;
use neat_ai_forests::corpus::{corpus_info, write_bin_file};
use neat_ai_forests::graft::fixtures::identity_creature;
use neat_ai_forests::incumbent::{Incumbent, sha256_hex};
use neat_ai_forests::residuals::{cache_path, compute_residuals, ensure_residual_cache};
use neat_core::training_data::TrainingDataConfig;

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
#[command(about = "Residual sidecar workload benchmark (Issue #188)")]
struct Cli {
    /// Timed samples per configuration and mode.
    #[arg(long, default_value_t = 5)]
    repeats: usize,
    /// Residual workers.
    #[arg(long, default_value_t = 4)]
    threads: usize,
    /// Records per chunk.
    #[arg(long, default_value_t = 4096)]
    chunk_records: usize,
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

fn cell(samples: &[f64]) -> String {
    let s = summarise(samples);
    format!(
        "{:.2} ({:.2}-{:.2}, {:.1}%)",
        s.median,
        s.min,
        s.max,
        s.rel_sd * 100.0
    )
}

fn main() {
    let cli = Cli::parse();
    let repeats = cli.repeats.max(1);
    let sizes: &[usize] = if cli.quick {
        &[1_000, 100_000]
    } else {
        &[1_000, 100_000, 1_000_000, 10_000_000]
    };
    println!(
        "residual_workload_bench: repeats {repeats}, threads {}, chunk {}, available parallelism {}",
        cli.threads,
        cli.chunk_records,
        std::thread::available_parallelism().map_or(0, usize::from)
    );
    println!(
        "| records | shape | cold ms | compute ms | warm ms | cold allocs / MiB / peak MiB | warm allocs / MiB / peak MiB | stats digest |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    let incumbent = Incumbent::from_creature(identity_creature(1, 1), "bench").unwrap();
    let tcfg = TrainingDataConfig::new(1, 1);
    for &n in sizes {
        for shape in [Shape::Distinct, Shape::Tied, Shape::Skewed] {
            let tmp = tempfile::tempdir().unwrap();
            let data = tmp.path().join("data");
            std::fs::create_dir_all(&data).unwrap();
            let mut g = Lcg(188 ^ n as u64);
            let records: Vec<(Vec<f32>, Vec<f32>)> = (0..n)
                .map(|_| {
                    let x = g.unit();
                    (vec![x], vec![x + shape.value(&mut g)])
                })
                .collect();
            write_bin_file(&data.join("0.bin"), &records).unwrap();
            drop(records);
            let corpus = corpus_info(&data, &tcfg).unwrap();
            let cache_dir = tmp.path().join("cache");
            let sidecar = cache_path(&cache_dir, &incumbent);
            let cold_once = || {
                let _ = std::fs::remove_file(&sidecar);
                let t = Instant::now();
                let c = ensure_residual_cache(
                    &incumbent,
                    &data,
                    &cache_dir,
                    &corpus,
                    cli.chunk_records,
                    cli.threads,
                )
                .unwrap();
                (t.elapsed().as_secs_f64() * 1e3, c)
            };
            let (_, cold_alloc) = measure(|| drop(cold_once()));
            let (_, warm_alloc) = measure(|| {
                drop(
                    ensure_residual_cache(
                        &incumbent,
                        &data,
                        &cache_dir,
                        &corpus,
                        cli.chunk_records,
                        cli.threads,
                    )
                    .unwrap(),
                )
            });
            let mut cold = Vec::new();
            let mut compute = Vec::new();
            let mut warm = Vec::new();
            let mut digest = String::new();
            for _ in 0..repeats {
                let (ms, c) = cold_once();
                cold.push(ms);
                digest = sha256_hex(serde_json::to_string(&c.meta.stats).unwrap().as_bytes());
                drop(c);
                let t = Instant::now();
                let c =
                    compute_residuals(&incumbent, &data, &corpus, cli.chunk_records, cli.threads)
                        .unwrap();
                compute.push(t.elapsed().as_secs_f64() * 1e3);
                drop(c);
                let t = Instant::now();
                let c = ensure_residual_cache(
                    &incumbent,
                    &data,
                    &cache_dir,
                    &corpus,
                    cli.chunk_records,
                    cli.threads,
                )
                .unwrap();
                warm.push(t.elapsed().as_secs_f64() * 1e3);
                drop(c);
            }
            println!(
                "| {n} | {} | {} | {} | {} | {} / {:.1} / {:.1} | {} / {:.1} / {:.1} | {} |",
                shape.name(),
                cell(&cold),
                cell(&compute),
                cell(&warm),
                cold_alloc.allocs,
                mib(cold_alloc.bytes),
                mib(cold_alloc.peak_above),
                warm_alloc.allocs,
                mib(warm_alloc.bytes),
                mib(warm_alloc.peak_above),
                &digest[..16],
            );
        }
    }
}
