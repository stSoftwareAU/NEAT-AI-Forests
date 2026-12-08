# Compaction migration release performance evidence

This is a bounded, public synthetic recheck for [Forests #153](https://github.com/stSoftwareAU/NEAT-AI-Forests/issues/153).
It does **not** establish the parent migration's strict no-regression or speedup
gates. No production data, runtime algorithms or defaults were changed.

## Revisions and environment

Measured on 7 December 2026 in x86_64 Linux, five exposed AMD EPYC 9V74 CPUs,
17 GiB visible RAM, Rust 1.99.0. Both Forests arms and the single shared scorer
were built with `cargo build --locked --release`; the repositories' release
profiles use optimisation level 3, fat LTO, one codegen unit and native CPU flags.

| Arm | Forests commit | Core release | Rebase release |
|---|---|---|---|
| Baseline | `1f521eee0b1ba918a1eb2a2afac4b0950113cb61` | `v0.27.4` | `v0.1.16` |
| Current | `ea21d31bc6a4cf9e69148c87d055b33337a42cc3` | `v0.30.2` | `v0.1.18` |

`git diff BASELINE CURRENT -- forests/src forests/examples` is empty. Forests
still performs construction, activation and scoring, with no local compaction.
Dependency versions differ; this is an integration comparison, not a benchmark
of a newly introduced Forests algorithm.

The scorer is commit `9d97f0eb00cafad4efa68e703d7c3ced174b6601`, manifest
version `1.1.114`, using released core `v0.31.1` at
`dcb1b96bc530b3818a727413c133b6241a3031c1`. Binary SHA-256:
`e81c06608acea19189482cd611bfa3bd9cfdd40bc3d62898b3a5571bf820def7`.
The same release binary serves both arms, exercising mixed released producer
and scorer dependencies. It is a source build, not an assertion about an
installed production binary.

## Reproduction

Build `--release --examples --locked` in separate checkouts of both Forests
revisions, then run each example binary directly (compilation is excluded):

```sh
target/release/examples/cohort_ranking_bench \
  --scorer /path/to/release/rust_scorer --records 200000 --repeats 1
target/release/examples/stump_search_bench 200000 2461 4
```

Run three pairs in baseline/current, current/baseline, baseline/current order.
Within each arm, run the cohort example before the histogram example. Each
cohort profile starts from the same generated 32-input MLP, seed 1, its own
cold cache, 200,000 records and one iteration. The profiles run in the example's
fixed order. The histogram fixture contains 200,000 × 2,461 cells (492,200,000
bytes), 256 bins and a deterministic planted region. No private fixtures are
needed. Other agents paused heavy builds during measurement, but this remains
a shared virtual machine rather than controlled dedicated hardware.

[Raw results](compaction-release-benchmark-2026-12-07.json) retain every repeat,
including complete cohort wall splits, scores and failures. Reported times
include grafting, serialisation, scorer subprocesses, cold-cache setup and
promotion. They do not separately measure allocation or deadline behaviour;
those require the core migration evidence.

## Results

End-to-end cohort wall time in milliseconds; ranges are the minimum and maximum
of three independent runs per arm.

| Profile | Baseline median (range) | Current median (range) | Median change |
|---|---:|---:|---:|
| legacy-64 | 811 (798–883) | 842 (811–849) | +3.8% |
| exact-64 | 1001 (772–1076) | 1011 (1002–1018) | +1.0% |
| exact-128 | 1241 (1229–1334) | 1310 (1241–1474) | +5.6% |
| exact-256 | 2206 (2137–2217) | 2269 (2099–2397) | +2.9% |

All 24 profile runs accepted one winner, with zero scorer failures, baseline
vetoes or cohort fallbacks. Both arms have identical authoritative opening
scores (`0.9992173690558707`) and final scores for each profile
(`0.9999692954334981` for legacy, `0.9999692954334974` for exact). The tiny
legacy/exact difference is shared by both arms; it is not a migration change.

The histogram single-thread accumulation medians were 5,496 ms (4,773–6,231)
for baseline and 5,710 ms (5,361–5,974) for current. Four-thread medians were
1,388 ms (562–2,480) and 636 ms (610–736), respectively. Every run selected the
same planted feature 7, threshold bin 200, gain `391.5118383204506`; every
parallel result agreed with the single-thread top 16. The large spread even
in unchanged histogram code demonstrates the host's timing variability; the
parallel median difference is not evidence of a migration optimisation.

## Acceptance still outstanding

The measured current revision (`ea21d31`) also passed
`cargo test --workspace --all-features --locked`: 271 unit tests, 27 other
integration tests, seven real-scorer tests and two doctests. The two TypeScript
parity tests initially skipped without `NEAT_AI_TS_ROOT`; an explicit rerun
with that variable set to NEAT-AI commit
`879f0b610d4757deb02a1c7eeae98b2f5c8cb8a1`, Deno 2.9.8 and the shared release
scorer passed both tests without skips. The version gate and its 20 assertions,
and the hold-pin helper's 21 assertions, passed.

The complete `./quality.sh` then exited zero with both integration prerequisites
set: shell syntax/contracts, ShellCheck, codespell, markdownlint, actionlint,
dependency audit, formatting, strict clippy, the full Rust suite including
real-scorer and TypeScript parity, and rustdoc. No test was weakened or removed.

Correctness and mixed-artifact score acceptance passed on these fixtures.
All four current cohort medians are slower, with overlapping ranges. Three
repeats on this host cannot distinguish environment noise from a dependency
regression and **cannot establish no regression**. Do not close Forests #153
or core #780 on this evidence alone.

Before performance acceptance, repeat the same pinned before/after protocol on
controlled hardware with enough alternating samples to resolve the differences,
and investigate any persistent slowdown. Preserve all results rather than
selecting favourable repeats. This synthetic producer check also does not
replace the canonical core native/WASM compaction benchmark, large-graph,
allocation or deadline requirements. Private deployment checks stay private.

Since these measurements,
[PR #171](https://github.com/stSoftwareAU/NEAT-AI-Forests/pull/171) moved the
pins to core `v0.31.8` and Rebase `v0.1.22`; the
[migration audit](compaction-migration.md#verification-at-the-current-pins)
records the correctness checks at that pair. These timings remain evidence for
the `v0.30.2` / `v0.1.18` pair only.
