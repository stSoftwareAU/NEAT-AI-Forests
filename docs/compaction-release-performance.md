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
the `v0.30.2` / `v0.1.18` pair only; the recheck below measures the current
pair.

## Recheck at the current pins (9 December 2026)

Measured on 9 December 2026, 00:05–00:09 UTC, on an aarch64 Linux virtual
machine with seven vCPUs (vendor reported as Apple), 15 GiB RAM and
`rustc 1.99.1`. This host has no `rustup`, so the `1.99.0` pin in
`rust-toolchain.toml` was not applied: both arms and the scorer were built with
the host's only compiler, 1.99.1. The 7 December run used 1.99.0. The release
profile settings are the same as above
(`cargo build --locked --release --examples`; optimisation level 3, fat LTO,
one codegen unit, native CPU flags). Other work was not paused; the load
average rose from 1.4 to 2.0 during the measurement. It is a shared host, so
these timings are indicative only.

| Arm      | Forests commit                             | Core                   | Rebase                 |
| -------- | ------------------------------------------ | ---------------------- | ---------------------- |
| Baseline | `1f521eee0b1ba918a1eb2a2afac4b0950113cb61` | `v0.27.4` (`7210715…`) | `v0.1.16` (`c6ccd74…`) |
| Current  | `94f49eb71a81d72bd86e0557cecb33847a955f46` | `v0.31.8` (`bc52aca…`) | `v0.1.22` (`1659f5b…`) |

`git diff` between these Forests commits over `forests/src forests/examples`
changes only two comments in `forests/src/graft.rs`.

The scorer was built from NEAT-AI-scorer commit
`c6af5d9037cdc423bace4a3471f75c7e5a8f0290` (manifest version `1.1.117`),
which uses released core `v0.31.10` at
`44970d3673bef046fe1cb04cc3b0e3b972031472`, with `cargo build --locked
--release`. The binary SHA-256 is
`40f36632e293b123cd7f006082c035de1b02c69df849b8b10ddae0dec4b74120`. One binary
scored both arms, so both producer core versions (`v0.27.4` and `v0.31.8`)
were scored by a newer scorer core (`v0.31.10`): a mixed-artifact case. It is a
source build, not an installed production binary.

The protocol used the reproduction commands above, run as ten pairs instead of
three. Odd-numbered pairs ran baseline first and even-numbered pairs ran
current first; within each arm the cohort example ran before the histogram
example. The [raw results](compaction-release-benchmark-2026-12-09.json) keep
all 40 example runs (four cohort profiles each) in execution order.

End-to-end cohort wall time in milliseconds, ten runs per arm:

| Profile   | Baseline median (range) | Current median (range) | Median change | Paired median difference | Current slower |
| --------- | ----------------------- | ---------------------- | ------------- | ------------------------ | -------------- |
| legacy-64 | 541 (454–659)           | 557 (463–695)          | +3.0%         | +1.5 ms                  | 5 of 10        |
| exact-64  | 588 (468–672)           | 593 (496–692)          | +0.9%         | +23 ms                   | 6 of 10        |
| exact-128 | 926 (734–1028)          | 940.5 (771–1037)       | +1.6%         | +15 ms                   | 7 of 10        |
| exact-256 | 1617.5 (1294–1856)      | 1636 (1322–1771)       | +1.1%         | +9.5 ms                  | 5 of 10        |

The paired difference is current minus baseline within the same pair.

All 80 profile runs accepted one winner with zero scorer failures, baseline
vetoes or cohort fallbacks. Every run in both arms had opening score
`0.9992173690514689` and final score `0.9999692954343206`. These differ from
the 7 December x86_64 values from the twelfth decimal place onwards; that run
used a different host architecture and scorer core. Within this recheck both
arms agree exactly.

For the histogram example, single-thread accumulation medians were 5,115 ms
(4,204–6,842) baseline and 5,212 ms (4,217–6,455) current; four-thread medians
were 765 ms (410–968) and 708 ms (477–924). Every run selected feature 7,
threshold bin 200, gain `391.5118383204506`, and every parallel result agreed
with the single-thread top 16.

Current was slower in 23 of the 40 paired cohort runs (two-sided sign test
p ≈ 0.43), median changes are +0.9% to +3.0%, and the ranges overlap almost
entirely. The Forests search phase, whose source is identical in both arms,
shows the same scatter (current slower in 3, 6, 7 and 5 of 10 pairs by
profile). So the +1.0% to +5.6% medians of 7 December do not appear here as a
consistent effect, and this host resolves no regression at ten pairs. That is
still not controlled-hardware no-regression evidence. No speedup is shown, and
none is expected from this benchmark: Forests performs no compaction (see the
[migration audit](compaction-migration.md)), so it does not run the migrated
compaction code. The parent's speedup criterion belongs to the canonical core
benchmark. The controlled-hardware repeat described under "Acceptance still
outstanding" is still required.
