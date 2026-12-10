# PR summary — issue #153

## Summary

PR #172 brought the compaction-migration audit up to the current pins (core
`v0.31.8` / Rebase `v0.1.22`), but it had release timings only for the older
`v0.30.2` / `v0.1.18` pair. This PR adds a release-build recheck at the current
pins: ten alternating before/after pairs against the pre-migration baseline,
scored by one release scorer on core `v0.31.10`. The raw results go into
`docs/compaction-release-benchmark-2026-12-09.json`, and a new section in
`docs/compaction-release-performance.md` reports them. The audit's sentence
that no timings had been taken at this pair is replaced, and the README links
the new file. No runtime code, test, default or dependency pin changes.

Both arms give identical scores and no consistent slowdown shows on this shared
host. Controlled-hardware performance acceptance is still outstanding, so the
performance and parent-contract criteria are partial.

Part of #153.

## Spec

### Intent and Rationale

- The issue asks to "Verify native version/pins, existing parity and graft
  tests, performance and mixed producer artifacts". The pins, parity and graft
  checks landed in PR #172. This PR adds the performance evidence at the
  current pins that PR #172 lacked.
- Ten alternating pairs rather than three, so the medians are compared against
  the pair-to-pair scatter instead of three samples.

### Essential Design Decisions

- I reused the documented protocol and the same example binaries unchanged, so
  the 9 December numbers can be compared with the 7 December ones.
- These timings are recorded as indicative only, because they come from a
  shared VM. They are not presented as no-regression acceptance.
- I recorded that this benchmark cannot show a speedup. Forests performs no
  compaction (per the audit), so it does not run the migrated code. The
  parent's speedup criterion belongs to the canonical core benchmark.

### Undiscoverable Facts

- Intent revalidation: `review — reviewed Develop@94f49eb71a81 — since
  2026-11-26T07:32:58Z (issue opened) — 5 overlapping, 0 cited by an owner,
  1 delivered by this issue`. Classification: **partially superseded**. The
  listed commits and PR #172 delivered the audit and the correctness
  verification at the current pins. What remains is performance acceptance.
- The scorer has moved on to core `v0.31.10`, while Rebase `v0.1.22`, the
  latest release, still locks core `v0.31.8`. That keeps Forests at `v0.31.8`
  and makes this a genuine mixed producer/scorer core run.
- NEAT-AI-core#780 (the family performance gate) is open and itself depends on
  this issue, so #153 cannot be deferred on it.
- Owner step: repeat the before/after protocol in
  `docs/compaction-release-performance.md` on controlled hardware against the
  pinned pair current at that time.

## Evidence

Documentation of measured runs; no UI or runtime change.

```mermaid
flowchart LR
    A["baseline 1f521ee<br/>core v0.27.4 / Rebase v0.1.16"] --> S["one release rust_scorer<br/>core v0.31.10"]
    B["current 94f49eb<br/>core v0.31.8 / Rebase v0.1.22"] --> S
    S --> R["10 alternating pairs<br/>identical scores, overlapping times"]
    R -.-> O["owner step<br/>controlled-hardware repeat"]
```

Recheck at the current pins (aarch64 Linux VM, seven vCPUs, release builds,
`rustc 1.99.1`). Timings are indicative: the host is shared and runs other
work in parallel.

| Profile | Baseline median | Current median | Median change | Current slower |
|---|---:|---:|---:|---:|
| legacy-64 | 541 ms | 557 ms | +3.0% | 5 of 10 |
| exact-64 | 588 ms | 593 ms | +0.9% | 6 of 10 |
| exact-128 | 926 ms | 940.5 ms | +1.6% | 7 of 10 |
| exact-256 | 1617.5 ms | 1636 ms | +1.1% | 5 of 10 |

- The current arm was slower in 23 of 40 pairs (two-sided sign test p ≈ 0.43).
  Forests' search phase is identical source in both arms and scatters the same
  way.
- Across all 80 profile runs, both arms gave opening score
  `0.9992173690514689` and final score `0.9999692954343206`. Every run had one
  acceptance, with zero scorer failures and zero cohort fallbacks.
- The histogram example selected the same planted feature 7, bin 200 and gain
  `391.5118383204506` in every run, and the four-thread result matched the
  single-thread top 16 every time.
- Scorer: NEAT-AI-scorer `c6af5d90`, `rust_scorer` `1.1.117`, binary SHA-256
  `40f36632e293b123cd7f006082c035de1b02c69df849b8b10ddae0dec4b74120`.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Audit graft, enhancement and promotion paths; use the shared
  compact API wherever compaction already happens; no semantic changes and no
  new calls — evidence: `docs/compaction-migration.md` (ownership table) —
  reviewer: met
- **met** — "Verify native version/pins" — evidence: `forests/Cargo.toml`
  (core `v0.31.8`, Rebase `v0.1.22`), `docs/compaction-migration.md`
  (verification at the current pins) — reviewer: met
- **met** — "Verify ... existing parity and graft tests" — evidence:
  `forests/tests/real_scorer.rs`, `forests/tests/ts_parity.rs` (8 December
  skip-free run in `docs/compaction-migration.md`) — reviewer: met
- **partial** — "Verify ... performance" — evidence:
  `docs/compaction-release-performance.md` (recheck at the current pins),
  `docs/compaction-release-benchmark-2026-12-09.json` — reviewer: partial —
  reason: ten-pair release timings at the current pins show no consistent
  slowdown, but they come from a shared VM; the controlled-hardware
  before/after run is still an owner step.
- **met** — "Verify ... mixed producer artifacts" — evidence:
  `docs/compaction-release-performance.md` (one core `v0.31.10` scorer scored
  `v0.27.4` and `v0.31.8` producers identically), `forests/tests/real_scorer.rs`
  — reviewer: met
- **met** — "All existing tests must pass" — evidence: `./quality.sh` run in
  the Test Plan below; no test changed — reviewer: met
- **partial** — "Follow the parent release contract" (family acceptance:
  score non-regression and benchmark speedup) — evidence:
  `docs/compaction-release-performance.md`, `docs/compaction-migration.md` —
  reviewer: partial — reason: scores match exactly and the pins are released,
  but no-regression on controlled hardware is not proven. Forests runs no
  compaction, and NEAT-AI-core#775 limits non-compacting repos to verifying
  compatibility, so the speedup has to come from the core benchmark under
  NEAT-AI-core#780.
- **met** — "independently mergeable, no shared milestone, no new compaction
  rules" — evidence: no milestone on the issue; docs-only diff — reviewer: met

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

The repository has no `CODING-STANDARDS.md`; the reviewer checked against
`CONTRIBUTING.md` and the README and docs contract tests.

- **violation** — Rust toolchain pinned by `rust-toolchain.toml` (`1.99.0`)
  — evidence: `docs/compaction-release-performance.md` (recheck environment)
  — reason: fixed in this diff. The recheck was built with the host's
  `rustc 1.99.1` because the host has no `rustup`. The doc now says this
  rather than implying the toolchain matched the 7 December run.
- **clean** — every doc linked from the README (`readme_contract` 9 passed,
  `docs_contract` 4 passed), markdownlint and codespell clean, and the JSON
  parses. The doc's medians, ranges, paired differences and the 23-of-40
  count were recomputed from the raw data and match. Timings are labelled
  indicative, and no version bump or CHANGELOG entry is needed for a docs-only
  change.

## Test Plan

- No test was added, edited or removed; the change is documentation only.
- The executor ran `forests/tests/readme_contract.rs`, which requires the
  README to link every `docs/` file and covers the new JSON (9 passed), and
  `forests/tests/docs_contract.rs` (4 passed). It also ran
  `markdownlint-cli2` (34 files, 0 issues) and `codespell` (exit 0).
- `./quality.sh < /dev/null` exited 0 on the final head with `NEAT_SCORER_BIN`
  set to the release scorer above (core `v0.31.10`). That run covered the 271
  unit tests and all seven `forests/tests/real_scorer.rs` tests. Those seven
  scored Forests' `v0.31.8` grafts with that newer-core scorer, another
  mixed-artifact check. markdownlint covered 34 files with 0 issues.

Not done: no controlled-hardware measurement, and no installed production
scorer binary was used. `NEAT_AI_TS_ROOT` was not set for this gate run, so
the TypeScript parity tests skipped and are not counted here. Their last
skip-free pass at these pins is the 8 December record in
`docs/compaction-migration.md`.
