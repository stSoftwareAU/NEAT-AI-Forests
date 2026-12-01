## Summary

The production A/B protocol for exact cohort ranking ran both arms against one
cache directory, the training directory by default. The second arm therefore
reused the bin and residual caches the first arm built, skipped the cold build
inside its 2700 s budget, and had its `improvementPerWallHour` inflated.

- **Protocol:** each arm now gets its own fresh `--cache-dir`.
- **Journal:** the run header records `cache_state`, i.e. whether the bin cache
  and the incumbent's residual cache existed when the run started.
- **`compare`:** returns `invalid` when the two arms' cache states differ or
  are not recorded, and prints each arm's `cacheState` beside the A/B figures.

Closes #155.

## Spec

### Intent and Rationale

- The issue asks for three things: each arm gets its own fresh `--cache-dir`,
  the protocol says so, and each arm's cache state is recorded beside the A/B
  figures. Fixing only the doc would leave the bias undetectable after the
  fact. Recording the state in the journal lets `compare`, which already owns
  every clean-comparison check (`forests/src/compare.rs::compare_lines`),
  refuse a biased pair. It also covers the issue's alternative of clearing the
  caches between arms: both arms then record cold and are accepted.

### Essential Design Decisions

- `compare` refuses an asymmetric pair, not a warm one: both cold or both warm
  is accepted, because the bias comes from asymmetric setup cost. The protocol
  still asks for fresh, empty cache directories.
- The state is "the file existed at start", measured before `ensure_bin_cache`
  runs. A stale file that is present still counts as warm even though it gets
  rebuilt, so a rare asymmetric-stale pair is refused rather than passed.
- Persisted shape: the journal gains an optional field
  (`#[serde(default, skip_serializing_if = "Option::is_none")]`). Old journals
  still read, with `cache_state: None`, and `compare` reports that as
  "does not record its cache state", never as a parse error. The other readers
  (`report`) ignore the field. Tested by
  `forests/src/journal.rs::old_run_header_without_cache_state_still_reads`.
- Header field naming follows the existing run-header convention (snake_case
  keys inside the `runHeader` record). `ArmSummary` in `compare`'s output is
  camelCase (`cacheState`), like the rest of that struct.

### Undiscoverable Facts

- Intent revalidation: review — reviewed Develop@b9b66947f313 — since 2026-11-30T03:33:32Z (issue opened) — 1 overlapping, 0 cited by an owner, 0 delivered by this issue — INCOMPLETE: `run.rs` is named without a directory and is not a file at the root of Develop, so it was not checked. Classification: **actionable**. The one overlapping commit, PR #154 (#136), introduced the protocol text this issue corrects and does not deliver any of it. I checked the unqualified `run.rs` myself as `forests/src/run.rs`, which #154 also touched, and nothing in it records cache state.
- No production A/B has run yet (see the `docs/benchmarks.md` rechecks), so no recorded result was biased by this.

## Evidence

This change is CLI and docs only, with no UI files.

```mermaid
sequenceDiagram
    participant C as control arm
    participant T as treatment arm
    participant K as compare
    Note over C,T: before: both use the training dir as cache dir
    C->>C: cold build of bin + residual caches (inside budget)
    T->>T: reuses caches (more search time)
    Note over C,T: now: --cache-dir per arm, cache_state in run header
    C->>K: cache_state cold/cold
    T->>K: cache_state cold/cold
    K-->>K: differing or missing cache_state → invalid
```

- `forests/src/compare.rs::treatment_reusing_the_control_cache_dir_is_invalid`
  reproduces the issue's scenario end to end through `run_forests`. The
  treatment runs against the control's cache directory, records warm/warm
  against the control's cold/cold, and `compare` returns `invalid` with
  "cache state differs".

## Test Plan

- Added `forests/src/compare.rs::treatment_reusing_the_control_cache_dir_is_invalid`:
  the shared cache directory gives `Invalid`, with both arms' cache state
  asserted as literal values.
- Added `forests/src/compare.rs::both_arms_warm_is_not_a_cache_reason`: the
  allowed case. Two arms against an equally pre-warmed directory give no
  cache reason.
- Added `forests/src/compare.rs::refuses_an_unrecorded_cache_state`: removing
  the treatment's `cache_state` gives exactly one reason, "does not record its
  cache state". Restoring it clears the reason.
- Added `forests/src/journal.rs::old_run_header_without_cache_state_still_reads`:
  an old-shape header line reads back with `cache_state == None`.
- Edited `forests/src/journal.rs::lines_round_trip_and_malformed_is_error` and
  the `report.rs` test constructor only to supply the new field. No assertion
  was removed. The existing `compare` tests use `run_arm`, which now delegates
  to `run_arm_in(..., None)` and still gives each arm its own temp directory,
  so they still reach their own refusals.
- Red before green: on the base branch these tests cannot compile, because
  `CacheState` and `cache_state` do not exist there. I did not observe a
  runtime failure against base code.
- `./quality.sh < /dev/null` ran on the final code commit and passed ("All
  quality checks passed!"). That covers fmt, clippy, all unit, integration
  and doc tests (the four new tests included), docs and markdown lint.
- Not done: no production A/B was run (inputs unavailable, see #136). No
  Spec or Standards reviewer was dispatched, because the issue states no
  acceptance-criteria list.
