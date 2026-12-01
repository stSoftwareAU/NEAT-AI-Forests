## Summary

The production A/B protocol for exact cohort ranking ran both arms against one
cache directory, the training directory by default. The second arm therefore
reused the bin and residual caches the first arm built, skipped the cold build
inside its 2700 s budget, and had its `improvementPerWallHour` inflated.

- **Protocol:** each arm now gets its own fresh `--cache-dir`.
- **Journal:** the run header records `cache_state`, i.e. whether the bin cache
  and the incumbent's residual cache existed when the run started.
- **`compare`:** returns `invalid` when the two arms' cache states differ or
  are not recorded, or when both arms' run headers record the same resolved
  cache directory (`cacheDir`, falling back to `trainingData`, as
  `ForestsConfig::cache_dir` does, resolved by the run itself). It prints each arm's `cacheState` beside
  the A/B figures.

- **Release pins:** the automatic family-pin move on this branch took
  `neat-core` from v0.25.2 to v0.27.2 and `neat-ai-rebase` from v0.1.14 to
  v0.1.15. That trips the breaking-bump gate, so `neat-core.expected-version`
  moves to 0.27.2 in this PR. Forests needed no source change: clippy with
  `-D warnings` and the full workspace test suite pass against the pinned
  releases.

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

- `compare` refuses two kinds of pair. The first is an asymmetric start, where
  the cache states differ. The second is a shared cache directory, even when
  both arms start warm. Each acceptance runs `ensure_residual_cache` for the
  new incumbent (`forests/src/run.rs`), and those files stay in the directory.
  A second arm in the same directory therefore reuses residual caches the
  first built mid-run, which equal start states cannot show. Arms that start
  equally cold or equally warm in their own directories are accepted. The
  protocol still asks for fresh, empty cache directories.
- "Same directory" means the two run headers record the same
  `cache_dir_resolved`. Each run canonicalises its cache directory right after
  `ensure_bin_cache` has created it, while its own working directory is
  known, and writes the absolute symlink-free path to its header. `compare`
  compares those recorded paths and never resolves anything itself, so a
  relative `--cache-dir cache` used from two working directories is two
  directories, and one directory reached through different spellings is one.
  A header that records no resolved directory is refused ("does not record its
  resolved cache directory"), as old journals already are for the cache state.
- The state is "the file existed at start", measured before `ensure_bin_cache`
  runs. A stale file that is present still counts as warm even though it gets
  rebuilt, so a rare asymmetric-stale pair is refused rather than passed.
- Persisted shape: the journal gains an optional field
  (`#[serde(default, skip_serializing_if = "Option::is_none")]`). Old journals
  (`cache_state` and `cache_dir_resolved`) still read, with `None`, and `compare` reports that as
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
    K-->>K: differing or missing cache_state, or one shared cache dir → invalid
```

- `forests/src/compare.rs::treatment_reusing_the_control_cache_dir_is_invalid`
  reproduces the issue's scenario end to end through `run_forests`. The
  treatment runs against the control's cache directory, records warm/warm
  against the control's cold/cold, and `compare` returns `invalid` with
  "cache state differs".
- `forests/src/compare.rs::both_arms_sharing_a_prewarmed_cache_dir_is_invalid`
  runs both arms against one pre-warmed directory. Both record warm/warm, and
  `compare` returns `invalid` with exactly one reason, "same cache directory".

## Test Plan

- Added `forests/src/compare.rs::treatment_reusing_the_control_cache_dir_is_invalid`:
  the shared cache directory gives `Invalid`, with both arms' cache state
  asserted as literal values.
- Added `forests/src/compare.rs::both_arms_sharing_a_prewarmed_cache_dir_is_invalid`:
  two arms share one pre-warmed directory. Both are asserted warm/warm, and
  the pair is `Invalid` with the single reason "same cache directory".
- Added `forests/src/compare.rs::refuses_arms_falling_back_to_one_training_dir`:
  the issue's default case. Neither arm sets `cacheDir`, both name one
  `trainingData` (recorded as the resolved directory), and the pair gives the
  single reason "same cache directory".
- Added `forests/src/compare.rs::arms_sharing_a_cache_dir_through_different_spellings_are_invalid`:
  two real runs name one directory as `shared` and `shared/detour/..`; the
  pair gives the single reason "same cache directory".
- Added `forests/src/compare.rs::same_relative_cache_arg_from_different_working_dirs_is_valid`:
  the review regression. Both headers carry `cacheDir = "cache"` but resolve to
  `/tmp/control/cache` and `/tmp/treatment/cache`; no cache reason is given.
- Added `forests/src/compare.rs::refuses_an_unrecorded_cache_dir`: removing the
  treatment's `cache_dir_resolved` gives the single reason "does not record its
  resolved cache directory".
- Added `forests/src/compare.rs::both_arms_warm_in_their_own_dirs_is_not_a_cache_reason`:
  the allowed case. Each arm runs against its own separately pre-warmed
  directory, both are asserted warm/warm, and no cache reason is given.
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
  `CacheState` and `cache_state` do not exist there. For the shared-directory
  guard, I disabled the check and ran the tests.
  `both_arms_sharing_a_prewarmed_cache_dir_is_invalid` and
  `refuses_arms_falling_back_to_one_training_dir` both failed with no
  reasons. With the check restored, all `compare` tests pass.
- Baseline bump: `scripts/check-neat-core-version.sh` failed with "0.27.2
  exceeds handled baseline 0.25.2", which also failed the
  `scripts/test-check-neat-core-version.sh` case "the repository's own state
  passes the gate". With the baseline at 0.27.2 the gate prints OK and that
  script passes 20 of 20. `cargo clippy --workspace --all-targets
  --all-features --locked -- -D warnings` is clean and
  `cargo test --workspace --all-features --locked` passes 280 tests.
- `./quality.sh < /dev/null` ran on the final code commit and passed ("All
  quality checks passed!"). That covers fmt, clippy, all unit, integration
  and doc tests (the new tests included), docs and markdown lint.
- Not done: no production A/B was run (inputs unavailable, see #136). No
  Spec or Standards reviewer was dispatched, because the issue states no
  acceptance-criteria list.
