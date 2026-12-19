## Summary

`forests/src/histogram.rs::search_stumps` now selects instead of sorting. With
no per-feature cap (`max_per_feature == 0`) candidates go straight into the
output with no per-feature buffer or sort. With a cap, one reused buffer is
partitioned (`select_nth_unstable_by`) only when the cap binds. The global
`top_k` is then selected the same way, and only the retained prefix is sorted
by `rank_order`. Both selections go through one private helper, `keep_best`,
which handles `k == 0`, `len == k` and oversized `k` (`usize::MAX`). Output
stays bit-identical to the pre-change function. A frozen copy of that function
backs the differential tests and the new `stump_select_bench` release
benchmark. A live differential test also runs that frozen copy through tree
growth, patch expansion, grafting and candidate scoring, bit for bit.
Closes #189.

## Spec

### Intent and Rationale

- The old code sorted every feature's candidates and then sorted the
  concatenation again, even though most callers keep 16–32 stumps or only the
  first one. Selection does linear work and then sorts only what is kept.
- The pre-change function is frozen in
  `forests/examples/support/search_stumps_reference.rs`. The lib tests include
  it with `#[cfg(test)] #[path]`, and the benchmark includes it as a module.
  This keeps it out of the public API while letting both compare the old and
  new code on identical inputs.

### Essential Design Decisions

- Unstable selection and sort are safe without original positions.
  `rank_order` ties only when feature, bin and kind are all equal, which
  happens only with a repeated kind, and those candidates are bit-identical.
  Gains that are non-finite or ≤ 0 are rejected earlier, in `evaluate_split`.
  The issue's "using original positions where needed" therefore needs no
  position bookkeeping.
- The public signature, `SearchControls` and `rank_order` are unchanged.
- The change is kept, not reverted. It wins clearly for small `top_k` and for
  the tree-growth workload. It is weakest for near-full `top_k` with no cap,
  which no production caller uses (see Evidence).

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@e71d4b30ff34 — since
  2026-12-17T23:21:16Z (issue opened) — 0 overlapping, 0 cited by an owner,
  0 delivered by this issue. Classification: **actionable**.
- The `grow_tree` golden digest
  (`0b5066585122c60c97df09249eff0b81f9ca17be42198057e55aa910acf66154`) was
  captured by running the new test against the unchanged `search_stumps` at
  `e71d4b3`, before the implementation changed.
- The crate version is not bumped here. CI's `scripts/auto-version.sh`
  (Issue #45) bumps it on every PR.

## Evidence

Backend-only Rust change; no UI files.

```mermaid
flowchart LR
    G[per-feature candidates] -->|cap 0| O[out]
    G -->|cap > 0| B[buffer] -->|len > cap: select cap| O
    O -->|len > top_k: select top_k| P[prefix] -->|sort_unstable by rank_order| R[result]
```

Deterministic evidence:

- Both differential tests compare live output with the frozen reference field
  by field, including f32 and f64 bit patterns. They are
  `selection_matches_the_reference_on_a_synthetic_histogram` and
  `selection_matches_the_reference_on_accumulated_histograms`.
- The benchmark exits non-zero if old and new output differ. It ran all 192
  operation configurations without a mismatch.
- Allocation counts come from a counting global allocator, so they are exact.

Timings are indicative only. They were taken on a shared, parallel host
(aarch64, 7 cores, 15 GiB, `rustc 1.99.1`), and nothing gates on them. Full
tables, commands and the reading are in `docs/benchmarks.md` under
`## Stump selection (Issue #189)`. Commands, run from `forests/`:

```text
cargo run --release --example stump_select_bench -- --repeats 5
cargo run --release --example stump_select_bench -- --section tree --repeats 5
```

The tree before/after ran the same example on `e71d4b3` and then on the head.

Operation: median speed-up (old/new) over 48 configurations per row.

| top_k | cap | median | min | max |
|---|---|---|---|---|
| 32 | 0 | 2.80x | 1.44x | 5.11x |
| 32 | 2 | 1.73x | 0.72x | 3.80x |
| n-1 | 0 | 1.29x | 0.67x | 1.84x |
| n-1 | 2 | 1.69x | 1.06x | 3.17x |

Repeated tree expansion (`grow_tree`, 15 trees per run):

| build | median ms | allocated bytes | peak bytes |
|---|---|---|---|
| base `e71d4b3` | 134.8 | 42,760,750 | 1,285,013 |
| head | 101.8 | 12,452,590 | 719,765 |

- **Enclosing workload:** histogram build plus search moves 0.98x–1.13x,
  within noise, because accumulation dominates.
- **Slow rows:** 9 of 192 operation rows are slower, the worst at 0.67x. Most
  are near-full `top_k` with no cap, and their spread across repeats is high.
- **Owner step:** to confirm the timings, re-run the two commands above on a
  quiet machine.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Add deterministic Rust differential tests against the
  pre-change implementation kept in test or benchmark code. Compare every
  ordered stump field, thresholds, corrections, gains and resulting tree
  patches and scores. Include default k=32, all cap combinations, repeated
  kinds, constant features, empty bins and ties spanning the cutoff. Retain the
  brute-force oracle checks. Compare complete ordered results and errors
  exactly, including floating-point bit patterns wherever applicable. Use fixed
  seeds and identical inputs, worker counts and backend. Run the existing
  suite. — evidence: `forests/src/histogram.rs::selection_matches_the_reference_on_a_synthetic_histogram`,
  `forests/src/histogram.rs::selection_matches_the_reference_on_accumulated_histograms`
  (worker counts 1/2/4), `forests/src/tree.rs::grown_trees_match_the_pre_issue_189_digest`,
  `forests/src/tree.rs::trees_patches_and_scores_match_the_reference_live`
  (live old-against-new trees, `grow_tree` errors, patches, discards and
  grafted-candidate SSE scores), and `./quality.sh`, which passed —
  reviewer: met
- **met** — Add a reproducible release-mode Rust benchmark using synthetic
  fixtures. Vary features from 8 to 1,024, bins from 16 to 256, all three
  kinds, caps off/on and small versus near-full k. Include repeated tree
  expansion. Report the command, hardware, toolchain, repeated before/after
  timings with variability, allocations and peak memory. Measure the affected
  operation and its enclosing workload separately. Keep wall-clock thresholds
  out of CI. — evidence: `forests/examples/stump_select_bench.rs`,
  `docs/benchmarks.md` — reviewer: met
- **met** — Include the evidence in the PR. Only retain changes with a
  reproducible benefit and no material regression on representative workloads.
  If the experiment loses, record the result and keep existing behaviour. Keep
  the change in Rust and preserve existing public contracts. — evidence: this
  summary's Evidence section and `docs/benchmarks.md` (with its `Reading:`
  paragraph) — reviewer: partial — reason: the reviewer flagged the unexplained
  near-full-k slow rows. After review, the `Reading:` paragraph in
  `docs/benchmarks.md` and this summary now explain them. Production callers
  use `top_k` 16 or take only the first stump, so those rows are not a
  representative workload.
- **unrequested** — `--quick` flag and a `_root_imports` shim in
  `stump_select_bench` — reviewer: unrequested — reason: the flag gives a
  shorter sweep, and the shim keeps the shared reference module's
  `use super::` imports resolvable in the example crate.
- **unrequested** — one reused per-feature buffer in `search_stumps` —
  reviewer: unrequested — reason: it is part of the allocation cost the issue
  asks to cut, and it does not change behaviour.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — CONTRIBUTING.md principle 6: binary-affecting changes go
  under `[Unreleased]` in `CHANGELOG.md` — evidence: `forests/src/histogram.rs`
  — reason: fixed in this diff (`CHANGELOG.md` entry added; the version bump
  is CI's `auto-version.sh`)
- **clean** — The repository has no `CODING-STANDARDS.md`, so the reviewer used
  `CONTRIBUTING.md`, which labels no rule as review-only. Checked and clean:
  no named-but-absent tests, no workflow changes, creature/scorer principles
  1–5 untouched, and `keep_best` correct for k = 0, len ≤ k and repeated
  kinds. No existing test expectation changed. Optional notes acted on: the
  duplicated run command in the bench doc was removed, the slow rows are
  explained, and the omitted total-bytes columns are noted.

## Test Plan

- Added `selection_matches_the_reference_on_a_synthetic_histogram` in
  `forests/src/histogram.rs`. It compares live and reference output bit for
  bit. Fixtures cover a 1-bin feature, a constant feature, empty bins,
  duplicated features and `None` thresholds. The matrix covers kinds (empty,
  each single, all, repeated `[TwoLeaf, LeftOnly, TwoLeaf]`), caps
  {0, 1, 2, 3, 7, MAX}, `top_k` {0, 1, 2, 5, 32, n-1, n, n+1, MAX} and every
  tie index. A positive control asserts that an exact gain tie spans a cutoff.
- Added `selection_matches_the_reference_on_accumulated_histograms`. It runs
  the same matrix on the real `from_source` path and on `from_source_threads`
  with 1, 2 and 4 workers.
- Added `grown_trees_match_the_pre_issue_189_digest` in `forests/src/tree.rs`.
  It covers 72 `grow_tree` runs (depths 1–3, both growth policies, three roots,
  two control sets) against a digest captured on the unchanged code. A
  positive control asserts a tree of depth ≥ 2.
- Added `trees_patches_and_scores_match_the_reference_live` in
  `forests/src/tree.rs`. `grow_tree` now delegates to a private
  `grow_tree_with(search, …)`, so the test can grow each tree twice: once
  with the live `search_stumps` and once with the frozen reference. Both runs
  use the same inputs, seed, worker count (1, 2 and 4) and `cpu` backend.
  The fixture has a constant column, a duplicated column (exact ties) and a
  few-valued column. The matrix covers kinds (all, repeated
  `[TwoLeaf, LeftOnly, TwoLeaf]`), caps {0, 1, 2, MAX} and `top_k`
  {32 (default), 1, 3, MAX}, plus both growth policies to depth 3 with
  unconstrained, ranked and fixed roots. At each stage it asserts exact
  equality of stumps (every field, floats as bits), roots, grown trees (Debug
  output, JSON and every float's bits), `grow_tree` errors from a failing
  source, `expand_discoveries` patches, `generate_candidates` discards, and
  candidate ids with the f64 bits of each grafted creature's SSE score.
  The red-check swapped in a wrong tie-break (feature order reversed) in
  `search_stumps`. With the earlier assertions disabled one at a time, the
  roots, trees, patches and scores assertions each failed on their own.
  The production scorer is an external binary, so scores here are the
  in-crate SSE of the grafted creature.
- These tests pin unchanged output. They pass against the base code by design,
  and the digest was captured there.
- The existing brute-force oracle tests are untouched. No existing test was
  edited.
- `./quality.sh < /dev/null` passed on commit `8fd56a2`, on `40be811`
  (lib 313 passed), and again with the live differential test in the tree
  ("All quality checks passed!", lib 314 passed).

Not done: a quiet-machine timing run (Owner step). The external scorer binary
is not run in unit tests.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
