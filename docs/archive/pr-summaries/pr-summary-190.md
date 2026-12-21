## Summary

PR #192 already moved four ranking steps to partial selection. This PR closes
the gaps its review left open:

- **Refine leaf ranking.** `refine::rank_leaves` now reads each leaf's spread
  and UUID through closures inside the comparator, as the pre-change sort did.
  `search_refinements` no longer builds two per-leaf arrays, so its
  allocations, bytes and peak equal base exactly.
- **Downstream test.** A second digest test pins the grafted downstream MSE
  and the missing-corpus `Result` of the feature, hidden, oblique and refine
  paths, against digests captured from the frozen pre-change ranking.
- **Leaf benchmark.** The leaf arms of `ranking_select_bench` now time the
  complete old and new operation, with spread computed inside the comparator
  in both arms.
- **Full-search benchmark.** The `full` section of `ranking_workload_bench`
  now times the whole search for one output in eight stages, including
  `raw_sample`, `condition_pool` + `search_linear_stumps` and `grow_tree`.
- **Docs.** `docs/benchmarks.md` and `CHANGELOG.md` carry the re-measured
  evidence.

Closes #190

## Spec

### Intent and Rationale

- PR #192's refine change precomputed spread and UUID for every leaf, which
  added two allocations and +192 bytes of peak. Its retention was unproven
  (workload 1.02x to 1.12x). Reading them in place does the old comparator's
  work without the full sort, and adds no allocations.
- The digests are captured, not compared live, because the production
  ranking cannot be swapped at run time. The capture ran with the four live
  ranking functions temporarily delegating to
  `forests/examples/support/ranking_reference.rs`, which was then reverted.

### Essential Design Decisions

- The existing `ranked_outputs_match_the_pre_issue_190_digest` and its
  digests are untouched. The downstream comparison is a separate test, so the
  original base-captured evidence still stands.
- The frozen reference's `rank_leaves` now takes closures. Its comparator,
  sort and truncate are unchanged; only how it reads spread and UUID changed,
  back to the pre-#190 in-comparator form.
- Error results are recorded where a path returns `Result`. `search_oblique`
  returns no `Result`. `build_search_set` returns `Ok` with an empty set for
  a missing directory, and the test records that `Ok` (with tied zero scores)
  rather than inventing an error.
- Retention follows the issue's rule:
  - Refine is kept: no regression and identical allocations.
  - Linear stumps stay unretained, as in #192.
  - Promotion's reject list and stratified row sampling are untouched.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@597d7f375dbf — since
  2026-12-17T23:21:17Z (issue opened). The worker's check was unverified, so I
  checked it here with `gh api "repos/stSoftwareAU/NEAT-AI-Forests/commits?sha=Develop&since=2026-12-17T23:21:17Z&path=forests/src/<file>.rs"`.
  - `strategies`, `hidden`, `refine` and `oblique` show only d1f123b (PR #192,
    this issue's own earlier delivery). `linear` shows none.
  - The repo has no `INTENT.md`.
  - Classification: **actionable** for the remainder #192 left `partial`.
- Workload base binaries were built from a `git worktree` of a4afe53 (the base
  of PR #192) with the same bench file. The head also carries #193 and #195,
  which change residuals and the baseline, not ranking.

## Evidence

Backend-only Rust change; no UI files.

```mermaid
flowchart LR
    S[search set rows] --> P1[pass 1: per-leaf stats]
    P1 --> F[filter eligible leaves]
    F --> R["rank_leaves(top_k_by, spread(x) / uuid(x) read in place)"]
    R --> P2[pass 2: rows per kept leaf]
```

### Deterministic evidence

- `downstream_scores_and_errors_match_the_pre_issue_190_digest` passes on the
  live code, with digests captured from the frozen pre-change ranking.
- `ranking_select_bench` exits non-zero on any live/reference mismatch. The
  leaf section ran with none.
- Refine workload allocations, base and head, are 90822 / 273220 / 516430 at
  caps 1 / 4 / all. Bytes and peak are identical too (#192's version had
  +2 allocations and +192 bytes).
- The leaf operation allocates nothing at n = 4096, where the old sort took a
  32768-byte buffer.

### Timings (indicative only)

These were taken on a shared, parallel host: aarch64, 7 cores, 15.7 GiB,
`rustc 1.99.1`. Nothing gates on them. Full tables are in `docs/benchmarks.md`
under `## Ranking selection (Issue #190)`. Commands, run from `forests/`:

```text
cargo run --release --example ranking_select_bench -- --repeats 5 --section leaves
cargo run --release --example ranking_workload_bench -- --repeats 15 --section refine
cargo run --release --example ranking_workload_bench -- --repeats 9 --section full
```

- **Leaf operation (complete old vs new).** Over 28 rows the median is 1.29x
  (0.75x to 21.79x). At n of 64 or more with small caps it is 4.23x to 21.79x.
  The slower rows are pools of 8 or fewer (0.03 to 0.1 µs) and n = 512 with
  keep 511 (0.87x, 16% spread).
- **Refine workload.** Three interleaved head/base pairs give head/base of
  0.79x, 0.86x and 1.02x at caps 1, 4 and all.
- **Full search.** Six runs interleaved ABBA give head/base of 1.03x, 1.07x and
  1.04x at 16, 64 and 256 features. Run totals overlap at 16 and 256 features,
  and unchanged stages (`raw_sample`, `grow_tree`) drift the same way. The
  previous batch read 1.16x, 0.92x and 0.99x, so the direction flips between
  batches: no full-search gain or regression can be resolved on this host.
- **Owner step:** re-run the three commands above on a quiet machine to
  confirm the timings.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Add deterministic Rust differential tests against the pre-change
  implementation kept in test or benchmark code. Verify each path separately
  against its full stable sort. Exercise zero, one, exact and oversized
  limits, tied scores, duplicate ranks, empty inputs and different seeds.
  Compare selected features, ordered candidates, refinement inputs, emitted
  patches and downstream scores. Compare complete ordered results and errors
  exactly, including floating-point bit patterns wherever applicable. Use
  fixed seeds and identical inputs, worker counts and backend. Run the
  existing suite. — evidence:
  `forests/src/select.rs::downstream_scores_and_errors_match_the_pre_issue_190_digest`,
  `forests/src/select.rs::rank_leaves_matches_the_reference`, the #192
  differential and digest tests in `forests/src/select.rs`, and
  `./quality.sh`, which passed — reviewer: met
- **met** — Add a reproducible release-mode Rust benchmark using synthetic
  fixtures. Measure each strategy separately across feature counts, candidate
  counts and keep ratios, including tiny pools and cases retaining everything.
  Include full search time. Report the command, hardware, toolchain, repeated
  before/after timings with variability, allocations and peak memory. Measure
  the affected operation and its enclosing workload separately. Keep
  wall-clock thresholds out of CI. — evidence:
  `forests/examples/ranking_select_bench.rs`,
  `forests/examples/ranking_workload_bench.rs` (`full` section),
  `docs/benchmarks.md` — reviewer: partial — reason: the reviewer found the
  `full` section left out `grow_tree`, which `run.rs` runs by default. After
  the review the stage was added (commit "Time tree growth in the full-search
  benchmark"), base and head were re-run interleaved, and the docs table was
  replaced.
- **met** — Include the evidence in the PR. Only retain changes with a
  reproducible benefit and no material regression on representative
  workloads. If the experiment loses, record the result and keep existing
  behaviour. Keep the change in Rust and preserve existing public contracts.
  — evidence: this Evidence section, `docs/benchmarks.md`
  (`#### Refine, re-run with in-place leaf ranking`,
  `#### Full search, stage by stage`), `forests/src/refine.rs` — reviewer:
  met

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **clean** — The repo has no `CODING-STANDARDS.md`, so the reviewer used
  `CONTRIBUTING.md` and `README.md`.
  - No rule there is marked review-only.
  - Checked:
    - principles 1–6
    - safety invariants (creature never written; proxies only rank; fail
      closed)
    - the `[Unreleased]` CHANGELOG entry
    - CI-owned versioning
    - the scoped `clippy::too_many_arguments` allow on a test helper
    - named tests existing
    - no workflow changes
  - The edited `rank_leaves_matches_the_reference` still compares live against
    frozen output, so it still fails if the live ranking breaks.
  - Optional note acted on: the long module-doc line in
    `forests/examples/ranking_workload_bench.rs` is now wrapped.

## Test Plan

- Added `forests/src/select.rs::downstream_scores_and_errors_match_the_pre_issue_190_digest`.
  It covers four builders: `features_downstream_digest`,
  `hidden_downstream_digest`, `oblique_downstream_digest` and
  `refine_downstream_digest`.
  - Limits zero, one, binding and oversized, and two seeds for oblique. One
    worker, `cpu` backend.
  - It grafts each ranked result, then records the MSE and gain as bits and
    the Debug of each discovery.
  - It records the `Result` from `/nonexistent-issue-190`.
  - Positive controls: graft counts, finite scores, binding caps, and
    hidden/refine failing on a missing corpus.
  - Digests were captured with the four live ranking functions delegated to
    the frozen reference. The test passes on the reverted live code.
- Edited `forests/src/select.rs::rank_leaves_matches_the_reference`. Only the
  call shape changed (closures over the same slices). It still asserts live
  output equal to the frozen reference across limits, ties and duplicate UUIDs,
  so no assertion was removed.
- `ranked_outputs_match_the_pre_issue_190_digest` and the other #192 tests are
  unchanged.
- `./quality.sh < /dev/null` passed on the final code commit ("All quality
  checks passed!", lib 333 passed).

Not done: a quiet-machine timing run (Owner step above). The promotion reject
list and row-sampling order are not touched, so no new test covers them.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
