## Summary

Four ranking steps now partition around the cut-off and sort only the kept
prefix instead of sorting every candidate:

- error-ranked feature selection (`strategies::error_ranked_selection`)
- hidden-column ranking (`hidden::rank_hidden_columns`)
- refine leaf selection (`refine::rank_leaves`)
- both oblique stages (`oblique::rank_by_gain`)

The shared rule lives in a new `forests/src/select.rs` (`keep_best_by`,
`top_k_by`, `top_k_stable_by`). `histogram::keep_best` (Issue #189) now
delegates to `keep_best_by`. Output is bit-identical to the old stable sort
plus truncate. Linear-stump ranking was measured and left as it was, because
its only caller never keeps fewer stumps than it finds. Part of #190.

## Spec

### Intent and Rationale

- A full stable sort of `n` items to keep `k` costs `O(n log n)` plus, past a
  small `n`, a scratch buffer. Partitioning is `O(n)` and only the kept prefix
  then needs ordering.
- Each site keeps its comparator. Each new ranking function is `#[doc(hidden)]
  pub` so the release benchmark can time it against the frozen pre-change copy
  in `forests/examples/support/ranking_reference.rs`.

### Essential Design Decisions

- Stable ties are kept without original positions where the comparator is
  already total: error-ranked and refine end in the index. Hidden gains a final
  eligible-index tie-break, which equals the old stable sort because `ranked`
  is built in ascending eligible index (`forests/src/hidden.rs`).
- The gain-only oblique ranking can tie on different candidates, so
  `top_k_stable_by` pairs each item with its input position before selecting.
  When nothing is cut it falls back to plain `sort_by`.
- Error-ranked selection does no prefix sort, because its result is re-sorted
  into feature-index order. With `keep == n` it does no ranking at all. `keep >
  n` cannot occur (the caller clamps `keep` to `1..=n`). There the old slice
  panicked and the new function returns every index; the test asserts both.
- Kept or dropped per path on its own numbers. Linear stumps are not retained:
  `run.rs` passes `keep = linear_leaf_conditions`, which is also the pool cap,
  so selection never binds in production. On tiny pools with `keep < n` the
  enumerate allocation made it 0.46x–0.61x. The promotion reject list
  (`promote.rs`) and stratified row sampling (`strategies::row_plan`) are
  untouched.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@a4afe53d2ed3 — since
  2026-12-17T23:21:17Z (issue opened). The worker's check was unverified (four
  paths were named without a directory). Checked here with `gh api
  "repos/stSoftwareAU/NEAT-AI-Forests/commits?sha=Develop&since=2026-12-17T23:21:17Z&path=<file>"`
  for `forests/src/{strategies,hidden,linear,refine,oblique}.rs` and
  `INTENT.md`. Zero commits for each. Classification: **actionable**.
- The five digests in `ranked_outputs_match_the_pre_issue_190_digest` were
  captured by running the test on unchanged production code (only `lib.rs` and
  the test-only `select.rs` existed in the working tree), before any ranking
  edit.
- The crate version is not bumped here. CI's `scripts/auto-version.sh` does
  that on every PR.

## Evidence

Backend-only Rust change; no UI files.

```mermaid
flowchart LR
    I[scored candidates, n] -->|n <= k| S[sort_by / sort_unstable_by]
    I -->|n > k| P[select_nth_unstable_by k-1] --> T[truncate k] --> Q[sort kept prefix]
    Q --> R[ranked top k]
    S --> R
```

Deterministic evidence:

- The per-path differential tests compare live and frozen output exactly, with
  floats compared as bits.
- `ranking_select_bench` exits non-zero on any live/reference mismatch. It ran
  every configuration with none.
- Allocation counts come from a counting global allocator, so they are exact.
  The error-ranked call goes from 1–2 allocations (up to 24,576 bytes) to 0.

Timings are indicative only. They were taken on a shared, parallel host
(aarch64, 7 cores, 15.7 GiB, `rustc 1.99.1`), and nothing gates on them. Full
tables and the reading are in `docs/benchmarks.md` under `## Ranking selection
(Issue #190)`. Commands, run from `forests/`:

```text
cargo run --release --example ranking_select_bench -- --repeats 5
cargo run --release --example ranking_workload_bench -- --repeats 5
```

Operation speed-up (old/new):

| path | median | min | max |
|---|---|---|---|
| error-ranked features | 2.42x | 1.11x | 20.60x |
| hidden columns | 1.09x | 0.84x | 3.62x |
| refine leaves | 1.15x | 0.76x | 11.82x |
| oblique (stable) | 1.07x | 0.59x | 2.24x |
| linear (not retained) | 1.03x | 0.46x | 6.74x |

The slower rows are pools of 8 or fewer, which cost tens of nanoseconds per
call, plus one near-full cap (hidden n = 64, keep 63: 0.84x).

Enclosing workloads, base `a4afe53` against head, were run in ABBA order. Head
over base, median: features 0.96x, hidden 0.96x, oblique 0.98x, refine 1.05x
(1.02x–1.12x). Linear runs identical code on both sides, so its 0.85x–1.06x
spread is the noise floor. Five selected search stages (search set, hidden
columns, stumps, oblique, refine; not `raw_sample` or linear stumps, so not
full search timing) total 0.93x, 0.98x and 0.98x at 16, 64 and 256 features. No workload gain is visible: the ranking costs microseconds against
milliseconds of search.

- **Refine:** its three workload rows are all above 1.00x (1.12x, 1.05x,
  1.02x); 1.12x is outside the noise floor, so refine parity is not
  established, and the docs state this.
- **Owner step:** to confirm the timings, re-run the two commands above on a
  quiet machine.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **partial** — Add deterministic Rust differential tests against the
  pre-change implementation kept in test or benchmark code. Verify each path
  separately against its full stable sort. Exercise zero, one, exact and
  oversized limits, tied scores, duplicate ranks, empty inputs and different
  seeds. Compare selected features, ordered candidates, refinement inputs,
  emitted patches and downstream scores. Compare complete ordered results and
  errors exactly, including floating-point bit patterns wherever applicable.
  Use fixed seeds and identical inputs, worker counts and backend. Run the
  existing suite. — evidence:
  `forests/src/select.rs::error_ranked_selection_matches_the_reference`,
  `forests/src/select.rs::rank_hidden_columns_matches_the_reference`,
  `forests/src/select.rs::rank_leaves_matches_the_reference`,
  `forests/src/select.rs::rank_by_gain_matches_the_reference`,
  `forests/src/select.rs::ranked_outputs_match_the_pre_issue_190_digest`, and
  `./quality.sh`, which passed (lib 322 passed) — reviewer: partial — reason:
  only `linear_digest` records a grafted downstream MSE. The feature, hidden,
  oblique and refine pipelines stop at search sets, columns or discoveries,
  and their `Result` calls are unwrapped rather than compared with the
  pre-change implementation's error results. The existing hidden and refine
  integration tests assert a tolerance or an improvement, not exact
  before/after scores. Remaining: exact downstream-score and error-result
  comparisons for the feature, hidden, oblique and refine paths.
- **partial** — Add a reproducible release-mode Rust benchmark using synthetic
  fixtures. Measure each strategy separately across feature counts, candidate
  counts and keep ratios, including tiny pools and cases retaining everything.
  Include full search time. Report the command, hardware, toolchain, repeated
  before/after timings with variability, allocations and peak memory. Measure
  the affected operation and its enclosing workload separately. Keep
  wall-clock thresholds out of CI. — evidence:
  `forests/examples/ranking_select_bench.rs`,
  `forests/examples/ranking_workload_bench.rs` (its `full` section),
  `docs/benchmarks.md` — reviewer: partial — reason: the reviewer flagged
  three gaps: no full-search timing, base and head run at different times, and
  stale linear workload rows. After review, the `full` section was added, base
  and head were re-run interleaved (ABBA), and the linear rows were re-measured
  as the noise floor. Remaining: `ranking_select_bench.rs` prebuilds the
  spread and UUID arrays for both arms, so it leaves out the allocations and
  spread pass that `refine.rs` now adds, and its reference no longer computes
  spread inside the old comparator; the leaf speed-ups therefore do not
  measure the complete old and new operation. The `full` section of
  `ranking_workload_bench.rs` sums five selected stage timers, leaves out
  `raw_sample` and never calls `search_linear_stumps`, so it is not full
  search timing.
- **partial** — Include the evidence in the PR. Only retain changes with a
  reproducible benefit and no material regression on representative
  workloads. If the experiment loses, record the result and keep existing
  behaviour. Keep the change in Rust and preserve existing public contracts.
  — evidence: this summary's Evidence section, `docs/benchmarks.md`
  (`Reading:` and `### Linear stumps: not retained`), and `forests/src/linear.rs`
  identical to base — reviewer: partial — reason: the reviewer read the
  non-interleaved runs as features and hidden slower in the workload. The
  interleaved re-run did not reproduce that (0.96x each, inside the noise
  floor). Refine's rise (median 1.05x, up to 1.12x) is not inside the noise floor
  at its largest row and is reported as such. The public API only gains hidden functions.
  Remaining: the retained refine change has no comparable operation
  measurement that establishes its benefit, and all three enclosing refine
  rows are slower (1.12x, 1.05x, 1.02x); 1.12x is outside the 0.85x to 1.06x
  noise floor, so refine parity is not established.
- **unrequested** — `histogram::keep_best` now delegates to
  `select::keep_best_by` — reviewer: unrequested — reason: one owner for the
  selection rule. Behaviour is unchanged, and the #189 tests still cover it.
- **unrequested** — four new `#[doc(hidden)] pub` ranking functions —
  reviewer: unrequested — reason: the release benchmark, an example crate,
  must call the live ranking code.
- **unrequested** — `README.md` layout line for `select.rs` — reviewer:
  unrequested — reason: `forests/tests/readme_contract.rs` requires every
  source file to be listed.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **clean** — The repository has no `CODING-STANDARDS.md`, so the reviewer
  used `CONTRIBUTING.md`, which labels no rule as review-only.
  - **Principles:** creature/scorer principles 1–5 are untouched. Principle 6
    (a `[Unreleased]` CHANGELOG entry) is present; the version bump is CI's.
  - **Tests:** no existing test expectation changed, and every named test
    exists.
  - **Other checks:** no workflow changes, and the counting allocator has
    `SAFETY` comments.
  - **Optional notes acted on:**
    - The reference header no longer says the hidden/leaf copies are verbatim.
    - The sort-buffer byte claim now matches the table.
    - The unused `tcfg` field is gone.

## Test Plan

- Added `forests/src/select.rs::ranked_outputs_match_the_pre_issue_190_digest`.
  It drives five public pipelines on fixed-seed fixtures, one worker, `cpu`
  backend, and checks a separate digest per path:
  - `build_search_set`: error-ranked at several fractions and random at two
    seeds.
  - `search_linear_stumps`: keep {0, 1, 3, large}, plus a grafted-patch
    residual MSE.
  - `search_oblique`: two seeds, count {0, 1, 3, large}.
  - `search_refinements`: leaf caps {0, 1, 2, large}.
  - `append_hidden_columns`: max {0, 1, 2, large}.

  Positive controls assert that caps bind and that results are non-empty. It
  pins unchanged output, so it passes on base by design.
- Added per-path differential tests against the frozen reference, sizes 0–400
  and four seeds:
  - Limits: 0, 1, n-1, n, n+1 and `usize::MAX`.
  - Score levels: distinct, two and three, including -0.0 and 0.0.
  - Duplicate UUIDs.
  - A positive control that a tie spans the cutoff.
- Tests:
  - `error_ranked_selection_matches_the_reference`
  - `rank_hidden_columns_matches_the_reference`
  - `rank_leaves_matches_the_reference` (exact ranked leaf order)
  - `rank_by_gain_matches_the_reference`
- Swapping `rank_by_gain` to the unstable `top_k_by` made
  `rank_by_gain_matches_the_reference` fail, so the tie-order check is live.
- Added helper tests `keep_best_by_keeps_the_best_set_and_handles_the_edges`,
  `top_k_by_equals_a_stable_sort_under_a_total_order` and
  `top_k_stable_by_keeps_input_order_of_equal_keys`.
- No existing test was edited. The #189 histogram tests still cover
  `keep_best` through the delegation.
- `./quality.sh < /dev/null` passed on `70b929e` ("All quality checks
  passed!", lib 322 passed).

Not done: a quiet-machine timing run (Owner step above). No test asserts the
promotion reject list or the row sampling order, because neither file is
touched.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
