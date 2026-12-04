## Summary

The readout pass now offers a `taken` candidate (strategy `readout`) after the #158 `chain`/`pairs` and #161 `one-sided`/`clamp` steps. On the readout `IF`'s live branch, each readout-only constant `IF` has its two branch weights stepped. A weight is moved only by the records that take its branch. The untaken branch, the outgoing synapses, the condition weights and the `IF` bias are left alone. Only existing weights change, and the candidate is judged by the same full-corpus scorer gate as the others. Closes #163.

## Spec

### Intent and Rationale

- On the production creature, about 509 `IF`s feed only the readout `IF` from an observed-input-and-constant condition and one constant per branch. #158 steps their equal outgoing pair, but nothing retuned the constant weight inside the branch each record takes.
- The step reuses the #158/#161 machinery instead of copying it. `Fit::shared_step` is split into `residual_weights` and `line_search`, and the one-sided step's tail is now `Fit::offer_step`; both the one-sided step and the new step call them. One-sided ids and notes are unchanged.

### Essential Design Decisions

- **Recognition** (`taken::find` in `forests/src/readout/taken.rs`). The neuron:
  - is an `IF` that is neither constant nor the readout `IF`;
  - sends at least one synapse out, all of them to the readout `IF` and none a condition (a condition synapse could flip the readout's branch);
  - has exactly four inward synapses: a condition from a raw input, a condition from a constant, a `positive` from a constant and a `negative` from a constant (untyped is refused);
  - has finite weights and nonzero branch weights.
- **Readout scale.** Neither the readout scale nor the live branch is required to come from an equal outgoing pair. The issue's `outgoing_positive_weight × Δ` is read as the sum of the `IF`'s outward weights that the readout's live branch owns, using the same live-branch test as #161. If the branch cannot be established, `taken` is not offered. If that sum is 0, the `IF` is not counted.
- **Formula check and branch choice.** Each row's branch and value come from the neat-core kernel formula in `f32`: the condition is `x·w_o + c·w_c` (two terms, so their order does not matter), then `apply_limit_range(IF, c·w + bias)`. An `IF` whose formula differs from its compiled activation on any cached row, or that sees a `NaN` row, is dropped and listed in `taken_skipped`; other `IF`s still go ahead.
- **The step.**
  - Each weight's gradient sums only over the rows that take its branch, so a branch no row takes is written back bit for bit.
  - The weights move together as one step, using the same exact line search as the pair step.
  - Every new weight must satisfy `project(n, w) == n`: finite, within ±1e6 and off zero. A sign change is allowed, since the issue imposes no sign rule (unlike `one-sided`).
  - The early return in `live_candidates` now also waits for readout-only constant `IF`s, so a readout `IF` whose only branch synapses are their equal pairs still gets the step.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@27ce07fe2ded — since 2026-12-03T23:55:04Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**. The issue names no file; `INTENT.md` does not exist in this repository.
- The issue's score gain (0.4362947964825669 → 0.4363012114550188) and the 509-`IF` count come from the reporter's runs on the GRQ production creature. That creature and its corpus are not in this repository, so no production full-corpus score was taken here.

## Evidence

Backend/library change; no UI files. The tests in `forests/src/readout.rs` call `readout_candidates` end to end on a corpus that a target creature produced. They check the candidates and the compiled-network corpus SSE.

```mermaid
flowchart TD
    A[chain refit θ1 on cached x, z, y] --> B{readout IF feeds chain only?}
    B -->|yes| C{non-pair branch synapses or readout-only constant IFs?}
    C -->|yes| D{condition one sign on every row?}
    D -->|no| E[branch_skipped: no live candidates]
    D -->|yes| F[one-sided + clamp steps #161]
    D -->|yes| G[taken::find + live factor]
    G --> H[scan 1: exact formula check + per-branch gradient]
    H -->|mismatch| I[taken_skipped for that IF]
    H --> J[scan 2: q per row, line search, project check]
    J --> K[offer_step: chain refit, gate_candidate → full-corpus scorer cohort]
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Keep the #158 and #161 passes. — evidence: `forests/src/readout/live.rs::live_candidates` still runs `one_sided` and the clamp refits before `taken::taken_step`; the existing #158/#161 tests in `forests/src/readout.rs` pass unchanged — reviewer: met
- **met** — when an IF feeds only the readout, has one observation condition, one constant condition, and a single constant on each branch — evidence: `taken::find` in `forests/src/readout/taken.rs`; `forests/src/readout.rs::other_if_shapes_are_not_stepped`, `forests/src/readout.rs::the_taken_branch_step_moves_only_the_branch_weights` — reviewer: met
- **met** — step the weight of the branch that the record actually takes — evidence: `forests/src/readout.rs::the_taken_branch_step_moves_only_the_branch_weights` — reviewer: met
- **met** — Do not copy the step onto the untaken branch — evidence: `forests/src/readout.rs::a_branch_no_record_takes_is_not_stepped` (bitwise-equal untaken weight) — reviewer: met
- **met** — do not retune the equal outgoing pair here — evidence: `forests/src/readout.rs::the_taken_branch_step_moves_only_the_branch_weights` asserts the pair stays `[0.6, 0.6]` — reviewer: met
- **met** — Accept a candidate only when a paired full-corpus `rust_scorer` score is strictly higher. — evidence: the candidate goes through `Fit::offer` → `gate_candidate` → the unchanged scorer gate in `forests/src/run.rs`; existing `forests/src/run.rs` readout tests pass — reviewer: met
- **met** — Do not add or remove neurons or synapses in this pass — evidence: `shape` and `uuids` assertions in `forests/src/readout.rs::the_taken_branch_step_moves_only_the_branch_weights` — reviewer: met
- **met** — do not change synapse order. — evidence: the same `shape` assertion (synapse `(from, to, role)` in order); edits go by index into a clone — reviewer: met
- **unrequested** — Refactor into `Fit::residual_weights`, `Fit::line_search` and `Fit::offer_step`; `Branch::name`/`owns` made `pub(super)` — reviewer: unrequested — reason: lets the new step share one copy of the gradient, line-search and offer code with the #158/#161 steps
- **unrequested** — The early return in `live_candidates` now also waits for readout-only constant `IF`s, so `live_branch`/`branch_skipped` are filled in a case that used to stay empty — reviewer: unrequested — reason: without it, a readout `IF` whose only branch synapses are those `IF`s' equal pairs would never reach the new step (`forests/src/readout.rs::the_taken_step_runs_when_the_readout_if_has_only_equal_pairs`)
- **unrequested** — Live-branch precondition, per-`IF` exact formula check with `taken_skipped`, extra recognition filters (no outward condition, nonzero branch weights, finite values, nonzero live factor) and the `project` check with a `(readout taken)` discard — reviewer: unrequested — reason: makes the issue's `outgoing_positive_weight × Δ` model exact for the `IF` being stepped, instead of a guess
- **unrequested** — `ReadoutSummary` fields `taken_ifs`, `taken_skipped`, `sse_taken` and the `readout:` log fields in `forests/src/run.rs` — reviewer: unrequested — reason: report what the step did and why an `IF` was skipped
- **unrequested** — Crate version 0.1.58 → 0.1.59 — reviewer: unrequested — reason: CONTRIBUTING principle 6; unattended machines rebuild only on a version change
- **unrequested** — Docs (`README.md`, `CHANGELOG.md`, `docs/strategies.md`) and test helpers (`inputs_wide`, `neuron_of`, `synapse_of`, `taken_fixture`, `taken_run`) — reviewer: unrequested — reason: the candidate lists became incomplete; the helpers build the new fixtures

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **clean** — The repository has no `CODING-STANDARDS.md`, so the reviewer used `CONTRIBUTING.md`. It names no rule as review-only, so the reviewer checked the six principles directly:
  - the supplied creature is never written (`offer_step` clones);
  - only a full-corpus scorer result accepts;
  - provenance is honest (`readout`, `step=taken`);
  - a scorer failure produces no winner;
  - the version is bumped and the changelog updated.
- **clean** — The reviewer also checked:
  - the named tests exist;
  - no existing test expectation changed (`inputs` now delegates to `inputs_wide(n, 4)` and returns the same rows);
  - each new test would fail with its code broken;
  - absolute words in the docs match the code;
  - no duplicated logic.
- **clean** — Its optional notes are all fixed in this diff: "equal outgoing pair" reworded to "outgoing synapses", "one `taken` candidate in all" changed to "at most one", and the no-op `let step: Step = step;` removed. Its remaining optional notes are not changes:
  - the sign-change allowance, which is recorded above;
  - the untouched #158 `pairs` block, which could also call `offer_step`;
  - long README lines (MD013 is off).

## Test Plan

- Added in `forests/src/readout.rs`:
  - `the_taken_branch_step_moves_only_the_branch_weights`
  - `a_branch_no_record_takes_is_not_stepped`
  - `a_taken_branch_formula_mismatch_skips_only_that_if`: `NaN` rows on the observed input; the chain pass still runs. Its positive control is the first test.
  - `the_taken_step_runs_when_the_readout_if_has_only_equal_pairs`: guards the changed early return.
  - `other_if_shapes_are_not_stepped`: a raw input on a branch; an extra outward condition; a readout condition that changes sign, which also asserts `branch_skipped`.
- Tests were written first against a stub step that offered nothing. Four of the new tests failed there with `taken_ifs` 0 or `taken_skipped` empty. `other_if_shapes_are_not_stepped` passed against the stub, as a refusal test should, and its positive control is `the_taken_branch_step_moves_only_the_branch_weights`.
- In the first test, the negative-branch weight is asserted only to change, not to move toward the target. The residual is taken against the refitted chain, which has already absorbed part of that branch's offset, so the gradient step on it can point away from the target weight while the total SSE still falls. The test asserts that fall: corpus SSE is lower than the incumbent's.
- No existing test was edited. The one-sided, pair and run-loop readout tests pass through the refactored `line_search`/`offer_step`.
- `./quality.sh < /dev/null` passed: exit 0, 271 lib tests, shellcheck, codespell, cargo-deny, fmt, clippy `-D warnings`, rustdoc and markdownlint. The only later change is this summary file.
- Not done: no paired full-corpus `rust_scorer --gpu=off` score on the GRQ production creature, because it is not in this repository. The scorer gate that judges `taken` is unchanged.
