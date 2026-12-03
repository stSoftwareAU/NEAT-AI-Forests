## Summary

The readout pass from #158 now does two more things. It steps the weights on the readout `IF`'s live branch, and it refits the `MINIMUM`/`MAXIMUM` clamp that feeds that branch. Both run before grafting and both only overwrite existing weights and biases. Each new candidate (`one-sided`, and one `clamp` per qualifying clamp, strategy `readout`) goes through the same full-corpus scorer gate as the `chain` and `pairs` candidates. Closes #161.

## Spec

### Intent and Rationale

- On the production creature the readout `IF` takes the positive branch on every record. That makes the positive-only and untyped synapses live. `equal_pairs` skips all of them, and so does the clamp feeding that branch. This pass gives them their own least-squares steps on the rows the chain refit already caches.
- I reused the #158 machinery instead of adding a parallel copy. The Levenberg-Marquardt loop is now a generic `lm_fit`; `fit_chain` and the clamp fit both call it. The pair step's gradient and line search moved into `Fit::shared_step`, which the pair step and the one-sided step both call.

### Essential Design Decisions

- **Choosing the live branch.** The condition sum Σ w·a, computed in f64, must stay above `1e-6·(1+Σ|w·a|)` on every cached row (positive) or below its negative (negative). Anything else is refused and recorded in `branch_skipped`: a sign change, a row near zero, a non-finite term, or an `IF` with no condition synapse. A refusal offers neither new candidate, so no branch is ever guessed. The tolerance is my choice; the issue only says "do not guess".
- **The one-sided step.** It moves only the live synapses, and every line-search `eta` must keep each new weight finite, within ±1e6, off f32 zero and on its old sign (`keeps_live_weights`). If the only improving steps would break those limits, it records a `(readout one-sided)` discard. Equal pairs are excluded, so partners stay equal.
- **Which clamps qualify.** I read "whose other input is not the clamped raw input" as: one untyped inbound from a raw creature input and the other from a computed (non-input) source. It must also have exactly one outward synapse, landing on the `IF` on the live branch, and must not be a constant neuron. The single outward synapse makes `z + w·(v_new − v_old)` exact for everything downstream. A clamp of two raw inputs is refused.
- **Clamp formula check.** The clamp formula must equal the compiled activation exactly on every cached row, and a `NaN` row counts as a mismatch. The fit holds the chain at its refitted values while fitting the clamp, then refits the chain against the shifted `IF` activation.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@5053a29e5b5b — since 2026-12-03T22:07:17Z (issue opened). Classification: **actionable**. Its NOT-verified paths (`GRQ/worker/...`, `samples/GRQ-23-grok.json`) are in the GRQ repository, not this one. I checked the one in-repo named file myself: `gh api "repos/stSoftwareAU/NEAT-AI-Forests/commits?sha=Develop&since=2026-12-03T22:07:17Z&path=forests/src/readout.rs"` returned no commits. `INTENT.md` does not exist in this repository.
- The score rises in the issue table come from the reporter's runs on the GRQ production creature. Neither that creature nor the corpus is in this repository, so no production full-corpus score was taken here.

## Evidence

Backend/library change; no UI files. Unit tests in `forests/src/readout.rs` drive `readout_candidates` end to end. Each one writes a binary corpus produced by a target creature, runs the pass on an incumbent, and checks the candidates and the compiled-network corpus SSE.

```mermaid
flowchart TD
    A[find_chain + cache x, z, y] --> B[chain refit θ1]
    B --> C[pairs step on equal pairs]
    B --> D{IF feeds chain only?}
    D -->|yes| E{condition one sign on every row?}
    E -->|no| F[branch_skipped, no live candidates]
    E -->|yes| G[one-sided step on live non-pair synapses]
    E -->|yes| H[each live clamp: exact formula check]
    H -->|mismatch| I[clamp_skipped]
    H -->|match| J[fit w1, w2, b with z + w·Δv, then chain refit]
    G --> K[gate_candidate → full-corpus scorer cohort]
    J --> K
    C --> K
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — The pass changes no neuron count, synapse count, or synapse order. — evidence: `forests/src/readout.rs::the_one_sided_step_moves_only_the_live_branch`, `forests/src/readout.rs::the_live_clamp_refit_changes_only_the_clamp_and_the_chain` (both assert `shape` and neuron uuids unchanged; the clamp test also asserts every other synapse and neuron is byte-identical) — reviewer: met
- **met** — On a fixture whose condition takes both branches, the one-sided step emits nothing. — evidence: `forests/src/readout.rs::a_condition_that_takes_both_branches_offers_no_live_step` (positive control: `the_one_sided_step_moves_only_the_live_branch`) — reviewer: met
- **met** — On a fixture whose clamp formula does not match the network, the clamp step emits nothing. — evidence: `forests/src/readout.rs::a_clamp_formula_mismatch_skips_only_the_clamp` (positive control: `the_live_clamp_refit_changes_only_the_clamp_and_the_chain`) — reviewer: met
- **met** — Equal positive/negative partners are unchanged by this pass. — evidence: `forests/src/readout.rs::equal_partners_stay_equal_under_the_one_sided_step` — reviewer: met
- **met** — Acceptance uses the existing full-corpus scorer gate. A candidate that loses is not written. — evidence: new candidates go through `Fit::offer` → `gate_candidate` → `placeholder` into the unchanged readout path in `forests/src/run.rs`; existing `forests/src/run.rs::a_losing_readout_candidate_is_not_written` and `forests/src/run.rs::the_loop_offers_and_accepts_a_readout_refit` pass — reviewer: met
- **met** — `GRQ/worker/Forests` picks the pass up with no new scheduler. — evidence: `live::live_candidates` is called from inside the existing `readout_candidates`; there is no new flag or scheduler — reviewer: met
- **met** — All existing tests pass. — evidence: `./quality.sh` passed on the final code commit, including all of `cargo test` — reviewer: missing — reason: the reviewer could not run tests ("not verified"); I ran the full gate here and it passed
- **met** — Find a two-input untyped `MINIMUM` (or `MAXIMUM`) ... whose other input is not the clamped raw input. — evidence: `find_clamp` in `forests/src/readout/live.rs`; `forests/src/readout.rs::a_clamp_of_two_raw_inputs_is_refused` — reviewer: partial — reason: the reviewer flagged that the first version accepted any two distinct sources. It is now tightened to one raw input plus one computed source. I did not adopt the reviewer's alternative reading (exclude the chain's own input), because on the production creature that would exclude the very clamp the issue describes: `min(input-183, hidden)` feeding a chain that also clamps `input-183`.
- **unrequested** — Crate version 0.1.57 → 0.1.58 — reviewer: unrequested — reason: CONTRIBUTING principle 6; unattended machines rebuild only on a version change
- **unrequested** — Internal refactor (`lm_fit`, `accumulate`, `column_of`, `Corpus`, `Fit`, `Step`, `StepSearch`) — reviewer: unrequested — reason: lets the #158 steps and the new steps share one copy of the code instead of duplicating it
- **unrequested** — New `ReadoutSummary` fields and `readout:` log lines — reviewer: unrequested — reason: report why each new step was skipped and what it achieved
- **unrequested** — The `(readout one-sided)` discard when the sign/limit predicate refuses every improving step — reviewer: unrequested — reason: makes a refused step visible in the journal
- **unrequested** — Near-zero tolerance in the branch test — reviewer: unrequested — reason: a row close to zero could flip branch under f32 summation, and the issue says not to guess
- **unrequested** — Clamp candidate dropped when its cached-row SSE does not beat the chain refit — reviewer: unrequested — reason: proposal filter only; acceptance stays with the scorer
- **unrequested** — Docs (`README.md`, `CHANGELOG.md`, `docs/strategies.md`) — reviewer: unrequested — reason: the old "up to two candidates" statements became false

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **clean** — The repo has no `CODING-STANDARDS.md`, so the reviewer used `CONTRIBUTING.md`. It checked all six principles as review-enforced: the supplied creature is never written; only a full-corpus scorer result accepts; `best.json` is never worse than baseline; provenance is honest; a scorer failure produces no winner; the version is bumped and the changelog updated. It also checked for named-but-absent tests, permissive stubs and workflow invariants, plus `as_chunks`/`is_none_or` on the pinned toolchain and that the clamp row cache lines up with the cached `xs`/`zs`/`ys`. No existing test expectation was changed. Its optional notes were the CHANGELOG "adds two candidates" wording, a broken README sentence and a duplicate test helper; all three are fixed in this diff.

## Test Plan

- Added in `forests/src/readout.rs`:
  - `the_one_sided_step_moves_only_the_live_branch`: the dead `negative` synapse is unchanged and the live weight moves on its sign.
  - `a_condition_that_takes_both_branches_offers_no_live_step`
  - `the_live_clamp_refit_changes_only_the_clamp_and_the_chain`
  - `a_clamp_formula_mismatch_skips_only_the_clamp`: `NaN` rows on the clamp's raw input; the one-sided candidate is still offered.
  - `equal_partners_stay_equal_under_the_one_sided_step`
  - `a_clamp_of_two_raw_inputs_is_refused`
  - `a_maximum_clamp_is_recognised`
  - `the_one_sided_predicate_refuses_unsafe_weights`: sign flip, zero, out of range, `NaN`.
- No existing test was edited. The #158 tests `the_chain_refit_lowers_the_corpus_error_and_changes_only_values` and `equal_pairs_take_one_shared_step` still pass through the refactored `lm_fit` and `shared_step`. So do the seven `forests/src/run.rs` readout loop tests.
- I wrote the new tests alongside the implementation, so I did not observe them failing first. Each refusal test has a positive control: the same live fixture without the refused condition emits the candidate.
- `cargo test --lib readout`: 24 passed.
- `./quality.sh < /dev/null`: passed on commit 3f4b0c6 (shellcheck, codespell, cargo-deny, fmt, clippy `-D warnings`, rustdoc, all tests, markdownlint).
- Not done: I took no paired full-corpus `rust_scorer --gpu=off` score on the GRQ production creature, because it is not in this repository. The scorer gate in the run loop is unchanged and judges these candidates exactly as it judges `chain`/`pairs`.
