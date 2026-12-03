## Summary

Adds a readout pass (`forests/src/readout.rs`). It refits the `MINIMUM` clamp chain between `output-N` and its `IF`, and takes one shared step on equal positive/negative `IF` pairs. It changes only existing weights and biases, and the run's existing scorer gate judges every candidate it produces. The pass is on by default, so the GRQ Forests run picks it up with no new scheduler. Closes #158.

## Spec

### Intent and Rationale

- `resolve_anchor` walks past the clamps, and the leaf refit gives zero weight to rows where a clamp binds, so nothing refitted the chain's own weights and biases. This pass lives beside that walk and reuses it: `find_chain` requires `resolve_anchor` to land on the same `IF`.
- The fit is Levenberg–Marquardt on the exact nested-min formula, evaluated in f32 the way `neat-core` evaluates it. A step is kept only when the exact sum of squared errors (SSE) on the cached rows falls. Because the model is piecewise linear, a damped Gauss–Newton step converges in a few iterations over 3K parameters (12 on production).
- The pair step uses the chain-loss gradient through `∂f/∂z × activation`, takes its step size from a line search on cached `q = Σ g·act`, and is followed by a chain refit, as steps 5 and 6 ask.

### Essential Design Decisions

- **How candidates reach the gate:** readout candidates are placeholder-patch candidates, like refit (#137). They enter the iteration's cohort ahead of the grafts, and only a full-corpus scorer result accepts one. "Before grafting" is met by order: an accepted readout is what later iterations graft onto. The grafts built in the same iteration still sit on the old incumbent.
- **Rerun rule:** the pass is marked spent for an incumbent once a full-corpus scorer call has scored every one of its candidates from that iteration, or once it produced none. It reruns after the incumbent changes. If the legacy sample screen drops any of its candidates, the pass is not spent and runs again next iteration, matching "a stride or sample drop ranks; it does not accept". This is how the pass is skipped once it "no longer clears the scorer".
- **Value limits:** the issue's "range the check-in gate accepts" is not defined anywhere I could find. `gate_candidate` only requires finite values, so `WEIGHT_LIMIT = 1e6` bounds weights and biases. Weights are never written as exact zero (they become `±1e-6`); biases may be zero, since a zero bias is not pruned.
- **Equal pairs:** only the direct form counts, meaning one source with a `positive` and a `negative` synapse of equal weight into the `IF`. The pair step runs only when the `IF` feeds nothing but the chain. Otherwise the cached `z` would not predict the change. A step that would leave the bounds is discarded, never written to one side only. The pass is skipped under `--enhancements`, because a weight edit is not a patch Rebase can replay.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@05b8fe6d80c5 — since 2026-12-03T07:23:54Z (issue opened). The worker's check was unverified. I ran `gh api …/commits?sha=Develop&since=2026-12-03T07:23:54Z&path=…` for `forests/src/graft.rs`, `forests/src/refit.rs` and `INTENT.md`: 0 commits each. Classification: **actionable**.
- `GRQ/worker/shared/forests.sh` (`grq_forests_run`) passes neither `--enhancements` nor `--no-readout-refit`, so GRQ runs the pass. It does use the legacy 5 % screen, which is why the rerun rule above matters.
- `neat-core` v0.27.2's `MINIMUM` is `min(act·w) + bias` in f32 and skips a `NaN` term, and `CompiledNetwork::activations()` exposes the `IF` value. The exactness check refuses a corpus with a `NaN` clamped input.
- The shared fixture `min_clamped_if_creature` lists its synapses out of canonical order, which `gate_candidate` refuses with `SORT_FAILURE`. Tests sort a copy; the pass itself never reorders synapses.

## Evidence

Backend/CLI change; no UI files. Unit and loop tests below. No production run was done here, because the production creature and corpus are not in this container.

```mermaid
flowchart LR
    A[find_chain: MINIMUM links to IF, confirmed by resolve_anchor] -->|none| S[skip]
    A --> B[pass 1: cache x, z, y; formula == network?]
    B -->|mismatch| S
    B --> C[LM fit of chain weights and biases]
    C --> D[chain candidate]
    C --> E{equal IF pairs and IF feeds chain only?}
    E -->|yes| F[passes 2 and 3: gradient g and q; line search; shared step on both synapses]
    F --> G[refit chain on the moved z]
    G --> H[pairs candidate]
    D --> I[cohort ahead of grafts → full-corpus scorer gate]
    H --> I
```

Issue numbers cited as provenance: #158 (this issue), #137 (refit, the existing placeholder-candidate pattern followed here).

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — The pass runs on a creature with this readout, changes no neuron or synapse count, and leaves synapse order untouched. — evidence: `forests/src/readout.rs::the_chain_refit_lowers_the_corpus_error_and_changes_only_values`, `forests/src/readout.rs::equal_pairs_take_one_shared_step`, `forests/src/run.rs::the_loop_offers_and_accepts_a_readout_refit` — reviewer: met
- **met** — On a fixture where the chain formula does not match the network, the pass emits nothing. — evidence: `forests/src/readout.rs::a_nan_input_is_refused_as_a_formula_mismatch` — reviewer: met
- **met** — Equal positive/negative partners stay equal after a step. — evidence: `forests/src/readout.rs::equal_pairs_take_one_shared_step` — reviewer: met
- **met** — Acceptance uses the existing full-corpus scorer gate. A candidate that loses is not written. — evidence: `forests/src/run.rs::a_losing_readout_candidate_is_not_written`, `forests/src/run.rs::a_readout_that_lost_on_the_full_corpus_is_not_offered_again` — reviewer: met — reason: the reviewer's W1 (the pass was marked spent before the scorer saw it) is fixed in commit 2e6a186; the pre-PR verifier's finding (one full-scored readout spent the pass while another was screened out) is fixed by requiring every readout id in the full scores, tested by `forests/src/run.rs::a_readout_dropped_by_the_screen_is_offered_again`
- **met** — `GRQ/worker/Forests` picks the pass up with no new scheduler: it is part of the Forests run. — evidence: `forests/src/config.rs` (`readout_refit` defaults to true), `forests/src/run.rs::the_readout_pass_skips_a_creature_without_the_chain` — reviewer: met
- **met** — All existing tests pass. — evidence: `./quality.sh` on the final head: exit 0, 257 lib tests passed — reviewer: missing — reason: the reviewer could not run tests; the gate was run here and passed
- **unrequested** — `--no-readout-refit` flag and `readout_refit` config field — reviewer: unrequested — reason: an off switch for a pass that is on by default, matching every other candidate family
- **unrequested** — `--readout-records` stride sample for the fit — reviewer: unrequested — reason: lets a host bound the pass's cost; the default 0 fits the whole corpus, and a sample only proposes
- **unrequested** — skip under `--enhancements` — reviewer: unrequested — reason: a weight edit cannot be filed as a Rebase patch, the same rule `--refit-every` follows
- **unrequested** — line search over step multipliers for the pair step — reviewer: unrequested — reason: step 5 does not set a step size; a fixed one can overshoot
- **unrequested** — any output and any single clamped input, not only `output-0`/`input-183` — reviewer: unrequested — reason: the walk is general, as `resolve_anchor` is

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — CONTRIBUTING principle 6: bump `forests/Cargo.toml` for a binary-affecting change — evidence: `forests/Cargo.toml:3` — reason: fixed in this diff (0.1.56 → 0.1.57, commit 2e6a186)
- **clean** — Checked against `CONTRIBUTING.md` and `README.md`; the repository has no `CODING-STANDARDS.md` and documents no review-only rules. Compliant: the supplied creature is never written; only a full-corpus scorer result accepts; a losing candidate leaves `best.json` byte-identical; provenance is honest (strategy `readout`, backend `cpu-lm`); scorer failure gives no winner; readouts are never filed in learnings or carried forward; CHANGELOG entry under `[Unreleased]`; no existing test expectation changed. Optional notes: the cohort wording was scoped to the legacy screen (fixed); `max_iterations: 50` is hard-coded.

## Test Plan

- Added in `forests/src/readout.rs`:
  - `find_chain_reads_the_two_clamps_and_the_if`, `find_chain_refuses_other_shapes`: the chain walk and its refusals (identity creature, `IF` output, a typed clamp synapse, two different clamped inputs).
  - `the_chain_refit_lowers_the_corpus_error_and_changes_only_values`: the compiled-network SSE drops, counts and the (from, to, type) sequence are unchanged, and only chain values move.
  - `a_nan_input_is_refused_as_a_formula_mismatch`: a formula mismatch gives no candidates and a skip reason containing "does not match".
  - `no_chain_means_a_skipped_empty_batch`.
  - `equal_pairs_take_one_shared_step`: both pair synapses end equal and moved, and SSE drops.
  - `project_never_writes_a_zero_weight_or_a_non_finite_one`, `only_a_readout_placeholder_is_a_readout_patch`, `chain_forward_matches_a_finite_difference`.
- Added in `forests/src/run.rs`:
  - `the_loop_offers_and_accepts_a_readout_refit`, `readout_refit_off_offers_none`, `the_readout_pass_skips_a_creature_without_the_chain`.
  - `a_losing_readout_candidate_is_not_written` (`NoBetterScorer`: no acceptance, `best.json` byte-identical).
  - `a_readout_that_lost_on_the_full_corpus_is_not_offered_again`.
  - `a_readout_dropped_by_the_screen_is_offered_again`: a paired fixture gives two readouts, a scorer honest on the sample screen but flat on the full corpus, and `promote_count = 1`. Exactly one readout reaches the full corpus, nothing wins, and the next iteration offers both again on the same incumbent. Red-checked: with the old `any` rule it fails at "the pass reruns on the same incumbent".
- No existing test was edited. `readout_fixture` now delegates to `readout_fixture_with(false)`, and the shared sort also orders by synapse role; with no pair, the order it gives is unchanged.
- Apart from `a_readout_dropped_by_the_screen_is_offered_again`, these are new-behaviour tests, written alongside the code; there was no failing run against base, where the module does not exist.
- `./quality.sh < /dev/null` on the final head: exit 0 ("All quality checks passed!", 257 lib tests). The first run after the rerun-rule fix failed only on `cargo fmt` (one sort call in a test fixture), which was reformatted before the passing run. An earlier run had one failure in `scripts/test-sync-core-helpers.sh` ("no-op reports the match for runlib.sh"). That script is untouched by this diff, and it passed 32/32 when re-run alone and in the next full run.
- Not checked:
  - No production run, so the score rises in the issue's table were not reproduced.
  - The relay form of equal `IF` pairs is not handled.
