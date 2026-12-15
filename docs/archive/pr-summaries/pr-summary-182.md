# PR Summary — Issue #182

## Summary

The readout pass now holds a frozen synapse's weight fixed inside each fit,
rather than fitting it and having `gate_candidate` refuse the whole step.
`lm_fit` takes a `fixed` mask. It zeroes the row and column of each fixed
parameter in `JᵀJ` and its `Jᵀr`, then copies the old value back bit for bit,
so the other parameters still refit. The chain, pairs, one-sided, clamp and
taken steps all pass that mask (through `fit_chain` and `Fit::fixed`), or
leave frozen synapses out of their edits. The dead-branch flatten drops only
an `IF` whose flatten would break a frozen mark and still offers the rest.

Closes #182.

## Spec

### Intent and Rationale

- A single frozen chain synapse used to cost every readout step, because each
  step rewrites the whole chain with `write_theta`. Holding the parameter in
  the solve matches what `refit::build_problem` already does for a frozen leaf.
- The mask lives in `lm_fit`, the one solver the chain fit and the clamp fit
  share, so the rule "a fixed parameter never moves" has one owner.

### Essential Design Decisions

- Only a frozen **synapse weight** is held. `frozen_theta` leaves every link
  bias free, because `neat_core::check_frozen_topology` does not cover a bias
  (it checks a frozen neuron's type, squash and synapses, and a frozen
  synapse's weight bits). Forests does not add a stricter rule of its own.
- The pairs step steps only the equal pairs whose two synapses are both
  unfrozen. `fit.pairs` and `summary.pairs` keep the full set, so the
  one-sided step still stays off every pair. The `pairs=` note now counts the
  pairs that were stepped.
- The taken step zeroes the gradient of a frozen branch synapse, skips an `IF`
  whose two branch synapses are both frozen, and leaves frozen synapses out of
  `edits`.
- Dead branch: the full decided set is tried first, so a creature with no
  frozen marks takes the same single flatten as before. Only on a frozen
  refusal (`CorpusIfError::Cleanup(CleanupError::FrozenTopology)` from the
  flatten, or `GraftError::Frozen` from the gate) are `IF`s added one at a
  time. Each one that breaks a frozen mark is discarded with a reason naming
  it. Any other refusal still discards the whole candidate, as before.

### Undiscoverable Facts

- Intent revalidation: review — reviewed Develop@37255817ac3f — since 2026-12-15T08:44:24Z (issue opened) — 1 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**. The one overlapping commit is #181 (Issue #176). It added the per-candidate frozen gate that this issue builds on, and it holds none of the frozen weights itself.

## Evidence

This is a backend/library change, so there is no UI or screenshot. The tests
below drive `readout_candidates` end to end on fixtures with frozen marks.

```mermaid
flowchart LR
    F[frozen_theta / clamp mask] --> L[lm_fit: zero row+col, copy value back]
    L --> C[chain, pairs, one-sided, clamp, taken candidates]
    C --> G{gate_candidate before, after}
    G -->|frozen weight bit-identical| O[offered]
    D[decided IFs] --> T{flatten + gate full set}
    T -->|frozen refusal| I[add IFs one at a time; drop and journal each frozen one]
    T -->|ok| O
    I --> O
```

## Test Plan

- New or rewritten tests in `forests/src/readout.rs`, each through
  `readout_candidates`. Each asserts four things: the step's candidate is
  offered, the frozen synapse keeps its exact bits and its mark
  (`assert_held`), a free parameter of that step moved, and there is no
  frozen discard.
  - `a_frozen_chain_synapse_holds_while_the_chain_refits`: chain step;
    `body-if -> clamp-0` moves.
  - `a_frozen_chain_synapse_holds_while_the_pairs_step_runs`: pairs step;
    the pair weight moves.
  - `a_frozen_pair_synapse_leaves_the_pairs_step_out`: the only pair is
    frozen, so there is no `step=pairs` candidate and no frozen discard.
    The pair is left out, not refused.
  - `a_frozen_live_branch_synapse_holds_while_the_one_sided_step_runs`:
    one-sided step, with a chain synapse and a live-branch synapse frozen.
  - `a_frozen_clamp_synapse_holds_while_the_clamp_refits`: clamp refit, with
    `feat -> live-clamp` and a chain synapse frozen; `input-2 -> live-clamp`
    moves.
  - `a_frozen_branch_synapse_holds_while_the_taken_step_runs`: taken step,
    with `c-pos -> sub-if` and a chain synapse frozen; `c-neg -> sub-if`
    moves.
  - `a_frozen_if_is_left_out_while_the_other_if_flattens` (new fixture
    `two_dead_ifs_fixture`): one `ifs=1` dead-branch candidate. In it the
    frozen `dead-if` is unchanged, `other-if` is flattened, and a discard
    names `dead-if`.
- TDD: on the unfixed code, the five weight-step tests failed with no
  candidate for their step, each with the discard "rewrite breaks a frozen
  mark: frozen synapse input-3 -> clamp-0 changed weight". The frozen-pair test
  failed on its frozen discard. The dead-branch test went red against the base
  `dead.rs` ("left: 0, right: 1", discard "frozen neuron dead-if changed its
  type or squash") and passes with the fix.
- Edited existing tests: four tests from #176 pinned the old refusal and are
  replaced by the tests above:
  - `a_frozen_chain_synapse_blocks_the_chain_refit`
  - `a_frozen_pair_synapse_blocks_the_pairs_step`
  - `a_frozen_live_branch_synapse_blocks_the_one_sided_step`
  - `a_frozen_branch_synapse_blocks_the_taken_step`

  The issue makes their "no candidate + frozen discard" assertions untrue
  ("Hold frozen chain parameters fixed … so the remaining parameters are
  still refitted and the later steps are still offered"). The frozen-weight
  protection they gave remains, now asserted as bit identity in the
  candidate. The removed unfrozen pairs control is still covered by
  `equal_pairs_take_one_shared_step`.
  `a_frozen_if_or_branch_neuron_blocks_the_dead_branch_flatten` is unchanged
  and passes: with a single `IF`, that `IF` is dropped and a frozen discard is
  recorded.
- `./quality.sh < /dev/null` on the code commit: "All quality checks passed!"
  (fmt, clippy `-D warnings`, the lib, integration and doc tests, docs and
  markdownlint).

Not done or not checked:

- No real-scorer or GPU run on a production creature carrying frozen marks.
- A frozen link neuron's bias still moves. That follows core's rule, which
  does not freeze a bias.
- No independent Spec or Standards reviewer was dispatched, because the
  issue has no acceptance-criteria list.
