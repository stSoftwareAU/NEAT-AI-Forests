# PR Summary — Issue #176

## Summary

Forests now honours `frozen` neurons and synapses in every rewrite it makes.
The neat-core pin moves to v0.40.0 (Rebase to v0.1.27). That release
round-trips `frozen` and owns the rule in `neat_core::check_frozen_topology`.
The one candidate gate, `graft::gate_candidate(before, after)`, now asks core
first, so grafts, refinements, the leaf refit and every readout candidate
refuse a rewrite that would break a frozen mark. That candidate is discarded
and journaled, and the rest of the cohort is untouched.

- A frozen shared bias-1 constant is never reused. The graft creates its own.
- A refit leaf whose value synapse is frozen stays out of the solve.
- `frozen::frozen_weight_candidates` is the explicit lever: one finite value per
  candidate, through `neat_core::refit_frozen_synapse`.

Closes #176.

## Spec

### Intent and Rationale

- The issue was deferred until NEAT-AI-core#964 shipped `frozen` on the
  exports. That issue is closed, and core v0.39.0+ carries the field and the
  `frozen_topology` module.
- Core owns the rule (`check_frozen_topology`, `refit_frozen_synapse`).
  Forests calls it from the one gate every candidate already clears, instead
  of restating the rule in each rewrite path.

### Essential Design Decisions

- `gate_candidate` now takes the source creature as `before`. The old
  structural body is `gate_structure`. Every production caller passes its
  incumbent: `graft_patch_options`, `refit::apply`, three sites in `readout.rs`
  and `readout/dead.rs`.
- Core's own `graft_if_nodes` / `graft_relay_node` (v0.40.0) already refuse a
  frozen rewrite with `neat_core::GraftError::FrozenTopology`. `core_graft_error`
  keeps that typed as `GraftError::Frozen` instead of flattening it to
  `Canonical` text, so both refusal points report the same variant.
- `frozen_weight_candidates` returns `Vec<Result<CreatureExport, GraftError>>`,
  one slot per value in order, and does not score. This is library API the
  issue asks for ("the caller supplies the values and scores each candidate").
  No CLI or run path calls it yet, and `docs/architecture.md` says so.
- The leaf refit holds a frozen leaf fixed and still refits the others. A
  readout candidate (chain, pairs, live, taken, dead) that would move a frozen
  weight is refused whole, because each one is a single joint trial.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@5406d9279c35 — since 2026-12-12T23:22:24Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**.
- `scripts/family-pins.sh` moved core to v0.43.0 and Rebase to v0.1.27.
  `scripts/hold-core-pin.sh` then held core at v0.40.0, the release Rebase
  v0.1.27 pins.
- The `Cargo.lock` re-lock also collapsed the two Windows-only `windows-sys`
  copies (0.101.0 and 0.61.2) into 0.61.2. No crate version used on Linux
  changed.

## Evidence

Backend/library change, so no UI and no screenshot. The new tests drive the
production entry points: `graft_patch`, `gate_candidate`,
`refit::build_problem`/`apply`, `readout_candidates` through the test `run`
helper, and `frozen_weight_candidates`.

```mermaid
flowchart LR
    R[graft / refine / refit / readout candidate] --> G{gate_candidate before, after}
    G -->|check_frozen_topology refuses| D[GraftError::Frozen → discarded + journaled]
    G -->|Ok| S[gate_structure: validate, compile, structural]
    V[caller's values] --> F[frozen_weight_candidates]
    F -->|per value: refit_frozen_synapse| S
    F -->|non-finite / not frozen / not found| E[GraftError::FrozenRefit in that slot only]
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — do not add, remove, or retarget a synapse on a frozen neuron — evidence: `forests/src/graft.rs::grafting_onto_a_frozen_point_wise_output_is_refused`, `forests/src/graft.rs::frozen_clamps_survive_the_walk_but_a_frozen_body_is_refused`, `forests/src/graft.rs::a_frozen_constant_is_not_reused_as_a_shared_source`, `forests/src/graft.rs::the_gate_refuses_a_changed_frozen_neuron_and_a_retargeted_synapse`, `forests/src/readout.rs::a_frozen_if_or_branch_neuron_blocks_the_dead_branch_flatten` — reviewer: met
- **met** — do not change a frozen neuron's squash or its type — evidence: `forests/src/graft.rs::the_gate_refuses_a_changed_frozen_neuron_and_a_retargeted_synapse` — reviewer: met
- **met** — an IF output that is not itself frozen may still take a new graft on its branches — evidence: `forests/src/graft.rs::an_unfrozen_if_output_takes_a_graft_beside_frozen_synapses` — reviewer: met
- **met** — a frozen synapse weight changes only in an explicit refit: one finite value per candidate — evidence: `forests/src/refit.rs::a_frozen_leaf_is_left_out_of_the_refit`, `forests/src/readout.rs::a_frozen_chain_synapse_blocks_the_chain_refit`, `forests/src/readout.rs::a_frozen_pair_synapse_blocks_the_pairs_step`, `forests/src/readout.rs::a_frozen_live_branch_synapse_blocks_the_one_sided_step`, `forests/src/readout.rs::a_frozen_branch_synapse_blocks_the_taken_step`, `forests/src/frozen.rs::each_value_gets_its_own_slot_and_a_refusal_drops_no_other` — reviewer: met
- **met** — The caller supplies the values and scores each candidate. A rejection of one value must not drop another. — evidence: `forests/src/frozen.rs::each_value_gets_its_own_slot_and_a_refusal_drops_no_other`, `forests/src/frozen.rs::a_non_frozen_or_unknown_key_is_refused_in_every_slot`, `forests/src/frozen.rs::no_values_gives_no_candidates` — reviewer: met
- **unrequested** — `Cargo.lock` collapses the Windows-only `windows-sys` 0.101.0/0.61.2 pair into 0.61.2 — reviewer: unrequested — reason: a side effect of the canonical `family-pins.sh` re-lock; no crate version changed and it affects Windows targets only
- **unrequested** — `neat-ai-rebase` moves v0.1.26 → v0.1.27 — reviewer: unrequested — reason: Rebase must carry the same neat-core (`hold-core-pin.sh`), and v0.1.27 is the release on core v0.40.0, the first Rebase with `frozen`

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

This repository has no `CODING-STANDARDS.md`, so the reviewer used `CONTRIBUTING.md`.

- **clean** — no violations. Checked principles 1–6 in `CONTRIBUTING.md`: the
  supplied creature is never written to, no acceptance path changed,
  provenance is unchanged, and the changelog entry is under `[Unreleased]`.
  Also checked: the pin record in `neat-core.expected-version` and a single
  `neat-core` in `Cargo.lock`; every production `gate_candidate` call passes
  the original creature; the one bypass, in `frozen.rs`, is deliberate and
  commented. The edited existing tests in `readout.rs` (`gate_candidate` →
  `gate_structure`) keep the same structural guard. Every named test fixture
  exists. `CONTRIBUTING.md` marks no rule as review-only.
- **clean** — optional notes left as they are: the crate version bump is done
  by the CI `version-increment` job; `frozen_weight_candidates` has no
  provenance because no run path calls it yet; core's frozen rule does not
  cover a neuron's `bias`, so the readout can still move a frozen clamp's bias.
  That is core's contract (NEAT-AI-core#964), not Forests'.

## Test Plan

- New tests:
  - `forests/src/graft.rs`:
    - `grafting_onto_a_frozen_point_wise_output_is_refused`: `Frozen(SynapseAdded{to_uuid: "output-0"})`, with an unfrozen control.
    - `an_unfrozen_if_output_takes_a_graft_beside_frozen_synapses`: typed negative/positive pair. The frozen synapses keep bit-identical weights and their marks. A frozen IF output is refused.
    - `frozen_clamps_survive_the_walk_but_a_frozen_body_is_refused`
    - `a_frozen_constant_is_not_reused_as_a_shared_source`
    - `the_gate_refuses_a_changed_frozen_neuron_and_a_retargeted_synapse`: `NeuronChanged` for squash and for type, and `SynapseRemoved` for a retarget, with an unchanged control.
  - `forests/src/refit.rs::a_frozen_leaf_is_left_out_of_the_refit`
  - `forests/src/readout.rs`, one test per readout gate site, each through
    `readout_candidates` and each asserting no candidate for that step plus a
    discard that names the frozen mark:
    - `a_frozen_chain_synapse_blocks_the_chain_refit`: the chain site.
    - `a_frozen_pair_synapse_blocks_the_pairs_step`: the pairs site, with an
      unfrozen control that does offer `step=pairs`.
    - `a_frozen_live_branch_synapse_blocks_the_one_sided_step` and
      `a_frozen_branch_synapse_blocks_the_taken_step`: `Fit::offer`, which the
      one-sided, taken and clamp steps share.
    - `a_frozen_if_or_branch_neuron_blocks_the_dead_branch_flatten`: the
      dead-branch flatten in `readout/dead.rs`. A frozen `dead-if` is refused
      by `gate_candidate`; a frozen `h-b` is refused earlier by core's cleanup
      ("frozen neuron h-b was removed").
  - `forests/src/frozen.rs`:
    - `each_value_gets_its_own_slot_and_a_refusal_drops_no_other`: NaN and `1e39` (f32 overflow) refused in their own slots.
    - `a_non_frozen_or_unknown_key_is_refused_in_every_slot`
    - `no_values_gives_no_candidates`
- TDD: with the frozen check, the constant filter and the refit skip disabled,
  seven new tests failed. That included the graft tests surfacing
  `Canonical("Graft breaks frozen topology…")` rather than `Frozen`, which led
  to `core_graft_error`. One of the seven was a fixture fault: an unsorted
  synapse list, now sorted with `sort_synapses_canonically`. All pass after
  the change.
- Red check for the readout sites: with the pairs site, `Fit::offer` and the
  dead-branch flatten each changed to gate the candidate against itself
  (`gate_candidate(&c, &c)` / `gate_candidate(&flat, &flat)`), the four new
  pairs, one-sided, taken and dead-branch tests failed. They pass with the
  original creature restored as `before`.
- Edited existing tests: nine fixture guards in `forests/src/readout.rs` now
  call `gate_structure(&c)` instead of `gate_candidate(&c)`, plus the
  `use crate::graft::gate_structure;` import. They check fixture
  validity, and `gate_structure` is the unchanged old gate body, so their
  protection is the same. No assertion was removed.
- `forests/tests/readme_contract.rs::repository_layout_lists_every_source_file`
  first failed on the missing `frozen.rs` line. README.md now lists it, and the
  test passes.
- On the final head: `cargo fmt --all -- --check`, `cargo clippy
  --all-targets -- -D warnings` and `cargo test --lib` (313 passed) are clean.
- `./quality.sh < /dev/null` on the code head before the readout-site tests
  passed ("All quality checks passed!"). That run included 309 lib tests,
  `scripts/test-check-neat-core-version.sh` and
  `scripts/check-neat-core-version.sh` (`neat-core 0.40.0 matches handled
  baseline 0.40.0`).

Not done or not checked:

- No real-scorer or GPU run on a production creature that carries frozen marks.
