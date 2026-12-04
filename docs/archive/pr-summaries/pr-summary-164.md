## Summary

The readout pass gains a `dead-branch` candidate (`forests/src/readout/dead.rs`).
It finds every `IF` whose condition sum keeps one sign on every record of the
full corpus and calls neat-core's `flatten_corpus_decided_ifs`
(NEAT-AI-core#898, first released in neat-core v0.30.1), as the owner's comment
on the issue asks. The `IF` becomes the identity sum of the branch that fires,
its condition edges and the dead branch go, and the core cleanup removes the
neurons that only fed the dead branch. The candidate is offered only when the
flattened creature's outputs are bit-identical to the original's on every
record, and the existing full-corpus scorer gate accepts it only on a strictly
higher score.

The branch does not build yet with released pins: Forests holds `neat-core` at
the release NEAT-AI-Rebase carries (`scripts/hold-core-pin.sh`), and Rebase
v0.1.16 still pins v0.27.4. The Rebase pin bump is pushed as
`stSoftwareAU/NEAT-AI-Rebase` branch `neat-core-v0.30.1-forests-164`. Part of #164.

## Spec

### Intent and Rationale

- The owner ruled out hand-deleting dead synapses with a dummy negative edge; core's sweep flattens the `IF` instead, so this calls it.
- Core cannot see the corpus, so Forests proves the sign with the same rule the live-branch step uses (now one owner, `SignTally` in `forests/src/readout/live.rs`) and then checks the outputs record by record.

### Essential Design Decisions

- Runs whether or not a `MINIMUM` readout chain exists, on every `IF` on the creature, ahead of the other readout steps.
- Needs the whole corpus: a stride above one (`--readout-records`) is refused, as is a condition that reads a back edge, has no activation column, or is not finite.
- `splice_identity` is `false`: the `IF` stays as the identity sum of the branch that fires, as NEAT-AI-core#898 specifies.
- "The error must not change" is enforced as bit-identical outputs on every record; any difference discards the candidate with the count and the largest difference.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@1f521eee0b1b — since 2026-12-04T00:20:30Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: actionable, as amended by the owner's comment (call the core sweep).
- NEAT-AI-core#898 closed through NEAT-AI-core#907 and shipped in v0.30.1. Rebase passes `cargo clippy -D warnings` and `cargo test --workspace --all-features --locked` on v0.30.1 with no source change.

## Evidence

Backend/CLI only.

```mermaid
flowchart LR
    S["scan condition columns, every record"] --> T{"SignTally: one sign?"}
    T -- no --> K["keep both branches, reason logged"]
    T -- yes --> F["neat_core::flatten_corpus_decided_ifs"]
    F --> V{"outputs bit-identical on every record?"}
    V -- no --> D["discard with count and max difference"]
    V -- yes --> G["gate_candidate, then the full-corpus scorer gate"]
```

## Acceptance Criteria

- **missing** — Accept a candidate only when a paired full-corpus `rust_scorer` score is strictly higher — reason: the code is complete, but the branch cannot build until a NEAT-AI-Rebase release on neat-core v0.30.1 exists and the `neat-ai-rebase` pin moves to it.

## Test Plan

- `forests/src/readout.rs` tests: `a_constant_positive_condition_drops_the_negative_branch`, `a_constant_negative_condition_drops_the_positive_branch`, `a_condition_that_changes_sign_keeps_both_branches` and `a_sampled_corpus_cannot_prove_a_dead_branch`.
- `forests/src/readout/live.rs` tests: the three `the_sign_tally_*` tests. The existing live-branch tests still pass unchanged, which covers the refactor.
- With `neat-ai-rebase` taken from a local checkout of the Rebase branch above: `cargo fmt --all --check`, `cargo clippy --workspace --all-targets --all-features -- -D warnings` and `cargo test --workspace --all-features` all passed (278 lib tests).
- With the released Rebase v0.1.16 the crate fails to compile (`E0308 mismatched types`, two neat-core copies).

<!-- vibe-quality-gate-skipped reason="the branch cannot compile against the released NEAT-AI-Rebase v0.1.16 (two neat-core copies); the targeted checks above were run with a local Rebase on neat-core v0.30.1" -->
