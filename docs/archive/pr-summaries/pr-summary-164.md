## Summary

The readout pass gains a `dead-branch` candidate (`forests/src/readout/dead.rs`).
It finds every `IF` whose condition sum keeps one sign on every record of the
full corpus and hands that proof to neat-core's `flatten_corpus_decided_ifs`
(NEAT-AI-core#898), as the owner's comment on the issue asks. The `IF` becomes
the identity sum of the branch that fires, its condition edges and the dead
branch go, and the core cleanup removes the neurons that only fed the dead
branch. The candidate is gated, then offered only when the flattened
creature's outputs are bit-identical to the original's on every record, and the
existing full-corpus scorer gate accepts it only on a strictly higher score.

The branch merges `Develop`, whose pins already carry the sweep. CI's
family-pins step has since moved the branch's pins to neat-core v0.31.11 and
NEAT-AI-Rebase v0.1.23 (adding `neat-compact-f32` to the lockfile), and the
branch builds and passes CI on those pins.
Closes #164.

## Spec

### Intent and Rationale

- The owner ruled out hand-deleting dead synapses and keeping a dummy negative edge for the validator: "Call the core sweep once it exists, so the IF becomes the branch that actually fires". This calls that sweep instead of restating it.
- Core cannot see the corpus, so Forests proves the sign with the rule the live-branch step already used, now one owner (`SignTally` in `forests/src/readout/live.rs`), and checks the result record by record.

### Essential Design Decisions

- Issue line "Delete the unused branch's synapses except one negative synapse, which the validator requires" is superseded by the owner's comment: the `IF` is flattened to `IDENTITY`, so no dummy negative synapse is kept, and `gate_candidate` (neat-core validation plus compile) must pass.
- Runs on every `IF`, with or without a `MINIMUM` readout chain, ahead of the other readout steps. It needs the whole corpus: a stride above one (`--readout-records`) is skipped with the reason logged; the default `--readout-records 0` is the whole corpus.
- "It must not change the error" is enforced as bit-identical outputs on every record; any difference discards the candidate with the count and the largest difference. A flattened creature that fails the gate or the scan is discarded on its own, so the other readout candidates still run.
- `splice_identity` is `false`, so the `IF` stays as the identity sum of the branch that fires, as NEAT-AI-core#898 specifies.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@e3f428820304 — since 2026-12-04T00:20:30Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: actionable, as amended by the owner's comment (call the core sweep).
- An earlier run was held because the released Rebase pinned neat-core v0.27.4; `Develop` has since moved to Rebase v0.1.22 on neat-core v0.31.x, which exports `flatten_corpus_decided_ifs`. The Rebase PR opened then (stSoftwareAU/NEAT-AI-Rebase#149) is no longer needed by this branch.
- The owner's note that Ockham should run the same sweep is NEAT-AI-Ockham#302, outside this repository.

## Evidence

Backend/CLI only.

```mermaid
flowchart LR
    S["scan condition columns, every record"] --> T{"SignTally: one sign?"}
    T -- no --> K["keep both branches, reason logged"]
    T -- yes --> F["neat_core::flatten_corpus_decided_ifs"]
    F --> G{"gate_candidate passes?"}
    G -- no --> D["discard with reason"]
    G -- yes --> V{"outputs bit-identical on every record?"}
    V -- no --> D
    V -- yes --> P["readout candidate, then the full-corpus scorer gate"]
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Detect a constant-sign IF condition on the corpus — evidence: `forests/src/readout/dead.rs`, `forests/src/readout.rs::a_condition_that_changes_sign_keeps_both_branches`, `forests/src/readout.rs::a_sampled_corpus_cannot_prove_a_dead_branch` — reviewer: met
- **met** — Delete the unused branch's synapses except one negative synapse, which the validator requires — evidence: `forests/src/readout.rs::a_constant_positive_condition_drops_the_negative_branch` — reviewer: met — reason: as amended by the owner's comment, the `IF` is flattened by the core sweep, so no dummy negative synapse is kept
- **met** — Then delete hidden neurons, and their synapses, that can no longer reach an output — evidence: `forests/src/readout.rs::a_constant_positive_condition_drops_the_negative_branch` (`h-b` removed), `forests/src/readout.rs::a_constant_negative_condition_drops_the_positive_branch` (`h-a` removed) — reviewer: met
- **met** — Do not touch the branch that fires — evidence: the same two tests assert the firing branch's weight is unchanged (1.5 and 0.75) — reviewer: met
- **met** — Accept a candidate only when a paired full-corpus `rust_scorer` score is strictly higher — evidence: `forests/src/promote.rs` (`score - base > cfg.min_improvement`, `min_improvement` validated above zero), the path every readout candidate takes — reviewer: met
- **met** — This pass may change neuron and synapse counts. It must not change the error — evidence: `forests/src/readout/dead.rs` bit-for-bit output comparison on every record; the two flatten tests compare every output bit — reviewer: met
- **unrequested** — the inline sign loop in `forests/src/readout/live.rs` moved into a shared `SignTally` with three unit tests — reviewer: unrequested — reason: one owner for the sign rule, shared by the live-branch and dead-branch steps
- **unrequested** — detail log lines for the dead-branch step in `forests/src/run.rs`, and `skipped()` in `forests/src/readout.rs` now carries candidates found before the chain check — reviewer: unrequested — reason: plumbing so the new step's candidate and refusals survive when no chain exists and are visible in the run log
- **unrequested** — `scripts/hold-core-pin.sh` scopes `IFS` to the two `read` calls that need it (commit `13cafa6`) — reviewer: unrequested — reason: behaviour-preserving, satisfies Semgrep

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — a new refusal must not stop existing work short: a failure compiling or scanning the flattened creature propagated out of `readout_candidates` and dropped every other readout candidate — evidence: `forests/src/readout/dead.rs:175` — reason: fixed in this diff (gate first; a failed scan of the flattened creature is a discard)
- **violation** — doc comment did not match the code: `dead_skipped` said one reason per `IF`, but sign-changing `IF`s share one entry — evidence: `forests/src/readout.rs:133` — reason: fixed in this diff
- **violation** — review-enforced rule: extend existing `use` statements rather than adding several for the same crate — evidence: `forests/src/readout/dead.rs:24` — reason: fixed in this diff (merged into two)
- **clean** — Australian English; tests assert literal or independently computed values; one owner for the sign rule (`SignTally`); refusals are recorded, never swallowed; nothing in production exists only for a test; README, `docs/strategies.md`, CHANGELOG and module docs match the code; review-enforced rule on merged `use` statements checked. The repository has no `CODING-STANDARDS.md`; the reviewer was given `CONTRIBUTING.md` and the fleet rules. The defined reviewer agents returned HTTP 429, so both reviews ran as general-purpose sub-agents with the same brief.

## Test Plan

- New tests in `forests/src/readout.rs`: `a_constant_positive_condition_drops_the_negative_branch`, `a_constant_negative_condition_drops_the_positive_branch`, `a_condition_that_changes_sign_keeps_both_branches`, `a_sampled_corpus_cannot_prove_a_dead_branch`. Against `Develop` they do not compile (no `ReadoutSummary::dead_ifs`, no dead-branch candidate).
- New tests in `forests/src/readout/live.rs`: the three `the_sign_tally_*` tests. No existing test was edited; the existing live-branch tests pass unchanged, which covers the `SignTally` refactor.
- Not staged: a flattened creature that fails `gate_candidate` or its scan. Core's sweep validates its own output, and no portable fixture makes it return an invalid creature, so that discard path has no test.
- `./quality.sh < /dev/null` on the final code head (3cc72e2): passed (fmt, clippy `-D warnings`, 278 lib tests, the integration suites, doctests, docs). The 7 `tests/real_scorer.rs` tests reported ok in 0.03 s, consistent with their self-skip when no `rust_scorer` binary is present; they are not claimed as a real-scorer run.
