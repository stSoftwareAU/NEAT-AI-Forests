# PR summary — Issue #160

## Summary

Grafts stop emitting redundant zero-weight synapses. The emitter asks
NEAT-AI-core's shared role-aware exact-zero rule
(`neat_core::redundant_zero_role_edges`, NEAT-AI-core #893) which of a role's
edges are redundant before describing any: a finite `±0.0` weight from an
input or a constant, in a role that keeps another edge. A `±0.0` threshold no
longer rides the unity condition constant when a live term already decides the
branch, a zero leaf correction and a zero slope no longer emit their branch
edges when the branch keeps another edge, an all-zero role keeps its last edge
(the required edge of validation rule 12 — including a structurally necessary
zero branch), and a constant none of the emitted edges reads is not emitted at
all.

Closes #160. Depends on NEAT-AI-core #893 (merged in #932).

## Spec

### Intent and Rationale

`forests/src/graft.rs` unconditionally emitted a unity-constant condition edge
of weight `−threshold` — including `−0.0` / `+0.0` — plus a branch edge per
leaf (`correction`, possibly `0.0`) and per slope (possibly `0.0`), and
created three bias-1 constants per patch even when one had no consumer. The
scorer's structural penalty paid for structure that contributes nothing to any
forward pass: `x + ±0.0` is `x` exactly, both signs of zero fail the strict
`> 0` branch test identically, and `0 × a` is `±0.0` for the finite
activations an input or a bias-1 constant can produce. The redundant edge
exists only because a future training parameter might later make it nonzero —
which does not justify emitting it by default.

The decision is **not** re-implemented locally: the emitter builds the role's
edges in listing order (terms, then the threshold edge; slopes, then the
correction — the exact order the `IF` kernel sums them) and asks core's
`redundant_zero_role_edges` which indices to drop. Core is the sole owner of
the guard logic (finite source, signed zero, last-role preservation); the
emitter only supplies the source kind it already knows. No epsilon, no local
compaction pass, no extra scoring: the scored candidate **is** the emitted
creature.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@f179f22 — since 2026-12-11, 0
  overlapping, 0 cited by an owner, 0 delivered by this issue. Classification:
  **actionable**.
- The 4D migration (#153) is not touched: this PR changes only the producer
  (emission), never the frozen compaction path.
- Existing tests that pinned the redundant shape were updated, not deleted:
  `json_round_trip_preserves_if_roles` (two condition edges → one),
  `combined_patches_stack_additively` (counts), the per-patch/shared constant
  count tests, and the `NEURON_ORDER` index test — every change is a count or
  role-list the new emission legitimately produces, and each updated test
  still proves what it set out to prove (roles survive a round trip, patches
  stack additively, constants are reused only under `shared`, …).

## Evidence

The authoritative scorer (`rust_scorer` v1.1.117, `--gpu off`, 500-record
public synthetic corpus) scores the emitted shape against the pre-#160 shape
of the same patch, hand-built through `graft_if_node` with the redundant
edges and all three constants:

| patch | emitted | pre-#160 | error | score |
| --- | --- | --- | --- | --- |
| zero threshold + zero leaf w/ live slope + live leaf w/ zero slope | 6 neurons / 16 synapses | 8 neurons / 19 synapses | 0.077566919 == 0.077566919 | 0.922432418202 vs 0.922432188202 (**+2.3e-7**) |
| zero threshold + magnitude-10 leaf | 7 neurons / 16 synapses | 8 neurons / 19 synapses | 0.237243954 == 0.237243954 | 0.762755246718 vs 0.762755139614 (**+1.07e-7**) |

The error is identical to the last decimal (a `±0.0` term changes no finite
sum; the magnitude-10 case shows the scorer's magnitude-average term moving
with the mean, which the score improvement still outweighs — the issue's
"account for magnitude-average penalty" caveat is demonstrated, not hidden).
`neat-core/tests/compact_zero_weight_roles.rs` (core #932) carries the
compile-and-activate equality proof on the strict boundary.

## Requirements Coverage

- **met** — canonical shared Rust role-aware zero logic, no local competing
  algorithm or ad hoc epsilon — evidence: the emitter calls
  `neat_core::redundant_zero_role_edges` per role; no pruning is re-derived.
- **met** — nonzero thresholds, real weights, branch outputs, strict `> 0`
  semantics, required IF roles (zero branch kept), finite/nonfinite and
  rounding contracts, ordering, validation, replay/patch compatibility — the
  threshold edge is kept for any `±small` nonzero threshold; a hidden-source
  zero term is kept (core classifies it unbounded); survivors keep listing
  order; every fixture clears `assert_valid`; `replayed_grafts_emit_the_same_creature`
  pins byte-identical replay; boundary records match the abstract evaluator
  exactly (`boundary_records_keep_the_strict_branch_decision`).
- **met** — unused shared constants are not emitted — evidence:
  `a_constant_no_consumer_reads_is_not_emitted` (per-patch skips its own
  condition constant; shared defers `forest-one-a` until a patch reads it).
- **met** — new grafts, replay, shared/per-patch constants and all
  emission/promotion paths covered without new compaction/scoring passes —
  every path funnels through one `Emitter`; the scorer gate scores the
  emitted candidate (`docs/architecture.md`'s gate is unchanged, and the
  real-scorer test scores the exact creature `graft_patch` returns).
- **met** — synthetic regressions — `neat-core/tests/compact_zero_weight_roles.rs`
  (core) and the Issue #160 test block in `forests/src/graft.rs` cover zero
  and signed-zero thresholds, `±small` nonzero thresholds, zero
  leaf/intercept/slopes, branch boundary inputs, required last role, replay
  parity, and unchanged predictions with lower complexity.
- **met** — all existing tests preserved (three expectation updates for
  legitimately changed structure, all other 320+ untouched and green); the
  scorer benchmark above reports the structural and score deltas.
- **met** — normal dependency pins — forests pins the released `neat-core`
  tag that carries #893; no unmerged dependency in production builds.

## Test Plan

- New graft regressions (9 tests in `forests/src/graft.rs`): zero/`−0.0`
  thresholds drop the condition edge while `±f32::MIN_POSITIVE` keeps it;
  zero leaf corrections and slopes drop when the branch survives; an all-zero
  branch keeps its required zero edge; the required last condition edge
  stays; replay parity; unused constants (per-patch and shared); strict
  boundary records; structural cost (4 synapses, 2 constants for a
  zero-threshold stump).
- New authoritative-scorer test (`forests/tests/real_scorer.rs`): identical
  error and improved score for the emitted shape vs the pre-#160 shape, on
  both a small-magnitude and a magnitude-10 fixture.
- Existing tests: 3 expectation updates (`json_round_trip_preserves_if_roles`,
  `combined_patches_stack_additively`, `existing_bias_one_constants_are_reused_only_when_shared`,
  `invalid_creature_is_reported_not_swallowed`,
  `the_per_patch_constant_names_being_taken_never_blocks_a_graft`,
  `stacked_patches_stay_duplicate_free_under_either_constant_policy`,
  `any_number_of_existing_bias_one_constants_yields_three_distinct_sources`),
  all still proving their original claim.
- `cargo test` (325 tests, scorer included), clippy and rustfmt clean;
  `./quality.sh` green.
