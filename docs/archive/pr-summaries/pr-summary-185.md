# PR Summary — Issue #185

## Summary

Forests now takes its IF-condition quantisation convention from neat-core's
shared `condition_quantise` module, so the family has one grid. The pins move to
neat-core v0.45.1 and NEAT-AI-Rebase v0.1.28 (which carries the same core).
`forests/src/quantise.rs` no longer defines `FACTORS`, `SCHEME`,
`validate_factor`, `round_to_grid` or `on_grid`. It imports
`CONDITION_QUANTISE_FACTORS`, `CONDITION_QUANTISE_SCHEME`,
`validate_condition_factor` and `round_to_condition_grid`. Forests keeps its
own policy: the seeded draw, `--quantise-factor`, and which conditions it
creates. A literal seed → factor test landed first, in its own commit, so the
draw cannot move. Closes #185.

## Spec

### Intent and Rationale

- One owner for the grid convention across the family (Lamarck moved in
  NEAT-AI-Lamarck #326). Core's constants and rounding rule match Forests'
  old ones, so no grid point moves.
- The issue was blocked until Rebase cut a release on core ≥ v0.44.10. Rebase
  v0.1.28, which pins core v0.45.1, now exists (its PR #163 merged
  2026-12-16), so both pins move together and `Cargo.lock` keeps a single
  `neat-core`.

### Essential Design Decisions

- **Core's `on_condition_grid` is not used on Forests' `f32` conditions.** Its
  tolerance, `1e-9 · max(1, |x|)`, is meant for `f64` values. A stored `f32`
  grid point can sit further than that from core's `f64` point: `0.35f32` is
  about 6e-9 away. So `on_f32_grid(x, f)` checks
  `round_to_condition_grid(f64::from(x), f) as f32 == x` exactly. It uses
  core's rounding rule and adds only the `f32` storage step. The Spec reviewer
  rated step 2 "partial" for this, and judged the departure justified.
- Core's rounding gives the same `f32` value as Forests' old `round_to_grid`
  for every input, apart from the sign of zero. Both use the same 2^52 cut-off,
  ties go away from zero, and non-finite values pass through. Every caller
  either compares with `==` or drops zero coefficients, so the sign of zero
  never matters.
- `--quantise-factor` errors are now `--quantise-factor: <core's message>`, for
  example `--quantise-factor: condition factor must be at most 1, got 1.5`.
  The flag name is still first, as `ForestsConfig::validate`'s doc requires.
- The core 0.41–0.45 span needed two adaptations:
  - Core #977 retired `MEAN`, so a MEAN output now fails `parse_squash_name`
    and comes back as `GraftError::Compile`. The `UnsupportedOutputSquash`
    guard stays in case core adds a new aggregate.
  - Core added `CorpusIfError::FrozenTopology`. `readout/dead.rs` now treats
    it as a frozen mark, so it drops only that `IF`, as before.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@802733687a6d — since
  2026-12-15T23:10:44Z (issue opened) — 0 overlapping, 0 cited by an owner,
  0 delivered by this issue. Classification: **actionable**.
- Rebase v0.1.28's `rebase/Cargo.toml` pins `neat-core` tag `v0.45.1`. I read
  it through `gh api` at that tag.
- Core v0.45.1's aggregate set is MINIMUM, MAXIMUM and IF
  (`neat-core/tests/aggregate_squash_set.rs`). `CorpusIfError::FrozenTopology`
  is defined in `neat-core/src/prune_corpus_if.rs`.

## Evidence

This is a backend/library change with no UI. The evidence is the test suite and
the quality gate.

- `forests/src/quantise.rs::the_seeded_draw_is_pinned_to_literal_factors` pins
  seeds 0–11 to literal factors. It was added and passed on the old pins in
  commit 8eee2c1, before the swap, and passes unchanged after it.
- The existing quantisation tests in `forests/src/quantise.rs` keep their
  literal grid points and pass after the swap:
  - `grid_points_are_anchored_at_zero_and_stable`
  - `grid_edges_are_on_the_grid_ascending_and_deduplicated`
  - `a_hyperplane_keeps_direction_and_order_and_drops_zero_terms`
  - `the_gate_refuses_unstamped_and_off_grid_conditions`
- `./scripts/check-neat-core-version.sh` reports
  `OK neat-core 0.45.1 matches handled baseline 0.45.1`.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — `forests/src/quantise.rs` defines none of the five items above. — evidence: `forests/src/quantise.rs` (the five items are deleted; core's are imported at the top of the file) — reviewer: met
- **met** — Existing quantisation tests pass with unchanged grid points. — evidence: `forests/src/quantise.rs::grid_points_are_anchored_at_zero_and_stable`, `forests/src/quantise.rs::grid_edges_are_on_the_grid_ascending_and_deduplicated`, `forests/src/quantise.rs::the_seeded_draw_is_pinned_to_literal_factors`; 317 lib tests pass — reviewer: met
- **met** — `./quality.sh` passes. — evidence: full `./quality.sh < /dev/null` run on this branch, exit 0, "All quality checks passed!" — reviewer: missing — reason: the reviewer could not run commands. The gate was run here after the last code change and passed.
- **unrequested** — the `--quantise-factor` error text now carries core's wording after the flag name, and new assertions pin the prefix and cause (`forests/src/quantise.rs`, `forests/src/config.rs`) — reviewer: unrequested — reason: importing core's validation brings its message with it. The assertions protect the flag name the CLI promises.
- **unrequested** — the MEAN graft test now expects `GraftError::Compile`, with doc wording updated in `forests/src/graft.rs` and `docs/patch-format.md` — reviewer: unrequested — reason: the pin move the issue requires takes in core #977, which retired `MEAN`.
- **unrequested** — `forests/src/readout/dead.rs` maps `CorpusIfError::FrozenTopology` to a frozen mark — reviewer: unrequested — reason: the pin move takes in core's new variant. Without this mapping the existing test `a_frozen_if_is_left_out_while_the_other_if_flattens` fails.
- **unrequested** — docs, CHANGELOG and `neat-core.expected-version` entries, plus doc links repointed in `bins.rs`, `config.rs`, `xgboost.rs`, `run.rs` and `oblique.rs` — reviewer: unrequested — reason: these follow from the deletions and the pin move. The repository's version gate requires the baseline bump.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — the documented error contract was false: `docs/patch-format.md` said every walk refusal is `NoGraftAnchor` or `UnsupportedOutputSquash`, but a MEAN output is now `GraftError::Compile` — evidence: `docs/patch-format.md:202` — reason: fixed in this diff (commit 15d5d3b names `GraftError::Compile` for a squash core does not know)
- **clean** — Checked against CONTRIBUTING.md, since the repository has no `CODING-STANDARDS.md`:
  - CONTRIBUTING principles 1–6.
  - Pin agreement: a single `neat-core` in `Cargo.lock`, with the expected-version baseline and its reason.
  - `f32` rounding gives the same results as before, factor validation still accepts `(0, 1]`, and the scheme string is unchanged.
  - The seeded draw is unchanged.
  - Errors still name the flag.
  - Frozen-mark handling still drops only that `IF`.
  - No stale references remain, and `cargo fmt` and rustdoc links are clean.
  - Every changed test expectation still fails without its code.

## Test Plan

- **Added:** `forests/src/quantise.rs::the_seeded_draw_is_pinned_to_literal_factors`.
  It takes its expected factors from a literal table. It passed on the old pins
  in commit 8eee2c1 and passes after the swap.
- **Added assertions:**
  - `forests/src/quantise.rs::an_override_is_validated_and_used_as_given`: `1.5`
    fails with an error starting with the `--quantise-factor:` prefix and containing
    `at most 1`, and `0.0` fails with an error containing `greater than 0`.
    Every existing assertion is kept.
  - `forests/src/config.rs::defaults_validate_and_bad_values_name_the_flag`: the
    same prefix and cause text for `quantise_factor: Some(1.5)`.
- **Edited:** `forests/src/graft.rs::a_clamp_with_no_reachable_body_fails_closed`.
  - Obsolete behaviour: a MEAN output reaching the `UnsupportedOutputSquash`
    branch. Core #977 ("Reject the MEAN squash on load") removed MEAN from core.
  - What remains: the MEAN output still fails closed. The test now asserts
    `GraftError::Compile` and that the message names `MEAN`. The first half,
    MINIMUM over inputs → `NoGraftAnchor`, is unchanged.
  - No test reaches the `UnsupportedOutputSquash` guard, because core has no
    aggregate that can take that path.
- **Renamed only** (expected values unchanged; core's factor list is identical):
  - `forests/src/quantise.rs`, `forests/src/bins.rs`, `forests/src/xgboost.rs`
    and `forests/src/run.rs`: `FACTORS` → `CONDITION_QUANTISE_FACTORS`.
  - `forests/src/quantise.rs` and `forests/src/oblique.rs`: `on_grid` →
    `on_f32_grid`.
- **Unedited, guards the `dead.rs` change:**
  `forests/src/readout.rs::a_frozen_if_is_left_out_while_the_other_if_flattens`.
  It failed after the pin move and before the fix: the discard read "Flatten
  would break the frozen topology: frozen neuron dead-if changed its type or
  squash". It passes after the fix.
- **Result:** `./quality.sh < /dev/null` passed on commit b4359db, which holds
  every code change. The lib suite ran 317 passed, 0 failed, and all
  integration binaries passed. Later commits changed only docs and comments,
  and `./quality.sh` passed again on the final head.

Not done or not checked: Forests #184 (moving the patch types to Rebase's
shared ones) is separate work and is not in this PR. No live-scorer or GPU
performance run was done.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
