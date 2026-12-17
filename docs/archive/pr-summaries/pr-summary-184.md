# PR Summary — Issue #184

## Summary

Forests now uses NEAT-AI-Rebase's patch types and graft helpers instead of
keeping its own copies. `forests/src/patch.rs` is a re-export of
`neat_ai_rebase::patch`, and `quantise.rs` re-exports Rebase's `FactorSource`
and `QuantiseProvenance`, which `Provenance::quantise` carries. `config.rs`
re-exports Rebase's `GraftConstants`. `graft.rs` calls Rebase's
`allocate_ones`, `with_constants` and `resolve_anchor`, and `run.rs` calls
Rebase's `graft_anchor`. `to_rebase_patch` and its JSON round trip are deleted,
so accepted patches go straight into Rebase's `PatchLog`. The pins are
unchanged: Rebase v0.1.28 (which contains Rebase PR #163) on neat-core v0.45.1.
Closes #184.

## Spec

### Intent and Rationale

- The patch format and patch id must be identical in both repositories: the
  graft names its neurons `forest-<id>-…`, and that name is how Rebase finds a
  patch already on a champion. One definition makes drift impossible, where the
  old round trip could only detect it at run time.
- `patch.rs` stays as a re-export module, so the many `crate::patch::…` and
  `neat_ai_forests::patch::…` paths keep compiling without churn.

### Essential Design Decisions

- Rebase's `GraftHelperError` maps onto the `GraftError` variants grafting
  returned before: `NoAnchor` → `NoGraftAnchor`, `UnsupportedOutputSquash` →
  `UnsupportedOutputSquash`, `UnknownSquash` → `Compile` (with the same
  neat-core parse text), and `NoFreeName` → `UuidCollision`
  (`forests/src/graft.rs`, `impl From<GraftHelperError> for GraftError`).
- Forests keeps its own `IfCorrection`, `GraftOptions`, `Emitter` and graft
  body. Rebase's `IfCorrection` has no serde or clap derives, and Forests'
  config and CLI need both. Rebase's emitter grafts version-1 shapes only, but
  Forests also grafts refinements, hidden-neuron terms and linear leaves. The
  issue lists only `graft_anchor`, `free_one_names`, `allocate_ones` and
  `with_constants` as duplicates.
- Three behaviour changes come with Rebase's code:
  - The iteration-start "output N cannot take a graft" warning, and the anchor
    errors `hidden::eligible_sources` and the leaf refit report as text, now
    use Rebase's wording.
  - `--graft-constants` per-value help text is now Rebase's. The values and
    JSON spelling are unchanged.
  - Rebase's `Patch` reads JSON with no `provenance` field as default
    provenance, which Forests used to reject.

  All three are recorded in the CHANGELOG.

### Undiscoverable Facts

- Intent revalidation: review — reviewed Develop@7f800f74a90c — since
  2026-12-15T23:10:43Z (issue opened) — 1 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: **actionable**. The overlapping
  commit is #185 (#186), which moved `graft.rs` to neat-core's quantisation
  helpers and does not touch the patch types or graft helpers. The two
  "not checked" `rebase/src/*` paths live in NEAT-AI-Rebase. I read them at
  tag v0.1.28, where they hold the shared definitions.
- Rebase PR #163 merged on 2026-12-16 (merge commit `112469e`) and was
  released as v0.1.28, the tag Forests already pins. Its PR checks, including
  Rebase's "Quality Checks" job, all passed.

## Evidence

This is a library refactor with no UI. The evidence is the test suite.

- `forests/tests/patch_wire_form.rs` pins the literal JSON, id, version and
  round trip for six patch shapes:
  - a stump with full provenance, including `quantise`, plus its `neuron_tag`
    and `run_tag`
  - a stump with default provenance
  - a depth-2 tree with an oblique condition
  - refinements on both branch roles
  - a hidden-source condition
  - linear-leaf slopes

  It was committed alone in `608d7a8` and passed on the old Forests types. It
  passes unchanged on Rebase's types.
- `./quality.sh < /dev/null` passed on `6706d46`, the commit that holds every
  code change: 310 lib tests, all integration suites, clippy, rustdoc and
  markdownlint. Later commits change only Markdown, and markdownlint and
  codespell pass on them.

```mermaid
flowchart LR
    R[neat_ai_rebase::patch] -->|pub use| P[forests patch / quantise]
    F[neat_ai_rebase::forest] -->|allocate_ones, with_constants, resolve_anchor| G[forests graft]
    F -->|graft_anchor| RUN[forests run]
    P --> E[enhancements: PatchLog::accept_combo, no round trip]
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — `forests/src` defines no `Patch`, `Node`, `Condition` or `Term` type and no JSON round trip to Rebase's patch. — evidence: `forests/src/patch.rs` (re-export only), `forests/src/enhancements.rs` (`to_rebase_patch` deleted; `accept` passes patches to `accept_combo`) — reviewer: met
- **met** — Forests produces the same patch JSON for its existing fixtures. — evidence: `forests/tests/patch_wire_form.rs::stump_with_full_provenance`, `forests/tests/patch_wire_form.rs::refinements_at_both_roles`, `forests/tests/patch_wire_form.rs::linear_leaf_slopes` and the other three tests, pinned on the old types in `608d7a8` and passing unchanged after the swap — reviewer: met — reason: the reviewer read the code and could not run the test. It ran here, in `./quality.sh`, and passed.
- **met** — `./quality.sh` passes in both repos. — evidence: Forests `./quality.sh < /dev/null` exited 0 ("All quality checks passed!") on `6706d46`; NEAT-AI-Rebase PR #163's "Quality Checks" job passed before it merged as v0.1.28 — reviewer: missing — reason: the reviewer could not run commands. The Forests gate ran here and Rebase's ran in its own CI.
- **unrequested** — the anchor-failure warning in `forests/src/run.rs` and the anchor errors in `forests/src/hidden.rs` and `forests/src/refit.rs` now carry Rebase's wording — reviewer: unrequested — reason: this comes with calling Rebase's `graft_anchor` and `resolve_anchor`, which the issue asks for. It is diagnostic text only, and the CHANGELOG records it.
- **unrequested** — `--graft-constants` per-value help text is now Rebase's (`forests/src/config.rs`) — reviewer: unrequested — reason: Rebase's `allocate_ones` takes Rebase's `GraftConstants`. The values and JSON spelling are unchanged.
- **unrequested** — patch JSON with no `provenance` now parses as default provenance — reviewer: unrequested — reason: Rebase's `Patch` has `#[serde(default)]` on that field. What Forests writes is unchanged.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — the documentation was inaccurate: the CHANGELOG said `graft_anchor` errors keep the old `GraftError` variants, but `graft_anchor` returns Rebase's `Incompatibility`, and the removal of the public `graft::graft_anchor` was not mentioned — evidence: `CHANGELOG.md:36` — reason: fixed in this diff (commit `52a010f` rewords the entry, and the `docs/architecture.md` Trusts column now names NEAT-AI-Rebase for `graft` and `quantise`)
- **clean** — Checked against CONTRIBUTING.md principles 1–6, since the repository has no `CODING-STANDARDS.md` and marks no rule as enforced by review only:
  - A single `neat-core` (v0.45.1) and `neat-ai-rebase` (v0.1.28) in `Cargo.lock`.
  - The error mappings match Rebase's `forest.rs` messages word for word.
  - `allocate_ones` still never reuses a frozen constant (#176).
  - `with_constants` computes the same `first_output` as before.
  - `run_tag` produces the same text as `canonical`.
  - The doc claims in `patch.rs`, `graft.rs` and `run.rs` ("refuse them and fail the bundle", confirmed against `patch_log.rs`), `docs/patch-format.md` and the README are true.
  - Every removed or edited test was checked for lost protection, and none was found.

## Test Plan

- **Added:** `forests/tests/patch_wire_form.rs` (6 tests), with literal JSON,
  id and version values captured on the old Forests types before the swap.
- **Removed: six unit tests in `forests/src/patch.rs`.** Their code moved to
  Rebase, whose `rebase/src/patch.rs` at v0.1.28 carries all six with the same
  assertions:
  - `stump_evaluates_with_strict_greater_than_and_nan_left`
  - `json_round_trip_and_id_ignore_provenance`
  - the refinement, hidden-source and linear-leaf round trips
  - `oblique_condition_accumulates_in_order`

  In Forests, `forests/tests/patch_wire_form.rs` pins the wire form and ids.
  The graft tests still compare `patch.evaluate` with the compiled creature.
- **Removed:** `enhancements::tests::translation_preserves_the_patch_id_and_its_provenance`.
  The function it tested, `to_rebase_patch`, no longer exists, because there is
  no translation. `accepted_patches_are_filed_in_order_and_never_twice` still
  asserts that the bundle's id equals `patch.id()`.
- **Edited (call target only, expected values unchanged):**
  `forests/src/graft.rs::the_anchor_walk_reports_the_neuron_and_the_gain` now
  calls `neat_ai_rebase::forest::graft_anchor`, the function `run.rs` calls.
  The `base_with_ones` helper uses Rebase's two-argument `with_constants`.
- **Error mapping coverage:**
  - `NoAnchor` → `NoGraftAnchor` and `UnknownSquash` → `Compile` (whose
    message must name `MEAN`) are covered by the existing graft tests,
    including `a_clamp_with_no_reachable_body_fails_closed`.
  - No test reaches `UnsupportedOutputSquash` or `NoFreeName`. Rebase
    documents both as unreachable with core v0.45: core has no such aggregate,
    and any finite creature has a free name.
- **Result:** `./quality.sh < /dev/null` passed on `6706d46` (lib 310 passed,
  0 failed; `patch_wire_form` 6 passed). Lib tests went from 317 to 310, the
  seven removed tests above. Markdown-only commits after that passed
  `markdownlint-cli2` and `./scripts/spell-check.sh`.

Not done or not checked: the remaining parallel graft code (`IfCorrection`,
`GraftOptions`, the emitter) stays in Forests, for the reasons under Essential
Design Decisions. Rebase's own `./quality.sh` was not run here; the evidence for
it is PR #163's CI. No live-scorer or GPU run was done.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
