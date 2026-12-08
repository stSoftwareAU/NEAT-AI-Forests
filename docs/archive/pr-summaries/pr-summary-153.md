# PR summary — issue #153

## Summary

The compaction-migration audit (PR #166) and the owner's draft release
comparison (PR #170) both described core `v0.30.x` / Rebase `v0.1.17`–`v0.1.18`.
PR #171 has since moved Forests to core `v0.31.8` / Rebase `v0.1.22`. This
branch builds on PR #170's commit `3362d44`, keeping its measurements and raw
results unchanged, and merges `Develop`. It then brings
`docs/compaction-migration.md` to the current released pair and records the
version gate, hold-pin, real-scorer and TypeScript parity checks re-run at that
pair. `docs/compaction-release-performance.md` now scopes its timings to the
pair they measured. No runtime code, test, default or dependency pin changes.

Controlled-hardware performance acceptance is still outstanding. Part of #153.

## Spec

### Intent and Rationale

- The issue asks to "Verify native version/pins, existing parity and graft
  tests, performance and mixed producer artifacts". The audit's pin table had
  gone stale after PR #171, so this verifies the pair Forests actually ships.
- I built on the owner's open draft PR #170 rather than writing a parallel
  edit of the same document, so its release measurements stay intact and the
  two changes cannot conflict.

### Essential Design Decisions

- No compaction call is added. The audit (PR #166) found no existing Forests
  compaction, and the issue says "Do not add new calls where no compaction
  happened". PR #171's only Forests source change is two `graft.rs` comments.
- I took no new timings. On this shared host they would be indicative only, and
  the debug scorer used here is correctness evidence. The controlled
  before/after comparison is an owner step (below).
- I recorded the mixed producer/scorer evidence as it actually is. At the
  current pair, Forests and the scorer share core `v0.31.8`. The mixed
  core-version case is the earlier evidence (scorer on `v0.27.8` and `v0.31.1`).

### Undiscoverable Facts

- Intent revalidation: `reviewed Develop@faed09e461cc — since
  2026-11-26T07:32:58Z (issue opened) — 5 overlapping, 0 cited by an owner,
  0 delivered by this issue`. Classification: **partially superseded**. The
  listed commits (PR #166 audit and the follow-up verification and pin-sync
  docs) delivered the ownership audit. The remainder here is verification at
  the current pins, plus the open performance acceptance.
- NEAT-AI-core#779 closed on 1 December 2026, so this issue's dependency is
  met. The parent NEAT-AI-core#775 closed on 7 December. The family
  performance gate NEAT-AI-core#780 is open and itself waits on this issue, so
  deferring #153 on it would deadlock.
- Core `v0.31.8` was published on 7 December 2026 at 10:22 UTC and Rebase
  `v0.1.22` at 10:39 UTC. Neither is a pre-release. Rebase `v0.1.22`'s
  `Cargo.lock` locks the same core commit `bc52aca…`.
- Owner step: repeat the before/after release protocol in
  `docs/compaction-release-performance.md` on controlled hardware against the
  pinned pair current at that time.

## Evidence

Documentation and verification only; no UI or runtime change.

```mermaid
flowchart LR
    A["PR #166 audit<br/>v0.30.1 / v0.1.17"] --> B["PR #170 draft<br/>release timings at v0.30.2 / v0.1.18"]
    B --> C["PR #171<br/>pins to v0.31.8 / v0.1.22"]
    C --> D["this branch<br/>re-verified at v0.31.8 / v0.1.22"]
    D -.-> E["owner step<br/>controlled-hardware timings"]
```

Checks run on this branch (aarch64 Linux shared host, Rust 1.99.0):

- `scripts/check-neat-core-version.sh`: `OK neat-core 0.31.8 matches handled
  baseline 0.31.1`.
- `scripts/hold-core-pin.sh`: `OK one neat-core (0.31.8) in Cargo.lock —
  nothing to hold`.
- `scripts/test-check-neat-core-version.sh`: 20 passed, 0 failed.
  `scripts/test-hold-core-pin.sh`: 21 passed, 0 failed.
- `forests/tests/real_scorer.rs`: 7 passed with `NEAT_SCORER_BIN` set to a
  debug build of NEAT-AI-scorer `00734b04` (`rust_scorer` 1.1.116, core
  `v0.31.8`).
- `forests/tests/ts_parity.rs`: 2 passed with `NEAT_AI_TS_ROOT` set to NEAT-AI
  `44dae0ee` and Deno 2.9.8. With the variable unset they skip, and that run is
  not counted.
- `./quality.sh < /dev/null`, with both prerequisites set, ran on head commit
  `1255e4c` and exited 0. It covered shellcheck, the shell contract suites,
  codespell, markdownlint (33 files, 0 issues), actionlint, cargo-deny, strict
  clippy, the 271 unit tests, the integration suites (including 7 real-scorer
  and 2 TypeScript parity tests) and rustdoc.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **partial** — "Verify ... performance" — evidence:
  `docs/compaction-release-performance.md`,
  `docs/compaction-release-benchmark-2026-12-07.json` — reviewer: partial —
  reason: release-build before/after timings are recorded, but only on a shared
  VM, three repeats per arm, for the older `v0.30.2` / `v0.1.18` pair; the
  pinned `v0.31.8` / `v0.1.22` pair has no timings and the controlled-hardware
  comparison is still an owner step.
- **missing** — "Follow the parent release contract" (family performance
  acceptance: "No regression; demonstrate speedup") — reviewer: missing —
  reason: all four current cohort medians are slower (+1.0% to +5.6%) with
  overlapping ranges, so no regression is not established and no speedup is
  shown; this needs the same controlled-hardware measurement.

## Test Plan

- No test was added, edited or removed. The change touches docs only, and the
  existing `forests/tests/docs_contract.rs` (4 passed) and
  `forests/tests/readme_contract.rs` (9 passed) still pass.
- The full `./quality.sh` exited 0 on `1255e4c`, as listed under Evidence.

Not done: no new release-mode timings, and no controlled-hardware comparison.
The scorer used was a debug source build, not an installed production binary.
