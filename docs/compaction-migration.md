# Compaction migration audit

This is the Forests audit for [issue #153](https://github.com/stSoftwareAU/NEAT-AI-Forests/issues/153),
under the [family migration contract](https://github.com/stSoftwareAU/NEAT-AI-core/issues/775).
It covers Forests `1f521eee0b1ba918a1eb2a2afac4b0950113cb61`.

## Ownership and existing paths

Forests has no whole-creature compaction or structural cleanup implementation
to replace. Adding compaction to these paths would change existing behaviour,
which is outside this migration.

| Path | Existing operation | Compaction decision |
|---|---|---|
| `graft::graft_patch` | Builds canonical `IfNodeSpec` values and dispatches to `neat_core::graft_if_nodes` and `graft_relay_node`; validates the result with core | Keep the existing shared construction and validation |
| `refine` | Discovers existing trees and adds child corrections through grafting | No deletion or cleanup to migrate |
| `refit`, `readout` | Adjust existing weights and biases under their scoring strategy | Preserve the existing strategy; no compaction call |
| `enhancements` | Files accepted patches with Rebase's `PatchLog` | No local graph rewrite |
| `promote` | Serialises candidates, requests authoritative scoring and accepts verified improvements | `cleanup` removes temporary directories, not neurons |
| `baseline` | Serialises the incumbent through `neat_core::creature_to_json` | The local variable named `compact` is JSON text, not a compacted graph |
| `learnings/prune` | Prunes the learnings journal | Not creature pruning |

The neuron/synapse removals in `graft.rs` and `readout.rs` belong to test
fixtures, not production compaction. Existing construction, validation,
authoritative score acceptance and scheduling remain unchanged. Future
compaction rules belong to core, following the family contract. Producer
zero-edge work is separately tracked by [issue #160](https://github.com/stSoftwareAU/NEAT-AI-Forests/issues/160).

## Released dependencies (8 December 2026)

The committed manifest and lockfile resolve one copy of core:

| Dependency | Release | Locked commit |
|---|---|---|
| `neat-core` | `v0.31.8` | `bc52acadd2f5ad9052c6d0d66ed06bba8c306bd8` |
| `neat-ai-rebase` | `v0.1.22` | `1659f5b115c2ff3d8fdfc07cb2a4ac34fe65fdc4` |

Core's [API publication issue #779](https://github.com/stSoftwareAU/NEAT-AI-core/issues/779)
closed on 1 December 2026. Both pins are published releases: core
[`v0.31.8`](https://github.com/stSoftwareAU/NEAT-AI-core/releases/tag/v0.31.8)
was published at 10:22 UTC on 7 December, and Rebase
[`v0.1.22`](https://github.com/stSoftwareAU/NEAT-AI-Rebase/releases/tag/v0.1.22)
at 10:39 UTC that day. Rebase `v0.1.22` locks the same core commit, so
Forests carries one core type. Forests intentionally holds core at the version
used by the released Rebase dependency. Advancing core alone would introduce
two core types in the dependency graph. Follow the existing
[dependency update procedure](../CONTRIBUTING.md), including
`scripts/hold-core-pin.sh`, when Rebase publishes an updated compatible pin.

The pins reached this pair in three steps. The first family-acceptance
synchronisation moved the earlier `v0.27.4` / `v0.1.16` pair using
`scripts/family-pins.sh` followed by `scripts/hold-core-pin.sh`: the first
script selected core `v0.30.2`, and the second correctly held it at `v0.30.1`
because Rebase `v0.1.18` was not yet released. The family sync at `656db05`
then advanced both pins to `v0.30.2` / `v0.1.18`, the pair measured in the
[release-build comparison](compaction-release-performance.md). Finally
[PR #171](https://github.com/stSoftwareAU/NEAT-AI-Forests/pull/171)
(`faed09e`) moved them to the pair in the table above. That move crossed
core's breaking `0.31` boundary, where core #830 removed the `HYPOT` and
`HYPOTv2` squash names; `neat-core.expected-version` acknowledges it with the
`0.31.1` baseline. Its only Forests source change is to two comments in
`forests/src/graft.rs` that no longer name `HYPOT`: no compaction call,
construction, IF semantics, scorer acceptance or scheduling changed. None of
these moves used a local fallback or graph rewrite.

The earlier `v0.30.1` / `v0.1.17` pair passed `./quality.sh` on 5 December
2026 with `NEAT_SCORER_BIN` pointing to the actual scorer binary: shell
contracts, dependency audit, strict clippy, the full Rust suite including all
seven real-scorer tests, and rustdoc passed. The checked-in Rust `1.99.0`
toolchain was used. Actionlint passed locally; markdownlint remained a CI check
because its executable was unavailable. The scorer retained its released core
`v0.27.8` pin, so the integration check also covers mixed released producer
and scorer versions. The verification of the current pair is recorded under
[Verification at the current pins](#verification-at-the-current-pins).

The `Depends on #812` worker record in issue #153 names a Forests issue, while
the preceding deferral describes core PR #812. It must not be interpreted as
evidence of an outstanding Forests implementation dependency.

## Verification record

On 5 December 2026, against the audited revision:

- `scripts/check-neat-core-version.sh`: passed; core `0.27.4` is compatible
  with the handled `0.27.2` baseline.
- `scripts/hold-core-pin.sh`: passed without changes; one core is locked.
- `scripts/test-check-neat-core-version.sh`: 20 passed, 0 failed.
- `scripts/test-hold-core-pin.sh`: 21 passed, 0 failed.
- `cargo fmt --all -- --check`: passed.
- `cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
  -D clippy::filter_next -D clippy::collapsible_if`: passed.
- `cargo test --workspace --all-features --locked`, using the repository's
  Rust `1.99.0` pin: 271 unit tests, 27 other integration tests, two TypeScript
  parity fixtures and two doctests passed. Seven real-scorer tests returned
  early because their external binary was unavailable; they are not counted
  as scoring verification.
- A subsequent `NEAT_SCORER_BIN=/workspace/NEAT-AI-scorer/target/debug/rust_scorer
  cargo test --workspace --all-features --locked --test real_scorer -- --nocapture`
  passed all seven real-scorer tests with no skips. The scorer used its released
  core `v0.27.8` pin while Forests used `v0.27.4`, exercising mixed producer
  artifacts, graft/parity checks and full-corpus promotion acceptance.
- `quality.sh` prerequisites were installed after the first attempt. Shellcheck,
  all 98 shell contract assertions, codespell and the dependency advisory,
  licence and source checks passed. The complete gate then exited zero,
  including strict clippy, the full suite with the real scorer and rustdoc.
  Optional `markdownlint-cli2` and `actionlint` were unavailable locally;
  CI runs those checks.

This record does not claim family acceptance. A subsequent
[release-build comparison](compaction-release-performance.md) records the
7 December synthetic measurements and mixed-version authoritative scores.
Its overlapping timing ranges do not establish no regression; controlled
performance acceptance remains outstanding. The earlier real-scorer check used
a debug binary and is correctness evidence only. The real-scorer suite explicitly skips
when its binary is missing; a green skipped run is not scoring evidence.

No runtime code or dependency changes result from this audit, so it adds no
FFI/serialisation overhead and needs no runtime rollback. Any later dependency
upgrade remains independently revertible through the normal release-pin
procedure. Do not close the family acceptance gate on this audit alone.

## Verification at the current pins

On 8 December 2026, against the `v0.31.8` / `v0.1.22` pair above, on an
aarch64 Linux shared host with the checked-in Rust `1.99.0` toolchain:

- `scripts/check-neat-core-version.sh`: passed; core `0.31.8` matches the
  handled `0.31.1` baseline (patch-level drift).
- `scripts/hold-core-pin.sh`: passed without changes; one core (`0.31.8`) is
  locked.
- `scripts/test-check-neat-core-version.sh`: 20 passed, 0 failed.
- `scripts/test-hold-core-pin.sh`: 21 passed, 0 failed.
- `cargo test --locked --all-features -p neat_ai_forests --test real_scorer`
  with `NEAT_SCORER_BIN` set: all seven real-scorer tests passed with no
  skips. The scorer was a debug build of NEAT-AI-scorer commit
  `00734b0403a1104efbd5225bd0e1c11e3e6b96d1` (`rust_scorer` `1.1.116`,
  released core `v0.31.8`), binary SHA-256
  `0a376f5651a16d59677239a96080743443bc6773965bc64139e2c766c622034d`. It
  scored the creatures Forests produced (baseline, stump, deep, refined,
  refitted, hidden-split and linear-leaf grafts), covering graft parity and
  full-corpus promotion acceptance across separately built producer and scorer
  binaries. Both sides use the same core release here; the mixed core-version
  case is the earlier evidence above and in the release-build comparison.
- `cargo test --locked --all-features -p neat_ai_forests --test ts_parity`
  with `NEAT_AI_TS_ROOT` set to NEAT-AI commit
  `44dae0ee9fef2c493ccbe1fed6521a81a779753a`, Deno `2.9.8` and the same
  scorer: both TypeScript parity tests ran and passed without skips.

These are correctness and score-acceptance checks; the debug scorer gives no
timing evidence. On 9 December 2026 a
[release-build recheck](compaction-release-performance.md#recheck-at-the-current-pins-9-december-2026)
measured this pair (Forests `94f49eb`) against the pre-migration baseline in
ten alternating pairs, scored by a release scorer on core `v0.31.10`. It found
identical scores in both arms and no consistent slowdown on that shared host.
Performance acceptance still needs the controlled-hardware before/after
protocol that document describes, run against the pinned pair current at that
time.
