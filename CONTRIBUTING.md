# Contributing to NEAT-AI-Forests

## Repository layout

```text
parent/
├── NEAT-AI-scorer/    # build it for integration tests: cargo build --release
└── NEAT-AI-Forests/   # neat-core and neat-ai-rebase come from their release tags
```

`forests/Cargo.toml` pins `neat-core` and `neat-ai-rebase` to release tags, so
the workspace builds with no sibling checkout of either (Issue #105). CI moves
both pins to the latest release on every PR with `scripts/family-pins.sh`.
`scripts/hold-core-pin.sh` then holds the `neat-core` pin at the release
`neat-ai-rebase` still carries, so a core release ahead of Rebase's own pin
cannot lock two `neat-core` copies. `neat-core.expected-version` records the
last handled neat-core version; `scripts/check-neat-core-version.sh` reads the
pinned version out of `Cargo.lock` and fails on an unhandled breaking bump.

## Prerequisites

- Rust pinned by `rust-toolchain.toml` (rustup resolves it automatically).
- `shellcheck`, `codespell` (`pip install --user codespell`),
  `cargo install cargo-deny --locked`; optionally `markdownlint-cli2` and
  `actionlint` (CI runs them regardless).
- For `forests/tests/real_scorer.rs` and `forests/tests/stored_scores.rs`: a
  built `rust_scorer` at `../NEAT-AI-scorer/target/release/rust_scorer` or
  `NEAT_SCORER_BIN=…`. The tests print a skip notice and pass when it is
  absent, but fail when `NEAT_SCORER_BIN` names no file. CI builds the
  NEAT-AI-scorer commit pinned as `SCORER_COMMIT` in
  `.github/workflows/ci.yml` and always runs them.
- For the `gpu` feature: a native wgpu adapter (Metal on macOS). The parity
  test skips without one.

## Local gate

```bash
./quality.sh < /dev/null
```

mirrors CI: shell syntax + shellcheck, the hermetic tests for
`scripts/runlib.sh`, `scripts/sync-core-helpers.sh` and
`scripts/check-neat-core-version.sh` and `scripts/hold-core-pin.sh`
(`scripts/family-pins.sh` is NEAT-AI-core's
file and is tested there), the neat-core pin gate, codespell,
markdownlint, actionlint, cargo-deny, `cargo fmt --check`, clippy with
`-D warnings -D clippy::filter_next -D clippy::collapsible_if`,
`cargo test --all-features`, rustdoc with `-D warnings`.

## Principles every change must keep

1. The supplied creature is never written to.
2. Only a full-corpus NEAT-AI-scorer result can accept a candidate; proxies,
   samples and GPU gains rank only.
3. `best.json` is never worse than the opening authoritative baseline.
4. Every strategy names itself honestly in provenance.
5. Scorer failure, malformed output or baseline disagreement means no winner.
6. Bump `forests/Cargo.toml` `version` for binary-affecting changes and note
   them under `[Unreleased]` in `CHANGELOG.md`.
