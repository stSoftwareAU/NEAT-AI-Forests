## Summary

Before: `residuals::stats_for` built every finite |residual| of an output and
sorted the whole vector (descending magnitude, ties to the lower record index)
to read four quantiles, the top-1 % SSE share and the 32 top records. At 10M
records per output that was a full stable sort of 10M items, about 0.8 to 1.0 s,
with a sort scratch buffer on top of a ranking vector that a filtered `collect`
had regrown several times.

After: only the prefix those fields read is ordered. Every field is
bit-identical to before, including ties, signed zeros, NaN and infinite
records. The operation is 2.1x to 4.7x faster, depending on size and shape, and
allocates 4 times per call instead of 13 to 27. Cold sidecar builds are 1.10x
to 1.30x faster from 100K records up, and their peak memory at 10M records falls
from 484.9 MiB to 305.2 MiB.

How: a new helper, `select::order_prefix_and_ranks_by`, places the prefix of
`min(m, max(32, floor(m / 100)))` ranks in order, plus each quantile rank. That
prefix length is the one the issue gives. Ranks past the prefix are selected
largest first, each inside the range the previous selection left in front of
it. The prefix is then cut from what remains and sorted. The comparator is
unchanged. It is a total order here, because magnitudes are finite and
non-negative and record indices are unique, so unstable selection gives exactly
the stable sort's items. The rounding expression, the strict `>` tail
comparisons, the signed source values in `top_records` and the top-1 %
summation order are all unchanged. The ranking vector is now sized up front
(`Vec::with_capacity(finite count)`).

Closes #188

## Design notes

- **Selection direction differs from the issue's wording.** The issue says to
  select the remaining ranks "on disjoint suffixes". I measured that first:
  order the prefix, then select ascending ranks on the suffix past each one. It
  touched about 29M elements at 10M records (2.0x to 2.4x). Selecting the
  largest rank first and working inwards touches about 16M (10M, 5M, then 1M)
  and measured 3.0x to 3.6x. The selected ranges are still disjoint, and the
  output is the same bit for bit. The helper's doc comment states its
  preconditions: ascending ranks below `len`, which may repeat or fall inside
  the prefix. A `debug_assert` checks the order.
- **No helper in neat-core.** NEAT-AI-core has no selection or
  top-k helper, so this extends Forests' own `select.rs` (Issue #190). The
  existing #190 helpers are not changed.
- **`stats_for` is now `#[doc(hidden)] pub`** so the release benchmark can call
  it. No public contract changes. `ResidualStats`, the sidecar format and
  `ALGORITHM_VERSION` are unchanged, so existing sidecars stay valid.
- **Version:** `forests/Cargo.toml` 0.1.75 to 0.1.76 (CONTRIBUTING principle
  6), and a `[Unreleased]` CHANGELOG entry.
- **neat-core pin move.** CI's version-increment job moved the family pins to
  neat-core v0.46.13 and Rebase v0.1.29 on this branch, which tripped the
  breaking-bump gate. Following the earlier pin-move PRs, this PR records it
  in `neat-core.expected-version`. The 0.46.0 boundary is core #1008, which adds
  `NeuronExport::tags`. Forests builds every `NeuronExport` with
  `..Default::default()`, and `CreatureMeta::serialize_with` still writes each
  neuron's tags from the source, so output is unchanged and no source change
  was needed. Clippy and the full test suite pass against v0.46.13 with
  `--locked`. The benchmarks above were taken on v0.45.1. `stats_for` makes no
  neat-core calls.
- **Existing problem, not fixed here.** A residual that is not finite makes
  `local_mse` NaN or infinite. JSON writes that as `null`, so reading the
  sidecar back fails as corrupt, and it is recomputed on every run. The
  round-trip test uses finite residuals for this reason, and its doc comment
  says so.

## Measurements

These are indicative only, and nothing gates on them. The host is x86_64, an
Intel Xeon @ 2.30GHz with 4 vCPUs and 15.7 GiB RAM, running
`rustc 1.99.0 (b940084d7 2026-09-28)` in the release profile. It is a shared
cloud VM. The full tables, method and reading are in `docs/benchmarks.md`
under "Residual statistics selection (Issue #188)". Run these commands from
`forests/`:

```text
cargo run --release --example residual_stats_bench -- --repeats 5
cargo run --release --example residual_workload_bench -- --repeats 3 2>/dev/null
```

Operation: `stats_for`, one output, median of 5, interleaved ABBA against the
frozen reference in the same build:

| records | distinct | tied | skewed | allocs old/new | peak MiB old/new |
|---|---|---|---|---|---|
| 1K | 2.26x | 2.10x | 2.38x | 13 / 4 | 0.0 / 0.0 |
| 100K | 4.22x | 3.18x | 3.48x | 20 / 4 | 4.3 / 2.3 |
| 1M | 4.66x | 3.45x | 3.86x | 23 / 4 | 31.3 / 22.9 |
| 10M | 3.59x (957 to 267 ms) | 2.96x | 3.03x | 27 / 4 | 408.6 / 228.9 |

Enclosing workload: `ensure_residual_cache` and `compute_residuals`, 4
workers. The identical example file was built on `origin/Develop` (d1f123b) in
a separate worktree, and the two binaries ran ABBA. Each figure is the mean of
each arm's two medians, shown as old/new. The statistics digest of every row is
identical across all four runs.

| records | cold build | compute only | warm hit | cold peak MiB base / head |
|---|---|---|---|---|
| 1K | 0.76x to 0.97x (noise, about 0.35 ms total) | 0.67x to 1.18x | unchanged | 0.1 / 0.1 |
| 100K | 1.12x to 1.18x | 1.12x to 1.21x | unchanged | 5.1 / 3.1 |
| 1M | 1.10x to 1.23x | 1.12x to 1.34x | unchanged | 38.9 / 30.5 |
| 10M | 1.22x to 1.30x (3.8 s to 3.0 s) | 1.26x to 1.37x | unchanged | 484.9 / 305.2 |

The 1K rows mostly time thread spawns, and their spread is 5% to 25%. At that
size the statistics themselves take 0.012 ms against 0.025 ms. Warm hits never
compute statistics. Record activation dominates the rest of a cold build.

## Test plan

- [x] TDD. The differential tests and the frozen reference
  `forests/examples/support/residual_stats_reference.rs` (the old `stats_for`,
  verbatim apart from `pub`) were written first. They passed on the unchanged
  production code before `stats_for` was edited.
- [x] `residuals::differential::stats_match_the_pre_issue_188_reference` covers
  2,000+ comparisons and compares every `ResidualStats` field as bits:
  - lengths: 0 to 7, around 32, 64, 100, 200, 316 (where p90 first passes the
    prefix), 1000, 3199 to 3301 (around 3200, and where p99 passes the prefix),
    6401, 12345, 25600 and 51234
  - 1 to 3 outputs and 2 seeds
  - seven value kinds: distinct; heavy ties with both zeros; skewed with
    repeats; NaN and ±inf mixed in; nothing valid; signed zeros against ties;
    and 40 binary orders of magnitude, so a wrong top-1 % summation order shows
    in the bits

  Positive controls assert each branch is reached:
  - a quantile rank past the prefix
  - repeated quantile ranks
  - a tie straddling the prefix cut
  - a top-1 % share longer than 32
  - summation order visible in the bits
  - mixed and all-invalid columns
- [x] `residual_cache_matches_the_reference_for_any_worker_count`:
  `compute_residuals` on a two-file, three-output corpus with NaN, +inf and
  exact `-0.0` residuals. Chunk/worker pairs (512, 1), (100, 3) and (4096, 4)
  each equal the reference and each other.
- [x] `residual_cache_round_trips_the_reference_statistics`: a cold build, a
  warm hit and a re-read of the sidecar each equal the reference statistics
  bit for bit.
- [x] Helper tests: `order_prefix_and_ranks_by_places_what_a_full_sort_does`
  uses fixed and random ascending rank lists with repeats, ranks inside and
  past the prefix, prefixes 0 to `len + 1`, and the empty input.
- [x] Mutation evidence: each of the following 10 hand mutations made at least
  one new test fail, and all were reverted:
  - drop the prefix sort
  - drop the prefix cut
  - select the ranks in ascending order
  - drop the 32 floor
  - use a prefix of 32 only
  - drop the index tie-break
  - reverse the rank list
  - skip a rank equal to the prefix
  - use `>=` tail comparisons
  - read `top_records` from the magnitude instead of the signed source

  "Prefix of 32 only" survived at first. The lengths 25600 and 51234 and the
  wide-range value kind were added to kill it.
- [x] `cargo fmt --check`, clippy with the repo's flags (`--all-targets
  --all-features -D warnings ...`), `cargo doc -D warnings` and
  `check-neat-core-version.sh` are clean. `cargo test --workspace
  --all-features --no-fail-fast` passes every test target except one existing
  failure, described below.
- [ ] `./quality.sh` stops at its codespell preflight, because `codespell` is
  not installed on this host. `markdownlint-cli2`, `actionlint` and
  `cargo-deny` are missing too (dependencies are unchanged). The steps after
  codespell were run by hand, as above. CI runs all of them.
- Existing failure, also seen on untouched `Develop` (d1f123b) on this host:
  `select::tests::ranked_outputs_match_the_pre_issue_190_digest` fails on its
  `hidden` digest. The run had `1438aed1…` against an expected `fb8e908a…`, on
  x86_64 with AVX-512. The same test passes in CI. It looks
  machine-dependent, and this PR does not touch that path.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
