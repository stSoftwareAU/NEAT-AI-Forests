## Summary

Before: a NaN or infinite target, or a NaN or infinite incumbent output, gave a
non-finite residual. `compute_residuals` then made `localMse` non-finite, and
an output with no finite record kept `min = +inf` and `max = -inf`.
`ResidualCache::write` serialised the header with `serde_json`, which writes
those values as `null`, so the sidecar was written without error but `read`
always failed with `Corrupt`. Every later `ensure_residual_cache` call
activated the whole corpus again and wrote another unreadable sidecar. The run
then went on with a NaN local MSE, and `establish_baseline` reported parity as
`verified: |Δ|=NaN`, because NaN fails every `>` comparison.

After: no sidecar that cannot be read back is ever written, and no non-finite
value passes silently.

- `ResidualCache::write` refuses with a new `ResidualError::NonFinite` and
  writes nothing, not even the `.cache.tmp` file, when any residual,
  correction or header statistic is NaN or infinite. The message names the
  first record and output, for example `record 3 output 0: residual NaN is not
  finite`, or the header field, for example `header field stats[1].min is inf`.
  It also counts the affected records of each output (`2 of 8 records on
  output 0, 1 of 8 records on output 1`) and names the path it did not write.
- `ensure_residual_cache` returns that error instead of persisting a sidecar,
  so `run` and `export-matrix` stop with it before the baseline, and every
  repeated call refuses the same way.
- `ResidualCache::read` rejects a payload that holds a non-finite value as
  `Corrupt`, naming the record and output, so such a sidecar is rebuilt and
  never reused.
- `establish_baseline` refuses `Some(local_mse)` when the value is not finite,
  under both parity policies, before it calls the scorer.

How: the checks are in Rust. They are `ResidualCache::non_finite_payload`, which
scans both arrays in record order, residual before correction, and
`ResidualMeta::non_finite_field`, which walks every `f64` header field by its
JSON path. `write` runs both before it opens a file, and `read` runs the
payload check after it parses. `compute_residuals` and `stats_for` are
unchanged. The in-memory statistics still count non-finite records in
`nonFinite` for diagnostics, so the Issue #188 differential tests through the
corpus with NaN and infinite targets still pass bit for bit.

Closes #194

## Design notes

- **Refuse, do not represent.** The issue offers either an explicit
  representation or an explicit error. A non-finite residual means that a
  target or the incumbent's output is NaN or infinite. NEAT-AI-core's
  `calculate_score` refuses a NaN or infinite average error
  (`AverageErrorNaN`, `NonFiniteAverageError`), and Forests'
  `scorer::validate_scores` refuses a non-finite score or error, so a run on
  such a corpus cannot get an authoritative baseline anyway. Encoding NaN as a
  sentinel or a string would let a cache persist with a parity proxy that can
  never match the scorer. Refusing at the write names the bad record before any
  scorer time is spent. This follows CONTRIBUTING principle 5: malformed output
  means no winner.
- **Where the refusal sits.** The refusal is at the write, not inside
  `compute_residuals`. Every production path (`run`, the post-acceptance
  recompute in `run`, and `export-matrix`) goes through
  `ensure_residual_cache`, and so through the write. `compute_residuals` keeps
  its existing contract (non-finite records are counted in `nonFinite` and left
  out of the statistics), which the frozen Issue #188 oracle and its corpus
  tests pin.
- **Wire format and versions.** `FORMAT_VERSION` and `ALGORITHM_VERSION` stay
  at 1, and the byte layout is unchanged. No sidecar that could be read before
  holds a non-finite value. A non-finite residual always made `localMse`
  `null`, and a non-finite correction on a finite residual always made
  `correctionMse` `null`. The new read check therefore invalidates no readable
  sidecar. An unreadable sidecar left on disk by an older build reads as
  `Corrupt` as before. The rebuild then refuses with the named record instead
  of writing another one.
- **New error variant.** `ResidualError::NonFinite` is added to the public enum,
  and its `Display` begins `residual cache refused:`. In this crate only
  `ensure_residual_cache` matches the enum, and it passes the new variant
  through rather than treating it as stale.
- **Left as it is.** `record_residuals` still sets the correction to `0.0`
  when `apply_unsquash` returns a non-finite pre-squash value. With a NaN or
  infinite target that record's residual is non-finite and is now refused. With
  a finite target at a squash asymptote (a logistic target of exactly 1.0) it
  is a search-signal choice that predates this issue, and the issue does not
  cover it.
- **Version:** `forests/Cargo.toml` goes from 0.1.76 to 0.1.77 (CONTRIBUTING
  principle 6), with a `[Unreleased]` `### Fixed` entry in `CHANGELOG.md` and
  the policy documented in `docs/caches.md`.

## Test plan

- [x] TDD. The `residuals::non_finite` tests and
  `baseline::tests::non_finite_local_mse_is_refused_under_every_policy` were
  written first and failed on the unchanged code. The only scaffold added
  first was the error variant, so that they compiled. They failed for these
  reasons:
  - `mixed_finite_and_non_finite_residuals_are_refused_by_name` and
    `an_all_invalid_output_is_refused_by_name`: "expected a non-finite
    refusal, got a cache (localMse NaN)".
  - `write_refuses_every_non_finite_header_field_by_name` and
    `write_refuses_a_non_finite_payload_value_by_record`: the write
    succeeded.
  - `read_rejects_a_non_finite_payload_as_corrupt`: `Ok(...)` with a NaN
    correction.
  - The baseline test: `Ok` with `parity: "verified: |Δ|=NaN within …"`.
- [x] Behaviour covered, through `ensure_residual_cache` on a real corpus with
  the identity creature:
  - Mixed finite and non-finite outputs, with NaN, `+inf` and `-inf` targets on
    two outputs. The error names `record 3 output 0` and the per-output counts.
    No sidecar or `.cache.tmp` file is left, and a second call gives the same
    error.
  - An output whose every target is NaN or infinite: `record 0 output 1` and
    `8 of 8 records on output 1`. The in-memory `min` is infinite, as it was.
  - The finite control round-trips through `write` and `read`, and a second
    `ensure_residual_cache` call reuses it unchanged.
  - Every header field is refused by name: `localMse`, the nine scalar
    `stats[j]` fields, the four `absQuantiles`, and a `topRecords` entry, on
    two outputs.
  - The payload checks name the residual, the correction, and the residual
    when both are bad at one index.
  - `read` rejects a sidecar whose correction bytes were patched to NaN.
  - The baseline guard covers NaN, `+inf` and `-inf` under `Abort` and `Skip`,
    with a finite positive control that still verifies.
- [x] Mutation evidence, done by hand with a mutate, test and restore script.
  Each mutant is killed by at least one new test:
  1. Drop the payload check in `write`: 3 tests fail.
  2. Drop the header check in `write`: 1 test fails.
  3. Drop `min` from the header fields: 1 test fails.
  4. Drop `topRecords` from the header fields: 1 test fails.
  5. Drop the read check: 1 test fails.
  6. Count by record instead of by output: 2 tests fail.
  7. Check the correction before the residual: 1 test fails.
  8. Ignore corrections in the counts: 1 test fails.
  9. Drop the baseline guard: 1 test fails.
  10. Guard only NaN, not infinity: 1 test fails.

  Mutants 7 and 8 at first survived the first draft of the tests. The payload
  test then gained its count assertions and the both-bad case.
- [x] `cargo +1.99.0 fmt --all -- --check`
- [x] `cargo +1.99.0 clippy --workspace --all-targets --all-features -- -D warnings -D clippy::filter_next -D clippy::collapsible_if`
- [x] `RUSTDOCFLAGS="-D warnings" cargo +1.99.0 doc --workspace --no-deps --all-features`
- [x] `cargo +1.99.0 test --workspace --all-features --no-fail-fast -- --test-threads=2`:
  331 of 332 library tests and every integration test pass. The one failure,
  `select::tests::ranked_outputs_match_the_pre_issue_190_digest` (the
  `hidden` digest), fails the same way on untouched `Develop` at 457ffbc on
  this host and passed in CI for #193. It does not touch residuals.
- [x] `./quality.sh`: the shell checks, script tests and the neat-core pin gate
  pass. Locally it stops at the codespell preflight, because codespell and
  cargo-deny are not installed on this host. The same thing happens on
  untouched `Develop`. CI runs both.
