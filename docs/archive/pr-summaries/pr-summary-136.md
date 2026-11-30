## Summary

Adds `neat_ai_forests compare <control.jsonl> <treatment.jsonl>`. The command
encodes the predeclared exact-ranking A/B rule, so the training-host A/B ends
in a verdict the code computes, not one worked out by hand. The verdict is
`pass` when the treatment's improvement per wall hour is at least 1.5× the
control's, and `miss` below that; both exit 0. Arms that are not a clean
comparison get `invalid`, and a zero, negative or absent control figure gets
`unmeasurable`; both exit non-zero with the reasons on stderr.

The ranking implementation, journal fields and `report` rank-comparison rows
were merged earlier (#150, #151, #152) and are unchanged here. The production
A/B still has not run: this container again has no production champion or
corpus. Part of #136.

Owner step: on the training host, run the frozen control and treatment
commands in `docs/benchmarks.md` ("Production A/B status and decision rule"),
then `neat_ai_forests compare runs/cohort-control/experiments.jsonl runs/cohort-exact/experiments.jsonl`.
Record the verdict and both arms' figures in `docs/benchmarks.md`.

## Spec

### Intent and Rationale

- Earlier runs could only re-record that production inputs are missing. This run instead makes the remaining owner step mechanical and ends it in one owner of the 1.5× rule (`compare::decide`).
- Each arm's figures come from the existing `report_from_lines`, so `compare` recomputes nothing that `report` already owns.

### Essential Design Decisions

- A control improvement per wall hour that is zero, negative or absent gives `unmeasurable`, not `pass` or `miss`. Read literally, "at least 1.5× control" passes any treatment when the control is 0 or negative. The existing benchmarks text already says such a case is reported "rather than dividing by zero or treating it as a pass".
- The arms may differ only in `rankingMode`, the five cohort-width knobs the protocol widens (`candidates`, `treeRoots`, `topK`, `magnitudeScales`, `comboCandidates`) and the path fields. The control's five width knobs must also equal `ForestsConfig::default()` (64 candidates, 8 tree roots, top-k 16, scales 1.0,0.5,0.25, 4 combinations), so "control is today's defaults" is enforced for the width knobs. Other settings are only required to match between the arms; `compare` does not check them against defaults. A difference in any other `config` key, the seed, the source checksum, the corpus identity or `arms` makes the comparison `invalid`.
- A treatment experiment that did not run exact ranking makes the comparison `invalid`. That happens when a scorer without cohort support silently falls back to the legacy loop. A journal holding more than one run, any scorer failure and any baseline veto are also `invalid`.
- `invalid` is not a measurement. Every verdict other than `pass` leaves `--ranking-mode legacy` as the default.

### Undiscoverable Facts

- On container host `vibe-coder-26951`, a bounded search for `.bin` files over 10 MB and creature JSON over 2 MB found only cargo build artefacts and npm registry metadata. `/data` is absent, and no scorer, champion or corpus variables are set (`docs/benchmarks.md`, "Production-input recheck (30 November 2026)").
- The protocol needs two sequential 2700-second arms (5400 s), which is more than this run's whole remaining budget even if inputs had existed. On the completion-check retry, a second search found the same, with about 3900 s left.
- The defined `spec-reviewer` and `standards-reviewer` agents failed with HTTP 429 (`You've reached your Fable limit`). The same briefs were re-run on general-purpose sub-agents, which were given only the diff and the issue body (Spec) or the diff and `/workspace/CODING-STANDARDS.md` (Standards). This repository has no `CODING-STANDARDS.md` of its own.

## Evidence

Backend/CLI change; no visual surface.

```mermaid
flowchart LR
    C[control journal<br/>--ranking-mode legacy] --> R[report_from_lines]
    T[treatment journal<br/>--ranking-mode exact] --> R
    R --> V{clean comparison?}
    V -- no --> I[invalid, exit 1]
    V -- yes --> D{control Δ/h > 0?}
    D -- no --> U[unmeasurable, exit 1]
    D -- yes --> X{treatment / control ≥ 1.5}
    X -- yes --> P[pass, exit 0]
    X -- no --> M[miss, exit 0]
```

- `forests/src/compare.rs`: `decide`, `compare_lines`, `compare_journals` and 24 unit tests. Every journal-based test starts from real `run_forests` journals (legacy and exact arms) built on the shared run-loop fixture and `baseline::fake::CohortScorer`.
- `forests/tests/compare_cli.rs`: the binary's `invalid` exit code, JSON stdout and stderr reasons, the read-error path and `--help`.
- Provenance: #136 (Rank every graft candidate exactly on the full corpus with scorer delta mode, and retire the 5 % screen for them).

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **missing** — A/B on the production protocol in `docs/benchmarks.md` (same creature, seed and budget; control is today's defaults). Report Δscore per wall hour, acceptances, candidates scored exactly per iteration, and the wall split. — reviewer: missing — reason: a second search on this retry again found no production champion, corpus or scorer. The two 2700-second arms (5400 s) are longer than the roughly 3900 s this pass had left. `compare` is tooling for the owner-step run, not the run itself.
- **met** — Journal fields for the new path, and a `report` row comparing exact rank with what the 5 % screen would have ranked. — evidence: `forests/src/report.rs` (`exact_candidates_per_iteration`, `rank_comparisons`), merged in #152 and unchanged here — reviewer: met
- **partial** — Predeclared success: Δscore per wall hour at least 1.5× control. Otherwise record the negative result in `docs/benchmarks.md` and keep the old path as the default. — evidence: `forests/src/compare.rs::tests::one_and_a_half_times_passes`, `forests/src/compare.rs::tests::just_under_one_and_a_half_times_misses`, `forests/src/compare.rs::tests::decide_boundaries` — reviewer: partial — reason: the rule is now code and legacy stays the default, but no ratio was measured. Missing data is not a negative result, so there is nothing to record as one.
- **met** — Send the whole cohort to one full-corpus delta call. No sample screen for graft candidates, so no screen false negatives. — evidence: `forests/src/run.rs` exact cohort path (#152) — reviewer: met
- **missing** — Widen the cohort (`--candidates`, `--tree-roots`, magnitude variants, combinations) until that call costs about what `promote` costs today. — reviewer: missing — reason: the width flags exist, but no production `promote` cost has been measured and no width tuned against it. The treatment widths in `docs/benchmarks.md` are labelled illustrative and not production-tuned.
- **met** — Keep acceptance boring: the winner is still re-scored standalone, in the same call as its parent, before `best.json` is replaced. Delta scores rank; they do not accept. — evidence: `forests/src/run.rs` exact winner verification (#152) — reviewer: met
- **met** — Keep `--explore-quota` semantics so the journal can still report what the old screen would have rejected. — evidence: `forests/src/journal.rs` `record_scoring` hypothetical screen fields (#152) — reviewer: met
- **unrequested** — The `compare` subcommand (`forests/src/compare.rs`, `forests/src/main.rs`, `forests/src/lib.rs`, `forests/tests/compare_cli.rs`), its validity gates and its `invalid`/`unmeasurable` verdicts. — reviewer: unrequested — reason: makes the predeclared 1.5× decision one coded owner, and refuses arms that would break the issue's "same creature, seed and budget".
- **unrequested** — The host recheck section in `docs/benchmarks.md` (with this retry's second search and the corrected recheck date in the status paragraph), plus the README, CHANGELOG and module-table entries for the new subcommand. — reviewer: unrequested — reason: records why the A/B did not run this time, and documents the new CLI surface as the repository's README contract requires.
- **unrequested** — `forests/src/run.rs` test module and `fixture()` made `pub(crate)`. — reviewer: unrequested — reason: lets the compare tests reuse the real run-loop fixture instead of copying it. Both stay under `#[cfg(test)]`.

On the completion-check retry, the Spec reviewer was re-run on a general-purpose sub-agent over the new diff and the issue body. It downgraded the cohort-width criterion from `partial` to `missing`, and that verdict is recorded above. It also asked whether host-search logs belong in `docs/benchmarks.md`. They stay there, because the protocol's own status paragraph points to them as the reason no production result exists.

The Spec reviewer also judged the zero-control case to be implemented wrongly against the literal "at least 1.5× control". The author keeps `unmeasurable`, for the reason given under Essential Design Decisions. Its note that `compare` does not check that the control uses today's defaults is answered in two parts. The whole-config check requires the arms to match except for the five width knobs, the mode and the paths. A separate check, added after a later review, refuses a control whose five width knobs differ from `ForestsConfig::default()`. Settings outside those five that both arms share (for example `--min-improvement`) are not compared with defaults; the frozen control command in `docs/benchmarks.md` owns them.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — The prose claim that arms differing in "anything but the ranking mode" are refused was broader than the code, which checked only three config keys (Prose about the PR's own change) — evidence: `forests/src/compare.rs:216` — reason: fixed in this diff. Every config key outside `MAY_DIFFER` is now compared, and the module doc, `README.md` and `docs/benchmarks.md` now list what is compared and name the four exempt path keys (`creature`, `trainingData`, `outputDir`, `cacheDir`); covered by `forests/src/compare.rs::tests::refuses_unlisted_config_difference_but_allows_cohort_width`.
- **violation** — An appended journal (two runs) was read as one, which inflates improvement per wall hour (Fail loud) — evidence: `forests/src/compare.rs:130` — reason: fixed in this diff. More than one `RunHeader` or `Summary` is now `invalid` (`forests/src/compare.rs::tests::refuses_appended_journal`).
- **violation** — The `"compare"` entry added to the README help contract cannot fail without the subcommand — evidence: `forests/tests/readme_contract.rs:24` — reason: fixed in this diff. The edit is reverted, and `forests/tests/compare_cli.rs::help_mentions_both_positionals` is the guard.
- **violation** — The valid-pair test computed its expected verdict by calling `decide` (tautological test, enforced by review) — evidence: `forests/src/compare.rs:410` — reason: fixed in this diff. That assertion is removed, and literal `Pass` (ratio 1.5) and `Miss` (ratio 1.45) outcomes are asserted.
- **clean** — Review-enforced rules checked: dummy and "how" tests, and "Check where you insert". Also compliant: no test-only production members, DRY (the 1.5× rule lives only in `decide`/`REQUIRED_RATIO`), Australian English, CLI exit codes matching the docs, the docs owed by the change, and config key names matching the `ForestsConfig` serialisation. The optional findings were also taken up: stderr reason text is asserted, read errors name the arm, and the README `unmeasurable` wording is fixed.

## Test Plan

- Added: `forests/src/compare.rs` unit tests (24), covering:
  - the ratio boundaries;
  - concrete `Pass`/`Miss`;
  - `unmeasurable` for a zero control and for an absent treatment figure (the treatment's timestamps are pinned so the report's wall-time fallback cannot depend on the clock);
  - one refusal per rule, each changing one thing in a real legacy/exact journal pair and asserting the specific reason: seed, checksum, corpus, timeout, `scorerArgs`, an unlisted config key (`minGain`) while `topK`/`candidates` may differ, `arms`, a non-object config, a control whose width knobs are not today's defaults (each of the five), swapped modes, a missing summary on either side, an appended journal, a treatment that fell back to legacy, a scorer failure and a baseline veto;
  - read-error prefixes.
- Added: `forests/tests/compare_cli.rs` (3 tests): `invalid` exit code, JSON and stderr reasons; read error naming the path; `--help`.
- No existing test changed in behaviour. `forests/tests/readme_contract.rs` is byte-identical to the base.
- Not covered through the binary: the exit-0 path for `pass`/`miss`. A valid journal pair can only be produced with a scorer, and the integration tests have none. The mapping is `AbVerdict::is_decided`, which `forests/src/compare.rs::tests::verdict_names_and_decided_flag` covers.
- `timeout 1700 ./quality.sh < /dev/null` on the working tree after the merge of `Develop` and the neat-core v0.25.2 / Rebase v0.1.14 pin move: all checks passed (233 unit tests, integration/contract tests, Clippy, fmt, docs, lint). `neat-core.expected-version` was raised to 0.25.2 so the release-pin gate (`scripts/check-neat-core-version.sh`, `scripts/test-check-neat-core-version.sh`) passes; no Forests source change was needed for that bump. `NEAT_SCORER_BIN` is unset in this container, so `real_scorer` ran without a real scorer and TypeScript parity was not exercised.

Delivery checklist:

- [x] Encode the predeclared 1.5× rule and clean-comparison checks as `compare`.
- [x] Document the owner step ending in `compare`.
- [ ] Production width tuning, then sequential seed-1 2700-second control and treatment trials on the training host.
- [ ] Record the `compare` verdict and both arms' figures in `docs/benchmarks.md`.

Not done: the production A/B, production width tuning, a real-scorer run, TypeScript parity and CI verification. Risk: production improvement per wall hour for exact ranking is still unknown, and the default stays legacy.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
