# Changelog

All notable changes to NEAT-AI-Forests are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Security

- **The secret scan is now NEAT-AI-core's shared one (NEAT-AI-core#1116).**
  `gitleaks.yml` calls core's action, so the whole family runs one pinned
  gitleaks version (now 8.30.1) and Dependabot moves it. A scan that cannot see
  the pull request's commits, or that has no rules, fails.
- **The Semgrep scan is now NEAT-AI-core's shared one (NEAT-AI-core#1106).**
  `semgrep.yml` calls core's action, so the whole family runs one pinned Semgrep
  version (now 1.175.0) and Dependabot moves it. A Docker Hub
  outage no longer fails the check: the same version is installed from PyPI.
- **CodeQL scans PRs into milestone branches (NEAT-AI-Discovery#2651).**
  `codeql.yml` ran only on PRs into `Develop`, so a milestone's sub-issue PRs
  were first scanned at the rollup. Its filter now includes `milestone/*`.
- **A crashed Semgrep scan now fails its check (NEAT-AI#4425).** `semgrep ci`
  exits 0 by default when Semgrep itself fails, so the check could pass without a
  completed scan. `semgrep.yml` now passes `--no-suppress-errors`.
- **Bot jobs no longer run scripts beside a push credential.** The
  `version-increment` job runs the NEAT-AI-core helpers it has just fetched, so
  it can now only read the repository; a separate `version-commit` job holds the
  push token and commits the patch, limited to the files the bump may change.
  Semgrep no longer receives a token it never used, codespell is installed from
  a hash-pinned requirements file, and a crates.io version under 24 hours old is
  held back by the pin move and the weekly dependency refresh. The family's own
  releases are never held.

### Added

- **Support-aware leaf shrinkage (Issue #202).** `--leaf-shrinkage off|bayes`
  and `--leaf-prior-strength K` fit constant residual leaves as the posterior
  mean `S/(n+K)` instead of `S/n`, in one estimator shared by the stump, tree,
  oblique, refinement and boosting searches, and rank splits by the gain of the
  applied value. Each setting left unset is drawn once per run from the seed
  (off or bayes at ½; `K` from 10, 100, 1000), on its own random stream;
  `--no-random-arms` turns the draw off and `off` or `K = 0` reproduces today's
  search exactly. The journal records the resolved settings and their outcome
  even when nothing is accepted, `forests-arms` gains `leaf-shrinkage`, shrunken
  patches carry a provenance note that survives replay and their neurons the tag
  `forests-leaf-shrinkage`, and `scripts/report-experiments.sh` groups runs and
  accepted patches by prior strength. `leaf_shrinkage_bench` measures it against
  the control, magnitude scales and the ridge refit: better on held-out records,
  slightly worse on verified improvement per hour (`docs/benchmarks.md`).

- **Grafts and refits honour frozen neurons and synapses (Issue #176).**
  `graft::gate_candidate(before, after)` runs
  `neat_core::check_frozen_topology` first and refuses a candidate with
  `GraftError::Frozen`; grafts, the leaf refit and the readout all pass through
  it, and only the refused candidate is discarded and journaled. A frozen
  shared constant is never reused, and a leaf with a frozen value synapse is
  left out of the refit. `frozen::frozen_weight_candidates` is the explicit
  one-value lever. Pins move to neat-core v0.40.0 and Rebase v0.1.27.

- **Every new condition is quantised to a per-run factor (Issue #177).** One
  factor per run, drawn from `0.01`, `0.025`, `0.05` and `0.1` by the seed or
  set with `--quantise-factor`, sets a zero-anchored grid that the bin edges,
  hidden-neuron columns, oblique hyperplanes and XGBoost imports are put on
  before split search and leaf fitting; a patch with an off-grid condition is
  discarded before grafting. Condition neurons and the published creature are
  tagged `forests-quantise-factor`, the journal's run header records the
  factor even when nothing is accepted, replays keep their own, and
  `scripts/report-experiments.sh` groups runs and accepted patches by factor.
  The policy is NEAT-AI#4272 principle 14.

### Changed

- **The bot's commit goes through core's shared `bot-push` action
  (NEAT-AI-core#1105).** `version-commit` had its own copy of the commit and
  push. A refused push still fails the job, and the commit is now rebased onto
  anything that reached the branch meanwhile.

- **The scorer is compared with stored TypeScript scores (Issue #210).**
  `forests/tests/ts_parity.rs` ran NEAT-AI's TypeScript scorer through Deno
  beside `rust_scorer`. The TypeScript package is being retired, so its scores
  and errors were taken once, from release 9.1.112, and stored in
  `forests/tests/fixtures/typescript-scores.json`.
  `forests/tests/stored_scores.rs` holds `rust_scorer` to them within `1e-6`
  for the same 19 creatures, and `scripts/ts-parity.sh` is gone. CI now builds
  `rust_scorer` at a pinned commit, so these tests and
  `forests/tests/real_scorer.rs` run there instead of skipping, and a
  `NEAT_SCORER_BIN` that names no file fails them.

- **Dependabot moves the Markdown lint pin to each core release
  (NEAT-AI-core#1081).** The new `.github/dependabot.yml` runs the
  `github-actions` updater weekly, allowed only NEAT-AI-core, with no cooldown
  for `stSoftwareAU` modules (NEAT-AI-Backpropagation#261). The pin's trailing
  comment now names the core release the SHA is (`v0.47.15`), so Dependabot
  rewrites the SHA and the comment together instead of someone editing them by
  hand.

- **The Markdown lint calls NEAT-AI-core's shared action
  (NEAT-AI-core#1079).** `markdown-lint.yml` keeps its `markdownlint` job,
  triggers and draft gate but replaces its own checkout, Node setup and
  markdownlint-cli2 install with
  `stSoftwareAU/NEAT-AI-core/.github/actions/markdown-lint`, pinned to a core
  commit SHA as the organisation requires for every action, so the
  whole family runs one pinned markdownlint-cli2 (now 0.23.3, was 0.22.1) on
  an exact patched Node. The globs and rules still come from this
  repository's `.markdownlint-cli2.yaml`. The automatic release-pin move takes
  the pins to neat-core v0.47.11 and Rebase v0.1.31 here; the 0.47 boundary
  (`CreatureError::DuplicateNeuronUuid`) needs no source change and is
  acknowledged in `neat-core.expected-version`.

- **Residual statistics select instead of sorting every record (Issue #188).**
  `residuals::stats_for` no longer sorts every finite |residual|. It orders
  only the retained prefix of `max(32, records / 100)` records, which is
  enough for the top records and for summing the top-1 % SSE share in the same
  order as before. Each quantile rank past that prefix is selected, largest
  first, inside the range the previous selection left in front of it, and the
  prefix is cut from what remains (`select::order_prefix_and_ranks_by`). The
  ranking vector is also sized up front instead of regrown. Every field is bit-identical to before, including ties,
  signed zeros and non-finite records, pinned by differential tests against a
  frozen copy in `forests/examples/support/residual_stats_reference.rs`.
  `residual_stats_bench` and `residual_workload_bench` report the timings,
  allocations and peak memory in `docs/benchmarks.md`. The automatic release-pin
  move takes the pins to neat-core v0.46.13 and Rebase v0.1.29 here; the 0.46
  boundary (`NeuronExport::tags`) needs no source change and is acknowledged
  in `neat-core.expected-version`.
- **Ranking steps partition before sorting (Issue #190).** Error-ranked
  feature selection, hidden-column capping, refinement-leaf choice and both
  oblique stages now partition around the cutoff and
  sort only the kept prefix (`select::keep_best_by`, `top_k_by` and
  `top_k_stable_by`) instead of sorting every candidate. Error-ranked
  selection skips ranking altogether when it keeps every feature. Results are
  bit-identical to before, pinned by an end-to-end digest and per-site
  differential tests against a frozen copy in
  `forests/examples/support/ranking_reference.rs`. Linear-stump ranking was
  measured and left as is, because its only caller never keeps fewer stumps
  than it finds. Refinement-leaf ranking reads each leaf's spread and UUID in
  place, with no per-leaf arrays, and a live differential test compares the
  grafted downstream score bits and missing-corpus results of the feature,
  hidden, oblique and refine paths against the frozen pre-change ranking.
  `ranking_workload_bench --section full` now times the whole search for one
  output.
- **Histogram stump search selects instead of sorting (Issue #189).**
  `search_stumps` no longer sorts each feature's candidates when
  `max_per_feature` is 0, selects per feature only when the cap binds, and
  selects the global `top_k` before sorting only the retained prefix. Results
  are bit-identical to before (differential tests against a frozen copy in
  `forests/examples/support/search_stumps_reference.rs`), and
  `stump_select_bench` reports the timings and allocations in
  `docs/benchmarks.md`.
- **Forests uses NEAT-AI-Rebase's patch types and graft helpers (Issue #184).**
  `patch` and `quantise` now re-export Rebase's `neat_ai_rebase::patch` types
  (`Patch`, `Node`, `Condition`, `Term`, `Provenance`, `Attach`, `BranchRole`,
  the version constants, `FactorSource` and `QuantiseProvenance`), and `graft`
  uses Rebase's `allocate_ones`, `with_constants` and `resolve_anchor`.
  Grafting (`graft_patch*`) maps Rebase's anchor-walk and constant-allocation
  errors onto the same `GraftError` variants as before (`NoGraftAnchor`,
  `UnsupportedOutputSquash`, `Compile` for an unknown squash, `UuidCollision`).
  The public `neat_ai_forests::graft::graft_anchor` is removed: callers use
  `neat_ai_rebase::forest::graft_anchor`, so the run's "output N cannot take a
  graft" warning, and the anchor errors that `hidden::eligible_sources` and the
  leaf refit report as text, now carry Rebase's wording rather than
  `GraftError`'s. `to_rebase_patch` and its JSON round trip are gone: accepted
  patches go straight into Rebase's `PatchLog`. The patch JSON and ids are
  unchanged (pinned by `forests/tests/patch_wire_form.rs`). Rebase's `Patch`
  reads JSON with no `provenance` field as default provenance, where Forests'
  used to reject it; what Forests writes is unchanged. `GraftConstants` now
  comes from Rebase: its values and JSON spelling are unchanged, but the
  per-value `--help` text for `--graft-constants` is now Rebase's shorter
  wording.
- **Quantised conditions use neat-core's shared grid convention (Issue #185).**
  The factor list, scheme, factor validation and rounding now come from
  `neat_core::condition_quantise`. Forests keeps its seeded draw,
  `--quantise-factor` and the `f32` exact on-grid check. The pins move to
  neat-core v0.45.1 and Rebase v0.1.28. The `--quantise-factor` error text now
  uses core's wording after the flag name. Two adaptations: a MEAN output is
  now refused as an unknown squash (core retired it in #977), and core's new
  flatten frozen-topology refusal drops only the frozen `IF`.
- **The readout holds frozen weights instead of refusing the step (Issue #182).**
  Every readout fit (the chain refit, the pairs, one-sided, clamp and taken
  steps, each with its second chain refit) holds a `frozen` synapse at its
  exact weight and still moves the other parameters; an equal pair with a
  frozen synapse is left out of the pairs step. The dead-branch flatten drops
  only an `IF` whose flatten would break a frozen mark, records it as a
  discard naming it, and still offers the other decided `IF`s. Biases still
  move, as neat-core does not freeze them.
- **Grafts no longer emit redundant zero-weight synapses (Issue #160).** A
  split whose threshold is `±0.0`, a leaf correction of exactly zero and a
  zero slope no longer emit their `±0.0` role edge when the role keeps
  another edge; an all-zero role keeps its last edge so validation rule 12
  still sees one edge per role, and a constant none of the emitted edges
  reads (the patch's condition constant under a zero threshold, say) is not
  emitted at all. The decision is NEAT-AI-core's shared role-aware
  exact-zero rule (`neat_core::redundant_zero_role_edges`,
  NEAT-AI-core #893) — no local copy, no epsilon — and the scored candidate
  is exactly the emitted creature, so the structural penalty the scorer
  charges is the one for the shape the search produced. Predictions are
  unchanged (a `±0.0` term adds nothing to a finite sum, and both signs of
  zero select the same strict-`> 0` branch), replay of a patch emits the
  identical creature, and the authoritative scorer reports identical error
  with a leaner structure.

- Synchronise the released family dependencies to `neat-core v0.31.12`
  (the role-aware exact zero-weight pruning, NEAT-AI-core #893, which the
  graft emission above consumes) and `neat-ai-rebase v0.1.24` (the pin moved
  there first, so `Cargo.lock` keeps one `neat-core`).

- **Compatibility change: `neat-core v0.31.2` no longer accepts `HYPOT` or
  `HYPOTv2` squash names.** Upstream core removed both match arms, so
  `parse_squash_name` returns `UnknownSquash`. Forests' `load_incumbent` runs
  `validate_creature`, which compiles the creature, so a stored creature that
  contains either name is now rejected at load with a compile error instead of
  being accepted. Forests does not migrate such creatures: run them through the
  NEAT-AI `upgradeTwo` migration (upstream core #830 places migration there, not
  in core) before supplying them. `neat-ai-rebase` moves to `v0.1.20`, and
  `serde_json` to `1.0.157`, the first release that clears RUSTSEC-2026-0649 and
  RUSTSEC-2026-0650 under `cargo deny`.

- Reclaim owned Rust build output after install, quality and scripted build runs,
  while retaining shared targets and installed executables.

- Synchronise the released family dependencies to `neat-core v0.30.1` and
  `neat-ai-rebase v0.1.17`. Both dependencies resolve one core instance. Core
  `v0.30.2` remains held until Rebase publishes a matching release; Forests'
  existing grafting and authoritative scoring strategy are unchanged.

### Fixed

- **A `HARD_TANH` behind an output clamp takes grafts.** The anchor walk refused
  every point-wise squash behind a `MINIMUM`/`MAXIMUM` clamp, so a run on such
  a creature could add nothing. NEAT-AI-Rebase v0.1.32 accepts `HARD_TANH`
  there, because it is one more clamp on a sum that takes the correction as an
  `IDENTITY`'s does. Grafts, refits, refinements and hidden-feature splits all
  use that walk, so they work on such a creature again. Other squashes there are
  still refused.

- **Refinements no longer split on hidden neurons evaluated after their
  tree.** With `--hidden-features` and `--refine-leaves` both on, every hidden
  neuron ahead of the anchor was offered to every leaf. A refinement hangs under
  a node of an existing tree, so a neuron evaluated after that node left the new
  `IF` no forward-only position; NEAT-AI-core refused the graft and the
  candidate slot was wasted. `search_refinements` now takes the hidden columns
  and offers each leaf only the neurons evaluated before its own node. New trees
  at the anchor still see all of them.

- **A non-finite residual is refused instead of persisting an unreadable
  sidecar (Issue #194).** A NaN or infinite target or incumbent output made
  `localMse` (and, for an output with no finite record, `min`/`max`)
  non-finite. JSON wrote those as `null`, so the sidecar never read back and
  every run recomputed the whole corpus and wrote another unreadable one.
  `ResidualCache::write` now refuses with `ResidualError::NonFinite`, writing
  nothing, naming the first record and output (or header field) and counting
  the affected records per output; `ensure_residual_cache` returns that error.
  `read` rejects a non-finite payload as corrupt, and `establish_baseline`
  refuses a non-finite local MSE, which its tolerance check used to pass as
  verified. Sidecar format and algorithm versions are unchanged: no readable
  sidecar held such a value.

### Added

- **Readout dead-branch flatten (Issue #164).** The readout pass adds one
  `dead-branch` candidate, strategy `readout`, that flattens every `IF` whose
  condition sum keeps one sign on every record of the full corpus (it is skipped
  under a sampled corpus). It calls neat-core's `flatten_corpus_decided_ifs`
  (NEAT-AI-core#898, first released in neat-core v0.30.1): the `IF` becomes
  the identity sum of the branch that fires and the neurons that only fed the
  dead branch are removed. It runs with or without a `MINIMUM` chain, is
  offered only when the flattened creature's outputs are bit-identical on every
  record, and is accepted only by the full-corpus scorer gate on a strictly
  higher score. The sign rule is now one shared `SignTally`, used by the
  live-branch step too.
- **Readout taken-branch refit (Issue #163).** The readout pass adds one `taken`
  candidate, still strategy `readout`, still only overwriting existing weights
  and biases (no neuron or synapse is added, removed or reordered) and still
  judged only by the full-corpus scorer gate, so a losing candidate is never
  written. It runs where the readout `IF` feeds only the chain and its condition
  keeps one sign on every cached row (the #161 live-branch test; if the branch
  cannot be established it is not offered). It targets readout-only constant
  `IF` neurons: all outward synapses go to the readout `IF` (none a condition)
  and exactly four come in, a condition from a raw input, a condition from a
  constant, and a `positive` and a `negative` synapse from a constant. Each
  `IF`'s formula must reproduce its compiled activation on every cached row (a
  `NaN` row is a mismatch) or it is skipped with the reason logged. One
  line-searched gradient step moves the branch weights, each record
  contributing only to the weight of the branch it takes; an untaken branch is
  not stepped or copied to, and the `IF`'s outgoing synapses, condition weights and
  `IF` bias are unchanged. Weights stay finite, within +/-1e6 and off zero, then
  the chain is refitted. New module `forests/src/readout/taken.rs`.

- **Readout live-branch and clamp refit (Issue #161).** The readout pass adds
  a `one-sided` candidate and one `clamp` candidate per qualifying clamp to
  `chain` and `pairs`, still strategy `readout`, still only
  overwriting existing weights and biases and still judged only by the
  full-corpus scorer gate. Where the `IF` feeds only the chain, it tests on the
  cached rows whether the `IF` condition sum keeps one sign; if the sign
  changes or a row sits within a small tolerance of zero, neither is offered.
  `one-sided` steps the live branch's synapses that are not equal pairs along
  the chain-loss gradient (line-searched, finite, within +/-1e6, off zero and on
  their sign), leaves the dead side untouched, then refits the chain. `clamp`
  refits the two weights and bias of a two-input untyped `MINIMUM` or `MAXIMUM`
  of one raw input and one computed (non-input) source, whose only outward
  synapse lands on the `IF` on the live branch, once its formula reproduces
  its compiled activation exactly on the cached rows, then refits the chain.
- **Readout chain refit (Issue #158).** Each iteration whose incumbent (on that
  output) has not yet been through it runs a readout pass ahead of that
  iteration's grafts, entering the same cohort as those grafts, ahead of them,
  so an accepted readout is what later grafts build on. Only a full-corpus
  scorer result accepts one; under the legacy screen they can be dropped by the
  sample, which only ranks. Forests walks
  `output-N` back through two-input untyped `MINIMUM` clamps of one input to
  an `IF`, caches the input, the `IF` activation and the target in one forward
  pass, and refuses unless the nested-minimum formula reproduces the compiled
  network exactly. It then fits the chain weights and biases by damped
  Gauss-Newton (Levenberg-Marquardt) on corpus SSE, keeping them finite,
  within +/-1e6 and never exactly zero. Where an `IF` source has equal positive
  and negative weights, it steps that shared weight along the chain-loss
  gradient (line-searched), writes the same value to both synapses and refits
  the chain. Up to two candidates (`chain`, `pairs`) change only existing
  weights and biases; a losing candidate is never written. On by default; `--no-readout-refit` turns it off,
  `--readout-records` samples the fit, and it is skipped under `--enhancements`.
  It is skipped once the full-corpus scorer has judged every one of its
  candidates on that incumbent, and reruns after the incumbent changes; while
  the legacy sample screen drops any of them, it runs again next iteration.
- **Exact cohort ranking (Issue #136).** Opt-in `--ranking-mode exact` sends
  every valid generated candidate and its parent through one full-corpus
  scorer cohort call, then verifies the highest-ranked eligible candidate in
  an ordinary full-corpus call with its parent. Diagnostic screen ranks,
  exact ranks, hosted/fallback status and ranking/verification timings are
  journalled and reported separately. Older scorers use legacy promotion.
  The legacy default and cohort-width defaults remain pending a production
  A/B meeting the 1.5× improvement-per-wall-hour bar.
- **A/B verdict (Issue #136).** `neat_ai_forests compare <control.jsonl>
  <treatment.jsonl>` applies the predeclared 1.5× improvement-per-wall-hour
  rule to two journals and reports `pass`, `miss`, `invalid` or
  `unmeasurable`; the last two exit non-zero. It runs nothing.

- **Random arms (Issue #147).** `--refine-leaves`, `--refit-every`,
  `--hidden-features` and `--linear-leaf-conditions` are now optional: left
  unset, each is drawn on (at its protocol G–J value) or off with probability
  ½, deterministically from the run seed. An explicit value, `0` included,
  wins; `--enhancements` forces unset arms off; `--no-random-arms` restores
  the old all-off defaults. The draw is recorded as the creature-level tag
  `forests-arms` (`flag=value:drawn|set|forced|default`, sorted) on every
  creature the run accepts, and as `arms` in the journal's run header, whose
  `config` is now the resolved one. `scripts/report-experiments.sh` prints a
  per-arm on/off table over drawn runs (`scripts/test-report-experiments.sh`).
- **Linear leaves (Issue #138).** `--linear-leaf-conditions R` (off by
  default) fits, for a pool of `R` conditions mixed from the best stumps,
  conditions already on the creature and seeded median/zero splits, an
  intercept and a slope on the best second input per side, in closed form
  from one masked histogram pass per condition. A leaf can carry `slopes`
  (patch format v2); the graft wires each as an `input-k` synapse into the
  branch, so the same signal can carry opposite slopes in the two regimes.
  Variants: half slope, one-sided slope, shared intercept. Refused with
  `--enhancements` until NEAT-AI-Rebase can replay linear leaves.
- **Split on hidden neurons (Issue #139).** `--hidden-features n` (off by
  default) traces the incumbent on the search set and appends up to `n` hidden
  neurons upstream of the anchor as extra binned split columns, ranked by the
  residual they explain. A condition term can now name a neuron by UUID
  (`Term::neuron`, patch format v2); the graft emits the condition edge from
  it and refuses a neuron that is missing or downstream of the correction's
  target. Strategies of such patches end in `+hidden`. Refused with
  `--enhancements` until NEAT-AI-Rebase can replay them, and an
  `--enhancements` run does not replay version-2 learnings (refinements or
  hidden-source patches) from the shared cache either. Combinations, boosting,
  the journal (`hiddenSources`) and the winner tag treat hidden neurons as
  sources like inputs.
- **Refit every leaf on the creature in one solve (Issue #137).**
  `--refit-every n` (off by default) reads every tree back from structure and
  solves the ridge-regularised least-squares problem for all leaf values at
  once, with splits fixed, by conjugate gradient on a stride sample
  (`--refit-records`). Records where an output clamp binds get no weight.
  Each `--refit-steps` × `--refit-ridges` pair is one candidate, judged by the
  full-corpus scorer. It runs on each output's first iteration after a corpus
  change (tracked by the `forests-refit-corpus` tag) and then every `n`
  iterations on each output, counted per output. Refits change weights only,
  are never replayed, and are refused with `--enhancements`.
- **Refine leaves already on the creature (Issue #140).** `--refine-leaves n`
  (off by default) reads every tree on an output's anchor back from the
  creature's structure, picks the `n` leaves with the most residual spread a
  constant cannot fit, and searches a stump and a subtree on the rows that
  reach each one. The result is grafted as a child `IF` in the leaf's own
  branch sum, so it stays additive and is addressed by parent UUID and role
  (patch format v2, `parent`). `--refine-max-depth` (default 6) caps the total
  depth. Not yet combinable with `--enhancements`: NEAT-AI-Rebase cannot replay
  a refinement. Learnings replay keeps a refinement's parent and format
  version, so a cached refinement grafts into the same leaf under the same id,
  or is refused with `NoSuchParent` on a creature that lacks that leaf. A
  cached refinement is only offered where its parent leaf is, and never to an
  `--enhancements` run.

### Changed

- **`security.yml` installs a prebuilt `cargo-audit` (#119).** The
  `rustsec/audit-check` step compiled `cargo-audit` from source on every run.
  A `taiki-e/install-action` step now puts the prebuilt binary on `PATH` first,
  and the action's `findOrInstall` finds it there and skips the compile. The
  action and its check-run annotations are unchanged.
- **`LearningsStore::new` takes typed `CorpusId` and `HostName` (Issue
  #116).** Both were bare strings, so passing them in the wrong order compiled
  and quietly filed learnings under the wrong corpus and host. The new
  `learnings::CorpusId` and `learnings::HostName` newtypes turn a transposed
  call into a compile error, and a `compile_fail` doctest keeps it that way.
- **`learnings` is split by concern (#117).** `forests/src/learnings.rs` is now
  `forests/src/learnings/` with one module each for the domain model
  (`model.rs`), replay policy (`replay.rs`), retention planning (`prune.rs`) and
  on-disk I/O (`store.rs`), each carrying its own tests. `learnings/mod.rs`
  re-exports every public item, so `neat_ai_forests::learnings::*` is
  unchanged; the move changes no behaviour.
- **Semgrep container pinned by tag and digest (#118).** `semgrep.yml` now pins
  `semgrep/semgrep:1.86.0@sha256:a9ea2d56…`, not the bare digest, so Renovate and
  Dependabot can key version bumps. The digest was re-verified against the
  `1.86.0` tag; the scanner image is unchanged.

- **CI holds the `neat-core` pin at the release `neat-ai-rebase` carries
  (PR #111).** `scripts/family-pins.sh` moves each family pin on its own and
  cannot see that `neat-ai-rebase` carries a `neat-core` pin too, so a core
  release ahead of Rebase's pin locked two `neat-core` copies and red the
  `validation` gate on every push — reverting the pin by hand did not hold,
  because the next run moved it forward again. The new
  `scripts/hold-core-pin.sh` runs straight after `family-pins.sh` in the
  `version-increment` job: it rewrites the `forests/Cargo.toml` tag back to the
  oldest locked `neat-core` and re-locks by naming each superseded version, and
  exits non-zero on a divergence it cannot hold. Forests is held on
  `neat-core` v0.22.5 until NEAT-AI-Rebase cuts a release on v0.22.7. Hermetic
  coverage: `scripts/test-hold-core-pin.sh`.

- **`neat-core` and `neat-ai-rebase` are pinned to release tags, refreshed by
  CI (Issue #105).** Both sibling path dependencies in `forests/Cargo.toml` are
  now git dependencies on a `v*` release tag (`neat-core` v0.22.5,
  `neat-ai-rebase` v0.1.2), so the workspace builds with neither sibling
  checkout present. `scripts/family-pins.sh` — a byte-identical copy of
  NEAT-AI-core `Develop` (core#681) — moves both pins to the newest release and
  re-locks `Cargo.lock` in the `version-increment` job, in the same commit as
  the version bump. The whole graph must agree on one `neat-core`: cargo locks
  two git sources at different tags without complaint and the build only dies
  later in rustc, so `scripts/check-neat-core-version.sh` now reds `validation`
  as soon as `Cargo.lock` carries more than one `neat-core`, and a
  NEAT-AI-Rebase release whose own pin lags behind core's newest release keeps
  Forests on the older pair until Rebase's pin PR lands. That gate also reads
  the pinned release out of `Cargo.lock` instead of a sibling manifest and
  refuses a `neat-core` that is not on a release tag; `scripts/sync-runlib.sh`
  becomes `scripts/sync-core-helpers.sh` and now refreshes both copied helpers.
  Hermetic coverage: `scripts/test-sync-core-helpers.sh`,
  `scripts/test-check-neat-core-version.sh`.

- **Acknowledges neat-core 0.21.0 through 0.22.5.** Nothing Forests names
  changed across the span — the pruning splice work (core#688), the per-variant
  range/safe-zone data list (core#673), the cargo-deny wrappers (core#676,
  core#677) and the script work (core#680, core#681, core#699–#701).
  `neat-core.expected-version` moves to 0.22.5, verified by clippy and the full
  `cargo test --workspace --all-features` suite against the pinned v0.22.5.

### Removed

- **`.github/actions/setup-neat-core` and `.github/actions/setup-neat-ai-rebase`
  (Issue #105).** The release pins make the sibling checkouts redundant, so the
  two composite actions and their uses in `ci.yml`, `cargo-quality.yml`,
  `cargo-upgrade.yml`, `sbom.yml` and `security.yml` are gone.

### Added

- **`scripts/runlib.sh` is now NEAT-AI-core's file, refreshed by CI
  (Issue #104).** The local script written for #106 is replaced by a
  byte-identical copy of `stSoftwareAU/NEAT-AI-core` `Develop`
  `scripts/runlib.sh` (core#680), so every Rust sibling runs the same
  build → install → clean helper. `scripts/sync-runlib.sh` re-reads that file
  in the `version-increment` job of `ci.yml` and folds any refresh into the
  same commit as the version bump; a fetch that fails, answers empty, or
  answers with anything that is not the script exits non-zero and leaves the
  local copy untouched. `forests/Cargo.toml` drops its redundant `[[bin]]`
  table — cargo's default (`src/main.rs`, named after the package) is
  identical, and the canonical skip path declines to read a manifest carrying
  one, which would have cost a `cargo metadata` call on every fleet run.
  Hermetic coverage: `scripts/test-runlib.sh`, `scripts/test-sync-runlib.sh`.

- **`scripts/runlib.sh` installs `~/.cargo/bin/neat_ai_forests` only on a
  version change (Issue #106).** The fleet worker started calling this script
  and every Forests host died because Develop had no file. The script stamps
  `.neat_ai_forests.version`, prints the bin path on stdout, skips
  `cargo build` when already installed, builds the `neat_ai_forests` binary
  only, and removes `target/` after a successful install. Superseded within
  this release by the family-sync entry above. Hermetic coverage:
  `scripts/test-runlib.sh`.

- **Acknowledges neat-core 0.14.0 through 0.17.0.** Forests does not name the
  0.16.0 `PruneResult` fields or the 0.17.0 `prune_neuron` `IF` rewrite.
  `cargo check -p neat_ai_forests` against sibling 0.17.0 is clean.
  `neat-core.expected-version` moves to 0.17.0 so the breaking-bump gate can
  pass and this install script can land.

### Fixed

- **Builds against neat-core 0.13.0 — `CompiledNetwork`'s fields went private
  (neat-core #625 / #633; GRQ #4724).** neat-core 0.12.0 made every
  `CompiledNetwork` field private behind borrow-only accessors (neat-core #625 /
  #633) and 0.13.0 followed the same day. Every GRQ host builds the Rust
  consumers from the sibling neat-core at head, so `rust_scorer` failed to
  compile fleet-wide within minutes and, with no fallback engine, the fleet
  stopped scoring ([GRQ
  #4724](https://github.com/stSoftwareAU/GRQ/issues/4724)). Forests was next in
  line: `graft.rs` read `num_inputs` / `num_neurons` / `neurons` / `synapses`
  and `residuals.rs` read `neurons` directly. Those reads now go through the
  `()` accessors; `neat-core.expected-version` acknowledges 0.13.0.

- **A/B cache bias (Issue #155).** The production A/B protocol now gives each
  arm its own fresh `--cache-dir`, so the second arm no longer reuses caches
  the first built. The run header records whether the bin and residual caches
  existed at start, and `compare` refuses arms whose cache states differ or
  are unrecorded, or whose configs resolve to the same cache directory.
- **Acknowledges neat-core 0.26.0 through 0.27.2.** The automatic pin move
  took `neat-core` to v0.27.2 (with `neat-ai-rebase` v0.1.15). Forests builds
  and passes its tests unchanged, so `neat-core.expected-version` moves to
  0.27.2.

### Added

- **`--enhancements`: file every accepted patch as a Rebase bundle beside
  `best.json`** (stSoftwareAU/NEAT-AI-Rebase#65). A 45-minute run publishes into
  a fleet whose champion has moved on, so publishing its own descendant deletes
  whatever the fleet gained meanwhile. With the switch on, the run records the
  opening creature's checksum, authoritative score, corpus identity and widths
  once, stamps them on every patch the full scorer accepted — in acceptance
  order, a combination winner as its members — and writes `enhancements.json`.
  Re-entry then grafts those patches onto a *freshly fetched* champion through
  [NEAT-AI-Rebase](https://github.com/stSoftwareAU/NEAT-AI-Rebase) instead of
  republishing a stale descendant.

  Off by default and behind its own switch: it changes how a run publishes,
  never what it searches for or accepts, and
  `run::tests::with_enhancements_off_nothing_is_written_and_the_run_is_unchanged`
  runs the loop both ways to prove it. Patches are filed as accepted — never
  rebuilt or rounded — so the patch id stays the id the graft named its
  `forest-<id>-…` structure with. A patch Rebase refuses is logged and poisons
  the bundle: no file is written and the run fails at the end, because a bundle
  missing an accepted patch claims scores its prefixes do not reproduce.
  Nothing is written when the run accepted nothing, which is the caller's signal
  not to invoke Rebase at all.

  Forests gains a sibling path dependency on `neat-ai-rebase`, checked out in CI
  by `.github/actions/setup-neat-ai-rebase` exactly as `neat-core` is.

### Changed

- **The check-in subject is one score and one delta; the run detail moved to
  the commit body (#98).** The `forests` creature tag — which the publishing
  tool uses as the commit subject — is now
  `🌳 Forests · score: 0.407038 (+1.27e-4)`: `{:.6}` score, `{:+.2e}` delta
  against the score the run opened on, no `improved by` prose and no
  zero-padded exponent. Accepts/iterations, the last accepted strategy and the
  🎯 target move to a new `forests-detail` tag the tool puts in the body. A
  delta is always shown, so `+0.00e0` is a run that accepted nothing and a
  negative delta is reported rather than hidden.
  `run::tests::commit_subject_is_one_score_and_one_signed_scientific_delta`,
  `run::tests::commit_body_detail_carries_accepts_iterations_strategy_and_target`
  and `run::tests::published_creature_carries_subject_and_detail_tags` pin
  both halves.

- **A correction now reaches both branches of an `IF` anchor as two synapses,
  not through an IDENTITY relay neuron (#68).** The relay existed only because a
  creature could carry one synapse per ordered `(from, to)` pair, so a second
  distinct source had to be invented. All three engines now key synapses by
  `(fromUUID, toUUID, type)` and permit the pair for `IF` targets —
  NEAT-AI-core 0.10.6 (NEAT-AI-core#577), `rust_scorer` built against it, and
  @stsoftware/neat-ai **6.6.40** (NEAT-AI#3873) — so the root simply feeds both
  roles.

  Mathematically identical, pinned record for record against the relay shape,
  and one neuron cheaper per graft: about `1.1e-7` of score each, and the
  complexity penalty stops growing a neuron at a time with every graft. On the
  production creature 455 relays had accumulated, worth `4.96e-5` (#66).

  `--if-correction relay` still emits the old shape for creatures that must load
  under an older engine. **Older engines do not fail loudly**: TypeScript before
  6.6.40 silently keeps one of the pair — a six-synapse creature loading as five
  — and a `rust_scorer` built against neat-core before 0.10.6 rejects the
  creature outright with "Duplicate synapse". A fleet adopting this must
  therefore bump its `@stsoftware/neat-ai` pin **and** rebuild its scorer
  binary.

  `ts_parity::typescript_keeps_both_roles_of_a_typed_pair` asserts TypeScript
  loads every synapse of a default graft, and the scored parity cases gain
  `if-typed-pair`, so a drop back to an older engine fails there rather than in
  a check-in nobody can explain.

  `neat-core.expected-version` moves to 0.10.6, the first version that accepts
  the shape.

### Fixed

- **A published creature no longer carries the source's `memetic` record
  (#95).** `meta.rs` has always documented dropping it — the record describes
  fine-tuning of a structure the graft has since altered, and its bias/weight
  keys resolve by runtime neuron id, which the constants a graft inserts ahead
  of the first hidden neuron shift — but nothing in Forests enforced it. It
  only ever disappeared because `neat_core::graft_if_nodes` happens to clear
  it, so an iteration with no `IF` node emitted, or a neat-core that starts
  preserving it, would have published a record silently naming *other* neurons.
  `CreatureMeta::serialize_with` now removes it, and the unit test proves it on
  a creature that actually carries one; the previous test's fixture creature
  had none, so it could never have failed.

### Added

- **End-to-end provenance-contract test (#95)** — the three rules the fleet's
  check-in guard applies to an optimiser's output, asserted on the creature a
  whole run publishes rather than on the serialiser in isolation: no
  creature-level tag name lost, no per-neuron tag set lost (with the graft's own
  tags added on top), and no stale `uuid` / `memetic` carried forward. The
  README's new "What a published creature keeps" section states the same
  contract for a reader.

- **README section "Where this sits in the literature" (#93)** — every
  mechanism in the pipeline named against the research that already describes
  it: the residual loop as gradient boosting (Friedman 2001, GrowNet), the
  graft as automated software transplantation (Barr et al. 2015, and the
  genetic-improvement survey), the two-phase screen as racing (Hoeffding races,
  F-Race, successive halving, Hyperband), the learnings cache as memory-based
  search (tabu search, adaptive operator selection), and the split families
  against OC1 and random forests. The XGBoost control is framed as the
  incumbent method for this problem shape rather than a curiosity.

  Two things follow the citations rather than just decorating them.
  `docs/benchmarks.md` now states **what the 5 % screen is powered for**: it
  carries ≈4.5× the standard error of the authoritative call, against effects
  of 1e-4 and smaller, so it vetoes the clearly-bad and does not rank —
  which is what the evenly-spread screen ranks and the bypass false negatives
  were already saying. And the safety invariants now name the exposure they do
  not cover: acceptance is measured on the same corpus every time, for every
  optimiser, which is **adaptive data analysis** (Dwork et al. 2015, Blum &
  Hardt 2015). **No corpus slice is held back from any optimiser today**, so
  the scorer's verdict is an in-corpus guarantee and a reported Δ is an upper
  bound on out-of-sample gain.

  No house terminology was removed; `docs_contract.rs` and the new
  README-contract tests pin the citations, the power statement and the holdout
  answer in place.

- **`neat_ai_forests prune-learnings` (#61)** — keeps the shared cache from
  growing without bound, and safe to run from cron on an idle host:

  ```bash
  neat_ai_forests prune-learnings --dir <learnings-dir> [--dry-run]
  ```

  It prunes **only the file this host writes**, so the rule that keeps a shared
  directory conflict-free on write keeps it conflict-free on prune — no locking,
  no coordination. With no `--corpus` it does so in every corpus directory it
  finds, since a scheduled job has no way to know which corpora a host has
  worked on.

  Rejections go after `--rejected-after-hours` (default 30 days), acceptances
  after `--accepted-after-hours` (default 180 days, since wins are the point of
  the cache and a small fraction of the volume), and repeats of a candidate
  already filed against the same creature go whatever their age, newest kept.
  `--max-records` caps a host's file, newest first.

  Dropping an old rejection is not only housekeeping: it puts that experiment
  back on the table. So the command **refuses a retention shorter than
  `--learnings-retry-after-hours`** — a rejection dropped before it was ever
  retried is an experiment silently skipped rather than freed. The rewrite is a
  temporary file and a rename, and the file's length is checked before and
  after: if a run appended in between, nothing is written and the command says
  to try again when the host is idle.

  There are deliberately no tombstones — a marker separating "never tried" from
  "tried and forgotten" would survive pruning and so grow without bound, and the
  retry queue already offers the longest-untried first.

  The README-as-contract test now covers subcommand flags as well as top-level
  ones, so a flag that only exists under a subcommand still has to be
  documented — and cannot be documented unless it exists.

### Changed

- **`affectedFraction` no longer exceeds 1 under `--row-sampling
  residual-weighted` (#64).** In one production run 898 of 1,024 candidates
  reported a share above 1, the largest being 11.67 — a patch supposedly
  correcting 1,167 % of the search set.

  The numerator was not the problem. `strategies::plan` gives each kept row an
  importance weight (stratum population over stratum sample), so the histogram
  counts — and `affectedRecords` with them — estimate a count over the *whole
  corpus*. The journal then divided that by the number of rows searched, mixing
  a corpus-scale numerator with a sample-scale denominator. It now divides by
  the search set's weighted total, which is the like-for-like comparison and
  equals the row count whenever every weight is 1 (every stride-sampled set, and
  every run before weighting existed). The new `journal::affected_fraction`
  clamps to `[0, 1]` and falls back to the row count when no weighted total is
  recorded.

  Nothing about scoring or acceptance was affected — the scorer never sees these
  fields — but they are what `neat_ai_forests report` aggregates, and a share
  above 1 quietly poisoned any comparison between a weighted run and a stride
  run. Both fields now say in their documentation which scale they are on.

### Removed

- **The GPU histogram path and the `--gpu` switch (#67).** The kernel was built,
  measured and kept behind a cargo feature that nothing ever compiled, which
  left a flag whose only correct setting was `off`: `auto` meant "an adapter
  exists" rather than "the GPU is faster", so on any host with an adapter it
  selected a path measured at **0.17×** the 8-thread CPU one — the 490 MB upload
  of the `u8` matrix dominates, and the kernel cannot beat threads writing into
  cache-resident histograms.

  The ceiling was small even if it had worked: across every production run to
  date the histogram search is **19.4 % of wall clock** (14,140 s of 72,967 s),
  the rest being full-corpus scoring. Gone with it: `forests/src/gpu.rs`, the
  WGSL kernel, `docs/gpu.md`, `GpuMode`, the `gpu` cargo feature and the `wgpu`
  / `pollster` / `bytemuck` dependencies. The journal still records a search
  backend, so a path added later can be told apart from this one in journals
  written before it existed.

  `--scorer-arg=--gpu=off` is unaffected — that is NEAT-AI-scorer's own flag for
  a different code path. The real search-time lever is reusing accumulations
  across tree levels (#69), which depth-3-by-default (#63) has made worth doing.

### Changed

- **The candidate cohort is spent where the journal says it pays (#63), and the
  defaults are now the measured-best configuration.** Full scoring is about half
  of wall-clock, so the resource being allocated is the full-corpus scorer call.
  Measured over 23 production runs and ~3,600 calls, a depth-3 tree returned
  `3.50e-5` of score per call and a one-sided stump `2.48e-7` — 141× less — yet
  one-sided stumps took 24 % of the budget and trees 8 %. Two accidents caused
  that: the tree-root count was hard-coded at 3, and `expand_discoveries` emitted
  one-sided variants before magnitude variants, so the `--candidates` cap cut
  exactly where the returns began.

  Magnitude variants are now emitted before one-sided ones, and `--tree-roots`
  controls how many distinct stump features are grown into trees. Defaults move
  with the evidence: `--max-depth` 1 → **3** (stumps alone measured zero
  improvement per hour across a whole run), `--growth` level-wise →
  **best-first** (1.94e-3 per hour against 6.5e-4 for depth-2), `--tree-roots`
  **8**, and `--magnitude-scales` `1,0.5,1.5,-1` → **`1,0.5,0.25`** (a shrunk
  leaf wins 15.9 % of the time against 6.2 % for the analytical optimum, z = 9.3;
  1.5 won nothing in 56 attempts and -1.0 was never reached before the cap).

  A/B on a production creature — same source, same seed, same wall clock —
  gave `+4.92e-4` against the control's `+2.45e-4`: **1.9× the improvement per
  wall hour on fewer scorer calls** (63 against 72). Both verified by
  `rust_scorer` and NEAT-AI's TypeScript `ConfirmScore`. See
  `docs/benchmarks.md`.

### Added

- A **shared learnings cache** (#60), off unless `--learnings-dir` is given. A
  patch names feature indices, never neuron uuids, so it can be grafted onto a
  different creature on a different host — even an island whose neurons share no
  uuid with anything we have seen — provided the widths and the corpus match.
  The cache exploits that in both directions: a win some host got past the full
  scorer is replayed onto creatures that do not already carry it, so it is not
  lost when the fittest creature moves on; and a candidate the fleet has already
  scored and turned down is dropped from the cohort, so the slot goes to
  something else instead of to a scorer call whose answer is on file. Both are
  shortcuts, not assumptions: a replayed win clears the same full-corpus gate as
  any other candidate, and a failure becomes worth retrying once
  `--learnings-retry-after-hours` (default 168) has passed.

  Records are `<--learnings-dir>/corpus-<identity>/<host>.jsonl`, one
  append-only file per host — so machines sharing the directory through a git
  repository never conflict — named by `--learnings-host` (the hostname by
  default). `--learnings-replay` (default 8) caps how many are replayed per
  iteration. Only full-corpus verdicts are cached: a graft refusal belongs to
  the creature rather than the patch, and the sampled screen ranks rather than
  judges. An unreadable or unwritable cache is logged and the run continues.
  See `docs/learnings.md`.

### Fixed

- A creature whose output is a `MINIMUM`/`MAXIMUM` clamp can be improved again
  (#58). The fleet wrapped the production champion's `IF` body — the neuron
  every earlier graft attached to — in two `MINIMUM` clamps, and because an
  extra synapse competes with a clamp's value rather than adding to it, every
  candidate was refused with "output neuron squash `MINIMUM` is an aggregate
  whose value is not additive in a new synapse" and the run made no progress.
  A clamp is linear in the source it selects, so the graft now walks past it
  onto that source, keeping a gain of the weights it passes, and attaches to
  the first neuron a correction can be added to; the root's outward edge
  carries `1 / gain`. Nothing pre-existing is rewritten — where a clamp binds
  the correction is capped, which the scorer judges. On the production creature
  the anchor is the `IF` body and 97.8 % of records reach it. The walk fails
  closed (`GraftError::NoGraftAnchor`) where the source a clamp selects is
  ambiguous, where the neuron behind it is point-wise, or after eight
  aggregates; `MEAN`/`HYPOT` outputs are still refused outright. New
  `graft::graft_anchor` reports the anchor and gain, which `run` logs each
  iteration when the anchor is not the output itself. The `rust_scorer` vs
  TypeScript parity test covers the clamped shape, and its Deno probe is granted
  `--allow-net` — NEAT-AI fetches its WASM activation bundle at import time, so
  without it the test failed locally before it scored anything.

### Changed

- Every graft shape is now emitted by NEAT-AI-core (#48): the post-order batch
  goes through `neat_core::graft_if_nodes`, which lets a child leave its
  outward edge to the parent that reads it, and an `IF` output takes a typed
  `positive` edge from the root plus `neat_core::graft_relay_node` for the
  IDENTITY relay on the `negative` branch. `graft::write_spec` and the local
  neuron/synapse writers are gone, as is the "reused constants do not reach the
  creature's last constant" fallback — NEAT-AI-core now lists a grafted node
  after every constant the creature carries.

- Grafts are described with NEAT-AI-core's canonical `IfNodeSpec` and built by
  `neat_core::graft_if_node` wherever that helper covers the shape (#42,
  NEAT-AI-core #555). The per-split IDENTITY threshold neuron is gone: the split
  point now rides as a **weight** on a shared bias-1 constant, so thresholds and
  leaves are all trainable and a stump costs one neuron fewer. Grafted creatures
  therefore carry three shared bias-1 constants (one per synapse role) instead
  of two. The two shapes the helper could not express at the time — a child node
  feeding its parent's branch, and the typed pair an `IF` output needs — were
  written out locally until #48 finished the adoption (above).

- `check_no_duplicate_synapses` is now a wrapper over NEAT-AI-core's
  `validate_no_duplicate_synapses` (NEAT-AI-core #556) rather than a second
  implementation of the same rule.

- The duplicate-pair rule is part of the graft's validation gate itself
  (#50, upstream NEAT-AI-core #572) rather than a separate call beside it, and
  the gate now runs ahead of `compile_creature`, so every path that validates a
  grafted creature enforces "at most one synapse per ordered `(from, to)` pair"
  and a repeat is still reported as `GraftError::DuplicateSynapse`.

### Added

- `--graft-constants shared|per-patch` (#56). The default stays `shared`, so
  nothing changes unless the flag is passed. Under `per-patch` every patch
  creates its own three bias-1 constants, named for it
  (`forest-<patch id>-one-c` / `-one-p` / `-one-n`), instead of reusing the
  creature's. Shared constants concentrate the blast radius: on a mature
  creature every grafted `IF` node hangs off the same three neurons, so one
  external prune of a single constant silently re-routes hundreds of nodes at
  once. Per-patch constants bound that to the patch that made them. The two are
  numerically identical — every constant holds the same `1.0` and every
  threshold and leaf is the same synapse weight — which is asserted record for
  record against the abstract evaluator. Measured on a six-patch depth-2 graft:
  deleting the worst single constant costs 12 `IF` nodes across all six patches
  under `shared` and 2 nodes in one patch under `per-patch`, for three extra
  constant neurons per patch (+66 neurons on a 23-patch graft) and no extra
  synapses.

- Every new creature is validated with `neat_core::creature_validate` before
  the graft returns it (#39), so a structurally invalid candidate is caught at
  the graft that produced it instead of surfacing downstream. The failure
  policy is reject-and-journal: the candidate is discarded and the
  `ValidationFailure` class, `reason`, `message` and offending
  neuron/synapse index are written to `experiments.jsonl` as a `discarded`
  entry. See [docs/architecture.md](docs/architecture.md#creature-validation).

- CI auto-increments the crate version on every PR (#45). The unattended
  machines rebuild only when `forests/Cargo.toml`'s version changes, so a PR
  that lands code at an unchanged version ships nothing. The new
  `version-increment` job runs `scripts/auto-version.sh`, which bumps the patch
  (in the manifest and `Cargo.lock`) when the PR is level with the base branch,
  leaves a version the author already bumped alone, and fails loud on a
  downgrade.

### Fixed

- A graft onto a creature that already carries the name `forest-one-a/b/c` on a
  neuron the graft cannot reuse — a constant of another bias, a hidden neuron —
  no longer fails with `UuidCollision`, which would have made *every* later
  graft on that creature fail too. The shared bias-1 constants take the next
  free name (`forest-one-a2`, …) instead (#50).

- A graft onto a creature with a constant listed after the three bias-1
  constants it reuses no longer produces a `constant, hidden, constant`
  listing, which `creature_validate` rejects under `NEURON_ORDER`.
  NEAT-AI-core's `graft_if_node` listed the new node immediately after its
  latest source, so the node was written out locally — ahead of the outputs, and
  therefore after every constant — whenever the reused constants did not reach
  the creature's last one (#50). NEAT-AI-core now applies that rule itself and
  the local fallback is gone (#48).

- Grafted creatures are emitted in NEAT-AI's canonical order (#39). New
  constants are listed ahead of the first hidden neuron and the assembled
  synapse list is sorted ascending by `(from, to)` index — the two ordering
  rules `creature_validate` enforces, which appending blindly broke on every
  graft. Incumbent neurons and synapses keep their content and relative order;
  only their position in the list can move.

- `graft.rs` compiles against neat-core 0.9.9, which added the optional
  `NeuronExport::id` and `CreatureExport::memetic` fields (NEAT-AI-core #559).
  Grafted neurons carry no runtime id and no memetic record, so both are
  `None`.

- Grafts no longer create a constant per leaf (#43): leaves are synapse weights
  from two shared bias-1 constants, reused from the creature when it already
  has them (constants are never mutated by evolution; weights are), else
  created once per creature. A stump now adds 2 neurons instead of 4.

- **Grafts no longer repeat a (from, to) synapse pair.** NEAT-AI's TypeScript
  loader collapses duplicates while `rust_scorer` sums them, so the first
  production creature scored +1.8e-3 under `rust_scorer` but ≈ −1.2e-5 under
  the fleet's TypeScript re-score. Thresholds now live in a per-split IDENTITY
  neuron, each leaf in its own constant, and an `IF` output's negative branch
  is fed through an identity relay; `check_no_duplicate_synapses` guards every
  candidate. Verified against `Creature.scoreDir` on fixtures (1e-7).

- One-sided stump variants now report the records of the kept side as
  `affectedRecords` instead of inheriting the two-leaf parent's count.

- Creatures whose output neuron is an `IF` aggregate (the production
  champion): correction-space residuals are now the output-space residuals
  (no `unsquash`), and grafts feed the output through both a `positive` and a
  `negative` synapse so the correction reaches every record. Previously such
  creatures produced zero stumps.

### Added

- Frugal verification (#40): `--boost-rounds K` re-searches the sample after
  subtracting the chosen patch (XGBoost-style rounds) and verifies the
  bundle's prefixes in one full-corpus call; the sample screen is skipped when
  the cohort already fits `--promote-count`. The check-in contract is
  unchanged: only same-call full-scorer winners become `best.json`.

- `tests/ts_parity.rs` + `scripts/ts-parity.sh`: optional rust_scorer vs
  NEAT-AI TypeScript `Creature.scoreDir` parity check on grafted fixtures,
  including a synapse-count-after-`fromJSON` assertion (#35).
- Weekly `cargo-upgrade.yml` dependency-update workflow (#16); CI pins
  `markdownlint-cli2@0.22.1` (#36).

- Combination candidates (`--combo-candidates`): the top-k distinct
  discoveries stacked on one clone, and the previous iteration's positive
  full-scored non-winners carried forward (alone, together, and with the new
  best). Journal records `combo` members; strategy `combo/<k>:<primary>`.
- `best.json` preserves per-neuron `tags` by uuid, tags every grafted neuron
  with `forests` / `forests-patch` provenance, and the creature-level
  `forests` tag is a Lamarck-style run summary usable as a commit subject
  (`🌳 Forests · N accepts / M iters · last: … · 🎯 output · score: … improved by …`).

- Rust workspace, `forests` crate, quality gate and CI hygiene (#1).
- Immutable incumbent workspace, checksum and authoritative scorer baseline
  with local-MSE parity gate (#2).
- Versioned quantile-bin cache for training observations (#3).
- Incumbent residual extraction, sidecar cache and regional diagnostics (#4).
- CPU reference histogram search for depth-1 residual stumps (#5).
- Optional `gpu` feature: wgpu/WGSL histogram accumulation with CPU oracle
  parity tests (#6). Measured slower than the feature-split multi-threaded CPU
  path on unified-memory hosts, so `--gpu off` is the default
  (docs/benchmarks.md).
- Portable Forest patch format and conservative `IF` grafts (#7).
- Depth-1 stump candidate population generation (#8).
- Two-phase screening + authoritative full-corpus promotion (#9).
- 45-minute iterative evolution loop, `experiments.jsonl` journal and
  `report` subcommand (#10, #15).
- Depth-2/3 residual trees and sequential boosting (#11).
- Sampling / jitter / diversity / random "dirty trick" strategies (#12).
- XGBoost external-control export/import (#13).
- Oblique multi-feature `IF` split exploration (#14).
