# Benchmarks and economics (Issues #6, #12, #15)

The metric that matters is **scorer-verified improvement per wall-clock hour**.
Everything below is either that, or an input to it. Negative results are
results.

## Representative hardware baseline

Host: Apple M4 (10 cores), 24 GiB unified memory, macOS, `rustc` per
`rust-toolchain.toml`, release profile (`opt-level=3`, `lto=fat`).
Command: `scripts/run-benchmark.sh 200000 2461 8` → `stump_search_bench`
(synthetic search set at the Enceladus width: 200 000 records × 2461 features
× 256 bins, planted residual region on feature 7).

| Stage | Time | Throughput | Notes |
|---|---|---|---|
| build synthetic `u8` search set (490 MB) | 0.50 s | — | not part of a run; the real set is built by one corpus stream |
| CPU histogram accumulation, 1 thread | 1.27–1.42 s | 360–390 M cells/s, ≈150 k records/s | `HistogramSet::from_source` |
| CPU histogram accumulation, 4 threads (feature split) | 0.44 s | 1.1 G cells/s | bit-identical to 1 thread |
| CPU histogram accumulation, 8 threads (feature split) | **0.35 s** | **1.4 G cells/s**, 4.1× | bit-identical to 1 thread |
| CPU accumulation, 10 threads | 0.37 s | — | no further gain past the performance cores |
| stump ranking (2461 × 255 thresholds × 3 kinds, top-16) | 0.07 s | — | CPU, deterministic tie-break |
| GPU accumulation, Metal (Apple M4), incl. upload | 2.09–2.16 s | — | top-16 agrees with CPU; **0.65× single-thread CPU, 0.17× 8-thread CPU** |
| rows/4 sample (50 k records) | 0.34 s (1 thread) | — | linear in rows |
| features/4 sample (615 features) | 0.32 s (1 thread) | — | linear in features |

### Verdicts

- **GPU histogram accumulation was not worthwhile, and the path is gone (#67).** The one-shot
  upload of the `u8` matrix (490 MB) plus partial read-back dominates, and the
  kernel itself cannot beat 8 CPU threads writing into cache-resident
  histograms. A flag whose only correct setting was `off`, behind a cargo
  feature nothing compiled, was complexity for nothing — deleted along with the
  `wgpu` / `pollster` / `bytemuck` dependencies. Search is under a fifth of wall
  clock, so the lever is reusing accumulations across tree levels (#69), not
  another backend. The kernel is in the git history if a host ever makes the
  upload worth amortising.
- **Chunk-parallel CPU accumulation was 2× slower than single-threaded**
  (8 private 15 MB histogram sets thrash the cache). Splitting by feature range
  instead keeps each worker's histograms in L2 and is bit-identical to the
  sequential result. Kept.
- **Search is not the bottleneck.** At production width a full histogram pass
  over a 200 k-record search set costs ≈ 0.35 s + 0.07 s ranking. A single
  full-corpus `rust_scorer` call over 2.26 M records × a 13 k-synapse creature
  is measured in tens of seconds per cohort. Expect `searchTimeFraction` in
  the report to be well under 10 %; the economics are set by how many
  candidates each authoritative call can carry and how well the screen picks
  them.
- **Sampling strategies scale linearly** with rows and features as expected;
  at these speeds their value is diversity (more distinct cohorts per hour),
  not raw search time.

## What a scorer call is worth, by candidate family (Issue #63)

Full scoring is roughly half of wall-clock, so the resource to allocate is the
**full-corpus scorer call**, and the question is what each family of candidate
returns per call. Measured across 23 production runs and about 3,600 calls:

| strategy | full scores | winners | win rate | score gained per call |
|---|---|---|---|---|
| `histogram-tree-depth3` | 94 | 22 | 23.4 % | **3.50e-5** |
| `histogram-tree-depth3/one-sided` | 81 | 15 | 18.5 % | 2.71e-5 |
| `histogram-tree-depth2/scale` | 30 | 13 | 43.3 % | 1.74e-5 |
| `histogram-tree-depth2` | 111 | 17 | 15.3 % | 1.28e-5 |
| `histogram-stump` | 1008 | 66 | 6.5 % | 2.15e-6 |
| `histogram-stump/scale` | 1057 | 149 | 14.1 % | 2.11e-6 |
| `oblique-split/one-sided` | 61 | 1 | 1.6 % | 3.56e-7 |
| `histogram-stump/one-sided` | 858 | 11 | 1.3 % | 2.48e-7 |

A depth-3 tree is worth 141× a one-sided stump per call and 16× a plain stump.
Two things follow, and both were accidents of implementation order rather than
decisions: the tree-root count was hard-coded at 3, and the cohort cap cut
exactly where the magnitude variants began. `--tree-roots` and the reordered
expansion in `candidates::expand_discoveries` are the response.

### Shrinkage

Split the same runs by leaf magnitude:

| scale | full scores | winners | win rate |
|---|---|---|---|
| 1.0 (the analytical optimum) | 2539 | 157 | 6.18 % |
| **0.5** | **1057** | **168** | **15.89 %** |
| 1.5 | 56 | 0 | 0 % |

Shrunk leaves win 2.6× as often, and beat the unscaled leaf in 15 of 17 runs
where both were tried at least 20 times (two-proportion z = 9.3). This is the
familiar boosting result — the analytically optimal step overshoots, and a
shrunk step generalises better
([Friedman 2001](https://doi.org/10.1214/aos/1013203451), §5: the shrinkage
parameter `ν`) — and it is why magnitude variants are now emitted before
one-sided ones. `--magnitude-scales` is that shrinkage parameter, searched
rather than fixed.

### Leaf shrinkage (Issue #202)

`forests/examples/leaf_shrinkage_bench.rs` pairs runs on the same starting
creature, corpus, seed and iteration budget, changing the leaf settings alone,
and re-measures each finished creature on 20,000 held-out records.

```bash
cargo run --release --example leaf_shrinkage_bench -- --scorer "$SCORER" --seeds 40
```

Measured on 24 December 2026 on a shared 4-core x86-64 Linux host: 40 pairs,
3,000 training records, 12 inputs, 4 iterations, `--min-leaf-records 10`,
generated data. `signal` has three real effects under noise; `noise` is the
negative control, with nothing to learn. Every arm made about 36 full
evaluations and 4 verified wins per run, and no run had zero wins.

| scenario | arm | gain/run | gain/hour | training MSE drop | held-out MSE drop | held-out better than control |
|---|---|---|---|---|---|---|
| signal | control (`S/n`) | 6.50e-3 | 166 | 6.50e-3 | 2.06e-3 | — |
| signal | K = 10 | 6.46e-3 | 165 | 6.46e-3 | 2.34e-3 | 29/40 |
| signal | K = 100 | 6.18e-3 | 158 | 6.18e-3 | 3.18e-3 | 39/40 |
| signal | K = 1000 | 5.33e-3 | 135 | 5.33e-3 | **3.78e-3** | 40/40 |
| signal | scales 1, 0.5, 0.25 | 6.51e-3 | 167 | 6.51e-3 | 2.14e-3 | 11/40 |
| signal | scales + K = 100 | 6.21e-3 | 156 | 6.21e-3 | 3.10e-3 | 39/40 |
| signal | ridge refit every iteration | 6.50e-3 | 161 | 6.50e-3 | 2.04e-3 | 3/40 |
| noise | control (`S/n`) | 2.75e-3 | 67 | 2.75e-3 | −2.90e-3 | — |
| noise | K = 10 | 2.74e-3 | 67 | 2.74e-3 | −2.46e-3 | 31/40 |
| noise | K = 100 | 2.35e-3 | 58 | 2.36e-3 | −1.50e-3 | 38/40 |
| noise | K = 1000 | 1.44e-3 | 34 | 1.44e-3 | **−0.59e-3** | 40/40 |
| noise | scales 1, 0.5, 0.25 | 2.73e-3 | 67 | 2.73e-3 | −2.75e-3 | 16/40 |
| noise | scales + K = 100 | 2.34e-3 | 57 | 2.35e-3 | −1.50e-3 | 39/40 |
| noise | ridge refit every iteration | 2.73e-3 | 66 | 2.73e-3 | −2.83e-3 | 4/40 |

Read the two halves together:

- **On the metric that matters here, verified improvement per hour, shrinkage
  loses**, by 0.5–19 % on signal. That is by construction: the scorer runs on
  the corpus the leaves were fitted to, and `S/n` is the best possible leaf
  there. It is a null result for the accept rule.
- **On records the run never saw, shrinkage wins**, and by more as `K` grows:
  the control keeps 32 % of its training gain, `K = 1000` keeps 71 %. On pure
  noise every arm still collects "verified" wins and every one makes the
  creature worse on held-out records; shrinkage limits the damage and does not
  prevent it.

This is a small corpus chosen so that overfitting shows. With 2 M records a leaf
of 50,000 is untouched by `K = 1000`, so production effects should be far
smaller in both directions, and only the fleet's drawn runs can say which way
they fall. The 0.5 that won so often in the table above scales whole patches on
a real corpus; the two results do not contradict each other.

**Cost.** `tree_growth_bench 200000 60 8 <K>` (histogram accumulation, stump
ranking and tree growth, seven alternating runs each) took a median 567 ms
(546–597) at `K = 0` and 576 ms (571–619) at `K = 100`, inside the spread, with
the same 73 MiB peak. The estimator adds one addition per leaf and stores
nothing.

### Where the screen sits

Two-phase screening with authoritative promotion is **racing**: evaluate every
arm cheaply, drop the arms the cheap evaluation can resolve as losers, and spend
the expensive evaluation only on the survivors —
[Maron & Moore 1994 (Hoeffding races)](https://proceedings.neurips.cc/paper/1993/hash/02a32ad2669e6fe298e607fe7cc0e1a0-Abstract.html),
[Birattari et al. 2002 (F-Race)](https://dl.acm.org/doi/10.5555/2955491.2955494),
[Jamieson & Talwalkar 2016 (successive halving)](https://arxiv.org/abs/1502.07943),
[Li et al. 2017 (Hyperband)](https://arxiv.org/abs/1603.06560). Every one of
those methods drops an arm only when the cheap evaluation has the **power** to
resolve the difference, which is the precondition to check here.

**What the 5 % screen is powered for.** The screen scores a 5 % stride sample
(≈113 k of 2.27 M records), so on the same Δ it carries roughly
√20 ≈ 4.5× the standard error of the authoritative call. The effects it is
asked to resolve are far smaller than that margin: accepted gains run at
1e-4 per iteration early and taper to ≈2e-5 (production evidence below),
per-call family gains are 3.5e-5 down to 2.5e-7 (above), and
`--min-improvement` accepts at 1e-6. So the screen is powered to reject
candidates that are **clearly worse**, and is not powered to order candidates at
the 1e-4-and-below scale where real acceptances live. The measurements agree:
winners are spread almost evenly across screen ranks 1–8 (rank 1 holds only
17 % of them; all eight are needed for 94.5 %), and on the first-generation
production run the screen rejected half of the exploratory bypass candidates
that later cleared the full threshold. Read a screen rejection as a veto on the
obviously bad, never as a verdict — an under-powered screen silently vetoes true
wins, which is exactly what `--explore-quota` exists to keep measuring.

Modelling the cost — 27 s search, 29 s
screen, 85 s full scoring per iteration — `--promote-count` 4 would cost more
winners than the extra iterations return, and 12 would waste calls. The default
of 8 is where it should be; the lever is the cohort, not the cut.

### Variant economics (22 runs)

| variant | runs | Δscore per wall hour |
|---|---|---|
| depth-3 best-first | 5 | 1.94e-3 |
| depth-3 + sampling tricks | 2 | 1.69e-3 |
| sampling tricks | 5 | 7.37e-4 |
| depth-2 | 3 | 6.52e-4 |
| depth-2 + boosting | 1 | 6.09e-4 |
| oblique | 1 | 3.26e-4 |
| boosting only | 1 | 1.42e-4 |
| stumps only (`--max-depth 1`) | 1 | **0** |

Depth is what pays. A rotation that spends cycles on stumps alone is spending
them on the one arm measured at zero.

### The A/B (2026-08-24)

Same source creature, same seed, same 25-minute budget, one arm per binary:

| arm | iterations | acceptances | Δscore | wall | Δ per hour | full scores |
|---|---|---|---|---|---|---|
| control (roots 3, one-sided first) | 8 | 7 | 2.4483e-4 | 27.1 min | 5.42e-4 | 72 |
| **`--tree-roots 8`, magnitude first** | 7 | 7 | **4.9213e-4** | 28.4 min | **1.0396e-3** | 63 |

1.9× the improvement per wall hour, on *fewer* scorer calls and fewer
iterations — the extra tree roots cost about 20 s of search per iteration and
paid for it several times over. The cohort composition tells the story:

| | trees | shrunk | one-sided |
|---|---|---|---|
| control | 18.8 % | 15.8 % | 43.6 % |
| experiment | 45.3 % | 45.3 % | 0 % |

The experiment's first acceptance was a `histogram-tree-depth3/scale` — a
family that never appeared in the control's cohort at all, because the cap cut
before the magnitude variants of trees were reached.

## Production evidence (2026-08-21)

Run on the production champion (2511 inputs, 1 `IF` output, 1761 neurons,
22 928 synapses, authoritative score 0.353158958) against the current 100 %
corpus (2 266 178 records, 21 GB) on the M4, CPU only, default flags
(`--combo-candidates 4`), `--analysis-threads 8`, 45-minute budget. Paths and
data are private and are not referenced from this repository.

**A first run with the pre-fix graft layout claimed +1.875e-3 under
`rust_scorer` but re-scored at −1.2e-5 under NEAT-AI's TypeScript
`Creature.scoreDir`**: the layout repeated `(from, to)` synapse pairs, which
`Creature.fromJSON` silently drops (159 of 23 246 synapses) while
`rust_scorer` sums them. The numbers below are from the fixed layout and were
verified by **both** engines.

| Metric | Value |
|---|---|
| iterations / acceptances | 24 / 23 |
| opening → final authoritative score | 0.353158958 → 0.355655238 (**Δ +2.50e-3**) |
| TypeScript `ConfirmScore.ts` re-score | ✅ verified 0.3556552382939058; `validate()` passes; 23 229 synapses before and after `fromJSON` |
| improvement per wall-clock hour | ≈3.2e-3 |
| winners by strategy | 10 single stumps (3 magnitude-scale variants), 13 combinations (`combo/2` 6, `combo/3` 2, `combo/4` 5) |
| per-iteration gain | 1–3e-4 while combinations win, tapering to ≈2e-5 by iteration 16 |
| wall split | search ≈15 %, screen ≈20 %, full scorer ≈65 % |
| concentration | 21 of 23 winners touch every record; two touch 0.8 % |
| structure added | 23 patches → +105 neurons, +301 synapses (4 neurons / 5 synapses per stump, +1 relay neuron / +1 synapse into the `IF` output) |

Context: recent Lamarck sampler check-ins on the same creature family are
≈1e-5 per 45-minute run. The creature was checked into the GRQ sampler
population after the TypeScript verification.

Follow-ups: the screen (#17) — on the first-generation run the 5 % sample
screen rejected half of the exploratory bypasses that later cleared the full
threshold; a 15-minute sweep showed neither a 20 % sample nor a 16-wide
promotion improved Δ per hour (both shift time into the scorer). Depth-2
trees and oblique splits remain unmeasured on the champion.

## Production run protocol

No production corpus is checked in or available on the development machine,
so the scorer-verified numbers must be produced on the training host:

```bash
SCORER=../NEAT-AI-scorer/target/release/rust_scorer
C=path/to/champion.json
D=path/to/training-bin-dir

# A. exhaustive stumps, CPU, 45 minutes (the first milestone question)
neat_ai_forests $C $D --scorer $SCORER --scorer-arg=--gpu=off --output-dir runs/stumps --seed 1

# B. sampled dirty tricks, same seed
neat_ai_forests $C $D --scorer $SCORER --scorer-arg=--gpu=off --output-dir runs/sampled --seed 1 \
  --row-sampling residual-weighted --feature-selection error-ranked --feature-fraction 0.25 \
  --threshold-jitter 2 --random-candidates 16

# C. depth-2/3 trees
neat_ai_forests $C $D --scorer $SCORER --scorer-arg=--gpu=off --output-dir runs/trees --seed 1 --max-depth 3

# D. oblique splits
neat_ai_forests $C $D --scorer $SCORER --scorer-arg=--gpu=off --output-dir runs/oblique --seed 1 --oblique-candidates 8

# G. refine existing leaves (Issue #140) — compare against A at the same seed and budget
neat_ai_forests $C $D --scorer $SCORER --scorer-arg=--gpu=off --output-dir runs/refine --seed 1 --refine-leaves 8

# H. one refit at the start of the run (Issue #137) — compare against A at the same seed and budget;
#    --refit-every larger than the run's iteration count means "only the opening refit"
neat_ai_forests $C $D --scorer $SCORER --scorer-arg=--gpu=off --output-dir runs/refit --seed 1 --refit-every 100000

# I. hidden neurons as split sources (Issue #139) — compare against A; report the share of
#    accepted patches whose strategy ends in `+hidden` and their score gained per scorer call
neat_ai_forests $C $D --scorer $SCORER --scorer-arg=--gpu=off --output-dir runs/hidden --seed 1 --hidden-features 256

# J. linear leaves (Issue #138) — compare against A at equal budget; add a `linear-leaf` row to
#    "What a scorer call is worth" from this run's report
neat_ai_forests $C $D --scorer $SCORER --scorer-arg=--gpu=off --output-dir runs/linear --seed 1 --linear-leaf-conditions 16

# E. random-only control (no histogram guidance)
neat_ai_forests $C $D --scorer $SCORER --scorer-arg=--gpu=off --output-dir runs/random --seed 1 --top-k 0 --random-candidates 48

# F. XGBoost control — see docs/xgboost-control.md

scripts/report-experiments.sh runs/*/experiments.jsonl
```

Lines G–J are optional controlled checks: ordinary runs already draw those
four families at random and stamp the draw in `forests-arms` (Issue #147), so
`scripts/report-experiments.sh` over the fleet's journals gives the on/off
comparison without hand-run A/Bs.

Record for each run: opening/final authoritative score, acceptances,
`improvementPerWallHour`, `timeToFirstAcceptanceMs`, `searchTimeFraction`,
screen FP/FN rates, and the `affectedFraction` of every accepted gain (a
winner that touches 0.1 % of records is suspicious and should be inspected
with the journal's patch before anyone trusts it). Compare with a Lamarck run
of the same budget on the same champion rather than assuming either dominates.

## Exact cohort ranking experiment (Issue #136)

The scorer prerequisite is delivered: [scorer PR #684](https://github.com/stSoftwareAU/NEAT-AI-scorer/pull/684)
merged on 22 November 2026 with cohort-versus-standalone parity tests. Forests
probes the binary's help once for an exact run. `--ranking-mode exact` uses
full-corpus cohort scores to rank the whole valid generated population, with
candidate-id tie breaking, then gives the highest-ranked eligible candidate
an ordinary full-corpus call with its parent. The scorer's documented directory
fallback is recorded rather than silently treated as hosted execution.

`--explore-quota 1` retains a diagnostic 5 % screen and seeded bypass selection.
Its hypothetical decisions do not remove candidates from exact ranking; the
extra call counts against the same wall budget. Use quota 0 to turn diagnostics
off. `fullScore` and `fullDelta` still mean ordinary verification; exact scores
alone neither file learnings nor qualify a near-winner for combination carry-forward.

### Production A/B status and decision rule

**Not run on production.** Production inputs remain unavailable in the
30 November recheck below. The generated fixtures below cannot measure
production improvement per wall hour. There is no production ratio or
production negative result to report.
The default remains `--ranking-mode legacy`, with 64 candidates, 8 tree roots,
scales `1.0,0.5,0.25` and 4 combinations.

The predeclared switch condition remains **at least 1.5× control improvement
per wall hour**. A ratio cannot be measured when control improvement is zero;
report that explicitly rather than dividing by zero or treating it as a pass.
A measured miss is recorded here with its production numbers and retains the
legacy default. Missing production data also retains that default.

Use fresh output directories; do not append another run to an earlier journal.
Give each arm its own fresh, empty `--cache-dir` too. The cache directory
defaults to the training directory, so a shared one lets the second arm reuse
the bin and residual caches the first built and skip the cold build inside its
budget, which biases the comparison towards it.
Run both arms from the identical source creature and corpus, at seed 1 and the
same 2700-second budget; pin the candidate families and CPU backend identically.
Before either trial, measure legacy promotion cost on the verified production
inputs, then tune candidates, roots, scales and combinations against that cost.
Include diagnostic screening and ordinary verification in the overall economics.
Freeze and record the treatment settings before starting the A/B. The treatment
below illustrates the knobs to vary; its width is **not production-tuned**.
The treatment widens only the search/cohort knobs being evaluated:

```bash
COMMON=("$C" "$D" --scorer "$SCORER" --scorer-arg=--gpu=off
  --seed 1 --timeout-seconds 2700 --no-random-arms --explore-quota 1)

# Control: current legacy defaults, made explicit.
neat_ai_forests "${COMMON[@]}" --ranking-mode legacy --output-dir runs/cohort-control \
  --cache-dir runs/cohort-control-cache \
  --candidates 64 --tree-roots 8 --top-k 16 --magnitude-scales 1.0,0.5,0.25 --combo-candidates 4

# Illustrative treatment: replace with the frozen production-tuned settings.
neat_ai_forests "${COMMON[@]}" --ranking-mode exact --output-dir runs/cohort-exact \
  --cache-dir runs/cohort-exact-cache \
  --candidates 256 --tree-roots 32 --top-k 64 \
  --magnitude-scales 1.0,0.875,0.75,0.5,0.25,0.125 --combo-candidates 16

scripts/report-experiments.sh runs/cohort-control/experiments.jsonl runs/cohort-exact/experiments.jsonl
neat_ai_forests compare runs/cohort-control/experiments.jsonl runs/cohort-exact/experiments.jsonl
```

The 1.5× rule and the clean-comparison checks are applied by `compare`, so the
decision is not worked out by hand. It prints `pass` or `miss` and exits 0, or
prints `invalid` or `unmeasurable` and exits non-zero. It refuses a
difference in any config key other than the ranking mode, the five cohort-width
knobs (`--candidates`, `--tree-roots`, `--top-k`, `--magnitude-scales`,
`--combo-candidates`) and the four path keys (`creature`, `trainingData`,
`outputDir`, `cacheDir`), whose identity is checked through the source checksum
and corpus identity instead. It also refuses a control whose five cohort-width knobs
are not today's defaults (the control command above). It does not check the
other settings against defaults, only that the two arms share them. It also
refuses arms whose run headers record different cache states at start (whether
the bin and residual caches already existed), or none (a journal from a build
before Issue #155). It also refuses arms whose run headers record the same
resolved cache directory (each run records the absolute, symlink-free path of
`cacheDir`, falling back to `trainingData`, while its own working directory is
known), or none, even when both start warm: each acceptance builds the new incumbent's residual cache in that
directory, so the second arm would reuse what the first built mid-run. Arms that
start equally cold or equally warm in their own directories are accepted. An
`invalid` verdict is not a measurement. An `unmeasurable` verdict (control improvement zero, negative or absent) is
recorded here with both arms' numbers rather than as a ratio. Either leaves the
legacy default in place.

Keep the source/corpus identities and resolved family settings from the journals.
Report `improvementPerWallHour`, acceptances and `exactCandidatesPerIteration`
for both arms, with each arm's `cacheState` from `compare`'s output.
`rankComparisons` lists each exact candidate's exact rank beside
its hypothetical screen rank and promotion/bypass decisions. Diagnostic FP/FN
counts are separate from ordinary verified screen counts.

The complete wall split is opening baseline + search + graft + screen scorer +
ranking scorer + ordinary full scorer + promotion overhead + setup/other.
`verificationScorerMs` is the exact winner/parent subset of `fullScorerMs`, not
an extra term. `promotionOverheadMs` includes cohort file I/O and failed
screen/ranking calls without separately recorded results. `setupAndOtherMs`
covers bin/residual work, identity hashing, accepted-creature output and the
remaining wall time. Failures and baseline vetoes invalidate a clean performance
comparison; record them separately. Runs can finish their in-flight iteration
after the budget expires, so compare actual `wallMs`, not the requested timeout.

### Generated-fixture width sweep

`forests/examples/cohort_ranking_bench.rs` exercises the real evolution loop
with a generated 32-input MLP, deterministic residual regions, seed 1, the same
starting creature and fixed family settings. It alternates profile order across
repeats and gives each run its own cold cache. It measures legacy-64, exact-64,
exact-128 and exact-256, widening roots, top-K, scales and combinations together.
These small synthetic inputs test the protocol and candidate reach, not the
production speed or default-selection criterion.

```bash
cargo run --release --example cohort_ranking_bench -- \
  --scorer "$SCORER" --records 20000 --repeats 3
```

Measured on 25 November 2026 on shared aarch64 Linux host `vibe-coder-55874`,
release builds of Forests and scorer commit `a164969ac4d96ff39eace7086ad22c0538d95705`.
Three alternating-order repeats, 20 000 records, one iteration per profile,
cold caches, diagnostics enabled. Times are **indicative on a shared, parallel
host**, not test thresholds. Each profile found the same planted winner; the
ordinary multi-candidate control differed from pair verification by less than
6e-14 in score. This tiny fixture supplies no production-economics evidence.

| Profile | Exact candidates / iteration | Acceptances across 3 repeats | Total wall (ms) | Total verified gain | Gain / wall hour |
|---|---:|---:|---:|---:|---:|
| legacy-64 | 9 | 3 | 1094 | 0.002257920549 | 7.4301 |
| exact-64 | 64 | 3 | 1155 | 0.002257920549 | 7.0377 |
| exact-128 | 128 | 3 | 1646 | 0.002257920549 | 4.9383 |
| exact-256 | 256 | 3 | 2546 | 0.002257920549 | 3.1927 |

Complete wall split, totals over the same three repeats (ms); every row sums
to its wall total. Ordinary full scoring includes the separate verification
in exact mode:

| Profile | Opening baseline | Search | Graft | Diagnostic/legacy screen | Ranking | Ordinary full | Promotion overhead | Setup/other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| legacy-64 | 32 | 473 | 42 | 76 | 0 | 118 | 14 | 339 |
| exact-64 | 33 | 421 | 42 | 75 | 116 | 53 | 21 | 394 |
| exact-128 | 23 | 731 | 93 | 114 | 221 | 50 | 43 | 371 |
| exact-256 | 57 | 1325 | 207 | 149 | 308 | 48 | 75 | 377 |

The 128-wide ranking call averaged 74 ms versus 69 ms for the control's whole
promotion stage (screen + full + overhead). Verification, diagnostic screening
and wider search still add cost, and widening found no additional gain on this
fixture. This supports keeping widths experimental; it does not establish a
production negative result or change the legacy defaults. Zero scorer failures,
zero baseline vetoes and zero cohort fallbacks were observed in this sweep.

### Production-input recheck (25 November 2026)

This recheck is local to the Linux aarch64 container assigned host label
`GRQ-23`; it does not inspect the training host's filesystem. Forests is
commit `5df8cb0db7411082ddaf7cd64888b20e2e1b333c` (version `0.1.51`, merged
PR #150). No ranking implementation or defaults were changed by this recheck.

| Required input | Observed identity or availability |
|---|---|
| Production champion | Not located; no source checksum can be verified |
| Production corpus | Not located; no corpus identity, record count or file count can be verified |
| Scorer source | `Develop` commit `a164969ac4d96ff39eace7086ad22c0538d95705`, manifest version `1.1.110`, pinned to neat-core `v0.23.7` |
| Published scorer release | GitHub release and tag queries returned empty lists; the source version is not evidence of a published release or a production-installed binary |

The scorer was built from that commit with `cargo build --locked --release
--bin rust_scorer`, using `rustc 1.99.1`. Its binary SHA-256 is
`8e6e46de1faf4ed46867e55e5ac2422c149932a5124d605c28a6e1099f77e26a`.
The CLI rejects `--version`, so `1.1.110` above comes from its manifest.
With `NEAT_SCORER_BIN` pointing at this build,
`cargo test --locked --test real_scorer -- --nocapture` passed all seven tests
without a scorer-availability skip. This includes bit-identical cohort versus
standalone scores and ordering for identity, MLP, IF and clamped grafts,
documented directory fallback, ordinary verification and CLI selection.
`cargo test --locked --lib exact` also passed all 14 selected tests, including
legacy defaults, unsupported-scorer fallback, verification vetoes and reporting.
These are correctness checks using generated fixtures, not production trials.

The bounded search covered workspace directories under `/home/vibe`, `/tmp`
and `/var/tmp`, plus `/workspace`, `/opt`, `/mnt`, `/media` and `/srv`.
It found the scorer's checked-in `identity_data.bin` fixture, which is not a
production corpus. There is no `/data` mount in this container. No production
paths were supplied to this run.

Consequently, production cohort-width tuning and the sequential seed-1,
2700-second control/treatment trials were **not run**. Production improvement
per wall hour, acceptances, exact candidates per iteration, screen-versus-exact
ranks and the complete wall split remain **unmeasured**. Production scorer
failures, fallback executions and baseline vetoes are also **unmeasured**, not
zero. Generated-fixture validation cannot fill any of these entries.

The 1.5× decision rule therefore remains unevaluated. This is neither a
measured negative result nor a zero-gain control; there was no production
control trial. Legacy ranking and the existing cohort defaults remain in place.

### Production-input recheck (26 November 2026)

The executor recheck continued Forests checkpoint `54a38e9` on Linux aarch64,
with host label `GRQ-23`. Searches covered readable workspace checkouts under
`/home/vibe/auto-issue-work`, `/workspace`, `/tmp`, `/var/tmp`, `/mnt`, `/media`,
`/srv` and `/opt`, including hidden training/population directories but excluding
build/dependency caches and worker state. No source champion, matching binary
corpus or retained `experiments.jsonl` was located. No scorer/champion/corpus
environment settings were supplied. `/data` is absent; `/home/agent`, `/root`
and the workspace volume's `lost+found` were unreadable. This is a local
availability check, not a training-host inspection.

The GRQ checkout contains test creatures and two historical diagnostic captures
(`recurrent-synapse-5809bad99229.json` and
`recurrent-synapse-abb3851f5d57.json`). The adjacent GRQ evidence record identifies
them as quarantined recurrent-synapse captures from 6 May. They do not establish
a production champion, and no matching corpus was found. The scorer fixture
introduced by the validation checkout is also excluded from production evidence.

| Production prerequisite | Result |
|---|---|
| Champion checksum | Unavailable: no verified production source creature |
| Corpus checksum, identity, record and file counts | Unavailable: no matching production corpus located |
| Installed production scorer identity | Unavailable: a local source build does not identify the training host's binary |
| Resolved production treatment settings | Unavailable: production width tuning has not run |
| Sequential 2700-second A/B and retained journals | Not run: production inputs unavailable |

GitHub REST reads through `gh api` confirmed scorer prerequisite #683 is closed,
scorer PR #684 is merged, and Forests PR #151 merged as
`229d84f7d56e0717466d57ef770dde9d001a2cf3`. Initial GraphQL reads hit the account
rate limit; the REST reads succeeded.

The previous local scorer binary was absent in this container. Validation
rebuilt clean source commit `a164969ac4d96ff39eace7086ad22c0538d95705`,
manifest version `1.1.110`, with neat-core `v0.23.7`, using
`cargo build --locked --release --bin rust_scorer` and `rustc 1.99.1`.
The binary SHA-256 is
`8e6e46de1faf4ed46867e55e5ac2422c149932a5124d605c28a6e1099f77e26a`,
matching the earlier correctness build. Its `--help` confirms `--cohort` support.
This identifies the local validation binary, not the production-installed scorer.

With `NEAT_SCORER_BIN` explicitly pointing at this binary,
`cargo test --locked --test real_scorer -- --nocapture` passed all seven tests
without scorer-availability skips. `cargo test --locked --lib exact` passed all
14 selected tests. These cover full-cohort ranking, separate ordinary
winner/parent verification, diagnostic explore-quota behaviour, legacy fallback
and journal/report compatibility on generated fixtures; they are correctness
evidence rather than production measurements.

A completion-retry search at checkpoint `a4a7497` again found no verified
production champion, matching binary corpus or retained `experiments.jsonl`
under the readable workspace and temporary directories listed above. Dependency
and build caches and worker state were excluded. The matching creature files
were GRQ fixtures or historical diagnostic captures; the other `.bin` files
were browser snapshots. `/data` remains absent, and `NEAT_SCORER_BIN`, `SCORER`,
`C` and `D` are unset. No production inputs were available to measure promotion
cost, freeze a treatment width or start either trial. This reproduces the
outstanding production-evidence finding; it does not resolve it.

The existing promotion and reporting implementation was preserved. No
production width was selected from the generated-fixture profiles. Production
improvement per actual wall hour, acceptances, exact candidates per iteration,
wall split, rank comparisons, scorer failures, fallback executions and baseline
vetoes remain unmeasured. The 1.5× ratio is unevaluated; missing inputs do not
establish a negative result or a zero-gain control. Legacy defaults remain.

### Production-input recheck (30 November 2026)

On container host `vibe-coder-26951` (Linux), a bounded search of `/home/vibe`,
`/workspace`, `/tmp`, `/var/tmp`, `/mnt`, `/media`, `/srv` and `/opt`
(excluding build and dependency caches) for `.bin` files over 10 MB and
creature JSON over 2 MB found only cargo incremental build artefacts and npm
registry metadata. `/data` is absent and no scorer, champion or corpus
environment variables are set. No production trial ran; the A/B remains an
owner step on the training host, now ending in the `compare` command above.

A second search later the same day, on the same host, again found only build
artefacts and registry metadata, and no scorer on `PATH`. That pass had about
3900 seconds left. The two sequential 2700-second arms need 5400 seconds, so the
A/B could not have finished even with inputs present. Width tuning against
production `promote` cost was not attempted, because it needs the same inputs.
No ratio, positive or negative, exists. Legacy defaults remain.

## What to do with the answer

- **Stumps win repeatedly:** keep going; measure saturation via
  `scoreTrajectory`; try depth 2.
- **Stumps never win but XGBoost's converted trees do:** the native search is
  missing something — compare thresholds/features in the two journals.
- **Nothing wins economically:** that is the documented negative result. Do not
  add complexity; record it here and stop.

## Stump selection (Issue #189)

`search_stumps` now selects instead of sorting: the per-feature cap selects only
when it binds, and the global `top_k` is selected before only the retained
prefix is sorted. The frozen pre-change function lives in
`forests/examples/support/search_stumps_reference.rs`, and the benchmark asserts
that old and new return identical candidates (including gain bits).

Commands (from `forests/`):

```text
cargo run --release --example stump_select_bench -- --repeats 5
cargo run --release --example stump_select_bench -- --section tree --repeats 5
```

The tree before/after ran the same example, with the same `--section tree
--repeats 5`, on base commit `e71d4b3` (via a temporary worktree sharing the
target directory) and then immediately on the head commit.

Environment: aarch64 (Apple vendor, model name not reported by `lscpu`), 7 cores,
15 GiB RAM, `rustc 1.99.1 (58cf8f9c3 2026-10-13)`, `cargo 1.99.1`. This is a
shared parallel host, so timings are indicative only and nothing gates on them.
Allocation counts come from a counting global allocator and are exact.

### Operation: old (sort) against new (select)

Synthetic histograms (fixed-seed LCG, about one bin in seven empty),
`min_leaf_records` 5, median of 5 repeats with old and new interleaved ABBA.
`n` is the candidate count with an unbounded `top_k`; `n-1` is the near-full
case. Times are microseconds; peaks are bytes above the live bytes at call
start.

| features | bins | kinds | per-feat | top_k | n | old med us | new med us | speed-up | old rsd | new rsd | old allocs | new allocs | old peak B | new peak B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 16 | left | 0 | 32 | 115 | 14.9 | 9.2 | 1.63x | 10.1% | 2.6% | 145 | 121 | 32121 | 12633 |
| 8 | 16 | left | 0 | n-1 | 115 | 13.4 | 11.0 | 1.22x | 2.2% | 3.9% | 145 | 121 | 32121 | 12633 |
| 8 | 16 | left | 2 | 32 | 16 | 8.2 | 7.4 | 1.11x | 1.5% | 4.9% | 142 | 121 | 3159 | 3159 |
| 8 | 16 | left | 2 | n-1 | 16 | 8.2 | 7.1 | 1.16x | 1.9% | 0.6% | 142 | 121 | 3159 | 3159 |
| 8 | 16 | right | 0 | 32 | 115 | 14.0 | 8.8 | 1.60x | 41.5% | 2.5% | 145 | 121 | 32121 | 12633 |
| 8 | 16 | right | 0 | n-1 | 115 | 13.1 | 11.1 | 1.18x | 14.1% | 3.4% | 145 | 121 | 32121 | 12633 |
| 8 | 16 | right | 2 | 32 | 16 | 8.1 | 7.2 | 1.13x | 3.8% | 4.8% | 142 | 121 | 3156 | 3156 |
| 8 | 16 | right | 2 | n-1 | 16 | 7.9 | 7.0 | 1.12x | 2.5% | 3.1% | 142 | 121 | 3156 | 3156 |
| 8 | 16 | two-leaf | 0 | 32 | 113 | 13.6 | 9.5 | 1.44x | 5.3% | 60.9% | 143 | 119 | 31155 | 12627 |
| 8 | 16 | two-leaf | 0 | n-1 | 113 | 12.6 | 10.5 | 1.19x | 2.1% | 3.1% | 143 | 119 | 31155 | 12627 |
| 8 | 16 | two-leaf | 2 | 32 | 16 | 7.9 | 7.3 | 1.09x | 2.1% | 3.4% | 140 | 119 | 3156 | 3156 |
| 8 | 16 | two-leaf | 2 | n-1 | 16 | 8.0 | 7.2 | 1.10x | 29.8% | 2.7% | 140 | 119 | 3156 | 3156 |
| 8 | 16 | all | 0 | 32 | 343 | 50.1 | 20.9 | 2.40x | 6.9% | 19.8% | 397 | 351 | 95397 | 50181 |
| 8 | 16 | all | 0 | n-1 | 343 | 40.7 | 31.7 | 1.29x | 14.4% | 14.3% | 397 | 351 | 95397 | 50181 |
| 8 | 16 | all | 2 | 32 | 16 | 27.0 | 18.2 | 1.48x | 13.5% | 92.1% | 394 | 351 | 12459 | 7851 |
| 8 | 16 | all | 2 | n-1 | 16 | 19.0 | 11.8 | 1.61x | 2.9% | 1.2% | 394 | 351 | 12459 | 7851 |
| 8 | 64 | left | 0 | 32 | 502 | 67.0 | 30.1 | 2.22x | 67.6% | 179.7% | 555 | 510 | 98082 | 50658 |
| 8 | 64 | left | 0 | n-1 | 502 | 72.5 | 50.4 | 1.44x | 78.6% | 26.9% | 555 | 510 | 98082 | 50658 |
| 8 | 64 | left | 2 | 32 | 16 | 43.2 | 28.5 | 1.51x | 2.0% | 1.2% | 553 | 510 | 13959 | 7911 |
| 8 | 64 | left | 2 | n-1 | 16 | 41.6 | 28.0 | 1.48x | 2.2% | 0.7% | 553 | 510 | 13959 | 7911 |
| 8 | 64 | right | 0 | 32 | 501 | 74.8 | 38.4 | 1.95x | 2.1% | 15.2% | 554 | 509 | 97983 | 50655 |
| 8 | 64 | right | 0 | n-1 | 501 | 75.2 | 53.1 | 1.42x | 136.3% | 4.2% | 554 | 509 | 97983 | 50655 |
| 8 | 64 | right | 2 | 32 | 16 | 43.8 | 30.0 | 1.46x | 3.0% | 3.0% | 552 | 509 | 13959 | 7911 |
| 8 | 64 | right | 2 | n-1 | 16 | 42.2 | 28.6 | 1.47x | 0.9% | 12.5% | 552 | 509 | 13959 | 7911 |
| 8 | 64 | two-leaf | 0 | 32 | 500 | 73.8 | 37.6 | 1.96x | 5.4% | 4.9% | 553 | 508 | 97884 | 50652 |
| 8 | 64 | two-leaf | 0 | n-1 | 500 | 79.8 | 64.2 | 1.24x | 67.5% | 187.3% | 553 | 508 | 97884 | 50652 |
| 8 | 64 | two-leaf | 2 | 32 | 16 | 50.4 | 32.4 | 1.56x | 11.3% | 7.8% | 551 | 508 | 13959 | 7911 |
| 8 | 64 | two-leaf | 2 | n-1 | 16 | 45.3 | 29.9 | 1.51x | 5.3% | 3.8% | 551 | 508 | 13959 | 7911 |
| 8 | 64 | all | 0 | 32 | 1503 | 232.7 | 139.3 | 1.67x | 64.1% | 185.7% | 1572 | 1513 | 293949 | 201117 |
| 8 | 64 | all | 0 | n-1 | 1503 | 179.7 | 198.5 | 0.91x | 13.0% | 27.4% | 1572 | 1513 | 293949 | 201117 |
| 8 | 64 | all | 2 | 32 | 16 | 159.9 | 86.3 | 1.85x | 56.0% | 17.3% | 1570 | 1513 | 44865 | 26721 |
| 8 | 64 | all | 2 | n-1 | 16 | 157.0 | 81.2 | 1.93x | 65.7% | 11.1% | 1570 | 1513 | 44865 | 26721 |
| 8 | 256 | left | 0 | 32 | 2038 | 340.1 | 141.5 | 2.40x | 14.3% | 23.7% | 2107 | 2048 | 397602 | 202722 |
| 8 | 256 | left | 0 | n-1 | 2038 | 312.1 | 292.8 | 1.07x | 14.2% | 18.8% | 2107 | 2048 | 397602 | 202722 |
| 8 | 256 | left | 2 | 32 | 16 | 245.9 | 124.3 | 1.98x | 54.9% | 2.0% | 2105 | 2048 | 51399 | 26919 |
| 8 | 256 | left | 2 | n-1 | 16 | 168.5 | 86.5 | 1.95x | 125.1% | 20.8% | 2105 | 2048 | 51399 | 26919 |
| 8 | 256 | right | 0 | 32 | 2037 | 317.5 | 147.7 | 2.15x | 72.7% | 14.1% | 2106 | 2047 | 397503 | 202719 |
| 8 | 256 | right | 0 | n-1 | 2037 | 309.8 | 321.7 | 0.96x | 58.3% | 26.7% | 2106 | 2047 | 397503 | 202719 |
| 8 | 256 | right | 2 | 32 | 16 | 284.1 | 222.2 | 1.28x | 18.8% | 57.7% | 2104 | 2047 | 51399 | 26919 |
| 8 | 256 | right | 2 | n-1 | 16 | 252.6 | 133.5 | 1.89x | 20.7% | 6.0% | 2104 | 2047 | 51399 | 26919 |
| 8 | 256 | two-leaf | 0 | 32 | 2036 | 207.2 | 117.8 | 1.76x | 4.3% | 47.3% | 2105 | 2046 | 397404 | 202716 |
| 8 | 256 | two-leaf | 0 | n-1 | 2036 | 400.8 | 561.5 | 0.71x | 75.0% | 50.0% | 2105 | 2046 | 397404 | 202716 |
| 8 | 256 | two-leaf | 2 | 32 | 16 | 578.0 | 152.0 | 3.80x | 74.2% | 96.6% | 2103 | 2046 | 51399 | 26919 |
| 8 | 256 | two-leaf | 2 | n-1 | 16 | 131.4 | 87.8 | 1.50x | 33.1% | 48.3% | 2103 | 2046 | 51399 | 26919 |
| 8 | 256 | all | 0 | 32 | 6111 | 1742.6 | 534.4 | 3.26x | 71.0% | 31.2% | 6196 | 6123 | 1192509 | 804765 |
| 8 | 256 | all | 0 | n-1 | 6111 | 779.5 | 717.0 | 1.09x | 13.8% | 80.1% | 6196 | 6123 | 1192509 | 804765 |
| 8 | 256 | all | 2 | 32 | 16 | 839.0 | 337.0 | 2.49x | 16.8% | 16.3% | 6194 | 6123 | 175617 | 102177 |
| 8 | 256 | all | 2 | n-1 | 16 | 845.0 | 376.2 | 2.25x | 3.7% | 12.5% | 6194 | 6123 | 175617 | 102177 |
| 64 | 16 | left | 0 | 32 | 929 | 90.8 | 48.9 | 1.86x | 5.9% | 62.5% | 1130 | 938 | 270147 | 101091 |
| 64 | 16 | left | 0 | n-1 | 929 | 138.9 | 107.3 | 1.29x | 5.6% | 6.6% | 1130 | 938 | 270147 | 101091 |
| 64 | 16 | left | 2 | 32 | 128 | 40.4 | 34.9 | 1.16x | 8.6% | 3.8% | 1128 | 938 | 24960 | 14244 |
| 64 | 16 | left | 2 | n-1 | 128 | 42.4 | 36.0 | 1.18x | 9.2% | 3.4% | 1128 | 938 | 24960 | 14244 |
| 64 | 16 | right | 0 | 32 | 934 | 88.1 | 43.9 | 2.01x | 49.6% | 11.3% | 1135 | 943 | 270642 | 101106 |
| 64 | 16 | right | 0 | n-1 | 934 | 78.9 | 67.1 | 1.18x | 35.6% | 28.6% | 1135 | 943 | 270642 | 101106 |
| 64 | 16 | right | 2 | 32 | 128 | 67.7 | 60.2 | 1.12x | 11.8% | 4.2% | 1133 | 943 | 24960 | 14244 |
| 64 | 16 | right | 2 | n-1 | 128 | 66.1 | 60.1 | 1.10x | 6.3% | 1.9% | 1133 | 943 | 24960 | 14244 |
| 64 | 16 | two-leaf | 0 | 32 | 926 | 151.1 | 68.4 | 2.21x | 152.2% | 17.9% | 1126 | 935 | 180762 | 101082 |
| 64 | 16 | two-leaf | 0 | n-1 | 926 | 82.2 | 64.6 | 1.27x | 5.5% | 3.0% | 1126 | 935 | 180762 | 101082 |
| 64 | 16 | two-leaf | 2 | 32 | 128 | 46.7 | 64.9 | 0.72x | 28.7% | 41.2% | 1125 | 935 | 24960 | 14244 |
| 64 | 16 | two-leaf | 2 | n-1 | 128 | 66.5 | 62.5 | 1.06x | 5.2% | 1.8% | 1125 | 935 | 24960 | 14244 |
| 64 | 16 | all | 0 | 32 | 2789 | 544.6 | 168.1 | 3.24x | 3.6% | 10.3% | 3182 | 2800 | 810639 | 401583 |
| 64 | 16 | all | 0 | n-1 | 2789 | 502.3 | 343.5 | 1.46x | 7.3% | 9.4% | 3182 | 2800 | 810639 | 401583 |
| 64 | 16 | all | 2 | 32 | 128 | 237.7 | 143.2 | 1.66x | 61.5% | 15.6% | 3180 | 2800 | 24960 | 18939 |
| 64 | 16 | all | 2 | n-1 | 128 | 258.8 | 150.4 | 1.72x | 31.0% | 6.4% | 3180 | 2800 | 24960 | 18939 |
| 64 | 64 | left | 0 | 32 | 4007 | 974.1 | 320.5 | 3.04x | 14.2% | 14.4% | 4399 | 4018 | 783765 | 405237 |
| 64 | 64 | left | 0 | n-1 | 4007 | 838.1 | 556.3 | 1.51x | 5.5% | 7.0% | 4399 | 4018 | 783765 | 405237 |
| 64 | 64 | left | 2 | 32 | 128 | 371.1 | 243.4 | 1.52x | 12.0% | 35.8% | 4398 | 4018 | 25047 | 18999 |
| 64 | 64 | left | 2 | n-1 | 128 | 376.8 | 231.4 | 1.63x | 79.9% | 49.4% | 4398 | 4018 | 25047 | 18999 |
| 64 | 64 | right | 0 | 32 | 4001 | 797.7 | 293.3 | 2.72x | 27.5% | 59.1% | 4393 | 4012 | 783171 | 405219 |
| 64 | 64 | right | 0 | n-1 | 4001 | 769.9 | 549.0 | 1.40x | 62.1% | 21.2% | 4393 | 4012 | 783171 | 405219 |
| 64 | 64 | right | 2 | 32 | 128 | 239.4 | 141.9 | 1.69x | 22.8% | 27.5% | 4392 | 4012 | 25041 | 18996 |
| 64 | 64 | right | 2 | n-1 | 128 | 242.4 | 140.7 | 1.72x | 61.3% | 26.6% | 4392 | 4012 | 25041 | 18996 |
| 64 | 64 | two-leaf | 0 | 32 | 3995 | 790.3 | 280.3 | 2.82x | 6.0% | 31.2% | 4387 | 4006 | 782577 | 405201 |
| 64 | 64 | two-leaf | 0 | n-1 | 3995 | 525.7 | 554.8 | 0.95x | 39.1% | 18.8% | 4387 | 4006 | 782577 | 405201 |
| 64 | 64 | two-leaf | 2 | 32 | 128 | 420.8 | 251.6 | 1.67x | 55.1% | 24.6% | 4386 | 4006 | 25041 | 18996 |
| 64 | 64 | two-leaf | 2 | n-1 | 128 | 443.0 | 239.6 | 1.85x | 42.1% | 23.2% | 4386 | 4006 | 25041 | 18996 |
| 64 | 64 | all | 0 | 32 | 12003 | 2223.2 | 890.4 | 2.50x | 8.8% | 32.8% | 12523 | 12016 | 2349513 | 1608873 |
| 64 | 64 | all | 0 | n-1 | 12003 | 1948.8 | 1758.7 | 1.11x | 11.0% | 8.5% | 12523 | 12016 | 2349513 | 1608873 |
| 64 | 64 | all | 2 | 32 | 128 | 1380.8 | 639.8 | 2.16x | 34.3% | 27.1% | 12522 | 12016 | 55947 | 37803 |
| 64 | 64 | all | 2 | n-1 | 128 | 1353.7 | 426.7 | 3.17x | 46.1% | 49.7% | 12522 | 12016 | 55947 | 37803 |
| 64 | 256 | left | 0 | 32 | 16283 | 3929.0 | 1656.6 | 2.37x | 23.3% | 44.1% | 16803 | 16296 | 3178737 | 1621713 |
| 64 | 256 | left | 0 | n-1 | 16283 | 2677.6 | 3050.0 | 0.88x | 28.8% | 8.9% | 16803 | 16296 | 3178737 | 1621713 |
| 64 | 256 | left | 2 | 32 | 128 | 2109.0 | 954.3 | 2.21x | 18.5% | 10.7% | 16802 | 16296 | 62487 | 38007 |
| 64 | 256 | left | 2 | n-1 | 128 | 2382.4 | 1109.9 | 2.15x | 114.4% | 40.8% | 16802 | 16296 | 62487 | 38007 |
| 64 | 256 | right | 0 | 32 | 16283 | 4515.7 | 2116.7 | 2.13x | 47.9% | 33.3% | 16803 | 16296 | 3178737 | 1621713 |
| 64 | 256 | right | 0 | n-1 | 16283 | 2869.5 | 2838.8 | 1.01x | 17.2% | 30.6% | 16803 | 16296 | 3178737 | 1621713 |
| 64 | 256 | right | 2 | 32 | 128 | 1480.4 | 706.5 | 2.10x | 33.1% | 20.5% | 16802 | 16296 | 62487 | 38007 |
| 64 | 256 | right | 2 | n-1 | 128 | 1943.5 | 945.5 | 2.06x | 83.6% | 52.5% | 16802 | 16296 | 62487 | 38007 |
| 64 | 256 | two-leaf | 0 | 32 | 16273 | 3440.0 | 1240.1 | 2.77x | 25.8% | 13.0% | 16793 | 16286 | 3177747 | 1621683 |
| 64 | 256 | two-leaf | 0 | n-1 | 16273 | 2500.3 | 3715.2 | 0.67x | 17.3% | 28.4% | 16793 | 16286 | 3177747 | 1621683 |
| 64 | 256 | two-leaf | 2 | 32 | 128 | 2532.8 | 981.6 | 2.58x | 49.7% | 55.5% | 16792 | 16286 | 62487 | 38007 |
| 64 | 256 | two-leaf | 2 | n-1 | 128 | 2564.0 | 1246.5 | 2.06x | 41.9% | 37.9% | 16792 | 16286 | 62487 | 38007 |
| 64 | 256 | all | 0 | 32 | 48839 | 13035.5 | 3947.8 | 3.30x | 22.3% | 44.2% | 49487 | 48854 | 9535221 | 6437973 |
| 64 | 256 | all | 0 | n-1 | 48839 | 12537.0 | 7453.9 | 1.68x | 14.8% | 28.3% | 49487 | 48854 | 9535221 | 6437973 |
| 64 | 256 | all | 2 | 32 | 128 | 8684.3 | 3279.2 | 2.65x | 16.9% | 45.1% | 49486 | 48854 | 186705 | 113265 |
| 64 | 256 | all | 2 | n-1 | 128 | 6846.5 | 2639.0 | 2.59x | 15.0% | 35.3% | 49486 | 48854 | 186705 | 113265 |
| 256 | 16 | left | 0 | 32 | 3687 | 811.5 | 353.8 | 2.29x | 21.6% | 39.8% | 4465 | 3698 | 733653 | 404277 |
| 256 | 16 | left | 0 | n-1 | 3687 | 706.8 | 537.0 | 1.32x | 26.0% | 19.1% | 4465 | 3698 | 733653 | 404277 |
| 256 | 16 | left | 2 | 32 | 512 | 312.9 | 244.0 | 1.28x | 2.3% | 2.8% | 4464 | 3698 | 99840 | 52263 |
| 256 | 16 | left | 2 | n-1 | 512 | 336.7 | 152.8 | 2.20x | 108.8% | 105.7% | 4464 | 3698 | 99840 | 52263 |
| 256 | 16 | right | 0 | 32 | 3709 | 561.6 | 179.1 | 3.14x | 38.9% | 26.8% | 4487 | 3720 | 735831 | 404343 |
| 256 | 16 | right | 0 | n-1 | 3709 | 691.6 | 557.1 | 1.24x | 11.3% | 69.5% | 4487 | 3720 | 735831 | 404343 |
| 256 | 16 | right | 2 | 32 | 512 | 328.7 | 247.0 | 1.33x | 25.0% | 2.7% | 4486 | 3720 | 99840 | 52263 |
| 256 | 16 | right | 2 | n-1 | 512 | 408.1 | 346.4 | 1.18x | 137.1% | 53.7% | 4486 | 3720 | 99840 | 52263 |
| 256 | 16 | two-leaf | 0 | 32 | 3664 | 767.5 | 187.5 | 4.09x | 45.9% | 33.0% | 4442 | 3675 | 731376 | 404208 |
| 256 | 16 | two-leaf | 0 | n-1 | 3664 | 590.3 | 389.7 | 1.51x | 42.2% | 19.7% | 4442 | 3675 | 731376 | 404208 |
| 256 | 16 | two-leaf | 2 | 32 | 512 | 317.5 | 251.4 | 1.26x | 38.9% | 76.3% | 4441 | 3675 | 99840 | 52263 |
| 256 | 16 | two-leaf | 2 | n-1 | 512 | 470.6 | 281.1 | 1.67x | 29.3% | 23.7% | 4441 | 3675 | 99840 | 52263 |
| 256 | 16 | all | 0 | 32 | 11060 | 3711.1 | 935.0 | 3.97x | 21.4% | 56.5% | 12604 | 11073 | 2200860 | 1606044 |
| 256 | 16 | all | 0 | n-1 | 11060 | 2951.5 | 2008.8 | 1.47x | 13.9% | 23.7% | 12604 | 11073 | 2200860 | 1606044 |
| 256 | 16 | all | 2 | 32 | 512 | 1067.7 | 583.8 | 1.83x | 89.2% | 4.2% | 12603 | 11073 | 99840 | 56961 |
| 256 | 16 | all | 2 | n-1 | 512 | 972.9 | 589.7 | 1.65x | 33.5% | 1.3% | 12603 | 11073 | 99840 | 56961 |
| 256 | 64 | left | 0 | 32 | 16006 | 4210.4 | 1575.9 | 2.67x | 13.4% | 63.9% | 17553 | 16019 | 4632018 | 1620882 |
| 256 | 64 | left | 0 | n-1 | 16006 | 3529.3 | 2568.9 | 1.37x | 3.2% | 9.3% | 17553 | 16019 | 4632018 | 1620882 |
| 256 | 64 | left | 2 | 32 | 512 | 1107.5 | 572.4 | 1.93x | 21.8% | 23.1% | 17551 | 16019 | 99840 | 57015 |
| 256 | 64 | left | 2 | n-1 | 512 | 1504.2 | 856.4 | 1.76x | 18.5% | 16.0% | 17551 | 16019 | 99840 | 57015 |
| 256 | 64 | right | 0 | 32 | 16007 | 4249.1 | 1211.5 | 3.51x | 20.9% | 20.3% | 17554 | 16020 | 4632117 | 1620885 |
| 256 | 64 | right | 0 | n-1 | 16007 | 3414.8 | 2649.8 | 1.29x | 26.0% | 16.7% | 17554 | 16020 | 4632117 | 1620885 |
| 256 | 64 | right | 2 | 32 | 512 | 961.2 | 601.3 | 1.60x | 7.7% | 2.3% | 17552 | 16020 | 99840 | 57012 |
| 256 | 64 | right | 2 | n-1 | 512 | 1487.4 | 975.4 | 1.52x | 19.0% | 37.6% | 17552 | 16020 | 99840 | 57012 |
| 256 | 64 | two-leaf | 0 | 32 | 15973 | 3995.7 | 2260.8 | 1.77x | 31.1% | 30.5% | 17520 | 15986 | 4628751 | 1620783 |
| 256 | 64 | two-leaf | 0 | n-1 | 15973 | 3769.9 | 3876.9 | 0.97x | 8.3% | 20.9% | 17520 | 15986 | 4628751 | 1620783 |
| 256 | 64 | two-leaf | 2 | 32 | 512 | 1533.0 | 991.8 | 1.55x | 12.7% | 15.8% | 17518 | 15986 | 99840 | 57012 |
| 256 | 64 | two-leaf | 2 | n-1 | 512 | 1580.8 | 993.8 | 1.59x | 29.3% | 143.6% | 17518 | 15986 | 99840 | 57012 |
| 256 | 64 | all | 0 | 32 | 47986 | 16271.7 | 3183.9 | 5.11x | 14.7% | 35.3% | 50045 | 48001 | 13892886 | 6435414 |
| 256 | 64 | all | 0 | n-1 | 47986 | 12780.0 | 7759.2 | 1.65x | 11.9% | 9.2% | 50045 | 48001 | 13892886 | 6435414 |
| 256 | 64 | all | 2 | 32 | 512 | 5562.1 | 2369.0 | 2.35x | 9.6% | 14.6% | 50043 | 48001 | 99840 | 75819 |
| 256 | 64 | all | 2 | n-1 | 512 | 5272.0 | 2502.2 | 2.11x | 20.0% | 20.6% | 50043 | 48001 | 99840 | 75819 |
| 256 | 256 | left | 0 | 32 | 65172 | 20882.9 | 5606.6 | 3.72x | 4.6% | 39.0% | 67230 | 65187 | 12718908 | 6486972 |
| 256 | 256 | left | 0 | n-1 | 65172 | 22279.0 | 15544.5 | 1.43x | 21.7% | 8.2% | 67230 | 65187 | 12718908 | 6486972 |
| 256 | 256 | left | 2 | 32 | 512 | 8207.9 | 3731.7 | 2.20x | 13.8% | 11.5% | 67229 | 65187 | 100503 | 76023 |
| 256 | 256 | left | 2 | n-1 | 512 | 7719.3 | 3382.4 | 2.28x | 6.0% | 31.1% | 67229 | 65187 | 100503 | 76023 |
| 256 | 256 | right | 0 | 32 | 65162 | 21194.0 | 6189.6 | 3.42x | 13.6% | 16.5% | 67220 | 65177 | 12717918 | 6486942 |
| 256 | 256 | right | 0 | n-1 | 65162 | 18749.4 | 12978.2 | 1.44x | 7.0% | 9.3% | 67220 | 65177 | 12717918 | 6486942 |
| 256 | 256 | right | 2 | 32 | 512 | 8696.2 | 4951.8 | 1.76x | 34.2% | 12.4% | 67219 | 65177 | 100503 | 76023 |
| 256 | 256 | right | 2 | n-1 | 512 | 10322.6 | 5140.2 | 2.01x | 22.9% | 35.3% | 67219 | 65177 | 100503 | 76023 |
| 256 | 256 | two-leaf | 0 | 32 | 65133 | 19917.0 | 6277.0 | 3.17x | 29.7% | 23.4% | 67191 | 65148 | 12715047 | 6486855 |
| 256 | 256 | two-leaf | 0 | n-1 | 65133 | 18324.8 | 11866.9 | 1.54x | 16.2% | 17.7% | 67191 | 65148 | 12715047 | 6486855 |
| 256 | 256 | two-leaf | 2 | 32 | 512 | 9095.8 | 3843.9 | 2.37x | 11.9% | 7.8% | 67190 | 65148 | 100503 | 76023 |
| 256 | 256 | two-leaf | 2 | n-1 | 512 | 8735.6 | 4476.0 | 1.95x | 3.7% | 16.3% | 67190 | 65148 | 100503 | 76023 |
| 256 | 256 | all | 0 | 32 | 195467 | 51214.6 | 24843.7 | 2.06x | 24.5% | 69.1% | 198037 | 195484 | 28769505 | 25752225 |
| 256 | 256 | all | 0 | n-1 | 195467 | 46808.0 | 51494.8 | 0.91x | 18.5% | 40.2% | 198037 | 195484 | 28769505 | 25752225 |
| 256 | 256 | all | 2 | 32 | 512 | 28067.8 | 10139.2 | 2.77x | 6.3% | 9.9% | 198036 | 195484 | 224721 | 151281 |
| 256 | 256 | all | 2 | n-1 | 512 | 27569.4 | 11149.8 | 2.47x | 7.7% | 16.6% | 198036 | 195484 | 224721 | 151281 |
| 1024 | 16 | left | 0 | 32 | 14884 | 3878.2 | 1069.6 | 3.63x | 10.7% | 5.4% | 17968 | 14897 | 2948076 | 1617516 |
| 1024 | 16 | left | 0 | n-1 | 14884 | 3976.0 | 2566.8 | 1.55x | 19.6% | 10.1% | 17968 | 14897 | 2948076 | 1617516 |
| 1024 | 16 | left | 2 | 32 | 2048 | 1472.0 | 996.1 | 1.48x | 16.0% | 16.9% | 17967 | 14897 | 399360 | 204327 |
| 1024 | 16 | left | 2 | n-1 | 2048 | 1316.2 | 994.7 | 1.32x | 31.2% | 12.5% | 17967 | 14897 | 399360 | 204327 |
| 1024 | 16 | right | 0 | 32 | 14910 | 3620.4 | 933.4 | 3.88x | 28.0% | 27.8% | 17994 | 14923 | 2950650 | 1617594 |
| 1024 | 16 | right | 0 | n-1 | 14910 | 3401.7 | 2553.5 | 1.33x | 13.9% | 13.7% | 17994 | 14923 | 2950650 | 1617594 |
| 1024 | 16 | right | 2 | 32 | 2048 | 1574.0 | 1069.9 | 1.47x | 24.0% | 15.9% | 17993 | 14923 | 399360 | 204327 |
| 1024 | 16 | right | 2 | n-1 | 2048 | 1844.3 | 1163.9 | 1.58x | 30.7% | 48.0% | 17993 | 14923 | 399360 | 204327 |
| 1024 | 16 | two-leaf | 0 | 32 | 14762 | 4396.2 | 1414.7 | 3.11x | 14.4% | 31.6% | 17846 | 14775 | 2935998 | 1617150 |
| 1024 | 16 | two-leaf | 0 | n-1 | 14762 | 2703.0 | 2270.9 | 1.19x | 41.4% | 10.9% | 17846 | 14775 | 2935998 | 1617150 |
| 1024 | 16 | two-leaf | 2 | 32 | 2048 | 937.0 | 766.4 | 1.22x | 92.6% | 26.2% | 17845 | 14775 | 399360 | 204327 |
| 1024 | 16 | two-leaf | 2 | n-1 | 2048 | 1101.5 | 1023.4 | 1.08x | 50.7% | 15.5% | 17845 | 14775 | 399360 | 204327 |
| 1024 | 16 | all | 0 | 32 | 44556 | 12019.7 | 4242.0 | 2.83x | 9.7% | 24.1% | 50710 | 44571 | 8834724 | 6425124 |
| 1024 | 16 | all | 0 | n-1 | 44556 | 11784.7 | 7537.1 | 1.56x | 9.5% | 39.6% | 50710 | 44571 | 8834724 | 6425124 |
| 1024 | 16 | all | 2 | 32 | 2048 | 4347.0 | 2377.8 | 1.83x | 17.2% | 11.2% | 50709 | 44571 | 399360 | 209025 |
| 1024 | 16 | all | 2 | n-1 | 2048 | 3367.4 | 2445.5 | 1.38x | 17.0% | 22.1% | 50709 | 44571 | 399360 | 209025 |
| 1024 | 64 | left | 0 | 32 | 64043 | 21430.8 | 4680.6 | 4.58x | 12.5% | 32.8% | 70200 | 64058 | 18628257 | 6483585 |
| 1024 | 64 | left | 0 | n-1 | 64043 | 16569.4 | 12229.0 | 1.35x | 14.4% | 8.4% | 70200 | 64058 | 18628257 | 6483585 |
| 1024 | 64 | left | 2 | 32 | 2048 | 6563.0 | 3213.0 | 2.04x | 16.6% | 21.0% | 70198 | 64058 | 399360 | 209079 |
| 1024 | 64 | left | 2 | n-1 | 2048 | 6260.3 | 4397.3 | 1.42x | 23.8% | 22.7% | 70198 | 64058 | 399360 | 209079 |
| 1024 | 64 | right | 0 | 32 | 64056 | 19490.4 | 5859.5 | 3.33x | 5.7% | 19.2% | 70212 | 64071 | 12534696 | 6483624 |
| 1024 | 64 | right | 0 | n-1 | 64056 | 16398.5 | 11070.5 | 1.48x | 10.3% | 9.1% | 70212 | 64071 | 12534696 | 6483624 |
| 1024 | 64 | right | 2 | 32 | 2048 | 6102.4 | 4032.8 | 1.51x | 12.5% | 27.0% | 70211 | 64071 | 399360 | 209079 |
| 1024 | 64 | right | 2 | n-1 | 2048 | 4815.5 | 4130.3 | 1.17x | 16.8% | 17.0% | 70211 | 64071 | 399360 | 209079 |
| 1024 | 64 | two-leaf | 0 | 32 | 63918 | 18560.5 | 5948.7 | 3.12x | 11.5% | 28.9% | 70074 | 63933 | 12471882 | 6483210 |
| 1024 | 64 | two-leaf | 0 | n-1 | 63918 | 15494.2 | 12711.1 | 1.22x | 9.9% | 18.9% | 70074 | 63933 | 12471882 | 6483210 |
| 1024 | 64 | two-leaf | 2 | 32 | 2048 | 5938.0 | 2694.7 | 2.20x | 14.0% | 19.8% | 70073 | 63933 | 399360 | 209079 |
| 1024 | 64 | two-leaf | 2 | n-1 | 2048 | 5781.4 | 3917.8 | 1.48x | 5.1% | 14.2% | 70073 | 63933 | 399360 | 209079 |
| 1024 | 64 | all | 0 | 32 | 192017 | 62413.0 | 17337.9 | 3.60x | 26.1% | 26.0% | 200221 | 192034 | 28274067 | 25741875 |
| 1024 | 64 | all | 0 | n-1 | 192017 | 58606.5 | 36578.2 | 1.60x | 5.1% | 10.5% | 200221 | 192034 | 28274067 | 25741875 |
| 1024 | 64 | all | 2 | 32 | 2048 | 20883.2 | 10586.4 | 1.97x | 8.7% | 6.6% | 200220 | 192034 | 399360 | 227889 |
| 1024 | 64 | all | 2 | n-1 | 2048 | 21232.0 | 10387.5 | 2.04x | 8.6% | 26.7% | 200220 | 192034 | 399360 | 227889 |
| 1024 | 256 | left | 0 | 32 | 260653 | 96104.6 | 24112.3 | 3.99x | 9.0% | 29.8% | 268857 | 260670 | 38360871 | 25947783 |
| 1024 | 256 | left | 0 | n-1 | 260653 | 76219.9 | 55485.1 | 1.37x | 4.4% | 6.4% | 268857 | 260670 | 38360871 | 25947783 |
| 1024 | 256 | left | 2 | 32 | 2048 | 28295.9 | 13916.8 | 2.03x | 10.9% | 9.4% | 268856 | 260670 | 399360 | 228084 |
| 1024 | 256 | left | 2 | n-1 | 2048 | 28701.3 | 11837.0 | 2.42x | 10.1% | 8.3% | 268856 | 260670 | 399360 | 228084 |
| 1024 | 256 | right | 0 | 32 | 260648 | 144810.8 | 45760.1 | 3.16x | 13.3% | 40.6% | 268853 | 260665 | 63231480 | 25947768 |
| 1024 | 256 | right | 0 | n-1 | 260648 | 119388.1 | 65031.7 | 1.84x | 79.5% | 24.4% | 268853 | 260665 | 63231480 | 25947768 |
| 1024 | 256 | right | 2 | 32 | 2048 | 33038.8 | 14996.0 | 2.20x | 8.9% | 27.3% | 268851 | 260665 | 399360 | 228084 |
| 1024 | 256 | right | 2 | n-1 | 2048 | 34362.2 | 15217.4 | 2.26x | 9.9% | 8.1% | 268851 | 260665 | 399360 | 228084 |
| 1024 | 256 | two-leaf | 0 | 32 | 260533 | 113649.1 | 34523.1 | 3.29x | 8.3% | 15.8% | 268738 | 260550 | 63225663 | 25947423 |
| 1024 | 256 | two-leaf | 0 | n-1 | 260533 | 97602.2 | 76119.3 | 1.28x | 16.6% | 18.5% | 268738 | 260550 | 63225663 | 25947423 |
| 1024 | 256 | two-leaf | 2 | 32 | 2048 | 37573.6 | 14935.1 | 2.52x | 8.4% | 8.3% | 268736 | 260550 | 399360 | 228084 |
| 1024 | 256 | two-leaf | 2 | n-1 | 2048 | 35996.5 | 16385.3 | 2.20x | 13.1% | 16.2% | 268736 | 260550 | 399360 | 228084 |
| 1024 | 256 | all | 0 | 32 | 781834 | 466192.9 | 226751.5 | 2.06x | 29.1% | 35.7% | 792087 | 781853 | 189885438 | 103008798 |
| 1024 | 256 | all | 0 | n-1 | 781834 | 474785.1 | 283263.0 | 1.68x | 21.0% | 30.3% | 792087 | 781853 | 189885438 | 103008798 |
| 1024 | 256 | all | 2 | 32 | 2048 | 114309.2 | 42993.5 | 2.66x | 8.6% | 6.1% | 792085 | 781853 | 399360 | 303336 |
| 1024 | 256 | all | 2 | n-1 | 2048 | 121604.2 | 44593.1 | 2.73x | 23.0% | 14.0% | 792085 | 781853 | 399360 | 303336 |

Reading: a small `top_k` gains most (median about 2.8x uncapped, 1.7x capped).
A near-full `top_k` with no cap is the weakest case, and some of those rows are
slower (worst 0.67x to 0.72x, for example 64 features x 256 bins two-leaf `n-1`
at 0.67x and 8 x 256 two-leaf `n-1` at 0.71x), because selection discards almost
nothing before the final sort. The 0.72x row (64 x 16 two-leaf, cap 2, `top_k`
32) is a capped small-`top_k` row with a high spread. The relative spread across
5 repeats is high on this shared host. Production callers use a small `top_k`
(16 by default in the run loop, `--top-k`) or take only the first stump of an
unbounded `top_k` (`grow_tree`, refine, boosting). The tree workload, which is
the unbounded case in production, fell from 134.8 ms to 101.8 ms median, with
allocated bytes down 71% and peak down 44%. The enclosing histogram-build
workload moves 0.98x to 1.13x, within noise, because accumulation dominates. The
bench's printed old and new total-bytes columns are omitted from the table for
width; run the command to see them.

### Workload: `from_source` plus `search_stumps`

50,000 records, 64 bins, `top_k` 32, medians of 5 repeats (milliseconds). The
histogram build dominates, so the search change is a small share here.

| records | features | bins | per-feat | top_k | old med ms | old min | old max | old rsd | new med ms | new min | new max | new rsd | speed-up |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 50000 | 64 | 64 | 0 | 32 | 13.79 | 9.75 | 17.52 | 20.0% | 12.72 | 10.86 | 14.12 | 11.0% | 1.084x |
| 50000 | 64 | 64 | 2 | 32 | 15.04 | 11.31 | 17.22 | 13.1% | 14.39 | 6.92 | 18.18 | 30.4% | 1.045x |
| 50000 | 256 | 64 | 0 | 32 | 86.19 | 81.41 | 113.21 | 13.0% | 76.16 | 74.24 | 98.91 | 11.5% | 1.132x |
| 50000 | 256 | 64 | 2 | 32 | 76.59 | 67.23 | 85.49 | 9.1% | 78.31 | 74.64 | 91.51 | 7.7% | 0.978x |

### Tree: repeated `grow_tree`

50,000 records, 64 features, 64 bins, depth 3, best-first, roots `None` plus
four forced roots (15 trees), 5 repeats after one warm-up.

| build | med ms | min ms | max ms | rsd | allocs | bytes | peak |
|---|---|---|---|---|---|---|---|
| base `e71d4b3` | 134.8 | 117.3 | 141.0 | 6.7% | 114004 | 42760750 | 1285013 |
| head | 101.8 | 82.5 | 122.0 | 12.5% | 104495 | 12452590 | 719765 |

Hardware detail from `lscpu`:

```text
Architecture:                            aarch64
CPU op-mode(s):                          64-bit
Byte Order:                              Little Endian
CPU(s):                                  7
On-line CPU(s) list:                     0-6
Vendor ID:                               Apple
Model name:                              -
Model:                                   0
Thread(s) per core:                      1
Core(s) per cluster:                     7
Socket(s):                               -
Cluster(s):                              1
Stepping:                                0x0
BogoMIPS:                                48.00
Flags:                                   fp asimd aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm jscvt fcma lrcpc dcpop sha3 asimddp sha512 asimdfhm dit uscat ilrcpc flagm sb dcpodp flagm2 frint i8mm bf16 afp rpres
NUMA node(s):                            1
NUMA node0 CPU(s):                       0-6
Vulnerability Gather data sampling:      Not affected
Vulnerability Ghostwrite:                Not affected
Vulnerability Indirect target selection: Not affected
```

## Ranking selection (Issue #190)

Five ranking sites used to sort every candidate and then truncate. Four now
partition around the cut-off and order only the kept prefix: the error-ranked
feature selection (`strategies::error_ranked_selection`), the hidden-column cap
(`hidden::rank_hidden_columns`), the refine leaf cap (`refine::rank_leaves`)
and the oblique candidate cap (`oblique::rank_by_gain`). The first three use
unstable selection under a total comparator. The oblique cap keeps a stable
variant that first pairs every item with its input index, so ties keep their
push order exactly as the old stable sort did. The fifth site, the linear stump
cap in `linear::search_linear_stumps`, was tried and is not retained (see
"Linear stumps: not retained" below). The frozen pre-change code lives in
`forests/examples/support/ranking_reference.rs`, and the benchmark aborts with
a non-zero exit if any live output differs from it (floats compared as bits).

Commands (from `forests/`):

```text
cargo run --release --example ranking_select_bench -- --repeats 5
cargo run --release --example ranking_workload_bench -- --repeats 5
cargo run --release --example ranking_select_bench -- --repeats 5 --section leaves
cargo run --release --example ranking_workload_bench -- --repeats 15 --section refine
cargo run --release --example ranking_workload_bench -- --repeats 9 --section full
```

The refine and full rows below were re-measured with the last three commands,
the base built from a `git worktree` of a4afe53 with
`CARGO_TARGET_DIR=<checkout>/target/base-190 cargo build --release --example
ranking_workload_bench`.

The base for the workload tables ran the identical `ranking_workload_bench.rs`
on `origin/Develop` (a4afe53), exported with `git archive` into a separate
directory (`/tmp/base190`) and built there with
`CARGO_TARGET_DIR=/tmp/target190-base cargo build --release --example
ranking_workload_bench`. The head binary is the same file built from the
checkout. The file uses only public APIs that exist on both sides. The
operation benchmark compares the live function with the frozen reference inside
one build, so it needs no second checkout. Each timed sample runs a batch of
calls (up to 4000 for small pools, 97 at n = 4096) on inputs cloned before the
timer starts, so clone cost is excluded from both arms; dropping each result is
inside the timer for both. Old and new samples interleave ABBA, and times below
are microseconds per call.

Environment: aarch64 (Apple vendor, model name not reported by `lscpu`), 7
cores (`nproc`; the workload bench prints available parallelism 6), 15.7 GiB
RAM (`MemTotal` 16505020 kB), `rustc 1.99.1 (58cf8f9c3 2026-10-13)`. This is a
shared parallel host, so timings are indicative only and nothing gates on them.
Allocation counts come from a counting global allocator and are exact.

### Operation: old (sort) against new (select)

Synthetic fixed-seed inputs with tied scores (about a third of scores fall on
four shared levels; UUIDs also repeat). Pool sizes are 4, 8, 64, 512 and 4096 (features 4 to 1024 for the
error-ranked path). Keep values are 1, about 5%, about 50%, `n - 1`, `n` and,
where the function truncates rather than slices, `2n`. Median of 5 repeats.
Allocation and peak deltas are new minus old per call; the peak is bytes above
the live bytes at call start. The linear stump rows were measured at commit
1028e57 with `cargo run --release --example ranking_select_bench -- --section
linear --repeats 5`, before the linear change was reverted. They are a recorded
experiment: that section and function no longer exist. The refine leaf rows
time the complete operation: both arms compute each leaf's spread from the
per-leaf sums (`weight`, `sum`, `sum_sq`) inside the comparator, replacing the
earlier rows that used prebuilt arrays. The old leaf sort allocated a
32768-byte buffer at n = 4096; the new selection allocates nothing.

| path | rows | speed-up median | min | max | rows below 1.00x | alloc delta | peak delta (B) |
|---|---|---|---|---|---|---|---|
| error-ranked features | 23 | 2.42x | 1.11x | 20.60x | 0 | -2 to -1 | -16384 to -8 |
| hidden columns | 28 | 1.09x | 0.84x | 3.62x | 8 | -1 to 0 | -163840 to 0 |
| refine leaves | 28 | 1.29x | 0.75x | 21.79x | 7 | -1 to 0 | -32768 to 0 |
| linear stumps (experiment, not retained) | 28 | 1.03x | 0.46x | 6.74x | 7 | 0 to +2 | 0 to +32768 |
| oblique candidates | 28 | 1.07x | 0.59x | 2.24x | 8 | 0 to +2 | 0 to +32768 |

Restricted to pools of 64 or more, the median speed-up is 4.05x (error-ranked,
minimum 2.12x), 1.19x (hidden, minimum 0.84x), 1.79x (leaves, minimum 0.87x),
1.84x (linear experiment, minimum 1.00x) and 1.15x (oblique, minimum 0.95x). With
`keep = n` the error-ranked path is 13.97x to 20.60x faster at n of 64 or more
because nothing needs ordering before the final index sort, while the other
four (linear included) are 0.95x to 1.43x there.

Every row below 0.90x (all are timings of 0.01 to 0.5 microseconds per call,
except the hidden row at 64 candidates and the refine row at 512 candidates,
which is 30 microseconds with 16% spread and a cap one below the pool):

| path | n | keep | old us | new us | speed-up | new rsd |
|---|---|---|---|---|---|---|
| hidden columns | 64 | 63 | 1.603 | 1.912 | 0.84x | 3.1% |
| refine leaves | 4 | 2 | 0.061 | 0.074 | 0.82x | 22.0% |
| refine leaves | 4 | 3 | 0.061 | 0.082 | 0.75x | 3.1% |
| refine leaves | 8 | 7 | 0.091 | 0.112 | 0.81x | 0.3% |
| refine leaves | 512 | 511 | 29.660 | 34.288 | 0.87x | 16.3% |
| linear stumps (experiment) | 4 | 1 | 0.042 | 0.071 | 0.60x | 10.8% |
| linear stumps (experiment) | 4 | 2 | 0.042 | 0.087 | 0.48x | 5.9% |
| linear stumps (experiment) | 4 | 3 | 0.037 | 0.081 | 0.46x | 2.7% |
| linear stumps (experiment) | 8 | 4 | 0.079 | 0.130 | 0.61x | 8.6% |
| linear stumps (experiment) | 8 | 7 | 0.081 | 0.134 | 0.60x | 2.6% |
| oblique candidates | 4 | 1 | 0.224 | 0.340 | 0.66x | 15.8% |
| oblique candidates | 4 | 2 | 0.226 | 0.290 | 0.78x | 6.2% |
| oblique candidates | 4 | 8 | 0.187 | 0.319 | 0.59x | 26.3% |
| oblique candidates | 8 | 4 | 0.447 | 0.517 | 0.86x | 8.1% |
| oblique candidates | 8 | 7 | 0.442 | 0.532 | 0.83x | 5.8% |

The full per-row table, with min/max, spread and byte columns, is the output
of the first command; it is not reproduced here for width.

### Workload: whole strategy calls

Each row times one public strategy call on a fixed-seed fixture (fixture
building outside the timer). The two binaries ran interleaved in ABBA order,
base, head, head, base, each as
`ranking_workload_bench --repeats 5 --raw` (`--raw` appends every timed sample
to its row), run one at a time on the same host. Each side therefore has 10
samples per row, and the table gives the median of those 10 and the relative
standard deviation of the same 10. `head/base` above 1.00x means head was
slower. Config columns are, in order: Features `features records fraction`;
Linear `features records pool keep`; Oblique `features records combos count`;
Hidden `inputs records hidden max`.
Allocation counts, bytes and peak come from one extra timed-call-only run
(identical between runs of one side).

Linear rows now measure identical code on both sides (`linear.rs` is back to
base), so their head/base ratios are the host noise floor for this method:
0.85x to 1.06x, median 0.97x, over nine rows with 3% to 14% spread.

| section | config | base ms | head ms | head/base | base rsd | head rsd | allocs b/h | bytes b/h | peak b/h |
|---|---|---|---|---|---|---|---|---|---|
| Features | 8 10000 0.05 | 0.44 | 0.47 | 1.09x | 2.7% | 41.5% | 165/164 | 727614/727606 | 677710/677710 |
| Features | 8 10000 0.5 | 0.44 | 0.48 | 1.10x | 0.7% | 10.1% | 165/164 | 757662/757630 | 677710/677710 |
| Features | 8 10000 1 | 0.51 | 0.49 | 0.95x | 10.9% | 31.0% | 165/164 | 797726/797662 | 677710/677710 |
| Features | 64 10000 0.05 | 3.07 | 2.97 | 0.97x | 8.1% | 7.8% | 333/332 | 3214998/3214966 | 3086214/3086214 |
| Features | 64 10000 0.5 | 3.26 | 3.17 | 0.97x | 9.0% | 12.6% | 333/332 | 3495446/3495190 | 3086214/3086214 |
| Features | 64 10000 1 | 3.26 | 3.14 | 0.96x | 6.5% | 17.2% | 333/332 | 3815958/3815446 | 3086214/3086214 |
| Features | 256 10000 0.05 | 16.58 | 15.70 | 0.95x | 8.4% | 5.9% | 909/908 | 11730294/11730190 | 11343942/11343942 |
| Features | 256 10000 0.5 | 16.41 | 15.72 | 0.96x | 3.3% | 7.9% | 909/908 | 12882134/12881110 | 11343942/11343942 |
| Features | 256 10000 1 | 17.71 | 16.47 | 0.93x | 3.3% | 8.2% | 909/908 | 14164182/14162134 | 11343942/11343942 |
| Features | 1024 10000 0.05 | 81.89 | 83.87 | 1.02x | 2.7% | 3.9% | 3214/3212 | 45837910/45821110 | 44374854/44374854 |
| Features | 1024 10000 0.5 | 84.86 | 79.57 | 0.94x | 2.1% | 7.5% | 3214/3212 | 50445270/50424790 | 44374854/44374854 |
| Features | 1024 10000 1 | 87.84 | 83.59 | 0.95x | 4.5% | 5.3% | 3214/3212 | 55573462/55548886 | 44374854/44374854 |
| Linear | 32 20000 4 (asked 4) 1 | 2.37 | 2.04 | 0.86x | 12.8% | 10.4% | 928/928 | 331680/331680 | 90400/90400 |
| Linear | 32 20000 4 (asked 4) 8 | 2.43 | 2.08 | 0.85x | 6.7% | 12.5% | 928/928 | 331680/331680 | 90400/90400 |
| Linear | 32 20000 4 (asked 4) all | 2.32 | 2.25 | 0.97x | 13.7% | 7.8% | 928/928 | 331680/331680 | 90400/90400 |
| Linear | 32 20000 24 (asked 24) 1 | 10.86 | 9.76 | 0.90x | 4.3% | 5.6% | 4912/4912 | 1817216/1817216 | 94208/94208 |
| Linear | 32 20000 24 (asked 24) 8 | 10.44 | 10.67 | 1.02x | 6.6% | 2.6% | 4912/4912 | 1817216/1817216 | 94208/94208 |
| Linear | 32 20000 24 (asked 24) all | 9.81 | 10.38 | 1.06x | 12.6% | 3.8% | 4912/4912 | 1817216/1817216 | 94208/94208 |
| Linear | 32 20000 63 (asked 96) 1 | 26.11 | 25.30 | 0.97x | 11.8% | 6.1% | 12674/12674 | 4700248/4700248 | 98560/98560 |
| Linear | 32 20000 63 (asked 96) 8 | 26.46 | 25.12 | 0.95x | 3.0% | 7.2% | 12674/12674 | 4700248/4700248 | 98560/98560 |
| Linear | 32 20000 63 (asked 96) all | 25.94 | 25.57 | 0.99x | 4.5% | 3.2% | 12674/12674 | 4700248/4700248 | 98560/98560 |
| Oblique | 16 20000 8 1 | 9.23 | 8.82 | 0.96x | 7.6% | 2.7% | 436/436 | 14183839/14182975 | 412717/412717 |
| Oblique | 16 20000 8 4 | 14.11 | 14.10 | 1.00x | 4.1% | 4.1% | 694/694 | 21871129/21870265 | 412717/412717 |
| Oblique | 16 20000 8 all | 67.61 | 68.79 | 1.02x | 4.9% | 3.4% | 3491/3491 | 105161128/105161128 | 425641/425641 |
| Oblique | 16 20000 64 1 | 22.49 | 20.34 | 0.90x | 5.8% | 5.8% | 1053/1054 | 32133367/32134103 | 430445/430445 |
| Oblique | 16 20000 64 4 | 27.95 | 27.39 | 0.98x | 4.7% | 5.4% | 1391/1392 | 42384350/42385086 | 430445/430445 |
| Oblique | 16 20000 64 all | 197.86 | 197.23 | 1.00x | 1.2% | 2.4% | 9925/9925 | 298663396/298663396 | 460803/460803 |
| Oblique | 16 20000 256 1 | 63.16 | 61.97 | 0.98x | 3.5% | 3.3% | 3135/3136 | 92413507/92415747 | 506561/506561 |
| Oblique | 16 20000 256 4 | 70.09 | 68.11 | 0.97x | 3.0% | 3.0% | 3433/3434 | 101382654/101384894 | 506561/506561 |
| Oblique | 16 20000 256 all | 637.28 | 640.80 | 1.01x | 2.5% | 1.4% | 31897/31897 | 959947352/959947352 | 611985/611985 |
| Hidden | 6 40000 3 1 | 4.32 | 3.94 | 0.91x | 7.1% | 6.5% | 88165/88165 | 3348618/3348618 | 506078/506078 |
| Hidden | 6 40000 3 2 | 4.38 | 4.19 | 0.96x | 6.2% | 5.4% | 88167/88167 | 3428806/3428806 | 583738/583738 |
| Hidden | 6 40000 3 all | 4.41 | 4.43 | 1.00x | 5.1% | 5.0% | 88169/88169 | 3508994/3508994 | 664022/664022 |

Median `head/base` per strategy: features 0.96x (0.93x to 1.10x), linear
(noise floor) 0.97x (0.85x to 1.06x), oblique 0.98x (0.90x to 1.02x), hidden
0.96x (0.91x to 1.00x). Allocation counts move by at most 2 and peaks do not
move.

#### Refine, re-run with in-place leaf ranking

The first workload run (above) was taken before `refine::rank_leaves` read each
leaf's spread and UUID in place, and its refine rows were slightly above 1.00x
with 2 more allocations and 192 more bytes of peak from the two per-leaf
arrays. Refine was re-run after that change as three interleaved pairs (head,
base, head, base, head, base), each `ranking_workload_bench --repeats 15
--section refine`. The base binary is the same `ranking_workload_bench.rs`
built in a `git worktree` of a4afe53 with
`CARGO_TARGET_DIR=<checkout>/target/base-190 cargo build --release --example
ranking_workload_bench`. Base and head ms are the median of the three run
medians per side. The head also carries #193 and #195 (residual and baseline
changes), which sit outside the ranking.

| leaf cap | base run medians ms | head run medians ms | base ms | head ms | head/base | base min ms | head min ms | allocs b/h | bytes b/h | peak b/h |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 6.30, 6.79, 7.28 | 4.97, 6.99, 5.35 | 6.79 | 5.35 | 0.79x | 4.86-4.89 | 4.46-4.53 | 90822/90822 | 2639862/2639862 | 345158/345158 |
| 4 | 12.75, 14.96, 14.84 | 10.08, 12.80, 12.81 | 14.84 | 12.80 | 0.86x | 9.39-10.40 | 9.85-10.02 | 273220/273220 | 8905502/8905502 | 446846/446846 |
| all | 23.40, 24.95, 24.17 | 24.19, 24.70, 26.40 | 24.17 | 24.70 | 1.02x | 19.72-20.02 | 19.51-21.62 | 516430/516430 | 17257531/17257531 | 582150/582150 |

Allocations, bytes and peak now equal base exactly (the version in PR #192
added 2 allocations and 192 bytes of peak for the two arrays). Timings show no
slowdown: 0.79x to 1.02x, with 8% to 23% spread per run. Refine parity is
established within the host's noise and the change is retained.

#### Full search, stage by stage

One row times the whole search for one output on a fixed-seed corpus (10000
records, 32 bins, seed 61, 25% error-ranked feature fraction, the default
`search_controls()`), in eight stages in this order:

1. `build_search_set` (`FeatureSelection::ErrorRanked`).
2. `append_hidden_columns` (max 8, on `small_mlp`, with its own set and
   bin-cache clone built before the timer).
3. Stumps: `HistogramSet::from_source` plus `search_stumps`.
4. `grow_tree`: one unconstrained tree plus one fixed-root tree per
   `tree::root_features(&stumps, cfg.tree_roots)` root, with
   `TreeSearchControls { stump: controls, max_depth: cfg.max_depth, growth:
   cfg.growth }` from the default config, as `run.rs` does when `max_depth > 1`.
   It reuses the bins per feature and thresholds from stage 3.
5. `raw_sample` of the selected features, now inside its own timer.
6. `condition_pool` of 24 from the stumps, then `search_linear_stumps` with
   keep 24.
7. `search_oblique` (count 4, random combos 16, on the `raw_sample` from
   stage 5).
8. `search_refinements` (4 leaves, on an identity creature carrying an
   eight-leaf tree, with its own set).

Hidden and refine need different creatures, so each runs on its own fixture
inside the same search. Six runs were interleaved in the order base, head,
head, base, base, head, each `--repeats 9 --section full`. Each cell is the
median of the three run medians per side. Base was rebuilt from a `git
worktree` of a4afe53 with the same bench file. Reproduce with `--section full`.

| features | kept | stage | base ms | head ms | head/base |
|---|---|---|---|---|---|
| 16 | 4 | build_search_set | 1.36 | 1.47 | 1.08x |
| 16 | 4 | append_hidden_columns | 2.65 | 2.70 | 1.02x |
| 16 | 4 | stumps | 0.09 | 0.09 | 1.00x |
| 16 | 4 | grow_tree (1 + tree_roots roots) | 2.35 | 2.39 | 1.02x |
| 16 | 4 | raw_sample | 0.42 | 0.42 | 1.00x |
| 16 | 4 | condition_pool + search_linear_stumps | 1.04 | 1.09 | 1.05x |
| 16 | 4 | search_oblique | 10.52 | 10.27 | 0.98x |
| 16 | 4 | search_refinements | 3.99 | 4.45 | 1.12x |
| 16 | 4 | **total (median of run medians)** | 23.80 | 24.45 | 1.03x |
| 64 | 16 | build_search_set | 5.43 | 7.81 | 1.44x |
| 64 | 16 | append_hidden_columns | 5.28 | 6.92 | 1.31x |
| 64 | 16 | stumps | 0.31 | 0.33 | 1.06x |
| 64 | 16 | grow_tree (1 + tree_roots roots) | 9.33 | 10.82 | 1.16x |
| 64 | 16 | raw_sample | 1.50 | 1.78 | 1.19x |
| 64 | 16 | condition_pool + search_linear_stumps | 4.17 | 4.25 | 1.02x |
| 64 | 16 | search_oblique | 12.40 | 11.60 | 0.94x |
| 64 | 16 | search_refinements | 7.57 | 7.60 | 1.00x |
| 64 | 16 | **total (median of run medians)** | 51.78 | 55.36 | 1.07x |
| 256 | 64 | build_search_set | 30.37 | 31.89 | 1.05x |
| 256 | 64 | append_hidden_columns | 20.13 | 22.43 | 1.11x |
| 256 | 64 | stumps | 1.28 | 1.32 | 1.03x |
| 256 | 64 | grow_tree (1 + tree_roots roots) | 33.36 | 36.39 | 1.09x |
| 256 | 64 | raw_sample | 7.56 | 8.27 | 1.09x |
| 256 | 64 | condition_pool + search_linear_stumps | 16.18 | 16.45 | 1.02x |
| 256 | 64 | search_oblique | 35.95 | 32.38 | 0.90x |
| 256 | 64 | search_refinements | 25.13 | 24.38 | 0.97x |
| 256 | 64 | **total (median of run medians)** | 169.70 | 175.79 | 1.04x |

Run totals per side, in ms: 16 features base 23.80, 26.70, 22.46 and head
27.48, 24.45, 23.36; 64 features base 51.78, 53.46, 48.02 and head 52.25,
58.40, 55.36; 256 features base 169.70, 166.04, 196.97 and head 168.23,
175.79, 190.40.

Full-search head/base is 1.03x, 1.07x and 1.04x at 16, 64 and 256 features,
and the per-run totals of the two sides overlap at 16 and 256 features. The
excess is not where the ranking changed: stages that run no changed code at a
measurable scale drift the same way (`raw_sample` 1.19x and 1.09x, unchanged
code; `grow_tree` 1.16x and 1.09x; `build_search_set` 1.44x at 64 features,
where error-ranked selection of 64 features costs about a microsecond against
5 ms), while the stages holding the larger cut pools read 0.90x to 0.97x
(oblique) and 0.97x to 1.12x (refine). The previous batch of the same section
without the tree stage read 1.16x, 0.92x and 0.99x, so the direction flips
between batches: this is host noise of about ±15%, and no full-search gain or
regression is resolvable on this host. A quiet-machine re-run is the owner
step to confirm.

Reading: partial selection helps where a large pool is cut down hard, and
each path was kept or dropped on its own numbers.

- Error-ranked features: retained. 1.11x to 20.60x, never slower; 2.1x to 20.6x
  for pools of 64 or more (median 4.05x). The old call allocated one `Vec`
  of 8 x keep bytes for the result (1 allocation, up to 2048 bytes at 256
  features) and, at 1024 features, a second 16384-byte stable-sort buffer, so
  2 allocations and 16392 to 24576 bytes in total with a peak of 16384 bytes.
  The new call shows 0 allocations, 0 bytes and 0 peak in every error-ranked
  row, because it selects within the input vector it is handed.
- Hidden columns and refine leaves: retained. Wins grow with pool size, for
  example hidden 1.34x to 3.62x and refine 4.23x to 21.79x at n of 64 or more
  with small caps. The slower rows are tiny pools costing a few tens of
  nanoseconds, or caps near the full pool, where sorting the kept prefix
  dominates (0.84x at hidden n = 64, keep 63).
- Oblique candidates: retained. Stage 1 pools are 4 x count + 2 x (features - 1)
  with keep = count, so about 30 or more once count is 4 and the sample has 8
  or more features (4 x 4 + 2 x 7 = 30); 1.18x to 2.24x at n of 64 or more
  with small k. It is slower only at n of 8 or fewer (0.59x to
  0.86x, 0.06 to 0.12 microseconds per call, where the stable variant's
  enumerate Vec costs more than the old in-place insertion sort). The `n = 4,
  keep = 8` row takes the same path as `keep = n`, so its 0.59x with 26% spread
  is noise. Stage 2 never binds. The enumerate Vec raises peak by 32768 bytes
  (about 8%) at n = 4096.
- Linear stumps: not retained (see below).
- Enclosing workloads: no gain visible, and no consistent slowdown. The
  ranking is a negligible share (a few microseconds against milliseconds of
  histogram, residual and search work). In the interleaved runs, features
  (median 0.96x), hidden (0.96x) and oblique (0.98x) sit within the 0.85x to
  1.06x spread that identical linear code shows, with no direction. Refine was
  re-measured after ranking leaves in place (see "Refine, re-run with in-place
  leaf ranking") and now matches base in allocations, bytes and peak, with no
  measured slowdown. The full-search totals (1.03x to 1.07x) sit inside the host noise and
  show no resolvable direction. The earlier non-interleaved run that showed
  features 1.07x slower and hidden 1.09x slower did not reproduce here (features
  0.93x to 1.10x, hidden 0.91x to 1.00x). Operation-level gains are realised
  only for large pools (thousands of candidates), which these workloads do not
  reach.

Several of the sub-microsecond rows have 5% to 25% spread, so read them as "no
gain" rather than as exact slowdowns.

### Linear stumps: not retained

The experiment partitioned the linear stump cap the same way. It is not kept.
The only production caller (`run.rs`) always passes `keep =
cfg.linear_leaf_conditions`, which is also the pool cap, so the stumps found
never outnumber `keep` and partial selection never runs there. On tiny pools
with `keep` below `n` the experiment was 0.46x to 0.61x (0.03 to 0.05
microseconds per call), because the stable variant allocates an enumerate Vec
(2 allocations, 416 to 1152 bytes, and +32768 bytes of peak at n = 4096) before
it can partition. With no production path to gain and a measured slowdown, the
original sort-then-truncate stays and `linear.rs` is unchanged from base.

## Residual statistics selection (Issue #188)

`residuals::stats_for` used to sort every finite |residual| of an output
(descending magnitude, ties to the lower record index) and read the four
quantiles, the top-1 % SSE share and the 32 top records off the sorted
vector. It now selects each quantile rank past the retained prefix of
`max(32, m / 100)` ranks, largest rank first, inside the range the previous
selection left in front of it, then cuts and sorts only that prefix
(`select::order_prefix_and_ranks_by`). The ranking vector is also sized up
front rather than regrown by a filtered `collect`. The frozen pre-change
function is `forests/examples/support/residual_stats_reference.rs`;
`residual_stats_bench` exits non-zero if any live field differs from it
(floats compared as bits), and `residual_workload_bench` prints a digest of
the statistics so base and head output can be compared row by row.

Commands (from `forests/`; `ensure_residual_cache`'s "reusing residual cache"
lines go to stderr):

```text
cargo run --release --example residual_stats_bench -- --repeats 5
cargo run --release --example residual_workload_bench -- --repeats 3 2>/dev/null
```

The base for the workload table is the identical `residual_workload_bench.rs`
built on `origin/Develop` (d1f123b) in a separate `git worktree` with its own
`CARGO_TARGET_DIR`; the file uses only public APIs that exist on both sides.
The two binaries ran the whole sweep in ABBA order (base, head, head, base),
and the table gives the mean of each arm's two medians. Every row's statistics
digest is identical in all four runs. The operation benchmark compares the live
function with the frozen reference inside one build, interleaving the two arms
ABBA per sample.

Environment: x86_64, Intel Xeon Processor @ 2.30GHz, 4 vCPUs (`nproc`), 15.7
GiB RAM (`MemTotal` 16473124 kB), `rustc 1.99.0 (b940084d7 2026-09-28)`,
release profile. This is a shared cloud VM, so timings are indicative only and
nothing gates on them. Allocation counts come from a counting global allocator
and are exact; "peak" is the most bytes live above the call's starting point.

### Operation: `stats_for`, one output (median of 5, ms)

| records | shape | old ms (min-max, rsd) | new ms (min-max, rsd) | speed-up | old allocs / MiB / peak MiB | new allocs / MiB / peak MiB |
|---|---|---|---|---|---|---|
| 1000 | distinct | 0.027 (0.025-0.030, 6.7%) | 0.012 (0.011-0.015, 10.9%) | 2.26x | 13 / 0.0 / 0.0 | 4 / 0.0 / 0.0 |
| 1000 | tied | 0.023 (0.022-0.023, 1.5%) | 0.011 (0.010-0.013, 8.1%) | 2.10x | 13 / 0.0 / 0.0 | 4 / 0.0 / 0.0 |
| 1000 | skewed | 0.024 (0.022-0.050, 36.5%) | 0.010 (0.010-0.011, 4.8%) | 2.38x | 13 / 0.0 / 0.0 | 4 / 0.0 / 0.0 |
| 100000 | distinct | 4.962 (4.605-5.154, 3.9%) | 1.177 (0.901-1.327, 12.1%) | 4.22x | 20 / 4.3 / 4.3 | 4 / 2.3 / 2.3 |
| 100000 | tied | 3.530 (3.353-3.715, 3.7%) | 1.109 (0.724-1.158, 16.8%) | 3.18x | 20 / 4.3 / 4.3 | 4 / 2.3 / 2.3 |
| 100000 | skewed | 4.109 (3.645-4.301, 7.1%) | 1.179 (0.891-1.242, 13.4%) | 3.48x | 20 / 4.3 / 4.3 | 4 / 2.3 / 2.3 |
| 1000000 | distinct | 62.922 (61.565-67.765, 3.7%) | 13.502 (11.926-14.672, 6.5%) | 4.66x | 23 / 31.3 / 31.3 | 4 / 22.9 / 22.9 |
| 1000000 | tied | 49.914 (47.806-50.190, 1.8%) | 14.473 (12.893-15.468, 7.1%) | 3.45x | 23 / 31.3 / 31.3 | 4 / 22.9 / 22.9 |
| 1000000 | skewed | 54.680 (52.114-54.818, 1.9%) | 14.157 (12.945-15.105, 5.7%) | 3.86x | 23 / 31.3 / 31.3 | 4 / 22.9 / 22.9 |
| 10000000 | distinct | 957.354 (906.130-1099.829, 7.2%) | 266.708 (258.598-285.687, 4.1%) | 3.59x | 27 / 408.6 / 408.6 | 4 / 228.9 / 228.9 |
| 10000000 | tied | 869.838 (817.537-875.170, 2.5%) | 294.059 (278.224-366.356, 10.2%) | 2.96x | 27 / 408.6 / 408.6 | 4 / 228.9 / 228.9 |
| 10000000 | skewed | 832.687 (759.062-906.162, 6.6%) | 274.518 (250.050-286.812, 5.1%) | 3.03x | 27 / 408.6 / 408.6 | 4 / 228.9 / 228.9 |

### Enclosing workload: the residual sidecar (4 workers, 4096-record chunks)

`cold` is `ensure_residual_cache` into an empty cache directory (activate
every record, compute the statistics, write the sidecar); `compute` is
`compute_residuals` alone; `warm` is `ensure_residual_cache` with a compatible
sidecar present (read and check; no statistics are computed).

| records | shape | cold base / head ms | cold old/new | compute base / head ms | compute old/new | warm base / head ms | cold peak MiB base / head |
|---|---|---|---|---|---|---|---|
| 1000 | distinct | 0.36 / 0.47 | 0.76x | 0.28 / 0.41 | 0.67x | 0.02 / 0.03 | 0.1 / 0.1 |
| 1000 | tied | 0.36 / 0.37 | 0.97x | 0.30 / 0.35 | 0.84x | 0.03 / 0.02 | 0.1 / 0.1 |
| 1000 | skewed | 0.35 / 0.39 | 0.92x | 0.40 / 0.33 | 1.18x | 0.02 / 0.03 | 0.1 / 0.1 |
| 100000 | distinct | 33.91 / 28.85 | 1.18x | 33.45 / 27.91 | 1.20x | 0.24 / 0.30 | 5.1 / 3.1 |
| 100000 | tied | 33.62 / 30.00 | 1.12x | 33.32 / 27.44 | 1.21x | 0.32 / 0.30 | 5.1 / 3.1 |
| 100000 | skewed | 34.97 / 31.20 | 1.12x | 33.88 / 30.28 | 1.12x | 0.29 / 0.34 | 5.1 / 3.1 |
| 1000000 | distinct | 372.42 / 303.06 | 1.23x | 356.38 / 296.85 | 1.20x | 6.83 / 7.54 | 38.9 / 30.5 |
| 1000000 | tied | 300.11 / 274.01 | 1.10x | 290.73 / 260.44 | 1.12x | 6.08 / 7.11 | 38.9 / 30.5 |
| 1000000 | skewed | 339.12 / 275.46 | 1.23x | 350.72 / 261.87 | 1.34x | 5.25 / 6.40 | 38.9 / 30.5 |
| 10000000 | distinct | 3826.40 / 3131.03 | 1.22x | 3890.30 / 3057.49 | 1.27x | 82.98 / 85.66 | 484.9 / 305.2 |
| 10000000 | tied | 3862.93 / 3038.39 | 1.27x | 3647.19 / 2903.04 | 1.26x | 78.57 / 82.73 | 484.9 / 305.2 |
| 10000000 | skewed | 3731.25 / 2870.72 | 1.30x | 3594.14 / 2632.58 | 1.37x | 90.89 / 81.16 | 484.9 / 305.2 |

Reading:

- Operation: 2.1x to 2.4x faster at 1K records, 3.2x to 4.7x at 100K and 1M,
  3.0x to 3.6x at 10M. Allocations drop from 13 to 27 per call to 4, and the
  peak at 10M records from 408.6 MiB to 228.9 MiB (the sort's scratch buffer
  and the regrowth of the ranking vector are gone). Tied and skewed columns
  gain less than distinct ones, because the old sort was already faster on
  them (47 to 55 ms against 63 ms at 1M records).
- Cold builds: 1.10x to 1.30x faster from 100K records up, and the cold peak
  falls from 484.9 to 305.2 MiB at 10M records. Record activation dominates the
  rest. At 1K records the whole build is about 0.35 ms, mostly thread spawns,
  and the rows scatter both ways (0.76x to 1.18x, 5% to 25% spread) while the
  statistics themselves take 0.01 ms against 0.02 ms; read them as noise.
- Warm hits do not compute statistics and are unchanged within noise.
