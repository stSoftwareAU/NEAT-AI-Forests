# Architecture

Forests is one Rust crate (`forests/`, package `neat_ai_forests`) organised as
a pipeline. The search side may be approximate; the acceptance side is a single
function that only trusts the full-corpus NEAT-AI-scorer.

```mermaid
flowchart LR
    subgraph immutable["immutable inputs"]
        C[creature.json]
        T[training/*.bin]
    end
    C --> I[incumbent<br/>checksum + workspace copy]
    T --> K[bins<br/>quantile-bin cache]
    I --> R[residuals<br/>output + correction space]
    T --> R
    I --> B[baseline<br/>scorer full + parity gate]
    R --> S[strategies<br/>search set: rows / features / weights]
    K --> S
    S --> H[histogram<br/>per-feature sufficient statistics]
    H --> ST[stumps]
    H --> TR[tree depth 2-3]
    S --> OB[oblique raw-sample search]
    ST --> CA[candidates<br/>variants + random controls]
    TR --> CA
    OB --> CA
    CA --> G[graft<br/>patch → IF on a clone]
    G --> P[promote<br/>legacy screen/full or exact rank/verify]
    B --> P
    P -->|accepted| W[best.json + winners/]
    P -->|accepted, --enhancements| E[enhancements<br/>patch → v1 bundle for Rebase]
    P --> J[journal → report]
    W -->|new incumbent| R

    classDef immutable fill:#dbeafe,stroke:#1d4ed8,color:#0b2545
    classDef search fill:#fef3c7,stroke:#b45309,color:#451a03
    classDef judge fill:#dcfce7,stroke:#15803d,color:#052e16
    class C,T,I immutable
    class K,R,S,H,ST,TR,OB,CA,G search
    class B,P,W,E judge
```

## Modules

| Module | Responsibility | Trusts |
|---|---|---|
| `incumbent` | load, validate (compile + round-trip + trailing outputs), SHA-256, byte-exact workspace copy | NEAT-AI-core |
| `corpus` | corpus identity (FNV mix over widths/file names/sizes/head+tail bytes, Lamarck-compatible) and bounded-memory chunk streaming | — |
| `bins` | quantile-bin cache: feature-block streaming passes, stride sampling, tie collapse, binary file with JSON header | — |
| `residuals` | per-record residual in output space and in pre-squash **correction space** via `neat_core::unsquash`; stats, tails, largest-residual records; sidecar keyed by checksum × corpus | NEAT-AI-core kernels |
| `baseline` | full-corpus scorer call on the incumbent alone; local-MSE parity gate (abort / skip) | **scorer** |
| `strategies` | search-set construction: stride / uniform / stratified / residual-weighted rows, all / random / error-ranked features, raw-value re-read for oblique | — |
| `histogram` | CPU reference: `count / Σr / Σr²` per bin, prefix scans, left-only / right-only / two-leaf gains, deterministic top-K, brute-force oracle | — |
| `tree` | level-wise / best-first growth on path-masked histograms, depth ≤ 3 | — |
| `oblique` | 2–3 feature linear conditions on a raw sample; projection sort + coordinate jitter | — |
| `patch` | re-exports NEAT-AI-Rebase's patch format: the portable `Leaf` / `Split(Condition{terms, threshold})` tree, `f32` evaluator mirroring the `IF` kernel, provenance, content id (#184) | NEAT-AI-Rebase |
| `graft` | the constant allocation and the anchor walk come from `neat_ai_rebase::forest`; patch → canonical `neat_core::IfNodeSpec` per node, the whole batch built by `neat_core::graft_if_nodes` (plus `graft_relay_node` for an `IF` output) onto a clone in canonical order; NEAT-AI-core compile, structural validation and `creature_validate` | NEAT-AI-core, NEAT-AI-Rebase |
| `candidates` | analytical optimum, one-sided variants, magnitude scales, threshold jitter, random stumps; dedup + cap + graft | — |
| `shrinkage` | the run's leaf-shrinkage settings (drawn or set), its journal record and outcome counts, the patch note and `forests-leaf-shrinkage` tag (#202); the estimator itself is `histogram::leaf_estimate` | — |
| `quantise` | the run's quantisation factor (drawn or set), the zero-anchored grid, hyperplane quantisation, the stamp-and-check gate before grafting, `forests-quantise-factor` tags (#177) | NEAT-AI-Rebase |
| `promote` | legacy screen → full scoring, or exact cohort ranking → ordinary winner/parent full verification; strict threshold and same-call baseline drift veto; diagnostic screen comparisons | **scorer** |
| `run` | the loop, outputs, journal, promotion of winners, residual recomputation | — |
| `enhancements` | `--enhancements` only: each accepted patch filed as a v1 Rebase enhancement, stamped with the opening creature's checksum, score, corpus and widths; the bundle written beside `best.json` | NEAT-AI-Rebase |
| `journal`, `report` | append-only JSONL; economics aggregation | — |
| `xgboost`, `tools` | matrix export, dump → patch conversion with exact `>=` mapping, control run through `promote` | **scorer** |

## Exact ranking and acceptance

With `--ranking-mode exact`, capability is probed once per run. An older scorer
uses the legacy path. A supporting scorer ranks the incumbent and the whole
valid generated cohort together on the canonical corpus. Its hosted/fallback
note is recorded; a documented directory fallback still produces exact ranks.
The top candidate whose ranking delta exceeds the improvement threshold reaches
ordinary full verification. Only that ordinary result can update `best.json`,
file a learning or supply positive combination carry-forward material.

```mermaid
flowchart LR
    V[Valid generated candidates and parent] --> R[Full-corpus cohort ranking]
    V --> D[Optional diagnostic sample]
    D --> J[Hypothetical ranks and seeded bypass journal]
    R --> E[Highest-ranked eligible candidate]
    E --> F[Ordinary full-corpus candidate and parent call]
    F --> G{Threshold and baseline agreement}
    G -->|pass| B[Update best and file verified verdict]
    G -->|fail| N[No acceptance]
```

## Creature validation

Forests changes creature structure, so it gates its own output on
`neat_core::creature_validate` — the shared definition of a valid creature
(Issue #39). The motivating bug was a grafted creature that was returned
without anyone noticing it was structurally invalid; the defect only surfaced
downstream, far from the graft that caused it.

**Where.** `graft::gate_candidate(before, after)` is the one gate every new
creature passes through. `graft::graft_patch` calls it for structural grafts
(`graft_patches`, `candidates::generate_candidates` and
`candidates::generate_combos` all go through it), and the weight-only
candidates from the leaf refit (`refit::apply`) and the readout share it. The
call sits after the structure is final and before the candidate is returned,
so a violation is attributed to the candidate that caused it.

**Frozen marks (Issue #176).** The gate first runs
`neat_core::check_frozen_topology(before, after)`, so core owns the rule and
Forests never restates it. It runs ahead of validation so the refusal names
the frozen mark rather than a downstream symptom, and it rejects only that
candidate. Grafts walk MINIMUM/MAXIMUM clamps and leave them unchanged; a
frozen anchor is refused, but a non-frozen IF output still takes the graft
when its existing synapses are frozen. A frozen shared bias-1 constant is
never reused; the graft creates its own. The leaf refit leaves a leaf whose
value synapse is frozen out of the solve, so that weight is unchanged and the
other leaves still refit. The readout does the same (Issue #182): its chain,
pairs, one-sided, clamp and taken fits hold a frozen synapse's weight bit for
bit and fit the rest, and the dead-branch flatten drops only an `IF` whose
flatten would break a frozen mark and offers the rest. Changing a frozen weight is an explicit act:
`frozen::frozen_weight_candidates(incumbent, &SynapseKey, values)` returns one
gated candidate per value through `neat_core::refit_frozen_synapse`, and a
refused value fails in its own slot (`GraftError::FrozenRefit`). The caller
supplies the values and scores each candidate; no CLI or run path calls it yet.

**Not on load.** An incumbent is *not* validated when it is read. An
externally-supplied creature is not this repo's bug to report, and validating
on ingest would add cost on every read. `incumbent` keeps its existing
compile + round-trip + trailing-output checks.

**Options.** `ValidateOptions { neurons: None, connections: None,
feedback_loop: None, forward_only: creature.forward_only }`. The counts are
left unpinned because the graft *changes* both by construction, so pinning them
would only restate what it just built. `forward_only` follows the creature's
own `forwardOnly` declaration: Forests only ever appends feed-forward structure
(`input → threshold → IF → output`), so for the feed-forward creatures it
actually optimises this is the strongest gate available — it adds the
self-connection, acyclicity and structural-integrity rules on top of the
unconditional ones — while a creature that declares itself recurrent is not
failed for recursion the graft did not introduce.

**Failure policy — reject and journal, never abort.** A validation failure
rejects that candidate; the run continues. It is not an abort, because one bad
graft says nothing about the other candidates in the cohort and killing the run
would lose the whole iteration's scorer work. The rejection is never silent:

- The gate returns `GraftError::Frozen` when a frozen mark would be broken,
  and `graft_patch` returns `GraftError::Invalid`, carrying the `ValidationFailure`
  class, `reason`, `message` and the offending `neuron_index` / `synapse_index`
  — or `GraftError::DuplicateSynapse` when the rule broken is the duplicate-pair
  one, which the gate applies first so the reason names the pair.
- `candidates` records that text against the candidate id in its discard list.
- `run` logs it and writes it to `experiments.jsonl` as a `discarded` entry
  (`{ "id", "reason" }`) beside the existing `candidatesDiscarded` count, so
  every rejection is auditable after the run.

**One gate, both rules (Issue #50).** The "no repeated `(from, to)` pair" rule
is part of `graft::assert_valid` itself, not a separate call a caller has to
remember alongside validation, so every path that validates a grafted creature
enforces it. The gate runs ahead of compilation, so a broken candidate is
attributed to the rule it broke rather than to whatever the compiler says about
it afterwards.

```mermaid
flowchart LR
    P[patch] --> A[assemble on a clone<br/>constants, IF neurons, synapses]
    A --> O[canonical order<br/>constant → hidden → output<br/>synapses by from,to]
    O --> FZ[frozen check<br/>check_frozen_topology]
    FZ -->|refused| JF[GraftError::Frozen<br/>→ discarded + journal reason]
    FZ -->|Ok| V[validation gate<br/>no duplicate pairs<br/>+ neat_core::creature_validate]
    V -->|Ok| C[compile_creature]
    C --> S[validate_structural_integrity]
    S --> K[candidate returned]
    V -->|DuplicateSynapse / ValidationFailure| J[GraftError<br/>→ discarded + journal reason]
```

**Canonical order is part of being valid.** Two rules the shared validator
enforces are ordering rules, so the graft now emits them rather than appending
blindly: new constants are listed ahead of the first hidden neuron (rule 11 —
`NEURON_ORDER`), and the assembled synapse list is sorted ascending by
`(from index, to index)` (rule 25 — `SORT_FAILURE`). Incumbent neurons and
synapses are preserved unchanged in content and relative order; only their
position in the list can move.

## Determinism

- A run's seed is drawn (or supplied) and written to the `runHeader`; per-iteration seeds derive from it. Sampling, random stumps, bypass selection and oblique combos all use the seeded RNG.
- Histogram accumulation is order-independent in `f64`, so results are reproducible run to run whatever the thread count.
- Ranking is always on the CPU with the tie-break `gain desc, feature, bin, kind`.
- Candidate ids are content hashes of `(output, root)`; the same incumbent, caches and seed yield the same ids (tested).

## Memory

- The corpus is never loaded whole: streaming chunks of `--chunk-records` records.
- The bin cache is built in feature blocks sized by `--bin-memory-budget-mib`.
- The residual sidecar is `records × outputs × 2 × f32` (≈18 MB for 2.26 M records × 1 output).
- The in-memory search set is `--search-records × features` bytes of `u8` bins (≈490 MB at 200 k × 2461); `--search-records 0` uses every record (≈5.5 GB at production scale — prefer sampling, or reduce `--feature-fraction`).
