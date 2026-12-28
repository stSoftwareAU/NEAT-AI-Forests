# Patch format and `IF` graft

The format is defined once, in NEAT-AI-Rebase's `neat_ai_rebase::patch`, which
Forests re-exports as `neat_ai_forests::patch`. A patch Forests writes is the
patch Rebase reads, byte for byte, with the same id (Issue #184).

## Patch JSON (version 1)

```json
{
  "version": 1,
  "output": 0,
  "root": {
    "kind": "split",
    "condition": { "terms": [{ "feature": 317, "weight": 1.0 }], "threshold": 0.283 },
    "left":  { "kind": "leaf", "correction": 0.0 },
    "right": { "kind": "leaf", "correction": 0.013 }
  },
  "provenance": {
    "strategy": "histogram-stump",
    "backend": "cpu",
    "predictedGain": 12.7,
    "affectedRecords": 4021,
    "searchRecords": 200000,
    "incumbentChecksum": "…sha256…",
    "seed": 42,
    "notes": ["kind=RightOnly bin=201", "row-sampling=stride/12"]
  }
}
```

- A `Condition` with one unit-weight term is axis-aligned; 2–3 weighted terms
  form an oblique split (Issue #14).
- The patch **id** is the first 16 hex chars of SHA-256 over `(output, root)`;
  provenance does not affect identity, so the same discovery found by two
  strategies de-duplicates.
- Every candidate's patch is stored in the journal, so a creature that is
  ordinary NEAT-AI JSON can still be traced back to what produced it.

## Refinements (version 2, Issue #140)

A refinement is a v1 patch plus `parent`, and carries `"version": 2` so a
reader that does not know the field refuses it rather than grafting it at the
anchor:

```json
{
  "version": 2,
  "output": 0,
  "parent": { "uuid": "forest-3f2a…-if1", "role": "positive" },
  "root": { "kind": "split", "condition": { … }, "left": { … }, "right": { … } },
  "provenance": { "strategy": "refine-stump", … }
}
```

`parent` names an `IF` neuron already on the creature and the branch sum the
patch's root feeds. The graft finds it by reading the output's trees back from
structure (`refine::ForestView`) and attaches the root's single outward edge
to that role with weight `1 / gain`, where `gain` is `d(output) / d(parent)`.
Nothing else is touched: the leaf's own constant edge stays, so the
refinement's corrections add to it on exactly the records that reach the leaf.
A parent that is missing, is not a readable tree node under the output, or
hangs off a different output is refused with `GraftError::NoSuchParent`.

The id hashes `(output, root, parent)`, so the same split under two leaves is
two patches; a patch without `parent` keeps its v1 id. NEAT-AI-Rebase cannot
replay a refinement yet, so `--refine-leaves` is refused together with
`--enhancements`.

## Linear leaves (version 2, Issue #138)

A leaf may carry slopes on inputs:

```json
{ "kind": "leaf", "correction": -0.02, "slopes": [{ "feature": 7, "weight": 0.4 }] }
```

Its value is `Σ weight · x[feature] + correction`, summed inputs-first in
ascending feature order, as the `IF` kernel sums the branch's synapses. The
graft adds one `input-k → IF` synapse per slope to that branch's role, beside
the constant edge that carries `correction`. A leaf without slopes serialises
exactly as v1; a patch with any slope is version 2.

## Hidden-source terms (version 2, Issue #139)

A condition term may read a neuron already on the creature instead of an
input:

```json
{ "neuron": "hidden-17", "feature": 0, "weight": 1.0 }
```

`feature` is unused (and `0`) when `neuron` is set; an input term serialises
exactly as before, without `neuron`. A patch with any such term is version 2.
The graft emits the condition synapse from that neuron and refuses one that
is not a hidden neuron of the creature (`NoSuchSource`) or is fed by the
correction's own target (`DownstreamSource`). The abstract evaluator needs the
neuron's activation for the record (`Patch::evaluate_with`); without it the
term reads `NaN` and the record goes left.

## Evaluation semantics

The abstract evaluator mirrors the NEAT-AI-core `IF` kernel exactly:

```text
sum = 0 (f32)
for term in terms:      sum += x[term.feature] * term.weight
sum += 1.0 * (-threshold)
right branch  ⇔  sum > 0.0
```

`NaN` never satisfies `> 0`, so it always takes the left branch — in the
evaluator and in the creature. Thresholds are bin edges (values that occur in
the data) carried as `f32`, so `x − t` is computed exactly enough that the
strict comparison agrees between the evaluator and the compiled network.

## Graft layout

NEAT-AI's TypeScript loader keys synapses by `(from, to)` and silently
collapses duplicates; `rust_scorer` does not. A graft must therefore never
repeat a pair, or the two judges disagree (this bit the first production run:
three synapses from one constant into each `IF` made `rust_scorer` report
gains the fleet's TypeScript re-score could not see). Layout per patch `P`;
new hidden neurons are inserted before the first output neuron so listed order
stays topological, and new constants ahead of the first hidden neuron:

```text
shared:     one_c / one_p / one_n    bias-1 constants, one per synapse role, reused from the
                             creature where it has them, else created once (`forest-one-a/b/c`);
                             a threshold or leaf is the synapse WEIGHT from one of them (#43).
                             This is the default; `--graft-constants per-patch` names them
                             `forest-P-one-c/-one-p/-one-n` instead, three per patch (#56)
per split:  forest-P-ifN     hidden IF, bias 0
                condition:   input-f (weight w_f, one per term)  and  one_c (weight = −threshold)
                             → Σ w·x − threshold > 0 ⇔ right
                positive:    right child ifN (weight 1)  |  one_p (weight = right leaf)
                negative:    left  child ifN (weight 1)  |  one_n (weight = left leaf)
                             → a ±0.0 threshold, leaf-correction or slope edge is not
                               emitted when its role keeps another edge, and a constant
                               none of the emitted edges reads is not emitted either;
                               an all-zero role keeps its last edge (Issue #160)
root ifN ──(weight 1, untyped)──▶ output-j                       point-wise output squash
root ifN ──(positive)──▶ output-j  and  root ifN ──(negative)──▶ output-j     IF output
```

That is NEAT-AI-core's own canonical shape (`neat_core::decision_tree`,
NEAT-AI-core #555): every node is described as a `neat_core::IfNodeSpec` and
every shape is built by NEAT-AI-core (#42, #48). The post-order batch goes to
`neat_core::graft_if_nodes` in one all-or-nothing graft — a child carries no
outward edge of its own, the parent that reads it supplies one — and where the
target is itself an `IF` aggregate the root's outward edges carry the `positive`
and `negative` roles — two synapses between the same ordered pair, which
NEAT-AI-core permits for `IF` targets because uniqueness is keyed by
`(from, to, type)` (Issue #68). An `IF` keeps a sum per role, so a correction
that must apply whichever way it branches has to land in both.

That needs every engine to key synapses the same way: NEAT-AI-core 0.10.6,
a `rust_scorer` built against it, and @stsoftware/neat-ai **6.6.40** or newer.
Older TypeScript silently keeps one of the pair on load and an older
`rust_scorer` rejects the creature outright, so `--if-correction relay` still
emits the IDENTITY relay that used to be the only way to be a second distinct
source.

The duplicate-pair rule — NEAT-AI-core's `validate_no_duplicate_synapses`
(#556), wrapped as `check_no_duplicate_synapses` — is part of the validation
gate every grafted creature clears (Issue #50), and a condition naming the same
feature twice is refused. The three bias-1 constants are what keep the
three synapse roles of one `IF` node reading three different neurons; a
creature that already carries the names `forest-one-a/b/c` on neurons the graft
must not repurpose gets fresh names (`forest-one-a2`, …) rather than a refused
graft.

Who owns those three is `--graft-constants`. The default, `shared`, reuses the
creature's own bias-1 constants and names anything it has to create without the
patch id, so every graft on the creature ends up behind the same three neurons
(#43). Under `per-patch` each patch creates its own three, named for it, so the
patch's `IF` nodes depend only on constants that patch introduced: an external
pruner that deletes one damages that patch instead of every graft on the
creature (#56). The two are numerically identical — every constant holds `1.0`
and the weights are the same either way — and the collision hardening is the
same (`forest-P-one-c2`, …). Measured on a six-patch depth-2 graft, deleting the
worst single constant breaks 12 `IF` nodes across all six patches under
`shared` and 2 nodes in one patch under `per-patch`; the cost is three extra
constant neurons per patch and no extra synapses.

### Grafting behind a clamped output (#58)

A `MINIMUM` or `MAXIMUM` output is not additive in a new synapse — the extra
synapse competes with the value instead of adding to it. But such a neuron is
one weighted source (plus bias), so it *is* linear in the source it selects:
add `c` there and the clamp moves by `w · c` on every record that selects it.
The graft therefore walks past the clamp onto that source, multiplying a running
gain by the synapse weight, and repeats until it reaches a neuron a correction
can be added to (an `IF`, an `IDENTITY`, or a `HARD_TANH`, which is itself a
clamp on its own sum and keeps its squash). The root's outward edge then
carries `1 / gain`, so the patch's leaves stay in the output space the residuals
were measured in.

Nothing pre-existing is rewritten: the clamps stay where evolution put them, and
on a record where a clamp binds the correction is capped rather than applied —
the scorer sees that and judges the candidate on it. The walk descends only
where the choice of source is unambiguous (exactly one source that is neither an
input nor a constant), refuses any aggregate other than `MINIMUM`, `MAXIMUM` or
`IF` (none in core today; `MEAN` was retired in core #977 and is no longer a
squash core knows), refuses any other point-wise neuron found *behind* a clamp
(residuals were never measured in its pre-squash space), and stops after eight
aggregates.
Each refusal is a `GraftError::NoGraftAnchor` or `UnsupportedOutputSquash`
naming what it found; a squash core does not know, such as `MEAN`, is a
`GraftError::Compile` naming it.

This is what the production champion needs: the fleet wrapped the `IF` body that
every earlier graft attached to in two `MINIMUM` clamps, which refused every
candidate. Measured on the production corpus, 97.8 % of records still reach the
body, so a correction grafted there reaches the output on 97.8 % of records and
is capped on the rest. `neat_ai_forests run` reports the anchor and gain each
iteration when they are not the output itself.

Because `IF` applies no squash and `condition_sum > 0 ? positive_sum + bias :
negative_sum + bias`, the root's activation is exactly the patch's correction,
and it enters the output neuron's pre-squash sum with weight 1. A leaf of
`0.0` therefore leaves that region's behaviour unchanged (up to one ulp of
SIMD summation order inside NEAT-AI-core, which the scorer sees identically).

Every graft must (a) compile through `neat_core::compile_creature`,
(b) pass `neat_core::topology_ops::validate_structural_integrity` (≥ 3 inward
synapses per `IF`, one each of condition / positive / negative, constants with
no inward links), (c) contain no repeated `(from, to)` pair, and (d) satisfy
`neat_core::creature_validate` — the shared definition of a valid creature
(#39, see [architecture.md](architecture.md#creature-validation)). Anything
else fails closed before the scorer is involved. Parity between `rust_scorer`
and the TypeScript `Creature.scoreDir` is held to `1e-6` on stump / depth-2 /
oblique and later fixtures by `forests/tests/stored_scores.rs`, against scores
stored from one TypeScript release (#210).

Pre-existing neurons and synapses are never edited or removed, and their
relative order is preserved. Their *position* in the list can move: the result
is emitted in NEAT-AI's canonical order (#39), so new constants are listed
ahead of the first hidden neuron and the whole synapse list is sorted ascending
by `(from index, to index)` — the two ordering rules `creature_validate`
enforces.

## Cost of a graft under the scorer

NEAT-AI-scorer charges `growthCost × (hidden + synapses/10 + …)` and an extra
`3 × growthCost / 100` per `IF` neuron (≈ `3e-9`). A stump adds 1 neuron and
5 synapses (2 neurons / 7 synapses into an `IF` output; plus three bias-1
constants — once per creature under `shared`, once per patch under
`per-patch`), so its complexity penalty is ≈ `5e-7`; an accepted patch must
beat that *and* `--min-improvement` on the authoritative score. Issue #160
shaves the redundant part: a `±0.0` threshold edge, a zero leaf-correction
edge and a zero slope edge are not emitted when their role keeps another
edge, and an unused constant is not emitted at all — a zero-threshold stump
costs 4 synapses and two constants — so the scored candidate carries no
structure the search never meant to pay for.

## XGBoost mapping

XGBoost routes `x < split_condition` to `yes`. With
`threshold = prev_f32(split_condition)` the creature routes
`x > threshold ⇔ x >= split_condition` to the right, so `yes → left` and
`no → right` exactly. Nodes whose `missing` child is not the `yes` child are
rejected unless `--allow-missing-divergence` is given.
