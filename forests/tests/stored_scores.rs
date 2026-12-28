//! `rust_scorer` against stored NEAT-AI TypeScript scores on grafted fixtures
//! (Issues #35, #210).
//!
//! NEAT-AI's TypeScript package is being retired, so its scores were taken once,
//! with the release named in `fixtures/typescript-scores.json`, and stored
//! there. This test grafts stump / depth-2 / oblique patches onto `IF`-output
//! and MLP fixtures, scores each with `rust_scorer` on a small synthetic
//! corpus, and asserts agreement with the stored figures within `1e-6`.
//!
//! Both constant-ownership policies are covered (Issue #56): a per-patch graft
//! must score exactly like the shared one it is otherwise identical to.
//!
//! It needs a `rust_scorer` binary and nothing else. CI builds one and sets
//! `NEAT_SCORER_BIN`, so there it always runs; a machine with no binary prints
//! a skip notice and passes.

mod common;

use std::collections::HashMap;
use std::path::Path;
use std::process::Command;

use neat_ai_forests::config::GraftConstants;
use neat_ai_forests::corpus::write_bin_file;
use neat_ai_forests::graft::fixtures::{if_output_creature, min_clamped_if_creature, small_mlp};
use neat_ai_forests::graft::{graft_patch, graft_patch_with, graft_patches_with};
use neat_ai_forests::hidden::fixtures::hidden_split;
use neat_ai_forests::linear::fixtures::linear_stumps;
use neat_ai_forests::patch::{Condition, Node, Patch, Provenance, Term};
use neat_ai_forests::refine::fixtures::refined_twice;
use neat_ai_forests::refit::fixtures::refitted;
use neat_core::CreatureExport;

/// How far a `rust_scorer` figure may sit from the stored TypeScript one.
const TOLERANCE: f64 = 1e-6;

/// The TypeScript results, and the release they came from.
#[derive(serde::Deserialize)]
struct Stored {
    package: String,
    version: String,
    cases: Vec<Expected>,
}

/// What TypeScript's `Creature.scoreDir` returned for one case.
#[derive(Clone, serde::Deserialize)]
struct Expected {
    name: String,
    score: f64,
    error: f64,
    /// Synapses left after TypeScript loaded the creature: all of them.
    synapses: usize,
}

/// What `rust_scorer` returned for one case.
#[derive(Clone, Copy)]
struct Scored {
    score: f64,
    error: f64,
}

fn stored() -> Stored {
    serde_json::from_str(include_str!("fixtures/typescript-scores.json"))
        .expect("read the stored TypeScript scores")
}

/// Refuse a figure outside [`TOLERANCE`] of the stored one, NaN included.
fn compare(expected: &Expected, scored: Scored) -> Result<(), String> {
    for (what, rust, typescript) in [
        ("score", scored.score, expected.score),
        ("error", scored.error, expected.error),
    ] {
        let gap = (rust - typescript).abs();
        if gap.is_nan() || gap >= TOLERANCE {
            return Err(format!(
                "{}: {what} is {rust} under rust_scorer, {typescript} under TypeScript",
                expected.name
            ));
        }
    }
    Ok(())
}

/// Four inputs so the same corpus covers the clamped fixture (Issue #58), whose
/// clamps read `input-3`.
fn corpus() -> Vec<(Vec<f32>, Vec<f32>)> {
    let mut seed = 7u64;
    let mut next = move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 40) as f32) / (1u64 << 24) as f32 * 2.0 - 1.0
    };
    (0..2000)
        .map(|_| {
            let x = vec![next(), next(), next(), next()];
            let base = if x[0] > 0.0 {
                2.0 * x[1] + 0.01
            } else {
                -x[2] + 0.01
            };
            (x.clone(), vec![base + if x[1] > 0.2 { 0.3 } else { 0.0 }])
        })
        .collect()
}

fn cases() -> Vec<(&'static str, CreatureExport)> {
    let deep = Node::Split {
        condition: Condition::axis(0, 0.1),
        left: Box::new(Node::stump(1, -0.5, -0.2, 0.0)),
        right: Box::new(Node::Split {
            condition: Condition {
                terms: vec![Term::input(1, 0.7), Term::input(2, -0.4)],
                threshold: 0.05,
            },
            left: Box::new(Node::leaf(0.3)),
            right: Box::new(Node::leaf(0.0)),
        }),
    };
    let stump = Node::stump(1, 0.2, 0.0, 0.3);
    vec![
        ("if-base", if_output_creature(4)),
        (
            "if-stump",
            graft_patch(
                &if_output_creature(4),
                &Patch::new(0, stump.clone(), Provenance::default()),
            )
            .unwrap()
            .creature,
        ),
        (
            "if-deep",
            graft_patch(
                &if_output_creature(4),
                &Patch::new(0, deep.clone(), Provenance::default()),
            )
            .unwrap()
            .creature,
        ),
        ("mlp-base", small_mlp(4)),
        (
            "mlp-deep",
            graft_patch(
                &small_mlp(4),
                &Patch::new(0, deep.clone(), Provenance::default()),
            )
            .unwrap()
            .creature,
        ),
        // Issue #56 — the same two patches with per-patch constants. The
        // creatures differ only in which bias-1 constants the `IF` nodes read,
        // so both engines must return the shared variant's score exactly.
        (
            "if-stump-per-patch",
            graft_patch_with(
                &if_output_creature(4),
                &Patch::new(0, stump.clone(), Provenance::default()),
                GraftConstants::PerPatch,
            )
            .unwrap()
            .creature,
        ),
        // Two stacked patches, where the two policies really do build
        // different creatures: three bias-1 constants against six.
        (
            "mlp-two",
            graft_patches_with(
                &small_mlp(4),
                &[
                    Patch::new(0, deep.clone(), Provenance::default()),
                    Patch::new(0, stump.clone(), Provenance::default()),
                ],
                GraftConstants::Shared,
            )
            .unwrap()
            .0,
        ),
        // Issue #68 — the default graft's typed pair, scored rather than only
        // counted: one source into the `IF` output as both roles must give the
        // same score in both engines, not merely load with every synapse.
        (
            "if-typed-pair",
            graft_patch(
                &if_output_creature(4),
                &Patch::new(0, Node::stump(2, -0.1, 0.2, 0.0), Provenance::default()),
            )
            .unwrap()
            .creature,
        ),
        // Issue #58 — a `MINIMUM`-clamped output: the graft attaches behind the
        // clamps and scales its outward edge, a shape neither engine had seen.
        ("clamp-base", min_clamped_if_creature(4)),
        (
            "clamp-stump",
            graft_patch(
                &min_clamped_if_creature(4),
                &Patch::new(0, stump.clone(), Provenance::default()),
            )
            .unwrap()
            .creature,
        ),
        (
            "clamp-deep",
            graft_patch(
                &min_clamped_if_creature(4),
                &Patch::new(0, deep.clone(), Provenance::default()),
            )
            .unwrap()
            .creature,
        ),
        // Issue #140 — a refinement and a refinement of that refinement, fed
        // into an existing node's branch sum rather than the anchor.
        ("if-refined-twice", refined_twice(&if_output_creature(4))),
        (
            "clamp-refined-twice",
            refined_twice(&min_clamped_if_creature(4)),
        ),
        // Issue #137 — every leaf of two planted trees moved through its
        // constant edge, as a refit moves it.
        ("if-refitted", refitted(&if_output_creature(4))),
        ("clamp-refitted", refitted(&min_clamped_if_creature(4))),
        // Issue #139 — conditions on an evolved hidden neuron.
        ("mlp-hidden-split", hidden_split(&small_mlp(4), "hidden-1")),
        // Issue #138 — linear leaves: an input in both branch roles with
        // opposite signs, and an input in all three roles of one `IF`.
        ("if-linear-leaves", linear_stumps(&if_output_creature(4))),
        (
            "clamp-linear-leaves",
            linear_stumps(&min_clamped_if_creature(4)),
        ),
        (
            "mlp-two-per-patch",
            graft_patches_with(
                &small_mlp(4),
                &[
                    Patch::new(0, deep, Provenance::default()),
                    Patch::new(0, stump, Provenance::default()),
                ],
                GraftConstants::PerPatch,
            )
            .unwrap()
            .0,
        ),
    ]
}

fn score(scorer: &Path, work: &Path, data: &Path, name: &str, creature: &CreatureExport) -> Scored {
    let dir = work.join(name);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("baseline.json"),
        neat_core::creature_to_json_pretty(creature).unwrap(),
    )
    .unwrap();
    let out = Command::new(scorer)
        .args(["--gpu", "off"])
        .arg(&dir)
        .arg(data)
        .output()
        .expect("run rust_scorer");
    assert!(
        out.status.success(),
        "{name}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    Scored {
        score: v["baseline"]["score"].as_f64().unwrap(),
        error: v["baseline"]["error"].as_f64().unwrap(),
    }
}

#[test]
fn grafted_fixtures_score_as_typescript_did() {
    let Some(scorer) = common::scorer_binary() else {
        eprintln!("skipping: no rust_scorer binary (set NEAT_SCORER_BIN)");
        return;
    };
    let stored = stored();
    let tmp = tempfile::tempdir().unwrap();
    let data = tmp.path().join("data");
    std::fs::create_dir_all(&data).unwrap();
    write_bin_file(&data.join("0.bin"), &corpus()).unwrap();

    let mut by_name = HashMap::new();
    for ((name, creature), expected) in cases().iter().zip(&stored.cases) {
        let scored = score(&scorer, tmp.path(), &data, name, creature);
        if let Err(message) = compare(expected, scored) {
            panic!("{message} ({}@{})", stored.package, stored.version);
        }
        by_name.insert(*name, (scored, expected));
    }

    // Issue #56 — per-patch constants do not change what the creature computes:
    // the error is bit-identical to the shared variant's, and the score moves
    // only by NEAT-AI's complexity term for the extra constant neurons — by the
    // amount it moved under TypeScript.
    for (shared, per_patch) in [
        ("if-stump", "if-stump-per-patch"),
        ("mlp-two", "mlp-two-per-patch"),
    ] {
        let (a, a_stored) = by_name[shared];
        let (b, b_stored) = by_name[per_patch];
        assert_eq!(
            a.error, b.error,
            "{per_patch}: per-patch constants changed the error"
        );
        assert_eq!(a_stored.error, b_stored.error, "{per_patch}: stored error");
        let (rust, typescript) = (a.score - b.score, a_stored.score - b_stored.score);
        assert!(
            (rust - typescript).abs() < 1e-9,
            "{per_patch}: rust penalty {rust} vs typescript {typescript}"
        );
        assert!(
            (0.0..1e-6).contains(&rust),
            "{per_patch}: score moved by {rust}, more than a complexity term"
        );
    }
}

/// Every case has one stored result, in the same order, and still has as many
/// synapses as TypeScript loaded. The default graft feeds one source into an
/// `IF` target as both `positive` and `negative` (Issue #68), and releases
/// before 6.6.40 silently kept one of the two, so the count is part of the
/// result.
#[test]
fn every_case_has_a_stored_result_for_the_same_creature() {
    let cases = cases();
    let stored = stored();
    let built: Vec<(&str, usize)> = cases.iter().map(|(n, c)| (*n, c.synapses.len())).collect();
    let kept: Vec<(&str, usize)> = stored
        .cases
        .iter()
        .map(|e| (e.name.as_str(), e.synapses))
        .collect();
    assert_eq!(built, kept);
}

#[test]
fn a_changed_score_or_error_is_refused() {
    for expected in &stored().cases {
        let same = Scored {
            score: expected.score,
            error: expected.error,
        };
        compare(expected, same).expect("the stored figures agree with themselves");
        for off in [2.0 * TOLERANCE, -2.0 * TOLERANCE, f64::NAN] {
            let score = Scored {
                score: same.score + off,
                ..same
            };
            let error = Scored {
                error: same.error + off,
                ..same
            };
            assert!(compare(expected, score).unwrap_err().contains("score is"));
            assert!(compare(expected, error).unwrap_err().contains("error is"));
        }
    }
}
