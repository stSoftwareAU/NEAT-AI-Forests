//! Pins the wire form and ids of Forests patches (Issue #184), so swapping in
//! NEAT-AI-Rebase's patch types cannot move a byte of the JSON or an id.

use neat_ai_forests::patch::{Attach, BranchRole, Condition, Node, Patch, Provenance, Term};
use neat_ai_forests::quantise::{FactorSource, QuantiseProvenance};

fn full_provenance() -> Provenance {
    Provenance {
        strategy: "histogram-stump".into(),
        backend: "cpu".into(),
        predicted_gain: 0.5,
        affected_records: 120,
        search_records: 400,
        incumbent_checksum: "deadbeef".into(),
        seed: Some(42),
        notes: vec!["sampling=1.0".into(), "scale=0.5".into()],
        quantise: Some(QuantiseProvenance {
            factor: 0.025,
            scheme: "grid-v1".into(),
            source: FactorSource::Drawn,
            run_seed: 7,
            corpus: "ab12".into(),
        }),
    }
}

fn pin(case: &str, p: &Patch, json: &str, id: &str, version: u32) {
    assert_eq!(serde_json::to_string(p).unwrap(), json, "{case}: json");
    assert_eq!(p.id(), id, "{case}: id");
    assert_eq!(p.version, version, "{case}: version");
    let back: Patch = serde_json::from_str(json).unwrap();
    assert_eq!(&back, p, "{case}: round trip");
}

#[test]
fn stump_with_full_provenance() {
    let p = Patch::new(0, Node::stump(3, 0.25, -0.5, 0.125), full_provenance());
    pin(
        "full",
        &p,
        r#"{"version":1,"output":0,"root":{"kind":"split","condition":{"terms":[{"feature":3,"weight":1.0}],"threshold":0.25},"left":{"kind":"leaf","correction":-0.5},"right":{"kind":"leaf","correction":0.125}},"provenance":{"strategy":"histogram-stump","backend":"cpu","predictedGain":0.5,"affectedRecords":120,"searchRecords":400,"incumbentChecksum":"deadbeef","seed":42,"notes":["sampling=1.0","scale=0.5"],"quantise":{"factor":0.025,"scheme":"grid-v1","source":"drawn","runSeed":7,"corpus":"ab12"}}}"#,
        "92fa5458ee3a0bcb",
        1,
    );
    let q = full_provenance().quantise.unwrap();
    assert_eq!(
        q.neuron_tag("abc"),
        "factor=0.025,scheme=grid-v1,source=drawn,seed=7,corpus=ab12,patch=abc"
    );
    assert_eq!(
        q.run_tag(),
        "factor=0.025,scheme=grid-v1,source=drawn,seed=7,corpus=ab12"
    );
}

#[test]
fn stump_with_default_provenance() {
    let p = Patch::new(1, Node::stump(0, -0.5, 0.0, 0.25), Provenance::default());
    pin(
        "default",
        &p,
        r#"{"version":1,"output":1,"root":{"kind":"split","condition":{"terms":[{"feature":0,"weight":1.0}],"threshold":-0.5},"left":{"kind":"leaf","correction":0.0},"right":{"kind":"leaf","correction":0.25}},"provenance":{"strategy":"","backend":"","predictedGain":0.0,"affectedRecords":0,"searchRecords":0,"incumbentChecksum":""}}"#,
        "9760e10d60fba358",
        1,
    );
}

#[test]
fn depth_two_tree_with_oblique_condition() {
    let oblique = Condition {
        terms: vec![Term::input(1, 0.5), Term::input(4, -0.25)],
        threshold: 0.125,
    };
    let root = Node::Split {
        condition: Condition::axis(2, 0.5),
        left: Box::new(Node::Split {
            condition: oblique,
            left: Box::new(Node::leaf(-0.25)),
            right: Box::new(Node::leaf(0.125)),
        }),
        right: Box::new(Node::leaf(0.5)),
    };
    let p = Patch::new(0, root, Provenance::default());
    pin(
        "oblique",
        &p,
        r#"{"version":1,"output":0,"root":{"kind":"split","condition":{"terms":[{"feature":2,"weight":1.0}],"threshold":0.5},"left":{"kind":"split","condition":{"terms":[{"feature":1,"weight":0.5},{"feature":4,"weight":-0.25}],"threshold":0.125},"left":{"kind":"leaf","correction":-0.25},"right":{"kind":"leaf","correction":0.125}},"right":{"kind":"leaf","correction":0.5}},"provenance":{"strategy":"","backend":"","predictedGain":0.0,"affectedRecords":0,"searchRecords":0,"incumbentChecksum":""}}"#,
        "27acdcee4bfa497e",
        1,
    );
}

#[test]
fn refinements_at_both_roles() {
    for (role, json, id) in [
        (
            BranchRole::Positive,
            r#"{"version":2,"output":0,"root":{"kind":"split","condition":{"terms":[{"feature":3,"weight":1.0}],"threshold":0.25},"left":{"kind":"leaf","correction":0.0},"right":{"kind":"leaf","correction":0.125}},"parent":{"uuid":"forest-x-if0","role":"positive"},"provenance":{"strategy":"","backend":"","predictedGain":0.0,"affectedRecords":0,"searchRecords":0,"incumbentChecksum":""}}"#,
            "936532fb1a68fe1e",
        ),
        (
            BranchRole::Negative,
            r#"{"version":2,"output":0,"root":{"kind":"split","condition":{"terms":[{"feature":3,"weight":1.0}],"threshold":0.25},"left":{"kind":"leaf","correction":0.0},"right":{"kind":"leaf","correction":0.125}},"parent":{"uuid":"forest-x-if0","role":"negative"},"provenance":{"strategy":"","backend":"","predictedGain":0.0,"affectedRecords":0,"searchRecords":0,"incumbentChecksum":""}}"#,
            "09d449db88f29001",
        ),
    ] {
        let p = Patch::refinement(
            0,
            Attach {
                uuid: "forest-x-if0".into(),
                role,
            },
            Node::stump(3, 0.25, 0.0, 0.125),
            Provenance::default(),
        );
        pin(role.label(), &p, json, id, 2);
    }
}

#[test]
fn hidden_source_condition() {
    let root = Node::Split {
        condition: Condition::hidden("hidden-1", 0.25),
        left: Box::new(Node::leaf(-0.125)),
        right: Box::new(Node::leaf(0.5)),
    };
    let p = Patch::new(0, root, Provenance::default());
    pin(
        "hidden",
        &p,
        r#"{"version":2,"output":0,"root":{"kind":"split","condition":{"terms":[{"neuron":"hidden-1","feature":0,"weight":1.0}],"threshold":0.25},"left":{"kind":"leaf","correction":-0.125},"right":{"kind":"leaf","correction":0.5}},"provenance":{"strategy":"","backend":"","predictedGain":0.0,"affectedRecords":0,"searchRecords":0,"incumbentChecksum":""}}"#,
        "418237729b56d10b",
        2,
    );
}

#[test]
fn linear_leaf_slopes() {
    let root = Node::Split {
        condition: Condition::axis(0, 0.25),
        left: Box::new(Node::linear_leaf(-0.125, vec![(2, 0.5), (1, -0.25)])),
        right: Box::new(Node::leaf(0.25)),
    };
    let p = Patch::new(0, root, Provenance::default());
    pin(
        "linear",
        &p,
        r#"{"version":2,"output":0,"root":{"kind":"split","condition":{"terms":[{"feature":0,"weight":1.0}],"threshold":0.25},"left":{"kind":"leaf","correction":-0.125,"slopes":[{"feature":1,"weight":-0.25},{"feature":2,"weight":0.5}]},"right":{"kind":"leaf","correction":0.25}},"provenance":{"strategy":"","backend":"","predictedGain":0.0,"affectedRecords":0,"searchRecords":0,"incumbentChecksum":""}}"#,
        "737d60d95f0dc598",
        2,
    );
}
