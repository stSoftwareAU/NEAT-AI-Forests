//! The leaf-shrinkage flags refuse what they cannot use (Issue #202).

use std::process::Command;

#[test]
fn unusable_leaf_shrinkage_settings_are_refused_by_name() {
    let tmp = tempfile::tempdir().unwrap();
    for (arg, named) in [
        ("--leaf-prior-strength=-1", "--leaf-prior-strength"),
        ("--leaf-prior-strength=NaN", "--leaf-prior-strength"),
        ("--leaf-prior-strength=many", "--leaf-prior-strength"),
        ("--leaf-shrinkage=on", "--leaf-shrinkage"),
    ] {
        let out_dir = tmp.path().join("out");
        let out = Command::new(env!("CARGO_BIN_EXE_neat_ai_forests"))
            .args(["creature.json", "training", arg, "--output-dir"])
            .arg(&out_dir)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{arg}: {stderr}");
        assert!(stderr.contains(named), "{arg}: {stderr}");
        assert!(
            !out_dir.exists(),
            "{arg}: refused before anything is written"
        );
    }
}
