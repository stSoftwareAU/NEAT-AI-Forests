//! CLI contract for `neat_ai_forests compare` (Issue #136).

use neat_ai_forests::journal::SummaryRecord;
use neat_ai_forests::{JournalLine, append_journal_line};
use std::process::{Command, Stdio};

fn run(args: &[&std::ffi::OsStr]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_neat_ai_forests"))
        .arg("compare")
        .args(args)
        .stdin(Stdio::null())
        .output()
        .expect("spawn")
}

fn summary_only(path: &std::path::Path) {
    let line = JournalLine::Summary(SummaryRecord {
        timestamp_unix: 1,
        stop_reason: "test".into(),
        iterations: 0,
        acceptances: 0,
        opening_score: 1.0,
        final_score: 1.0,
        wall_ms: 1000,
        final_checksum: "x".into(),
        leaf_shrinkage: None,
    });
    append_journal_line(path, &line).unwrap();
}

#[test]
fn invalid_pair_exits_non_zero_with_json_verdict() {
    let dir = tempfile::tempdir().unwrap();
    let (c, t) = (dir.path().join("c.jsonl"), dir.path().join("t.jsonl"));
    summary_only(&c);
    summary_only(&t);
    let out = run(&[c.as_os_str(), t.as_os_str()]);
    assert!(!out.status.success());
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).expect("stdout is JSON");
    assert_eq!(v["verdict"], "invalid");
    let reasons: Vec<&str> = v["reasons"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|r| r.as_str())
        .collect();
    assert!(reasons.contains(&"control journal has no run header"));
    assert!(reasons.contains(&"treatment journal has no run header"));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.starts_with("compare: invalid:"), "stderr: {err}");
    assert!(
        err.contains("control journal has no run header"),
        "stderr: {err}"
    );
}

#[test]
fn missing_control_reports_the_path() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("nope.jsonl");
    let t = dir.path().join("t.jsonl");
    summary_only(&t);
    let out = run(&[missing.as_os_str(), t.as_os_str()]);
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains(missing.to_str().unwrap()), "stderr: {err}");
}

#[test]
fn help_mentions_both_positionals() {
    let out = run(&[std::ffi::OsStr::new("--help")]);
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout).to_lowercase();
    assert!(
        text.contains("control") && text.contains("treatment"),
        "{text}"
    );
}
