//! Finding the `rust_scorer` binary the integration tests run.

use std::path::{Path, PathBuf};
use std::process::Command;

/// `NEAT_SCORER_BIN`, then the sibling release build, then `$PATH`.
///
/// `None` lets a test skip on a machine with no scorer. A `NEAT_SCORER_BIN` that
/// names no file panics instead: whoever set it, CI included, expects the tests
/// to run.
pub fn scorer_binary() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("NEAT_SCORER_BIN") {
        let p = PathBuf::from(p);
        assert!(
            p.is_file(),
            "NEAT_SCORER_BIN names no file: {}",
            p.display()
        );
        return Some(p);
    }
    let sibling = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../NEAT-AI-scorer/target/release/rust_scorer");
    if sibling.is_file() {
        return Some(sibling);
    }
    Command::new("rust_scorer")
        .arg("--help")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|_| PathBuf::from("rust_scorer"))
}
