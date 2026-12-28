//! Immutable incumbent creature (Issue #2).
//!
//! The supplied creature is read once, checksummed, round-tripped through
//! NEAT-AI-core and copied byte-for-byte into the run workspace. Nothing in
//! Forests ever writes to the source path.
//!
//! Loading, checksums, the round-trip check and the verified copy belong to
//! [`neat_core::incumbent`] (NEAT-AI-core#1104). This module adds what is
//! Forests' own: outputs must be the trailing neurons, and the metadata file.

use std::fmt;
use std::ops::Deref;
use std::path::Path;

use neat_core::CreatureExport;
use neat_core::incumbent as core_incumbent;
use serde::{Deserialize, Serialize};

pub use neat_core::incumbent::{now_unix, sha256_hex};

/// Errors establishing the incumbent.
#[derive(Debug)]
pub enum IncumbentError {
    /// Output neurons are not the last `output` entries of `neurons`.
    OutputsNotLast,
    /// Core could not read, accept or copy the creature.
    Core(core_incumbent::IncumbentError),
}

impl fmt::Display for IncumbentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutputsNotLast => write!(
                f,
                "creature output neurons are not the trailing entries of `neurons`; refusing to graft"
            ),
            Self::Core(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for IncumbentError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::OutputsNotLast => None,
            // `Display` already prints the core error, so skip to its cause.
            Self::Core(e) => e.source(),
        }
    }
}

impl From<core_incumbent::IncumbentError> for IncumbentError {
    fn from(e: core_incumbent::IncumbentError) -> Self {
        Self::Core(e)
    }
}

/// The immutable starting creature: core's incumbent, with its outputs last.
///
/// It can only be built through [`Incumbent::load`] or
/// [`Incumbent::from_creature`], so holding one means that rule passed.
#[derive(Debug, Clone)]
pub struct Incumbent(core_incumbent::Incumbent);

impl Deref for Incumbent {
    type Target = core_incumbent::Incumbent;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// Metadata written beside the workspace copy.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct IncumbentMeta {
    /// SHA-256 of the source bytes.
    pub checksum: String,
    /// Source path as supplied.
    pub source_path: String,
    /// Input width.
    pub input: usize,
    /// Output width.
    pub output: usize,
    /// Listed (non-input) neuron count.
    pub neurons: usize,
    /// Synapse count.
    pub synapses: usize,
    /// `forwardOnly` flag.
    pub forward_only: bool,
    /// Unix seconds when the workspace copy was made.
    pub created_at_unix: u64,
    /// Version of Forests that made the copy.
    pub forests_version: String,
}

/// Validate a parsed creature: compiles, no repeated synapse, round-trips,
/// outputs are trailing.
pub fn validate_creature(creature: &CreatureExport) -> Result<(), IncumbentError> {
    core_incumbent::validate_creature(creature)?;
    check_outputs_last(creature)
}

fn check_outputs_last(creature: &CreatureExport) -> Result<(), IncumbentError> {
    let n = creature.neurons.len();
    if n < creature.output
        || creature.neurons[n - creature.output..]
            .iter()
            .any(|x| x.neuron_type != "output")
        || creature.neurons[..n - creature.output]
            .iter()
            .any(|x| x.neuron_type == "output")
    {
        return Err(IncumbentError::OutputsNotLast);
    }
    Ok(())
}

impl Incumbent {
    /// Load and validate the incumbent from `path` without modifying it.
    pub fn load(path: &Path) -> Result<Self, IncumbentError> {
        Self::checked(core_incumbent::load_incumbent(path)?)
    }

    /// Build an incumbent from an in-memory creature (used after acceptance).
    pub fn from_creature(creature: CreatureExport, label: &str) -> Result<Self, IncumbentError> {
        Self::checked(core_incumbent::Incumbent::from_creature(creature, label)?)
    }

    fn checked(inner: core_incumbent::Incumbent) -> Result<Self, IncumbentError> {
        check_outputs_last(&inner.creature)?;
        Ok(Self(inner))
    }

    /// Copy the incumbent byte-for-byte into `workspace/incumbent.json` and
    /// write `incumbent.meta.json`. Verifies the copy's checksum.
    pub fn write_workspace(&self, workspace: &Path) -> Result<IncumbentMeta, IncumbentError> {
        self.write_copy(workspace)?;
        let meta = IncumbentMeta {
            checksum: self.checksum.clone(),
            source_path: self.source_path.display().to_string(),
            input: self.creature.input,
            output: self.creature.output,
            neurons: self.creature.neurons.len(),
            synapses: self.creature.synapses.len(),
            forward_only: self.creature.forward_only,
            created_at_unix: now_unix(),
            forests_version: env!("CARGO_PKG_VERSION").to_string(),
        };
        let meta_path = workspace.join("incumbent.meta.json");
        let json = serde_json::to_string_pretty(&meta)
            .map_err(|e| core_incumbent::IncumbentError::Creature(e.to_string()))?;
        std::fs::write(&meta_path, json)
            .map_err(|e| core_incumbent::IncumbentError::Io(meta_path, e))?;
        Ok(meta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neat_core::parse_creature_json;

    use crate::graft::fixtures::identity_creature_json;

    #[test]
    fn source_is_untouched_and_copy_matches() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("creature.json");
        let text = identity_creature_json(2, 1);
        std::fs::write(&src, &text).unwrap();
        let before = std::fs::metadata(&src).unwrap().modified().unwrap();
        let inc = Incumbent::load(&src).unwrap();
        let ws = tmp.path().join("ws");
        let meta = inc.write_workspace(&ws).unwrap();
        assert_eq!(std::fs::read_to_string(&src).unwrap(), text);
        assert_eq!(std::fs::metadata(&src).unwrap().modified().unwrap(), before);
        assert_eq!(
            std::fs::read_to_string(ws.join("incumbent.json")).unwrap(),
            text
        );
        assert_eq!(meta.checksum, sha256_hex(text.as_bytes()));
        assert_eq!(meta.input, 2);
    }

    #[test]
    fn malformed_creature_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("bad.json");
        std::fs::write(&src, "{\"input\": 1}").unwrap();
        assert!(matches!(
            Incumbent::load(&src),
            Err(IncumbentError::Core(
                core_incumbent::IncumbentError::Creature(_)
            ))
        ));
    }

    #[test]
    fn duplicate_synapses_are_refused() {
        let mut c = parse_creature_json(&identity_creature_json(2, 1)).unwrap();
        c.synapses.push(c.synapses[0].clone());
        let err = validate_creature(&c).unwrap_err().to_string();
        // Either core's compile step or its duplicate check rejects it.
        assert!(err.to_lowercase().contains("duplicate"), "{err}");
    }

    #[test]
    #[allow(clippy::needless_update)]
    fn outputs_must_be_trailing() {
        let mut c = parse_creature_json(&identity_creature_json(1, 1)).unwrap();
        c.neurons.push(neat_core::NeuronExport {
            id: None,
            neuron_type: "hidden".into(),
            uuid: "h".into(),
            bias: 0.0,
            squash: Some("IDENTITY".into()),
            ..Default::default()
        });
        c.synapses.push(neat_core::SynapseExport {
            from_uuid: "input-0".into(),
            to_uuid: "h".into(),
            weight: 1.0,
            synapse_type: None,
            ..Default::default()
        });
        assert!(matches!(
            validate_creature(&c),
            Err(IncumbentError::OutputsNotLast)
        ));
    }
}
