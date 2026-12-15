//! Explicit refit of a frozen synapse weight (Issue #176).
//!
//! A frozen weight changes only here: one finite value per candidate. The caller
//! supplies the values and scores each candidate; a refused value fails in its
//! own slot and never drops another.

use crate::graft::{GraftError, gate_structure};
use neat_core::{CreatureExport, refit_frozen_synapse};

/// A synapse named by its `(from, to, role)` key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SynapseKey {
    /// Source neuron UUID.
    pub from_uuid: String,
    /// Target neuron UUID.
    pub to_uuid: String,
    /// Wire role of the synapse (`None` is standard).
    pub role: Option<String>,
}

/// One candidate per value, in order: a clone of `incumbent` whose frozen
/// synapse `key` carries that one value, gated like every other candidate. A
/// refused value fails in its own slot and never drops another.
pub fn frozen_weight_candidates(
    incumbent: &CreatureExport,
    key: &SynapseKey,
    values: &[f64],
) -> Vec<Result<CreatureExport, GraftError>> {
    values
        .iter()
        .map(|&value| {
            let mut c = incumbent.clone();
            refit_frozen_synapse(
                &mut c,
                &key.from_uuid,
                &key.to_uuid,
                key.role.as_deref(),
                value,
            )
            .map_err(GraftError::FrozenRefit)?;
            // Not `gate_candidate`: the frozen weight is meant to change here.
            gate_structure(&c)?;
            Ok(c)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graft::fixtures::identity_creature;
    use neat_core::FrozenRefitError;

    fn key() -> SynapseKey {
        SynapseKey {
            from_uuid: "input-0".into(),
            to_uuid: "output-0".into(),
            role: None,
        }
    }

    fn frozen_identity() -> CreatureExport {
        let mut c = identity_creature(2, 1);
        c.synapses[0].frozen = Some(true);
        c
    }

    #[test]
    fn each_value_gets_its_own_slot_and_a_refusal_drops_no_other() {
        let inc = frozen_identity();
        let out = frozen_weight_candidates(&inc, &key(), &[0.5, f64::NAN, -0.25, 1e39]);
        assert_eq!(out.len(), 4);
        for (slot, want) in [(0, 0.5), (2, -0.25)] {
            let c = out[slot].as_ref().unwrap();
            assert_eq!(c.synapses[0].weight, want);
            assert!(c.synapses[0].is_frozen());
            assert_eq!(c.neurons, inc.neurons);
            assert_eq!(c.synapses[1..], inc.synapses[1..]);
        }
        assert!(matches!(
            out[1],
            Err(GraftError::FrozenRefit(FrozenRefitError::NonFinite { .. }))
        ));
        assert!(matches!(
            out[3],
            Err(GraftError::FrozenRefit(FrozenRefitError::NonFinite { .. }))
        ));
        assert_eq!(inc.synapses[0].weight, 1.0, "the incumbent is untouched");
    }

    #[test]
    fn a_non_frozen_or_unknown_key_is_refused_in_every_slot() {
        let open = identity_creature(2, 1);
        for r in frozen_weight_candidates(&open, &key(), &[0.5, 0.6]) {
            assert_eq!(
                r.unwrap_err(),
                GraftError::FrozenRefit(FrozenRefitError::NotFrozen)
            );
        }
        let unknown = SynapseKey {
            from_uuid: "input-1".into(),
            ..key()
        };
        for r in frozen_weight_candidates(&frozen_identity(), &unknown, &[0.5, 0.6]) {
            assert_eq!(
                r.unwrap_err(),
                GraftError::FrozenRefit(FrozenRefitError::NotFound)
            );
        }
    }

    #[test]
    fn no_values_gives_no_candidates() {
        assert!(frozen_weight_candidates(&frozen_identity(), &key(), &[]).is_empty());
    }
}
