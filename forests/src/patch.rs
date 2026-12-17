//! Portable Forest patch format (Issue #7).
//!
//! The patch format is defined once, in [`neat_ai_rebase::patch`] (Issue
//! #184), and this module re-exports it so `crate::patch::…` paths stay valid.
//! The abstract evaluator and its match with the NEAT-AI-core `IF` kernel
//! (`f32` accumulation in synapse order, right branch only when the sum is
//! strictly greater than zero, `NaN` falling left) are documented there.
//! [`crate::graft`] converts a patch to ordinary NEAT-AI `IF` structure.

pub use neat_ai_rebase::patch::{
    Attach, BranchRole, Condition, HIDDEN_SOURCE_PATCH_FORMAT_VERSION,
    LINEAR_LEAF_PATCH_FORMAT_VERSION, Node, PATCH_FORMAT_VERSION, Patch, Provenance,
    REFINE_PATCH_FORMAT_VERSION, Term,
};
