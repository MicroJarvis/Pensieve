//! Editing commands, selections and non-destructive modifiers.

/// The editor consumes the viewport's bounded hit table through this narrow
/// selection contract. Modifier evaluation stays in this crate's future
/// modules and does not become a picking dependency.
pub mod selection {
    pub use pensieve_viewport::picking::{
        PickPoint, PickSelection, PickingMode, VISIBLE_CONTRIBUTION_THRESHOLD, select,
    };
}
