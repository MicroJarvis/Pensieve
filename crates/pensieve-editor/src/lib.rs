//! Editing commands, selections and non-destructive modifiers.

pub mod command_history;
pub mod outlier;
pub mod selection;
pub mod spatial_delta;

pub use outlier::{NeighborhoodStat, OutlierError, OutlierQuery, OutlierReplay, OutlierSelection};
pub use selection::{Operation, SelectionSet};

#[cfg(not(test))]
pub use command_history::replay_spatial_delta;
pub use command_history::{
    EditCommandError, EditCommandHistory, EditCommandState, EditCommandTarget, ModifierAdjustment,
    TransformAdjustment,
};
pub use spatial_delta::{
    DeltaOperation, MaskDelta, ModifierNodeSnapshot, RetainedBreakdown, ScopeDelta, SpatialDelta,
    TransformDelta,
};

pub use pensieve_application::editing::{
    CoalesceResult, Command, CommandHistory, HistoryError, HistoryMove, HistoryOperation,
    HistoryRecord,
};
pub use pensieve_gpu::color_select::{
    ColorDistance, ColorSelectError, ColorSelectQuery, ColorSelection, ColorSpace, ReplayRecord,
    ShDegree, ShEvaluation,
};
pub use pensieve_gpu::opacity_select::{
    OpacityReplay, OpacitySelectError, OpacitySelectQuery, OpacitySelection,
};
pub use pensieve_gpu::{SphereSelectError, SphereSelectQuery, SphereSelection};
pub use pensieve_scene::modifiers::*;
pub mod delivery;
