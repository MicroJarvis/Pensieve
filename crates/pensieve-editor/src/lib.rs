//! Editing commands, selections and non-destructive modifiers.

pub mod command_history;
pub mod outlier;
pub mod selection;
pub mod spatial_delta;

pub use outlier::{NeighborhoodStat, OutlierError, OutlierQuery, OutlierReplay, OutlierSelection};
pub use selection::{Operation, SelectionSet};

pub use command_history::{
    EditCommandError, EditCommandHistory, EditCommandState, EditCommandTarget, ModifierAdjustment,
    TransformAdjustment,
};
pub use spatial_delta::{
    DeltaOperation, MaskDelta, ModifierNodeSnapshot, ScopeDelta, SpatialDelta, TransformDelta,
};

pub use pensieve_application::editing::{
    CoalesceResult, Command, CommandHistory, HistoryError, HistoryMove, HistoryOperation,
    HistoryRecord,
};
pub use pensieve_gpu::color_select::{
    ColorDistance, ColorSelectError, ColorSelectQuery, ColorSelection, ColorSpace, ReplayRecord,
    ShDegree, ShEvaluation,
};
pub use pensieve_scene::modifiers::*;
