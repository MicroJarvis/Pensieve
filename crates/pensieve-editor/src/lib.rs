//! Editing commands, selections and non-destructive modifiers.

pub mod command_history;
pub mod outlier;
pub mod selection;

pub use outlier::{NeighborhoodStat, OutlierError, OutlierQuery, OutlierReplay, OutlierSelection};
pub use selection::{Operation, SelectionSet};

pub use command_history::{
    EditCommandError, EditCommandHistory, EditCommandState, EditCommandTarget, TransformAdjustment,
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
pub use pensieve_scene::modifiers::*;
pub mod delivery;
