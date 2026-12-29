//! Editing commands, selections and non-destructive modifiers.

mod attribute_delta;
pub use attribute_delta::{AttributeChanges, ChangedIds};
pub mod command_history;
pub mod outlier;
pub mod selection;
pub mod spatial_delta;

pub use outlier::{NeighborhoodStat, OutlierError, OutlierQuery, OutlierReplay, OutlierSelection};
pub use selection::{Operation, SelectionSet};

pub use command_history::replay_spatial_delta;
pub use command_history::{
    EditCommandError, EditCommandHistory, EditCommandState, EditCommandTarget, HistoryStorage,
    ModifierAdjustment, TransformAdjustment,
};
pub use spatial_delta::{
    DeltaOperation, MaskDelta, ModifierNodeSnapshot, RetainedBreakdown, ScopeDelta, SpatialDelta,
    TransformDelta,
};

pub use pensieve_application::editing::{
    CoalesceResult, Command, CommandHistory, HistoryError, HistoryMove, HistoryOperation,
    HistoryRecord,
};
pub use pensieve_application::viewer::{MergeHistory, MergeInput, MergeStorage, MergeTarget};
pub use pensieve_gpu::color_select::{
    ColorDistance, ColorSelectError, ColorSelectQuery, ColorSelection, ColorSpace, ReplayRecord,
    ShDegree, ShEvaluation,
};
pub use pensieve_gpu::opacity_select::{
    OpacityReplay, OpacitySelectError, OpacitySelectQuery, OpacitySelection,
};
pub use pensieve_gpu::{
    BoxSelectError, BoxSelectQuery, BoxSelection, SphereSelectError, SphereSelectQuery,
    SphereSelection,
};
pub use pensieve_scene::modifiers::*;
pub mod delivery;
pub mod document;
pub mod workspace;
