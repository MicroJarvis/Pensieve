//! Gaussian scene representation, render graph, and preview rendering.

mod gpu_tiles;
mod scene;
mod splat_buffer;
#[cfg(feature = "staged-observation")]
pub mod staged_observation;
mod tiles;
pub use gpu_tiles::{GpuTileBuilder, TileBuildMetrics};

pub use scene::{
    ColorSpace, CpuReference, ProjectedGaussian, ProjectionPolicy, RENDER_CONTRACT_VERSION,
    RenderPrimitive, RenderRequest, RenderThresholds,
};
pub use splat_buffer::{
    GpuSplatBuffer, PackedSplatData, SPLAT_GPU_LAYOUT_VERSION, SPLAT_GPU_STRIDE_BYTES,
    SplatGpuLayout,
};
pub use tiles::{
    CpuTileBuilder, ProjectedTileSplat, TILE_CONTRACT_VERSION, TileBins, TileBuildOptions,
    TileCoverage, TilePair, TrainingTileMask,
};

mod gpu_sort_raster;
mod sort_raster;
pub use gpu_sort_raster::{GpuSortRaster, SortRasterMetrics};
pub use sort_raster::{
    CpuSortRaster, NO_SOURCE, PixelCoverage, SORT_RASTER_VERSION, SortRasterOptions, SortedRaster,
    SortedTilePair, TileRange, canonical_depth_key,
};

mod compositing;
mod forward;
mod gpu_compositing;
mod gpu_projection_vjp;
mod gpu_raster_score;
mod gpu_raster_vjp;
mod preview;
mod projection_vjp;
mod raster_score;
mod training_bounds;
mod vjp;
pub use compositing::{
    BackgroundPolicy, COMPOSITE_CONTRACT_VERSION, CompositeImage, CompositeOptions, CompositePixel,
    CpuCompositor, sh0_to_color,
};
pub use forward::{
    CpuTrainingForward, ForwardStatePolicy, GpuTrainingForward, TRAINING_FORWARD_CONTRACT_VERSION,
    TrainingForwardOptions, TrainingForwardState,
};
pub use gpu_compositing::{CompositeMetrics, DeviceCompositeImage, GpuCompositor};
pub use gpu_projection_vjp::{
    GpuProjectionVjp, GpuProjectionVjpOptions, PROJECTION_VJP_MATH_WGSL, ProjectionVjpMetrics,
};
pub use gpu_raster_score::{GpuRasterScore, GpuRasterScoreOptions, RasterScoreMetrics};
pub use gpu_raster_vjp::{
    GPU_GRADIENT_STRATEGY, GpuBackward, GpuBackwardOutput, GpuRasterVjp, GpuRasterVjpOptions,
    GpuRasterVjpOutput, RasterPixelGradients, RasterVjpMetrics, RefinementStat,
};
pub use preview::{
    HeadlessPreviewMetrics, HeadlessPreviewResult, PREVIEW_FLOAT_BYTES_PER_PIXEL,
    PREVIEW_PACK_CONTRACT_VERSION, PREVIEW_RGB8_BYTES_PER_PIXEL, PreviewRgb8,
    pack_composite_to_preview_rgb8, preview_host_float_plus_rgb8_bytes, quantize_linear_channel_u8,
    run_headless_gpu_preview,
};
pub use projection_vjp::{
    CpuProjectionVjp, PARAMETER_VJP_CONTRACT_VERSION, ParameterGradient, ParameterVjpOutput,
    ProjectionVjpOptions,
};
pub use raster_score::{
    CpuRasterScore, DensifyAccumMode, RASTER_SCORE_CONTRACT_VERSION, RasterScoreOptions,
    RasterScoreOutput, ScoreArithmetic, ScoreMapIdentity, SourceRasterScore, tile_area_visit_bound,
};
pub use training_bounds::TrainingRenderBounds;
pub use vjp::{
    CpuRasterVjp, PixelGradient, RASTER_VJP_CONTRACT_VERSION, RasterVjpOptions, RasterVjpOutput,
    SourceGradient,
};

mod view_color;
pub use view_color::{MAX_COLOR_ROW_FLOATS, ViewColorInput, ViewColorOutput, evaluate_view_color};

mod gpu_view_color;
pub use gpu_view_color::{
    EncodedViewColorChunk, GpuViewColor, ViewColorMetrics, ViewColorOptions, view_color_bounds,
};

mod native;
pub use native::{
    DeviceModelRows, EncodedProjectionGradients, EncodedProjectionRadii, NativeForwardState,
    NativeModelGradients, NativeModelIdentity, NativeRenderBounds, NativeRenderOptions,
    NativeRenderRequest, NativeRenderer, NativeTrainingForwardState, QueuedTrainingGradients,
    tightened_backward_scratch_bound,
};
