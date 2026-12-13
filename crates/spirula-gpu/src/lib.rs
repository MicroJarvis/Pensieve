//! Spirula GPU boundary (`spirula-gpu`).
//!
//! P2-F01: adapter enumeration and capability negotiation ([`adapter`]).
//! P2-F02: session-owned device/queue context lifecycle ([`context`]).
//! P2-F03: buffer/texture staging upload/readback ([`resource`]).
//! P2-F04: compute shader/pipeline key/cache ([`pipeline`]).
//! P2-F05: GPU errors and diagnostic events ([`diagnostics`]).
//! P2-F06: headless compute / honest surface smoke ([`smoke`]).
//! P6-F07: host presentation probe ([`present`]) — readback→host, not surface present.
//! Public `wgpu` types do not leave this crate's implementation modules.

#![forbid(unsafe_code)]

pub mod adapter;
pub mod context;
pub mod diagnostics;
mod enumerate;
pub mod pipeline;
pub mod present;
pub mod resource;
pub mod smoke;
mod timing;
mod training_recording;

pub use adapter::{
    AdapterCapabilities, AdapterClass, AdapterIdentity, AdapterLimits, AdapterSelection,
    BackendKind, CapabilityId, CapabilityRequest, F16Plan, FeatureBits, FieldAvailability,
    FloatAtomicPlan, LimitFloor, NegotiatedPlan, ResolvedLimit, ResolvedLimits, SubgroupPlan,
    TimestampPlan, is_eligible, negotiate, select_auto,
};
pub use context::{
    ContextGeneration, ContextId, ContextStatus, DeviceHandle, DeviceLimitsSnapshot,
    DeviceOpenReport, GpuContext, LostNotice, LostSource, OpenError, OpenFailureReport,
    OpenFailureStage, diagnose_device_open, format_device_report,
};
pub use diagnostics::{
    DEFAULT_DIAGNOSTIC_CAPACITY, DiagnosticKind, DiagnosticStats, GpuDiagnosticEvent, GpuOperation,
    ScopeClass, ScopeErrorInject,
};
pub use enumerate::{WGPU_VERSION, diagnose_exit_code, enumerate_host_adapters};
pub use pipeline::{
    AFFINE_U32_BIND_LAYOUT_VERSION, AFFINE_U32_BIND_LAYOUT_VERSION_V2, AFFINE_U32_ENTRY,
    AFFINE_U32_NAME, AFFINE_U32_PARAMS_BYTES, AFFINE_U32_VERSION, AFFINE_U32_WGSL,
    AFFINE_U32_WORKGROUP_SIZE, AffineU32Params, ComputePipelineDesc, ComputePipelineHandle,
    PipelineCacheStats, PipelineKey, ShaderHeader, SortRadixDispatch, SpecConstants,
    affine_bind_layout_supported, cpu_affine_u32, parse_shader_header,
};
pub use present::{assert_presentation_cleanup, produce_probe_rgba_frame};
pub use resource::{
    BufferDesc, BufferHandle, BufferUsage, COPY_BUFFER_ALIGNMENT, COPY_BYTES_PER_ROW_ALIGNMENT,
    GpuWorkCounters, PendingResourceCounts, RESOURCE_ACCOUNT_SOURCE, ReadbackTicket,
    ResourceAccountingSnapshot, ResourceLabel, SubmissionHandle, Texture2dDesc, TextureFormat,
    TextureHandle, TextureUsage, rgba8_bytes_per_row, rgba8_logical_bytes, rgba8_padded_bytes,
};
pub use smoke::{
    SURFACE_SMOKE_ENV, SmokeKind, SmokeReport, SmokeStatus, format_smoke_report,
    probe_smoke_lost_fail, probe_smoke_timeout_fail, probe_smoke_validation_fail,
    run_compute_smoke, run_compute_smoke_on_context, run_compute_smoke_repeat, run_surface_smoke,
    run_surface_smoke_gated, smoke_exit_code,
};
pub use timing::{GpuStageTiming, GpuStageTimingReport};
pub use training_recording::{
    SubmittedTileEmission, TileEmissionLayout, TileEmissionPipelines, TrainingRecording,
};
