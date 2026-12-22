//! Training orchestration, optimization, densification, evaluation, and resume.

mod plan;
pub use plan::*;
#[cfg(feature = "staged-observation")]
pub use spirula_render::staged_observation;
mod plan_payload;
pub use plan_payload::{native_owner_plan_config_payload_bytes, train_plan_owned_payload_bytes};
mod plan_transient;
pub use plan_transient::{
    admit_plan_digest_verify, admit_plan_loaded_validation,
    native_owner_plan_integrity_scratch_bytes, resolve_train_plan_budgeted,
};
mod reference_admission;
mod strategy;
pub use strategy::{apply_preset, expand_train_config, resolve_macros};
mod strategy_budgeted;
pub use strategy_budgeted::expand_train_config_budgeted;
mod optimization;
pub use optimization::*;
mod checkpoint;
pub use checkpoint::*;

mod worker;
pub use worker::*;

/// Opt-in sampler issue/complete/consume/commit trace at the worker boundary.
/// Does not switch the default [`TrainingWorker`] path.
pub use spirula_io::{
    BoundedSamplerTraceSink, CompletionPolicy, SamplerScheduleAdmit, SamplerTraceBoundary,
    SamplerTraceEvent, replay_sampler_trace, validate_sampler_trace,
};

mod seed_knn;
mod seed_rng;
pub use seed_knn::{seed_knn_distances, seed_knn_host_bytes};
mod initialization;
pub use initialization::{
    SEED_RNG_PROFILE, SeedInitialization, SeedLayout,
    growth_disabled_q1_uses_initialized_physical_rows, initialize_seed_points,
};
mod model;
pub use model::{
    REFERENCE_MODEL_CONTRACT, ReferenceModelLayout, ReferenceModelTensors, ReferenceSplatModel,
};
mod native_production_init;
pub use native_production_init::{
    NATIVE_PRODUCTION_INIT_CONTRACT, NativeProductionInitIdentity, NativeProductionInitialized,
    admit_native_production_layout, native_production_initialize,
};

mod native_common_metrics;
mod native_eval_metrics;
mod native_image16;
pub use native_common_metrics::NativeCommonMetrics;
pub use native_model_owner_step::NativeEvalTelemetry;
mod native_rgb_loss;
pub use native_eval_metrics::{
    MetricFloat, NativeEvalBudget, NativeEvalImage, NativeEvalImageMetric, NativeEvalMetrics,
    evaluate_native_psnr,
};
pub use native_image16::{
    IMAGE16_NORMAL_MAX, IMAGE16_NORMAL_MIN, IMAGE16_STORAGE_ABS_FLOOR, IMAGE16_STORAGE_REL,
    NativeImage16Bounds, NativeImage16Budget, NativeImageStorageKind, PreparedNativeRenderRgb,
    admit_image16_pack_domain_scalar, binary16_bits_to_f32, f32_to_binary16_bits_rte,
    image16_packed_bytes, image16_packed_words, image16_padded_pixel_count, image16_pair_count,
    image16_storage_bound, pack_rgb_image16, pack_rgb_pair_words,
    prepare_render_rgb_for_native_loss, resolve_native_image_bits, resolve_native_image_storage,
    resolve_native_image_storage_from_config, unpack_rgb_image16, unpack_rgb_pair_words,
};
pub use native_rgb_loss::{
    NativeRgbLossBounds, NativeRgbLossBudget, NativeRgbLossInput, NativeRgbLossOutput,
    NativeRgbLossWeights, native_rgb_loss_cpu,
};
mod gpu_level1_codec;
pub use gpu_level1_codec::{
    DeviceLevel1Codec, DeviceLevel1State, PendingLevel1Candidate, ValidatedLevel1Candidate,
};
mod gpu_pixel_adjoint;
mod gpu_rgb_loss;
pub use gpu_rgb_loss::native_rgb_loss_gpu;
mod gpu_native_update;
pub use gpu_native_update::{NativeDeviceBias, capture_native_device_bias};
mod native_update;
pub use native_update::{
    NATIVE_FP32_UPDATE_PROFILE, NativeFp32Optimizer, NativeFp32UpdateConfig,
    NativePlainColorExtent, NativeUpdateBounds, NativeUpdateBudget,
};
mod native_quant_storage;
pub use native_quant_storage::{
    Level1BitDepths, Level1QuantStorage, Level1StorageBounds, Level1StorageLayout,
    Level1StorageTransaction, NATIVE_QUANT_STORAGE_CONTRACT, NonShAdamAttr,
    admit_level1_quant_batch, admit_level1_quant_training, sh_fpbo_bounds_count,
    sh_fpbo_cell_index, sh_fpbo_cells,
};
mod native_resident_loop;
mod native_resident_window;
pub use native_resident_loop::{
    NATIVE_RESIDENT_LOOP_CONTRACT, NativeResidentLoop, NativeResidentSnapshot,
    NativeResidentStepReport, NativeResidentTransferStats, resident_update_publish,
};

mod native_edge_score;
pub use native_edge_score::{native_edge_score_cpu, native_edge_score_host_peak};
mod native_score_map;
pub use native_score_map::{
    NativeDensifyLossMapMode, NativePerceptualLoss, ResolvedRawScoreMap, SsimLossMapMode,
    densify_to_ssim_map_mode, effective_ssim_map_weight, resolve_native_densify_loss_map_mode,
    resolve_native_perceptual_loss, resolve_raw_score_map, select_ssim_map_lm,
};
mod native_ssim;
pub use native_ssim::{
    NativeSsimBounds, NativeSsimBudget, NativeSsimInput, NativeSsimOutput, native_ssim_cpu,
    native_ssim_cpu_accumulate_into,
};
mod native_ssim_bt;
pub use native_ssim_bt::{BT_TEMP, K_SSIM_BLUR_TOLERANCE};
mod gpu_ssim_loss;
pub use gpu_ssim_loss::{native_ssim_gpu, native_ssim_gpu_accumulate_into};
mod native_loss_weights;
pub use native_loss_weights::{
    NativeDefaultLossFingerprint, NativeDefaultLossWeights, effective_loss_scales,
    resolve_native_default_loss_weights,
};
mod gpu_multiscale_loss;
mod native_alpha_loss;
mod native_default_loss;
mod native_multiscale;
pub use native_default_loss::{
    NativeDefaultLossOutput, native_default_loss_cpu, native_default_loss_gpu,
};
pub(crate) use native_default_loss::{
    native_default_loss_gpu_bounds, native_default_loss_host_peak,
};
mod native_step_schedule;
pub use native_step_schedule::{
    NativeStepSchedule, NativeStepScheduleInput, resolve_admitted_native_fp32_update,
    resolve_admitted_native_fp32_update_with_lifecycle, resolve_admitted_native_split_batch_update,
    resolve_native_step_schedule, scheduled_lr,
};
mod native_training_schedule;
pub use native_training_schedule::{
    NativeMcmcNoiseSchedule, NativeRefinementSchedule, NativeTrainingSchedule,
    NativeTrainingScheduleInput, admit_native_progressive_splat_budget, densify_grows_at,
    densify_ongoing_at, densify_refine_stop_exclusive, progressive_splat_budget_active,
    resolve_admitted_native_split_batch_training_update, resolve_admitted_native_training_update,
    resolve_admitted_native_training_update_with_lifecycle, resolve_default_growth_cap,
    resolve_mcmc_noise_schedule, resolve_native_training_schedule,
};
mod native_step_counters;
pub use native_step_counters::{NativeFp32LifecycleFingerprint, NativeFp32StepLifecycle};

mod gpu_weighted_sample;
mod native_owner_refinement;
mod native_refinement_score;
pub use native_owner_refinement::NativeRefinementReport;
mod native_relocation_plan;
pub use native_relocation_plan::*;
mod native_weighted_sample;
pub use gpu_weighted_sample::{
    NativeWeightedSampleGpuBounds, NativeWeightedSampleGpuBudget, NativeWeightedSampleGpuOutput,
    native_weighted_sample_gpu,
};
pub use native_refinement_score::*;
pub use native_weighted_sample::{
    NativeWeightedSample, NativeWeightedSampleBudget, native_refinement_hash,
    native_weighted_sample_cpu,
};

mod native_batch_policy;
pub use native_batch_policy::resolve_native_train_batch_size;
mod native_owner_setup_bounds;
pub use native_owner_setup_bounds::{
    NATIVE_OWNER_SETUP_TRACE_SINK_CAPACITY, NativeOwnerSetupBounds,
};
mod fixed_appearance_vjp;
mod fixed_depth_bilagrid;
mod fixed_normal_bilagrid;
mod native_appearance_optim;
mod native_depth_geometry;
mod native_depth_loss;
mod native_normal_geometry;
mod native_normal_loss;
pub use fixed_appearance_vjp::{
    FixedAppearanceVjpOutput, apply_ppisp_no_crf_no_vig_pixel, fixed_appearance_forward_cpu,
    fixed_appearance_vjp_cpu,
};
mod native_default_appearance;
pub use native_default_appearance::{
    NATIVE_DEFAULT_APPEARANCE_CONTRACT, NativeDefaultAppearance, NativeDefaultAppearanceLayout,
    NativeDefaultAppearanceSetupBytes, admit_native_default_appearance_config,
    admit_native_default_appearance_geometry, admit_native_default_appearance_split_batch,
    admit_native_default_appearance_with_dataset, appearance_enabled,
    native_default_appearance_setup_bytes, native_default_appearance_setup_parts,
};
pub use native_depth_geometry::{
    NATIVE_DEPTH_GEOMETRY_CONTRACT, NativeDepthCorrectedGt, NativeDepthGeometry,
    NativeDepthGeometryLayout, NativeDepthGeometrySetupBytes, admit_native_depth_geometry_config,
    admit_native_depth_geometry_with_dataset, depth_geometry_enabled, depth_grid_enabled,
    depth_runtime_transient_peak_bytes, depth_supervision_enabled,
    native_depth_geometry_setup_parts, pinhole_linear_depth_to_ray_inplace,
};
pub use native_depth_loss::{
    NativeDepthLossOutput, native_depth_supervision_cpu,
    native_depth_supervision_cpu_with_pixel_valid,
};
pub use native_normal_geometry::{
    NATIVE_NORMAL_GEOMETRY_CONTRACT, NativeNormalCorrectedGt, NativeNormalGeometry,
    NativeNormalGeometryLayout, NativeNormalGeometrySetupBytes, NativeNormalLossOutput,
    admit_native_normal_geometry_config, admit_native_normal_geometry_with_dataset,
    native_normal_geometry_setup_parts, normal_geometry_enabled, normal_grid_enabled,
    normal_runtime_transient_peak_bytes, normal_supervision_enabled,
};
pub use native_normal_loss::{
    depth_normal_pixel_valid_from_saturation, depth_normal_supervision,
    depth_normal_supervision_from_ray_depth,
    depth_normal_supervision_from_ray_depth_with_pixel_valid,
    depth_normal_supervision_with_pixel_valid, gt_normal_valid, normal_loss, normal_loss_vjp,
    normalize_normal, normalize_normal_vjp, pinhole_ray_dir, points_to_normal,
    points_to_normal_vjp, ray_depth_to_normals_pinhole, ray_depth_to_normals_pinhole_vjp,
};
mod formal_native_admission;
mod native_model_owner_step;
mod native_proj_bwd_optim;
mod native_split_batch;
mod native_training_worker;
pub use formal_native_admission::{
    admit_configured_native_refinement_batch, admit_formal_configured_native_train,
    configured_native_refinement_active,
};
pub use native_model_owner_step::{
    NATIVE_MODEL_OWNER_STEP_CONTRACT, NativeFirstDelivery, NativeFixedViewBounds,
    NativeFixedViewEval, NativeModelOwnerBudgets, NativeModelOwnerStep, NativeModelOwnerStepResult,
    NativeOwnerDeficitSnapshot, NativeRawRasterScore, ResidentFallbackReason,
    admit_native_model_owner_config,
};
pub use native_proj_bwd_optim::{
    EXPLICIT_SPLIT_PROJ_BWD_OPTIM, FUSED_PROJ_BWD_OPTIM, ProjBwdOptimExecutionReport,
    resolve_proj_bwd_optim_execution,
};
pub(crate) use native_proj_bwd_optim::{
    FusedProjectionDispatchConditions, should_use_fused_projection_dispatch,
};
pub use native_split_batch::{NativeSplitBatchGradients, native_gradient_bytes};
pub use native_training_worker::{
    NATIVE_TRAINING_WORKER_CONTRACT, NativeTrainingWorker, NativeTrainingWorkerBackend,
    preflight_native_training_worker,
};
