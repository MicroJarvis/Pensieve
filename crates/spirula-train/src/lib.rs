//! Training orchestration, optimization, densification, evaluation, and resume.

mod plan;
pub use plan::*;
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
    SEED_RNG_PROFILE, SeedInitialization, SeedLayout, initialize_seed_points,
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

mod native_eval_metrics;
mod native_rgb_loss;
pub use native_eval_metrics::{
    MetricFloat, NativeEvalBudget, NativeEvalImage, NativeEvalImageMetric, NativeEvalMetrics,
    evaluate_native_psnr,
};
pub use native_rgb_loss::{
    NativeRgbLossBounds, NativeRgbLossBudget, NativeRgbLossInput, NativeRgbLossOutput,
    NativeRgbLossWeights, native_rgb_loss_cpu,
};
mod gpu_rgb_loss;
pub use gpu_rgb_loss::native_rgb_loss_gpu;
mod gpu_native_update;
pub use gpu_native_update::{NativeDeviceBias, capture_native_device_bias};
mod native_update;
pub use native_update::{
    NATIVE_FP32_UPDATE_PROFILE, NativeFp32Optimizer, NativeFp32UpdateConfig,
    NativePlainColorExtent, NativeUpdateBounds, NativeUpdateBudget,
};
mod native_resident_loop;
pub use native_resident_loop::{
    NATIVE_RESIDENT_LOOP_CONTRACT, NativeResidentLoop, NativeResidentSnapshot,
    NativeResidentStepReport, NativeResidentTransferStats, resident_update_publish,
};

mod native_score_map;
pub use native_score_map::{
    NativeDensifyLossMapMode, NativePerceptualLoss, ResolvedRawScoreMap, SsimLossMapMode,
    densify_to_ssim_map_mode, effective_ssim_map_weight, resolve_native_densify_loss_map_mode,
    resolve_native_perceptual_loss, resolve_raw_score_map, select_ssim_map_lm,
};
mod native_ssim;
pub use native_ssim::{
    NativeSsimBounds, NativeSsimBudget, NativeSsimInput, NativeSsimOutput, native_ssim_cpu,
};
mod native_ssim_bt;
pub use native_ssim_bt::{BT_TEMP, K_SSIM_BLUR_TOLERANCE};
mod gpu_ssim_loss;
pub use gpu_ssim_loss::native_ssim_gpu;
mod native_loss_weights;
pub use native_loss_weights::{
    NativeDefaultLossFingerprint, NativeDefaultLossWeights, effective_loss_scales,
    resolve_native_default_loss_weights,
};
mod gpu_multiscale_loss;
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
mod native_refinement_score;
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
mod formal_native_admission;
mod native_model_owner_step;
mod native_split_batch;
mod native_training_worker;
pub use formal_native_admission::admit_formal_configured_native_train;
pub use native_model_owner_step::{
    NATIVE_MODEL_OWNER_STEP_CONTRACT, NativeFixedViewBounds, NativeFixedViewEval,
    NativeModelOwnerBudgets, NativeModelOwnerStep, NativeModelOwnerStepResult,
    NativeRawRasterScore, admit_native_model_owner_config,
};
pub use native_split_batch::{NativeSplitBatchGradients, native_gradient_bytes};
pub use native_training_worker::{
    NATIVE_TRAINING_WORKER_CONTRACT, NativeTrainingWorker, NativeTrainingWorkerBackend,
    preflight_native_training_worker,
};
