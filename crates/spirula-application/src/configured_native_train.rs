//! Formal `spirula train` configured native route (FT1).
//!
//! Materializes preset/macros via strategy APIs, derives COLMAP load options from
//! the effective config, admits formal executable options before expensive work,
//! then runs the existing native owner bridge. Does not replace historical
//! `--out` checkpoint/PNG train or the bounded `train-native-owner` diagnostic.

use std::collections::BTreeSet;
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use spirula_core::{
    CancelToken, ContextKey, DomainError, ErrorCode, JsonKind, TrainConfig, UnknownField,
    parse_json, string_capacity_bytes, unknown_fields_backing_bytes,
};
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_io::auxiliary_admit::{
    ColmapInputDefaults, admit_colmap_input_defaults, admit_prepared_auxiliary_inputs,
};
use spirula_io::{BoundedLoaderConfig, ColmapLoadConfig, load_train_config_budgeted_cancel};
use spirula_train::{
    DatasetSummary, GpuCapabilitySnapshot, NATIVE_OWNER_SETUP_TRACE_SINK_CAPACITY,
    NativeModelOwnerBudgets, NativeOwnerSetupBounds, ProjBwdOptimExecutionReport, TrainPlanRequest,
    admit_configured_native_refinement_batch, admit_formal_configured_native_train,
    expand_train_config_budgeted, native_owner_plan_config_payload_bytes,
    resolve_native_train_batch_size, resolve_proj_bwd_optim_execution, resolve_train_plan_budgeted,
};

use crate::native_owner_bridge::{
    NativeOwnerBridgeEvent, NativeOwnerBridgeMode, NativeOwnerBridgeReport,
    NativeOwnerBridgeRequest, dataset_summary_from_prepared,
    prepare_native_owner_dataset_with_load_budgeted, run_native_owner_bridge_with_artifacts,
};
use spirula_io::PreparedDataset;

fn err(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("configured native train error")
        .with_context(ContextKey::Field, field)
        .expect("field")
}

/// CLI/application request for the formal configured native train route.
#[derive(Clone, Debug)]
pub struct ConfiguredNativeTrainRequest {
    pub dataset: PathBuf,
    pub config_path: Option<PathBuf>,
    /// Explicit CLI `--steps` override (applied before expand / identity).
    pub steps: Option<u64>,
    /// Explicit CLI `--seed` override; default 42 when absent. Zero is rejected.
    pub seed: Option<u64>,
    /// Explicit CLI eval overrides (validated before formal config admit).
    pub eval_mode: Option<String>,
    pub eval_interval: Option<i32>,
    /// Post-train single-view diagnostic on an existing eval-split frame (no split rewrite).
    pub diagnostic_eval_index: Option<usize>,
    pub budgets: NativeModelOwnerBudgets,
}

#[derive(Debug)]
pub struct ConfiguredNativeTrainReport {
    pub effective_config: TrainConfig,
    pub setup_admission: NativeOwnerSetupBounds,
    /// Outer effective_config clone retained across the bridge / report.
    pub outer_config_bytes: u64,
    pub allowed_host_bytes: u64,
    pub allowed_device_bytes: u64,
    /// Truthful fused request vs executed projection-bwd+optim implementation.
    pub proj_bwd_optim: ProjBwdOptimExecutionReport,
    pub bridge: NativeOwnerBridgeReport,
}

struct ConfiguredInput {
    input_transform: ColmapInputTransform,
    material: MaterializedConfig,
    prepared: PreparedDataset,
    loader: BoundedLoaderConfig,
    output_directory: PathBuf,
    run_iterations: u64,
    batch: usize,
    prepared_input_bytes: u64,
    host_after_material: u64,
    early_setup: NativeOwnerSetupBounds,
}

impl ConfiguredNativeTrainRequest {
    /// Resolve the production input through the last host check before device admission.
    pub fn into_training_input(
        self,
        cancel: &CancelToken,
    ) -> Result<(TrainConfig, PreparedDataset, BoundedLoaderConfig), DomainError> {
        let input = prepare_configured_input(self, cancel)?;
        Ok((input.material.effective, input.prepared, input.loader))
    }
}

fn prepare_configured_input(
    mut request: ConfiguredNativeTrainRequest,
    cancel: &CancelToken,
) -> Result<ConfiguredInput, DomainError> {
    cancel.check()?;
    validate_request_overrides(&request)?;

    let budgets = request.budgets;
    let diagnostic_eval_index = request.diagnostic_eval_index;
    let loader = configured_loader(request.seed);
    let allowed_host_bytes = budgets.max_host_bytes;
    let dataset = std::mem::take(&mut request.dataset);
    let dataset_path_bytes = dataset.capacity() as u64;
    let host_for_materialize = allowed_host_bytes
        .checked_sub(dataset_path_bytes)
        .ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "plan_config_bytes",
                "dataset path backing exceeds host budget",
            )
        })?;
    let mut material =
        materialize_configured_train_config_budgeted(&request, host_for_materialize, cancel)?;
    validate_effective_eval(&material.effective, &request)?;
    let run_iterations = resolve_run_iterations(&material.effective)?;
    let input_defaults = canonicalize_input_defaults(&mut material.effective);
    let input_transform = resolve_colmap_input_transform(&mut material.effective)?;
    admit_formal_configured_native_train(&material.effective, run_iterations)?;
    if !material.effective.init_ply.is_empty() && material.effective.cap_max <= 0 {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "cap_max",
            "cap_max must be positive for init PLY",
        ));
    }
    drop(request);

    let early_material_bytes = material_pre_plan_payload_bytes(&material, cancel)?;
    let load_cfg = ColmapLoadConfig::try_from_train_config(&material.effective)?;
    let load_cfg_bytes = load_cfg.retained_string_payload_bytes();
    let early_live = early_material_bytes
        .checked_add(dataset_path_bytes)
        .and_then(|v| v.checked_add(load_cfg_bytes))
        .ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "plan_config_bytes",
                "early material + dataset path + load config overflow",
            )
        })?;
    let host_for_input = allowed_host_bytes.checked_sub(early_live).ok_or_else(|| {
        err(
            ErrorCode::AllocationFailed,
            "plan_config_bytes",
            format!(
                "early live payload {early_live} (material {early_material_bytes} + dataset path \
                 {dataset_path_bytes} + load config {load_cfg_bytes}) exceeds host budget \
                 {allowed_host_bytes}"
            ),
        )
    })?;

    let mut prepared = prepare_configured_native_input(
        &dataset,
        load_cfg,
        &material.effective,
        input_transform,
        cancel,
        host_for_input,
    )?;
    let output_directory = output_directory(&dataset, &material.effective);
    drop(dataset);
    if let Some(index) = diagnostic_eval_index {
        validate_diagnostic_eval_index(&prepared, index)?;
    }
    if !material.effective.init_ply.is_empty() {
        prepared.bind_init_ply(
            Path::new(&material.effective.init_ply),
            usize::MAX,
            host_for_input,
            cancel,
        )?;
    }

    let prepared_input_bytes = prepared.retained_owned_payload_bytes(cancel)?;
    let host_after_input = host_for_input
        .checked_sub(prepared_input_bytes)
        .ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "prepared_input_bytes",
                format!(
                    "prepared input {prepared_input_bytes} exceeds host remainder {host_for_input} \
                     after pre-plan material"
                ),
            )
        })?;
    let host_after_material = host_after_input;
    admit_colmap_input_defaults(&prepared, input_defaults, cancel, host_after_material)?;
    admit_prepared_auxiliary_inputs(&prepared, &material.effective, cancel, host_after_material)?;

    let batch = resolve_native_train_batch_size(
        prepared.dataset(),
        &material.effective,
        host_after_material,
        cancel,
    )?
    .min(prepared.dataset().split.train.len());
    admit_configured_native_refinement_batch(&material.effective, batch)?;
    let mut early_setup = NativeOwnerSetupBounds::for_prepared(
        &prepared,
        &material.effective,
        batch,
        NATIVE_OWNER_SETUP_TRACE_SINK_CAPACITY,
    )?
    .with_prepared_input(prepared_input_bytes)?
    .with_plan_config_bytes(early_material_bytes)?;
    {
        let mut retained = 0u64;
        let mut staging = 0u64;
        if spirula_train::appearance_enabled(&material.effective) {
            let app = spirula_train::native_default_appearance_setup_parts(
                &material.effective,
                prepared.dataset(),
            )?;
            retained = retained.saturating_add(app.retained_bytes);
            staging = staging.saturating_add(app.step_staging_bytes);
        }
        if spirula_train::depth_supervision_enabled(&material.effective) {
            let depth = spirula_train::native_depth_geometry_setup_parts(
                &material.effective,
                prepared.dataset(),
            )?;
            retained = retained.saturating_add(depth.retained_bytes);
            staging = staging.saturating_add(depth.step_staging_bytes);
        }
        if spirula_train::normal_supervision_enabled(&material.effective) {
            let normal = spirula_train::native_normal_geometry_setup_parts(
                &material.effective,
                prepared.dataset(),
            )?;
            retained = retained.saturating_add(normal.retained_bytes);
            staging = staging.saturating_add(normal.step_staging_bytes);
        }
        if retained > 0 || staging > 0 {
            early_setup = early_setup.with_appearance_setup(retained, staging)?;
        }
    }
    early_setup.admit(allowed_host_bytes)?;
    prepared.bind_geometry_supervision(&material.effective, cancel)?;
    cancel.check()?;
    Ok(ConfiguredInput {
        input_transform,
        material,
        prepared,
        loader,
        output_directory,
        run_iterations,
        batch,
        prepared_input_bytes,
        host_after_material,
        early_setup,
    })
}

/// Materialize effective config, validate overrides, admit formal executable
/// options, prepare from mapped [`ColmapLoadConfig`], run a two-phase setup
/// admission (early live material reject, then measured plan/config after GPU
/// capability), emit one [`NativeOwnerBridgeEvent::SetupAdmitted`], then bridge.
pub fn run_configured_native_train(
    request: ConfiguredNativeTrainRequest,
    cancel: &CancelToken,
    mut on_event: impl FnMut(&NativeOwnerBridgeEvent),
) -> Result<ConfiguredNativeTrainReport, DomainError> {
    let budgets = request.budgets;
    let diagnostic_eval_index = request.diagnostic_eval_index;
    let allowed_host_bytes = budgets.max_host_bytes;
    let allowed_device_bytes = budgets.max_gpu_bytes;
    let ConfiguredInput {
        input_transform,
        material,
        prepared,
        loader,
        output_directory,
        run_iterations,
        batch,
        prepared_input_bytes,
        host_after_material,
        early_setup,
    } = prepare_configured_input(request, cancel)?;
    let context = GpuContext::open(&CapabilityRequest::diagnose_default()).map_err(|e| {
        err(
            ErrorCode::NoAdapter,
            "gpu",
            format!("GPU open failed during configured native train plan admission: {e:?}"),
        )
    })?;
    cancel.check()?;
    let report = context.report().ok_or_else(|| {
        err(
            ErrorCode::NoAdapter,
            "gpu",
            "GPU context has no device capability report",
        )
    })?;
    let gpu = GpuCapabilitySnapshot::from_device_report(report);
    if gpu.is_synthetic_host_test() {
        return Err(err(
            ErrorCode::NoAdapter,
            "gpu",
            "synthetic host_test capability is not admitted for configured native train",
        ));
    }

    let MaterializedConfig {
        mut effective,
        preset,
        unknown_fields,
    } = material;
    let mut summary = dataset_summary_from_prepared(&prepared);
    summary.point_count = early_setup.source_count as u64;
    let plan = resolve_plan_for_effective(
        effective.clone(),
        preset,
        unknown_fields,
        summary,
        gpu,
        host_after_material,
        cancel,
    )?;
    if plan.resolved.iterations != run_iterations {
        return Err(err(
            ErrorCode::IntegrityMismatch,
            "num_iterations",
            format!(
                "plan iterations {} differ from effective run length {run_iterations}",
                plan.resolved.iterations
            ),
        ));
    }
    drop(context);

    let owner_config = effective.clone();
    let plan_config_bytes = native_owner_plan_config_payload_bytes(
        &plan,
        &owner_config,
        &prepared.identity().digest,
        cancel,
    )?;
    let outer_config_bytes = effective.retained_owned_payload_bytes(cancel)?;
    let host_for_owner_setup = allowed_host_bytes
        .checked_sub(outer_config_bytes)
        .ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "outer_config_bytes",
                format!(
                    "outer effective_config clone {outer_config_bytes} exceeds host budget \
                     {allowed_host_bytes}"
                ),
            )
        })?;
    let mut setup = NativeOwnerSetupBounds::for_prepared(
        &prepared,
        &effective,
        batch,
        NATIVE_OWNER_SETUP_TRACE_SINK_CAPACITY,
    )?
    .with_prepared_input(prepared_input_bytes)?
    .with_plan_config_bytes(plan_config_bytes)?;
    {
        let mut retained = 0u64;
        let mut staging = 0u64;
        if spirula_train::appearance_enabled(&effective) {
            let app = spirula_train::native_default_appearance_setup_parts(
                &effective,
                prepared.dataset(),
            )?;
            retained = retained.saturating_add(app.retained_bytes);
            staging = staging.saturating_add(app.step_staging_bytes);
        }
        if spirula_train::depth_supervision_enabled(&effective) {
            let depth =
                spirula_train::native_depth_geometry_setup_parts(&effective, prepared.dataset())?;
            retained = retained.saturating_add(depth.retained_bytes);
            staging = staging.saturating_add(depth.step_staging_bytes);
        }
        if spirula_train::normal_supervision_enabled(&effective) {
            let normal =
                spirula_train::native_normal_geometry_setup_parts(&effective, prepared.dataset())?;
            retained = retained.saturating_add(normal.retained_bytes);
            staging = staging.saturating_add(normal.step_staging_bytes);
        }
        if retained > 0 || staging > 0 {
            setup = setup.with_appearance_setup(retained, staging)?;
        }
    }
    setup.admit(host_for_owner_setup)?;
    let integrity = spirula_train::native_owner_plan_integrity_scratch_bytes(&plan, cancel)?;
    let integrity_budget = host_for_owner_setup
        .checked_sub(prepared_input_bytes)
        .and_then(|v| v.checked_sub(plan_config_bytes))
        .ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "plan_transient_bytes",
                "no plan integrity host remainder",
            )
        })?;
    if integrity > integrity_budget {
        return Err(err(
            ErrorCode::AllocationFailed,
            "plan_transient_bytes",
            format!(
                "plan integrity scratch {integrity} exceeds host remainder {integrity_budget} after prepared input {prepared_input_bytes}, plan/config {plan_config_bytes} and outer config {outer_config_bytes}"
            ),
        ));
    }
    on_event(&NativeOwnerBridgeEvent::SetupAdmitted {
        setup_peak_bytes: setup.setup_peak_bytes,
        allowed_host_bytes,
        allowed_device_bytes,
        prepared_input_bytes: setup.prepared_input_bytes,
        plan_config_bytes: setup.plan_config_bytes,
        outer_config_bytes,
        model_initialization_peak_bytes: setup.model_initialization_peak_bytes,
        model_retained_bytes: setup.model_retained_bytes,
        optimizer_retained_bytes: setup.optimizer_retained_bytes,
        lifecycle_retained_bytes: setup.lifecycle_retained_bytes,
        sampler_peak_bytes: setup.sampler_peak_bytes,
        trace_sink_bytes: setup.trace_sink_bytes,
        level1_packed_retained_bytes: setup.level1_packed_retained_bytes,
        level1_packed_candidate_bytes: setup.level1_packed_candidate_bytes,
        level1_packed_peak_bytes: setup.level1_packed_peak_bytes,
        fp32_full_capacity_buffers_retained: setup.fp32_full_capacity_buffers_retained,
        logical_cap_max: setup.logical_cap_max as u64,
        allocated_capacity: setup.allocated_capacity as u64,
        growth_disabled_q1_physical_fit: setup.growth_disabled_q1_physical_fit,
    });

    let mut bridge_budgets = budgets;
    bridge_budgets.max_host_bytes = host_for_owner_setup;
    let bridge_request = NativeOwnerBridgeRequest {
        plan,
        prepared,
        config: owner_config,
        max_steps: run_iterations,
        budgets: bridge_budgets,
        loader,
    };
    let bridge = run_native_owner_bridge_with_artifacts(
        bridge_request,
        NativeOwnerBridgeMode::Gpu,
        diagnostic_eval_index,
        &output_directory,
        cancel,
        &mut on_event,
    )?;
    let proj_bwd_optim = resolve_proj_bwd_optim_execution(&effective);
    match input_transform {
        ColmapInputTransform::ExifApply => {
            effective.exif_orientation.clear();
            effective.exif_orientation.push_str("apply");
        }
        ColmapInputTransform::FixedResolution(divisor) => {
            effective.train_resolution_divisor = divisor;
        }
        ColmapInputTransform::None => {}
    }
    Ok(ConfiguredNativeTrainReport {
        effective_config: effective,
        setup_admission: setup,
        outer_config_bytes,
        allowed_host_bytes,
        allowed_device_bytes,
        proj_bwd_optim,
        bridge,
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum ColmapInputTransform {
    None,
    ExifApply,
    FixedResolution(f32),
}

fn prepare_configured_native_input(
    dataset: &Path,
    mut load_cfg: ColmapLoadConfig,
    config: &TrainConfig,
    transform: ColmapInputTransform,
    cancel: &CancelToken,
    host_budget: u64,
) -> Result<PreparedDataset, DomainError> {
    cancel.check()?;
    admit_explicit_seed_path(dataset, &config.seed_pointcloud)?;
    if transform == ColmapInputTransform::ExifApply {
        load_cfg.fit_to_image = false;
    }
    let (prepared, _) = prepare_native_owner_dataset_with_load_budgeted(
        dataset,
        load_cfg,
        None,
        Some(config),
        cancel,
        host_budget,
    )?;
    let allowance = |prepared: &PreparedDataset| {
        host_budget
            .checked_sub(prepared.retained_owned_payload_bytes(cancel)?)
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "input_metadata_bytes",
                    "no host budget remains for image metadata after preparing input",
                )
            })
    };
    let mut prepared = match transform {
        ColmapInputTransform::ExifApply => {
            let remaining = allowance(&prepared)?;
            prepared.with_colmap_exif_apply(cancel, remaining)?
        }
        ColmapInputTransform::FixedResolution(divisor) => {
            let remaining = allowance(&prepared)?;
            prepared.with_colmap_fixed_resolution(
                divisor,
                &config.downscale_rounding_mode,
                cancel,
                remaining,
            )?
        }
        ColmapInputTransform::None => prepared,
    };
    if config.load_masks {
        let remaining = allowance(&prepared)?;
        prepared.bind_colmap_masks(config, cancel, remaining)?;
    }
    Ok(prepared)
}

fn resolve_colmap_input_transform(
    config: &mut TrainConfig,
) -> Result<ColmapInputTransform, DomainError> {
    let divisor = config.train_resolution_divisor;
    let exif_apply = config.exif_orientation == "apply";
    let incompatible = config.progressive_resolution
        || spirula_train::depth_supervision_enabled(config)
        || spirula_train::normal_supervision_enabled(config);
    if !matches!(divisor, 0.0 | 1.0) {
        if !divisor.is_finite() || divisor <= 1.0 {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "train_resolution_divisor",
                "expected 0, 1, or a finite divisor greater than one",
            ));
        }
        if exif_apply || incompatible {
            return Err(err(
                ErrorCode::UnimplementedOption,
                "train_resolution_divisor",
                "fixed COLMAP resize is unsupported with EXIF apply, progressive resolution, depth or normal supervision",
            ));
        }
        config.train_resolution_divisor = 1.0;
        return Ok(ColmapInputTransform::FixedResolution(divisor));
    }
    if !exif_apply {
        return Ok(ColmapInputTransform::None);
    }
    if incompatible {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "exif_orientation",
            "COLMAP EXIF apply requires fixed resolution without depth or normal supervision",
        ));
    }
    config.exif_orientation.clear();
    config.exif_orientation.push_str("none");
    Ok(ColmapInputTransform::ExifApply)
}

fn admit_explicit_seed_path(dataset: &Path, seed: &str) -> Result<(), DomainError> {
    if matches!(seed, "" | "sparse") {
        return Ok(());
    }
    let dense = dataset.join("dense");
    let Ok(dense) = std::fs::canonicalize(dense) else {
        return Ok(());
    };
    let seed = dataset.join(seed);
    let current = dense.join("roma.ply");
    let generations = std::fs::canonicalize(dense.join("generations")).ok();
    let is_managed_name = |path: &Path| {
        if path.file_name().is_none_or(|name| name != "roma.ply") {
            return false;
        }
        let Some(parent) = path.parent() else {
            return false;
        };
        if std::fs::canonicalize(parent).is_ok_and(|parent| parent == dense) {
            return true;
        }
        let valid_generation = parent.file_name().is_some_and(|name| {
            name.as_encoded_bytes()
                .iter()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
        });
        valid_generation
            && generations.as_ref().is_some_and(|generations| {
                parent
                    .parent()
                    .and_then(|parent| std::fs::canonicalize(parent).ok())
                    .is_some_and(|parent| parent == *generations)
            })
    };
    let managed = is_managed_name(&seed)
        || std::fs::canonicalize(&seed).is_ok_and(|resolved| {
            is_managed_name(&resolved)
                || std::fs::canonicalize(&current).is_ok_and(|current| resolved == current)
        });
    #[cfg(unix)]
    let managed = managed || {
        use std::os::unix::fs::MetadataExt;
        std::fs::metadata(&seed)
            .ok()
            .zip(std::fs::metadata(&current).ok())
            .is_some_and(|(seed, current)| {
                seed.dev() == current.dev() && seed.ino() == current.ino()
            })
    };
    if managed {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "seed_pointcloud",
            "managed dense seed manifests and generation resolution are unsupported",
        ));
    }
    Ok(())
}

fn canonicalize_input_defaults(config: &mut TrainConfig) -> ColmapInputDefaults {
    let mut unresolved_color = false;
    if config.image_color_gamut.is_empty() || config.image_color_gamut == "none" {
        unresolved_color = true;
        config.image_color_gamut = "Rec.709".into();
    }
    if config.splat_color_gamut.is_empty() || config.splat_color_gamut == "none" {
        unresolved_color = true;
        config.splat_color_gamut = config.image_color_gamut.clone();
    }
    if config.image_color_is_linear.is_none() {
        unresolved_color = true;
        config.image_color_is_linear = Some(false);
    }
    if config.splat_color_is_linear.is_none() {
        unresolved_color = true;
        config.splat_color_is_linear = config.image_color_is_linear;
    }
    let defaults = ColmapInputDefaults {
        jpeg_color: unresolved_color,
        exif_orient: config.exif_orientation == "orient",
        spherical_warp: config.warp_spherical_to_pinhole,
    };
    if defaults.exif_orient {
        config.exif_orientation = "none".into();
    }
    config.warp_spherical_to_pinhole = false;
    defaults
}

fn output_directory(dataset: &Path, config: &TrainConfig) -> PathBuf {
    let prefix = Path::new(&config.output_dir_prefix);
    if !config.output_dir_name.is_empty() {
        return prefix.join(&config.output_dir_name);
    }
    let mut name = dataset
        .file_stem()
        .unwrap_or(std::ffi::OsStr::new("train"))
        .to_owned();
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    name.push(format!("_{stamp}-{}", std::process::id()));
    prefix.join(name)
}

fn material_pre_plan_payload_bytes(
    material: &MaterializedConfig,
    cancel: &CancelToken,
) -> Result<u64, DomainError> {
    cancel.check()?;
    let shell_extra = size_of::<MaterializedConfig>()
        .checked_sub(size_of::<TrainConfig>())
        .ok_or_else(|| {
            err(
                ErrorCode::Internal,
                "plan_config_bytes",
                "MaterializedConfig smaller than TrainConfig",
            )
        })?;
    let config = material.effective.retained_owned_payload_bytes(cancel)?;
    let unknown = unknown_fields_backing_bytes(&material.unknown_fields, cancel)?;
    let preset = string_capacity_bytes(&material.preset)?;
    u64::try_from(shell_extra)
        .ok()
        .and_then(|extra| config.checked_add(extra))
        .and_then(|v| v.checked_add(unknown))
        .and_then(|v| v.checked_add(preset))
        .ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "plan_config_bytes",
                "pre-plan material payload overflow",
            )
        })
}

struct MaterializedConfig {
    effective: TrainConfig,
    /// Preset selected before expand (provenance for plan field consumers).
    preset: String,
    unknown_fields: Vec<UnknownField>,
}

fn configured_loader(seed: Option<u64>) -> BoundedLoaderConfig {
    BoundedLoaderConfig {
        seed: seed.unwrap_or(42),
        ..Default::default()
    }
}

fn validate_request_overrides(request: &ConfiguredNativeTrainRequest) -> Result<(), DomainError> {
    if let Some(0) = request.seed {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "seed",
            "seed must be positive",
        ));
    }
    if let Some(steps) = request.steps
        && steps == 0
    {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "steps",
            "steps must be positive",
        ));
    }
    if let Some(mode) = request.eval_mode.as_deref() {
        match mode {
            "all" | "fraction" | "interval" | "filename" => {}
            other => {
                return Err(err(
                    ErrorCode::InvalidArgument,
                    "eval_mode",
                    format!("unknown eval_mode '{other}'"),
                ));
            }
        }
    }
    if let Some(interval) = request.eval_interval {
        if interval <= 0 {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "eval_interval",
                "eval_interval must be positive",
            ));
        }
        if let Some(mode) = request.eval_mode.as_deref()
            && mode != "interval"
        {
            return Err(err(
                ErrorCode::InvalidArgument,
                "eval_interval",
                "--eval-interval requires --eval-mode interval (or a config with eval_mode=interval)",
            ));
        }
    }
    Ok(())
}

fn validate_diagnostic_eval_index(
    prepared: &PreparedDataset,
    index: usize,
) -> Result<(), DomainError> {
    let dataset = prepared.dataset();
    if index >= dataset.frames.len() {
        return Err(err(
            ErrorCode::InvalidArgument,
            "diagnostic_eval_index",
            "held-out index out of range",
        ));
    }
    let in_eval = dataset.split.eval.contains(&index);
    let in_train = dataset.split.train.contains(&index);
    if in_eval && !in_train {
        Ok(())
    } else {
        Err(err(
            ErrorCode::InvalidArgument,
            "diagnostic_eval_index",
            "fixed-view index must belong exclusively to held-out eval split",
        ))
    }
}

fn validate_effective_eval(
    effective: &TrainConfig,
    request: &ConfiguredNativeTrainRequest,
) -> Result<(), DomainError> {
    if request.eval_interval.is_some() && effective.eval_mode != "interval" {
        return Err(err(
            ErrorCode::InvalidArgument,
            "eval_interval",
            "--eval-interval requires eval_mode=interval from CLI or config",
        ));
    }
    if effective.eval_mode == "interval" && effective.eval_interval <= 0 {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "eval_interval",
            "eval_interval must be positive when eval_mode=interval",
        ));
    }
    match effective.eval_mode.as_str() {
        "all" | "fraction" | "interval" | "filename" => Ok(()),
        other => Err(err(
            ErrorCode::InvalidArgument,
            "eval_mode",
            format!("unknown eval_mode '{other}'"),
        )),
    }
}

#[cfg(test)]
fn materialize_configured_train_config(
    request: &ConfiguredNativeTrainRequest,
    cancel: &CancelToken,
) -> Result<MaterializedConfig, DomainError> {
    materialize_configured_train_config_budgeted(request, request.budgets.max_host_bytes, cancel)
}

fn explicit_catalog_string_bytes(
    explicit: &BTreeSet<String>,
    cancel: &CancelToken,
) -> Result<u64, DomainError> {
    cancel.check()?;
    let mut total = (explicit.len() as u64)
        .checked_mul(size_of::<String>() as u64)
        .ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "plan_config_bytes",
                "explicit catalog shell overflow",
            )
        })?;
    for key in explicit {
        cancel.check()?;
        total = total.checked_add(key.capacity() as u64).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "plan_config_bytes",
                "explicit catalog string overflow",
            )
        })?;
    }
    cancel.check()?;
    Ok(total)
}

fn materialize_configured_train_config_budgeted(
    request: &ConfiguredNativeTrainRequest,
    file_budget_bytes: u64,
    cancel: &CancelToken,
) -> Result<MaterializedConfig, DomainError> {
    let mut file_budget = file_budget_bytes;
    if let Some(mode) = &request.eval_mode {
        file_budget = file_budget
            .checked_sub(mode.capacity() as u64)
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "plan_config_bytes",
                    "CLI eval-mode backing exceeds host budget",
                )
            })?;
    }
    if let Some(path) = request.config_path.as_ref() {
        file_budget = file_budget
            .checked_sub(path.capacity() as u64)
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "plan_config_bytes",
                    "config path backing exceeds host budget",
                )
            })?;
    }
    let (mut config, mut explicit, unknown_fields, preset) =
        if let Some(path) = request.config_path.as_ref() {
            let loaded = load_train_config_budgeted_cancel(path, file_budget, cancel)?;
            let (config, mut unknown, explicit) =
                loaded.into_training_parts_budgeted(file_budget, cancel)?;
            let preset = take_preset_unknown(&mut unknown).unwrap_or_else(|| "3dgs".into());
            (config, explicit, unknown, preset)
        } else {
            let need = spirula_core::train_config_default_owned_payload_bytes(cancel)?
                .checked_add("3dgs".len() as u64)
                .ok_or_else(|| {
                    err(
                        ErrorCode::AllocationFailed,
                        "plan_config_bytes",
                        "default config payload overflow",
                    )
                })?;
            if need > file_budget {
                return Err(err(
                    ErrorCode::AllocationFailed,
                    "plan_config_bytes",
                    format!("default config payload {need} exceeds host remainder {file_budget}"),
                ));
            }
            (
                TrainConfig::default(),
                BTreeSet::new(),
                Vec::new(),
                "3dgs".into(),
            )
        };

    let explicit_live = explicit_catalog_string_bytes(&explicit, cancel)?;
    let mut override_peak = config
        .retained_owned_payload_bytes(cancel)?
        .checked_add(unknown_fields_backing_bytes(&unknown_fields, cancel)?)
        .and_then(|v| v.checked_add(explicit_live))
        .and_then(|v| v.checked_add(preset.capacity() as u64))
        .ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "plan_config_bytes",
                "CLI override live payload overflow",
            )
        })?;
    for (active, key) in [
        (request.steps.is_some(), "num_iterations"),
        (request.eval_mode.is_some(), "eval_mode"),
        (request.eval_interval.is_some(), "eval_interval"),
    ] {
        if active && !explicit.contains(key) {
            override_peak = override_peak
                .checked_add((size_of::<String>() + key.len()) as u64)
                .ok_or_else(|| {
                    err(
                        ErrorCode::AllocationFailed,
                        "plan_config_bytes",
                        "CLI explicit key overflow",
                    )
                })?;
        }
    }
    if let Some(mode) = &request.eval_mode {
        override_peak = override_peak
            .checked_add(mode.len() as u64)
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "plan_config_bytes",
                    "CLI eval-mode copy overflow",
                )
            })?;
    }
    if override_peak > file_budget {
        return Err(err(
            ErrorCode::AllocationFailed,
            "plan_config_bytes",
            format!("CLI override peak {override_peak} exceeds host remainder {file_budget}"),
        ));
    }
    apply_cli_overrides(
        &mut config,
        &mut explicit,
        request.steps,
        request.eval_mode.as_deref(),
        request.eval_interval,
    )?;
    let explicit_strings = explicit_catalog_string_bytes(&explicit, cancel)?;
    let external = explicit_strings
        .checked_add(spirula_core::unknown_fields_backing_bytes(
            &unknown_fields,
            cancel,
        )?)
        .and_then(|v| v.checked_add(preset.capacity() as u64))
        .ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "plan_config_bytes",
                "strategy external payload overflow",
            )
        })?;
    let strategy_budget = file_budget.checked_sub(external).ok_or_else(|| {
        err(
            ErrorCode::AllocationFailed,
            "plan_config_bytes",
            format!("strategy external payload {external} exceeds host remainder {file_budget}"),
        )
    })?;
    let effective =
        expand_train_config_budgeted(config, &preset, &explicit, strategy_budget, cancel)?;
    Ok(MaterializedConfig {
        effective,
        preset,
        unknown_fields,
    })
}

fn apply_cli_overrides(
    config: &mut TrainConfig,
    explicit: &mut BTreeSet<String>,
    steps: Option<u64>,
    eval_mode: Option<&str>,
    eval_interval: Option<i32>,
) -> Result<(), DomainError> {
    if let Some(steps) = steps {
        let iterations = i32::try_from(steps).map_err(|_| {
            err(
                ErrorCode::ValueOutOfRange,
                "steps",
                "steps exceeds i32 range",
            )
        })?;
        config.num_iterations = iterations;
        explicit.insert("num_iterations".into());
    }
    if let Some(mode) = eval_mode {
        config.eval_mode = mode.to_owned();
        explicit.insert("eval_mode".into());
    }
    if let Some(interval) = eval_interval {
        config.eval_interval = interval;
        explicit.insert("eval_interval".into());
    }
    Ok(())
}

/// Committed run length: `num_iterations` / plan.resolved.iterations.
///
/// LR horizon remains `config.max_steps.unwrap_or(num_iterations)` (native
/// step schedule / plan resolve). CLI `--steps` only overrides num_iterations.
fn resolve_run_iterations(config: &TrainConfig) -> Result<u64, DomainError> {
    if config.num_iterations <= 0 {
        return Err(err(
            ErrorCode::ValueOutOfRange,
            "num_iterations",
            "effective config has no positive run length; pass --steps or set num_iterations",
        ));
    }
    Ok(config.num_iterations as u64)
}

fn resolve_plan_for_effective(
    effective: TrainConfig,
    preset: String,
    unknown_fields: Vec<UnknownField>,
    dataset: DatasetSummary,
    gpu: GpuCapabilitySnapshot,
    host_budget_bytes: u64,
    cancel: &CancelToken,
) -> Result<spirula_train::TrainPlan, DomainError> {
    let mut request = TrainPlanRequest::new(effective, dataset, Some(gpu));
    request.preset = preset;
    request.unknown_fields = unknown_fields;
    request.materialize_strategy = false;
    request = request.with_production_gpu_guard();
    resolve_train_plan_budgeted(&request, host_budget_bytes, cancel)
}

fn take_preset_unknown(fields: &mut Vec<UnknownField>) -> Option<String> {
    let index = fields.iter().position(|field| field.name == "preset")?;
    let raw = fields.remove(index).raw;
    let value = parse_json(&raw).ok()?;
    match value.kind {
        JsonKind::String(text) => Some(text),
        _ => Some("__invalid_preset_type__".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_owner_bridge::{
        prepare_native_owner_dataset_with_load, prepare_native_owner_dataset_with_load_budgeted,
    };
    use spirula_core::ErrorCode;
    use spirula_io::{
        MaskPartition, MaskRow, PREPARE_HASH_SCRATCH_BYTES, PreparedDataset, TempHarness,
        admit_absent_auxiliary_inputs,
    };

    fn min_materialize_file_budget(
        request: &ConfiguredNativeTrainRequest,
        cancel: &CancelToken,
    ) -> u64 {
        let path_bytes = request.dataset.capacity() as u64;
        let mut lo = 1u64;
        let mut hi = 1u64 << 20;
        while materialize_configured_train_config_budgeted(request, hi, cancel).is_err() {
            hi = hi.saturating_mul(2);
            assert!(hi < 1u64 << 26, "materialize budget search overflow");
        }
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if materialize_configured_train_config_budgeted(request, mid, cancel).is_ok() {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        lo.saturating_add(path_bytes)
    }

    fn supported_json() -> &'static str {
        r#"{
  "schema_version": 1,
  "preset": "3dgs",
  "quality": "medium",
  "quantization_level": 0,
  "use_fused_proj_bwd_optim": false,
  "progressive_resolution": false,
  "progressive_splat_budget": false,
  "use_ppisp": false,
  "use_bilateral_grid": false,
  "use_bilateral_grid_for_geometry": false,
  "load_masks": true,
  "load_depths": true,
  "load_normals": true,
  "warp_to_pinhole": false,
  "warp_spherical_to_pinhole": false,
  "exif_orientation": "none",
  "image_color_gamut": "Rec.709",
  "image_color_is_linear": false,
  "splat_color_gamut": "Rec.709",
  "splat_color_is_linear": false,
  "background_mode": "color",
  "background_color": [0.0, 0.0, 0.0],
  "background_match_luminance": false,
  "noise_lr": 0.0,
  "noise_lr_final": 0.0,
  "refine_every": 0,
  "max_screen_size_clip_hardness": 1.0,
  "max_world_size": Infinity,
  "sh_degree": 2,
  "cap_max": 64,
  "min_init_fraction": 0.0,
  "preallocate_splat_tensors": true,
  "use_per_splat_bias_correction": true,
  "num_iterations": 2,
  "max_steps": 30000,
  "scale_init": 0.3,
  "steps_per_save": 0,
  "eval_mode": "all"
}"#
    }

    fn request_with_config(path: PathBuf) -> ConfiguredNativeTrainRequest {
        ConfiguredNativeTrainRequest {
            dataset: PathBuf::new(),
            config_path: Some(path),
            steps: Some(2),
            seed: None,
            eval_mode: None,
            eval_interval: None,
            diagnostic_eval_index: None,
            budgets: NativeModelOwnerBudgets::default(),
        }
    }

    #[test]
    fn configured_seed_pointcloud_reaches_cpu_initializer_and_prepared_identity() {
        let fixture =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
        let temp = TempHarness::new().unwrap();
        let dataset = temp.path();
        for file in [
            "cameras.txt",
            "images.txt",
            "points3D.txt",
            "images/tiny.png",
        ] {
            std::fs::copy(fixture.join(file), temp.prepare_file(file).unwrap()).unwrap();
        }
        let seed = dataset.join("lidar.ply");
        let ply = "ply\nformat ascii 1.0\nelement vertex 4\n\
                   property double x\nproperty double y\nproperty double z\n\
                   property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n\
                   3 4 5 10 20 30\n5 4 5 40 50 60\n3 6 5 70 80 90\n5 6 5 100 110 120\n";
        std::fs::write(&seed, ply).unwrap();
        let config_path = dataset.join("train.json");
        std::fs::write(
            &config_path,
            supported_json().replace(
                "\"schema_version\": 1,",
                "\"schema_version\": 1, \"seed_pointcloud\": \"lidar.ply\", \
                 \"data_format\": \"colmap\", \"scene_center\": \"point-mean\", \
                 \"relative_scale\": 2.0, \"random_init\": \"auto\", \
                 \"point_color_gamut\": \"Rec.709\", \"point_color_is_linear\": false,",
            ),
        )
        .unwrap();
        let cancel = CancelToken::new();
        let material =
            materialize_configured_train_config(&request_with_config(config_path), &cancel)
                .unwrap();
        let prepare = |config: &TrainConfig| {
            admit_formal_configured_native_train(config, 2).unwrap();
            prepare_configured_native_input(
                dataset,
                ColmapLoadConfig::try_from_train_config(config).unwrap(),
                config,
                ColmapInputTransform::None,
                &cancel,
                16 << 20,
            )
            .unwrap()
        };
        let config = material.effective;
        let prepared = prepare(&config);
        let mut absolute = config.clone();
        absolute.seed_pointcloud = seed.to_str().unwrap().into();
        assert_eq!(prepared.identity(), prepare(&absolute).identity());
        let mut sparse = config.clone();
        sparse.seed_pointcloud = "sparse".into();
        assert_ne!(prepared.identity(), prepare(&sparse).identity());
        sparse.seed_pointcloud.clear();
        let default_seed = prepare(&sparse);
        sparse.seed_pointcloud = "sparse".into();
        assert_eq!(default_seed.identity(), prepare(&sparse).identity());
        assert_eq!(prepared.dataset().center, [4.0, 5.0, 5.0]);
        let mut request = TrainPlanRequest::new(
            config.clone(),
            dataset_summary_from_prepared(&prepared),
            Some(GpuCapabilitySnapshot::host_test()),
        );
        request.materialize_strategy = false;
        request.preset = material.preset;
        request.unknown_fields = material.unknown_fields;
        let plan = resolve_train_plan_budgeted(&request, 16 << 20, &cancel).unwrap();
        let initialized = spirula_train::native_production_initialize(
            &plan,
            &config,
            &prepared,
            16 << 20,
            &cancel,
        )
        .unwrap();
        assert_eq!(initialized.identity().source_count, 4);
        let tensors = initialized.model().tensors();
        assert_eq!(tensors.means[0].as_slice(), &[-2.0, -2.0, 0.0]);
        assert_eq!(tensors.means[3].as_slice(), &[2.0, 2.0, 0.0]);
        let dc = [10_u8, 20, 30].map(|value| (f32::from(value) / 255.0 - 0.5) / 0.282_094_8);
        for (actual, expected) in tensors.features_dc[0].iter().zip(dc) {
            assert!((actual - expected).abs() < 1e-6);
        }
        let replacement = ply.replace("10 20 30", "11 20 30");
        assert_eq!(replacement.len(), ply.len());
        std::fs::write(seed, replacement).unwrap();
        assert_ne!(prepared.identity(), prepare(&config).identity());
    }

    #[test]
    fn configured_seed_pointcloud_rejects_managed_dense_paths_before_gpu() {
        let temp = TempHarness::new().unwrap();
        let config = temp.path().join("train.json");
        let current = temp.prepare_file("dense/roma.ply").unwrap();
        std::fs::write(&current, b"not a verified dense artifact").unwrap();
        let generation = temp
            .prepare_file("dense/generations/old-1/roma.ply")
            .unwrap();
        std::fs::copy(&current, &generation).unwrap();
        for seed in ["dense/roma.ply", "dense/generations/old-1/roma.ply"] {
            std::fs::write(
                &config,
                supported_json().replace(
                    "\"schema_version\": 1,",
                    &format!("\"schema_version\": 1, \"seed_pointcloud\": \"{seed}\","),
                ),
            )
            .unwrap();
            let mut request = request_with_config(config.clone());
            request.dataset = temp.path().to_path_buf();
            let error = run_configured_native_train(request, &CancelToken::new(), |_| {
                panic!("invalid seed emitted an event before admission")
            })
            .unwrap_err();
            assert_eq!(error.code(), ErrorCode::UnimplementedOption);
            assert_eq!(
                error.context_value(ContextKey::Field),
                Some("seed_pointcloud")
            );
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&generation, temp.path().join("linked.ply")).unwrap();
            std::fs::hard_link(&current, temp.path().join("hard-linked.ply")).unwrap();
            for alias in ["linked.ply", "hard-linked.ply"] {
                assert_eq!(
                    admit_explicit_seed_path(temp.path(), alias)
                        .unwrap_err()
                        .code(),
                    ErrorCode::UnimplementedOption
                );
            }
        }
    }

    #[test]
    fn cli_steps_overrides_run_length_preserves_lr_horizon() {
        let h = TempHarness::new().unwrap();
        let path = h.path().join("horizon.json");
        std::fs::write(&path, supported_json()).unwrap();
        let mut request = request_with_config(path);
        request.steps = Some(2);
        let material = materialize_configured_train_config(&request, &CancelToken::new()).unwrap();
        assert_eq!(material.effective.num_iterations, 2);
        assert_eq!(material.effective.max_steps, Some(30_000));
        assert_eq!(resolve_run_iterations(&material.effective).unwrap(), 2);
        assert_eq!(material.preset, "3dgs");
        assert_eq!(material.effective.sh_degree, 2);
        assert_eq!(material.effective.cap_max, 64);
        assert!(material.effective.load_masks);
        assert!(material.effective.load_depths);
        assert!(material.effective.load_normals);
        admit_formal_configured_native_train(&material.effective, 2).unwrap();
    }

    #[test]
    fn tiny_prepare_admits_default_aux_flags_intact() {
        let tiny =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
        let h = TempHarness::new().unwrap();
        let cfg_path = h.path().join("supported.json");
        std::fs::write(&cfg_path, supported_json()).unwrap();
        let request = ConfiguredNativeTrainRequest {
            dataset: tiny,
            config_path: Some(cfg_path),
            steps: Some(1),
            seed: None,
            eval_mode: None,
            eval_interval: None,
            diagnostic_eval_index: None,
            budgets: NativeModelOwnerBudgets::default(),
        };
        let material = materialize_configured_train_config(&request, &CancelToken::new()).unwrap();
        admit_formal_configured_native_train(&material.effective, 1).unwrap();
        let load = ColmapLoadConfig::try_from_train_config(&material.effective).unwrap();
        let cancel = CancelToken::new();
        let (prepared, _) =
            prepare_native_owner_dataset_with_load(&request.dataset, load, None, &cancel).unwrap();
        let admitted = admit_absent_auxiliary_inputs(
            prepared.dataset(),
            &material.effective,
            &cancel,
            request.budgets.max_host_bytes,
        )
        .unwrap();
        assert!(admitted.load_masks && admitted.load_depths && admitted.load_normals);
        assert!(material.effective.load_masks);
        assert!(material.effective.load_depths);
        assert!(material.effective.load_normals);
        assert_eq!(admitted.load_masks, material.effective.load_masks);
        assert_eq!(admitted.load_depths, material.effective.load_depths);
        assert_eq!(admitted.load_normals, material.effective.load_normals);
    }

    #[test]
    fn valid_mask_sidecar_is_bound_by_configured_input() {
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        let tiny = fixtures.join("datasets/tiny-colmap");
        let temp = TempHarness::new().unwrap();
        let root = temp.path();
        for name in ["cameras.txt", "points3D.txt"] {
            std::fs::copy(tiny.join(name), root.join(name)).unwrap();
        }
        std::fs::write(
            root.join("images.txt"),
            "1 1 0 0 0 0 0 0 1 masked.png\n\n2 1 0 0 0 1 0 0 1 other.png\n\n",
        )
        .unwrap();
        for name in ["masked.png", "other.png"] {
            std::fs::copy(
                tiny.join("images/tiny.png"),
                temp.prepare_file(format!("images/{name}")).unwrap(),
            )
            .unwrap();
        }
        std::fs::copy(
            fixtures.join("images/mask_4x2.png"),
            temp.prepare_file("masks/masked_mask.png").unwrap(),
        )
        .unwrap();
        let cfg_path = root.join("supported.json");
        std::fs::write(&cfg_path, supported_json()).unwrap();
        let cancel = CancelToken::new();
        let request = request_with_config(cfg_path);
        let material = materialize_configured_train_config(&request, &cancel).unwrap();
        let budget = request.budgets.max_host_bytes;
        let prepare = |config: &TrainConfig| {
            admit_formal_configured_native_train(config, 2).unwrap();
            let prepared = prepare_configured_native_input(
                root,
                ColmapLoadConfig::try_from_train_config(config).unwrap(),
                config,
                ColmapInputTransform::None,
                &cancel,
                budget,
            )
            .unwrap();
            admit_prepared_auxiliary_inputs(&prepared, config, &cancel, budget).unwrap();
            prepared
        };
        let mut config = material.effective;
        let masked = prepare(&config);
        let masks = masked.colmap_masks().unwrap();
        let [masked_index, other_index] = masked.dataset().split.train.as_slice() else {
            panic!("expected both cameras in the training split");
        };
        let MaskRow::Binary {
            width,
            height,
            pixels,
        } = masks
            .read(*masked_index, MaskPartition::Training, budget, &cancel)
            .unwrap()
        else {
            panic!("expected a bound mask for masked.png");
        };
        assert_eq!((width, height, pixels.len()), (64, 48, 64 * 48));
        assert!(pixels.contains(&0) && pixels.contains(&1));
        assert_eq!(
            masks
                .read(*other_index, MaskPartition::Training, budget, &cancel)
                .unwrap(),
            MaskRow::AllValid
        );
        config.load_masks = false;
        let unmasked = prepare(&config);
        assert!(unmasked.colmap_masks().is_none());
        assert_ne!(masked.identity(), unmasked.identity());
    }

    #[test]
    fn malformed_mask_sidecar_rejects_before_setup_event() {
        let tiny =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
        let h = TempHarness::new().unwrap();
        let root = h.path();
        std::fs::create_dir_all(root.join("images")).unwrap();
        for name in ["cameras.txt", "images.txt", "points3D.txt"] {
            std::fs::copy(tiny.join(name), root.join(name)).unwrap();
        }
        std::fs::copy(tiny.join("images/tiny.png"), root.join("images/tiny.png")).unwrap();
        std::fs::create_dir_all(root.join("masks")).unwrap();
        std::fs::write(root.join("masks/tiny_mask.png"), b"sidecar").unwrap();
        let cfg_path = root.join("supported.json");
        std::fs::write(&cfg_path, supported_json()).unwrap();
        let request = ConfiguredNativeTrainRequest {
            dataset: root.to_path_buf(),
            config_path: Some(cfg_path),
            steps: Some(1),
            seed: None,
            eval_mode: None,
            eval_interval: None,
            diagnostic_eval_index: None,
            budgets: NativeModelOwnerBudgets::default(),
        };
        let mut saw_setup = false;
        let mut saw_started = false;
        let err = run_configured_native_train(request, &CancelToken::new(), |ev| {
            if matches!(ev, NativeOwnerBridgeEvent::SetupAdmitted { .. }) {
                saw_setup = true;
            }
            if matches!(ev, NativeOwnerBridgeEvent::Started { .. }) {
                saw_started = true;
            }
        })
        .unwrap_err();
        assert!(!saw_setup, "must reject before SetupAdmitted");
        assert!(!saw_started, "must reject before Started");
        assert_eq!(err.code(), ErrorCode::MalformedRecord);
        assert_eq!(err.context_value(ContextKey::Field), Some("load_masks"));
    }

    #[test]
    fn dataset_dir_fallback_aux_name_rejects_nested_mask_at_application_seam() {
        let tiny =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
        let h = TempHarness::new().unwrap();
        let root = h.path();
        std::fs::create_dir_all(root.join("images/nested")).unwrap();
        std::fs::copy(tiny.join("cameras.txt"), root.join("cameras.txt")).unwrap();
        std::fs::write(
            root.join("images.txt"),
            "1 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1 images/nested/frame.png\n\n",
        )
        .unwrap();
        std::fs::copy(tiny.join("points3D.txt"), root.join("points3D.txt")).unwrap();
        std::fs::copy(
            tiny.join("images/tiny.png"),
            root.join("images/nested/frame.png"),
        )
        .unwrap();
        std::fs::create_dir_all(root.join("masks/nested")).unwrap();
        std::fs::write(root.join("masks/nested/frame.png"), b"sidecar").unwrap();
        let cfg_path = root.join("supported.json");
        std::fs::write(&cfg_path, supported_json()).unwrap();
        let request = ConfiguredNativeTrainRequest {
            dataset: root.to_path_buf(),
            config_path: Some(cfg_path),
            steps: Some(1),
            seed: None,
            eval_mode: None,
            eval_interval: None,
            diagnostic_eval_index: None,
            budgets: NativeModelOwnerBudgets::default(),
        };
        let mut saw_setup = false;
        let err = run_configured_native_train(request, &CancelToken::new(), |ev| {
            if matches!(ev, NativeOwnerBridgeEvent::SetupAdmitted { .. }) {
                saw_setup = true;
            }
        })
        .unwrap_err();
        assert!(!saw_setup);
        assert_eq!(err.code(), ErrorCode::MalformedRecord, "{err:?}");
        assert_eq!(err.context_value(ContextKey::Field), Some("load_masks"));
        assert!(
            err.context_value(ContextKey::Path)
                .unwrap()
                .contains("masks/nested/frame.png")
        );
    }

    #[test]
    fn rgba_source_rejects_before_setup_even_with_load_masks_false() {
        let tiny =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
        let h = TempHarness::new().unwrap();
        let root = h.path();
        std::fs::create_dir_all(root.join("images")).unwrap();
        for name in ["cameras.txt", "images.txt", "points3D.txt"] {
            std::fs::copy(tiny.join(name), root.join(name)).unwrap();
        }
        std::fs::write(
            root.join("images/tiny.png"),
            [
                137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 2, 0, 0, 0,
                2, 8, 6, 0, 0, 0, 114, 182, 13, 36, 0, 0, 0, 20, 73, 68, 65, 84, 120, 156, 99, 96,
                100, 98, 110, 96, 97, 101, 251, 207, 0, 99, 0, 0, 21, 234, 3, 41, 165, 186, 10,
                230, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
            ],
        )
        .unwrap();
        let body = supported_json()
            .replace("\"load_masks\": true", "\"load_masks\": false")
            .replace("\"load_depths\": true", "\"load_depths\": false")
            .replace("\"load_normals\": true", "\"load_normals\": false");
        let cfg_path = root.join("supported.json");
        std::fs::write(&cfg_path, body).unwrap();
        let request = ConfiguredNativeTrainRequest {
            dataset: root.to_path_buf(),
            config_path: Some(cfg_path),
            steps: Some(1),
            seed: None,
            eval_mode: None,
            eval_interval: None,
            diagnostic_eval_index: None,
            budgets: NativeModelOwnerBudgets::default(),
        };
        let mut saw_setup = false;
        let err = run_configured_native_train(request, &CancelToken::new(), |ev| {
            if matches!(ev, NativeOwnerBridgeEvent::SetupAdmitted { .. }) {
                saw_setup = true;
            }
        })
        .unwrap_err();
        assert!(!saw_setup);
        assert_eq!(err.context_value(ContextKey::Field), Some("image_type"));
    }

    #[test]
    fn prepared_input_host_peak_rejects_before_setup_admitted() {
        let tiny =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
        let h = TempHarness::new().unwrap();
        let cfg_path = h.path().join("supported.json");
        std::fs::write(&cfg_path, supported_json()).unwrap();
        let material = materialize_configured_train_config(
            &ConfiguredNativeTrainRequest {
                dataset: tiny.clone(),
                config_path: Some(cfg_path.clone()),
                steps: Some(1),
                seed: None,
                eval_mode: None,
                eval_interval: None,
                diagnostic_eval_index: None,
                budgets: NativeModelOwnerBudgets::default(),
            },
            &CancelToken::new(),
        )
        .unwrap();
        let load = ColmapLoadConfig::try_from_train_config(&material.effective).unwrap();
        let cancel = CancelToken::new();
        let (prepared, _) =
            prepare_native_owner_dataset_with_load(&tiny, load, None, &cancel).unwrap();
        let batch = resolve_native_train_batch_size(
            prepared.dataset(),
            &material.effective,
            64 << 20,
            &cancel,
        )
        .unwrap()
        .min(prepared.dataset().split.train.len());
        let input = prepared.retained_owned_payload_bytes(&cancel).unwrap();
        let early = material_pre_plan_payload_bytes(&material, &cancel).unwrap();
        let prepare_peak =
            PreparedDataset::prepare_scan_peak_bytes(prepared.dataset(), &cancel).unwrap();
        let setup = NativeOwnerSetupBounds::for_points(
            prepared.dataset().points.num(),
            &material.effective,
            prepared.dataset().split.train.len(),
            batch,
            NATIVE_OWNER_SETUP_TRACE_SINK_CAPACITY,
        )
        .unwrap()
        .with_prepared_input(input)
        .unwrap()
        .with_plan_config_bytes(early)
        .unwrap();
        assert!(setup.prepared_input_bytes > 0);
        let live_without_scratch = prepare_peak - PREPARE_HASH_SCRATCH_BYTES;
        PreparedDataset::prepare_budgeted(
            prepared.dataset().clone(),
            &cancel,
            live_without_scratch,
        )
        .expect_err("hash-scan scratch must be in prepare-stage host budget");
        let load_for_prepare =
            ColmapLoadConfig::try_from_train_config(&material.effective).unwrap();
        let err_prepare = prepare_native_owner_dataset_with_load_budgeted(
            &tiny,
            load_for_prepare,
            None,
            Some(&material.effective),
            &cancel,
            live_without_scratch,
        )
        .expect_err("formal prepare stage must reject without hash scratch");
        assert_eq!(err_prepare.code(), ErrorCode::ValueOutOfRange);
        assert_eq!(
            err_prepare.context_value(ContextKey::Field),
            Some("prepare_bytes")
        );
    }

    #[test]
    fn pre_gpu_setup_bounds_reject_one_byte_before_open() {
        let tiny =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
        let h = TempHarness::new().unwrap();
        let cfg_path = h.path().join("supported.json");
        std::fs::write(&cfg_path, supported_json()).unwrap();
        let material = materialize_configured_train_config(
            &ConfiguredNativeTrainRequest {
                dataset: tiny.clone(),
                config_path: Some(cfg_path),
                steps: Some(1),
                seed: None,
                eval_mode: None,
                eval_interval: None,
                diagnostic_eval_index: None,
                budgets: NativeModelOwnerBudgets::default(),
            },
            &CancelToken::new(),
        )
        .unwrap();
        let cancel = CancelToken::new();
        let load = ColmapLoadConfig::try_from_train_config(&material.effective).unwrap();
        let (prepared, _) =
            prepare_native_owner_dataset_with_load(&tiny, load, None, &cancel).unwrap();
        let early = material_pre_plan_payload_bytes(&material, &cancel).unwrap();
        let input = prepared.retained_owned_payload_bytes(&cancel).unwrap();
        let batch = resolve_native_train_batch_size(
            prepared.dataset(),
            &material.effective,
            64 << 20,
            &cancel,
        )
        .unwrap()
        .min(prepared.dataset().split.train.len());
        let setup = NativeOwnerSetupBounds::for_points(
            prepared.dataset().points.num(),
            &material.effective,
            prepared.dataset().split.train.len(),
            batch,
            NATIVE_OWNER_SETUP_TRACE_SINK_CAPACITY,
        )
        .unwrap()
        .with_prepared_input(input)
        .unwrap()
        .with_plan_config_bytes(early)
        .unwrap();
        setup.admit(setup.setup_peak_bytes).expect("exact peak");
        let err = setup
            .admit(setup.setup_peak_bytes.saturating_sub(1))
            .expect_err("one byte under setup peak must fail before GPU");
        assert_eq!(err.code(), ErrorCode::AllocationFailed);
        assert_eq!(
            err.context_value(ContextKey::Field),
            Some("setup_host_bytes")
        );
    }

    #[test]
    fn retained_input_plus_header_scratch_rejects_before_setup() {
        let tiny =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
        let h = TempHarness::new().unwrap();
        let cfg_path = h.path().join("supported.json");
        std::fs::write(&cfg_path, supported_json()).unwrap();
        let material = materialize_configured_train_config(
            &ConfiguredNativeTrainRequest {
                dataset: tiny.clone(),
                config_path: Some(cfg_path.clone()),
                steps: Some(1),
                seed: None,
                eval_mode: None,
                eval_interval: None,
                diagnostic_eval_index: None,
                budgets: NativeModelOwnerBudgets::default(),
            },
            &CancelToken::new(),
        )
        .unwrap();
        let load = ColmapLoadConfig::try_from_train_config(&material.effective).unwrap();
        let load_cfg_bytes = load.retained_string_payload_bytes();
        let path_bytes = tiny.capacity() as u64;
        let cancel = CancelToken::new();
        let (prepared, _) =
            prepare_native_owner_dataset_with_load(&tiny, load, None, &cancel).unwrap();
        let early = material_pre_plan_payload_bytes(&material, &cancel).unwrap();
        let early_live = early + path_bytes + load_cfg_bytes;
        let prepare_peak =
            PreparedDataset::prepare_scan_peak_bytes(prepared.dataset(), &cancel).unwrap();
        assert!(prepare_peak > PREPARE_HASH_SCRATCH_BYTES);
        let live_without_scratch = prepare_peak - PREPARE_HASH_SCRATCH_BYTES;
        assert!(
            early_live >= 2 && live_without_scratch >= 2,
            "early_live={early_live} live_without_scratch={live_without_scratch}"
        );
        PreparedDataset::prepare_budgeted(
            prepared.dataset().clone(),
            &CancelToken::new(),
            live_without_scratch,
        )
        .expect_err("scan without hash scratch must reject");
        PreparedDataset::prepare_budgeted(
            prepared.dataset().clone(),
            &CancelToken::new(),
            prepare_peak,
        )
        .expect("exact prepare peak admits");
        let load_for_prepare =
            ColmapLoadConfig::try_from_train_config(&material.effective).unwrap();
        let err = prepare_native_owner_dataset_with_load_budgeted(
            &tiny,
            load_for_prepare,
            None,
            Some(&material.effective),
            &CancelToken::new(),
            live_without_scratch,
        )
        .expect_err("retained + hash scratch must be charged in prepare-stage budget");
        assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
        assert_eq!(err.context_value(ContextKey::Field), Some("prepare_bytes"));
    }

    #[test]
    fn material_pre_plan_payload_matches_independent_shell_formula() {
        let h = TempHarness::new().unwrap();
        let cfg_path = h.path().join("supported.json");
        std::fs::write(&cfg_path, supported_json()).unwrap();
        let material = materialize_configured_train_config(
            &ConfiguredNativeTrainRequest {
                dataset: PathBuf::new(),
                config_path: Some(cfg_path),
                steps: Some(1),
                seed: None,
                eval_mode: None,
                eval_interval: None,
                diagnostic_eval_index: None,
                budgets: NativeModelOwnerBudgets::default(),
            },
            &CancelToken::new(),
        )
        .unwrap();
        let cancel = CancelToken::new();
        let shell_extra = (size_of::<MaterializedConfig>() - size_of::<TrainConfig>()) as u64;
        assert_eq!(
            shell_extra,
            (size_of::<String>() + size_of::<Vec<UnknownField>>()) as u64
        );
        let expected = shell_extra
            + material
                .effective
                .retained_owned_payload_bytes(&cancel)
                .unwrap()
            + unknown_fields_backing_bytes(&material.unknown_fields, &cancel).unwrap()
            + material.preset.capacity() as u64;
        assert_eq!(
            material_pre_plan_payload_bytes(&material, &cancel).unwrap(),
            expected
        );
    }

    #[test]
    fn large_unknown_material_rejects_before_setup_without_owner_metadata() {
        let tiny =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
        let h = TempHarness::new().unwrap();
        let small_path = h.path().join("small-unknown.json");
        let large_path = h.path().join("large-unknown.json");
        let pad = "x".repeat(256 * 1024);
        let small_body = supported_json().replacen(
            "\"preset\": \"3dgs\",",
            "\"preset\": \"3dgs\",\n  \"retained_pad\": \"short\",",
            1,
        );
        let large_body = supported_json().replacen(
            "\"preset\": \"3dgs\",",
            &format!("\"preset\": \"3dgs\",\n  \"retained_pad\": \"{pad}\","),
            1,
        );
        std::fs::write(&small_path, &small_body).unwrap();
        std::fs::write(&large_path, &large_body).unwrap();
        let small = materialize_configured_train_config(
            &ConfiguredNativeTrainRequest {
                dataset: tiny.clone(),
                config_path: Some(small_path.clone()),
                steps: Some(1),
                seed: None,
                eval_mode: None,
                eval_interval: None,
                diagnostic_eval_index: None,
                budgets: NativeModelOwnerBudgets::default(),
            },
            &CancelToken::new(),
        )
        .unwrap();
        let large = materialize_configured_train_config(
            &ConfiguredNativeTrainRequest {
                dataset: tiny.clone(),
                config_path: Some(large_path.clone()),
                steps: Some(1),
                seed: None,
                eval_mode: None,
                eval_interval: None,
                diagnostic_eval_index: None,
                budgets: NativeModelOwnerBudgets::default(),
            },
            &CancelToken::new(),
        )
        .unwrap();
        let cancel = CancelToken::new();
        let path_bytes = tiny.capacity() as u64;
        let load_cfg_bytes = ColmapLoadConfig::try_from_train_config(&large.effective)
            .unwrap()
            .retained_string_payload_bytes();
        let early_small = material_pre_plan_payload_bytes(&small, &cancel).unwrap();
        let early_large = material_pre_plan_payload_bytes(&large, &cancel).unwrap();
        assert!(early_large > early_small + (128 * 1024));
        let early_live_large = early_large + path_bytes + load_cfg_bytes;
        let probe_small = ConfiguredNativeTrainRequest {
            dataset: tiny.clone(),
            config_path: Some(small_path.clone()),
            steps: Some(1),
            seed: None,
            eval_mode: None,
            eval_interval: None,
            diagnostic_eval_index: None,
            budgets: NativeModelOwnerBudgets::default(),
        };
        let host = min_materialize_file_budget(&probe_small, &cancel);
        assert!(
            early_live_large > host,
            "large retained unknown must exceed small-materialize host ceiling"
        );
        let request = ConfiguredNativeTrainRequest {
            dataset: tiny,
            config_path: Some(large_path),
            steps: Some(1),
            seed: None,
            eval_mode: None,
            eval_interval: None,
            diagnostic_eval_index: None,
            budgets: NativeModelOwnerBudgets {
                max_host_bytes: host,
                max_gpu_bytes: 64 << 20,
            },
        };
        let mut saw_setup = false;
        let mut saw_started = false;
        let err = run_configured_native_train(request, &CancelToken::new(), |ev| {
            if matches!(ev, NativeOwnerBridgeEvent::SetupAdmitted { .. }) {
                saw_setup = true;
            }
            if matches!(ev, NativeOwnerBridgeEvent::Started { .. }) {
                saw_started = true;
            }
        })
        .unwrap_err();
        assert!(!saw_setup, "large unknown must reject before SetupAdmitted");
        assert!(!saw_started, "large unknown must reject before Started");
        match err.code() {
            ErrorCode::AllocationFailed => match err.context_value(ContextKey::Field) {
                Some("plan_config_bytes") => {}
                other => panic!("expected plan_config_bytes, got {other:?}"),
            },
            ErrorCode::ValueOutOfRange => match err.context_value(ContextKey::Field) {
                Some("prepare_bytes") | Some("config") => {}
                other => panic!("expected prepare/config rejection, got {other:?}"),
            },
            other => panic!("unexpected error code {:?}", other),
        }
    }

    #[test]
    fn setup_admitted_event_after_plan_includes_plan_and_outer_config() {
        let tiny =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
        let h = TempHarness::new().unwrap();
        let cfg_path = h.path().join("supported.json");
        std::fs::write(&cfg_path, supported_json()).unwrap();
        let request = ConfiguredNativeTrainRequest {
            dataset: tiny,
            config_path: Some(cfg_path),
            steps: Some(1),
            seed: None,
            eval_mode: None,
            eval_interval: None,
            diagnostic_eval_index: None,
            budgets: NativeModelOwnerBudgets::default(),
        };
        let mut admitted = None;
        let mut saw_started = false;
        let result = run_configured_native_train(request, &CancelToken::new(), |ev| {
            if let NativeOwnerBridgeEvent::SetupAdmitted {
                setup_peak_bytes,
                prepared_input_bytes,
                plan_config_bytes,
                outer_config_bytes,
                model_initialization_peak_bytes,
                model_retained_bytes,
                lifecycle_retained_bytes,
                sampler_peak_bytes,
                trace_sink_bytes,
                ..
            } = ev
            {
                assert!(!saw_started, "SetupAdmitted must precede Started");
                admitted = Some((
                    *setup_peak_bytes,
                    *prepared_input_bytes,
                    *plan_config_bytes,
                    *outer_config_bytes,
                    *model_initialization_peak_bytes,
                    *model_retained_bytes,
                    *lifecycle_retained_bytes,
                    *sampler_peak_bytes,
                    *trace_sink_bytes,
                ));
            }
            if matches!(ev, NativeOwnerBridgeEvent::Started { .. }) {
                saw_started = true;
            }
        });
        if let Err(e) = &result
            && e.code() == ErrorCode::NoAdapter
        {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "{e:?}"
            );
            assert!(
                admitted.is_none(),
                "must not emit SetupAdmitted before real plan admission"
            );
            return;
        }
        let (
            setup_peak,
            prepared_input,
            plan_config,
            outer_config,
            init_peak,
            model_retained,
            lifecycle_retained,
            sampler_peak,
            trace_sink,
        ) = admitted.expect("SetupAdmitted emits after final plan/config admission");
        assert!(prepared_input > 0);
        assert!(plan_config > 0);
        assert!(outer_config > 0);
        let simultaneous_without = model_retained + lifecycle_retained + sampler_peak + trace_sink;
        assert_eq!(
            setup_peak,
            prepared_input + plan_config + init_peak.max(simultaneous_without)
        );
        let report = result.expect("configured native train");
        assert_eq!(report.outer_config_bytes, outer_config);
        assert_eq!(report.setup_admission.plan_config_bytes, plan_config);
        let line = NativeOwnerBridgeEvent::SetupAdmitted {
            setup_peak_bytes: setup_peak,
            allowed_host_bytes: 1,
            allowed_device_bytes: 1,
            prepared_input_bytes: prepared_input,
            plan_config_bytes: plan_config,
            outer_config_bytes: outer_config,
            model_initialization_peak_bytes: init_peak,
            model_retained_bytes: model_retained,
            optimizer_retained_bytes: 0,
            lifecycle_retained_bytes: lifecycle_retained,
            sampler_peak_bytes: sampler_peak,
            trace_sink_bytes: trace_sink,
            level1_packed_retained_bytes: 0,
            level1_packed_candidate_bytes: 0,
            level1_packed_peak_bytes: 0,
            fp32_full_capacity_buffers_retained: true,
            logical_cap_max: 32,
            allocated_capacity: 32,
            growth_disabled_q1_physical_fit: false,
        }
        .json_line();
        assert!(line.contains(&format!("\"prepared_input_bytes\":{prepared_input}")));
        assert!(line.contains(&format!("\"plan_config_bytes\":{plan_config}")));
        assert!(line.contains(&format!("\"outer_config_bytes\":{outer_config}")));
        assert!(line.contains("\"logical_cap_max\":32"));
        assert!(line.contains("\"allocated_capacity\":32"));
        assert!(line.contains("\"growth_disabled_q1_physical_fit\":false"));
    }

    #[test]
    fn synthetic_preset_preserved_on_plan_request_without_reexpand() {
        let h = TempHarness::new().unwrap();
        let path = h.path().join("synthetic.json");
        let body =
            supported_json().replacen("\"preset\": \"3dgs\"", "\"preset\": \"synthetic\"", 1);
        std::fs::write(&path, body).unwrap();
        let request = ConfiguredNativeTrainRequest {
            dataset: PathBuf::new(),
            config_path: Some(path),
            steps: None,
            seed: None,
            eval_mode: None,
            eval_interval: None,
            diagnostic_eval_index: None,
            budgets: NativeModelOwnerBudgets::default(),
        };
        let material = materialize_configured_train_config(&request, &CancelToken::new()).unwrap();
        assert_eq!(material.preset, "synthetic");
        assert!(!material.effective.use_ppisp);
        let mut plan_req = TrainPlanRequest::new(
            material.effective.clone(),
            DatasetSummary {
                dataset_id: "probe".into(),
                train_images: 1,
                eval_images: 0,
                validation_images: 0,
                point_count: 1,
                max_width: 64,
                max_height: 48,
            },
            None,
        );
        plan_req.preset = material.preset.clone();
        plan_req.materialize_strategy = false;
        assert_eq!(plan_req.preset, "synthetic");
    }

    #[test]
    fn configured_loader_resolves_only_an_absent_sampler_seed() {
        assert_eq!(configured_loader(None).seed, 42);
        for seed in [1, 42, u64::MAX] {
            assert_eq!(configured_loader(Some(seed)).seed, seed);
        }
    }

    #[test]
    fn seed_zero_rejects_before_config_admit() {
        let request = ConfiguredNativeTrainRequest {
            dataset: PathBuf::new(),
            config_path: None,
            steps: Some(1),
            seed: Some(0),
            eval_mode: None,
            eval_interval: None,
            diagnostic_eval_index: None,
            budgets: NativeModelOwnerBudgets::default(),
        };
        let err = validate_request_overrides(&request).unwrap_err();
        assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
        assert_eq!(err.context_value(ContextKey::Field), Some("seed"));
    }

    #[test]
    fn eval_interval_without_interval_mode_rejects_before_quantization() {
        let request = ConfiguredNativeTrainRequest {
            dataset: PathBuf::new(),
            config_path: None,
            steps: Some(1),
            seed: None,
            eval_mode: Some("all".into()),
            eval_interval: Some(8),
            diagnostic_eval_index: None,
            budgets: NativeModelOwnerBudgets::default(),
        };
        let err = validate_request_overrides(&request).unwrap_err();
        assert_eq!(err.context_value(ContextKey::Field), Some("eval_interval"));
    }

    #[test]
    fn eval_interval_with_config_interval_mode_is_accepted() {
        let h = TempHarness::new().unwrap();
        let path = h.path().join("interval.json");
        let mut body = supported_json().to_owned();
        body = body.replace("\"eval_mode\": \"all\"", "\"eval_mode\": \"interval\"");
        std::fs::write(&path, body).unwrap();
        let mut request = request_with_config(path);
        request.eval_mode = None;
        request.eval_interval = Some(8);
        validate_request_overrides(&request).unwrap();
        let material = materialize_configured_train_config(&request, &CancelToken::new()).unwrap();
        validate_effective_eval(&material.effective, &request).unwrap();
        assert_eq!(material.effective.eval_mode, "interval");
        assert_eq!(material.effective.eval_interval, 8);
        admit_formal_configured_native_train(&material.effective, 2).unwrap();
    }

    #[test]
    fn default_medium_rejects_on_formal_guard_not_diagnostic_subset() {
        let request = ConfiguredNativeTrainRequest {
            dataset: PathBuf::new(),
            config_path: None,
            steps: Some(1),
            seed: None,
            eval_mode: None,
            eval_interval: None,
            diagnostic_eval_index: None,
            budgets: NativeModelOwnerBudgets::default(),
        };
        validate_request_overrides(&request).unwrap();
        let mut material =
            materialize_configured_train_config(&request, &CancelToken::new()).unwrap();
        let err = admit_formal_configured_native_train(&material.effective, 1).unwrap_err();
        assert_eq!(err.code(), ErrorCode::UnimplementedOption);
        let pending = canonicalize_input_defaults(&mut material.effective);
        assert!(pending.jpeg_color && pending.exif_orient && pending.spherical_warp);
        admit_formal_configured_native_train(&material.effective, 1).unwrap();
    }

    #[test]
    fn configured_input_defaults_preserve_reference_color_inheritance() {
        let mut config = TrainConfig {
            image_color_gamut: "DCI-P3".into(),
            image_color_is_linear: Some(true),
            image_color_transfer: "filmic".into(),
            splat_color_gamut: "none".into(),
            splat_color_is_linear: None,
            splat_color_transfer: "none".into(),
            ..Default::default()
        };
        canonicalize_input_defaults(&mut config);
        let inherited = spirula_core::TrainingColorSpaces::resolve(&config).unwrap();
        assert_eq!(inherited.image, inherited.splat);
        assert_eq!(inherited.image.gamut, spirula_core::ColorGamut::DciP3);
        assert!(inherited.image.linear);
        assert_eq!(
            inherited.image.transfer,
            spirula_core::ColorTransfer::Filmic
        );

        config.splat_color_gamut = "Rec.709".into();
        config.splat_color_is_linear = Some(false);
        config.splat_color_transfer = "srgb".into();
        assert!(!canonicalize_input_defaults(&mut config).jpeg_color);
        let explicit = spirula_core::TrainingColorSpaces::resolve(&config).unwrap();
        assert_eq!(explicit.image, inherited.image);
        assert_eq!(explicit.splat.gamut, spirula_core::ColorGamut::Rec709);
        assert!(!explicit.splat.linear);
        assert_eq!(explicit.splat.transfer, spirula_core::ColorTransfer::Srgb);
    }

    #[test]
    fn configured_colmap_exif_apply_reaches_input_admission_before_gpu() {
        let temp = TempHarness::new().unwrap();
        let path = temp.prepare_file("apply.json").unwrap();
        let body = supported_json()
            .replace(
                "\"exif_orientation\": \"none\"",
                "\"exif_orientation\": \"apply\"",
            )
            .replace("\"load_depths\": true", "\"load_depths\": false")
            .replace("\"load_normals\": true", "\"load_normals\": false");
        std::fs::write(&path, &body).unwrap();
        let mut request = request_with_config(path.clone());
        request.dataset =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
        let failure = run_configured_native_train(request.clone(), &CancelToken::new(), |_| {
            panic!("unsupported EXIF input reached owner setup")
        })
        .unwrap_err();
        assert_eq!(failure.code(), ErrorCode::UnimplementedOption);
        assert_eq!(
            failure.context_value(ContextKey::Field),
            Some("exif_orientation")
        );
        assert!(failure.message().contains("pinhole JPEG"));

        let body = body.replace(
            "\"progressive_resolution\": false",
            "\"progressive_resolution\": true",
        );
        std::fs::write(path, body).unwrap();
        let failure = run_configured_native_train(request, &CancelToken::new(), |_| {
            panic!("unsupported EXIF combination reached owner setup")
        })
        .unwrap_err();
        assert_eq!(failure.code(), ErrorCode::UnimplementedOption);
        assert_eq!(
            failure.context_value(ContextKey::Field),
            Some("exif_orientation")
        );
        assert!(failure.message().contains("fixed resolution"));
    }

    #[test]
    fn configured_colmap_fixed_resolution_consumes_fraction_and_rejects_exif_apply() {
        let fixture =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
        let temp = TempHarness::new().unwrap();
        let path = temp.prepare_file("scaled.json").unwrap();
        let body = supported_json()
            .replace(
                "\"schema_version\": 1,",
                "\"schema_version\": 1, \"train_resolution_divisor\": 2.5,",
            )
            .replace("\"load_depths\": true", "\"load_depths\": false")
            .replace("\"load_normals\": true", "\"load_normals\": false");
        std::fs::write(&path, &body).unwrap();
        let cancel = CancelToken::new();
        let mut request = request_with_config(path.clone());
        request.dataset = fixture;
        let mut material = materialize_configured_train_config(&request, &cancel).unwrap();
        assert_eq!(material.effective.train_resolution_divisor, 2.5);
        let transform = resolve_colmap_input_transform(&mut material.effective).unwrap();
        assert_eq!(transform, ColmapInputTransform::FixedResolution(2.5));
        assert_eq!(material.effective.train_resolution_divisor, 1.0);
        admit_formal_configured_native_train(&material.effective, 2).unwrap();
        let prepared = prepare_configured_native_input(
            &request.dataset,
            ColmapLoadConfig::try_from_train_config(&material.effective).unwrap(),
            &material.effective,
            transform,
            &cancel,
            16 << 20,
        )
        .unwrap();
        let frame = &prepared.dataset().frames[0];
        assert_eq!((frame.width, frame.height), (25, 19));
        let loader = spirula_io::BoundedDatasetLoader::new_prepared(
            prepared,
            BoundedLoaderConfig::default(),
        )
        .unwrap();
        let rgb = loader.read_indexed(0, 25 * 19 * 3, Some(&cancel)).unwrap();
        assert_eq!(rgb.rgb().len(), 25 * 19 * 3);

        let body = body.replace(
            "\"exif_orientation\": \"none\"",
            "\"exif_orientation\": \"apply\"",
        );
        std::fs::write(path, body).unwrap();
        let failure = run_configured_native_train(request, &cancel, |_| {
            panic!("incompatible input transforms reached owner setup")
        })
        .unwrap_err();
        assert_eq!(failure.code(), ErrorCode::UnimplementedOption);
        assert_eq!(
            failure.context_value(ContextKey::Field),
            Some("train_resolution_divisor")
        );
        assert!(failure.message().contains("EXIF apply"));
    }

    #[test]
    fn default_rgb_appearance_admits_on_formal_route() {
        let h = TempHarness::new().unwrap();
        let path = h.path().join("appearance.json");
        let body = supported_json()
            .replace("\"use_ppisp\": false", "\"use_ppisp\": true")
            .replace(
                "\"use_bilateral_grid\": false",
                "\"use_bilateral_grid\": true",
            );
        std::fs::write(&path, body).unwrap();
        let request = request_with_config(path);
        let material = materialize_configured_train_config(&request, &CancelToken::new()).unwrap();
        admit_formal_configured_native_train(&material.effective, 2).unwrap();
    }

    #[test]
    fn fused_true_fp32_admits_without_rewriting_effective_flag() {
        let h = TempHarness::new().unwrap();
        let path = h.path().join("fused.json");
        let body = supported_json().replace(
            "\"use_fused_proj_bwd_optim\": false",
            "\"use_fused_proj_bwd_optim\": true",
        );
        std::fs::write(&path, body).unwrap();
        let request = request_with_config(path);
        let material = materialize_configured_train_config(&request, &CancelToken::new()).unwrap();
        assert!(material.effective.use_fused_proj_bwd_optim);
        assert_eq!(material.effective.quantization_level, 0);
        admit_formal_configured_native_train(&material.effective, 2).unwrap();
        let report = resolve_proj_bwd_optim_execution(&material.effective);
        assert!(report.requested_fused);
        assert_eq!(
            report.executed,
            spirula_train::EXPLICIT_SPLIT_PROJ_BWD_OPTIM
        );
        // Truthful effective config: do not silently flip fused to false.
        assert!(material.effective.use_fused_proj_bwd_optim);
    }

    #[test]
    fn quantization_level_one_without_fused_still_rejected_on_formal_route() {
        let h = TempHarness::new().unwrap();
        let path = h.path().join("quant.json");
        let body =
            supported_json().replace("\"quantization_level\": 0", "\"quantization_level\": 1");
        std::fs::write(&path, body).unwrap();
        let request = request_with_config(path);
        let material = materialize_configured_train_config(&request, &CancelToken::new()).unwrap();
        assert_eq!(material.effective.quantization_level, 1);
        assert!(!material.effective.use_fused_proj_bwd_optim);
        let err = admit_formal_configured_native_train(&material.effective, 2).unwrap_err();
        assert_eq!(err.code(), ErrorCode::UnimplementedOption);
        assert_eq!(
            err.context_value(ContextKey::Field),
            Some("quantization_level")
        );
    }

    #[test]
    fn quantization_level_one_with_fused_admits_on_formal_route() {
        let h = TempHarness::new().unwrap();
        let path = h.path().join("quant-fused.json");
        let body = supported_json()
            .replace("\"quantization_level\": 0", "\"quantization_level\": 1")
            .replace(
                "\"use_fused_proj_bwd_optim\": false",
                "\"use_fused_proj_bwd_optim\": true",
            );
        std::fs::write(&path, body).unwrap();
        let request = request_with_config(path);
        let material = materialize_configured_train_config(&request, &CancelToken::new()).unwrap();
        assert_eq!(material.effective.quantization_level, 1);
        assert!(material.effective.use_fused_proj_bwd_optim);
        admit_formal_configured_native_train(&material.effective, 2).unwrap();
        let report = resolve_proj_bwd_optim_execution(&material.effective);
        assert!(report.requested_fused);
        assert_eq!(report.executed, spirula_train::FUSED_PROJ_BWD_OPTIM);
    }

    #[test]
    fn mapped_load_config_uses_custom_image_and_fraction() {
        let h = TempHarness::new().unwrap();
        let path = h.path().join("paths.json");
        let body = supported_json().replace(
            "\"eval_mode\": \"all\"",
            r#""eval_mode": "fraction",
  "image_dir": "rgb",
  "colmap_recon_dir": "sparse/0",
  "train_split_fraction": 0.8,
  "validation_fraction": 0.05,
  "scene_center": "auto",
  "data_format": "colmap""#,
        );
        std::fs::write(&path, body).unwrap();
        let request = request_with_config(path);
        let material = materialize_configured_train_config(&request, &CancelToken::new()).unwrap();
        let load = ColmapLoadConfig::try_from_train_config(&material.effective).unwrap();
        assert_eq!(load.image_dir, "rgb");
        assert_eq!(load.recon_dir.as_deref(), Some("sparse/0"));
        assert_eq!(load.train_split_fraction, 0.8);
        assert_eq!(load.validation_fraction, 0.05);
        assert_eq!(load.eval_mode, "fraction");
        assert_eq!(load.split, "all");
        assert_eq!(load.scene_center, "auto");
        assert_eq!(load.format.as_deref(), Some("colmap"));
    }

    #[test]
    fn diagnostic_eval_index_train_frame_rejects_before_setup_admitted() {
        let tiny =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
        let h = TempHarness::new().unwrap();
        let root = h.path();
        std::fs::create_dir_all(root.join("images")).unwrap();
        std::fs::write(
            root.join("cameras.txt"),
            "1 PINHOLE 128 100 200.0 180.0 64.0 50.0\n",
        )
        .unwrap();
        let mut images = String::from("# images\n");
        let src = tiny.join("images/tiny.png");
        for i in 0..16 {
            let name = format!("{i:06}.png");
            std::fs::copy(&src, root.join("images").join(&name)).unwrap();
            images.push_str(&format!(
                "{id} 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1 {name}\n\n",
                id = i + 1
            ));
        }
        std::fs::write(root.join("images.txt"), images).unwrap();
        std::fs::copy(tiny.join("points3D.txt"), root.join("points3D.txt")).unwrap();
        let cfg_path = root.join("supported.json");
        std::fs::write(&cfg_path, supported_json()).unwrap();
        let request = ConfiguredNativeTrainRequest {
            dataset: root.to_path_buf(),
            config_path: Some(cfg_path),
            steps: Some(1),
            seed: None,
            eval_mode: Some("interval".into()),
            eval_interval: Some(8),
            diagnostic_eval_index: Some(1),
            budgets: NativeModelOwnerBudgets::default(),
        };
        let mut saw_setup = false;
        let err = run_configured_native_train(request, &CancelToken::new(), |ev| {
            if matches!(ev, NativeOwnerBridgeEvent::SetupAdmitted { .. }) {
                saw_setup = true;
            }
        })
        .unwrap_err();
        assert!(!saw_setup);
        assert_eq!(
            err.context_value(ContextKey::Field),
            Some("diagnostic_eval_index")
        );
    }

    #[test]
    fn configured_colmap_outlier_threshold_filters_before_split_and_scene_metadata() {
        let fixture =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
        let temp = TempHarness::new().unwrap();
        for file in ["cameras.txt", "points3D.txt"] {
            std::fs::copy(fixture.join(file), temp.prepare_file(file).unwrap()).unwrap();
        }
        let mut poses = String::new();
        for (index, translation) in [20, -2, -1, 0, 1].into_iter().enumerate() {
            let name = format!("frame_{index}.png");
            std::fs::copy(
                fixture.join("images/tiny.png"),
                temp.prepare_file(format!("images/{name}")).unwrap(),
            )
            .unwrap();
            poses.push_str(&format!(
                "{} 1 0 0 0 {} 0 0 1 {name}\n\n",
                index + 1,
                -translation
            ));
        }
        std::fs::write(temp.prepare_file("images.txt").unwrap(), poses).unwrap();
        let path = temp.prepare_file("train.json").unwrap();
        let json = supported_json()
            .replace(
                "\"schema_version\": 1,",
                "\"schema_version\": 1, \"outlier_threshold\": 2, \"scene_center\": \"camera-mean\", \
                 \"eval_interval\": 2,",
            )
            .replace("\"eval_mode\": \"all\"", "\"eval_mode\": \"interval\"");
        std::fs::write(&path, json).unwrap();
        let cancel = CancelToken::new();
        let material =
            materialize_configured_train_config(&request_with_config(path), &cancel).unwrap();
        let mut config = material.effective;
        let prepare = |config: &TrainConfig| {
            admit_formal_configured_native_train(config, 2).unwrap();
            prepare_configured_native_input(
                temp.path(),
                ColmapLoadConfig::try_from_train_config(config).unwrap(),
                config,
                ColmapInputTransform::None,
                &cancel,
                16 << 20,
            )
            .unwrap()
        };
        let filtered = prepare(&config);
        config.outlier_threshold = f32::INFINITY;
        let unfiltered = prepare(&config);
        let dataset = filtered.dataset();
        let image_ids: Vec<_> = dataset.frames.iter().map(|frame| frame.image_id).collect();
        assert_eq!(image_ids, [2, 3, 4, 5]);
        assert_eq!(dataset.split.train, [1, 3]);
        assert_eq!(dataset.split.eval, [0, 2]);
        assert_eq!(dataset.center, [-0.5, 0.0, 0.0]);
        assert_eq!(dataset.train_frame_scale, 1.5);
        assert_eq!(dataset.frames[0].c2w[3], -1.5);
        assert_eq!(dataset.points.points[0].xyz, [0.5, 0.0, 0.0]);
        assert_eq!(unfiltered.dataset().frames.len(), 5);
        assert_ne!(filtered.identity().digest, unfiltered.identity().digest);
    }

    #[test]
    fn configured_auto_scale_poses_false_resets_normalization_before_prepare_identity() {
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets");
        let posed = fixtures.join("colmap-goldens/nontrivial");
        let temp = TempHarness::new().unwrap();
        for file in [
            "cameras.txt",
            "images.txt",
            "images/img_eval_b.png",
            "images/img_train_a.png",
        ] {
            std::fs::copy(posed.join(file), temp.prepare_file(file).unwrap()).unwrap();
        }
        std::fs::copy(
            fixtures.join("tiny-colmap/points3D.txt"),
            temp.prepare_file("points3D.txt").unwrap(),
        )
        .unwrap();
        let path = temp.prepare_file("train.json").unwrap();
        let json = supported_json()
            .replace(
                "\"schema_version\": 1,",
                "\"schema_version\": 1, \"auto_scale_poses\": false, \
                 \"scene_center\": \"camera-mean\", \"relative_scale\": 2.5,",
            )
            .replace("\"eval_mode\": \"all\"", "\"eval_mode\": \"filename\"");
        std::fs::write(&path, json).unwrap();
        let cancel = CancelToken::new();
        let material =
            materialize_configured_train_config(&request_with_config(path), &cancel).unwrap();
        let mut config = material.effective;
        assert!(!config.auto_scale_poses);
        let prepare = |config: &TrainConfig| {
            admit_formal_configured_native_train(config, 2).unwrap();
            prepare_configured_native_input(
                temp.path(),
                ColmapLoadConfig::try_from_train_config(config).unwrap(),
                config,
                ColmapInputTransform::None,
                &cancel,
                16 << 20,
            )
            .unwrap()
        };
        let unnormalized = prepare(&config);
        config.auto_scale_poses = true;
        let normalized = prepare(&config);
        let unnormalized_dataset = unnormalized.dataset();
        let normalized_dataset = normalized.dataset();
        assert_eq!(unnormalized_dataset.train_frame_scale, 1.0);
        assert_ne!(normalized_dataset.train_frame_scale, 1.0);
        assert_eq!(
            unnormalized_dataset.train_to_normalized,
            [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0
            ]
        );
        assert_eq!(
            unnormalized_dataset.normalized_rotation,
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(unnormalized_dataset.center_mode, "camera-mean");
        assert_ne!(unnormalized_dataset.center, [0.0; 3]);
        assert_eq!(unnormalized_dataset.center, normalized_dataset.center);
        assert_eq!(unnormalized_dataset.frames, normalized_dataset.frames);
        assert!(!unnormalized_dataset.points.points.is_empty());
        assert_eq!(unnormalized_dataset.points, normalized_dataset.points);
        assert_eq!(unnormalized_dataset.split.eval.len(), 1);
        assert_eq!(unnormalized_dataset.split, normalized_dataset.split);
        assert_ne!(unnormalized.identity().digest, normalized.identity().digest);
    }

    #[test]
    fn split_scale_and_seed_source_shape_prepare_identity_before_plan() {
        let tiny =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
        let h = TempHarness::new().unwrap();
        let root = h.path();
        std::fs::create_dir_all(root.join("images")).unwrap();
        std::fs::write(
            root.join("cameras.txt"),
            "1 PINHOLE 128 100 200.0 180.0 64.0 50.0\n",
        )
        .unwrap();
        let mut images = String::from("# images\n");
        let src = tiny.join("images/tiny.png");
        for i in 0..16 {
            let name = format!("{i:06}.png");
            std::fs::copy(&src, root.join("images").join(&name)).unwrap();
            images.push_str(&format!(
                "{id} 1.0 0.0 0.0 0.0 {translation:.10} 0.0 0.0 1 {name}\n\n",
                id = i + 1,
                translation = 0.123_456_789 * (i + 1) as f64,
            ));
        }
        std::fs::write(root.join("images.txt"), images).unwrap();
        std::fs::copy(tiny.join("points3D.txt"), root.join("points3D.txt")).unwrap();

        let cfg_path = root.join("supported.json");
        let json = supported_json().replace(
            "\"schema_version\": 1,",
            "\"schema_version\": 1, \"scene_center\": \"none\", \"relative_scale\": 2.5,",
        );
        std::fs::write(&cfg_path, json).unwrap();
        let request = ConfiguredNativeTrainRequest {
            dataset: root.to_path_buf(),
            config_path: Some(cfg_path),
            steps: Some(1),
            seed: None,
            eval_mode: Some("interval".into()),
            eval_interval: Some(8),
            diagnostic_eval_index: None,
            budgets: NativeModelOwnerBudgets::default(),
        };
        let material = materialize_configured_train_config(&request, &CancelToken::new()).unwrap();
        validate_effective_eval(&material.effective, &request).unwrap();
        assert_eq!(material.effective.eval_mode, "interval");
        assert_eq!(material.effective.eval_interval, 8);
        assert_eq!(material.effective.relative_scale, Some(2.5));
        let load = ColmapLoadConfig::try_from_train_config(&material.effective).unwrap();
        let cancel = CancelToken::new();
        let (unscaled, _) =
            prepare_native_owner_dataset_with_load(root, load.clone(), None, &cancel).unwrap();
        let (prepared, eval_index) = prepare_native_owner_dataset_with_load_budgeted(
            root,
            load,
            None,
            Some(&material.effective),
            &cancel,
            u64::MAX,
        )
        .unwrap();
        assert!(eval_index.is_none());
        assert_eq!(prepared.dataset().split.eval.len(), 2);
        assert_eq!(prepared.dataset().split.train.len(), 14);
        assert_ne!(prepared.identity().digest, unscaled.identity().digest);
        let scaled = prepared.dataset();
        let original = unscaled.dataset();
        assert_eq!(scaled.split, original.split);
        assert_eq!(scaled.train_frame_scale, original.train_frame_scale);
        assert_eq!(scaled.train_to_normalized, original.train_to_normalized);
        for (scaled_frame, original_frame) in scaled.frames.iter().zip(&original.frames) {
            let mut expected = original_frame.c2w;
            for index in [3, 7, 11] {
                expected[index] = f64::from(expected[index] as f32 * 2.5);
            }
            assert_eq!(scaled_frame.c2w, expected);
        }
        assert!(!scaled.points.points.is_empty());
        for (scaled_point, original_point) in
            scaled.points.points.iter().zip(&original.points.points)
        {
            assert_eq!(
                scaled_point.xyz,
                original_point.xyz.map(|value| value * 2.5)
            );
        }
        let mut config = material.effective;
        config.random_init = "always".into();
        config.random_init_fraction = 0.125;
        let prepare_with = |config: &TrainConfig| {
            let load = ColmapLoadConfig::try_from_train_config(config).unwrap();
            prepare_native_owner_dataset_with_load_budgeted(
                root,
                load,
                None,
                Some(config),
                &cancel,
                u64::MAX,
            )
        };
        let (random, _) = prepare_with(&config).unwrap();
        assert_eq!(random.dataset().points.num(), 8);
        assert_eq!(random.dataset().summary.num_points, 8);
        assert_ne!(random.identity().digest, prepared.identity().digest);
        assert_eq!(random.dataset().split, prepared.dataset().split);
        std::fs::write(root.join("points3D.txt"), "").unwrap();
        config.random_init = "auto".into();
        let (fallback, _) = prepare_with(&config).unwrap();
        assert_eq!(fallback.dataset().points, random.dataset().points);
        config.random_init = "never".into();
        let error = prepare_with(&config).unwrap_err();
        assert_eq!(error.code(), ErrorCode::InvalidArgument);
        assert_eq!(error.context_value(ContextKey::Field), Some("random_init"));
    }

    #[test]
    fn truck_interval8_optional_via_spirula_truck_dataset() {
        let Some(root) = std::env::var_os("SPIRULA_TRUCK_DATASET").map(PathBuf::from) else {
            return;
        };
        assert!(
            root.is_dir(),
            "SPIRULA_TRUCK_DATASET is set but not a directory: {}",
            root.display()
        );
        let h = TempHarness::new().unwrap();
        let cfg_path = h.path().join("supported.json");
        std::fs::write(&cfg_path, supported_json()).unwrap();
        let request = ConfiguredNativeTrainRequest {
            dataset: root.clone(),
            config_path: Some(cfg_path),
            steps: Some(1),
            seed: None,
            eval_mode: Some("interval".into()),
            eval_interval: Some(8),
            diagnostic_eval_index: None,
            budgets: NativeModelOwnerBudgets::default(),
        };
        let material = materialize_configured_train_config(&request, &CancelToken::new()).unwrap();
        validate_effective_eval(&material.effective, &request).unwrap();
        let load = ColmapLoadConfig::try_from_train_config(&material.effective).unwrap();
        let cancel = CancelToken::new();
        let (prepared, _) =
            prepare_native_owner_dataset_with_load(&root, load, None, &cancel).unwrap();
        let dataset = prepared.dataset();
        assert_eq!(dataset.frames.len(), 251);
        assert_eq!(dataset.split.train.len(), 219);
        assert_eq!(dataset.split.eval.len(), 32);
        let expected_held: Vec<String> = (0..32).map(|i| format!("{:06}.jpg", 1 + i * 8)).collect();
        let held: Vec<String> = dataset
            .split
            .eval
            .iter()
            .map(|&i| {
                std::path::Path::new(&dataset.frames[i].name)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap()
                    .to_string()
            })
            .collect();
        assert_eq!(held, expected_held);
        for &i in &dataset.split.train {
            assert!(!dataset.split.eval.contains(&i));
        }
        let all_load = ColmapLoadConfig::try_from_train_config(&{
            let mut c = material.effective.clone();
            c.eval_mode = "all".into();
            c
        })
        .unwrap();
        let (all_prepared, _) =
            prepare_native_owner_dataset_with_load(&root, all_load, None, &cancel).unwrap();
        assert_ne!(
            prepared.identity().digest,
            all_prepared.identity().digest,
            "interval-8 prepare identity must differ from eval_mode=all"
        );
    }
}
