//! P4-F07: versioned training-forward outputs and visible/full index mapping.
//!
//! The forward state owns render intermediates and binds them to a digest of
//! the caller's scene/camera. CPU and GPU runs share this ownership boundary.

use crate::compositing::{
    CompositeImage, CompositeOptions, CpuCompositor, bins_payload_bytes,
    compose_from_sorted_cancellable,
};
use crate::{CpuSortRaster, CpuTileBuilder, NO_SOURCE, RenderRequest, SortedRaster, TileBins};
use sha2::{Digest, Sha256};
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode};
use std::mem::size_of;

pub const TRAINING_FORWARD_CONTRACT_VERSION: u32 = 2;

fn error(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("training-forward error")
        .with_context(ContextKey::Field, field)
        .expect("training-forward field")
}

/// Whether backward-visible intermediates are retained after the forward.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForwardStatePolicy {
    /// Keep tile, sort, and pixel coverage buffers for a later VJP.
    Save,
    /// Keep only the floating-point image and index metadata. Callers can
    /// rerun [`CpuTrainingForward::run`] when backward needs intermediates.
    Recompute,
}

/// Resource and behavior options for one CPU training-forward reference run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrainingForwardOptions {
    pub composite: CompositeOptions,
    pub state_policy: ForwardStatePolicy,
    /// Retained state budget, conservatively checked before stage allocations.
    /// The full call peak is capped separately by `composite.max_host_bytes`.
    pub max_state_host_bytes: u64,
}

impl Default for TrainingForwardOptions {
    fn default() -> Self {
        Self {
            composite: CompositeOptions::default(),
            state_policy: ForwardStatePolicy::Save,
            max_state_host_bytes: 512 << 20,
        }
    }
}

/// Forward outputs that are stable enough for a later loss/VJP stage.
#[derive(Debug, PartialEq)]
pub struct TrainingForwardState {
    pub contract_version: u32,
    // Bind backward to exact camera/scene/threshold values without duplicating
    // the full scene or depending on its allocation address.
    request_digest: [u8; 32],
    pub state_policy: ForwardStatePolicy,
    pub width: u32,
    pub height: u32,
    /// Number of splats in the caller-owned full scene.
    pub full_splat_count: u32,
    /// Compact indices for projected/visible splats.
    pub visible_to_full: Vec<u32>,
    /// Full-scene lookup; [`NO_SOURCE`] means culled or invalid for this view.
    pub full_to_visible: Vec<u32>,
    /// Saved only under [`ForwardStatePolicy::Save`].
    pub bins: Option<TileBins>,
    /// Saved only under [`ForwardStatePolicy::Save`].
    pub sorted: Option<SortedRaster>,
    /// Floating-point forward output used by the loss stage.
    pub image: CompositeImage,
    pub retained_host_bytes: u64,
}

impl Clone for TrainingForwardState {
    fn clone(&self) -> Self {
        let mut cloned = Self {
            contract_version: self.contract_version,
            request_digest: self.request_digest,
            state_policy: self.state_policy,
            width: self.width,
            height: self.height,
            full_splat_count: self.full_splat_count,
            visible_to_full: self.visible_to_full.clone(),
            full_to_visible: self.full_to_visible.clone(),
            bins: self.bins.clone(),
            sorted: self.sorted.clone(),
            image: self.image.clone(),
            retained_host_bytes: 0,
        };
        // Vec::clone may shrink spare capacity; account the new allocations.
        cloned.retained_host_bytes = retained_bytes(
            &cloned.visible_to_full,
            &cloned.full_to_visible,
            cloned.bins.as_ref(),
            cloned.sorted.as_ref(),
            &cloned.image,
        )
        .expect("cloned state fits the source address space");
        cloned
    }
}

impl TrainingForwardState {
    /// Validate version, ownership shape, indices, and retained buffers.
    pub fn validate(&self) -> Result<(), DomainError> {
        if self.contract_version != TRAINING_FORWARD_CONTRACT_VERSION {
            return Err(error(
                ErrorCode::UnsupportedVersion,
                "contract_version",
                "unsupported training-forward contract",
            ));
        }
        let full = self.full_splat_count as usize;
        if self.visible_to_full.len() > full || self.full_to_visible.len() != full {
            return Err(error(
                ErrorCode::InvalidArgument,
                "index_mapping",
                "visible/full index mapping has an invalid length",
            ));
        }
        for (visible, &source) in self.visible_to_full.iter().enumerate() {
            let source = source as usize;
            if source >= full || self.full_to_visible[source] != visible as u32 {
                return Err(error(
                    ErrorCode::InvalidArgument,
                    "index_mapping",
                    "visible/full index mapping is not bijective",
                ));
            }
        }
        for (source, &visible) in self.full_to_visible.iter().enumerate() {
            if visible != NO_SOURCE {
                let visible_index = visible as usize;
                if visible_index >= self.visible_to_full.len()
                    || self.visible_to_full[visible_index] != source as u32
                {
                    return Err(error(
                        ErrorCode::InvalidArgument,
                        "index_mapping",
                        format!("full source {source} has an inconsistent visible mapping"),
                    ));
                }
            }
        }
        if self.width == 0
            || self.height == 0
            || self.image.contract_version != crate::COMPOSITE_CONTRACT_VERSION
            || self.image.width != self.width
            || self.image.height != self.height
            || self.image.pixels.len() != self.width as usize * self.height as usize
        {
            return Err(error(
                ErrorCode::InvalidArgument,
                "image",
                "training-forward image dimensions do not match state",
            ));
        }
        self.image.background.validate()?;
        let thresholds = crate::RenderThresholds {
            alpha_cutoff: self.image.alpha_cutoff,
            early_out_transmittance: self.image.early_out_transmittance,
        };
        if !thresholds.alpha_cutoff.is_finite()
            || thresholds.alpha_cutoff <= 0.0
            || thresholds.alpha_cutoff > 1.0
            || !thresholds.early_out_transmittance.is_finite()
            || thresholds.early_out_transmittance <= 0.0
            || thresholds.early_out_transmittance > 1.0
            || self.image.effective_alpha_cutoff != thresholds.alpha_cutoff as f32
            || self.image.effective_early_out != thresholds.early_out_transmittance as f32
        {
            return Err(error(
                ErrorCode::InvalidArgument,
                "thresholds",
                "invalid saved thresholds",
            ));
        }
        for pixel in &self.image.pixels {
            pixel.validate_finite()?;
        }
        if self.state_policy == ForwardStatePolicy::Save {
            let (Some(bins), Some(sorted)) = (&self.bins, &self.sorted) else {
                return Err(error(
                    ErrorCode::InvalidArgument,
                    "state_policy",
                    "saved state is missing forward intermediates",
                ));
            };
            bins.validate()?;
            sorted.validate_against(bins)?;
            if bins.projected.len() != full
                || sorted.width != self.width
                || sorted.height != self.height
                || bins.projection_alpha_cutoff != self.image.alpha_cutoff
                || sorted.alpha_cutoff != self.image.alpha_cutoff
                || bins
                    .projected
                    .iter()
                    .enumerate()
                    .any(|(source, projected)| {
                        projected.is_some() != (self.full_to_visible[source] != NO_SOURCE)
                    })
            {
                return Err(error(
                    ErrorCode::InvalidArgument,
                    "intermediates",
                    "saved forward intermediates do not match the full scene",
                ));
            }
        } else if self.bins.is_some() || self.sorted.is_some() {
            return Err(error(
                ErrorCode::InvalidArgument,
                "state_policy",
                "recompute state must not retain intermediates",
            ));
        }
        if self.retained_host_bytes
            != retained_bytes(
                &self.visible_to_full,
                &self.full_to_visible,
                self.bins.as_ref(),
                self.sorted.as_ref(),
                &self.image,
            )?
        {
            return Err(error(
                ErrorCode::InvalidArgument,
                "retained_host_bytes",
                "incorrect saved-state accounting",
            ));
        }
        Ok(())
    }

    pub(crate) fn validate_for_request(&self, request: &RenderRequest) -> Result<(), DomainError> {
        request.validate()?;
        if self.request_digest != request_digest(request)
            || self.width != request.camera.width()
            || self.height != request.camera.height()
            || self.image.alpha_cutoff != request.thresholds.alpha_cutoff
            || self.image.early_out_transmittance != request.thresholds.early_out_transmittance
        {
            return Err(error(
                ErrorCode::InvalidArgument,
                "request",
                "backward request differs from saved forward",
            ));
        }
        self.validate()
    }

    pub fn has_saved_intermediates(&self) -> bool {
        self.bins.is_some() && self.sorted.is_some()
    }

    /// Recompute a saved state from the same request and options.
    pub fn recompute(
        request: &RenderRequest,
        mut options: TrainingForwardOptions,
    ) -> Result<Self, DomainError> {
        options.state_policy = ForwardStatePolicy::Save;
        CpuTrainingForward::run(request, options)
    }
}

pub struct CpuTrainingForward;

/// Real GPU projection, sorting and compositing with saved host intermediates.
/// Stages currently read back and release their GPU buffers; this is a bounded
/// baseline, not a device-resident or zero-copy training path.
pub struct GpuTrainingForward;

impl GpuTrainingForward {
    pub fn run(
        ctx: &mut spirula_gpu::GpuContext,
        request: &RenderRequest,
        options: TrainingForwardOptions,
    ) -> Result<(TrainingForwardState, crate::CompositeMetrics), DomainError> {
        Self::run_cancellable(ctx, request, options, &CancelToken::new())
    }

    pub fn run_cancellable(
        ctx: &mut spirula_gpu::GpuContext,
        request: &RenderRequest,
        options: TrainingForwardOptions,
        cancel: &CancelToken,
    ) -> Result<(TrainingForwardState, crate::CompositeMetrics), DomainError> {
        cancel.check()?;
        request.validate()?;
        let composite = preflight(request, options)?;
        let (image, mut metrics, bins, sorted) =
            crate::GpuCompositor::compose_saved_cancellable(ctx, request, composite, cancel)?;
        cancel.check()?;
        let state = finish_state(request, options, bins, sorted, image)?;
        metrics.host_peak_bound_bytes = metrics
            .host_peak_bound_bytes
            .checked_add(request.scene.len() as u64 * 8 + 256)
            .ok_or_else(|| {
                error(
                    ErrorCode::ValueOutOfRange,
                    "host_bytes",
                    "forward byte overflow",
                )
            })?;
        Ok((state, metrics))
    }
}

impl CpuTrainingForward {
    /// Run the CPU reference pipeline and retain the contract needed by the
    /// later loss/VJP stages. The caller retains ownership of `request.scene`.
    pub fn run(
        request: &RenderRequest,
        options: TrainingForwardOptions,
    ) -> Result<TrainingForwardState, DomainError> {
        Self::run_cancellable(request, options, &CancelToken::new())
    }

    pub fn run_cancellable(
        request: &RenderRequest,
        options: TrainingForwardOptions,
        cancel: &CancelToken,
    ) -> Result<TrainingForwardState, DomainError> {
        cancel.check()?;
        request.validate()?;
        if options.max_state_host_bytes == 0 {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "max_state_host_bytes",
                "state budget must be greater than zero",
            ));
        }
        let composite = preflight(request, options)?;
        let cutoff = request.thresholds.alpha_cutoff;
        let bins = CpuTileBuilder::build(request, composite.tile)?;
        let bins_bytes = bins_payload_bytes(&bins)?;
        let mut sort_options = composite.sort;
        sort_options.max_host_bytes = sort_options
            .max_host_bytes
            .min(composite.max_host_bytes.saturating_sub(bins_bytes));
        cancel.check()?;
        let sorted = CpuSortRaster::build(&bins, cutoff, sort_options)?;
        cancel.check()?;
        let colors = crate::compositing::collect_scene_sh0_colors(request)?;
        let image = compose_from_sorted_cancellable(
            &bins,
            &sorted,
            &colors,
            cutoff,
            request.thresholds.early_out_transmittance,
            composite,
            cancel,
        )?;

        drop(colors);
        cancel.check()?;
        finish_state(request, options, bins, sorted, image)
    }

    /// Reference parity check against the public preview compositor.
    pub fn assert_matches_preview(
        request: &RenderRequest,
        options: CompositeOptions,
    ) -> Result<TrainingForwardState, DomainError> {
        let state = Self::run(
            request,
            TrainingForwardOptions {
                composite: options,
                ..TrainingForwardOptions::default()
            },
        )?;
        let preview = CpuCompositor::compose(request, options)?;
        if state.image != preview {
            return Err(error(
                ErrorCode::IntegrityMismatch,
                "image",
                "training forward does not match preview forward",
            ));
        }
        Ok(state)
    }
}

pub(crate) fn finish_state(
    request: &RenderRequest,
    options: TrainingForwardOptions,
    bins: TileBins,
    sorted: SortedRaster,
    image: CompositeImage,
) -> Result<TrainingForwardState, DomainError> {
    let full_splat_count = u32::try_from(request.scene.len()).map_err(|_| {
        error(
            ErrorCode::ValueOutOfRange,
            "full_splat_count",
            "full splat count exceeds u32",
        )
    })?;
    let mut visible_to_full =
        Vec::with_capacity(bins.projected.iter().filter(|p| p.is_some()).count());
    let mut full_to_visible = vec![NO_SOURCE; request.scene.len()];
    for (source, projected) in bins.projected.iter().enumerate() {
        if projected.is_some() {
            let visible = u32::try_from(visible_to_full.len()).map_err(|_| {
                error(
                    ErrorCode::ValueOutOfRange,
                    "index_mapping",
                    "visible index exceeds u32",
                )
            })?;
            visible_to_full.push(u32::try_from(source).map_err(|_| {
                error(
                    ErrorCode::ValueOutOfRange,
                    "index_mapping",
                    "full source index exceeds u32",
                )
            })?);
            full_to_visible[source] = visible;
        }
    }

    let (saved_bins, saved_sorted) = match options.state_policy {
        ForwardStatePolicy::Save => (Some(bins), Some(sorted)),
        ForwardStatePolicy::Recompute => (None, None),
    };
    let retained_host_bytes = retained_bytes(
        &visible_to_full,
        &full_to_visible,
        saved_bins.as_ref(),
        saved_sorted.as_ref(),
        &image,
    )?;
    if retained_host_bytes > options.max_state_host_bytes {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "max_state_host_bytes",
            format!(
                "retained forward state needs {retained_host_bytes} bytes, budget is {}",
                options.max_state_host_bytes
            ),
        ));
    }
    let state = TrainingForwardState {
        contract_version: TRAINING_FORWARD_CONTRACT_VERSION,
        request_digest: request_digest(request),
        state_policy: options.state_policy,
        width: request.camera.width(),
        height: request.camera.height(),
        full_splat_count,
        visible_to_full,
        full_to_visible,
        bins: saved_bins,
        sorted: saved_sorted,
        image,
        retained_host_bytes,
    };
    state.validate()?;
    Ok(state)
}

fn request_digest(request: &RenderRequest) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(b"spirula-training-request-v2");
    for value in [
        request.contract_version,
        request.camera.width(),
        request.camera.height(),
        request.primitive as u32,
        request.color_space as u32,
        u32::from(request.sh_degree),
    ] {
        hash.update(value.to_le_bytes());
    }
    for value in request
        .camera
        .intrinsics()
        .into_iter()
        .chain(request.camera.distortion().coefficients())
        .chain(request.camera.pose().rotation().iter().copied())
        .chain(request.camera.pose().translation().iter().copied())
        .chain([
            request.thresholds.alpha_cutoff,
            request.thresholds.early_out_transmittance,
        ])
    {
        hash.update(value.to_bits().to_le_bytes());
    }
    hash.update((request.scene.len() as u64).to_le_bytes());
    for splat in request.scene.splats() {
        for value in splat
            .mean()
            .iter()
            .chain(splat.rotation().coords.iter())
            .chain(splat.scale_log().iter())
            .chain(splat.dc().iter())
            .copied()
            .chain([splat.opacity_logit()])
        {
            hash.update(value.to_bits().to_le_bytes());
        }
    }
    if let Some(native) = &request.native {
        hash.update(b"native-fp32-render-v1");
        hash.update(native.source_digest);
        for &value in native.raw_quats.iter().flatten() {
            hash.update(value.to_bits().to_le_bytes());
        }
        for &value in native.colors.iter().flatten() {
            hash.update(value.to_bits().to_le_bytes());
        }
    }
    hash.finalize().into()
}

pub(crate) fn preflight(
    request: &RenderRequest,
    options: TrainingForwardOptions,
) -> Result<CompositeOptions, DomainError> {
    let mut composite = options.composite.capped();
    composite.background.validate()?;
    composite.background.preflight_f32()?;
    let n = request.scene.len() as u64;
    let (tx, ty) = composite.tile.dimensions(
        request.camera.width(),
        request.camera.height(),
        request.scene.len(),
    )?;
    let t = u64::from(tx) * u64::from(ty);
    let m = u64::from(request.camera.width()) * u64::from(request.camera.height());
    let p = n
        .checked_mul(t)
        .ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "host_bytes",
                "pair upper bound overflow",
            )
        })?
        .min(composite.max_pairs);
    let mappings = n
        .checked_mul(8)
        .and_then(|v| v.checked_add(256))
        .ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "host_bytes",
                "mapping bytes overflow",
            )
        })?;
    // The compositor bound includes all saved buffers and image; mappings are
    // produced only after its color/scratch allocations have been released.
    let stage_peak = crate::compositing::host_peak_bound(n, p, t, m)?
        .checked_add(mappings)
        .ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "host_bytes",
                "forward bytes overflow",
            )
        })?;
    let retained_upper = retained_upper_bytes(n, p, t, m, options.state_policy)?;
    if m > composite.max_pixels
        || stage_peak > composite.max_host_bytes
        || retained_upper > options.max_state_host_bytes
    {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "host_bytes",
            format!(
                "training forward needs host peak {stage_peak} and retained bound {retained_upper}"
            ),
        ));
    }
    // Reserve mapping overhead from the nested stage budgets as well.
    composite.max_host_bytes = composite.max_host_bytes.saturating_sub(mappings);
    Ok(composite.capped())
}

pub(crate) fn retained_upper_bytes(
    n: u64,
    p: u64,
    t: u64,
    m: u64,
    policy: ForwardStatePolicy,
) -> Result<u64, DomainError> {
    let base = n
        .checked_mul(8)
        .and_then(|v| v.checked_add(m.checked_mul(size_of::<crate::CompositePixel>() as u64)?))
        .and_then(|v| v.checked_add(512));
    let saved = if policy == ForwardStatePolicy::Save {
        // F03 permits Vec growth up to twice its length. F04 uses exact capacity.
        n.checked_mul(
            (size_of::<Option<crate::ProjectedTileSplat>>()
                + size_of::<crate::TileCoverage>()
                + size_of::<u32>()) as u64
                * 2,
        )
        .and_then(|v| {
            v.checked_add(p.checked_mul(
                (2 * size_of::<crate::TilePair>() + size_of::<crate::SortedTilePair>()) as u64,
            )?)
        })
        .and_then(|v| v.checked_add(t.checked_mul(size_of::<crate::TileRange>() as u64)?))
        .and_then(|v| v.checked_add(m.checked_mul(size_of::<crate::PixelCoverage>() as u64)?))
        .and_then(|v| v.checked_add(512))
    } else {
        Some(0)
    };
    base.and_then(|v| v.checked_add(saved?)).ok_or_else(|| {
        error(
            ErrorCode::ValueOutOfRange,
            "host_bytes",
            "state bytes overflow",
        )
    })
}

fn retained_bytes(
    visible_to_full: &Vec<u32>,
    full_to_visible: &Vec<u32>,
    bins: Option<&TileBins>,
    sorted: Option<&SortedRaster>,
    image: &CompositeImage,
) -> Result<u64, DomainError> {
    let mut total = 256u64;
    let add = |total: &mut u64, value: u64| -> Result<(), DomainError> {
        *total = total.checked_add(value).ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "state_host_bytes",
                "retained state byte count overflow",
            )
        })?;
        Ok(())
    };
    add(
        &mut total,
        capacity_bytes::<u32>(visible_to_full.capacity())?,
    )?;
    add(
        &mut total,
        capacity_bytes::<u32>(full_to_visible.capacity())?,
    )?;
    if let Some(bins) = bins {
        add(&mut total, bins_payload_bytes(bins)?)?;
    }
    if let Some(sorted) = sorted {
        let pair_bytes = capacity_bytes::<crate::SortedTilePair>(sorted.pairs.capacity())?;
        let range_bytes = capacity_bytes::<crate::TileRange>(sorted.tile_ranges.capacity())?;
        let pixel_bytes = capacity_bytes::<crate::PixelCoverage>(sorted.pixels.capacity())?;
        let sorted_bytes = pair_bytes
            .checked_add(range_bytes)
            .and_then(|v| v.checked_add(pixel_bytes))
            .and_then(|v| v.checked_add(256))
            .ok_or_else(|| {
                error(
                    ErrorCode::ValueOutOfRange,
                    "state_host_bytes",
                    "byte count overflow",
                )
            })?;
        add(&mut total, sorted_bytes)?;
    }
    add(
        &mut total,
        capacity_bytes::<crate::CompositePixel>(image.pixels.capacity())?
            .checked_add(256)
            .ok_or_else(|| {
                error(
                    ErrorCode::ValueOutOfRange,
                    "state_host_bytes",
                    "byte count overflow",
                )
            })?,
    )?;
    Ok(total)
}

fn capacity_bytes<T>(capacity: usize) -> Result<u64, DomainError> {
    (capacity as u64)
        .checked_mul(size_of::<T>() as u64)
        .ok_or_else(|| {
            error(
                ErrorCode::ValueOutOfRange,
                "state_host_bytes",
                "byte count overflow",
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ColorSpace, RenderPrimitive, RenderThresholds};
    use spirula_core::{
        CameraPose, GaussianSplat, OpenCvDistortion, PinholeCamera, Quat, SplatSet, try_vec3,
    };

    fn request() -> RenderRequest {
        let camera = PinholeCamera::try_new(
            16,
            12,
            16.0,
            16.0,
            8.0,
            6.0,
            OpenCvDistortion::try_new(0.0, 0.0, 0.0, 0.0).unwrap(),
            CameraPose::identity(),
        )
        .unwrap();
        let visible = GaussianSplat::try_new(
            try_vec3(0.0, 0.0, -2.0).unwrap(),
            Quat::identity(),
            try_vec3(0.0, 0.0, 0.0).unwrap(),
            0.0,
            try_vec3(0.2, 0.1, 0.0).unwrap(),
        )
        .unwrap();
        let behind = GaussianSplat::try_new(
            try_vec3(0.0, 0.0, 2.0).unwrap(),
            Quat::identity(),
            try_vec3(0.0, 0.0, 0.0).unwrap(),
            0.0,
            try_vec3(0.0, 0.2, 0.0).unwrap(),
        )
        .unwrap();
        RenderRequest::try_new(
            camera,
            SplatSet::try_from_splats(vec![visible, behind]).unwrap(),
            RenderPrimitive::Gaussian3d,
            ColorSpace::LinearRgb,
            0,
            RenderThresholds::default(),
        )
        .unwrap()
    }

    #[test]
    fn saved_state_matches_public_cpu_preview_and_maps_culled_source() {
        let request = request();
        let state = CpuTrainingForward::assert_matches_preview(
            &request,
            CompositeOptions {
                background: crate::BackgroundPolicy::Constant([0.1, 0.2, 0.3]),
                ..CompositeOptions::default()
            },
        )
        .unwrap();
        assert!(state.has_saved_intermediates());
        assert_eq!(state.visible_to_full, vec![0]);
        assert_eq!(state.full_to_visible, vec![0, NO_SOURCE]);
        assert!(state.retained_host_bytes > 0);
        state.validate().unwrap();
    }

    #[test]
    fn recompute_policy_drops_intermediates_and_can_restore_saved_state() {
        let request = request();
        let mut options = TrainingForwardOptions {
            state_policy: ForwardStatePolicy::Recompute,
            ..TrainingForwardOptions::default()
        };
        let state = CpuTrainingForward::run(&request, options).unwrap();
        assert!(!state.has_saved_intermediates());
        state.validate().unwrap();
        options.state_policy = ForwardStatePolicy::Save;
        let restored = TrainingForwardState::recompute(&request, options).unwrap();
        assert!(restored.has_saved_intermediates());
        assert_eq!(restored.image, state.image);
    }

    #[test]
    fn retained_state_budget_is_checked() {
        let err = CpuTrainingForward::run(
            &request(),
            TrainingForwardOptions {
                max_state_host_bytes: 1,
                ..TrainingForwardOptions::default()
            },
        )
        .unwrap_err();
        assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
    }

    #[test]
    fn cloned_state_reaccounts_capacity_and_rejects_corrupt_metadata() {
        let request = request();
        let saved = CpuTrainingForward::run(&request, TrainingForwardOptions::default()).unwrap();
        let mut cloned = saved.clone();
        cloned.validate().unwrap();
        cloned.full_to_visible[1] = 0;
        assert!(cloned.validate().is_err());
        let mut cloned = saved.clone();
        cloned.retained_host_bytes += 1;
        assert!(cloned.validate().is_err());
        let mut cloned = saved.clone();
        cloned.image.contract_version += 1;
        assert!(cloned.validate().is_err());
        let mut changed = request.clone();
        changed.camera = PinholeCamera::try_new(
            16,
            12,
            17.0,
            16.0,
            8.0,
            6.0,
            OpenCvDistortion::try_new(0.0, 0.0, 0.0, 0.0).unwrap(),
            CameraPose::identity(),
        )
        .unwrap();
        assert!(saved.validate_for_request(&changed).is_err());
        let cancel = CancelToken::new();
        cancel.request(spirula_core::CancelReason::User);
        assert_eq!(
            CpuTrainingForward::run_cancellable(
                &request,
                TrainingForwardOptions::default(),
                &cancel
            )
            .unwrap_err()
            .code(),
            ErrorCode::Canceled
        );
    }
}
