//! P4-F07: versioned training-forward outputs and visible/full index mapping.
//!
//! The forward state owns render intermediates, but never owns the caller's
//! scene. This keeps the state cheap to drop and gives the later backward path
//! an explicit lifetime boundary. GPU backward kernels are P4-F08+; this
//! feature establishes the CPU reference state and its parity contract first.

use crate::compositing::{
    CompositeImage, CompositeOptions, CpuCompositor, bins_payload_bytes, compose_from_sorted,
};
use crate::{CpuSortRaster, CpuTileBuilder, NO_SOURCE, RenderRequest, SortedRaster, TileBins};
use spirula_core::{ContextKey, DomainError, ErrorCode};
use std::mem::size_of;

pub const TRAINING_FORWARD_CONTRACT_VERSION: u32 = 1;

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
    /// Final retained state budget. Stage allocations use
    /// `composite.max_host_bytes` and are released before this is checked.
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
#[derive(Clone, Debug, PartialEq)]
pub struct TrainingForwardState {
    pub contract_version: u32,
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
        let mut seen = vec![false; full];
        for (visible, &source) in self.visible_to_full.iter().enumerate() {
            let source = source as usize;
            if source >= full || seen[source] || self.full_to_visible[source] != visible as u32 {
                return Err(error(
                    ErrorCode::InvalidArgument,
                    "index_mapping",
                    "visible/full index mapping is not bijective",
                ));
            }
            seen[source] = true;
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
        if self.image.width != self.width
            || self.image.height != self.height
            || self.image.pixels.len() != self.width as usize * self.height as usize
        {
            return Err(error(
                ErrorCode::InvalidArgument,
                "image",
                "training-forward image dimensions do not match state",
            ));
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
        Ok(())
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

impl CpuTrainingForward {
    /// Run the CPU reference pipeline and retain the contract needed by the
    /// later loss/VJP stages. The caller retains ownership of `request.scene`.
    pub fn run(
        request: &RenderRequest,
        options: TrainingForwardOptions,
    ) -> Result<TrainingForwardState, DomainError> {
        request.validate()?;
        if options.max_state_host_bytes == 0 {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "max_state_host_bytes",
                "state budget must be greater than zero",
            ));
        }
        let composite = options.composite.capped();
        let cutoff = request.thresholds.alpha_cutoff;
        let bins = CpuTileBuilder::build(request, composite.tile)?;
        let bins_bytes = bins_payload_bytes(&bins)?;
        let mut sort_options = composite.sort;
        sort_options.max_host_bytes = sort_options
            .max_host_bytes
            .min(composite.max_host_bytes.saturating_sub(bins_bytes));
        let sorted = CpuSortRaster::build(&bins, cutoff, sort_options)?;
        let colors = crate::compositing::collect_scene_sh0_colors(request)?;
        let image = compose_from_sorted(
            &bins,
            &sorted,
            &colors,
            cutoff,
            request.thresholds.early_out_transmittance,
            composite,
        )?;

        let full_splat_count = u32::try_from(request.scene.len()).map_err(|_| {
            error(
                ErrorCode::ValueOutOfRange,
                "full_splat_count",
                "full splat count exceeds u32",
            )
        })?;
        let mut visible_to_full = Vec::new();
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
}
