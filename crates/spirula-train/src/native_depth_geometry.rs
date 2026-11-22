//! FT4 active depth geometry bilagrid: GT-side 8×8×4 / C=2 + per-slot scalars.
//!
//! Pins TrainerCore enablement, EngineBilagrid init/forward/VJP/AdaGrad+TV, and
//! EngineLoss depth supervision. Live normal sidecars are owned by
//! [`crate::NativeNormalGeometry`] and may coexist.

use std::collections::BTreeMap;

use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode, TrainConfig};
use spirula_io::colmap::ParsedDataset;
use spirula_io::{
    AdmittedDepthSidecar, MAX_ENCODED_BYTES, bind_geometry_sidecar_contents, decode_depth16_bytes,
    depth_sidecar_path_table_bytes, normalize_depth16,
};
use spirula_render::PixelGradient;

use crate::fixed_depth_bilagrid::{
    depth_bilagrid_forward, depth_bilagrid_vjp_grid, depth_inverse_median_scalar,
};
use crate::native_appearance_optim::adagrad_step;
use crate::native_depth_loss::{
    NativeDepthLossOutput, native_depth_supervision_cpu_with_pixel_valid,
};
use crate::native_loss_weights::effective_loss_scales;
use crate::native_normal_loss::depth_normal_pixel_valid_from_saturation;

pub const NATIVE_DEPTH_GEOMETRY_CONTRACT: &str = "native-depth-geometry-v1";
const DEPTH_CHANNELS: usize = 2;
/// cos(85°) floor from pinned `lin_to_ray_depth`.
const RAY_DEPTH_FACTOR_MIN: f32 = 0.08715574;

fn err(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("depth geometry")
        .with_context(ContextKey::Field, field)
        .expect("field")
}

#[derive(Clone, Debug)]
pub struct NativeDepthGeometryLayout {
    pub ncam: usize,
    pub layers: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub channels: usize,
    pub grid_cells: usize,
    pub retained_bytes: u64,
    /// Conservative one-frame transient peak for setup admission (not retained).
    pub step_staging_bytes: u64,
    pub path_table_bytes: u64,
    pub max_encoded_bytes: u64,
    pub max_depth_pixels: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeDepthGeometrySetupBytes {
    pub retained_bytes: u64,
    pub step_staging_bytes: u64,
}

impl NativeDepthGeometrySetupBytes {
    pub fn total_setup_peak(self) -> Result<u64, DomainError> {
        self.retained_bytes
            .checked_add(self.step_staging_bytes)
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "depth_geometry_bytes",
                    "depth geometry setup peak overflow",
                )
            })
    }
}

/// Corrected GT depth plus rematerialization-free VJP inputs.
#[derive(Clone, Debug)]
pub struct NativeDepthCorrectedGt {
    pub post: Vec<f32>,
    pub pre: Vec<f32>,
    pub scalar: f32,
}

/// Per-step depth geometry optimizer state (FP32 AdaGrad).
pub struct NativeDepthGeometry {
    layout: NativeDepthGeometryLayout,
    frame_to_slot: BTreeMap<usize, usize>,
    depth_sidecars: BTreeMap<usize, AdmittedDepthSidecar>,
    content_digest: [u8; 32],
    pub grid: Vec<f32>,
    pub grid_accum: Vec<f32>,
    grid_grads_staging: Vec<f32>,
    /// Committed inverse-median scalars (lifecycle publish only).
    pub scalars: Vec<f32>,
    /// Step-local scalar staging; discarded on failed/cancelled steps.
    scalars_staging: Vec<f32>,
    bilagrid_lr: f32,
    tv_weight: f32,
    depth_weight: f32,
    input_depth_is_ray_depth: bool,
    enabled_grid: bool,
}

impl NativeDepthGeometryLayout {
    pub fn for_config(
        config: &TrainConfig,
        n_post_frames: usize,
        max_depth_pixels: u64,
        path_table_bytes: u64,
        max_encoded_bytes: u64,
    ) -> Result<Self, DomainError> {
        if n_post_frames == 0 {
            return Err(err(
                ErrorCode::InvalidArgument,
                "post_frames",
                "depth geometry requires at least one train-split post frame slot",
            ));
        }
        let shape = config.bilagrid_shape_geometry;
        let layers = shape[2].max(1) as usize;
        let grid_h = shape[1].max(1) as usize;
        let grid_w = shape[0].max(1) as usize;
        let enabled_grid = depth_grid_enabled(config);
        let grid_cells = if enabled_grid {
            n_post_frames
                .checked_mul(layers)
                .and_then(|v| v.checked_mul(grid_h))
                .and_then(|v| v.checked_mul(grid_w))
                .and_then(|v| v.checked_mul(DEPTH_CHANNELS))
                .ok_or_else(|| {
                    err(
                        ErrorCode::AllocationFailed,
                        "bilagrid_shape_geometry",
                        "depth bilagrid cell count overflow",
                    )
                })?
        } else {
            0
        };
        // Retained: params+accum+grads (+ scalars committed+staging when grid on) + path table.
        // Do not charge permanent per-frame decode/plane peaks here.
        let float_count = if enabled_grid {
            let scalar_floats = n_post_frames.checked_mul(2).ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "depth_geometry_bytes",
                    "depth scalar table overflow",
                )
            })?;
            grid_cells
                .checked_mul(3)
                .and_then(|v| v.checked_add(scalar_floats))
                .ok_or_else(|| {
                    err(
                        ErrorCode::AllocationFailed,
                        "depth_geometry_bytes",
                        "depth geometry float payload overflow",
                    )
                })?
        } else {
            0
        };
        let float_bytes = (float_count as u64).checked_mul(4).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "depth_geometry_bytes",
                "depth geometry byte payload overflow",
            )
        })?;
        let retained_bytes = float_bytes
            .checked_add(path_table_bytes)
            .and_then(|bytes| bytes.checked_add(size_of::<[u8; 32]>() as u64))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "depth_geometry_bytes",
                    "depth retained bytes overflow",
                )
            })?;
        let step_staging_bytes =
            depth_runtime_transient_peak_bytes(config, max_depth_pixels, max_encoded_bytes)?;
        Ok(Self {
            ncam: n_post_frames,
            layers,
            grid_h,
            grid_w,
            channels: DEPTH_CHANNELS,
            grid_cells,
            retained_bytes,
            step_staging_bytes,
            path_table_bytes,
            max_encoded_bytes,
            max_depth_pixels,
        })
    }

    pub fn runtime_transient_peak_bytes(&self, config: &TrainConfig) -> Result<u64, DomainError> {
        depth_runtime_transient_peak_bytes(config, self.max_depth_pixels, self.max_encoded_bytes)
    }
}

/// One-frame transient host peak for encoded PNG, source/normalized u16 depth
/// planes, median/Pearson scratch, simultaneous `render_depth`, and optional
/// image_grad / saturation mask.
pub fn depth_runtime_transient_peak_bytes(
    config: &TrainConfig,
    max_depth_pixels: u64,
    max_encoded_bytes: u64,
) -> Result<u64, DomainError> {
    let u16_plane = max_depth_pixels.checked_mul(2).ok_or_else(|| {
        err(
            ErrorCode::AllocationFailed,
            "depth_geometry_staging",
            "depth u16 plane overflow",
        )
    })?;
    let f32_plane = max_depth_pixels.checked_mul(4).ok_or_else(|| {
        err(
            ErrorCode::AllocationFailed,
            "depth_geometry_staging",
            "depth f32 plane overflow",
        )
    })?;
    // source u16 + normalized u16 + pre + post + v_ref + median vals + xs + ys
    // + render_depth (co-resident with Pearson scratch) + mask(~1)
    let planes = u16_plane
        .checked_mul(2)
        .and_then(|v| v.checked_add(f32_plane.checked_mul(6)?))
        .and_then(|v| v.checked_add(max_depth_pixels)) // mask bytes
        .ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "depth_geometry_staging",
                "depth plane/loss scratch overflow",
            )
        })?;
    let mut peak = max_encoded_bytes.checked_add(planes).ok_or_else(|| {
        err(
            ErrorCode::AllocationFailed,
            "depth_geometry_staging",
            "depth encoded+planes overflow",
        )
    })?;
    if depth_grid_enabled(config) {
        let shape = config.bilagrid_shape_geometry;
        let image_grad = (shape[2].max(1) as u64)
            .checked_mul(shape[1].max(1) as u64)
            .and_then(|v| v.checked_mul(shape[0].max(1) as u64))
            .and_then(|v| v.checked_mul(DEPTH_CHANNELS as u64))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "depth_geometry_staging",
                    "depth image_grad overflow",
                )
            })?;
        peak = peak.checked_add(image_grad).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "depth_geometry_staging",
                "depth transient peak overflow",
            )
        })?;
    }
    Ok(peak)
}

impl NativeDepthGeometry {
    pub fn layout(&self) -> &NativeDepthGeometryLayout {
        &self.layout
    }

    pub fn retained_host_bytes(&self) -> u64 {
        self.layout.retained_bytes
    }

    pub(crate) fn content_digest(&self) -> [u8; 32] {
        self.content_digest
    }

    pub fn step_staging_bytes(&self) -> u64 {
        self.layout.step_staging_bytes
    }

    pub fn depth_weight(&self) -> f32 {
        self.depth_weight
    }

    pub fn slot_for_frame_index(&self, frame_index: usize) -> Result<usize, DomainError> {
        self.frame_to_slot
            .get(&frame_index)
            .copied()
            .ok_or_else(|| {
                err(
                    ErrorCode::InvalidArgument,
                    "frame_index",
                    "training frame has no depth geometry slot",
                )
            })
    }

    pub fn try_new(
        config: &TrainConfig,
        dataset: &ParsedDataset,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        cancel.check()?;
        if !depth_supervision_enabled(config) {
            return Err(err(
                ErrorCode::InvalidArgument,
                "depth_supervision_weight",
                "NativeDepthGeometry::try_new requires depth_supervision_weight>0 and load_depths",
            ));
        }
        admit_native_depth_geometry_config(config)?;
        admit_native_depth_geometry_with_dataset(config, dataset, cancel)?;
        let activity = spirula_io::probe_trainer_core_aux_activity(dataset, config, cancel)?;
        if !activity.has_depth {
            return Err(err(
                ErrorCode::InvalidArgument,
                "load_depths",
                "depth supervision requires admitted depth sidecars on the train split",
            ));
        }
        let enabled_grid = depth_grid_enabled(config);
        let mut depth_sidecars = resolve_train_depth_sidecars(dataset, config, cancel)?;
        let content_digest = bind_geometry_sidecar_contents(&mut depth_sidecars, cancel)?;
        let path_table_bytes = depth_sidecar_path_table_bytes(&depth_sidecars)?;
        let max_encoded_bytes = depth_sidecars
            .values()
            .map(|s| s.encoded_len)
            .max()
            .unwrap_or(0)
            .min(MAX_ENCODED_BYTES);
        let mut max_pixels = 0u64;
        let mut frame_to_slot = BTreeMap::new();
        for (slot, &frame_index) in dataset.split.train.iter().enumerate() {
            if slot.is_multiple_of(256) {
                cancel.check()?;
            }
            if frame_index >= dataset.frames.len() {
                return Err(err(
                    ErrorCode::IntegrityMismatch,
                    "train_split",
                    "train split references unknown frame index",
                ));
            }
            if frame_to_slot.insert(frame_index, slot).is_some() {
                return Err(err(
                    ErrorCode::IntegrityMismatch,
                    "train_split",
                    "duplicate train frame index in split",
                ));
            }
            let frame = &dataset.frames[frame_index];
            let pixels = (frame.width as u64)
                .checked_mul(frame.height as u64)
                .ok_or_else(|| {
                    err(
                        ErrorCode::AllocationFailed,
                        "depth",
                        "train frame depth pixel bound overflow",
                    )
                })?;
            max_pixels = max_pixels.max(pixels);
        }
        let layout = NativeDepthGeometryLayout::for_config(
            config,
            frame_to_slot.len(),
            max_pixels,
            path_table_bytes,
            max_encoded_bytes,
        )?;
        // Default None → axial depth for pinhole (pinned resolve_ray_depth majority).
        let input_depth_is_ray_depth = config.input_depth_is_ray_depth.unwrap_or(false);
        let grid_cells = if enabled_grid { layout.grid_cells } else { 0 };
        let n_scalars = if enabled_grid { layout.ncam } else { 0 };
        Ok(Self {
            layout,
            frame_to_slot,
            depth_sidecars,
            content_digest,
            grid: vec![0.0f32; grid_cells],
            grid_accum: vec![0.0f32; grid_cells],
            grid_grads_staging: vec![0.0f32; grid_cells],
            scalars: vec![0.0f32; n_scalars],
            scalars_staging: vec![0.0f32; n_scalars],
            bilagrid_lr: config.bilagrid_adagrad_depth_lr,
            tv_weight: config.bilagrid_tv_loss_weight_geometry,
            depth_weight: config.depth_supervision_weight,
            input_depth_is_ray_depth,
            enabled_grid,
        })
    }

    pub fn grid_enabled(&self) -> bool {
        self.enabled_grid
    }

    pub fn grid(&self) -> &[f32] {
        &self.grid
    }

    pub fn grid_accum(&self) -> &[f32] {
        &self.grid_accum
    }

    pub fn scalars(&self) -> &[f32] {
        &self.scalars
    }

    pub fn discard_step_staging(&mut self) {
        self.grid_grads_staging.fill(0.0);
        self.scalars_staging.copy_from_slice(&self.scalars);
    }

    /// Load PNG16 depth (or zero sentinel), cast to float, optional pinhole
    /// linear→ray, bilagrid GT correction. Stages the median scalar until publish.
    #[allow(clippy::too_many_arguments)]
    pub fn load_and_correct_gt_depth(
        &mut self,
        frame_index: usize,
        width: u32,
        height: u32,
        fx: f32,
        fy: f32,
        cx: f32,
        cy: f32,
        cancel: &CancelToken,
    ) -> Result<NativeDepthCorrectedGt, DomainError> {
        cancel.check()?;
        let slot = self.slot_for_frame_index(frame_index)?;
        let pixels = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "depth",
                    "depth plane pixel count overflow",
                )
            })?;
        let mut pre = match self.depth_sidecars.get(&frame_index) {
            None => vec![0.0f32; pixels],
            Some(side) => {
                let bytes = side.read_verified(cancel)?;
                let (src_w, src_h, samples) = decode_depth16_bytes(&bytes)?;
                if src_w != width || src_h != height {
                    return Err(err(
                        ErrorCode::UnimplementedOption,
                        "depth",
                        format!(
                            "GT depth {src_w}x{src_h} does not match render frame {width}x{height}; shared resampling is not implemented"
                        ),
                    ));
                }
                let mut plane_u16 = vec![0u16; pixels];
                normalize_depth16(&samples, src_w, src_h, 0, width, height, &mut plane_u16)?;
                // EngineCommon.h: depth uint16 → float is cast-only (not /65535).
                plane_u16.iter().map(|&v| f32::from(v)).collect()
            }
        };
        if !self.input_depth_is_ray_depth {
            pinhole_linear_depth_to_ray_inplace(&mut pre, width, height, fx, fy, cx, cy, cancel)?;
        }
        if !self.enabled_grid {
            return Ok(NativeDepthCorrectedGt {
                post: pre.clone(),
                pre,
                scalar: 1.0,
            });
        }
        let scalar = depth_inverse_median_scalar(&pre);
        self.scalars_staging[slot] = scalar;
        let mut post = vec![0.0f32; pre.len()];
        depth_bilagrid_forward(
            &pre,
            &self.grid,
            scalar,
            slot as i32,
            height as usize,
            width as usize,
            self.layout.ncam,
            self.layout.layers,
            self.layout.grid_h,
            self.layout.grid_w,
            &mut post,
        );
        Ok(NativeDepthCorrectedGt { post, pre, scalar })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_depth_loss(
        &self,
        render_depth: &[f32],
        corrected_gt: &[f32],
        weight: f32,
        render_rgb: Option<&[[f32; 3]]>,
        ref_rgb: Option<&[[f32; 3]]>,
        saturation_threshold: f32,
        gradients: &mut [PixelGradient],
    ) -> Result<NativeDepthLossOutput, DomainError> {
        self.apply_masked_depth_loss(
            render_depth,
            corrected_gt,
            weight,
            render_rgb,
            ref_rgb,
            saturation_threshold,
            None,
            gradients,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_masked_depth_loss(
        &self,
        render_depth: &[f32],
        corrected_gt: &[f32],
        weight: f32,
        render_rgb: Option<&[[f32; 3]]>,
        ref_rgb: Option<&[[f32; 3]]>,
        saturation_threshold: f32,
        mask: Option<&[bool]>,
        gradients: &mut [PixelGradient],
    ) -> Result<NativeDepthLossOutput, DomainError> {
        let n_pix = render_depth.len();
        if mask.is_some_and(|mask| mask.len() != n_pix) {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "load_masks",
                "depth supervision mask shape differs from the RGB frame",
            ));
        }
        let mut pixel_valid_buf = vec![true; n_pix];
        let pixel_valid = if saturation_threshold > 0.0 {
            let (Some(rr), Some(gr)) = (render_rgb, ref_rgb) else {
                return Err(err(
                    ErrorCode::InvalidArgument,
                    "loss_saturation_threshold",
                    "saturation mask requires render and GT RGB planes",
                ));
            };
            if rr.len() != n_pix || gr.len() != n_pix {
                return Err(err(
                    ErrorCode::IntegrityMismatch,
                    "loss_saturation_threshold",
                    "saturation RGB plane length mismatch",
                ));
            }
            depth_normal_pixel_valid_from_saturation(
                rr,
                gr,
                saturation_threshold,
                mask,
                &mut pixel_valid_buf,
            );
            Some(pixel_valid_buf.as_slice())
        } else {
            mask
        };
        native_depth_supervision_cpu_with_pixel_valid(
            render_depth,
            corrected_gt,
            weight,
            pixel_valid,
            gradients,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn backward_grid(
        &mut self,
        v_ref_depth: &[f32],
        pre_depth: &[f32],
        scalar: f32,
        frame_index: usize,
        height: usize,
        width: usize,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        cancel.check()?;
        if !self.enabled_grid {
            return Ok(());
        }
        let slot = self.slot_for_frame_index(frame_index)?;
        let per_cam = self.layout.layers * self.layout.grid_h * self.layout.grid_w * DEPTH_CHANNELS;
        let mut image_grad = vec![0.0f32; per_cam];
        depth_bilagrid_vjp_grid(
            v_ref_depth,
            pre_depth,
            &self.grid,
            scalar,
            slot as i32,
            height,
            width,
            self.layout.ncam,
            self.layout.layers,
            self.layout.grid_h,
            self.layout.grid_w,
            &mut image_grad,
        );
        let base = slot * per_cam;
        for (i, g) in image_grad.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.check()?;
            }
            if g.is_finite() && *g != 0.0 {
                self.grid_grads_staging[base + i] += g;
            }
        }
        Ok(())
    }

    pub fn prepare_optim_step(&mut self, cancel: &CancelToken) -> Result<(), DomainError> {
        cancel.check()?;
        if !self.enabled_grid || self.tv_weight <= 0.0 {
            return Ok(());
        }
        let per_cam = self.layout.layers * self.layout.grid_h * self.layout.grid_w * DEPTH_CHANNELS;
        for slot in 0..self.layout.ncam {
            if slot.is_multiple_of(8) {
                cancel.check()?;
            }
            let base = slot * per_cam;
            bilagrid_depth_tv_grads_slot(
                &self.grid[base..base + per_cam],
                &mut self.grid_grads_staging[base..base + per_cam],
                self.layout.layers,
                self.layout.grid_h,
                self.layout.grid_w,
                self.tv_weight,
                self.layout.ncam,
            );
        }
        Ok(())
    }

    pub fn publish_optim_step(&mut self) {
        if self.enabled_grid {
            self.scalars.copy_from_slice(&self.scalars_staging);
            if self.bilagrid_lr > 0.0 {
                let per_cam =
                    self.layout.layers * self.layout.grid_h * self.layout.grid_w * DEPTH_CHANNELS;
                for slot in 0..self.layout.ncam {
                    let base = slot * per_cam;
                    adagrad_step(
                        &mut self.grid[base..base + per_cam],
                        &mut self.grid_grads_staging[base..base + per_cam],
                        &mut self.grid_accum[base..base + per_cam],
                        self.bilagrid_lr,
                    );
                }
            } else {
                self.grid_grads_staging.fill(0.0);
            }
        }
    }
}

/// Pinhole / NONE linear (z) depth → ray depth, matching pinned lin_to_ray_depth.
#[allow(clippy::too_many_arguments)]
pub fn pinhole_linear_depth_to_ray_inplace(
    depth: &mut [f32],
    width: u32,
    height: u32,
    fx: f32,
    fy: f32,
    cx: f32,
    cy: f32,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    cancel.check()?;
    if fx <= 0.0 || fy <= 0.0 || !fx.is_finite() || !fy.is_finite() {
        return Err(err(
            ErrorCode::InvalidArgument,
            "intrinsics",
            "pinhole linear→ray depth requires positive finite fx/fy",
        ));
    }
    let w = width as usize;
    let h = height as usize;
    if depth.len() != w * h {
        return Err(err(
            ErrorCode::IntegrityMismatch,
            "depth",
            "depth plane size mismatch for linear→ray",
        ));
    }
    for y in 0..h {
        if y.is_multiple_of(32) {
            cancel.check()?;
        }
        for x in 0..w {
            let i = y * w + x;
            let z = depth[i];
            if !z.is_finite() || z <= 0.0 {
                depth[i] = 0.0;
                continue;
            }
            let u = (x as f32 + 0.5 - cx) / fx;
            let v = (y as f32 + 0.5 - cy) / fy;
            let factor = (1.0 + u * u + v * v).sqrt().recip();
            depth[i] = if factor > RAY_DEPTH_FACTOR_MIN {
                z / factor
            } else {
                0.0
            };
        }
    }
    Ok(())
}

fn bilagrid_depth_tv_grads_slot(
    grid_slot: &[f32],
    grads_slot: &mut [f32],
    layers: usize,
    grid_h: usize,
    grid_w: usize,
    tv_weight: f32,
    n_grids: usize,
) {
    if tv_weight <= 0.0 || n_grids == 0 {
        return;
    }
    let channels = DEPTH_CHANNELS;
    let per_cam = layers * grid_h * grid_w * channels;
    if grid_slot.len() != per_cam || grads_slot.len() != per_cam {
        return;
    }
    let s = tv_weight / (6.0 * n_grids as f32);
    let sx = if grid_w > 1 {
        s / (layers * grid_h * (grid_w - 1)) as f32
    } else {
        0.0
    };
    let sy = if grid_h > 1 {
        s / (layers * (grid_h - 1) * grid_w) as f32
    } else {
        0.0
    };
    let sz = if layers > 1 {
        s / ((layers - 1) * grid_h * grid_w) as f32
    } else {
        0.0
    };
    for z in 0..layers {
        for y in 0..grid_h {
            for x in 0..grid_w {
                for c in 0..channels {
                    let idx = ((z * grid_h + y) * grid_w + x) * channels + c;
                    let v = grid_slot[idx];
                    let mut g = 0.0f32;
                    if x > 0 {
                        g += (v - grid_slot[idx - channels]) * sx;
                    }
                    if x + 1 < grid_w {
                        g += (v - grid_slot[idx + channels]) * sx;
                    }
                    if y > 0 {
                        g += (v - grid_slot[idx - grid_w * channels]) * sy;
                    }
                    if y + 1 < grid_h {
                        g += (v - grid_slot[idx + grid_w * channels]) * sy;
                    }
                    if z > 0 {
                        g += (v - grid_slot[idx - grid_h * grid_w * channels]) * sz;
                    }
                    if z + 1 < layers {
                        g += (v - grid_slot[idx + grid_h * grid_w * channels]) * sz;
                    }
                    if g.is_finite() {
                        grads_slot[idx] += g;
                    }
                }
            }
        }
    }
}

pub fn depth_supervision_enabled(config: &TrainConfig) -> bool {
    config.load_depths && config.depth_supervision_weight > 0.0
}

pub fn depth_grid_enabled(config: &TrainConfig) -> bool {
    depth_supervision_enabled(config)
        && config.use_bilateral_grid_for_geometry
        && if config.use_adagrad_bilagrid_optim {
            config.bilagrid_adagrad_depth_lr > 0.0
        } else {
            config.bilagrid_depth_lr > 0.0
        }
}

pub fn depth_geometry_enabled(config: &TrainConfig) -> bool {
    depth_supervision_enabled(config)
}

pub fn admit_native_depth_geometry_config(config: &TrainConfig) -> Result<(), DomainError> {
    if !depth_supervision_enabled(config) {
        return Ok(());
    }
    if config.quantization_level != 0 && config.quantization_level != 1 {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "quantization_level",
            "depth supervision admits quantization_level 0 or 1",
        ));
    }
    if config.quantization_level == 1 && !config.use_fused_proj_bwd_optim {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "quantization_level",
            "depth supervision with quantization_level=1 requires use_fused_proj_bwd_optim=true",
        ));
    }
    if config.warp_to_pinhole || config.warp_spherical_to_pinhole {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "warp_to_pinhole",
            "depth supervision admits only no-warp pinhole inputs; disable warp_to_pinhole and warp_spherical_to_pinhole",
        ));
    }
    // Default load_normals / positive normal weights without sidecars stay inert
    // (TrainerCore has_normal). Live normals are owned by NativeNormalGeometry.
    if config.mean_median_depth_weight > 0.0 {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "mean_median_depth_weight",
            "mean/median depth terms are unsupported on this depth geometry slice",
        ));
    }
    if depth_grid_enabled(config) {
        if !config.use_adagrad_bilagrid_optim {
            return Err(err(
                ErrorCode::UnimplementedOption,
                "use_adagrad_bilagrid_optim",
                "depth geometry grid admits only AdaGrad (use_adagrad_bilagrid_optim=true)",
            ));
        }
        if config.bilagrid_shape_geometry != [8, 8, 4] {
            return Err(err(
                ErrorCode::UnimplementedOption,
                "bilagrid_shape_geometry",
                "depth geometry admits only bilagrid_shape_geometry [8,8,4]",
            ));
        }
        if config.bilagrid_adagrad_depth_lr < 0.0 {
            return Err(err(
                ErrorCode::InvalidArgument,
                "bilagrid_adagrad_depth_lr",
                "depth AdaGrad learning rate must be non-negative",
            ));
        }
    }
    Ok(())
}

/// Dataset-aware depth admission: single-scale loss only.
pub fn admit_native_depth_geometry_with_dataset(
    config: &TrainConfig,
    dataset: &ParsedDataset,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    if !depth_supervision_enabled(config) {
        return Ok(());
    }
    admit_native_depth_geometry_config(config)?;
    cancel.check()?;
    if !(0..=3).contains(&config.num_loss_scales) {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "num_loss_scales",
            "depth supervision admits config num_loss_scales in 0..=3",
        ));
    }
    let api_levels = config.num_loss_scales + 1;
    for &fi in &dataset.split.train {
        cancel.check()?;
        let frame = &dataset.frames[fi];
        let levels = effective_loss_scales(
            api_levels,
            config.loss_scale_min_pixels,
            frame.width,
            frame.height,
        );
        if levels > 1 {
            return Err(err(
                ErrorCode::UnimplementedOption,
                "num_loss_scales",
                format!(
                    "depth supervision admits only single-scale loss; effective levels={levels} for {}x{}",
                    frame.width, frame.height
                ),
            ));
        }
    }
    Ok(())
}

pub fn native_depth_geometry_setup_parts(
    config: &TrainConfig,
    dataset: &ParsedDataset,
) -> Result<NativeDepthGeometrySetupBytes, DomainError> {
    if !depth_supervision_enabled(config) {
        return Ok(NativeDepthGeometrySetupBytes {
            retained_bytes: 0,
            step_staging_bytes: 0,
        });
    }
    let cancel = CancelToken::new();
    admit_native_depth_geometry_with_dataset(config, dataset, &cancel)?;
    let sidecars = resolve_train_depth_sidecars(dataset, config, &cancel)?;
    let path_table_bytes = depth_sidecar_path_table_bytes(&sidecars)?;
    let max_encoded = sidecars
        .values()
        .map(|s| s.encoded_len)
        .max()
        .unwrap_or(0)
        .min(MAX_ENCODED_BYTES);
    let n = dataset.split.train.len();
    let mut max_pixels = 0u64;
    for &fi in &dataset.split.train {
        let f = &dataset.frames[fi];
        max_pixels = max_pixels.max(u64::from(f.width) * u64::from(f.height));
    }
    let layout = NativeDepthGeometryLayout::for_config(
        config,
        n,
        max_pixels,
        path_table_bytes,
        max_encoded,
    )?;
    Ok(NativeDepthGeometrySetupBytes {
        retained_bytes: layout.retained_bytes,
        step_staging_bytes: layout.step_staging_bytes,
    })
}

fn resolve_train_depth_sidecars(
    dataset: &ParsedDataset,
    config: &TrainConfig,
    cancel: &CancelToken,
) -> Result<BTreeMap<usize, AdmittedDepthSidecar>, DomainError> {
    cancel.check()?;
    spirula_io::admit_active_depth_sidecars(dataset, config, cancel)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spirula_io::temp_harness::TempHarness;

    fn tiny_dataset_with_depth() -> (ParsedDataset, TempHarness) {
        let ds = spirula_io::load_colmap_dataset(
            &std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../fixtures/datasets/tiny-colmap"),
            &spirula_io::ColmapLoadConfig::default(),
            None,
        )
        .unwrap();
        let temp = TempHarness::new().unwrap();
        let mut moved = ds.clone();
        moved.dataset_dir = temp.path().to_path_buf();
        let img = temp.child("images/tiny.png").unwrap();
        std::fs::create_dir_all(img.parent().unwrap()).unwrap();
        std::fs::copy(&ds.frames[0].path, &img).unwrap();
        moved.frames[0].path = img;
        let depth = temp.child("depths/tiny.png").unwrap();
        std::fs::create_dir_all(depth.parent().unwrap()).unwrap();
        let fixture_depth = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/images/ft4_geometry_depth_64x48.png");
        assert!(
            fixture_depth.is_file(),
            "tracked geometry depth PNG required at {}",
            fixture_depth.display()
        );
        std::fs::copy(&fixture_depth, &depth).unwrap();
        (moved, temp)
    }

    fn depth_config() -> TrainConfig {
        TrainConfig {
            quantization_level: 0,
            use_ppisp: true,
            use_bilateral_grid: true,
            use_bilateral_grid_for_geometry: true,
            use_adagrad_bilagrid_optim: true,
            load_depths: true,
            load_normals: true, // default-like; inactive without normal sidecars
            depth_supervision_weight: 0.1,
            normal_supervision_weight: 0.01,
            bilagrid_shape_geometry: [8, 8, 4],
            bilagrid_adagrad_depth_lr: 0.04,
            bilagrid_tv_loss_weight_geometry: 10.0,
            warp_to_pinhole: false,
            warp_spherical_to_pinhole: false,
            // Axial GT → ray convert (matches C++ resolve for pinhole tiny).
            input_depth_is_ray_depth: Some(false),
            num_loss_scales: 0,
            ..Default::default()
        }
    }

    #[test]
    fn transient_peak_covers_render_depth_and_scratch() {
        let pixels = 64u64 * 48;
        let peak = depth_runtime_transient_peak_bytes(&depth_config(), pixels, 4096).unwrap();
        let render_plane = pixels * 4;
        // Encoded + u16*2 + f32*6 (includes render_depth) + mask + image_grad.
        assert!(peak >= 4096 + render_plane * 6 + pixels);
        let without_render = peak.checked_sub(render_plane).unwrap();
        assert!(without_render < peak);
    }

    #[test]
    fn init_zero_grid_and_scalars() {
        let (ds, _tmp) = tiny_dataset_with_depth();
        let app = NativeDepthGeometry::try_new(&depth_config(), &ds, &CancelToken::new()).unwrap();
        assert!(app.grid.iter().all(|&v| v == 0.0));
        assert!(app.scalars.iter().all(|&v| v == 0.0));
        assert_eq!(app.layout().layers, 4);
        assert_eq!(app.layout().grid_h, 8);
        assert_eq!(app.layout().grid_w, 8);
        assert_eq!(app.layout().channels, 2);
        assert!(app.layout().path_table_bytes > 0);
        assert!(app.retained_host_bytes() > 0);
    }

    #[test]
    fn cpp_checkpoint_scalar_and_init_grid() {
        let (ds, _tmp) = tiny_dataset_with_depth();
        let mut app =
            NativeDepthGeometry::try_new(&depth_config(), &ds, &CancelToken::new()).unwrap();
        assert_eq!(app.grid().len(), 512);
        assert!(app.grid().iter().all(|&v| v == 0.0));
        assert!(app.grid_accum().iter().all(|&v| v == 0.0));
        let frame = &ds.frames[ds.split.train[0]];
        let corrected = app
            .load_and_correct_gt_depth(
                ds.split.train[0],
                frame.width,
                frame.height,
                frame.intrins[0],
                frame.intrins[1],
                frame.intrins[2],
                frame.intrins[3],
                &CancelToken::new(),
            )
            .unwrap();
        // Staging only until publish.
        assert!(app.scalars().iter().all(|&v| v == 0.0));
        // C++ eng.bg.depth.scalars.npy (FP32 bits of 0.004653529264032841).
        let expected = f32::from_bits(0x3b987ca2);
        assert!(
            (corrected.scalar - expected).abs() < 1e-6,
            "scalar {} vs {expected}",
            corrected.scalar
        );
        app.publish_optim_step();
        assert!((app.scalars()[0] - expected).abs() < 1e-6);
    }

    #[test]
    fn discard_restores_scalar_staging_and_preserves_params() {
        let (ds, _tmp) = tiny_dataset_with_depth();
        let mut app =
            NativeDepthGeometry::try_new(&depth_config(), &ds, &CancelToken::new()).unwrap();
        app.grid[0] = 0.25;
        app.grid_accum[0] = 1.5;
        app.grid_grads_staging[0] = 9.0;
        app.scalars[0] = 0.1;
        app.scalars_staging[0] = 0.9;
        app.discard_step_staging();
        assert_eq!(app.grid[0], 0.25);
        assert_eq!(app.grid_accum[0], 1.5);
        assert_eq!(app.grid_grads_staging[0], 0.0);
        assert_eq!(app.scalars_staging[0], 0.1);
        assert_eq!(app.scalars[0], 0.1);
    }

    #[test]
    fn publish_updates_then_clears_grads() {
        let (ds, _tmp) = tiny_dataset_with_depth();
        let mut app =
            NativeDepthGeometry::try_new(&depth_config(), &ds, &CancelToken::new()).unwrap();
        app.grid_grads_staging[0] = 1.0;
        app.scalars_staging[0] = 0.5;
        let before = app.grid[0];
        app.publish_optim_step();
        assert!(app.grid[0] < before || app.grid_accum[0] > 0.0);
        assert_eq!(app.grid_grads_staging[0], 0.0);
        assert_eq!(app.scalars[0], 0.5);
    }

    #[test]
    fn live_normal_sidecar_coexists_with_depth() {
        let (ds, tmp) = tiny_dataset_with_depth();
        let normal = tmp.child("normals/tiny.png").unwrap();
        std::fs::create_dir_all(normal.parent().unwrap()).unwrap();
        std::fs::copy(
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../fixtures/images/ft4_geometry_normal_64x48.png"),
            &normal,
        )
        .unwrap();
        let mut c = depth_config();
        c.load_normals = true;
        c.normal_supervision_weight = 0.01;
        NativeDepthGeometry::try_new(&c, &ds, &CancelToken::new()).unwrap();
    }

    #[test]
    fn geometry_flag_off_keeps_supervision_without_grid() {
        let mut c = depth_config();
        c.use_bilateral_grid_for_geometry = false;
        assert!(depth_supervision_enabled(&c));
        assert!(!depth_grid_enabled(&c));
        admit_native_depth_geometry_config(&c).unwrap();
        let (ds, _tmp) = tiny_dataset_with_depth();
        let app = NativeDepthGeometry::try_new(&c, &ds, &CancelToken::new()).unwrap();
        assert!(!app.grid_enabled());
        assert!(app.grid.is_empty());
        assert_eq!(app.depth_weight(), 0.1);
        assert!(app.retained_host_bytes() > 0); // path table
    }

    #[test]
    fn default_no_depth_weight_is_inactive() {
        let c = TrainConfig::default();
        assert!(!depth_supervision_enabled(&c));
        assert!(!depth_grid_enabled(&c));
        admit_native_depth_geometry_config(&c).unwrap();
    }

    #[test]
    fn multiscale_loss_rejected_before_allocate() {
        let (ds, _tmp) = tiny_dataset_with_depth();
        let mut c = depth_config();
        c.num_loss_scales = 1; // API levels = 2
        c.loss_scale_min_pixels = 0; // keep resolver from collapsing tiny frames to 1
        match admit_native_depth_geometry_with_dataset(&c, &ds, &CancelToken::new()) {
            Ok(()) => panic!("multi-scale depth must reject"),
            Err(err) => {
                assert_eq!(
                    err.context_value(ContextKey::Field),
                    Some("num_loss_scales")
                )
            }
        }
    }

    #[test]
    fn changed_depth_file_fails_safely() {
        let (ds, tmp) = tiny_dataset_with_depth();
        let mut app =
            NativeDepthGeometry::try_new(&depth_config(), &ds, &CancelToken::new()).unwrap();
        let depth_path = tmp.path().join("depths/tiny.png");
        let mut resized = std::fs::read(&depth_path).unwrap();
        let mut same_size = resized.clone();
        same_size[0] ^= 1;
        resized.push(0);
        let frame = &ds.frames[ds.split.train[0]];
        for bytes in [same_size, resized] {
            std::fs::write(&depth_path, &bytes).unwrap();
            let err = app
                .load_and_correct_gt_depth(
                    ds.split.train[0],
                    frame.width,
                    frame.height,
                    frame.intrins[0],
                    frame.intrins[1],
                    frame.intrins[2],
                    frame.intrins[3],
                    &CancelToken::new(),
                )
                .unwrap_err();
            assert_eq!(err.code(), ErrorCode::IntegrityMismatch);
        }
    }

    #[test]
    fn setup_parts_include_path_table_not_n_frame_staging() {
        let (ds, _tmp) = tiny_dataset_with_depth();
        let parts = native_depth_geometry_setup_parts(&depth_config(), &ds).unwrap();
        assert!(parts.retained_bytes > 0);
        assert!(parts.step_staging_bytes > 0);
        // Staging is one-frame peak, not N * peak.
        let layout = NativeDepthGeometryLayout::for_config(
            &depth_config(),
            1,
            u64::from(ds.frames[0].width) * u64::from(ds.frames[0].height),
            64,
            4096,
        )
        .unwrap();
        assert!(parts.step_staging_bytes <= layout.step_staging_bytes.saturating_mul(2));
    }

    #[test]
    fn forward_corrects_and_backward_accumulates_then_rollback() {
        let (ds, _tmp) = tiny_dataset_with_depth();
        let mut app =
            NativeDepthGeometry::try_new(&depth_config(), &ds, &CancelToken::new()).unwrap();
        let frame = &ds.frames[ds.split.train[0]];
        let cancel = CancelToken::new();
        let corrected = app
            .load_and_correct_gt_depth(
                ds.split.train[0],
                frame.width,
                frame.height,
                frame.intrins[0],
                frame.intrins[1],
                frame.intrins[2],
                frame.intrins[3],
                &cancel,
            )
            .unwrap();
        assert_eq!(corrected.post.len(), (frame.width * frame.height) as usize);
        assert!(corrected.post.iter().any(|v| *v > 0.0));
        let render: Vec<f32> = corrected.post.iter().map(|v| v * 0.9).collect();
        let mut grads = vec![spirula_render::PixelGradient::ZERO; corrected.post.len()];
        let loss = app
            .apply_depth_loss(
                &render,
                &corrected.post,
                app.depth_weight(),
                None,
                None,
                -1.0,
                &mut grads,
            )
            .unwrap();
        assert!(loss.loss.is_finite());
        let mask = vec![false; render.len()];
        let mut masked_grads = vec![PixelGradient::ZERO; render.len()];
        let masked = app
            .apply_masked_depth_loss(
                &render,
                &corrected.post,
                app.depth_weight(),
                None,
                None,
                -1.0,
                Some(&mask),
                &mut masked_grads,
            )
            .unwrap();
        assert_eq!(masked.loss, 0.0);
        assert!(masked.v_ref_depth.iter().all(|value| *value == 0.0));
        assert!(masked_grads.iter().all(|value| value.expected_depth == 0.0));
        app.backward_grid(
            &loss.v_ref_depth,
            &corrected.pre,
            corrected.scalar,
            ds.split.train[0],
            frame.height as usize,
            frame.width as usize,
            &cancel,
        )
        .unwrap();
        let staged = app.grid_grads_staging.to_vec();
        let params = app.grid.clone();
        let accum = app.grid_accum.clone();
        let committed_scalars = app.scalars.clone();
        app.discard_step_staging();
        assert!(app.grid_grads_staging.iter().all(|&v| v == 0.0));
        assert_eq!(app.grid, params);
        assert_eq!(app.grid_accum, accum);
        assert_eq!(app.scalars, committed_scalars);
        assert_eq!(app.scalars_staging, committed_scalars);
        for (i, g) in staged.iter().enumerate() {
            app.grid_grads_staging[i] = *g;
        }
        app.scalars_staging[0] = corrected.scalar;
        app.prepare_optim_step(&cancel).unwrap();
        app.publish_optim_step();
        assert!(app.grid_grads_staging.iter().all(|&v| v == 0.0));
        assert!((app.scalars[0] - corrected.scalar).abs() < 1e-6);
        // Nonzero image grads from spatially varying signal should touch cells.
        assert!(app.grid_accum.iter().any(|&v| v > 0.0) || app.grid.iter().any(|&v| v != 0.0));
    }
}
