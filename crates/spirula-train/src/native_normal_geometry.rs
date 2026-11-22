//! FT4 active normal geometry bilagrid: GT-side 8×8×4 / C=3 (FP32 AdaGrad + TV).
//!
//! Pins TrainerCore enablement, EngineBilagrid normal init/forward/VJP/AdaGrad+TV,
//! EngineCommon uint8→float (`x/127.5 - 1`), and EngineLoss DepthNormalSup via
//! ray-depth → normal. Median-normal terms stay explicitly unimplemented.
//! `supervision_warmup` activity (`step > supervision_warmup`, zero-based) is
//! gated by the owner host using the config weight passed into loss apply.

use std::collections::BTreeMap;

use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode, TrainConfig};
use spirula_io::colmap::ParsedDataset;
use spirula_io::{
    AdmittedNormalSidecar, MAX_ENCODED_BYTES, bind_geometry_sidecar_contents,
    decode_normal_rgb8_bytes, normal_sidecar_path_table_bytes, normalize_normal_rgb8,
};
use spirula_render::PixelGradient;

use crate::fixed_normal_bilagrid::{normal_bilagrid_forward, normal_bilagrid_vjp_grid};
use crate::native_appearance_optim::adagrad_step;
use crate::native_loss_weights::effective_loss_scales;
use crate::native_normal_loss::{
    depth_normal_pixel_valid_from_saturation,
    depth_normal_supervision_from_ray_depth_with_pixel_valid,
};

pub const NATIVE_NORMAL_GEOMETRY_CONTRACT: &str = "native-normal-geometry-v1";
const NORMAL_CHANNELS: usize = 3;

fn err(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("normal geometry")
        .with_context(ContextKey::Field, field)
        .expect("field")
}

#[derive(Clone, Debug)]
pub struct NativeNormalGeometryLayout {
    pub ncam: usize,
    pub layers: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub channels: usize,
    pub grid_cells: usize,
    pub retained_bytes: u64,
    pub step_staging_bytes: u64,
    pub path_table_bytes: u64,
    pub max_encoded_bytes: u64,
    pub max_normal_pixels: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeNormalGeometrySetupBytes {
    pub retained_bytes: u64,
    pub step_staging_bytes: u64,
}

impl NativeNormalGeometrySetupBytes {
    pub fn total_setup_peak(self) -> Result<u64, DomainError> {
        self.retained_bytes
            .checked_add(self.step_staging_bytes)
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "normal_geometry_bytes",
                    "normal geometry setup peak overflow",
                )
            })
    }
}

/// Corrected GT normals plus rematerialization-free bilagrid VJP inputs.
#[derive(Clone, Debug)]
pub struct NativeNormalCorrectedGt {
    pub post: Vec<f32>,
    pub pre: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct NativeNormalLossOutput {
    pub loss: f64,
    pub v_ref_normals: Vec<f32>,
}

/// Owned FP32 normal-grid optimizer state for one train-split table.
///
/// Staging grads are transactional: [`Self::discard_step_staging`] rolls back
/// without touching params/accum; [`Self::prepare_optim_step`] folds TV into
/// staging; [`Self::publish_optim_step`] applies AdaGrad and clears staging.
pub struct NativeNormalGeometry {
    layout: NativeNormalGeometryLayout,
    frame_to_slot: BTreeMap<usize, usize>,
    normal_sidecars: BTreeMap<usize, AdmittedNormalSidecar>,
    content_digest: [u8; 32],
    pub grid: Vec<f32>,
    pub grid_accum: Vec<f32>,
    grid_grads_staging: Vec<f32>,
    bilagrid_lr: f32,
    tv_weight: f32,
    normal_weight: f32,
    enabled_grid: bool,
}

impl NativeNormalGeometryLayout {
    pub fn for_config(
        config: &TrainConfig,
        n_post_frames: usize,
        max_normal_pixels: u64,
        path_table_bytes: u64,
        max_encoded_bytes: u64,
    ) -> Result<Self, DomainError> {
        if n_post_frames == 0 {
            return Err(err(
                ErrorCode::InvalidArgument,
                "post_frames",
                "normal geometry requires at least one train-split post frame slot",
            ));
        }
        let shape = config.bilagrid_shape_geometry;
        let layers = shape[2].max(1) as usize;
        let grid_h = shape[1].max(1) as usize;
        let grid_w = shape[0].max(1) as usize;
        let enabled_grid = normal_grid_enabled(config);
        let grid_cells = if enabled_grid {
            n_post_frames
                .checked_mul(layers)
                .and_then(|v| v.checked_mul(grid_h))
                .and_then(|v| v.checked_mul(grid_w))
                .and_then(|v| v.checked_mul(NORMAL_CHANNELS))
                .ok_or_else(|| {
                    err(
                        ErrorCode::AllocationFailed,
                        "bilagrid_shape_geometry",
                        "normal bilagrid cell count overflow",
                    )
                })?
        } else {
            0
        };
        let float_count = if enabled_grid {
            grid_cells.checked_mul(3).ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "normal_geometry_bytes",
                    "normal geometry float payload overflow",
                )
            })?
        } else {
            0
        };
        let float_bytes = (float_count as u64).checked_mul(4).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "normal_geometry_bytes",
                "normal geometry byte payload overflow",
            )
        })?;
        let retained_bytes = float_bytes
            .checked_add(path_table_bytes)
            .and_then(|bytes| bytes.checked_add(size_of::<[u8; 32]>() as u64))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "normal_geometry_bytes",
                    "normal retained bytes overflow",
                )
            })?;
        let step_staging_bytes =
            normal_runtime_transient_peak_bytes(config, max_normal_pixels, max_encoded_bytes)?;
        Ok(Self {
            ncam: n_post_frames,
            layers,
            grid_h,
            grid_w,
            channels: NORMAL_CHANNELS,
            grid_cells,
            retained_bytes,
            step_staging_bytes,
            path_table_bytes,
            max_encoded_bytes,
            max_normal_pixels,
        })
    }

    pub fn runtime_transient_peak_bytes(&self, config: &TrainConfig) -> Result<u64, DomainError> {
        normal_runtime_transient_peak_bytes(config, self.max_normal_pixels, self.max_encoded_bytes)
    }
}

/// One-frame transient host peak for encoded PNG, RGB8/XYZ planes, ray-depth
/// scratches, simultaneous `render_depth`, and optional image_grad / saturation
/// mask bytes.
pub fn normal_runtime_transient_peak_bytes(
    config: &TrainConfig,
    max_normal_pixels: u64,
    max_encoded_bytes: u64,
) -> Result<u64, DomainError> {
    let rgb8_plane = max_normal_pixels.checked_mul(3).ok_or_else(|| {
        err(
            ErrorCode::AllocationFailed,
            "normal_geometry_staging",
            "normal rgb8 plane overflow",
        )
    })?;
    let f32_xyz = max_normal_pixels
        .checked_mul(3)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "normal_geometry_staging",
                "normal f32 xyz plane overflow",
            )
        })?;
    let f32_depth = max_normal_pixels.checked_mul(4).ok_or_else(|| {
        err(
            ErrorCode::AllocationFailed,
            "normal_geometry_staging",
            "normal depth plane overflow",
        )
    })?;
    // source rgb8 + normalized rgb8 + pre + post + depth_normals + v_depth_normals
    // + v_ref + v_ray_depth + render_depth (+ mask bytes when saturation active)
    let planes = rgb8_plane
        .checked_mul(2)
        .and_then(|v| v.checked_add(f32_xyz.checked_mul(5)?))
        .and_then(|v| v.checked_add(f32_depth.checked_mul(2)?))
        .and_then(|v| v.checked_add(max_normal_pixels))
        .ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "normal_geometry_staging",
                "normal plane/loss scratch overflow",
            )
        })?;
    let mut peak = max_encoded_bytes.checked_add(planes).ok_or_else(|| {
        err(
            ErrorCode::AllocationFailed,
            "normal_geometry_staging",
            "normal encoded+planes overflow",
        )
    })?;
    if normal_grid_enabled(config) {
        let shape = config.bilagrid_shape_geometry;
        let image_grad = (shape[2].max(1) as u64)
            .checked_mul(shape[1].max(1) as u64)
            .and_then(|v| v.checked_mul(shape[0].max(1) as u64))
            .and_then(|v| v.checked_mul(NORMAL_CHANNELS as u64))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "normal_geometry_staging",
                    "normal image_grad overflow",
                )
            })?;
        peak = peak.checked_add(image_grad).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "normal_geometry_staging",
                "normal transient peak overflow",
            )
        })?;
    }
    Ok(peak)
}

impl NativeNormalGeometry {
    pub fn layout(&self) -> &NativeNormalGeometryLayout {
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

    pub fn normal_weight(&self) -> f32 {
        self.normal_weight
    }

    pub fn slot_for_frame_index(&self, frame_index: usize) -> Result<usize, DomainError> {
        self.frame_to_slot
            .get(&frame_index)
            .copied()
            .ok_or_else(|| {
                err(
                    ErrorCode::InvalidArgument,
                    "frame_index",
                    "training frame has no normal geometry slot",
                )
            })
    }

    pub fn try_new(
        config: &TrainConfig,
        dataset: &ParsedDataset,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        cancel.check()?;
        if !normal_supervision_enabled(config) {
            return Err(err(
                ErrorCode::InvalidArgument,
                "normal_supervision_weight",
                "NativeNormalGeometry::try_new requires normal_supervision_weight>0 and load_normals",
            ));
        }
        admit_native_normal_geometry_config(config)?;
        admit_native_normal_geometry_with_dataset(config, dataset, cancel)?;
        let activity = spirula_io::probe_trainer_core_aux_activity(dataset, config, cancel)?;
        if !activity.has_normal {
            return Err(err(
                ErrorCode::InvalidArgument,
                "load_normals",
                "normal supervision requires admitted normal sidecars on the train split",
            ));
        }
        let enabled_grid = normal_grid_enabled(config);
        let mut normal_sidecars = resolve_train_normal_sidecars(dataset, config, cancel)?;
        let content_digest = bind_geometry_sidecar_contents(&mut normal_sidecars, cancel)?;
        let path_table_bytes = normal_sidecar_path_table_bytes(&normal_sidecars)?;
        let max_encoded_bytes = normal_sidecars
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
                        "normal",
                        "train frame normal pixel bound overflow",
                    )
                })?;
            max_pixels = max_pixels.max(pixels);
        }
        let layout = NativeNormalGeometryLayout::for_config(
            config,
            frame_to_slot.len(),
            max_pixels,
            path_table_bytes,
            max_encoded_bytes,
        )?;
        let grid_cells = if enabled_grid { layout.grid_cells } else { 0 };
        Ok(Self {
            layout,
            frame_to_slot,
            normal_sidecars,
            content_digest,
            grid: vec![0.0f32; grid_cells],
            grid_accum: vec![0.0f32; grid_cells],
            grid_grads_staging: vec![0.0f32; grid_cells],
            bilagrid_lr: config.bilagrid_adagrad_normal_lr,
            tv_weight: config.bilagrid_tv_loss_weight_geometry,
            normal_weight: config.normal_supervision_weight,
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

    pub fn grid_grads_staging(&self) -> &[f32] {
        &self.grid_grads_staging
    }

    pub fn per_slot_cells(&self) -> usize {
        self.layout.layers * self.layout.grid_h * self.layout.grid_w * NORMAL_CHANNELS
    }

    pub fn discard_step_staging(&mut self) {
        self.grid_grads_staging.fill(0.0);
    }

    /// Load RGB8 normal (or zero sentinel), cast `x/127.5 - 1`, bilagrid GT correction.
    pub fn load_and_correct_gt_normals(
        &mut self,
        frame_index: usize,
        width: u32,
        height: u32,
        cancel: &CancelToken,
    ) -> Result<NativeNormalCorrectedGt, DomainError> {
        cancel.check()?;
        let slot = self.slot_for_frame_index(frame_index)?;
        let pixels = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "normal",
                    "normal plane pixel count overflow",
                )
            })?;
        let n = pixels.checked_mul(3).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "normal",
                "normal packed plane overflow",
            )
        })?;
        let pre = match self.normal_sidecars.get(&frame_index) {
            None => vec![0.0f32; n],
            Some(side) => {
                let bytes = side.read_verified(cancel)?;
                let (src_w, src_h, samples) = decode_normal_rgb8_bytes(&bytes)?;
                if src_w != width || src_h != height {
                    return Err(err(
                        ErrorCode::UnimplementedOption,
                        "normal",
                        format!(
                            "GT normal {src_w}x{src_h} does not match render frame {width}x{height}; shared resampling is not implemented"
                        ),
                    ));
                }
                let mut plane_u8 = vec![0u8; n];
                normalize_normal_rgb8(&samples, src_w, src_h, 0, width, height, &mut plane_u8)?;
                // EngineCommon.h: uint8 normal → float is x/127.5 - 1.
                let mut out = Vec::with_capacity(n);
                for &v in &plane_u8 {
                    out.push(f32::from(v) / 127.5 - 1.0);
                }
                out
            }
        };
        if !self.enabled_grid {
            return Ok(NativeNormalCorrectedGt {
                post: pre.clone(),
                pre,
            });
        }
        let mut post = vec![0.0f32; pre.len()];
        normal_bilagrid_forward(
            &pre,
            &self.grid,
            slot as i32,
            height as usize,
            width as usize,
            self.layout.ncam,
            self.layout.layers,
            self.layout.grid_h,
            self.layout.grid_w,
            &mut post,
        );
        Ok(NativeNormalCorrectedGt { post, pre })
    }

    /// DepthNormalSup from rendered expected ray-depth; adds into `expected_depth`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_normal_loss(
        &self,
        render_depth: &[f32],
        corrected_gt: &[f32],
        height: usize,
        width: usize,
        fx: f32,
        fy: f32,
        cx: f32,
        cy: f32,
        weight: f32,
        render_rgb: Option<&[[f32; 3]]>,
        ref_rgb: Option<&[[f32; 3]]>,
        saturation_threshold: f32,
        gradients: &mut [PixelGradient],
        cancel: &CancelToken,
    ) -> Result<NativeNormalLossOutput, DomainError> {
        self.apply_masked_normal_loss(
            render_depth,
            corrected_gt,
            height,
            width,
            fx,
            fy,
            cx,
            cy,
            weight,
            render_rgb,
            ref_rgb,
            saturation_threshold,
            None,
            gradients,
            cancel,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_masked_normal_loss(
        &self,
        render_depth: &[f32],
        corrected_gt: &[f32],
        height: usize,
        width: usize,
        fx: f32,
        fy: f32,
        cx: f32,
        cy: f32,
        weight: f32,
        render_rgb: Option<&[[f32; 3]]>,
        ref_rgb: Option<&[[f32; 3]]>,
        saturation_threshold: f32,
        mask: Option<&[bool]>,
        gradients: &mut [PixelGradient],
        cancel: &CancelToken,
    ) -> Result<NativeNormalLossOutput, DomainError> {
        cancel.check()?;
        let pixels = height.checked_mul(width).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "normal_loss",
                "normal loss pixel overflow",
            )
        })?;
        if render_depth.len() != pixels
            || corrected_gt.len() != pixels * 3
            || gradients.len() != pixels
        {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "normal_loss",
                "render depth / GT normal / gradient lengths must match",
            ));
        }
        if weight <= 0.0 {
            return Ok(NativeNormalLossOutput {
                loss: 0.0,
                v_ref_normals: vec![0.0; corrected_gt.len()],
            });
        }
        if mask.is_some_and(|mask| mask.len() != pixels) {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "load_masks",
                "normal supervision mask shape differs from the RGB frame",
            ));
        }
        let mut pixel_valid_buf = vec![true; pixels];
        let pixel_valid = if saturation_threshold > 0.0 {
            let (Some(rr), Some(gr)) = (render_rgb, ref_rgb) else {
                return Err(err(
                    ErrorCode::InvalidArgument,
                    "loss_saturation_threshold",
                    "saturation mask requires render and GT RGB planes",
                ));
            };
            if rr.len() != pixels || gr.len() != pixels {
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
        let mut depth_normals = vec![0.0f32; pixels * 3];
        let mut v_depth_normals = vec![0.0f32; pixels * 3];
        let mut v_ray_depth = vec![0.0f32; pixels];
        let mut v_ref = vec![0.0f32; pixels * 3];
        let loss = depth_normal_supervision_from_ray_depth_with_pixel_valid(
            render_depth,
            corrected_gt,
            height,
            width,
            fx,
            fy,
            cx,
            cy,
            weight,
            pixel_valid,
            &mut depth_normals,
            &mut v_depth_normals,
            &mut v_ray_depth,
            &mut v_ref,
        );
        for (i, g) in v_ray_depth.iter().enumerate() {
            if i.is_multiple_of(1024) {
                cancel.check()?;
            }
            if g.is_finite() && *g != 0.0 {
                gradients[i].expected_depth += f64::from(*g);
            }
        }
        Ok(NativeNormalLossOutput {
            loss: f64::from(loss),
            v_ref_normals: v_ref,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn backward_grid(
        &mut self,
        v_ref_normals: &[f32],
        pre_normal: &[f32],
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
        let per_cam = self.per_slot_cells();
        let mut image_grad = vec![0.0f32; per_cam];
        normal_bilagrid_vjp_grid(
            v_ref_normals,
            pre_normal,
            &self.grid,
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
        let per_cam = self.per_slot_cells();
        for slot in 0..self.layout.ncam {
            if slot.is_multiple_of(8) {
                cancel.check()?;
            }
            let base = slot * per_cam;
            bilagrid_normal_tv_grads_slot(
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
        if !self.enabled_grid {
            return;
        }
        if self.bilagrid_lr > 0.0 {
            let per_cam = self.per_slot_cells();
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

/// Same TV normalization as RGB/depth fused bilagrid (`s = w / (6 N)`).
fn bilagrid_normal_tv_grads_slot(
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
    let channels = NORMAL_CHANNELS;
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

pub fn normal_supervision_enabled(config: &TrainConfig) -> bool {
    config.load_normals && config.normal_supervision_weight > 0.0
}

pub fn normal_grid_enabled(config: &TrainConfig) -> bool {
    normal_supervision_enabled(config)
        && config.use_bilateral_grid_for_geometry
        && if config.use_adagrad_bilagrid_optim {
            config.bilagrid_adagrad_normal_lr > 0.0
        } else {
            config.bilagrid_normal_lr > 0.0
        }
}

pub fn normal_geometry_enabled(config: &TrainConfig) -> bool {
    normal_supervision_enabled(config)
}

pub fn admit_native_normal_geometry_config(config: &TrainConfig) -> Result<(), DomainError> {
    // Explicit: never let median_normal silently select an unimplemented path.
    if config.median_normal_supervision_weight > 0.0 {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "median_normal_supervision_weight",
            "median normal supervision is unsupported on this normal geometry slice",
        ));
    }
    if !normal_supervision_enabled(config) {
        return Ok(());
    }
    if config.quantization_level != 0 && config.quantization_level != 1 {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "quantization_level",
            "normal supervision admits quantization_level 0 or 1",
        ));
    }
    if config.quantization_level == 1 && !config.use_fused_proj_bwd_optim {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "quantization_level",
            "normal supervision with quantization_level=1 requires use_fused_proj_bwd_optim=true",
        ));
    }
    if config.warp_to_pinhole || config.warp_spherical_to_pinhole {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "warp_to_pinhole",
            "normal supervision admits only no-warp pinhole inputs; disable warp_to_pinhole and warp_spherical_to_pinhole",
        ));
    }
    if normal_grid_enabled(config) {
        if !config.use_adagrad_bilagrid_optim {
            return Err(err(
                ErrorCode::UnimplementedOption,
                "use_adagrad_bilagrid_optim",
                "normal geometry grid admits only AdaGrad (use_adagrad_bilagrid_optim=true)",
            ));
        }
        if config.bilagrid_shape_geometry != [8, 8, 4] {
            return Err(err(
                ErrorCode::UnimplementedOption,
                "bilagrid_shape_geometry",
                "normal geometry admits only bilagrid_shape_geometry [8,8,4]",
            ));
        }
        if config.bilagrid_adagrad_normal_lr < 0.0 {
            return Err(err(
                ErrorCode::InvalidArgument,
                "bilagrid_adagrad_normal_lr",
                "normal AdaGrad learning rate must be non-negative",
            ));
        }
    }
    Ok(())
}

pub fn admit_native_normal_geometry_with_dataset(
    config: &TrainConfig,
    dataset: &ParsedDataset,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    if !normal_supervision_enabled(config) {
        return Ok(());
    }
    admit_native_normal_geometry_config(config)?;
    cancel.check()?;
    if !(0..=3).contains(&config.num_loss_scales) {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "num_loss_scales",
            "normal supervision admits config num_loss_scales in 0..=3",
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
                    "normal supervision admits only single-scale loss; effective levels={levels} for {}x{}",
                    frame.width, frame.height
                ),
            ));
        }
    }
    Ok(())
}

pub fn native_normal_geometry_setup_parts(
    config: &TrainConfig,
    dataset: &ParsedDataset,
) -> Result<NativeNormalGeometrySetupBytes, DomainError> {
    // Median remains an explicit reject even when mean-normal is inert.
    if config.median_normal_supervision_weight > 0.0 {
        admit_native_normal_geometry_config(config)?;
    }
    if !normal_supervision_enabled(config) {
        return Ok(NativeNormalGeometrySetupBytes {
            retained_bytes: 0,
            step_staging_bytes: 0,
        });
    }
    let cancel = CancelToken::new();
    // Match TrainerCore has_normal: positive default weight without sidecars stays
    // inert and must not reject unrelated defaults (e.g. warp flags).
    let activity = spirula_io::probe_trainer_core_aux_activity(dataset, config, &cancel)?;
    if !activity.has_normal {
        return Ok(NativeNormalGeometrySetupBytes {
            retained_bytes: 0,
            step_staging_bytes: 0,
        });
    }
    admit_native_normal_geometry_with_dataset(config, dataset, &cancel)?;
    let sidecars = resolve_train_normal_sidecars(dataset, config, &cancel)?;
    let path_table_bytes = normal_sidecar_path_table_bytes(&sidecars)?;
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
    let layout = NativeNormalGeometryLayout::for_config(
        config,
        n,
        max_pixels,
        path_table_bytes,
        max_encoded,
    )?;
    Ok(NativeNormalGeometrySetupBytes {
        retained_bytes: layout.retained_bytes,
        step_staging_bytes: layout.step_staging_bytes,
    })
}

fn resolve_train_normal_sidecars(
    dataset: &ParsedDataset,
    config: &TrainConfig,
    cancel: &CancelToken,
) -> Result<BTreeMap<usize, AdmittedNormalSidecar>, DomainError> {
    cancel.check()?;
    spirula_io::admit_active_normal_sidecars(dataset, config, cancel)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spirula_io::temp_harness::TempHarness;

    fn geometry_fixture_normal() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/images/ft4_geometry_normal_64x48.png")
    }

    fn tiny_dataset_with_normal() -> (ParsedDataset, TempHarness) {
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
        let normal = temp.child("normals/tiny.png").unwrap();
        std::fs::create_dir_all(normal.parent().unwrap()).unwrap();
        std::fs::copy(geometry_fixture_normal(), &normal).unwrap();
        (moved, temp)
    }

    fn normal_config() -> TrainConfig {
        TrainConfig {
            quantization_level: 0,
            use_ppisp: true,
            use_bilateral_grid: true,
            use_bilateral_grid_for_geometry: true,
            use_adagrad_bilagrid_optim: true,
            load_normals: true,
            normal_supervision_weight: 0.01,
            median_normal_supervision_weight: 0.0,
            bilagrid_shape_geometry: [8, 8, 4],
            bilagrid_adagrad_normal_lr: 0.01,
            bilagrid_tv_loss_weight_geometry: 10.0,
            warp_to_pinhole: false,
            warp_spherical_to_pinhole: false,
            num_loss_scales: 0,
            ..Default::default()
        }
    }

    #[test]
    fn init_zero_grid() {
        let (ds, _tmp) = tiny_dataset_with_normal();
        let app =
            NativeNormalGeometry::try_new(&normal_config(), &ds, &CancelToken::new()).unwrap();
        assert!(app.grid.iter().all(|&v| v == 0.0));
        assert_eq!(app.layout().channels, 3);
        assert_eq!(app.layout().grid_cells, 768);
        assert!(app.retained_host_bytes() > 0);
    }

    #[test]
    fn discard_is_no_publication() {
        let (ds, _tmp) = tiny_dataset_with_normal();
        let mut app =
            NativeNormalGeometry::try_new(&normal_config(), &ds, &CancelToken::new()).unwrap();
        app.grid[0] = 0.25;
        app.grid_accum[0] = 1.5;
        app.grid_grads_staging[0] = 9.0;
        let params = app.grid.clone();
        let accum = app.grid_accum.clone();
        app.discard_step_staging();
        assert_eq!(app.grid, params);
        assert_eq!(app.grid_accum, accum);
        assert!(app.grid_grads_staging.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn geometry_flag_off_keeps_supervision_without_grid() {
        let mut c = normal_config();
        c.use_bilateral_grid_for_geometry = false;
        assert!(normal_supervision_enabled(&c));
        assert!(!normal_grid_enabled(&c));
        let (ds, _tmp) = tiny_dataset_with_normal();
        let app = NativeNormalGeometry::try_new(&c, &ds, &CancelToken::new()).unwrap();
        assert!(!app.grid_enabled());
        assert!(app.grid.is_empty());
    }

    #[test]
    fn median_normal_weight_rejects() {
        let mut c = normal_config();
        c.median_normal_supervision_weight = 0.1;
        match admit_native_normal_geometry_config(&c) {
            Ok(()) => panic!("median normal must reject"),
            Err(e) => assert_eq!(
                e.context_value(ContextKey::Field),
                Some("median_normal_supervision_weight")
            ),
        }
    }

    #[test]
    fn changed_normal_file_fails_safely() {
        let (ds, tmp) = tiny_dataset_with_normal();
        let mut app =
            NativeNormalGeometry::try_new(&normal_config(), &ds, &CancelToken::new()).unwrap();
        let path = tmp.path().join("normals/tiny.png");
        let mut resized = std::fs::read(&path).unwrap();
        let mut same_size = resized.clone();
        same_size[0] ^= 1;
        resized.push(0);
        let frame = &ds.frames[ds.split.train[0]];
        for bytes in [same_size, resized] {
            std::fs::write(&path, &bytes).unwrap();
            let err = app
                .load_and_correct_gt_normals(
                    ds.split.train[0],
                    frame.width,
                    frame.height,
                    &CancelToken::new(),
                )
                .unwrap_err();
            assert_eq!(err.code(), ErrorCode::IntegrityMismatch);
        }
    }

    #[test]
    fn load_cast_matches_engine_common_scale() {
        let (ds, _tmp) = tiny_dataset_with_normal();
        let mut app =
            NativeNormalGeometry::try_new(&normal_config(), &ds, &CancelToken::new()).unwrap();
        let frame = &ds.frames[ds.split.train[0]];
        let corrected = app
            .load_and_correct_gt_normals(
                ds.split.train[0],
                frame.width,
                frame.height,
                &CancelToken::new(),
            )
            .unwrap();
        assert_eq!(
            corrected.pre.len(),
            (frame.width * frame.height * 3) as usize
        );
        assert!(corrected.pre.iter().any(|v| v.abs() > 0.0));
        assert!(
            corrected
                .pre
                .iter()
                .all(|v| *v >= -1.0 - 1e-5 && *v <= 1.0 + 1e-5)
        );
    }

    #[test]
    fn forward_corrects_and_backward_accumulates_then_publish() {
        let (ds, _tmp) = tiny_dataset_with_normal();
        let mut app =
            NativeNormalGeometry::try_new(&normal_config(), &ds, &CancelToken::new()).unwrap();
        let frame = &ds.frames[ds.split.train[0]];
        let cancel = CancelToken::new();
        let corrected = app
            .load_and_correct_gt_normals(ds.split.train[0], frame.width, frame.height, &cancel)
            .unwrap();
        let pixels = (frame.width * frame.height) as usize;
        let render: Vec<f32> = (0..pixels).map(|i| 1.0 + (i % 7) as f32 * 0.01).collect();
        let mut grads = vec![PixelGradient::ZERO; pixels];
        let loss = app
            .apply_normal_loss(
                &render,
                &corrected.post,
                frame.height as usize,
                frame.width as usize,
                frame.intrins[0],
                frame.intrins[1],
                frame.intrins[2],
                frame.intrins[3],
                app.normal_weight(),
                None,
                None,
                -1.0,
                &mut grads,
                &cancel,
            )
            .unwrap();
        assert!(loss.loss.is_finite());
        assert!(grads.iter().any(|g| g.expected_depth != 0.0) || loss.loss == 0.0);
        let mask = vec![false; pixels];
        let mut masked_grads = vec![PixelGradient::ZERO; pixels];
        let masked = app
            .apply_masked_normal_loss(
                &render,
                &corrected.post,
                frame.height as usize,
                frame.width as usize,
                frame.intrins[0],
                frame.intrins[1],
                frame.intrins[2],
                frame.intrins[3],
                app.normal_weight(),
                None,
                None,
                -1.0,
                Some(&mask),
                &mut masked_grads,
                &cancel,
            )
            .unwrap();
        assert_eq!(masked.loss, 0.0);
        assert!(masked.v_ref_normals.iter().all(|value| *value == 0.0));
        assert!(masked_grads.iter().all(|value| value.expected_depth == 0.0));
        app.backward_grid(
            &loss.v_ref_normals,
            &corrected.pre,
            ds.split.train[0],
            frame.height as usize,
            frame.width as usize,
            &cancel,
        )
        .unwrap();
        app.prepare_optim_step(&cancel).unwrap();
        app.publish_optim_step();
        assert!(app.grid_grads_staging.iter().all(|&v| v == 0.0));
        assert_eq!(app.grid().len(), 768);
    }
}
