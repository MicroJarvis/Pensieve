//! Default FP32 RGB appearance: PPISP `no_crf_no_vig` + RGB bilagrid `ppisp` 16×16×8.
//!
//! Host CPU path for FT4: forward/VJP in reference order, per-post-frame AdaGrad,
//! global TV and PPISP mean regularizers. Geometry bilagrid stays inactive unless
//! explicitly rejected at admission.

use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode, TrainConfig};
use spirula_io::colmap::ParsedDataset;
use std::collections::BTreeMap;

use crate::fixed_appearance_vjp::{
    appearance_ppisp_no_crf_no_vig_vjp, apply_ppisp_no_crf_no_vig_pixel,
    fixed_appearance_forward_cpu, rgb_bilagrid_ppisp_forward, rgb_bilagrid_ppisp_vjp_from,
};
use crate::native_appearance_optim::{
    adagrad_step, bilagrid_ppisp_tv_grads_slot, ppisp_no_crf_no_vig_mean_reg_grads,
};
use spirula_render::PixelGradient;
use std::mem::size_of;

pub const NATIVE_DEFAULT_APPEARANCE_CONTRACT: &str = "native-default-appearance-v1";

fn err(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("appearance error")
        .with_context(ContextKey::Field, field)
        .expect("field")
}

/// Resolved default RGB appearance layout for one prepared dataset.
#[derive(Clone, Debug)]
pub struct NativeDefaultAppearanceLayout {
    pub ncam: usize,
    pub layers: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub channels: usize,
    pub ppisp_params: usize,
    pub grid_cells: usize,
    pub retained_bytes: u64,
    /// Setup-only conservative peak for one training frame's transient appearance
    /// workspace (see [`Self::runtime_frame_workspace_peak_bytes`]); not part of
    /// retained owner bytes during stepping.
    pub step_staging_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeDefaultAppearanceSetupBytes {
    pub retained_bytes: u64,
    pub step_staging_bytes: u64,
}

impl NativeDefaultAppearanceSetupBytes {
    pub fn total_setup_peak(self) -> Result<u64, DomainError> {
        self.retained_bytes
            .checked_add(self.step_staging_bytes)
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "appearance_bytes",
                    "appearance setup peak overflow",
                )
            })
    }
}

fn appearance_co_resident_rgb_buffer_count(config: &TrainConfig) -> u64 {
    let ppisp = config.use_ppisp;
    let grid = config.use_bilateral_grid;
    if ppisp && grid {
        // raw render (loss_rgb owned), corrected, pre, flat cotangent in, render cotan out, raw Ts scratch
        6
    } else if grid {
        // pre bilagrid, corrected, intermediate cotan, flat loss cotangent
        4
    } else if ppisp {
        // render cotan, flat cotangent, corrected path scratch
        3
    } else {
        0
    }
}

/// RGB buffers allocated during appearance forward while render RGB is already live.
fn appearance_forward_transient_rgb_buffer_count(config: &TrainConfig) -> u64 {
    match (config.use_ppisp, config.use_bilateral_grid) {
        (true, true) | (false, true) => 2,
        (true, false) => 1,
        (false, false) => 0,
    }
}

/// Retained appearance RGB through loss/score after releasing raw + pre-grid.
/// Only the corrected loss input stays live; raw render RGB and pre-grid are
/// rematerialized for VJP so the SSIM peak does not pay for them.
fn appearance_loss_retained_rgb_buffer_count(config: &TrainConfig) -> u64 {
    match (config.use_ppisp, config.use_bilateral_grid) {
        (true, true) | (false, true) | (true, false) => 1,
        (false, false) => 0,
    }
}

fn appearance_vjp_additional_rgb_buffer_count(config: &TrainConfig) -> u64 {
    appearance_co_resident_rgb_buffer_count(config)
        .saturating_sub(appearance_loss_retained_rgb_buffer_count(config))
}

fn appearance_pixel_rgb12(pixel_count: u64) -> Result<u64, DomainError> {
    pixel_count.checked_mul(12).ok_or_else(|| {
        err(
            ErrorCode::AllocationFailed,
            "appearance_staging",
            "appearance pixel byte bound overflow",
        )
    })
}

fn appearance_pixel_gradient_stride() -> Result<u64, DomainError> {
    u64::try_from(size_of::<PixelGradient>()).map_err(|_| {
        err(
            ErrorCode::AllocationFailed,
            "appearance_staging",
            "PixelGradient size unsupported",
        )
    })
}

fn appearance_non_rgb_vjp_peak_bytes(
    config: &TrainConfig,
    layout: &NativeDefaultAppearanceLayout,
    pixel_count: u64,
) -> Result<u64, DomainError> {
    // Appearance VJP edits the live loss `PixelGradient` RGB lanes in place; do
    // not charge duplicate full maps (geometry depth/median lanes stay put).
    let _ = (appearance_pixel_gradient_stride()?, pixel_count);
    let pg_peak = 0u64;
    let per_cam = (layout.layers * layout.grid_h * layout.grid_w * layout.channels) as u64;
    let image_grad = if config.use_bilateral_grid {
        per_cam.checked_mul(4).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "appearance_staging",
                "appearance image_grad peak overflow",
            )
        })?
    } else {
        0
    };
    let ppisp_delta = if config.use_ppisp {
        (layout.ncam as u64)
            .checked_mul(9)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "appearance_staging",
                    "appearance PPISP delta peak overflow",
                )
            })?
    } else {
        0
    };
    pg_peak
        .checked_add(image_grad)
        .and_then(|v| v.checked_add(ppisp_delta))
        .ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "appearance_staging",
                "appearance VJP non-RGB peak overflow",
            )
        })
}

fn appearance_forward_transient_peak_bytes(
    config: &TrainConfig,
    pixel_count: u64,
) -> Result<u64, DomainError> {
    let buffers = appearance_forward_transient_rgb_buffer_count(config);
    if buffers == 0 {
        return Ok(0);
    }
    let rgb12 = appearance_pixel_rgb12(pixel_count)?;
    rgb12.checked_mul(buffers).ok_or_else(|| {
        err(
            ErrorCode::AllocationFailed,
            "appearance_staging",
            "appearance forward transient peak overflow",
        )
    })
}

fn appearance_vjp_transient_peak_bytes(
    config: &TrainConfig,
    layout: &NativeDefaultAppearanceLayout,
    pixel_count: u64,
) -> Result<u64, DomainError> {
    let buffers = appearance_vjp_additional_rgb_buffer_count(config);
    let rgb12 = appearance_pixel_rgb12(pixel_count)?;
    let rgb_peak = if buffers == 0 {
        0
    } else {
        rgb12.checked_mul(buffers).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "appearance_staging",
                "appearance VJP RGB peak overflow",
            )
        })?
    };
    let non_rgb = appearance_non_rgb_vjp_peak_bytes(config, layout, pixel_count)?;
    rgb_peak.checked_add(non_rgb).ok_or_else(|| {
        err(
            ErrorCode::AllocationFailed,
            "appearance_staging",
            "appearance VJP transient peak overflow",
        )
    })
}

fn appearance_render_backward_peak_bytes(
    config: &TrainConfig,
    pixel_count: u64,
) -> Result<u64, DomainError> {
    if !appearance_enabled(config) {
        return Ok(0);
    }
    // Cotangent map is the live loss gradient buffer (borrowed); only rematerialized
    // raw RGB may still be staged beside splat backward.
    appearance_pixel_rgb12(pixel_count)
}

fn appearance_frame_workspace_peak_bytes(
    config: &TrainConfig,
    layout: &NativeDefaultAppearanceLayout,
    pixel_count: u64,
) -> Result<u64, DomainError> {
    let forward = appearance_forward_transient_peak_bytes(config, pixel_count)?;
    let vjp = appearance_vjp_transient_peak_bytes(config, layout, pixel_count)?;
    let backward = appearance_render_backward_peak_bytes(config, pixel_count)?;
    let phased = forward
        .checked_add(vjp)
        .and_then(|v| v.checked_add(backward))
        .ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "appearance_staging",
                "appearance phased workspace peak overflow",
            )
        })?;
    let rgb12 = appearance_pixel_rgb12(pixel_count)?;
    let rgb_buffers = appearance_co_resident_rgb_buffer_count(config);
    let legacy_rgb = if rgb_buffers == 0 {
        0
    } else {
        rgb12.checked_mul(rgb_buffers).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "appearance_staging",
                "appearance RGB co-resident peak overflow",
            )
        })?
    };
    let legacy_non_rgb = appearance_non_rgb_vjp_peak_bytes(config, layout, pixel_count)?;
    let legacy = legacy_rgb.checked_add(legacy_non_rgb).ok_or_else(|| {
        err(
            ErrorCode::AllocationFailed,
            "appearance_staging",
            "appearance frame workspace peak overflow",
        )
    })?;
    Ok(phased.max(legacy))
}

impl NativeDefaultAppearanceLayout {
    pub fn for_config(
        config: &TrainConfig,
        n_post_frames: usize,
        max_frame_rgb_bytes: u64,
    ) -> Result<Self, DomainError> {
        if n_post_frames == 0 {
            return Err(err(
                ErrorCode::InvalidArgument,
                "post_frames",
                "appearance requires at least one train-split post frame slot",
            ));
        }
        let shape = config.bilagrid_shape;
        let layers = shape[2].max(1) as usize;
        let grid_h = shape[1].max(1) as usize;
        let grid_w = shape[0].max(1) as usize;
        let channels = 9usize;
        let grid_cells = n_post_frames
            .checked_mul(layers)
            .and_then(|v| v.checked_mul(grid_h))
            .and_then(|v| v.checked_mul(grid_w))
            .and_then(|v| v.checked_mul(channels))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "bilagrid_shape",
                    "bilagrid cell count overflow",
                )
            })?;
        let ppisp_params = n_post_frames.checked_mul(9).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "ppisp",
                "ppisp param count overflow",
            )
        })?;
        let floats = grid_cells
            .checked_add(ppisp_params)
            .and_then(|p| p.checked_mul(3))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "appearance_bytes",
                    "appearance float payload overflow",
                )
            })?;
        let retained_bytes = (floats as u64).checked_mul(4).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "appearance_bytes",
                "appearance byte payload overflow",
            )
        })?;
        let max_pixels = max_frame_rgb_bytes.checked_div(12).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "appearance_staging",
                "max train frame RGB byte bound invalid",
            )
        })?;
        let provisional = Self {
            ncam: n_post_frames,
            layers,
            grid_h,
            grid_w,
            channels,
            ppisp_params,
            grid_cells,
            retained_bytes,
            step_staging_bytes: 0,
        };
        let step_staging_bytes =
            appearance_frame_workspace_peak_bytes(config, &provisional, max_pixels)?;
        Ok(Self {
            ncam: n_post_frames,
            layers,
            grid_h,
            grid_w,
            channels,
            ppisp_params,
            grid_cells,
            retained_bytes,
            step_staging_bytes,
        })
    }

    pub fn step_staging_bytes(&self) -> u64 {
        self.step_staging_bytes
    }

    /// Conservative setup / whole-frame estimate (sum of phased peaks).
    pub fn runtime_frame_workspace_peak_bytes(
        &self,
        config: &TrainConfig,
        width: u32,
        height: u32,
    ) -> Result<u64, DomainError> {
        let pixel_count = (width as u64).checked_mul(height as u64).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "appearance_staging",
                "appearance frame pixel count overflow",
            )
        })?;
        appearance_frame_workspace_peak_bytes(config, self, pixel_count)
    }

    /// Transient peak during appearance forward while render/target/raw RGB live.
    pub fn runtime_forward_transient_peak_bytes(
        &self,
        config: &TrainConfig,
        width: u32,
        height: u32,
    ) -> Result<u64, DomainError> {
        let pixel_count = (width as u64).checked_mul(height as u64).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "appearance_staging",
                "appearance frame pixel count overflow",
            )
        })?;
        appearance_forward_transient_peak_bytes(config, pixel_count)
    }

    /// Transient peak for appearance VJP after loss: rematerialize raw+pre, then VJP scratch.
    pub fn runtime_vjp_transient_peak_bytes(
        &self,
        config: &TrainConfig,
        width: u32,
        height: u32,
    ) -> Result<u64, DomainError> {
        let pixel_count = (width as u64).checked_mul(height as u64).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "appearance_staging",
                "appearance frame pixel count overflow",
            )
        })?;
        appearance_vjp_transient_peak_bytes(config, self, pixel_count)
    }

    /// Additional live bytes for splat backward after appearance VJP (raw RGB + owned PG).
    pub fn runtime_render_backward_peak_bytes(
        &self,
        config: &TrainConfig,
        width: u32,
        height: u32,
    ) -> Result<u64, DomainError> {
        let pixel_count = (width as u64).checked_mul(height as u64).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "appearance_staging",
                "appearance frame pixel count overflow",
            )
        })?;
        appearance_render_backward_peak_bytes(config, pixel_count)
    }
}

/// Per-step appearance optimizer state (FP32 AdaGrad).
pub struct NativeDefaultAppearance {
    layout: NativeDefaultAppearanceLayout,
    frame_to_slot: BTreeMap<usize, usize>,
    pub ppisp_params: Vec<f32>,
    pub ppisp_accum: Vec<f32>,
    ppisp_grads_staging: Vec<f32>,
    pub grid: Vec<f32>,
    pub grid_accum: Vec<f32>,
    grid_grads_staging: Vec<f32>,
    ppisp_lr: f32,
    bilagrid_lr: f32,
    tv_weight: f32,
    reg_exposure_mean: f32,
    reg_color_mean: f32,
    exposure_arithmetic_mean: bool,
    enabled_ppisp: bool,
    enabled_rgb_grid: bool,
}

impl NativeDefaultAppearance {
    pub(crate) fn optimizer_weights(&self) -> [f32; 6] {
        [
            self.ppisp_lr,
            self.bilagrid_lr,
            self.tv_weight,
            self.reg_exposure_mean,
            self.reg_color_mean,
            f32::from(self.exposure_arithmetic_mean),
        ]
    }

    pub fn layout(&self) -> &NativeDefaultAppearanceLayout {
        &self.layout
    }

    pub fn retained_host_bytes(&self) -> u64 {
        self.layout.retained_bytes
    }

    pub fn step_staging_bytes(&self) -> u64 {
        self.layout.step_staging_bytes
    }

    pub fn ppisp_enabled(&self) -> bool {
        self.enabled_ppisp
    }

    pub fn rgb_grid_enabled(&self) -> bool {
        self.enabled_rgb_grid
    }

    pub fn slot_for_frame_index(&self, frame_index: usize) -> Result<usize, DomainError> {
        self.frame_to_slot
            .get(&frame_index)
            .copied()
            .ok_or_else(|| {
                err(
                    ErrorCode::InvalidArgument,
                    "frame_index",
                    "training frame has no post appearance slot",
                )
            })
    }

    pub(crate) fn exposure_log2(&self, frame_index: usize) -> Result<f32, DomainError> {
        let slot = self.slot_for_frame_index(frame_index)?;
        self.ppisp_params
            .get(slot * 9)
            .copied()
            .filter(|value| value.is_finite())
            .ok_or_else(|| {
                err(
                    ErrorCode::IntegrityMismatch,
                    "ppisp_exposure",
                    "appearance slot lacks a finite log2 exposure",
                )
            })
    }

    pub fn try_new(
        config: &TrainConfig,
        dataset: &ParsedDataset,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        cancel.check()?;
        admit_native_default_appearance_with_dataset(config, dataset, cancel)?;
        let mut max_rgb = 0u64;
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
            let bytes = (frame.width as u64)
                .checked_mul(frame.height as u64)
                .and_then(|p| p.checked_mul(12))
                .ok_or_else(|| {
                    err(
                        ErrorCode::AllocationFailed,
                        "appearance_staging",
                        "train frame RGB byte bound overflow",
                    )
                })?;
            max_rgb = max_rgb.max(bytes);
        }
        let layout =
            NativeDefaultAppearanceLayout::for_config(config, frame_to_slot.len(), max_rgb)?;
        let ppisp_params = vec![0.0f32; layout.ppisp_params];
        let ppisp_accum = vec![0.0f32; layout.ppisp_params];
        let ppisp_grads_staging = vec![0.0f32; layout.ppisp_params];
        let grid = vec![0.0f32; layout.grid_cells];
        let grid_accum = vec![0.0f32; layout.grid_cells];
        let grid_grads_staging = vec![0.0f32; layout.grid_cells];
        if config.use_ppisp && config.use_adagrad_ppisp_optim && config.ppisp_adagrad_lr < 0.0 {
            return Err(err(
                ErrorCode::InvalidArgument,
                "ppisp_adagrad_lr",
                "PPISP AdaGrad learning rate must be non-negative when AdaGrad is enabled",
            ));
        }
        if config.use_bilateral_grid
            && config.use_adagrad_bilagrid_optim
            && config.bilagrid_adagrad_lr < 0.0
        {
            return Err(err(
                ErrorCode::InvalidArgument,
                "bilagrid_adagrad_lr",
                "RGB bilagrid AdaGrad learning rate must be non-negative when AdaGrad is enabled",
            ));
        }
        Ok(Self {
            layout,
            frame_to_slot,
            ppisp_params,
            ppisp_accum,
            ppisp_grads_staging,
            grid,
            grid_accum,
            grid_grads_staging,
            ppisp_lr: config.ppisp_adagrad_lr,
            bilagrid_lr: config.bilagrid_adagrad_lr,
            tv_weight: config.bilagrid_tv_loss_weight,
            reg_exposure_mean: config.ppisp_reg_exposure_mean,
            reg_color_mean: config.ppisp_reg_color_mean,
            exposure_arithmetic_mean: config.ppisp_exposure_arithmetic_mean,
            enabled_ppisp: config.use_ppisp,
            enabled_rgb_grid: config.use_bilateral_grid,
        })
    }

    pub fn discard_step_staging(&mut self) {
        for v in self.ppisp_grads_staging.iter_mut() {
            *v = 0.0;
        }
        for v in self.grid_grads_staging.iter_mut() {
            *v = 0.0;
        }
    }

    pub fn forward_training_rgb(
        &self,
        raw_rgb: &[f32],
        frame_index: usize,
        height: usize,
        width: usize,
    ) -> Result<Vec<f32>, DomainError> {
        if !self.enabled_ppisp && !self.enabled_rgb_grid {
            return Ok(raw_rgb.to_vec());
        }
        let slot = self.slot_for_frame_index(frame_index)?;
        let slot_i = slot as i32;
        let n = height * width * 3;
        if self.enabled_ppisp && !self.enabled_rgb_grid {
            let mut corrected = vec![0.0f32; n];
            let base = slot * 9;
            let mut param9 = [0.0f32; 9];
            param9.copy_from_slice(&self.ppisp_params[base..base + 9]);
            for pix in 0..(height * width) {
                let b = pix * 3;
                let rgb = [raw_rgb[b], raw_rgb[b + 1], raw_rgb[b + 2]];
                let out = apply_ppisp_no_crf_no_vig_pixel(rgb, &param9);
                corrected[b..b + 3].copy_from_slice(&out);
            }
            return Ok(corrected);
        }
        if self.enabled_rgb_grid && !self.enabled_ppisp {
            let mut corrected = vec![0.0f32; n];
            rgb_bilagrid_ppisp_forward(
                raw_rgb,
                &self.grid,
                slot_i,
                height,
                width,
                self.layout.ncam,
                self.layout.layers,
                self.layout.grid_h,
                self.layout.grid_w,
                &mut corrected,
            );
            return Ok(corrected);
        }
        let (_, corrected) = fixed_appearance_forward_cpu(
            raw_rgb,
            &self.ppisp_params,
            &self.grid,
            slot_i,
            slot_i,
            height,
            width,
            self.layout.ncam,
            self.layout.layers,
            self.layout.grid_h,
            self.layout.grid_w,
        );
        Ok(corrected)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn backward_training_rgb(
        &mut self,
        loss_grad: &[f32],
        raw_rgb: &[f32],
        pre_bilagrid: &[f32],
        frame_index: usize,
        height: usize,
        width: usize,
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, DomainError> {
        cancel.check()?;
        if !self.enabled_ppisp && !self.enabled_rgb_grid {
            return Ok(loss_grad.to_vec());
        }
        let slot = self.slot_for_frame_index(frame_index)?;
        if self.enabled_rgb_grid {
            assert_eq!(loss_grad.len(), height * width * 3);
        }
        let loss_pixels = loss_grad.as_chunks::<3>().0;
        self.backward_training_rgb_from(
            |index| loss_pixels[index],
            raw_rgb,
            pre_bilagrid,
            slot,
            height,
            width,
            cancel,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn backward_training_pixel_gradients(
        &mut self,
        loss_grad: &[PixelGradient],
        raw_rgb: &[f32],
        pre_bilagrid: &[f32],
        frame_index: usize,
        height: usize,
        width: usize,
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, DomainError> {
        cancel.check()?;
        let slot = self.slot_for_frame_index(frame_index)?;
        assert_eq!(loss_grad.len(), height * width);
        self.backward_training_rgb_from(
            |index| loss_grad[index].rgb.map(|value| value as f32),
            raw_rgb,
            pre_bilagrid,
            slot,
            height,
            width,
            cancel,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn backward_training_rgb_from(
        &mut self,
        read_cotangent: impl Fn(usize) -> [f32; 3],
        raw_rgb: &[f32],
        pre_bilagrid: &[f32],
        slot: usize,
        height: usize,
        width: usize,
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, DomainError> {
        let slot_i = slot as i32;
        let raw_rgb_cotan = if self.enabled_ppisp && !self.enabled_rgb_grid {
            let base = slot * 9;
            let mut params = [0.0f32; 9];
            params.copy_from_slice(&self.ppisp_params[base..base + 9]);
            let mut cotan = vec![0.0f32; height * width * 3];
            let mut delta = vec![0.0f32; self.layout.ncam * 9];
            for pix in 0..(height * width) {
                if pix.is_multiple_of(4096) {
                    cancel.check()?;
                }
                let b = pix * 3;
                let rgb = [raw_rgb[b], raw_rgb[b + 1], raw_rgb[b + 2]];
                let gout = read_cotangent(pix);
                let (gin, gparams) =
                    crate::fixed_appearance_vjp::apply_ppisp_no_crf_no_vig_vjp(rgb, &params, gout);
                cotan[b..b + 3].copy_from_slice(&gin);
                for i in 0..9 {
                    delta[slot * 9 + i] += gparams[i];
                }
            }
            self.accumulate_ppisp_delta(&delta)?;
            cotan
        } else {
            let (intermediate, image_grad) = rgb_bilagrid_ppisp_vjp_from(
                read_cotangent,
                pre_bilagrid,
                &self.grid,
                slot_i,
                height,
                width,
                self.layout.ncam,
                self.layout.layers,
                self.layout.grid_h,
                self.layout.grid_w,
            );
            let raw_rgb_cotan = if self.enabled_ppisp {
                let (cotangent, delta) = appearance_ppisp_no_crf_no_vig_vjp(
                    raw_rgb,
                    &intermediate,
                    &self.ppisp_params,
                    slot_i,
                    height,
                    width,
                    self.layout.ncam,
                );
                self.accumulate_ppisp_delta(&delta)?;
                cotangent
            } else {
                intermediate
            };
            self.scatter_grid_grad_for_slot(slot, &image_grad, cancel)?;
            raw_rgb_cotan
        };
        Ok(raw_rgb_cotan)
    }

    #[cfg(test)]
    pub(crate) fn staged_rgb_gradients(&self) -> (&[f32], &[f32]) {
        (&self.ppisp_grads_staging, &self.grid_grads_staging)
    }

    pub(crate) fn accumulate_ppisp_delta(&mut self, delta: &[f32]) -> Result<(), DomainError> {
        if delta.len() != self.ppisp_grads_staging.len() {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "ppisp_grad",
                "ppisp gradient delta length mismatch",
            ));
        }
        for (i, g) in delta.iter().enumerate() {
            if g.is_finite() && *g != 0.0 {
                self.ppisp_grads_staging[i] += g;
            }
        }
        Ok(())
    }

    pub(crate) fn accumulate_ppisp_slot_delta(
        &mut self,
        slot: usize,
        delta: &[f32; 9],
    ) -> Result<(), DomainError> {
        let staging = self
            .ppisp_grads_staging
            .as_chunks_mut::<9>()
            .0
            .get_mut(slot)
            .ok_or_else(|| {
                err(
                    ErrorCode::IntegrityMismatch,
                    "ppisp_grad",
                    "PPISP gradient slot differs",
                )
            })?;
        for (value, delta) in staging.iter_mut().zip(delta) {
            *value += *delta;
        }
        Ok(())
    }

    pub(crate) fn scatter_grid_grad_for_slot(
        &mut self,
        slot: usize,
        image_grad: &[f32],
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        cancel.check()?;
        let per_cam = self.layout.layers * self.layout.grid_h * self.layout.grid_w * 9;
        if image_grad.len() != per_cam {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "grid_grad",
                "bilagrid image_grad length mismatch",
            ));
        }
        let base = slot.checked_mul(per_cam).ok_or_else(|| {
            err(
                ErrorCode::AllocationFailed,
                "grid_grad",
                "grid slot overflow",
            )
        })?;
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

    /// Add global regularizer gradients into staging before model/lifecycle update.
    pub fn prepare_optim_step(&mut self, cancel: &CancelToken) -> Result<(), DomainError> {
        cancel.check()?;
        if self.enabled_ppisp {
            ppisp_no_crf_no_vig_mean_reg_grads(
                &self.ppisp_params,
                &mut self.ppisp_grads_staging,
                self.layout.ncam,
                self.reg_exposure_mean,
                self.reg_color_mean,
                self.exposure_arithmetic_mean,
            );
        }
        if self.enabled_rgb_grid && self.tv_weight > 0.0 {
            let per_cam = self.layout.layers * self.layout.grid_h * self.layout.grid_w * 9;
            for slot in 0..self.layout.ncam {
                if slot.is_multiple_of(8) {
                    cancel.check()?;
                }
                let base = slot * per_cam;
                bilagrid_ppisp_tv_grads_slot(
                    &self.grid[base..base + per_cam],
                    &mut self.grid_grads_staging[base..base + per_cam],
                    self.layout.layers,
                    self.layout.grid_h,
                    self.layout.grid_w,
                    self.tv_weight,
                    self.layout.ncam,
                );
            }
        }
        Ok(())
    }

    /// Apply AdaGrad over pre-admitted owned slices after successful lifecycle update.
    pub fn publish_optim_step(&mut self) {
        if self.enabled_ppisp {
            if self.ppisp_lr > 0.0 {
                adagrad_step(
                    &mut self.ppisp_params,
                    &mut self.ppisp_grads_staging,
                    &mut self.ppisp_accum,
                    self.ppisp_lr,
                );
            } else {
                self.ppisp_grads_staging.fill(0.0);
            }
        } else {
            self.ppisp_grads_staging.fill(0.0);
        }
        if self.enabled_rgb_grid && self.bilagrid_lr > 0.0 {
            let per_cam = self.layout.layers * self.layout.grid_h * self.layout.grid_w * 9;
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

    /// Hold-out eval: raw render only (no appearance correction), matching C++ eval bypass.
    pub fn forward_eval_bypass(raw_rgb: &[f32]) -> Vec<f32> {
        raw_rgb.to_vec()
    }
}

/// Itemized setup admission bytes for default appearance (0 when disabled).
pub fn native_default_appearance_setup_parts(
    config: &TrainConfig,
    dataset: &ParsedDataset,
) -> Result<NativeDefaultAppearanceSetupBytes, DomainError> {
    if !appearance_enabled(config) {
        return Ok(NativeDefaultAppearanceSetupBytes {
            retained_bytes: 0,
            step_staging_bytes: 0,
        });
    }
    let cancel = spirula_core::CancelToken::new();
    admit_native_default_appearance_with_dataset(config, dataset, &cancel)?;
    let mut max_rgb = 0u64;
    let mut count = 0usize;
    for &frame_index in &dataset.split.train {
        if frame_index >= dataset.frames.len() {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "train_split",
                "train split references unknown frame index",
            ));
        }
        count += 1;
        let frame = &dataset.frames[frame_index];
        let bytes = (frame.width as u64)
            .checked_mul(frame.height as u64)
            .and_then(|p| p.checked_mul(12))
            .ok_or_else(|| {
                err(
                    ErrorCode::AllocationFailed,
                    "appearance_staging",
                    "train frame RGB byte bound overflow",
                )
            })?;
        max_rgb = max_rgb.max(bytes);
    }
    let layout = NativeDefaultAppearanceLayout::for_config(config, count, max_rgb)?;
    Ok(NativeDefaultAppearanceSetupBytes {
        retained_bytes: layout.retained_bytes,
        step_staging_bytes: layout.step_staging_bytes,
    })
}

/// Peak host bytes for appearance setup admission (retained + step staging); 0 if disabled.
pub fn native_default_appearance_setup_bytes(
    config: &TrainConfig,
    dataset: &ParsedDataset,
) -> Result<u64, DomainError> {
    native_default_appearance_setup_parts(config, dataset)?.total_setup_peak()
}

/// Split-batch stepping folds splat grads across views but requires every issued
/// train frame to map to a post appearance slot.
pub fn admit_native_default_appearance_split_batch(
    config: &TrainConfig,
    issued: &[usize],
    appearance: &NativeDefaultAppearance,
) -> Result<(), DomainError> {
    if !appearance_enabled(config) || issued.len() <= 1 {
        return Ok(());
    }
    for &frame_index in issued {
        appearance.slot_for_frame_index(frame_index).map_err(|_| {
            err(
                ErrorCode::InvalidState,
                "split_batch",
                format!(
                    "split batch cannot consume appearance: issued frame {frame_index} \
                     has no train post-slot mapping"
                ),
            )
        })?;
    }
    Ok(())
}

pub fn admit_native_default_appearance_config(config: &TrainConfig) -> Result<(), DomainError> {
    if !config.use_ppisp && !config.use_bilateral_grid {
        return Ok(());
    }
    // FT4 appearance admits q0; FT6 q1+fused uses the same host appearance math
    // after the render→loss FP16 seam. Unsupported levels stay rejected upstream.
    if config.quantization_level != 0 && config.quantization_level != 1 {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "quantization_level",
            "default appearance admits quantization_level 0 or 1",
        ));
    }
    if config.quantization_level == 1 && !config.use_fused_proj_bwd_optim {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "quantization_level",
            "default appearance with quantization_level=1 requires use_fused_proj_bwd_optim=true",
        ));
    }
    if config.ppisp_param_type != "no_crf_no_vig" {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "ppisp_param_type",
            "default appearance admits only ppisp_param_type=no_crf_no_vig",
        ));
    }
    if config.use_bilateral_grid && config.bilagrid_type != "ppisp" {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "bilagrid_type",
            "default RGB appearance admits only bilagrid_type=ppisp",
        ));
    }
    if config.use_ppisp && !config.use_adagrad_ppisp_optim {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "use_adagrad_ppisp_optim",
            "default appearance requires AdaGrad for PPISP when enabled",
        ));
    }
    if config.use_bilateral_grid && !config.use_adagrad_bilagrid_optim {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "use_adagrad_bilagrid_optim",
            "default appearance requires AdaGrad for RGB bilagrid when enabled",
        ));
    }
    if config.use_ppisp && config.use_bilateral_grid && !config.apply_ppisp_before_bilagrid {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "apply_ppisp_before_bilagrid",
            "default appearance admits only apply_ppisp_before_bilagrid=true",
        ));
    }
    if config.use_bilateral_grid {
        let shape = config.bilagrid_shape;
        if shape != [16, 16, 8] {
            return Err(err(
                ErrorCode::UnimplementedOption,
                "bilagrid_shape",
                "default RGB appearance admits only bilagrid_shape [16,16,8]",
            ));
        }
    }
    if config.ppisp_exposure_from_exif {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "ppisp_exposure_from_exif",
            "EXIF PPISP exposure initialization is unsupported",
        ));
    }
    if config.apply_ppisp_before_color_space {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "apply_ppisp_before_color_space",
            "default appearance admits only apply_ppisp_before_color_space=false",
        ));
    }
    if config.color_shift_reg_weight > 0.0 {
        return Err(err(
            ErrorCode::UnimplementedOption,
            "color_shift_reg_weight",
            "positive color_shift_reg_weight has no default-appearance consumer",
        ));
    }
    if config.use_ppisp && config.use_adagrad_ppisp_optim && config.ppisp_adagrad_lr < 0.0 {
        return Err(err(
            ErrorCode::InvalidArgument,
            "ppisp_adagrad_lr",
            "PPISP AdaGrad learning rate must be non-negative when AdaGrad is enabled",
        ));
    }
    if config.use_bilateral_grid
        && config.use_adagrad_bilagrid_optim
        && config.bilagrid_adagrad_lr < 0.0
    {
        return Err(err(
            ErrorCode::InvalidArgument,
            "bilagrid_adagrad_lr",
            "RGB bilagrid AdaGrad learning rate must be non-negative when AdaGrad is enabled",
        ));
    }
    Ok(())
}

pub fn admit_native_default_appearance_geometry(
    config: &TrainConfig,
    dataset: &spirula_io::ParsedDataset,
    cancel: &spirula_core::CancelToken,
) -> Result<(), DomainError> {
    // Geometry modalities are owned by depth/normal geometry modules.
    let activity = spirula_io::probe_trainer_core_aux_activity(dataset, config, cancel)?;
    if config.use_bilateral_grid_for_geometry && activity.has_depth {
        crate::admit_native_depth_geometry_config(config)?;
    }
    // Median is always an explicit reject; live mean-normal admits only with sidecars.
    if config.median_normal_supervision_weight > 0.0
        || (activity.has_normal && crate::normal_supervision_enabled(config))
    {
        crate::admit_native_normal_geometry_config(config)?;
    }
    if activity.has_normal && crate::normal_supervision_enabled(config) {
        crate::admit_native_normal_geometry_with_dataset(config, dataset, cancel)?;
    }
    Ok(())
}

pub fn admit_native_default_appearance_with_dataset(
    config: &TrainConfig,
    dataset: &spirula_io::ParsedDataset,
    cancel: &spirula_core::CancelToken,
) -> Result<(), DomainError> {
    admit_native_default_appearance_config(config)?;
    admit_native_default_appearance_geometry(config, dataset, cancel)
}

pub fn appearance_enabled(config: &TrainConfig) -> bool {
    config.use_ppisp || config.use_bilateral_grid
}

#[cfg(test)]
mod tests {
    use super::*;
    use spirula_io::colmap::ParsedDataset;

    fn tiny_dataset() -> ParsedDataset {
        spirula_io::load_colmap_dataset(
            &std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../fixtures/datasets/tiny-colmap"),
            &spirula_io::ColmapLoadConfig::default(),
            None,
        )
        .unwrap()
    }

    fn default_appearance_train_config() -> TrainConfig {
        TrainConfig {
            quantization_level: 0,
            use_ppisp: true,
            use_bilateral_grid: true,
            depth_supervision_weight: 0.0,
            normal_supervision_weight: 0.0,
            ..Default::default()
        }
    }

    #[test]
    fn slots_follow_train_split_not_colmap_camera() {
        let c = default_appearance_train_config();
        let ds = tiny_dataset();
        let app = NativeDefaultAppearance::try_new(&c, &ds, &CancelToken::new()).unwrap();
        assert_eq!(app.layout().ncam, ds.split.train.len());
        for &fi in &ds.split.train {
            assert!(app.slot_for_frame_index(fi).is_ok());
        }
        assert!(app.slot_for_frame_index(999).is_err());
    }

    #[test]
    fn layout_default_grid_shape() {
        let c = TrainConfig {
            quantization_level: 0,
            use_ppisp: true,
            use_bilateral_grid: true,
            ..Default::default()
        };
        admit_native_default_appearance_config(&c).unwrap();
        let layout = NativeDefaultAppearanceLayout::for_config(&c, 2, 12 * 64 * 48).unwrap();
        assert_eq!(layout.layers, 8);
        assert_eq!(layout.grid_h, 16);
        assert_eq!(layout.grid_w, 16);
        assert!(layout.step_staging_bytes > 0);
        let peak = layout
            .runtime_frame_workspace_peak_bytes(&c, 64, 48)
            .unwrap();
        assert_eq!(peak, layout.step_staging_bytes);
    }

    #[test]
    fn color_shift_reg_weight_rejects_when_positive() {
        let c = TrainConfig {
            quantization_level: 0,
            use_ppisp: true,
            color_shift_reg_weight: 0.01,
            ..Default::default()
        };
        let err = admit_native_default_appearance_config(&c).unwrap_err();
        assert_eq!(err.code(), ErrorCode::UnimplementedOption);
        assert!(err.message().contains("color_shift_reg_weight"));
    }

    #[test]
    fn negative_adagrad_lr_rejects_zero_inactive_ok() {
        let mut c = TrainConfig {
            quantization_level: 0,
            use_ppisp: true,
            ppisp_adagrad_lr: -0.01,
            ..Default::default()
        };
        let err = admit_native_default_appearance_config(&c).unwrap_err();
        assert_eq!(err.code(), ErrorCode::InvalidArgument);
        c.ppisp_adagrad_lr = 0.0;
        admit_native_default_appearance_config(&c).unwrap();
    }

    #[test]
    fn setup_parts_split_retained_and_staging() {
        let c = default_appearance_train_config();
        let ds = tiny_dataset();
        let parts = native_default_appearance_setup_parts(&c, &ds).unwrap();
        assert!(parts.retained_bytes > 0);
        assert!(parts.step_staging_bytes > 0);
        assert_eq!(
            parts.total_setup_peak().unwrap(),
            native_default_appearance_setup_bytes(&c, &ds).unwrap()
        );
    }

    #[test]
    fn init_zero_ppisp_and_grid() {
        let c = default_appearance_train_config();
        let ds = tiny_dataset();
        let app = NativeDefaultAppearance::try_new(&c, &ds, &CancelToken::new()).unwrap();
        assert!(app.ppisp_params.iter().all(|&v| v == 0.0));
        assert!(app.grid.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn active_normal_geometry_admits_with_tracked_fixture() {
        use spirula_io::temp_harness::TempHarness;
        let ds = tiny_dataset();
        let temp = TempHarness::new().unwrap();
        let mut moved = ds.clone();
        moved.dataset_dir = temp.path().to_path_buf();
        let img = temp.child("images/tiny.png").unwrap();
        std::fs::create_dir_all(img.parent().unwrap()).unwrap();
        std::fs::copy(&ds.frames[0].path, &img).unwrap();
        moved.frames[0].path = img;
        let normal = temp.child("normals/tiny.png").unwrap();
        std::fs::create_dir_all(normal.parent().unwrap()).unwrap();
        std::fs::copy(
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../fixtures/images/ft4_geometry_normal_64x48.png"),
            &normal,
        )
        .unwrap();
        let c = TrainConfig {
            quantization_level: 0,
            use_ppisp: true,
            use_bilateral_grid: true,
            use_bilateral_grid_for_geometry: true,
            use_adagrad_bilagrid_optim: true,
            bilagrid_shape_geometry: [8, 8, 4],
            bilagrid_adagrad_normal_lr: 0.01,
            load_normals: true,
            normal_supervision_weight: 0.1,
            median_normal_supervision_weight: 0.0,
            depth_supervision_weight: 0.0,
            num_loss_scales: 0,
            warp_to_pinhole: false,
            warp_spherical_to_pinhole: false,
            ..Default::default()
        };
        let cancel = CancelToken::new();
        admit_native_default_appearance_geometry(&c, &moved, &cancel).unwrap();
    }

    #[test]
    fn median_normal_weight_rejects_from_appearance_geometry() {
        let ds = tiny_dataset();
        let c = TrainConfig {
            quantization_level: 0,
            use_ppisp: true,
            use_bilateral_grid: true,
            load_normals: true,
            normal_supervision_weight: 0.0,
            median_normal_supervision_weight: 0.1,
            ..Default::default()
        };
        let err =
            admit_native_default_appearance_geometry(&c, &ds, &CancelToken::new()).unwrap_err();
        assert_eq!(
            err.context_value(ContextKey::Field),
            Some("median_normal_supervision_weight")
        );
    }

    #[test]
    fn ppisp_only_backward_with_empty_pre_bilagrid() {
        let c = TrainConfig {
            quantization_level: 0,
            use_ppisp: true,
            use_bilateral_grid: false,
            depth_supervision_weight: 0.0,
            normal_supervision_weight: 0.0,
            ..Default::default()
        };
        admit_native_default_appearance_config(&c).unwrap();
        let ds = tiny_dataset();
        let cancel = CancelToken::new();
        let mut app = NativeDefaultAppearance::try_new(&c, &ds, &cancel).unwrap();
        let fi = ds.split.train[0];
        let frame = &ds.frames[fi];
        let h = frame.height as usize;
        let w = frame.width as usize;
        let n = h * w * 3;
        let raw = vec![0.4f32; n];
        app.ppisp_params[0] = 0.25;
        let loss_grad = vec![1.0f32; n];
        let cotan = app
            .backward_training_rgb(&loss_grad, &raw, &[], fi, h, w, &cancel)
            .unwrap();
        assert_eq!(cotan.len(), n);
        assert!(cotan.iter().any(|v| *v != 1.0));
        assert!(
            app.ppisp_grads_staging[0].abs() > 0.0,
            "PPISP-only backward must accumulate table grads with empty pre_bilagrid"
        );
    }

    #[test]
    fn discard_staging_leaves_params() {
        let c = default_appearance_train_config();
        let ds = tiny_dataset();
        let mut app = NativeDefaultAppearance::try_new(&c, &ds, &CancelToken::new()).unwrap();
        let p0 = app.ppisp_params[0];
        let a0 = app.ppisp_accum[0];
        app.prepare_optim_step(&CancelToken::new()).unwrap();
        app.publish_optim_step();
        app.discard_step_staging();
        assert_eq!(app.ppisp_params[0], p0);
        assert_eq!(app.ppisp_accum[0], a0);
    }
}
#[test]
fn vjp_peak_excludes_duplicate_pixel_gradients() {
    let c = TrainConfig {
        quantization_level: 0,
        use_ppisp: true,
        use_bilateral_grid: true,
        ..Default::default()
    };
    let layout = NativeDefaultAppearanceLayout::for_config(&c, 2, 12 * 64 * 48).unwrap();
    let vjp = layout.runtime_vjp_transient_peak_bytes(&c, 64, 48).unwrap();
    let pixels = 64u64 * 48;
    let non_rgb = appearance_non_rgb_vjp_peak_bytes(&c, &layout, pixels).unwrap();
    assert_eq!(non_rgb, 8 * 16 * 16 * 9 * 4 + 2 * 9 * 4); // image_grad + ppisp, no PG
    assert!(vjp < pixels * 2 * 48);
}
