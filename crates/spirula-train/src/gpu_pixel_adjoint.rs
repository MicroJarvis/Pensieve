use crate::native_default_loss::{
    NativeDefaultLossOutput, native_default_loss_gpu_bounds, needs_ssim_pass, ssim_pass_map_mode,
    ssim_pass_map_weight,
};
use crate::native_loss_weights::{NativeDefaultLossWeights, effective_loss_scales};
use crate::native_rgb_loss::fp32_reduced_rgb_mse;
use crate::{
    NativeRgbLossBounds, NativeRgbLossBudget, NativeRgbLossInput, NativeSsimBudget, NativeSsimInput,
};
use spirula_core::{CancelToken, DomainError, ErrorCode};
use spirula_gpu::{
    BufferDesc, BufferHandle, BufferUsage, ComputePipelineDesc, GpuContext, ResourceLabel,
    SpecConstants,
};
use std::time::{Duration, Instant};

const SHADER: &str = include_str!("../shaders/native-pixel-adjoint.wgsl");
const PACK_SHADER: &str = include_str!("../shaders/native-loss-images.wgsl");

fn error(code: ErrorCode, message: &str) -> DomainError {
    DomainError::try_new(code, message).expect("device pixel adjoint error")
}

fn label(kind: &str, name: &str) -> ResourceLabel {
    ResourceLabel::parse(&format!("spirula:train:{kind}:{name}")).expect("pixel adjoint label")
}

pub(crate) enum LossRender<'a> {
    Host(&'a [[f32; 3]]),
    Device(&'a spirula_render::DeviceCompositeImage),
    Appearance {
        buffer: &'a BufferHandle,
        extent: (u32, u32),
        size: u64,
        offset_words: u32,
        defer_validation: bool,
    },
}

pub(crate) struct DevicePixelLoss {
    pub(crate) host: NativeDefaultLossOutput,
    pub(crate) gradients: BufferHandle,
    pub(crate) deferred: Option<DeferredPixelLoss>,
}

pub(crate) struct DeferredPixelLoss {
    summary: BufferHandle,
    metric_bytes: u64,
    count: u32,
    ssim_lambda: f32,
    use_ssim: bool,
}

impl DeferredPixelLoss {
    pub(crate) fn bytes(&self) -> u64 {
        self.metric_bytes * (1 + u64::from(self.use_ssim))
    }

    pub(crate) fn append(
        &self,
        ctx: &mut GpuContext,
        publication: &BufferHandle,
        offset: u64,
    ) -> Result<(), DomainError> {
        ctx.copy_buffer(&self.summary, 0, publication, offset, self.bytes())
    }

    pub(crate) fn read(
        &self,
        ctx: &mut GpuContext,
        cancel: &CancelToken,
    ) -> Result<f64, DomainError> {
        let ticket = ctx.readback_buffer(&self.summary, 0, self.bytes())?;
        cancel.check()?;
        let submission = ctx.submit()?;
        ctx.wait(submission, Some(Duration::from_secs(30)))?;
        self.validate(&ctx.map_readback(&ticket)?, cancel)
    }

    pub(crate) fn validate(&self, bytes: &[u8], cancel: &CancelToken) -> Result<f64, DomainError> {
        if bytes.len() as u64 != self.bytes() {
            return Err(error(
                ErrorCode::IntegrityMismatch,
                "pixel loss summary size differs",
            ));
        }
        let metric_bytes = self.metric_bytes as usize;
        let (rgb, ssim) = bytes.split_at(metric_bytes);
        let (sum, mse, _) = decode_summary(rgb, metric_bytes, false, cancel)?;
        validate_mse(mse, self.count)?;
        let count = f64::from(self.count);
        let mut mean_ssim = 1.0;
        if self.use_ssim {
            let (sum, _, _) = decode_summary(ssim, metric_bytes, false, cancel)?;
            if self.ssim_lambda > 0.0 {
                mean_ssim = sum / count;
            }
        }
        let value = sum / count + f64::from(self.ssim_lambda) * (1.0 - mean_ssim);
        if !value.is_finite() {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "nonfinite device pixel loss",
            ));
        }
        Ok(value)
    }
}

pub(crate) struct DeviceLossImages<'a> {
    render: &'a BufferHandle,
    render_bytes: u64,
    render_offset_words: u32,
    target: BufferHandle,
    pub(crate) count: u32,
}

impl DeviceLossImages<'_> {
    pub(crate) fn pack(
        &self,
        ctx: &mut GpuContext,
        output: &BufferHandle,
        header: &[u8],
        stride_words: u32,
    ) -> Result<(), DomainError> {
        let pipeline = ctx.obtain_compute_pipeline(ComputePipelineDesc {
            source: PACK_SHADER.to_owned(),
            entry_point: "pack".to_owned(),
            spec: SpecConstants::empty(),
            bind_layout_version: 1,
            label: label("pipeline", "loss-images-pack"),
        })?;
        let params = ctx.create_training_buffer(BufferDesc {
            label: label("buffer", "loss-images-params"),
            size: 16,
            usage: BufferUsage::UNIFORM_UPLOAD,
        })?;
        let data = [
            self.count,
            header.len() as u32 / 4,
            stride_words,
            self.render_offset_words,
        ]
        .map(u32::to_le_bytes);
        ctx.upload_buffer(&params, 0, data.as_flattened())?;
        if !header.is_empty() {
            ctx.upload_buffer(output, 0, header)?;
        }
        let count = u64::from(self.count);
        ctx.dispatch_resident_render(
            &pipeline,
            &params,
            (self.render, self.render_bytes),
            (
                output,
                header.len() as u64 + count * u64::from(stride_words) * 4,
            ),
            (&self.target, count * 12),
            self.count,
        )
    }
}

pub(crate) fn supports_device_pixel_loss(
    (width, height): (u32, u32),
    weights: NativeDefaultLossWeights,
) -> bool {
    effective_loss_scales(
        weights.num_loss_scales,
        weights.loss_scale_min_pixels,
        width,
        height,
    ) == 1
        && weights.saturation_threshold <= 0.0
        && !weights.raw_score.densify_mode.is_edge()
        && weights.raw_score.nms_falloff.is_none()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_device_pixel_loss(
    ctx: &mut GpuContext,
    extent: (u32, u32),
    render: LossRender<'_>,
    target: &[[f32; 3]],
    weights: NativeDefaultLossWeights,
    publish_score_map: bool,
    defer_metrics: bool,
    host_budget: u64,
    gpu_budget: u64,
    cancel: &CancelToken,
) -> Result<Option<DevicePixelLoss>, DomainError> {
    cancel.check()?;
    let (width, height) = extent;
    let compact_metrics = matches!(render, LossRender::Appearance { .. }) && !publish_score_map;
    if !supports_device_pixel_loss(extent, weights) {
        return Ok(None);
    }
    let (loss_peak, _) = native_default_loss_gpu_bounds(width, height, weights)?;
    let count = width.checked_mul(height).ok_or_else(|| {
        error(
            ErrorCode::ValueOutOfRange,
            "device loss pixel count overflow",
        )
    })?;
    let device_render = match &render {
        LossRender::Host(_) => None,
        LossRender::Device(image) => {
            Some((image.buffer(), image.extent(), u64::from(count) * 32, 0))
        }
        LossRender::Appearance {
            buffer,
            extent,
            size,
            offset_words,
            ..
        } => {
            if *offset_words == 0 || u64::from(*offset_words) * 4 + u64::from(count) * 12 > *size {
                return Err(error(
                    ErrorCode::IntegrityMismatch,
                    "appearance loss RGB range differs",
                ));
            }
            Some((*buffer, *extent, *size, *offset_words))
        }
    };
    if device_render.is_some_and(|(_, input_extent, _, _)| input_extent != extent)
        || target.len() != count as usize
    {
        return Err(error(
            ErrorCode::IntegrityMismatch,
            "device loss image extent differs",
        ));
    }
    let device_input_bytes = u64::from(count) * 12 * u64::from(device_render.is_some());
    let use_ssim = needs_ssim_pass(weights);
    let score_mode = if !weights.raw_score.enabled {
        0
    } else if weights.raw_score.densify_mode == crate::NativeDensifyLossMapMode::LossFull {
        1
    } else {
        2
    };
    let summary_words = 4 * count.div_ceil(64);
    let metric_bytes = 4 * u64::from(summary_words);
    let single_summary_bytes = metric_bytes
        + u64::from(count)
            * if score_mode == 0 || compact_metrics {
                0
            } else {
                4
            };
    let gradient_bytes = u64::from(count) * 32;
    let accounting = ctx.resource_accounting();
    let limits = ctx
        .report()
        .ok_or_else(|| {
            error(
                ErrorCode::DeviceLost,
                "device pixel adjoint needs a live GPU report",
            )
        })?
        .device_limits;
    let fits = |peak: u64, summary: u64| {
        accounting
            .active_bytes()
            .checked_add(peak + gradient_bytes + 2 * summary + 2 * device_input_bytes + 64)
            .is_some_and(|total| {
                total <= gpu_budget.min(accounting.budget_limit.unwrap_or(u64::MAX))
            })
            && gradient_bytes.max(summary) <= limits.max_storage_buffer_binding_size
            && gradient_bytes.max(summary) <= limits.max_buffer_size
    };
    if !fits(loss_peak, single_summary_bytes) {
        return Ok(None);
    }
    let batch = use_ssim
        && fits(
            loss_peak + NativeRgbLossBounds::for_shape(width, height)?.gpu_peak_bytes,
            single_summary_bytes + metric_bytes,
        );
    let summary_bytes = single_summary_bytes + u64::from(batch) * metric_bytes;
    let read_score = publish_score_map && score_mode != 0;
    let defer_metrics = defer_metrics && !read_score && (batch || !use_ssim);
    if matches!(
        render,
        LossRender::Appearance {
            defer_validation: true,
            ..
        }
    ) && !defer_metrics
    {
        return Ok(None);
    }
    let mapped_metric_bytes = if compact_metrics { 16 } else { metric_bytes };
    let readback_bytes = if read_score {
        summary_bytes
    } else {
        (1 + u64::from(batch)) * mapped_metric_bytes
    };
    let (render, device_images) =
        if let Some((buffer, _, render_bytes, render_offset_words)) = device_render {
            let mut packed = Vec::new();
            packed
                .try_reserve_exact(device_input_bytes as usize)
                .map_err(|_| {
                    error(
                        ErrorCode::AllocationFailed,
                        "device loss target reserve failed",
                    )
                })?;
            for (index, rgb) in target.iter().enumerate() {
                if index.is_multiple_of(1024) {
                    cancel.check()?;
                }
                packed.extend_from_slice(rgb.map(f32::to_le_bytes).as_flattened());
            }
            let target = ctx.create_training_buffer(BufferDesc {
                label: label("buffer", "loss-images-target"),
                size: device_input_bytes,
                usage: BufferUsage::STORAGE_COPY,
            })?;
            ctx.upload_buffer(&target, 0, &packed)?;
            (
                &[][..],
                Some(DeviceLossImages {
                    render: buffer,
                    render_bytes,
                    render_offset_words,
                    target,
                    count,
                }),
            )
        } else if let LossRender::Host(render) = render {
            (render, None)
        } else {
            unreachable!("device render is admitted above")
        };
    let gradients = ctx.create_training_buffer(BufferDesc {
        label: label("buffer", "pixel-adjoint"),
        size: gradient_bytes,
        usage: BufferUsage::STORAGE_COPY,
    })?;
    let summary = ctx.create_training_buffer(BufferDesc {
        label: label("buffer", "pixel-adjoint-summary"),
        size: summary_bytes,
        usage: BufferUsage::STORAGE_COPY,
    })?;
    let uniform = ctx.create_training_buffer(BufferDesc {
        label: label("buffer", "pixel-adjoint-params"),
        size: 16,
        usage: BufferUsage::UNIFORM_UPLOAD,
    })?;
    let flags = u32::from(use_ssim)
        | (u32::from(weights.ssim_lambda > 0.0) << 1)
        | (u32::from(batch) << 2)
        | (u32::from(compact_metrics) << 3);
    let params = [count, summary_words, score_mode, flags].map(u32::to_le_bytes);
    let encode_stage =
        |ctx: &mut GpuContext, entry: &str, output: &BufferHandle, output_bytes: u64| {
            let pipeline = ctx.obtain_compute_pipeline(ComputePipelineDesc {
                source: SHADER.to_owned(),
                entry_point: entry.to_owned(),
                spec: SpecConstants::empty(),
                bind_layout_version: 1,
                label: label(
                    "pipeline",
                    &format!("pixel-adjoint-{}", entry.replace('_', "-")),
                ),
            })?;
            ctx.dispatch_native_pixel_adjoint(
                &pipeline,
                &uniform,
                (output, output_bytes),
                (&summary, summary_bytes),
                (&gradients, gradient_bytes),
                if entry == "compact_metrics" {
                    64
                } else {
                    count
                },
            )
        };
    let read_summary = |ctx: &mut GpuContext, bytes| {
        let timing = ctx.stage_timing_active();
        let copy_started = timing.then(Instant::now);
        let ticket = ctx.readback_buffer(&summary, 0, bytes)?;
        if let Some(start) = copy_started {
            ctx.record_host_stage_timing("pixel_loss_summary_copy_encode", start);
        }
        cancel.check()?;
        let submit_started = timing.then(Instant::now);
        let submission = ctx.submit()?;
        if let Some(start) = submit_started {
            ctx.record_host_stage_timing("pixel_loss_summary_submit", start);
        }
        let wait_started = timing.then(Instant::now);
        ctx.wait(submission, Some(Duration::from_secs(30)))?;
        if let Some(start) = wait_started {
            ctx.record_host_stage_timing("pixel_loss_summary_wait", start);
        }
        let map_started = timing.then(Instant::now);
        let result = ctx.map_readback(&ticket)?;
        if let Some(start) = map_started {
            ctx.record_host_stage_timing("pixel_loss_summary_map", start);
        }
        Ok(Some(result))
    };
    let finish_summary = |ctx: &mut GpuContext, bytes, output: &BufferHandle, output_bytes| {
        if compact_metrics {
            encode_stage(ctx, "compact_metrics", output, output_bytes)?;
        }
        if defer_metrics {
            Ok(None)
        } else {
            read_summary(ctx, bytes)
        }
    };
    let run_ssim = |ctx: &mut GpuContext| {
        crate::gpu_ssim_loss::with_pixel_output(
            ctx,
            NativeSsimInput {
                width,
                height,
                render,
                target,
                mask: None,
                loss_weight: weights.ssim_lambda,
                map_weight: ssim_pass_map_weight(weights),
                saturation_threshold: weights.saturation_threshold,
                blur_tolerance: weights.blur_tolerance,
                map_mode: ssim_pass_map_mode(weights),
            },
            NativeSsimBudget {
                max_host_bytes: host_budget,
                max_gpu_bytes: gpu_budget,
                ..Default::default()
            },
            Some(count as usize),
            device_images.as_ref(),
            batch,
            cancel,
            |ctx, output, bounds| {
                encode_stage(ctx, "ssim", output, bounds.output_bytes)?;
                finish_summary(ctx, readback_bytes, output, bounds.output_bytes)
            },
        )
    };
    let summary_data = crate::gpu_rgb_loss::with_pixel_output(
        ctx,
        NativeRgbLossInput {
            width,
            height,
            render,
            target,
            mask: None,
            weights: weights.rgb,
            saturation_threshold: weights.saturation_threshold,
        },
        NativeRgbLossBudget {
            max_host_bytes: host_budget,
            max_gpu_bytes: gpu_budget,
            ..Default::default()
        },
        "rgb-loss",
        device_images.as_ref(),
        cancel,
        |ctx, output| {
            ctx.upload_buffer(&uniform, 0, params.as_flattened())?;
            encode_stage(ctx, "rgb", &output.buffer, output.bounds.output_bytes)?;
            if batch {
                run_ssim(ctx)
            } else {
                finish_summary(
                    ctx,
                    if use_ssim {
                        mapped_metric_bytes
                    } else {
                        readback_bytes
                    },
                    &output.buffer,
                    output.bounds.output_bytes,
                )
            }
        },
    )?;
    let Some(summary_data) = summary_data else {
        return Ok(Some(DevicePixelLoss {
            host: NativeDefaultLossOutput {
                value: f64::NAN,
                rgb_value: f64::NAN,
                ssim_value: f64::NAN,
                mean_ssim: f64::NAN,
                gradients: Vec::new(),
                loss_map: Vec::new(),
                raw_score_map: None,
                raw_score: weights.raw_score,
                retained_host_bytes: 512,
            },
            gradients,
            deferred: Some(DeferredPixelLoss {
                summary,
                metric_bytes: mapped_metric_bytes,
                count,
                ssim_lambda: weights.ssim_lambda,
                use_ssim,
            }),
        }));
    };
    let (rgb_data, ssim_data) = if batch {
        summary_data.split_at(mapped_metric_bytes as usize)
    } else {
        (summary_data.as_slice(), &[][..])
    };
    let (rgb_sum, mse, mut raw_score_map) = decode_summary(
        rgb_data,
        mapped_metric_bytes as usize,
        !use_ssim && read_score,
        cancel,
    )?;
    validate_mse(mse, count)?;
    let mut mean_ssim = 1.0;
    if use_ssim {
        let sequential_data;
        let ssim_data = if batch {
            ssim_data
        } else {
            drop(summary_data);
            sequential_data = run_ssim(ctx)?.expect("sequential SSIM uses immediate metrics");
            &sequential_data
        };
        let (sum, _, score) =
            decode_summary(ssim_data, mapped_metric_bytes as usize, read_score, cancel)?;
        if weights.ssim_lambda > 0.0 {
            mean_ssim = sum / f64::from(count);
        }
        raw_score_map = score;
    }
    let rgb_value = rgb_sum / f64::from(count);
    let ssim_value = f64::from(weights.ssim_lambda) * (1.0 - mean_ssim);
    let retained_host_bytes = 512
        + raw_score_map
            .as_ref()
            .map_or(0, |map| map.capacity() as u64 * 4);
    Ok(Some(DevicePixelLoss {
        host: NativeDefaultLossOutput {
            value: rgb_value + ssim_value,
            rgb_value,
            ssim_value,
            mean_ssim,
            gradients: Vec::new(),
            loss_map: Vec::new(),
            raw_score_map,
            raw_score: weights.raw_score,
            retained_host_bytes,
        },
        gradients,
        deferred: None,
    }))
}

fn validate_mse(mse: f64, count: u32) -> Result<(), DomainError> {
    if fp32_reduced_rgb_mse(mse, u64::from(count)) <= 0.0 {
        return Err(crate::native_rgb_loss::error(
            "pinned native RGB loss has nonfinite adjoints at zero MSE/all-masked input",
        ));
    }
    Ok(())
}

fn decode_summary(
    data: &[u8],
    metric_bytes: usize,
    read_score: bool,
    cancel: &CancelToken,
) -> Result<(f64, f64, Option<Vec<f32>>), DomainError> {
    let mut value = 0.0;
    let mut mse = 0.0;
    let word = |bytes: &[u8]| f32::from_le_bytes(bytes.try_into().expect("f32 word"));
    for (index, row) in data[..metric_bytes].as_chunks::<16>().0.iter().enumerate() {
        if index.is_multiple_of(256) {
            cancel.check()?;
        }
        let local_value = word(&row[0..4]);
        let local_mse = word(&row[4..8]);
        if !local_value.is_finite() || !local_mse.is_finite() || word(&row[12..16]) != 0.0 {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "nonfinite device pixel loss or gradient",
            ));
        }
        value += f64::from(local_value);
        mse += f64::from(local_mse);
    }
    let score = if read_score {
        let words = data[metric_bytes..].as_chunks::<4>().0;
        let mut score = Vec::new();
        score.try_reserve_exact(words.len()).map_err(|_| {
            error(
                ErrorCode::AllocationFailed,
                "device pixel score reserve failed",
            )
        })?;
        for (index, bytes) in words.iter().enumerate() {
            if index.is_multiple_of(256) {
                cancel.check()?;
            }
            let value = f32::from_le_bytes(*bytes);
            if !value.is_finite() {
                return Err(error(
                    ErrorCode::ValueOutOfRange,
                    "nonfinite device pixel score",
                ));
            }
            score.push(value);
        }
        Some(score)
    } else {
        None
    };
    cancel.check()?;
    Ok((value, mse, score))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{native_default_loss_gpu, resolve_native_default_loss_weights};
    use spirula_core::{CancelReason, TrainConfig};
    use spirula_gpu::CapabilityRequest;

    #[test]
    fn gpu_pixel_adjoint_matches_staged_loss_maps_and_gradients() {
        let mut ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(error) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "required GPU unavailable: {error:?}"
                );
                return;
            }
        };
        let cancel = CancelToken::new();
        let extent = (13, 5);
        let render = (0..65)
            .map(|pixel| [(pixel % 11) as f32 / 11.0, 0.3, 0.75])
            .collect::<Vec<_>>();
        let target = [[0.5, 0.4, 0.6]; 65];
        let run = |ctx: &mut GpuContext, weights, gpu_budget, cancel| {
            try_device_pixel_loss(
                ctx,
                extent,
                LossRender::Host(&render),
                &target,
                weights,
                true,
                false,
                u64::MAX,
                gpu_budget,
                cancel,
            )
        };
        for (perceptual_loss, score, lambda) in [
            ("ssim", "none", 0.0),
            ("ssim", "loss_full", 0.2),
            ("ssim_blur_tolerant", "ssim_cs", 0.2),
            ("ssim_blur_tolerant", "ssim_structure", 0.0),
        ] {
            let weights = resolve_native_default_loss_weights(&TrainConfig {
                perceptual_loss: perceptual_loss.into(),
                densify_loss_map_mode: score.into(),
                ssim_lambda: lambda,
                ..Default::default()
            })
            .unwrap();
            let before = ctx.work_counters();
            let expected = native_default_loss_gpu(
                &mut ctx,
                extent.0,
                extent.1,
                &render,
                &target,
                None,
                weights,
                u64::MAX,
                u64::MAX,
                &cancel,
            )
            .unwrap();
            let staged_work = ctx.work_counters().since(before);
            let before = ctx.work_counters();
            let DevicePixelLoss {
                host: actual,
                gradients,
                ..
            } = run(&mut ctx, weights, u64::MAX, &cancel).unwrap().unwrap();
            let device_work = ctx.work_counters().since(before);
            assert_eq!(device_work.submissions, 1);
            assert_eq!(device_work.waits, 1);
            assert_eq!(device_work.readback_maps, 1);
            assert_eq!(
                staged_work.submissions,
                1 + u64::from(needs_ssim_pass(weights))
            );
            assert!(device_work.readback_bytes < staged_work.readback_bytes);
            assert!((actual.value - expected.value).abs() < 1e-7);
            assert!((actual.rgb_value - expected.rgb_value).abs() < 1e-7);
            assert!((actual.mean_ssim - expected.mean_ssim).abs() < 1e-7);
            assert_eq!(actual.raw_score_map, expected.raw_score_map);
            let ticket = ctx.readback_buffer(&gradients, 0, 65 * 32).unwrap();
            let submission = ctx.submit().unwrap();
            ctx.wait(submission, Some(Duration::from_secs(30))).unwrap();
            let bytes = ctx.map_readback(&ticket).unwrap();
            for (index, (row, expected)) in bytes
                .as_chunks::<32>()
                .0
                .iter()
                .zip(expected.gradients)
                .enumerate()
            {
                for (word, expected) in row.as_chunks::<4>().0.iter().zip(expected.rgb) {
                    assert!((f32::from_le_bytes(*word) - expected as f32).abs() < 2e-8);
                }
                let score = actual
                    .raw_score_map
                    .as_ref()
                    .map_or(0.0, |scores| scores[index]);
                assert_eq!(row[12..20], [0; 8]);
                assert_eq!(row[20..24], score.to_le_bytes());
                assert_eq!(row[24..], [0; 8]);
            }
            drop(gradients);
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
            if weights.raw_score.enabled {
                let before = ctx.work_counters();
                let DevicePixelLoss {
                    host: scores_on_device,
                    gradients: output,
                    ..
                } = try_device_pixel_loss(
                    &mut ctx,
                    extent,
                    LossRender::Host(&render),
                    &target,
                    weights,
                    false,
                    false,
                    u64::MAX,
                    u64::MAX,
                    &cancel,
                )
                .unwrap()
                .unwrap();
                let work = ctx.work_counters().since(before);
                assert_eq!(device_work.readback_bytes - work.readback_bytes, 65 * 4);
                assert_eq!(scores_on_device.value, actual.value);
                assert!(scores_on_device.raw_score_map.is_none());
                let ticket = ctx.readback_buffer(&output, 0, 65 * 32).unwrap();
                let submission = ctx.submit().unwrap();
                ctx.wait(submission, Some(Duration::from_secs(30))).unwrap();
                assert_eq!(ctx.map_readback(&ticket).unwrap(), bytes);
            }
            let before = ctx.work_counters();
            let publication = try_device_pixel_loss(
                &mut ctx,
                extent,
                LossRender::Host(&render),
                &target,
                weights,
                false,
                true,
                u64::MAX,
                u64::MAX,
                &cancel,
            )
            .unwrap()
            .unwrap();
            let summary = publication.deferred.unwrap();
            assert_eq!(ctx.work_counters().since(before).submissions, 0);
            assert_eq!(summary.read(&mut ctx, &cancel).unwrap(), actual.value);
            drop(summary);
            drop(publication.gradients);
            if needs_ssim_pass(weights) {
                let pixels = target.len() as u64;
                let peak = native_default_loss_gpu_bounds(extent.0, extent.1, weights)
                    .unwrap()
                    .0;
                let score_bytes = if weights.raw_score.enabled {
                    pixels * 4
                } else {
                    0
                };
                let sequential_budget =
                    peak + pixels * 32 + 2 * (pixels.div_ceil(64) * 16 + score_bytes) + 64;
                let before = ctx.work_counters();
                let sequential = run(&mut ctx, weights, sequential_budget, &cancel)
                    .unwrap()
                    .unwrap();
                let work = ctx.work_counters().since(before);
                assert_eq!(
                    (work.submissions, work.waits, work.readback_maps),
                    (2, 2, 2)
                );
                assert_eq!(sequential.host.value, actual.value);
                assert_eq!(sequential.host.raw_score_map, actual.raw_score_map);
            }
        }
        let weights = resolve_native_default_loss_weights(&TrainConfig::default()).unwrap();
        assert!(run(&mut ctx, weights, 0, &cancel).unwrap().is_none());
        ctx.inject_next_submit_error();
        assert!(matches!(
            run(&mut ctx, weights, u64::MAX, &cancel),
            Err(error) if error.code() == ErrorCode::SubmitFailed
        ));
        assert_eq!(ctx.pending_resource_counts().commands, 0);
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
        assert!(run(&mut ctx, weights, u64::MAX, &cancel).unwrap().is_some());
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
        let canceled = CancelToken::new();
        canceled.request(CancelReason::User);
        assert!(matches!(
            run(&mut ctx, weights, u64::MAX, &canceled),
            Err(error) if error.code() == ErrorCode::Canceled
        ));
        let zero_mse = try_device_pixel_loss(
            &mut ctx,
            extent,
            LossRender::Host(&target),
            &target,
            weights,
            true,
            false,
            u64::MAX,
            u64::MAX,
            &cancel,
        )
        .err()
        .expect("zero MSE should refuse publication");
        assert!(zero_mse.to_string().contains("zero MSE"));
        let deferred_zero_mse = try_device_pixel_loss(
            &mut ctx,
            extent,
            LossRender::Host(&target),
            &target,
            weights,
            false,
            true,
            u64::MAX,
            u64::MAX,
            &cancel,
        )
        .unwrap()
        .unwrap();
        assert!(
            deferred_zero_mse
                .deferred
                .unwrap()
                .read(&mut ctx, &cancel)
                .unwrap_err()
                .to_string()
                .contains("zero MSE")
        );
        drop(deferred_zero_mse.gradients);
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
    }
}
