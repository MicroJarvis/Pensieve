//! Parallel fp32 pixel objective/VJP; bounded host f64 reduction/normalization.
//! Not the resident S09 device-loss loop.
use crate::native_rgb_loss::{SHADER, allocate, error, finish, validate};
use crate::{NativeRgbLossBudget, NativeRgbLossInput, NativeRgbLossOutput};
use spirula_core::{CancelToken, DomainError, ErrorCode};
use spirula_gpu::{
    BufferDesc, BufferUsage, ComputePipelineDesc, GpuContext, ResourceLabel, SpecConstants,
};
use spirula_render::PixelGradient;
use std::time::Duration;
fn label(kind: &str, name: &str) -> ResourceLabel {
    ResourceLabel::parse(&format!("spirula:train:{kind}:{name}")).expect("label")
}
pub fn native_rgb_loss_gpu(
    ctx: &mut GpuContext,
    input: NativeRgbLossInput<'_>,
    budget: NativeRgbLossBudget,
    cancel: &CancelToken,
) -> Result<NativeRgbLossOutput, DomainError> {
    let bounds = validate(input, budget, cancel)?;
    ctx.poll_host_lost();
    ctx.device_handle()?;
    if !ctx.backend_is_host() {
        return Err(error("native RGB loss requires real GPU"));
    }
    let pending = ctx.pending_resource_counts();
    if pending.commands != 0
        || pending.buffers != 0
        || pending.textures != 0
        || pending.stagings != 0
    {
        return Err(error("native RGB loss requires empty unsubmitted queue"));
    }
    let account = ctx.resource_accounting();
    if account
        .current_bytes
        .checked_add(bounds.gpu_peak_bytes)
        .is_none_or(|b| b > budget.max_gpu_bytes || account.budget_limit.is_some_and(|v| b > v))
    {
        return Err(DomainError::try_new(
            ErrorCode::AllocationFailed,
            "native RGB loss GPU peak exceeds budget",
        )
        .expect("error"));
    }
    let n = input.render.len() as u32;
    let limits = ctx.report().expect("live report").device_limits;
    if bounds.input_bytes.max(bounds.output_bytes) > limits.max_storage_buffer_binding_size
        || bounds.input_bytes.max(bounds.output_bytes) > limits.max_buffer_size
        || n.div_ceil(64) > limits.max_compute_workgroups_per_dimension
    {
        return Err(error("native RGB loss exceeds device launch/buffer limits"));
    }
    let mut packed = Vec::new();
    packed
        .try_reserve_exact(bounds.input_bytes as usize)
        .map_err(|_| error("loss input allocation failed"))?;
    for w in input
        .weights
        .values()
        .into_iter()
        .chain([input.saturation_threshold])
    {
        packed.extend_from_slice(&w.to_le_bytes());
    }
    packed.extend_from_slice(&u32::from(input.mask.is_some()).to_le_bytes());
    packed.resize(64, 0);
    for (i, (a, b)) in input.render.iter().zip(input.target).enumerate() {
        if i % 256 == 0 {
            cancel.check()?;
        }
        for v in a.iter().chain(b) {
            packed.extend_from_slice(&v.to_le_bytes());
        }
        packed.extend_from_slice(&u32::from(input.mask.is_none_or(|m| m[i])).to_le_bytes());
        packed.extend_from_slice(&0_u32.to_le_bytes());
    }
    let result = (|| {
        let pipeline = ctx.obtain_compute_pipeline(ComputePipelineDesc {
            source: SHADER.to_owned(),
            entry_point: "pixels".to_owned(),
            spec: SpecConstants::empty(),
            bind_layout_version: 1,
            label: label("pipeline", "rgb-loss"),
        })?;
        let uniform = ctx.create_buffer(BufferDesc {
            label: label("buffer", "rgb-loss-params"),
            size: 16,
            usage: BufferUsage::UNIFORM_UPLOAD,
        })?;
        let mut params = [0u8; 16];
        params[..4].copy_from_slice(&n.to_le_bytes());
        ctx.upload_buffer(&uniform, 0, &params)?;
        let source = ctx.create_buffer(BufferDesc {
            label: label("buffer", "rgb-loss-input"),
            size: bounds.input_bytes,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        ctx.upload_buffer(&source, 0, &packed)?;
        let output = ctx.create_buffer(BufferDesc {
            label: label("buffer", "rgb-loss-output"),
            size: bounds.output_bytes,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        cancel.check()?;
        ctx.dispatch_native_rgb_loss(
            &pipeline,
            &uniform,
            &source,
            &output,
            bounds.input_bytes,
            bounds.output_bytes,
            n,
        )?;
        let ticket = ctx.readback_buffer(&output, 0, bounds.output_bytes)?;
        cancel.check()?;
        let submission = ctx.submit()?;
        ctx.wait(submission, Some(Duration::from_secs(30)))?;
        let bytes = ctx.map_readback(&ticket)?;
        decode(&bytes, n as usize, bounds, cancel, false)
    })();
    if result.is_err() {
        ctx.abandon_unsubmitted_pending();
    }
    result
}

/// GPU RGB for one multiscale pyramid level; defers finite publication.
pub fn native_rgb_loss_gpu_multiscale_level(
    ctx: &mut GpuContext,
    input: NativeRgbLossInput<'_>,
    budget: NativeRgbLossBudget,
    cancel: &CancelToken,
) -> Result<NativeRgbLossOutput, DomainError> {
    let bounds = validate(input, budget, cancel)?;
    ctx.poll_host_lost();
    ctx.device_handle()?;
    if !ctx.backend_is_host() {
        return Err(error("native RGB loss requires real GPU"));
    }
    let pending = ctx.pending_resource_counts();
    if pending.commands != 0
        || pending.buffers != 0
        || pending.textures != 0
        || pending.stagings != 0
    {
        return Err(error("native RGB loss requires empty unsubmitted queue"));
    }
    let account = ctx.resource_accounting();
    if account
        .current_bytes
        .checked_add(bounds.gpu_peak_bytes)
        .is_none_or(|b| b > budget.max_gpu_bytes || account.budget_limit.is_some_and(|v| b > v))
    {
        return Err(DomainError::try_new(
            ErrorCode::AllocationFailed,
            "native RGB loss GPU peak exceeds budget",
        )
        .expect("error"));
    }
    let n = input.render.len() as u32;
    let limits = ctx.report().expect("live report").device_limits;
    if bounds.input_bytes.max(bounds.output_bytes) > limits.max_storage_buffer_binding_size
        || bounds.input_bytes.max(bounds.output_bytes) > limits.max_buffer_size
        || n.div_ceil(64) > limits.max_compute_workgroups_per_dimension
    {
        return Err(error("native RGB loss exceeds device launch/buffer limits"));
    }
    let mut packed = Vec::new();
    packed
        .try_reserve_exact(bounds.input_bytes as usize)
        .map_err(|_| error("loss input allocation failed"))?;
    for w in input
        .weights
        .values()
        .into_iter()
        .chain([input.saturation_threshold])
    {
        packed.extend_from_slice(&w.to_le_bytes());
    }
    packed.extend_from_slice(&u32::from(input.mask.is_some()).to_le_bytes());
    packed.resize(64, 0);
    for (i, (a, b)) in input.render.iter().zip(input.target).enumerate() {
        if i % 256 == 0 {
            cancel.check()?;
        }
        for v in a.iter().chain(b) {
            packed.extend_from_slice(&v.to_le_bytes());
        }
        packed.extend_from_slice(&u32::from(input.mask.is_none_or(|m| m[i])).to_le_bytes());
        packed.extend_from_slice(&0_u32.to_le_bytes());
    }
    let result = (|| {
        let pipeline = ctx.obtain_compute_pipeline(ComputePipelineDesc {
            source: SHADER.to_owned(),
            entry_point: "pixels".to_owned(),
            spec: SpecConstants::empty(),
            bind_layout_version: 1,
            label: label("pipeline", "rgb-loss-ms"),
        })?;
        let uniform = ctx.create_buffer(BufferDesc {
            label: label("buffer", "rgb-loss-params"),
            size: 16,
            usage: BufferUsage::UNIFORM_UPLOAD,
        })?;
        let mut params = [0u8; 16];
        params[..4].copy_from_slice(&n.to_le_bytes());
        ctx.upload_buffer(&uniform, 0, &params)?;
        let source = ctx.create_buffer(BufferDesc {
            label: label("buffer", "rgb-loss-input"),
            size: bounds.input_bytes,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        ctx.upload_buffer(&source, 0, &packed)?;
        let output = ctx.create_buffer(BufferDesc {
            label: label("buffer", "rgb-loss-output"),
            size: bounds.output_bytes,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        cancel.check()?;
        ctx.dispatch_native_rgb_loss(
            &pipeline,
            &uniform,
            &source,
            &output,
            bounds.input_bytes,
            bounds.output_bytes,
            n,
        )?;
        let ticket = ctx.readback_buffer(&output, 0, bounds.output_bytes)?;
        cancel.check()?;
        let submission = ctx.submit()?;
        ctx.wait(submission, Some(Duration::from_secs(30)))?;
        let bytes = ctx.map_readback(&ticket)?;
        decode(&bytes, n as usize, bounds, cancel, true)
    })();
    if result.is_err() {
        ctx.abandon_unsubmitted_pending();
    }
    result
}

fn decode(
    bytes: &[u8],
    n: usize,
    bounds: crate::NativeRgbLossBounds,
    cancel: &CancelToken,
    multiscale_level: bool,
) -> Result<NativeRgbLossOutput, DomainError> {
    cancel.check()?;
    if bytes.len() != n * 24 {
        return Err(error("RGB loss readback length mismatch"));
    }
    let (mut grads, mut map) = allocate(n)?;
    let mut loss = 0.;
    let mut mse = 0.;
    let mut count = 0;
    for (i, row) in bytes.as_chunks::<24>().0.iter().enumerate() {
        if i % 256 == 0 {
            cancel.check()?;
        }
        let words: [u32; 6] = std::array::from_fn(|j| {
            u32::from_le_bytes(row[j * 4..j * 4 + 4].try_into().expect("word"))
        });
        let f = |j: usize| f64::from(f32::from_bits(words[j]));
        if words[2] > 1
            || !f(0).is_finite()
            || f(0) < 0.
            || !(0.0..=1.0).contains(&f(1))
            || (words[2] == 0 && words.iter().any(|v| *v != 0))
        {
            return Err(error("invalid RGB loss shader output"));
        }
        let mut g = PixelGradient::ZERO;
        g.rgb = [f(3), f(4), f(5)];
        loss += f(0);
        // Re-apply device FTZ on the shader mse word so host decode cannot
        // revive denormals when classifying zero-MSE (separate from f64 grads).
        let mut mse_f = f32::from_bits(words[1]);
        if mse_f.is_subnormal() {
            mse_f = 0.0;
        }
        mse += f64::from(mse_f);
        count += u64::from(words[2]);
        map.push(f(0) as f32);
        grads.push(g);
    }
    if multiscale_level {
        crate::native_rgb_loss::finish_multiscale_level(
            grads, map, loss, mse, count, bounds, cancel,
        )
    } else {
        finish(grads, map, loss, mse, count, bounds, cancel)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn decoded_pixel_mask_finite_and_cancel_contract() {
        let b = crate::NativeRgbLossBounds::for_shape(1, 1).unwrap();
        let token = CancelToken::new();
        assert!(decode(&[0; 23], 1, b, &token, false).is_err());
        for (word, value) in [
            (2, 2u32),
            (0, f32::NAN.to_bits()),
            (1, 1.1f32.to_bits()),
            (3, 1f32.to_bits()),
        ] {
            let mut bytes = [0u8; 24];
            bytes[4 * word..4 * word + 4].copy_from_slice(&value.to_le_bytes());
            assert!(decode(&bytes, 1, b, &token, false).is_err());
        }
        token.request(spirula_core::CancelReason::User);
        assert!(decode(&[0; 24], 1, b, &token, false).is_err());
    }
}
