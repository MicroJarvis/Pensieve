//! Parallel fp32 plain SSIM with moments→gather passes. Not resident S09 loss.
use crate::native_ssim::{SHADER, allocate, error, finish, validate};
use crate::{NativeSsimBudget, NativeSsimInput, NativeSsimOutput};
use spirula_core::{CancelToken, DomainError, ErrorCode};
use spirula_gpu::{
    BufferDesc, BufferUsage, ComputePipelineDesc, GpuContext, ResourceLabel, SpecConstants,
};
use spirula_render::PixelGradient;
use std::time::Duration;
fn label(kind: &str, name: &str) -> ResourceLabel {
    ResourceLabel::parse(&format!("spirula:train:{kind}:{name}")).expect("label")
}
pub fn native_ssim_gpu(
    ctx: &mut GpuContext,
    input: NativeSsimInput<'_>,
    budget: NativeSsimBudget,
    cancel: &CancelToken,
) -> Result<NativeSsimOutput, DomainError> {
    let bounds = validate(input, budget, cancel)?;
    ctx.poll_host_lost();
    ctx.device_handle()?;
    if !ctx.backend_is_host() {
        return Err(error("native SSIM requires real GPU"));
    }
    let pending = ctx.pending_resource_counts();
    if pending.commands != 0
        || pending.buffers != 0
        || pending.textures != 0
        || pending.stagings != 0
    {
        return Err(error("native SSIM requires empty unsubmitted queue"));
    }
    let account = ctx.resource_accounting();
    if account
        .current_bytes
        .checked_add(bounds.gpu_peak_bytes)
        .is_none_or(|b| b > budget.max_gpu_bytes || account.budget_limit.is_some_and(|v| b > v))
    {
        return Err(DomainError::try_new(
            ErrorCode::AllocationFailed,
            "native SSIM GPU peak exceeds budget",
        )
        .expect("error"));
    }
    let n = input.render.len() as u32;
    let limits = ctx.report().expect("live report").device_limits;
    let max_buf = bounds
        .input_bytes
        .max(bounds.output_bytes)
        .max(bounds.gpu_scratch_bytes);
    if max_buf > limits.max_storage_buffer_binding_size
        || max_buf > limits.max_buffer_size
        || n.div_ceil(64) > limits.max_compute_workgroups_per_dimension
    {
        return Err(error("native SSIM exceeds device launch/buffer limits"));
    }
    let mut packed = Vec::new();
    packed
        .try_reserve_exact(bounds.input_bytes as usize)
        .map_err(|_| error("ssim input allocation failed"))?;
    for w in [
        input.loss_weight,
        input.map_weight,
        0.,
        0.,
        0.,
        0.,
        input.saturation_threshold,
    ] {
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
        let moments = ctx.obtain_compute_pipeline(ComputePipelineDesc {
            source: SHADER.to_owned(),
            entry_point: "moments".to_owned(),
            spec: SpecConstants::empty(),
            bind_layout_version: 1,
            label: label("pipeline", "ssim-moments"),
        })?;
        let gather = ctx.obtain_compute_pipeline(ComputePipelineDesc {
            source: SHADER.to_owned(),
            entry_point: "gather".to_owned(),
            spec: SpecConstants::empty(),
            bind_layout_version: 1,
            label: label("pipeline", "ssim-gather"),
        })?;
        let uniform = ctx.create_buffer(BufferDesc {
            label: label("buffer", "ssim-params"),
            size: 16,
            usage: BufferUsage::UNIFORM_UPLOAD,
        })?;
        let mut params = [0u8; 16];
        params[..4].copy_from_slice(&n.to_le_bytes());
        params[4..8].copy_from_slice(&input.width.to_le_bytes());
        params[8..12].copy_from_slice(&input.height.to_le_bytes());
        ctx.upload_buffer(&uniform, 0, &params)?;
        let source = ctx.create_buffer(BufferDesc {
            label: label("buffer", "ssim-input"),
            size: bounds.input_bytes,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        ctx.upload_buffer(&source, 0, &packed)?;
        let scratch = ctx.create_buffer(BufferDesc {
            label: label("buffer", "ssim-scratch"),
            size: bounds.gpu_scratch_bytes,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        let output = ctx.create_buffer(BufferDesc {
            label: label("buffer", "ssim-output"),
            size: bounds.output_bytes,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        cancel.check()?;
        ctx.dispatch_native_ssim(
            &moments,
            &uniform,
            &source,
            &scratch,
            bounds.input_bytes,
            bounds.gpu_scratch_bytes,
            n,
        )?;
        cancel.check()?;
        ctx.dispatch_native_ssim(
            &gather,
            &uniform,
            &scratch,
            &output,
            bounds.gpu_scratch_bytes,
            bounds.output_bytes,
            n,
        )?;
        let ticket = ctx.readback_buffer(&output, 0, bounds.output_bytes)?;
        cancel.check()?;
        let submission = ctx.submit()?;
        ctx.wait(submission, Some(Duration::from_secs(30)))?;
        let bytes = ctx.map_readback(&ticket)?;
        decode(&bytes, n as usize, input.loss_weight, bounds, cancel)
    })();
    if result.is_err() {
        ctx.abandon_unsubmitted_pending();
    }
    result
}
fn decode(
    bytes: &[u8],
    n: usize,
    loss_weight: f32,
    bounds: crate::NativeSsimBounds,
    cancel: &CancelToken,
) -> Result<NativeSsimOutput, DomainError> {
    cancel.check()?;
    if bytes.len() != n * 24 {
        return Err(error("SSIM readback length mismatch"));
    }
    let (mut grads, mut map) = allocate(n)?;
    let mut ssim_sum = 0.0f64;
    let mut active = 0u64;
    for (i, row) in bytes.as_chunks::<24>().0.iter().enumerate() {
        if i % 256 == 0 {
            cancel.check()?;
        }
        let words: [u32; 6] = std::array::from_fn(|j| {
            u32::from_le_bytes(row[j * 4..j * 4 + 4].try_into().expect("word"))
        });
        let f = |j: usize| f32::from_bits(words[j]);
        if words[2] > 1 {
            return Err(error("invalid SSIM shader output"));
        }
        let mut g = PixelGradient::ZERO;
        g.rgb = [f64::from(f(3)), f64::from(f(4)), f64::from(f(5))];
        ssim_sum += f64::from(f(0));
        active += u64::from(words[2]);
        map.push(f(1));
        grads.push(g);
    }
    let mean = ssim_sum / n as f64;
    finish(grads, map, mean, active, loss_weight, bounds, cancel)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn decoded_ssim_cancel_and_schema_contract() {
        let b = crate::NativeSsimBounds::for_shape(1, 1).unwrap();
        let token = CancelToken::new();
        assert!(decode(&[0; 23], 1, 1., b, &token).is_err());
        let mut bytes = [0u8; 24];
        bytes[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert!(decode(&bytes, 1, 1., b, &token).is_err());
        token.request(spirula_core::CancelReason::User);
        assert!(decode(&[0; 24], 1, 1., b, &token).is_err());
    }
}
