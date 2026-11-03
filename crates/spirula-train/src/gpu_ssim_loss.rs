//! Parallel fp32 plain / blur-tolerant SSIM. Not resident S09 loss.
use crate::native_ssim::{
    BT_SHADER, GPU_BT_SCRATCH_F32_PER_PIXEL, SHADER, allocate, error, finish, validate,
};
use crate::native_ssim_bt::blur_taps;
use crate::{NativeSsimBudget, NativeSsimInput, NativeSsimOutput};
use spirula_core::{CancelToken, DomainError, ErrorCode};
use spirula_gpu::{
    BufferDesc, BufferHandle, BufferUsage, ComputePipelineDesc, ComputePipelineHandle, GpuContext,
    ResourceLabel, SpecConstants,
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
    if input.blur_tolerance > 0.0 {
        return native_ssim_bt_gpu(ctx, input, budget, cancel);
    }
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
        params[12..16].copy_from_slice(&(input.map_mode as u32).to_le_bytes());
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

fn pipe(ctx: &mut GpuContext, entry: &str) -> Result<ComputePipelineHandle, DomainError> {
    let kebab = entry.replace('_', "-");
    ctx.obtain_compute_pipeline(ComputePipelineDesc {
        source: BT_SHADER.to_owned(),
        entry_point: entry.to_owned(),
        spec: SpecConstants::empty(),
        bind_layout_version: 1,
        label: label("pipeline", &format!("ssim-bt-{kebab}")),
    })
}

#[allow(clippy::too_many_arguments)]
fn dispatch_bt(
    ctx: &mut GpuContext,
    entry: &ComputePipelineHandle,
    uniform: &BufferHandle,
    src: &BufferHandle,
    dst: &BufferHandle,
    src_bytes: u64,
    dst_bytes: u64,
    n: u32,
) -> Result<(), DomainError> {
    ctx.dispatch_native_ssim_bt(entry, uniform, src, dst, src_bytes, dst_bytes, n)
}

fn native_ssim_bt_gpu(
    ctx: &mut GpuContext,
    input: NativeSsimInput<'_>,
    budget: NativeSsimBudget,
    cancel: &CancelToken,
) -> Result<NativeSsimOutput, DomainError> {
    let bounds = validate(input, budget, cancel)?;
    let (radius, taps) = blur_taps(input.blur_tolerance)?;
    if radius == 0 {
        // Never silently execute plain SSIM or host-side blur for a BT request.
        return Err(error(
            "blur-tolerant GPU SSIM requires positive blur radius; refuse plain/CPU fallback",
        ));
    }
    ctx.poll_host_lost();
    ctx.device_handle()?;
    if !ctx.backend_is_host() {
        return Err(error("native SSIM BT requires real GPU"));
    }
    let pending = ctx.pending_resource_counts();
    if pending.commands != 0
        || pending.buffers != 0
        || pending.textures != 0
        || pending.stagings != 0
    {
        return Err(error("native SSIM BT requires empty unsubmitted queue"));
    }
    let account = ctx.resource_accounting();
    if account
        .current_bytes
        .checked_add(bounds.gpu_peak_bytes)
        .is_none_or(|b| b > budget.max_gpu_bytes || account.budget_limit.is_some_and(|v| b > v))
    {
        return Err(DomainError::try_new(
            ErrorCode::AllocationFailed,
            "native SSIM BT GPU peak exceeds budget",
        )
        .expect("error"));
    }
    let n = input.render.len() as u32;
    let n_u = n as usize;
    let workspace_bytes = bounds.input_bytes;
    let hor_bytes = 16u64 * u64::from(n);
    let scratch_bytes = GPU_BT_SCRATCH_F32_PER_PIXEL
        .checked_mul(u64::from(n))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| error("ssim bt scratch overflow"))?;
    let gblur_bytes = hor_bytes;
    let limits = ctx.report().expect("live report").device_limits;
    let max_buf = workspace_bytes
        .max(bounds.output_bytes)
        .max(scratch_bytes)
        .max(hor_bytes);
    if max_buf > limits.max_storage_buffer_binding_size
        || max_buf > limits.max_buffer_size
        || n.div_ceil(64) > limits.max_compute_workgroups_per_dimension
    {
        return Err(error("native SSIM BT exceeds device launch/buffer limits"));
    }

    let mut workspace = Vec::new();
    workspace
        .try_reserve_exact(workspace_bytes as usize)
        .map_err(|_| error("ssim bt workspace allocation failed"))?;
    for (i, (a, b)) in input.render.iter().zip(input.target).enumerate() {
        if i % 256 == 0 {
            cancel.check()?;
        }
        for v in a.iter().chain(b) {
            workspace.extend_from_slice(&v.to_le_bytes());
        }
        workspace.extend_from_slice(&u32::from(input.mask.is_none_or(|m| m[i])).to_le_bytes());
        workspace.extend_from_slice(&0_u32.to_le_bytes());
        // blur rgb + norm slots
        workspace.extend_from_slice(&0u32.to_le_bytes().repeat(4));
    }
    if workspace.len() as u64 != workspace_bytes {
        return Err(error("ssim bt workspace packing mismatch"));
    }

    let mut params = [0u8; 64];
    params[0..4].copy_from_slice(&n.to_le_bytes());
    params[4..8].copy_from_slice(&input.width.to_le_bytes());
    params[8..12].copy_from_slice(&input.height.to_le_bytes());
    params[12..16].copy_from_slice(&(radius as u32).to_le_bytes());
    for (i, t) in taps.iter().enumerate() {
        params[16 + i * 4..20 + i * 4].copy_from_slice(&t.to_le_bytes());
    }
    // tap0..tap6 at 16..44; map_mode at 44..48 (was pad)
    params[44..48].copy_from_slice(&(input.map_mode as u32).to_le_bytes());
    params[48..52].copy_from_slice(&input.loss_weight.to_le_bytes());
    params[52..56].copy_from_slice(&input.map_weight.to_le_bytes());
    params[56..60].copy_from_slice(&input.saturation_threshold.to_le_bytes());
    params[60..64].copy_from_slice(&u32::from(input.mask.is_some()).to_le_bytes());

    let result = (|| {
        let blur_h = pipe(ctx, "blur_h")?;
        let blur_v = pipe(ctx, "blur_v")?;
        let embed = pipe(ctx, "embed")?;
        let moments = pipe(ctx, "moments")?;
        let gather = pipe(ctx, "gather")?;
        let gather_blur = pipe(ctx, "gather_blur")?;
        let blur_adj_h = pipe(ctx, "blur_adj_h")?;
        let blur_adj_v = pipe(ctx, "blur_adj_v")?;

        let uniform = ctx.create_buffer(BufferDesc {
            label: label("buffer", "ssim-bt-params"),
            size: 64,
            usage: BufferUsage::UNIFORM_UPLOAD,
        })?;
        ctx.upload_buffer(&uniform, 0, &params)?;

        let ws = ctx.create_buffer(BufferDesc {
            label: label("buffer", "ssim-bt-workspace"),
            size: workspace_bytes,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        ctx.upload_buffer(&ws, 0, &workspace)?;
        let hor = ctx.create_buffer(BufferDesc {
            label: label("buffer", "ssim-bt-hor"),
            size: hor_bytes,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        let blur = ctx.create_buffer(BufferDesc {
            label: label("buffer", "ssim-bt-blur"),
            size: hor_bytes,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        let scratch = ctx.create_buffer(BufferDesc {
            label: label("buffer", "ssim-bt-scratch"),
            size: scratch_bytes,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        let output = ctx.create_buffer(BufferDesc {
            label: label("buffer", "ssim-bt-output"),
            size: bounds.output_bytes,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        let gblur = ctx.create_buffer(BufferDesc {
            label: label("buffer", "ssim-bt-gblur"),
            size: gblur_bytes,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        let hor_adj = ctx.create_buffer(BufferDesc {
            label: label("buffer", "ssim-bt-hor-adj"),
            size: hor_bytes,
            usage: BufferUsage::STORAGE_COPY,
        })?;

        cancel.check()?;
        dispatch_bt(
            ctx,
            &blur_h,
            &uniform,
            &ws,
            &hor,
            workspace_bytes,
            hor_bytes,
            n,
        )?;
        cancel.check()?;
        dispatch_bt(ctx, &blur_v, &uniform, &hor, &blur, hor_bytes, hor_bytes, n)?;
        cancel.check()?;
        dispatch_bt(
            ctx,
            &embed,
            &uniform,
            &blur,
            &ws,
            hor_bytes,
            workspace_bytes,
            n,
        )?;
        cancel.check()?;
        dispatch_bt(
            ctx,
            &moments,
            &uniform,
            &ws,
            &scratch,
            workspace_bytes,
            scratch_bytes,
            n,
        )?;
        cancel.check()?;
        dispatch_bt(
            ctx,
            &gather,
            &uniform,
            &scratch,
            &output,
            scratch_bytes,
            bounds.output_bytes,
            n,
        )?;
        cancel.check()?;
        dispatch_bt(
            ctx,
            &gather_blur,
            &uniform,
            &scratch,
            &gblur,
            scratch_bytes,
            gblur_bytes,
            n,
        )?;
        cancel.check()?;
        dispatch_bt(
            ctx,
            &blur_adj_h,
            &uniform,
            &gblur,
            &hor_adj,
            gblur_bytes,
            hor_bytes,
            n,
        )?;
        cancel.check()?;
        dispatch_bt(
            ctx,
            &blur_adj_v,
            &uniform,
            &hor_adj,
            &output,
            hor_bytes,
            bounds.output_bytes,
            n,
        )?;

        let ticket = ctx.readback_buffer(&output, 0, bounds.output_bytes)?;
        cancel.check()?;
        let submission = ctx.submit()?;
        ctx.wait(submission, Some(Duration::from_secs(30)))?;
        let bytes = ctx.map_readback(&ticket)?;
        let _ = n_u;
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
    if bytes.len() != n * 28 {
        return Err(error("SSIM readback length mismatch"));
    }
    let (mut grads, mut map, mut full) = allocate(n)?;
    let mut ssim_sum = 0.0f64;
    let mut active = 0u64;
    for (i, row) in bytes.as_chunks::<28>().0.iter().enumerate() {
        if i % 256 == 0 {
            cancel.check()?;
        }
        let words: [u32; 7] = std::array::from_fn(|j| {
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
        full.push(f(6));
        grads.push(g);
    }
    let mean = ssim_sum / n as f64;
    finish(grads, map, full, mean, active, loss_weight, bounds, cancel)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn decoded_ssim_cancel_and_schema_contract() {
        let b = crate::NativeSsimBounds::for_shape(1, 1).unwrap();
        let token = CancelToken::new();
        assert!(decode(&[0; 27], 1, 1., b, &token).is_err());
        let mut bytes = [0u8; 24];
        bytes[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert!(decode(&bytes, 1, 1., b, &token).is_err());
        token.request(spirula_core::CancelReason::User);
        assert!(decode(&[0; 24], 1, 1., b, &token).is_err());
    }
}
