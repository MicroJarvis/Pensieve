//! Parallel fp32 plain / blur-tolerant SSIM. Not resident S09 loss.
use crate::native_ssim::{
    BT_SHADER, GPU_BT_SCRATCH_F32_PER_PIXEL, HALO, SHADER, allocate, error, finish, validate,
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

use crate::gpu_pixel_adjoint::DeviceLossImages;

fn validate_ssim_gpu(
    input: NativeSsimInput<'_>,
    budget: NativeSsimBudget,
    into_grads_len: Option<usize>,
    images: Option<&DeviceLossImages<'_>>,
    cancel: &CancelToken,
) -> Result<crate::NativeSsimBounds, DomainError> {
    let n = (input.width as usize)
        .checked_mul(input.height as usize)
        .ok_or_else(|| error("ssim pixel count overflow"))?;
    let validate_input = |budget| {
        if let Some(images) = images {
            let count = images.count as usize;
            crate::native_ssim::validate_shape(input, budget, (count, count), cancel)
        } else {
            validate(input, budget, cancel)
        }
    };
    if let Some(len) = into_grads_len {
        if len != n {
            return Err(error("SSIM into-grads length mismatch"));
        }
        let mut shape_budget = budget;
        shape_budget.max_host_bytes = u64::MAX;
        let bounds = validate_input(shape_budget)?;
        let need = bounds.host_peak_bytes_with_external_gradients(n as u64)?;
        if need > budget.max_host_bytes || (n as u64) > budget.max_pixels {
            return Err(error("native SSIM exceeds pixel/host budget"));
        }
        Ok(bounds)
    } else {
        validate_input(budget)
    }
}

pub fn native_ssim_gpu(
    ctx: &mut GpuContext,
    input: NativeSsimInput<'_>,
    budget: NativeSsimBudget,
    cancel: &CancelToken,
) -> Result<NativeSsimOutput, DomainError> {
    native_ssim_gpu_dispatch(ctx, input, budget, None, cancel)
}

/// GPU SSIM that accumulates RGB cotangents into `grads` (no second PixelGradient map).
pub fn native_ssim_gpu_accumulate_into(
    ctx: &mut GpuContext,
    input: NativeSsimInput<'_>,
    budget: NativeSsimBudget,
    grads: &mut [PixelGradient],
    cancel: &CancelToken,
) -> Result<NativeSsimOutput, DomainError> {
    native_ssim_gpu_dispatch(ctx, input, budget, Some(grads), cancel)
}

fn native_ssim_gpu_dispatch(
    ctx: &mut GpuContext,
    input: NativeSsimInput<'_>,
    budget: NativeSsimBudget,
    into_grads: Option<&mut [PixelGradient]>,
    cancel: &CancelToken,
) -> Result<NativeSsimOutput, DomainError> {
    with_pixel_output(
        ctx,
        input,
        budget,
        into_grads.as_ref().map(|gradients| gradients.len()),
        None,
        false,
        cancel,
        |ctx, output, bounds| {
            let ticket = ctx.readback_buffer(output, 0, bounds.output_bytes)?;
            cancel.check()?;
            let submission = ctx.submit()?;
            ctx.wait(submission, Some(Duration::from_secs(30)))?;
            let bytes = ctx.map_readback(&ticket)?;
            decode_into(
                &bytes,
                input.render.len(),
                input.loss_weight,
                bounds,
                into_grads,
                cancel,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn with_pixel_output<Output>(
    ctx: &mut GpuContext,
    input: NativeSsimInput<'_>,
    budget: NativeSsimBudget,
    into_grads_len: Option<usize>,
    images: Option<&DeviceLossImages<'_>>,
    append_to_pending: bool,
    cancel: &CancelToken,
    consume: impl FnOnce(
        &mut GpuContext,
        &BufferHandle,
        crate::NativeSsimBounds,
    ) -> Result<Output, DomainError>,
) -> Result<Output, DomainError> {
    if input.blur_tolerance > 0.0 {
        return native_ssim_bt_gpu(
            ctx,
            input,
            budget,
            into_grads_len,
            images,
            append_to_pending,
            cancel,
            consume,
        );
    }
    let bounds = validate_ssim_gpu(input, budget, into_grads_len, images, cancel)?;
    ctx.poll_host_lost();
    ctx.device_handle()?;
    if !ctx.backend_is_host() {
        return Err(error("native SSIM requires real GPU"));
    }
    let pending = ctx.pending_resource_counts();
    if !append_to_pending
        && (pending.commands != 0
            || pending.buffers != 0
            || pending.textures != 0
            || pending.stagings != 0)
    {
        return Err(error("native SSIM requires empty unsubmitted queue"));
    }
    let account = ctx.resource_accounting();
    if account
        .active_bytes()
        .checked_add(bounds.gpu_peak_bytes)
        .is_none_or(|b| b > budget.max_gpu_bytes || account.budget_limit.is_some_and(|v| b > v))
    {
        return Err(DomainError::try_new(
            ErrorCode::AllocationFailed,
            "native SSIM GPU peak exceeds budget",
        )
        .expect("error"));
    }
    let n = images.map_or(input.render.len() as u32, |images| images.count);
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
        .try_reserve_exact(if images.is_some() {
            64
        } else {
            bounds.input_bytes as usize
        })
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
        let uniform = ctx.create_training_buffer(BufferDesc {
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
        let source = ctx.create_training_buffer(BufferDesc {
            label: label("buffer", "ssim-input"),
            size: bounds.input_bytes,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        if let Some(images) = images {
            images.pack(ctx, &source, &packed, 8)?;
        } else {
            ctx.upload_buffer(&source, 0, &packed)?;
        }
        let scratch = ctx.create_training_buffer(BufferDesc {
            label: label("buffer", "ssim-scratch"),
            size: bounds.gpu_scratch_bytes,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        let output = ctx.create_training_buffer(BufferDesc {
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
        consume(ctx, &output, bounds)
    })();
    if result.is_err() {
        ctx.abandon_unsubmitted_pending();
    }
    result
}

const BT_TILE_SIDE: u32 = 8;
const BT_TILE_LANES: u32 = BT_TILE_SIDE * BT_TILE_SIDE;
const BT_TILE_STRIDE: u32 = BT_TILE_SIDE + 2 * HALO as u32;
const BT_TILE_VECTORS: u32 = BT_TILE_STRIDE * (BT_TILE_STRIDE + 2 * BT_TILE_SIDE);
const BT_TILE_BYTES: u32 = BT_TILE_VECTORS * 16;
const BT_SHARED_TILE_DECL: &str = "var<workgroup> window_tile:array<vec4<f32>,BT_TILE_VECTORS>;";
const BT_UNUSED_TILE_DECL: &str = "var<private> window_tile:array<vec4<f32>,1>;";

fn bt_tile_invocations(
    width: u32,
    height: u32,
    max_shared_bytes: u32,
    max_groups: u32,
) -> Option<u32> {
    if width.min(height) < BT_TILE_SIDE || max_shared_bytes < BT_TILE_BYTES {
        return None;
    }
    let groups = width
        .div_ceil(BT_TILE_SIDE)
        .checked_mul(height.div_ceil(BT_TILE_SIDE))?;
    if groups > max_groups {
        return None;
    }
    groups.checked_mul(BT_TILE_LANES)
}

fn pipe(
    ctx: &mut GpuContext,
    entry: &str,
    tiled: bool,
) -> Result<ComputePipelineHandle, DomainError> {
    let kebab = entry.replace('_', "-");
    ctx.obtain_compute_pipeline(ComputePipelineDesc {
        source: if tiled {
            BT_SHADER.to_owned()
        } else {
            BT_SHADER.replacen(BT_SHARED_TILE_DECL, BT_UNUSED_TILE_DECL, 1)
        },
        entry_point: entry.to_owned(),
        spec: if tiled {
            SpecConstants::single("BT_TILE_VECTORS", BT_TILE_VECTORS)
        } else {
            SpecConstants::empty()
        },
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

#[allow(clippy::too_many_arguments)]
fn native_ssim_bt_gpu<Output>(
    ctx: &mut GpuContext,
    input: NativeSsimInput<'_>,
    budget: NativeSsimBudget,
    into_grads_len: Option<usize>,
    images: Option<&DeviceLossImages<'_>>,
    append_to_pending: bool,
    cancel: &CancelToken,
    consume: impl FnOnce(
        &mut GpuContext,
        &BufferHandle,
        crate::NativeSsimBounds,
    ) -> Result<Output, DomainError>,
) -> Result<Output, DomainError> {
    let bounds = validate_ssim_gpu(input, budget, into_grads_len, images, cancel)?;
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
    if !append_to_pending
        && (pending.commands != 0
            || pending.buffers != 0
            || pending.textures != 0
            || pending.stagings != 0)
    {
        return Err(error("native SSIM BT requires empty unsubmitted queue"));
    }
    let account = ctx.resource_accounting();
    if account
        .active_bytes()
        .checked_add(bounds.gpu_peak_bytes)
        .is_none_or(|b| b > budget.max_gpu_bytes || account.budget_limit.is_some_and(|v| b > v))
    {
        return Err(DomainError::try_new(
            ErrorCode::AllocationFailed,
            "native SSIM BT GPU peak exceeds budget",
        )
        .expect("error"));
    }
    let n = images.map_or(input.render.len() as u32, |images| images.count);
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
    let tiled_invocations = bt_tile_invocations(
        input.width,
        input.height,
        limits.max_compute_workgroup_storage_size,
        limits.max_compute_workgroups_per_dimension,
    );
    let window_invocations = tiled_invocations.unwrap_or(n);
    let tiled = tiled_invocations.is_some();

    let mut workspace = Vec::new();
    workspace
        .try_reserve_exact(if images.is_some() {
            0
        } else {
            workspace_bytes as usize
        })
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
    if images.is_none() && workspace.len() as u64 != workspace_bytes {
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
        let blur_h = pipe(ctx, "blur_h", false)?;
        let blur_v = pipe(ctx, "blur_v", false)?;
        let moments = pipe(ctx, "moments", tiled)?;
        let gather = pipe(ctx, "gather", tiled)?;
        let gather_blur = pipe(ctx, "gather_blur", tiled)?;
        let blur_adj_h = pipe(ctx, "blur_adj_h", false)?;
        let blur_adj_v = pipe(ctx, "blur_adj_v", false)?;

        let uniform = ctx.create_training_buffer(BufferDesc {
            label: label("buffer", "ssim-bt-params"),
            size: 64,
            usage: BufferUsage::UNIFORM_UPLOAD,
        })?;
        ctx.upload_buffer(&uniform, 0, &params)?;

        let ws = ctx.create_training_buffer(BufferDesc {
            label: label("buffer", "ssim-bt-workspace"),
            size: workspace_bytes,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        if let Some(images) = images {
            images.pack(ctx, &ws, &[], 12)?;
        } else {
            ctx.upload_buffer(&ws, 0, &workspace)?;
        }
        let hor = ctx.create_training_buffer(BufferDesc {
            label: label("buffer", "ssim-bt-hor"),
            size: hor_bytes,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        let scratch = ctx.create_training_buffer(BufferDesc {
            label: label("buffer", "ssim-bt-scratch"),
            size: scratch_bytes,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        let output = ctx.create_training_buffer(BufferDesc {
            label: label("buffer", "ssim-bt-output"),
            size: bounds.output_bytes,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        let gblur = ctx.create_training_buffer(BufferDesc {
            label: label("buffer", "ssim-bt-gblur"),
            size: gblur_bytes,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        let hor_adj = ctx.create_training_buffer(BufferDesc {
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
        dispatch_bt(
            ctx,
            &blur_v,
            &uniform,
            &hor,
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
            window_invocations,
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
            window_invocations,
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
            window_invocations,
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

        consume(ctx, &output, bounds)
    })();
    if result.is_err() {
        ctx.abandon_unsubmitted_pending();
    }
    result
}

/// Decode SSIM readback. When `into_grads` is set, RGB cotangents accumulate into
/// that caller-owned map (no second `PixelGradient` allocation); maps still own.
fn decode_into(
    bytes: &[u8],
    n: usize,
    loss_weight: f32,
    bounds: crate::NativeSsimBounds,
    mut into_grads: Option<&mut [PixelGradient]>,
    cancel: &CancelToken,
) -> Result<NativeSsimOutput, DomainError> {
    cancel.check()?;
    if bytes.len() != n * 28 {
        return Err(error("SSIM readback length mismatch"));
    }
    if into_grads.as_ref().is_some_and(|g| g.len() != n) {
        return Err(error("SSIM into-grads length mismatch"));
    }
    let (mut owned_grads, mut map, mut full) = if into_grads.is_some() {
        let mut map = Vec::new();
        let mut full = Vec::new();
        map.try_reserve_exact(n)
            .map_err(|_| error("ssim map allocation failed"))?;
        full.try_reserve_exact(n)
            .map_err(|_| error("ssim full map allocation failed"))?;
        (Vec::new(), map, full)
    } else {
        allocate(n)?
    };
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
        let rgb = [f64::from(f(3)), f64::from(f(4)), f64::from(f(5))];
        ssim_sum += f64::from(f(0));
        active += u64::from(words[2]);
        map.push(f(1));
        full.push(f(6));
        if let Some(dst) = into_grads.as_mut() {
            dst[i].rgb[0] += rgb[0];
            dst[i].rgb[1] += rgb[1];
            dst[i].rgb[2] += rgb[2];
        } else {
            let mut g = PixelGradient::ZERO;
            g.rgb = rgb;
            owned_grads.push(g);
        }
    }
    let mean = ssim_sum / n as f64;
    finish(
        owned_grads,
        map,
        full,
        mean,
        active,
        loss_weight,
        bounds,
        cancel,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bt_tile_dispatch_selects_full_and_partial_tiles_or_linear_fallback() {
        assert_eq!(BT_SHADER.matches(BT_SHARED_TILE_DECL).count(), 1);
        assert_eq!(bt_tile_invocations(16, 8, BT_TILE_BYTES, 2), Some(128));
        assert_eq!(bt_tile_invocations(17, 13, BT_TILE_BYTES, 6), Some(384));
        assert_eq!(bt_tile_invocations(17, 13, BT_TILE_BYTES, 5), None);
        assert_eq!(bt_tile_invocations(17, 13, BT_TILE_BYTES - 1, 6), None);
        assert_eq!(bt_tile_invocations(1, 97, BT_TILE_BYTES, 13), None);
        assert_eq!(bt_tile_invocations(97, 1, BT_TILE_BYTES, 13), None);
        assert_eq!(
            bt_tile_invocations(u32::MAX, u32::MAX, BT_TILE_BYTES, u32::MAX),
            None
        );
    }

    #[test]
    fn decoded_ssim_cancel_and_schema_contract() {
        let b = crate::NativeSsimBounds::for_shape(1, 1).unwrap();
        let token = CancelToken::new();
        assert!(decode_into(&[0; 27], 1, 1., b, None, &token).is_err());
        let mut bytes = [0u8; 24];
        bytes[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert!(decode_into(&bytes, 1, 1., b, None, &token).is_err());
        token.request(spirula_core::CancelReason::User);
        assert!(decode_into(&[0; 24], 1, 1., b, None, &token).is_err());
    }
}
