//! GPU pyramid downsample / upsample / mask for native multiscale loss.
//! Staged host readbacks are the current boundary (resident S09 not claimed).
use crate::native_multiscale::{PyramidLevel, next_dims};
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode};
use spirula_gpu::{
    BufferDesc, BufferUsage, ComputePipelineDesc, GpuContext, ResourceLabel, SpecConstants,
};
use std::time::Duration;

pub(crate) const SHADER: &str = include_str!("../shaders/native-multiscale.wgsl");

fn err(message: &str) -> DomainError {
    DomainError::try_new(ErrorCode::InvalidArgument, message)
        .expect("multiscale gpu")
        .with_context(ContextKey::Field, "gpu_multiscale")
        .expect("field")
}

// cfg(test): inject submit fault on the next matching WGSL entry.
#[cfg(test)]
thread_local! {
    static NEXT_PASS_FAULT: std::cell::RefCell<Option<&'static str>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) fn inject_next_multiscale_pass_fault(entry: &'static str) {
    NEXT_PASS_FAULT.with(|slot| *slot.borrow_mut() = Some(entry));
}

#[cfg(test)]
fn take_pass_fault(entry: &str) -> bool {
    NEXT_PASS_FAULT.with(|slot| {
        let mut g = slot.borrow_mut();
        if g.as_deref() == Some(entry) {
            *g = None;
            true
        } else {
            false
        }
    })
}

fn label(kind: &str, name: &str) -> ResourceLabel {
    ResourceLabel::parse(&format!("spirula:train:{kind}:{name}")).expect("label")
}

/// Resource labels are lowercase kebab; WGSL entry points may keep underscores.
fn entry_label(entry: &str) -> String {
    format!("ms-{}", entry.replace('_', "-"))
}

#[allow(clippy::too_many_arguments)]
fn pack_params(
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
    channels: u32,
    scale_pow2: u32,
    a: f32,
    b: f32,
    count: u32,
) -> [u8; 64] {
    let mut p = [0u8; 64];
    let words = [
        sw,
        sh,
        dw,
        dh,
        channels,
        scale_pow2,
        a.to_bits(),
        b.to_bits(),
        count,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ];
    for (i, w) in words.iter().enumerate() {
        p[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }
    p
}

fn run_pass(
    ctx: &mut GpuContext,
    entry: &str,
    params: &[u8; 64],
    input: &[u8],
    output_bytes: u64,
    invocations: u32,
    cancel: &CancelToken,
) -> Result<Vec<u8>, DomainError> {
    cancel.check()?;
    ctx.poll_host_lost();
    ctx.device_handle()?;
    #[cfg(test)]
    if take_pass_fault(entry) {
        ctx.inject_next_submit_error();
    }
    if !ctx.backend_is_host() {
        return Err(err("native multiscale requires real GPU"));
    }
    let pending = ctx.pending_resource_counts();
    if pending.commands != 0
        || pending.buffers != 0
        || pending.textures != 0
        || pending.stagings != 0
    {
        return Err(err("native multiscale requires empty unsubmitted queue"));
    }
    if input.is_empty() || output_bytes == 0 || invocations == 0 {
        return Err(err("native multiscale empty launch"));
    }
    let limits = ctx.report().expect("live report").device_limits;
    if input.len() as u64 > limits.max_storage_buffer_binding_size
        || output_bytes > limits.max_storage_buffer_binding_size
        || invocations.div_ceil(64) > limits.max_compute_workgroups_per_dimension
    {
        return Err(err("native multiscale exceeds device limits"));
    }
    // Own only resources this pass allocates; on pre-submit failure discard
    // this pass's pending queue without clearing a caller's prior state
    // (caller is required to enter with an empty queue).
    let result = (|| {
        let pipeline = ctx.obtain_compute_pipeline(ComputePipelineDesc {
            source: SHADER.to_owned(),
            entry_point: entry.to_owned(),
            spec: SpecConstants::empty(),
            bind_layout_version: 1,
            label: label("pipeline", &entry_label(entry)),
        })?;
        let uniform = ctx.create_buffer(BufferDesc {
            label: label("buffer", "ms-params"),
            size: 64,
            usage: BufferUsage::UNIFORM_UPLOAD,
        })?;
        ctx.upload_buffer(&uniform, 0, params)?;
        let source = ctx.create_buffer(BufferDesc {
            label: label("buffer", "ms-input"),
            size: input.len() as u64,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        ctx.upload_buffer(&source, 0, input)?;
        let output = ctx.create_buffer(BufferDesc {
            label: label("buffer", "ms-output"),
            size: output_bytes,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        cancel.check()?;
        ctx.dispatch_native_multiscale(
            &pipeline,
            &uniform,
            &source,
            &output,
            input.len() as u64,
            output_bytes,
            invocations,
        )?;
        let ticket = ctx.readback_buffer(&output, 0, output_bytes)?;
        cancel.check()?;
        let submission = ctx.submit()?;
        ctx.wait(submission, Some(Duration::from_secs(30)))?;
        let bytes = ctx.map_readback(&ticket)?;
        cancel.check()?;
        Ok(bytes)
    })();
    if result.is_err() {
        ctx.abandon_unsubmitted_pending();
    }
    result
}

fn run_pass_seeded(
    ctx: &mut GpuContext,
    entry: &str,
    params: &[u8; 64],
    input: &[u8],
    seed: &[u8],
    cancel: &CancelToken,
) -> Result<Vec<u8>, DomainError> {
    cancel.check()?;
    ctx.poll_host_lost();
    ctx.device_handle()?;
    #[cfg(test)]
    if take_pass_fault(entry) {
        ctx.inject_next_submit_error();
    }
    if !ctx.backend_is_host() {
        return Err(err("native multiscale requires real GPU"));
    }
    let pending = ctx.pending_resource_counts();
    if pending.commands != 0
        || pending.buffers != 0
        || pending.textures != 0
        || pending.stagings != 0
    {
        return Err(err("native multiscale requires empty unsubmitted queue"));
    }
    let output_bytes = seed.len() as u64;
    if input.is_empty() || output_bytes == 0 {
        return Err(err("native multiscale empty seeded launch"));
    }
    let invocations = params[32..36]
        .try_into()
        .ok()
        .map(u32::from_le_bytes)
        .unwrap_or(0);
    if invocations == 0 {
        return Err(err("native multiscale zero invocations"));
    }
    let limits = ctx.report().expect("live report").device_limits;
    if input.len() as u64 > limits.max_storage_buffer_binding_size
        || output_bytes > limits.max_storage_buffer_binding_size
        || invocations.div_ceil(64) > limits.max_compute_workgroups_per_dimension
    {
        return Err(err("native multiscale exceeds device limits"));
    }
    let result = (|| {
        let pipeline = ctx.obtain_compute_pipeline(ComputePipelineDesc {
            source: SHADER.to_owned(),
            entry_point: entry.to_owned(),
            spec: SpecConstants::empty(),
            bind_layout_version: 1,
            label: label("pipeline", &entry_label(entry)),
        })?;
        let uniform = ctx.create_buffer(BufferDesc {
            label: label("buffer", "ms-params"),
            size: 64,
            usage: BufferUsage::UNIFORM_UPLOAD,
        })?;
        ctx.upload_buffer(&uniform, 0, params)?;
        let source = ctx.create_buffer(BufferDesc {
            label: label("buffer", "ms-input"),
            size: input.len() as u64,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        ctx.upload_buffer(&source, 0, input)?;
        let output = ctx.create_buffer(BufferDesc {
            label: label("buffer", "ms-output"),
            size: output_bytes,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        ctx.upload_buffer(&output, 0, seed)?;
        cancel.check()?;
        ctx.dispatch_native_multiscale(
            &pipeline,
            &uniform,
            &source,
            &output,
            input.len() as u64,
            output_bytes,
            invocations,
        )?;
        let ticket = ctx.readback_buffer(&output, 0, output_bytes)?;
        cancel.check()?;
        let submission = ctx.submit()?;
        ctx.wait(submission, Some(Duration::from_secs(30)))?;
        let bytes = ctx.map_readback(&ticket)?;
        cancel.check()?;
        Ok(bytes)
    })();
    if result.is_err() {
        ctx.abandon_unsubmitted_pending();
    }
    result
}

fn pack_rgb(src: &[[f32; 3]], cancel: &CancelToken) -> Result<Vec<u8>, DomainError> {
    let mut out = Vec::new();
    out.try_reserve_exact(src.len() * 12)
        .map_err(|_| err("rgb pack allocation failed"))?;
    for (i, p) in src.iter().enumerate() {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        for c in p {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    Ok(out)
}

fn unpack_rgb(bytes: &[u8], n: usize, cancel: &CancelToken) -> Result<Vec<[f32; 3]>, DomainError> {
    if bytes.len() < n * 12 {
        return Err(err("rgb readback short"));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| err("rgb unpack allocation failed"))?;
    for i in 0..n {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        let o = i * 12;
        let r = f32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let g = f32::from_le_bytes(bytes[o + 4..o + 8].try_into().unwrap());
        let b = f32::from_le_bytes(bytes[o + 8..o + 12].try_into().unwrap());
        out.push([r, g, b]);
    }
    Ok(out)
}

fn pack_mask(mask: &[bool], cancel: &CancelToken) -> Result<Vec<u8>, DomainError> {
    let mut out = Vec::new();
    out.try_reserve_exact(mask.len() * 4)
        .map_err(|_| err("mask pack allocation failed"))?;
    for (i, m) in mask.iter().enumerate() {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        out.extend_from_slice(&u32::from(*m).to_le_bytes());
    }
    Ok(out)
}

fn unpack_mask(bytes: &[u8], n: usize, cancel: &CancelToken) -> Result<Vec<bool>, DomainError> {
    if bytes.len() < n * 4 {
        return Err(err("mask readback short"));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| err("mask unpack allocation failed"))?;
    for i in 0..n {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        let v = u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        out.push(v != 0);
    }
    Ok(out)
}

pub fn gpu_downsample_rgb_box(
    ctx: &mut GpuContext,
    src: &[[f32; 3]],
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
    cancel: &CancelToken,
) -> Result<Vec<[f32; 3]>, DomainError> {
    let count = dw * dh;
    let params = pack_params(sw, sh, dw, dh, 3, 1, 0.0, 0.0, count);
    let input = pack_rgb(src, cancel)?;
    let bytes = run_pass(
        ctx,
        "downsample_box",
        &params,
        &input,
        u64::from(count) * 12,
        count,
        cancel,
    )?;
    unpack_rgb(&bytes, count as usize, cancel)
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_downsample_rgb_masked(
    ctx: &mut GpuContext,
    src: &[[f32; 3]],
    mask: &[bool],
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
    cancel: &CancelToken,
) -> Result<Vec<[f32; 3]>, DomainError> {
    let count = dw * dh;
    let params = pack_params(sw, sh, dw, dh, 3, 1, 0.0, 0.0, count);
    let mut input = pack_rgb(src, cancel)?;
    input.extend_from_slice(&pack_mask(mask, cancel)?);
    let bytes = run_pass(
        ctx,
        "downsample_masked",
        &params,
        &input,
        u64::from(count) * 12,
        count,
        cancel,
    )?;
    unpack_rgb(&bytes, count as usize, cancel)
}

pub fn gpu_downsample_mask(
    ctx: &mut GpuContext,
    mask: &[bool],
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
    cancel: &CancelToken,
) -> Result<Vec<bool>, DomainError> {
    let count = dw * dh;
    let params = pack_params(sw, sh, dw, dh, 1, 1, 0.0, 0.0, count);
    let input = pack_mask(mask, cancel)?;
    let bytes = run_pass(
        ctx,
        "downsample_mask",
        &params,
        &input,
        u64::from(count) * 4,
        count,
        cancel,
    )?;
    unpack_mask(&bytes, count as usize, cancel)
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_upsample_accumulate(
    ctx: &mut GpuContext,
    fine: &mut [f32],
    fw: u32,
    fh: u32,
    channels: u32,
    coarse: &[f32],
    cw: u32,
    ch: u32,
    scale_pow2: u32,
    a: f32,
    b: f32,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    let count = fw * fh;
    let params = pack_params(fw, fh, cw, ch, channels, scale_pow2, a, b, count);
    let mut seed = Vec::new();
    seed.try_reserve_exact(fine.len() * 4)
        .map_err(|_| err("upsample seed allocation failed"))?;
    for (i, v) in fine.iter().enumerate() {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        seed.extend_from_slice(&v.to_le_bytes());
    }
    let mut input = Vec::new();
    input
        .try_reserve_exact(coarse.len() * 4)
        .map_err(|_| err("upsample input allocation failed"))?;
    for (i, v) in coarse.iter().enumerate() {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        input.extend_from_slice(&v.to_le_bytes());
    }
    let bytes = run_pass_seeded(ctx, "upsample", &params, &input, &seed, cancel)?;
    if bytes.len() < fine.len() * 4 {
        return Err(err("upsample readback short"));
    }
    for (i, slot) in fine.iter_mut().enumerate() {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        *slot = f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
    }
    Ok(())
}

pub fn gpu_zero_masked_rgb(
    ctx: &mut GpuContext,
    grads: &mut [[f32; 3]],
    mask: &[bool],
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    let count = grads.len() as u32;
    let params = pack_params(count, 1, 0, 0, 3, 1, 0.0, 0.0, count);
    let mut seed = Vec::new();
    seed.try_reserve_exact(grads.len() * 12)
        .map_err(|_| err("zero_masked seed allocation failed"))?;
    for (i, g) in grads.iter().enumerate() {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        for c in g {
            seed.extend_from_slice(&c.to_le_bytes());
        }
    }
    let input = pack_mask(mask, cancel)?;
    let bytes = run_pass_seeded(ctx, "zero_masked", &params, &input, &seed, cancel)?;
    if bytes.len() < grads.len() * 12 {
        return Err(err("zero_masked readback short"));
    }
    for (i, g) in grads.iter_mut().enumerate() {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        let o = i * 12;
        g[0] = f32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        g[1] = f32::from_le_bytes(bytes[o + 4..o + 8].try_into().unwrap());
        g[2] = f32::from_le_bytes(bytes[o + 8..o + 12].try_into().unwrap());
    }
    Ok(())
}

/// Build the pyramid with real GPU downsample passes (staged readbacks).
#[allow(clippy::too_many_arguments)]
pub fn build_pyramid_gpu(
    ctx: &mut GpuContext,
    width: u32,
    height: u32,
    render: &[[f32; 3]],
    target: &[[f32; 3]],
    mask: Option<&[bool]>,
    levels: i32,
    cancel: &CancelToken,
) -> Result<Vec<PyramidLevel>, DomainError> {
    if !(1..=4).contains(&levels) {
        return Err(err("effective loss scales must be in 1..=4"));
    }
    let n0 = (width * height) as usize;
    if render.len() != n0 || target.len() != n0 || mask.is_some_and(|m| m.len() != n0) {
        return Err(err("pyramid input length mismatch"));
    }
    let mut levels_out = Vec::new();
    levels_out
        .try_reserve_exact(levels as usize)
        .map_err(|_| err("pyramid levels allocation"))?;
    let mut render0 = Vec::new();
    render0
        .try_reserve_exact(n0)
        .map_err(|_| err("pyramid render0 allocation"))?;
    render0.extend_from_slice(render);
    let mut target0 = Vec::new();
    target0
        .try_reserve_exact(n0)
        .map_err(|_| err("pyramid target0 allocation"))?;
    target0.extend_from_slice(target);
    let mask0 = if let Some(m) = mask {
        let mut v = Vec::new();
        v.try_reserve_exact(n0)
            .map_err(|_| err("pyramid mask0 allocation"))?;
        v.extend_from_slice(m);
        Some(v)
    } else {
        None
    };
    levels_out.push(PyramidLevel {
        width,
        height,
        render: render0,
        target: target0,
        mask: mask0,
    });
    for sc in 1..levels {
        cancel.check()?;
        let prev = &levels_out[(sc - 1) as usize];
        let (dw, dh) = next_dims(prev.width, prev.height);
        let (render_d, target_d) = if let Some(mk) = prev.mask.as_deref() {
            (
                gpu_downsample_rgb_masked(
                    ctx,
                    &prev.render,
                    mk,
                    prev.width,
                    prev.height,
                    dw,
                    dh,
                    cancel,
                )?,
                gpu_downsample_rgb_masked(
                    ctx,
                    &prev.target,
                    mk,
                    prev.width,
                    prev.height,
                    dw,
                    dh,
                    cancel,
                )?,
            )
        } else {
            (
                gpu_downsample_rgb_box(ctx, &prev.render, prev.width, prev.height, dw, dh, cancel)?,
                gpu_downsample_rgb_box(ctx, &prev.target, prev.width, prev.height, dw, dh, cancel)?,
            )
        };
        let mask_d = match prev.mask.as_deref() {
            Some(mk) => Some(gpu_downsample_mask(
                ctx,
                mk,
                prev.width,
                prev.height,
                dw,
                dh,
                cancel,
            )?),
            None => None,
        };
        levels_out.push(PyramidLevel {
            width: dw,
            height: dh,
            render: render_d,
            target: target_d,
            mask: mask_d,
        });
    }
    Ok(levels_out)
}

#[cfg(test)]
mod pass_fault_tests {
    use super::*;
    use spirula_gpu::{CapabilityRequest, GpuContext};

    fn open_gpu() -> Option<GpuContext> {
        match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(ctx) => Some(ctx),
            Err(e) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "required GPU: {e:?}"
                );
                None
            }
        }
    }

    #[test]
    fn seeded_upsample_and_zero_masked_submit_fault_cleans_queue() {
        let Some(mut ctx) = open_gpu() else { return };
        let cancel = CancelToken::new();
        let mut fine = vec![0.1f32; 12];
        let coarse = vec![0.2f32; 3];
        inject_next_multiscale_pass_fault("upsample");
        let err = gpu_upsample_accumulate(
            &mut ctx, &mut fine, 2, 2, 3, &coarse, 1, 1, 1, 1.0, 0.25, &cancel,
        )
        .unwrap_err();
        assert_eq!(err.code(), ErrorCode::SubmitFailed);
        assert_eq!(ctx.pending_resource_counts().buffers, 0);
        assert_eq!(ctx.resource_accounting().current_bytes, 0);

        // Successful retry after fault.
        gpu_upsample_accumulate(
            &mut ctx, &mut fine, 2, 2, 3, &coarse, 1, 1, 1, 1.0, 0.25, &cancel,
        )
        .unwrap();
        assert_eq!(ctx.resource_accounting().current_bytes, 0);

        let mut grads = [[0.3f32, 0.2, 0.1]; 4];
        let mask = [true, false, true, false];
        inject_next_multiscale_pass_fault("zero_masked");
        let err = gpu_zero_masked_rgb(&mut ctx, &mut grads, &mask, &cancel).unwrap_err();
        assert_eq!(err.code(), ErrorCode::SubmitFailed);
        assert_eq!(ctx.pending_resource_counts().buffers, 0);
        gpu_zero_masked_rgb(&mut ctx, &mut grads, &mask, &cancel).unwrap();
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
    }
}
