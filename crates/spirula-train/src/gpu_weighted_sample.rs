//! Device hash/key generation and eight stable 4-bit radix rounds. No host
//! sorting/fallback. This staged API reads back the draw; model migration and
//! the future resident refinement owner remain separate.
use crate::native_weighted_sample::{error, validate_shape, validate_weight};
use crate::{NativeWeightedSample, native_refinement_hash};
use spirula_core::{CancelToken, DomainError, ErrorCode};
use spirula_gpu::{
    BufferDesc, BufferHandle, BufferUsage, ComputePipelineDesc, GpuContext, ResourceLabel,
    SpecConstants,
};
use std::time::Duration;

pub(crate) const SHADER: &str = include_str!("../shaders/native-weighted-sample.wgsl");

#[derive(Clone, Copy, Debug)]
pub struct NativeWeightedSampleGpuBudget {
    pub max_sources: u32,
    pub max_host_bytes: u64,
    pub max_gpu_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct NativeWeightedSampleGpuBounds {
    pub input_bytes: u64,
    pub state_bytes: u64,
    pub readback_bytes: u64,
    pub host_peak_bytes: u64,
    /// Buffers + upload/readback staging; excludes pipeline/driver overhead.
    pub gpu_peak_bytes: u64,
}
impl NativeWeightedSampleGpuBounds {
    /// Allocation-free plan, including every overlapping buffer and CPU vector.
    pub fn for_shape(sources: u32, count: u32) -> Result<Self, DomainError> {
        if sources == 0 || count == 0 || count > sources {
            return Err(error(
                ErrorCode::InvalidArgument,
                "weighted sampling shape/count",
            ));
        }
        let n = u64::from(sources);
        let input_bytes = 12 * n;
        let state_bytes = 16 * n + 64 * n.div_ceil(64);
        // WGSL array indexing and byte-addressed host packing stay in range.
        if state_bytes > u64::from(u32::MAX) || sources > u32::MAX - 63 {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "weighted sampling GPU addressing",
            ));
        }
        let readback_bytes = 16 * n;
        let host_peak_bytes = input_bytes + readback_bytes + 8 * n + 4 * u64::from(count);
        // Uploads are explicit staging buffers retained until the single
        // submission settles, overlapping all states and the readback ticket.
        let gpu_peak_bytes = 2 * input_bytes + 2 * state_bytes + readback_bytes + 2 * 9 * 16;
        Ok(Self {
            input_bytes,
            state_bytes,
            readback_bytes,
            host_peak_bytes,
            gpu_peak_bytes,
        })
    }
}

#[derive(Debug)]
pub struct NativeWeightedSampleGpuOutput {
    pub sample: NativeWeightedSample,
    pub bounds: NativeWeightedSampleGpuBounds,
    pub dispatch_count: u32,
    pub uploaded_bytes: u64,
    pub readback_bytes: u64,
}

fn label(kind: &str, name: &str) -> ResourceLabel {
    ResourceLabel::parse(&format!("spirula:train:{kind}:weighted-{name}")).expect("sampling label")
}
fn buffer(
    ctx: &mut GpuContext,
    name: &str,
    size: u64,
    usage: BufferUsage,
) -> Result<BufferHandle, DomainError> {
    ctx.create_buffer(BufferDesc {
        label: label("buffer", name),
        size,
        usage,
    })
}
fn params(
    ctx: &mut GpuContext,
    n: u32,
    seed: u32,
    shift: u32,
    masked: bool,
) -> Result<BufferHandle, DomainError> {
    let handle = buffer(ctx, "params", 16, BufferUsage::UNIFORM_UPLOAD)?;
    let mut bytes = [0u8; 16];
    for (dst, v) in bytes
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip([n, seed, shift, u32::from(masked)])
    {
        *dst = v.to_le_bytes();
    }
    ctx.upload_buffer(&handle, 0, &bytes)?;
    Ok(handle)
}

/// Requires exclusive use of an empty unsubmitted queue. Rejection preserves
/// foreign pending work. After admission, pre-submit failure abandons only our
/// queue; timeout retains the accepted submission until the context settles it.
/// No CPU key generation or sorting substitutes for a failed device call.
#[allow(clippy::too_many_arguments)]
pub fn native_weighted_sample_gpu(
    ctx: &mut GpuContext,
    weights: &[[f32; 2]],
    mask: Option<&[i32]>,
    count: u32,
    seed: u32,
    budget: NativeWeightedSampleGpuBudget,
    cancel: &CancelToken,
) -> Result<NativeWeightedSampleGpuOutput, DomainError> {
    let n = validate_shape(weights, mask, count, cancel)?;
    let bounds = NativeWeightedSampleGpuBounds::for_shape(n, count)?;
    if n > budget.max_sources
        || bounds.host_peak_bytes > budget.max_host_bytes
        || bounds.gpu_peak_bytes > budget.max_gpu_bytes
    {
        return Err(error(
            ErrorCode::AllocationFailed,
            "weighted sampling operation budget",
        ));
    }
    for (i, weight) in weights.iter().enumerate() {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        validate_weight(weight)?;
    }
    ctx.poll_host_lost();
    ctx.device_handle()?;
    if !ctx.backend_is_host() {
        return Err(error(
            ErrorCode::InvalidArgument,
            "weighted sampling requires real GPU",
        ));
    }
    let pending = ctx.pending_resource_counts();
    if pending.commands != 0
        || pending.buffers != 0
        || pending.stagings != 0
        || pending.textures != 0
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "weighted sampling requires empty unsubmitted queue",
        ));
    }
    let limits = ctx.report().expect("live context").device_limits;
    if bounds.state_bytes.max(bounds.input_bytes) > limits.max_storage_buffer_binding_size
        || bounds.state_bytes.max(bounds.input_bytes) > limits.max_buffer_size
        || n.div_ceil(64) > limits.max_compute_workgroups_per_dimension
        || limits.max_compute_workgroup_storage_size < 320
    {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "weighted sampling device limits",
        ));
    }
    let account = ctx.resource_accounting();
    if account
        .active_bytes()
        .checked_add(bounds.gpu_peak_bytes)
        .is_none_or(|v| account.budget_limit.is_some_and(|cap| v > cap))
    {
        return Err(error(
            ErrorCode::AllocationFailed,
            "weighted sampling context budget",
        ));
    }
    // All operation/device budgets precede input allocation and pipeline work.
    let result = (|| {
        let mut packed = Vec::new();
        packed
            .try_reserve_exact(bounds.input_bytes as usize)
            .map_err(|_| {
                error(
                    ErrorCode::AllocationFailed,
                    "weighted sampling pack allocation",
                )
            })?;
        for (i, w) in weights.iter().enumerate() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            for value in [
                w[0].to_bits(),
                w[1].to_bits(),
                u32::from(mask.is_none_or(|m| m[i] != 0)),
            ] {
                packed.extend_from_slice(&value.to_le_bytes());
            }
        }
        let input = buffer(ctx, "input", bounds.input_bytes, BufferUsage::STORAGE_COPY)?;
        ctx.upload_buffer(&input, 0, &packed)?;
        let a = encode_device_draw(ctx, &input, n, seed, mask.is_some(), cancel)?;
        let ticket = ctx.readback_buffer(&a, 0, bounds.readback_bytes)?;
        cancel.check()?;
        let submission = ctx.submit()?;
        ctx.wait(submission, Some(Duration::from_secs(30)))?;
        let bytes = ctx.map_readback(&ticket)?;
        cancel.check()?;
        let sample = decode(&bytes, n, count, seed, bounds.host_peak_bytes, cancel)?;
        Ok(NativeWeightedSampleGpuOutput {
            sample,
            bounds,
            dispatch_count: 25,
            uploaded_bytes: bounds.input_bytes + 9 * 16,
            readback_bytes: bounds.readback_bytes,
        })
    })();
    if result.is_err() {
        ctx.abandon_unsubmitted_pending();
    }
    result
}

/// Record the existing stable draw with device-generated or uploaded inputs.
/// The caller owns admission, submission, and cleanup of the recording.
pub(crate) fn encode_device_draw(
    ctx: &mut GpuContext,
    input: &BufferHandle,
    n: u32,
    seed: u32,
    masked: bool,
    cancel: &CancelToken,
) -> Result<BufferHandle, DomainError> {
    let bounds = NativeWeightedSampleGpuBounds::for_shape(n, 1)?;
    let mut pipelines = Vec::with_capacity(4);
    for entry in ["keys", "histogram", "prefix", "scatter"] {
        cancel.check()?;
        pipelines.push(ctx.obtain_compute_pipeline(ComputePipelineDesc {
            source: SHADER.to_owned(),
            entry_point: entry.into(),
            spec: SpecConstants::empty(),
            bind_layout_version: 1,
            label: label("pipeline", entry),
        })?);
    }
    let mut a = buffer(
        ctx,
        "state-a",
        bounds.state_bytes,
        BufferUsage::STORAGE_COPY,
    )?;
    let mut b = buffer(
        ctx,
        "state-b",
        bounds.state_bytes,
        BufferUsage::STORAGE_COPY,
    )?;
    let uniform = params(ctx, n, seed, 0, masked)?;
    ctx.dispatch_native_weighted_sample(
        &pipelines[0],
        &uniform,
        input,
        &a,
        bounds.input_bytes,
        bounds.state_bytes,
        n,
    )?;
    for shift in (0..32).step_by(4) {
        let uniform = params(ctx, n, seed, shift, masked)?;
        for pipeline in &pipelines[1..] {
            cancel.check()?;
            ctx.dispatch_native_weighted_sample(
                pipeline,
                &uniform,
                &a,
                &b,
                bounds.state_bytes,
                bounds.state_bytes,
                n,
            )?;
            std::mem::swap(&mut a, &mut b);
        }
    }
    Ok(a)
}

fn decode(
    bytes: &[u8],
    n: u32,
    count: u32,
    seed: u32,
    host_peak_bytes: u64,
    cancel: &CancelToken,
) -> Result<NativeWeightedSample, DomainError> {
    if bytes.len() != n as usize * 16 {
        return Err(error(
            ErrorCode::IntegrityMismatch,
            "weighted sampling readback shape",
        ));
    }
    let mut keys = Vec::new();
    let mut order = Vec::new();
    let mut selected = Vec::new();
    for (v, len) in [(&mut keys, n), (&mut order, n), (&mut selected, count)] {
        v.try_reserve_exact(len as usize).map_err(|_| {
            error(
                ErrorCode::AllocationFailed,
                "weighted sampling result allocation",
            )
        })?;
    }
    keys.resize(n as usize, 0);
    order.resize(n as usize, u32::MAX);
    let mut previous = None;
    let mut eligible = 0;
    for (i, row) in bytes.as_chunks::<16>().0.iter().enumerate() {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        let words = row.as_chunks::<4>().0;
        let [key, source, hash, flags] =
            [words[0], words[1], words[2], words[3]].map(u32::from_le_bytes);
        if source >= n
            || order[source as usize] != u32::MAX
            || flags & !1 != 0
            || hash != native_refinement_hash(seed, source / 256, source % 256)
            || previous.is_some_and(|p| p >= (key, source))
        {
            return Err(error(
                ErrorCode::IntegrityMismatch,
                "invalid weighted sampling GPU record/NaN",
            ));
        }
        let bits = key
            ^ if key >> 31 != 0 {
                0x8000_0000
            } else {
                u32::MAX
            };
        let value = f32::from_bits(bits);
        if value.is_nan() || flags != u32::from(value < 0.0) {
            return Err(error(
                ErrorCode::IntegrityMismatch,
                "invalid weighted sampling GPU key/eligible",
            ));
        }
        keys[source as usize] = key;
        order[source as usize] = i as u32;
        eligible += flags;
        previous = Some((key, source));
        if i < count as usize {
            selected.push(source);
        }
    }
    // Reindex only: the GPU has already produced the complete stable order.
    for (dst, row) in order.iter_mut().zip(bytes.as_chunks::<16>().0) {
        *dst = u32::from_le_bytes(row[4..8].try_into().expect("source word"));
    }
    Ok(NativeWeightedSample {
        keys,
        order,
        selected,
        eligible,
        host_peak_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn record(key: u32, source: u32, flags: u32) -> [u8; 16] {
        let mut out = [0; 16];
        for (dst, v) in out.as_chunks_mut::<4>().0.iter_mut().zip([
            key,
            source,
            native_refinement_hash(5, source / 256, source % 256),
            flags,
        ]) {
            *dst = v.to_le_bytes();
        }
        out
    }
    #[test]
    fn decoded_keys_require_complete_permutation_exact_hash_sorted_ties_and_flags() {
        let a = record(0x7fff_ffff, 0, 0);
        let b = record(0x7fff_ffff, 1, 0);
        let bytes = [a, b].concat();
        let cancel = CancelToken::new();
        let sample = decode(&bytes, 2, 1, 5, 128, &cancel).unwrap();
        assert_eq!(sample.order, [0, 1]);
        assert_eq!(sample.keys, [0x7fff_ffff; 2]);
        for bad in [
            [a, a].concat(),
            [b, a].concat(),
            [a, record(0x7fff_ffff, 2, 0)].concat(),
            [a, record(0x7fff_ffff, 1, 1)].concat(),
            [a, record(0x7fff_ffff, 1, 2)].concat(),
        ] {
            assert!(decode(&bad, 2, 1, 5, 128, &cancel).is_err());
        }
        let mut bad = bytes.clone();
        bad[8] ^= 1;
        assert!(decode(&bad, 2, 1, 5, 128, &cancel).is_err());
        assert!(decode(&bytes[..16], 2, 1, 5, 128, &cancel).is_err());
        cancel.request(spirula_core::CancelReason::User);
        assert!(decode(&bytes, 2, 1, 5, 128, &cancel).is_err());
    }
}
