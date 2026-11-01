//! Bounded real GPU execution of the native fp32 SH/SB color kernel.
use crate::view_color::{COLOR_RESULT_FLOATS, color_error, decode_color_result};
use crate::{ViewColorInput, ViewColorOutput};
use spirula_core::{CancelToken, DomainError, ErrorCode};
use spirula_gpu::{
    BufferDesc, BufferUsage, ComputePipelineDesc, GpuContext, ResourceLabel, SpecConstants,
};
use std::time::{Duration, Instant};

const WGSL: &str = include_str!("../shaders/view-color.wgsl");

#[derive(Clone, Copy, Debug)]
pub struct ViewColorOptions {
    pub max_host_bytes: u64,
    pub max_gpu_bytes: u64,
}
impl Default for ViewColorOptions {
    fn default() -> Self {
        Self {
            max_host_bytes: 256 << 20,
            max_gpu_bytes: 256 << 20,
        }
    }
}
#[derive(Clone, Debug)]
pub struct ViewColorMetrics {
    pub host_peak_bound_bytes: u64,
    pub gpu_peak_bound_bytes: u64,
    pub dispatch_count: u32,
    pub encode_ns: u128,
    pub sync_ns: u128,
}

pub struct GpuViewColor;
impl GpuViewColor {
    /// None is an explicitly culled row and produces exact all-zero output.
    /// Caller-owned inputs and any other retained model/state are excluded
    /// from these operation-local bounds; the native orchestration adds them.
    pub fn run(
        ctx: &mut GpuContext,
        inputs: &[Option<ViewColorInput<'_>>],
        options: ViewColorOptions,
        cancel: &CancelToken,
    ) -> Result<(Vec<ViewColorOutput>, ViewColorMetrics), DomainError> {
        cancel.check()?;
        let n = u32::try_from(inputs.len()).map_err(|_| color_error("color count exceeds u32"))?;
        if n == 0 || n > u32::MAX / 132 {
            return Err(color_error(
                "color count must fit nonempty u32 word addressing",
            ));
        }
        for (i, input) in inputs.iter().enumerate() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            if let Some(input) = input {
                input.validate()?;
            }
        }
        let (input_bytes, output_bytes, host_peak, gpu_peak) = view_color_bounds(n)?;
        if host_peak > options.max_host_bytes {
            return Err(color_error("color host peak exceeds budget"));
        }
        ctx.poll_host_lost();
        ctx.device_handle()?;
        if !ctx.backend_is_host() {
            return Err(DomainError::try_new(
                ErrorCode::UnimplementedOption,
                "view colors require a real GPU",
            )
            .expect("message"));
        }
        let pending = ctx.pending_resource_counts();
        if pending.commands != 0
            || pending.buffers != 0
            || pending.textures != 0
            || pending.stagings != 0
        {
            return Err(color_error("color requires an empty unsubmitted queue"));
        }
        let accounting = ctx.resource_accounting();
        if gpu_peak > options.max_gpu_bytes
            || accounting
                .current_bytes
                .checked_add(gpu_peak)
                .is_none_or(|v| accounting.budget_limit.is_some_and(|limit| v > limit))
        {
            return Err(DomainError::try_new(
                ErrorCode::AllocationFailed,
                "view color GPU peak exceeds budget",
            )
            .expect("message"));
        }
        let limits = ctx.report().expect("live report").device_limits;
        if input_bytes > limits.max_storage_buffer_binding_size
            || output_bytes > limits.max_storage_buffer_binding_size
            || n.div_ceil(64) > limits.max_compute_workgroups_per_dimension
        {
            return Err(color_error("view color launch exceeds device limits"));
        }
        let mut packed = vec![0u8; input_bytes as usize];
        for (i, input) in inputs.iter().enumerate() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            let mut row = [0.0f32; 132];
            if let Some(input) = input {
                row[0] = input.basis.sh_degree() as f32;
                row[1] = input.basis.sb_lobes() as f32;
                row[2] = input.basis.sb_first_cell() as f32;
                row[3..6].copy_from_slice(input.direction.as_slice());
                row[6..9].copy_from_slice(input.dc.as_slice());
                row[9..12].copy_from_slice(input.upstream.as_slice());
                row[12..12 + input.row.len()].copy_from_slice(input.row);
            } else {
                row[0] = -1.0;
            }
            for (j, value) in row.iter().enumerate() {
                packed[528 * i + 4 * j..528 * i + 4 * j + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
        let result = (|| {
            let start = Instant::now();
            let pipeline = ctx.obtain_compute_pipeline(ComputePipelineDesc {
                source: WGSL.to_owned(),
                entry_point: "view_color".to_owned(),
                spec: SpecConstants::empty(),
                bind_layout_version: 1,
                label: label("pipeline", "view-color"),
            })?;
            let params = ctx.create_buffer(BufferDesc {
                label: label("buffer", "view-color-params"),
                size: 16,
                usage: BufferUsage::UNIFORM_UPLOAD,
            })?;
            let mut param_bytes = [0u8; 16];
            param_bytes[..4].copy_from_slice(&n.to_le_bytes());
            ctx.upload_buffer(&params, 0, &param_bytes)?;
            let input = ctx.create_buffer(BufferDesc {
                label: label("buffer", "view-color-input"),
                size: input_bytes,
                usage: BufferUsage::STORAGE_COPY,
            })?;
            ctx.upload_buffer(&input, 0, &packed)?;
            let output = ctx.create_buffer(BufferDesc {
                label: label("buffer", "view-color-output"),
                size: output_bytes,
                usage: BufferUsage::STORAGE_COPY,
            })?;
            cancel.check()?;
            ctx.dispatch_view_color(
                &pipeline,
                &params,
                &input,
                &output,
                input_bytes,
                output_bytes,
                n,
            )?;
            let ticket = ctx.readback_buffer(&output, 0, output_bytes)?;
            let encode_ns = start.elapsed().as_nanos();
            let sync = Instant::now();
            let submission = ctx.submit()?;
            ctx.wait(submission, Some(Duration::from_secs(30)))?;
            let bytes = ctx.map_readback(&ticket)?;
            let sync_ns = sync.elapsed().as_nanos();
            cancel.check()?;
            if bytes.len() != output_bytes as usize {
                return Err(color_error("color readback length"));
            }
            let mut results = Vec::with_capacity(n as usize);
            for (i, record) in bytes
                .as_chunks::<{ COLOR_RESULT_FLOATS * 4 }>()
                .0
                .iter()
                .enumerate()
            {
                if i.is_multiple_of(256) {
                    cancel.check()?;
                }
                let mut values = [0.0; COLOR_RESULT_FLOATS];
                for (j, chunk) in record.as_chunks::<4>().0.iter().enumerate() {
                    values[j] = f32::from_le_bytes(*chunk);
                }
                results.push(decode_color_result(&values)?);
            }
            cancel.check()?;
            Ok((
                results,
                ViewColorMetrics {
                    host_peak_bound_bytes: host_peak,
                    gpu_peak_bound_bytes: gpu_peak,
                    dispatch_count: 1,
                    encode_ns,
                    sync_ns,
                },
            ))
        })();
        if result.is_err() {
            ctx.abandon_unsubmitted_pending();
        }
        result
    }
}
fn label(kind: &str, name: &str) -> ResourceLabel {
    ResourceLabel::parse(&format!("spirula:render:{kind}:{name}")).expect("label")
}

pub fn view_color_bounds(n: u32) -> Result<(u64, u64, u64, u64), DomainError> {
    let input = u64::from(n) * 528;
    let output = u64::from(n) * 516;
    // Packed input + upload copy + readback + decoded outputs + shader strings.
    let host = 2 * input + 2 * output + 2 * WGSL.len() as u64 + 8192;
    let gpu = 2 * input + 2 * output + 4096;
    Ok((input, output, host, gpu))
}
