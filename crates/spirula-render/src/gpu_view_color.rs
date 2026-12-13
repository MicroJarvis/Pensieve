//! Bounded real GPU execution of the native fp32 SH/SB color kernel.
use crate::gpu_raster_vjp::DeviceRasterGradients;
use crate::gpu_tiles::ProjectionRows;
use crate::view_color::{
    COLOR_RESULT_FLOATS, MAX_COLOR_ROW_FLOATS, color_error, decode_color_result,
};
use crate::{DeviceModelRows, RasterVjpOutput, TileBins, ViewColorInput, ViewColorOutput};
use nalgebra::Vector3;
use spirula_core::{ActiveColorBasis, CancelToken, DomainError, ErrorCode};
use spirula_gpu::{
    BufferDesc, BufferHandle, BufferUsage, ComputePipelineDesc, GpuContext, ResourceLabel,
    SpecConstants,
};
use std::time::{Duration, Instant};

const WGSL: &str = include_str!("../shaders/view-color.wgsl");
const INPUT_HEADER_WORDS: usize = 12;
const OUTPUT_HEADER_WORDS: usize = COLOR_RESULT_FLOATS - MAX_COLOR_ROW_FLOATS;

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

pub struct EncodedViewColorChunk {
    output: BufferHandle,
    rows: u32,
    coefficient_words: usize,
}

impl EncodedViewColorChunk {
    /// Dense FP32 rows: RGB, DC gradient, direction gradient, then coefficients.
    pub fn output(&self) -> &BufferHandle {
        &self.output
    }

    pub fn rows(&self) -> u32 {
        self.rows
    }

    pub fn coefficient_words(&self) -> usize {
        self.coefficient_words
    }

    pub fn output_bytes(&self) -> u64 {
        u64::from(self.rows) * (OUTPUT_HEADER_WORDS + self.coefficient_words) as u64 * 4
    }
}

pub struct GpuViewColor;

#[derive(Clone, Copy)]
pub(crate) enum ResidentColorAdjoints<'a> {
    Host(&'a RasterVjpOutput),
    Device(&'a DeviceRasterGradients<'a>),
}

impl GpuViewColor {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_resident(
        ctx: &mut GpuContext,
        model: DeviceModelRows<'_>,
        basis: ActiveColorBasis,
        offset: Vector3<f32>,
        bins: &TileBins,
        colors: &mut [[f64; 3]],
        options: ViewColorOptions,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        let result = (|| {
            let output = Self::encode_resident(
                ctx,
                model,
                basis,
                offset,
                ProjectionRows::Host(&bins.projected),
                None,
                true,
                0..model.count,
                options,
                cancel,
            )?;
            let output_bytes = model.count as u64 * 12;
            let ticket = ctx.readback_buffer(&output, 0, output_bytes)?;
            cancel.check()?;
            let submitted = ctx.submit()?;
            ctx.wait(submitted, Some(Duration::from_secs(30)))?;
            let bytes = ctx.map_readback(&ticket)?;
            if bytes.len() as u64 != output_bytes || colors.len() != model.count {
                return Err(color_error("resident view color readback length mismatch"));
            }
            for (index, (color, bytes)) in
                colors.iter_mut().zip(bytes.as_chunks::<12>().0).enumerate()
            {
                if index.is_multiple_of(256) {
                    cancel.check()?;
                }
                for (target, value) in color.iter_mut().zip(bytes.as_chunks::<4>().0) {
                    let value = f32::from_le_bytes(*value);
                    if !value.is_finite() {
                        return Err(color_error("nonfinite resident view color"));
                    }
                    *target = f64::from(value);
                }
            }
            Ok(())
        })();
        if result.is_err() {
            ctx.abandon_unsubmitted_pending();
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_resident_chunk(
        ctx: &mut GpuContext,
        model: DeviceModelRows<'_>,
        basis: ActiveColorBasis,
        offset: Vector3<f32>,
        projected: ProjectionRows<'_>,
        raster: ResidentColorAdjoints<'_>,
        range: std::ops::Range<usize>,
        options: ViewColorOptions,
        cancel: &CancelToken,
    ) -> Result<EncodedViewColorChunk, DomainError> {
        let rows = range.len() as u32;
        let output = Self::encode_resident(
            ctx,
            model,
            basis,
            offset,
            projected,
            Some(raster),
            false,
            range,
            options,
            cancel,
        )?;
        Ok(EncodedViewColorChunk {
            output,
            rows,
            coefficient_words: basis.stored().row_floats(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_resident_chunk(
        ctx: &mut GpuContext,
        model: DeviceModelRows<'_>,
        basis: ActiveColorBasis,
        offset: Vector3<f32>,
        projected: ProjectionRows<'_>,
        raster: &RasterVjpOutput,
        range: std::ops::Range<usize>,
        options: ViewColorOptions,
        cancel: &CancelToken,
    ) -> Result<Vec<ViewColorOutput>, DomainError> {
        let rows = range.len() as u32;
        let result = (|| {
            let output = Self::encode_resident(
                ctx,
                model,
                basis,
                offset,
                projected,
                Some(ResidentColorAdjoints::Host(raster)),
                true,
                range,
                options,
                cancel,
            )?;
            let chunk = EncodedViewColorChunk {
                output,
                rows,
                coefficient_words: basis.stored().row_floats(),
            };
            let ticket = ctx.readback_buffer(chunk.output(), 0, chunk.output_bytes())?;
            cancel.check()?;
            let submitted = ctx.submit()?;
            ctx.wait(submitted, Some(Duration::from_secs(30)))?;
            decode_chunk(&chunk, &ctx.map_readback(&ticket)?, cancel)
        })();
        if result.is_err() {
            ctx.abandon_unsubmitted_pending();
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_resident(
        ctx: &mut GpuContext,
        model: DeviceModelRows<'_>,
        basis: ActiveColorBasis,
        offset: Vector3<f32>,
        projected: ProjectionRows<'_>,
        raster: Option<ResidentColorAdjoints<'_>>,
        readback: bool,
        range: std::ops::Range<usize>,
        options: ViewColorOptions,
        cancel: &CancelToken,
    ) -> Result<BufferHandle, DomainError> {
        cancel.check()?;
        let count = range.len() as u64;
        let coefficients = basis.stored().row_floats();
        let device_raster = match raster {
            Some(ResidentColorAdjoints::Device(raster)) => {
                if raster.request().count() != model.count {
                    return Err(color_error(
                        "resident view color raster source range differs",
                    ));
                }
                Some(raster.binding(ctx)?)
            }
            _ => None,
        };
        if count == 0
            || range.end > model.count
            || projected.len() != model.count
            || matches!(raster, Some(ResidentColorAdjoints::Host(raster)) if raster.gradients.len() != model.count)
        {
            return Err(color_error("resident view color shape mismatch"));
        }
        let device_projection = match projected {
            ProjectionRows::Resident(buffer, rows) => Some((buffer, rows as u64 * 4)),
            _ => None,
        };
        let slots = match raster {
            Some(ResidentColorAdjoints::Device(raster)) => raster.slots(),
            _ => None,
        };
        if slots.is_some() && device_projection.is_none() {
            return Err(color_error("compact raster requires device projection"));
        }
        let metadata_bytes = if device_projection.is_some() {
            if matches!(raster, Some(ResidentColorAdjoints::Host(_))) {
                count * 12
            } else {
                0
            }
        } else {
            32 + if device_raster.is_some() {
                count.div_ceil(32) * 4
            } else {
                count * if raster.is_some() { 16 } else { 4 }
            }
        };
        let params_size = if device_projection.is_some() { 48 } else { 16 };
        let output_bytes = if raster.is_some() {
            resident_view_gradient_bytes(count, coefficients)
        } else {
            resident_view_rgb_bytes(count)
        };
        let decode_bytes = if raster.is_some() {
            count * std::mem::size_of::<ViewColorOutput>() as u64
        } else {
            0
        };
        let host_need = metadata_bytes.max((output_bytes + decode_bytes) * u64::from(readback))
            + 2 * WGSL.len() as u64
            + 8192;
        let output_desc = resident_view_output(output_bytes, raster.is_some());
        let output_capacity = ctx.migration_prepared_buffer_capacity(&output_desc);
        let gpu_need = 2 * params_size
            + metadata_bytes
            + ctx.training_buffer_capacity(metadata_bytes, BufferUsage::STORAGE_COPY)
            + output_capacity
            + output_bytes * u64::from(readback);
        let accounting = ctx.resource_accounting();
        if host_need > options.max_host_bytes
            || gpu_need > options.max_gpu_bytes
            || accounting.active_bytes().saturating_add(gpu_need)
                > accounting.budget_limit.unwrap_or(u64::MAX)
        {
            return Err(DomainError::try_new(
                ErrorCode::AllocationFailed,
                "resident view color exceeds staging budget",
            )
            .expect("message"));
        }
        let start = range.start as u32;
        let mut packed = Vec::with_capacity(metadata_bytes as usize);
        let header = [
            offset[0].to_bits(),
            offset[1].to_bits(),
            offset[2].to_bits(),
            basis.sh_degree(),
            basis.sb_lobes(),
            basis.sb_first_cell() as u32,
            0,
            0,
        ];
        if device_projection.is_none() {
            for value in header {
                packed.extend_from_slice(&value.to_le_bytes());
            }
        }
        let mut visibility = 0u32;
        for (row, index) in range
            .take(if metadata_bytes == 0 {
                0
            } else {
                count as usize
            })
            .enumerate()
        {
            if index.is_multiple_of(256) {
                cancel.check()?;
            }
            if device_projection.is_some() {
                let Some(ResidentColorAdjoints::Host(raster)) = raster else {
                    unreachable!("projected host raster color metadata");
                };
                for value in raster.gradients[index].color {
                    packed.extend_from_slice(&(value as f32).to_le_bytes());
                }
                continue;
            }
            let visible = projected.radius(index).is_some();
            if device_raster.is_some() {
                visibility |= u32::from(visible) << (row % 32);
                if row % 32 == 31 || row + 1 == count as usize {
                    packed.extend_from_slice(&visibility.to_le_bytes());
                    visibility = 0;
                }
                continue;
            }
            packed.extend_from_slice(&u32::from(visible).to_le_bytes());
            if let Some(ResidentColorAdjoints::Host(raster)) = raster {
                for value in raster.gradients[index].color {
                    let value = if visible { value as f32 } else { 0.0 };
                    if !value.is_finite() {
                        return Err(color_error("raster color gradient exceeds fp32"));
                    }
                    packed.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
        let pipeline = ctx.obtain_compute_pipeline(ComputePipelineDesc {
            source: WGSL.to_owned(),
            entry_point: match (
                device_projection.is_some(),
                raster.is_some(),
                device_raster.is_some(),
            ) {
                (true, false, _) => "view_color_projected",
                (true, true, _) if slots.is_some() => "view_color_compact_raster",
                (true, true, _) => "view_color_projected_raster",
                (false, _, true) => "view_color_device_raster",
                (false, _, false) => "view_color_resident",
            }
            .to_owned(),
            spec: SpecConstants::empty(),
            bind_layout_version: 1,
            label: label("pipeline", "view-color-resident"),
        })?;
        let params = ctx.create_training_buffer(BufferDesc {
            label: label("buffer", "view-color-resident-params"),
            size: params_size,
            usage: BufferUsage::UNIFORM_UPLOAD,
        })?;
        let metadata = (metadata_bytes != 0)
            .then(|| {
                ctx.create_training_buffer(BufferDesc {
                    label: label("buffer", "view-color-resident-metadata"),
                    size: metadata_bytes,
                    usage: BufferUsage::STORAGE_COPY,
                })
            })
            .transpose()?;
        let output = ctx.create_migration_prepared_buffer(output_desc)?;
        let params_bytes = [
            count as u32,
            coefficients as u32,
            start,
            u32::from(if device_projection.is_some() {
                device_raster.is_some()
            } else {
                raster.is_some()
            }) | if model.split_color {
                (model.count as u32) << 1
            } else {
                0
            },
        ]
        .map(u32::to_le_bytes);
        if device_projection.is_some() {
            let [x, y, z, degree, lobes, base, ..] = header;
            let extra = [x, y, z, 0, degree, lobes, base, 0].map(u32::to_le_bytes);
            let mut bytes = [0u8; 48];
            bytes[..16].copy_from_slice(params_bytes.as_flattened());
            bytes[16..].copy_from_slice(extra.as_flattened());
            ctx.upload_buffer(&params, 0, &bytes)?;
        } else {
            ctx.upload_buffer(&params, 0, params_bytes.as_flattened())?;
        }
        let metadata = metadata
            .as_ref()
            .map(|buffer| {
                ctx.upload_buffer(buffer, 0, &packed)?;
                Ok::<_, DomainError>((buffer, metadata_bytes))
            })
            .transpose()?;
        let projected_host_raster = device_projection.and(metadata);
        let visibility = device_projection
            .or(metadata)
            .expect("resident color visibility");
        cancel.check()?;
        if let Some(raster) = device_raster.or(projected_host_raster) {
            ctx.dispatch_view_color_device_raster(
                &pipeline,
                &params,
                (model.buffer, model.bytes),
                (&output, output_bytes),
                visibility,
                raster,
                slots,
                count as u32,
            )?;
        } else {
            ctx.dispatch_resident_render(
                &pipeline,
                &params,
                (model.buffer, model.bytes),
                (&output, output_bytes),
                visibility,
                count as u32,
            )?;
        }
        Ok(output)
    }

    /// None is an explicitly culled row and produces exact all-zero output.
    /// Caller-owned inputs and any other retained model/state are excluded
    /// from these operation-local bounds; the native orchestration adds them.
    /// Inputs are taken by value so the descriptor array can be released after
    /// packing and before the readback/decode host peak.
    pub fn run(
        ctx: &mut GpuContext,
        inputs: Vec<Option<ViewColorInput<'_>>>,
        options: ViewColorOptions,
        cancel: &CancelToken,
    ) -> Result<(Vec<ViewColorOutput>, ViewColorMetrics), DomainError> {
        cancel.check()?;
        let pending = ctx.pending_resource_counts();
        if pending.commands != 0
            || pending.buffers != 0
            || pending.textures != 0
            || pending.stagings != 0
        {
            return Err(color_error("color requires an empty unsubmitted queue"));
        }
        let result = (|| {
            let (encoded, mut metrics) = Self::encode(ctx, inputs, None, options, cancel)?;
            let started = Instant::now();
            let output_bytes = encoded.output_bytes();
            let ticket = ctx.readback_buffer(encoded.output(), 0, output_bytes)?;
            metrics.encode_ns += started.elapsed().as_nanos();
            let sync = Instant::now();
            let submission = ctx.submit()?;
            ctx.wait(submission, Some(Duration::from_secs(30)))?;
            let bytes = ctx.map_readback(&ticket)?;
            metrics.sync_ns = sync.elapsed().as_nanos();
            Ok((decode_chunk(&encoded, &bytes, cancel)?, metrics))
        })();
        if result.is_err() {
            ctx.abandon_unsubmitted_pending();
        }
        result
    }

    /// Queues a fixed-width chunk without submitting, waiting or reading it back.
    /// The caller owns the pending batch and must abandon it on an encode error.
    /// Already queued resources count against the context's live device budget.
    pub fn encode_chunk(
        ctx: &mut GpuContext,
        inputs: Vec<Option<ViewColorInput<'_>>>,
        coefficient_words: usize,
        options: ViewColorOptions,
        cancel: &CancelToken,
    ) -> Result<EncodedViewColorChunk, DomainError> {
        Self::encode(ctx, inputs, Some(coefficient_words), options, cancel).map(|(chunk, _)| chunk)
    }

    fn encode(
        ctx: &mut GpuContext,
        inputs: Vec<Option<ViewColorInput<'_>>>,
        fixed_words: Option<usize>,
        options: ViewColorOptions,
        cancel: &CancelToken,
    ) -> Result<(EncodedViewColorChunk, ViewColorMetrics), DomainError> {
        cancel.check()?;
        let n = u32::try_from(inputs.len()).map_err(|_| color_error("color count exceeds u32"))?;
        if n == 0 || n > u32::MAX / (INPUT_HEADER_WORDS + MAX_COLOR_ROW_FLOATS) as u32 {
            return Err(color_error(
                "color count must fit nonempty u32 word addressing",
            ));
        }
        let mut row_words = fixed_words.unwrap_or(0);
        if row_words > MAX_COLOR_ROW_FLOATS {
            return Err(color_error("color coefficient stride exceeds shader limit"));
        }
        for (i, input) in inputs.iter().enumerate() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            if let Some(input) = input {
                input.validate()?;
                if fixed_words.is_some_and(|words| words != input.row.len()) {
                    return Err(color_error(
                        "color row differs from fixed coefficient stride",
                    ));
                }
                row_words = row_words.max(input.row.len());
            }
        }
        let input_words = INPUT_HEADER_WORDS + row_words;
        let (input_bytes, output_bytes, mut host_peak, mut gpu_peak) =
            view_color_row_bounds(n, row_words);
        if fixed_words.is_some() {
            host_peak = input_bytes + 2 * WGSL.len() as u64 + 8192;
            gpu_peak -= output_bytes;
        }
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
        let accounting = ctx.resource_accounting();
        if gpu_peak > options.max_gpu_bytes
            || accounting
                .active_bytes()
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
            || input_bytes > limits.max_buffer_size
            || output_bytes > limits.max_buffer_size
            || n.div_ceil(64) > limits.max_compute_workgroups_per_dimension
        {
            return Err(color_error("view color launch exceeds device limits"));
        }
        let mut packed = vec![0u8; input_bytes as usize];
        for (i, input) in inputs.iter().enumerate() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            let mut row = [0.0f32; INPUT_HEADER_WORDS + MAX_COLOR_ROW_FLOATS];
            if let Some(input) = input {
                row[0] = input.basis.sh_degree() as f32;
                row[1] = input.basis.sb_lobes() as f32;
                row[2] = input.basis.sb_first_cell() as f32;
                row[3..6].copy_from_slice(input.direction.as_slice());
                row[6..9].copy_from_slice(input.dc.as_slice());
                row[9..12].copy_from_slice(input.upstream.as_slice());
                row[INPUT_HEADER_WORDS..INPUT_HEADER_WORDS + input.row.len()]
                    .copy_from_slice(input.row);
            } else {
                row[0] = -1.0;
            }
            let start = input_words * 4 * i;
            for (word, value) in packed[start..start + input_words * 4]
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(row)
            {
                *word = value.to_le_bytes();
            }
        }
        drop(inputs);
        let start = Instant::now();
        let pipeline = ctx.obtain_compute_pipeline(ComputePipelineDesc {
            source: WGSL.to_owned(),
            entry_point: "view_color".to_owned(),
            spec: SpecConstants::empty(),
            bind_layout_version: 1,
            label: label("pipeline", "view-color"),
        })?;
        let params = ctx.create_training_buffer(BufferDesc {
            label: label("buffer", "view-color-params"),
            size: 16,
            usage: BufferUsage::UNIFORM_UPLOAD,
        })?;
        let input = ctx.create_training_buffer(BufferDesc {
            label: label("buffer", "view-color-input"),
            size: input_bytes,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        let output = ctx.create_training_buffer(BufferDesc {
            label: label("buffer", "view-color-output"),
            size: output_bytes,
            usage: BufferUsage::STORAGE_COPY,
        })?;
        let mut param_bytes = [0u8; 16];
        param_bytes[..4].copy_from_slice(&n.to_le_bytes());
        param_bytes[4..8].copy_from_slice(&(row_words as u32).to_le_bytes());
        ctx.upload_buffer(&params, 0, &param_bytes)?;
        ctx.upload_buffer(&input, 0, &packed)?;
        drop(packed);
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
        Ok((
            EncodedViewColorChunk {
                output,
                rows: n,
                coefficient_words: row_words,
            },
            ViewColorMetrics {
                host_peak_bound_bytes: host_peak,
                gpu_peak_bound_bytes: gpu_peak,
                dispatch_count: 1,
                encode_ns: start.elapsed().as_nanos(),
                sync_ns: 0,
            },
        ))
    }
}
fn decode_chunk(
    encoded: &EncodedViewColorChunk,
    bytes: &[u8],
    cancel: &CancelToken,
) -> Result<Vec<ViewColorOutput>, DomainError> {
    cancel.check()?;
    if bytes.len() != encoded.output_bytes() as usize {
        return Err(color_error("color readback length"));
    }
    let mut results = Vec::with_capacity(encoded.rows() as usize);
    let output_words = OUTPUT_HEADER_WORDS + encoded.coefficient_words();
    for (row, record) in bytes.chunks_exact(output_words * 4).enumerate() {
        if row.is_multiple_of(256) {
            cancel.check()?;
        }
        let mut values = [0.0; COLOR_RESULT_FLOATS];
        for (value, word) in values.iter_mut().zip(record.as_chunks::<4>().0) {
            *value = f32::from_le_bytes(*word);
        }
        results.push(decode_color_result(&values)?);
    }
    cancel.check()?;
    Ok(results)
}
fn resident_view_rgb_bytes(rows: u64) -> u64 {
    rows * 12
}

pub(crate) fn resident_view_gradient_bytes(rows: u64, coefficients: usize) -> u64 {
    rows * (9 + coefficients) as u64 * 4
}

fn resident_view_output(bytes: u64, gradients: bool) -> BufferDesc {
    BufferDesc {
        label: label(
            "buffer",
            if gradients {
                "view-color-resident-gradient"
            } else {
                "view-color-resident-output"
            },
        ),
        size: bytes,
        usage: BufferUsage::STORAGE_COPY,
    }
}

pub(crate) fn resident_growth_view_colors(
    ctx: &GpuContext,
    count: u32,
    coefficients: usize,
) -> Result<[Option<BufferDesc>; 2], DomainError> {
    let count = u64::from(count);
    let rgb = resident_view_output(resident_view_rgb_bytes(count), false);
    let gradients = resident_view_output(resident_view_gradient_bytes(count, coefficients), true);
    let limits = ctx
        .report()
        .ok_or_else(|| color_error("missing resident device report"))?
        .device_limits;
    let full_gradient_fits = gradients.size
        <= limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size)
        && count.div_ceil(64) <= u64::from(limits.max_compute_workgroups_per_dimension);
    Ok([Some(rgb), full_gradient_fits.then_some(gradients)])
}

fn label(kind: &str, name: &str) -> ResourceLabel {
    ResourceLabel::parse(&format!("spirula:render:{kind}:{name}")).expect("label")
}

pub fn view_color_bounds(n: u32) -> Result<(u64, u64, u64, u64), DomainError> {
    Ok(view_color_row_bounds(n, MAX_COLOR_ROW_FLOATS))
}

fn view_color_row_bounds(n: u32, row_words: usize) -> (u64, u64, u64, u64) {
    let input = u64::from(n) * (INPUT_HEADER_WORDS + row_words) as u64 * 4;
    let output = u64::from(n) * (OUTPUT_HEADER_WORDS + row_words) as u64 * 4;
    // Host stages: packed input is dropped after upload; readback + decoded
    // outputs follow. Peak is max(packed, readback+decoded) plus shader text.
    // Upload staging is device-accounted (gpu peak).
    let host = input
        .max(output + u64::from(n) * COLOR_RESULT_FLOATS as u64 * 4)
        .saturating_add(2 * WGSL.len() as u64)
        .saturating_add(8192);
    let gpu = 2 * input + 2 * output + 4096;
    (input, output, host, gpu)
}
