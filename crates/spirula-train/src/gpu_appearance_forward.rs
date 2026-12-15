use crate::formal_native_admission::NativeBackgroundPattern;
use crate::{NativeDefaultAppearance, NativeImageStorageKind};
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode};
use spirula_gpu::{
    BufferDesc, BufferHandle, BufferUsage, ComputePipelineDesc, GpuContext, ResourceLabel,
    SpecConstants,
};
use std::time::Duration;

const SHADER: &str = include_str!("../shaders/native-appearance-forward.wgsl");
const PARAM_BYTES: u64 = 112;
const STATUS_BYTES: u64 = 16;
const FLAGS_RAW16: u32 = 1;
const FLAGS_PPISP: u32 = 2;
const FLAGS_GRID: u32 = 4;
const FLAGS_BLEND: u32 = 8;
const FLAGS_ENCODE: u32 = 16;
const FLAGS_LINEAR: u32 = 32;
const FLAGS_PPISP_AFTER_ENCODE: u32 = 64;
const FLAGS_ROUND_PRE_GRID: u32 = 128;
const FLAGS_PIXEL_BACKGROUND: u32 = 256;
const FLAGS_DEVICE_RASTER: u32 = 512;

fn error(code: ErrorCode, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("appearance error")
        .with_context(ContextKey::Field, "appearance_gpu")
        .expect("appearance field")
}

fn label(kind: &str, name: &str) -> ResourceLabel {
    ResourceLabel::parse(&format!("spirula:train:{kind}:appearance-{name}"))
        .expect("appearance resource label")
}

struct DisplayEncode {
    matrix: [[f32; 3]; 3],
    linear_input: bool,
    ppisp_after_encode: bool,
}

#[derive(Clone, Copy)]
pub(crate) enum AppearanceBackground {
    Clear,
    Constant([f32; 3]),
    Pattern(NativeBackgroundPattern),
}

impl AppearanceBackground {
    pub(crate) fn rgb_at(self, index: usize) -> [f32; 3] {
        match self {
            Self::Clear => [0.0; 3],
            Self::Constant(rgb) => rgb,
            Self::Pattern(pattern) => pattern.rgb_at(index),
        }
    }
}

#[derive(Clone, Copy)]
enum FrameSource<'a> {
    Composite(&'a spirula_render::CompositeImage, AppearanceBackground),
    Device(
        &'a spirula_render::DeviceCompositeImage,
        AppearanceBackground,
        Option<&'a DeviceAppearance>,
    ),
    #[cfg(test)]
    Rgb(&'a [[f32; 3]], Option<([f32; 3], &'a [f32])>),
}

impl FrameSource<'_> {
    fn len(self) -> usize {
        match self {
            Self::Composite(image, _) => image.pixels.len(),
            Self::Device(image, ..) => {
                let (width, height) = image.extent();
                width as usize * height as usize
            }
            #[cfg(test)]
            Self::Rgb(rgb, _) => rgb.len(),
        }
    }

    fn background(self) -> AppearanceBackground {
        match self {
            Self::Composite(_, background) | Self::Device(_, background, _) => background,
            #[cfg(test)]
            Self::Rgb(_, background) => background
                .map_or(AppearanceBackground::Clear, |(rgb, _)| {
                    AppearanceBackground::Constant(rgb)
                }),
        }
    }

    fn pixel_at(self, index: usize) -> ([f32; 3], f32) {
        match self {
            Self::Composite(image, _) => {
                let pixel = &image.pixels[index];
                (
                    pixel.rgb.map(|value| value as f32),
                    pixel.transmittance as f32,
                )
            }
            Self::Device(..) => unreachable!("device raster is already packed"),
            #[cfg(test)]
            Self::Rgb(rgb, background) => (
                rgb[index],
                background.map_or(0.0, |(_, values)| values[index]),
            ),
        }
    }
}

struct ForwardInput<'a> {
    extent: (u32, u32),
    source: FrameSource<'a>,
    display: Option<DisplayEncode>,
    appearance: &'a NativeDefaultAppearance,
    ppisp_slot: usize,
    grid_slot: usize,
    raw16: bool,
    round_pre_grid: bool,
    save_pre_grid: bool,
}

struct ForwardLayout {
    count: u32,
    source_bytes: u64,
    table_bytes: u64,
    rgb_bytes: u64,
    pre_offset: u64,
    corrected_offset: u64,
    output_bytes: u64,
    grid_base: u32,
    stride: u32,
    grid_shards: u32,
    overexposure_scale: f32,
}

impl ForwardLayout {
    fn new(input: &ForwardInput<'_>) -> Result<Self, DomainError> {
        let (width, height) = input.extent;
        let count = width
            .checked_mul(height)
            .filter(|count| *count > 0 && *count <= u32::MAX / 12)
            .ok_or_else(|| error(ErrorCode::InvalidArgument, "appearance extent exceeds ABI"))?;
        let layout = input.appearance.layout();
        if input.source.len() != count as usize
            || input.ppisp_slot >= layout.ncam
            || input.grid_slot >= layout.ncam
        {
            return Err(error(
                ErrorCode::InvalidArgument,
                "appearance input extent or camera slot mismatch",
            ));
        }
        let stride = match (input.source, input.source.background()) {
            (FrameSource::Device(image, ..), background) => {
                if image.extent() != input.extent
                    || matches!(background, AppearanceBackground::Pattern(_))
                {
                    return Err(error(
                        ErrorCode::InvalidArgument,
                        "device raster extent or background is unsupported",
                    ));
                }
                8
            }
            (_, AppearanceBackground::Clear) => 3,
            (_, AppearanceBackground::Constant(_)) => 4,
            (_, AppearanceBackground::Pattern(_)) => 7,
        };
        let source_bytes = u64::from(count) * u64::from(stride) * 4;
        let raw_bytes = u64::from(count.div_ceil(2)) * 12 * u64::from(input.raw16);
        let rgb_bytes = u64::from(count) * 12;
        let pre_offset = STATUS_BYTES + raw_bytes;
        let corrected_offset = pre_offset + rgb_bytes * u64::from(input.save_pre_grid);
        let is_grid = input.appearance.rgb_grid_enabled();
        let is_ppisp = input.appearance.ppisp_enabled();
        let grid_values = if is_grid {
            layout.layers * layout.grid_h * layout.grid_w * 9
        } else {
            0
        };
        let grid_base = if is_ppisp { 9 } else { 0 };
        let table_bytes = (grid_values + grid_base as usize).max(1) as u64 * 4;
        Ok(Self {
            count,
            source_bytes,
            table_bytes,
            rgb_bytes,
            pre_offset,
            corrected_offset,
            output_bytes: corrected_offset + rgb_bytes,
            grid_base,
            stride,
            grid_shards: 0,
            overexposure_scale: 0.0,
        })
    }

    // Start with Replay. Save adds one RGB image before all adjoint outputs.
    fn try_save_grid(
        &mut self,
        backward: &mut VjpLayout,
        read_bytes: u64,
        remaining: u64,
        binding_limit: u64,
    ) {
        let extra = self.rgb_bytes;
        let scratch = backward.grid_bytes * u64::from(self.grid_shards);
        if self.output_bytes + extra <= binding_limit
            && self.peak_bytes(read_bytes) + extra + scratch <= remaining
        {
            self.corrected_offset += extra;
            self.output_bytes += extra;
            backward.ppisp_offset += extra;
        }
    }

    fn peak_bytes(&self, read_bytes: u64) -> u64 {
        2 * (PARAM_BYTES
            + self.source_bytes * u64::from(self.stride != 8)
            + self.table_bytes
            + STATUS_BYTES)
            + self.output_bytes
            + read_bytes
    }
}

struct ForwardBuffers {
    params: BufferHandle,
    source: BufferHandle,
    output: BufferHandle,
    table: BufferHandle,
}

#[derive(Clone, Copy)]
pub(crate) enum AppearanceVjpPolicy {
    Auto,
    Save,
    Replay,
}

#[derive(Clone, Copy)]
struct VjpOptions {
    policy: AppearanceVjpPolicy,
    grid_shards: u32,
    overexposure_weight: f32,
}

struct VjpLayout {
    grid_bytes: u64,
    pixel_bytes: u64,
    ppisp_offset: u64,
}

impl VjpLayout {
    fn extend(layout: &mut ForwardLayout, input: &ForwardInput<'_>, options: VjpOptions) -> Self {
        let grid_bytes = if input.appearance.rgb_grid_enabled() {
            layout.table_bytes - u64::from(layout.grid_base) * 4
        } else {
            0
        };
        let pixel_bytes = u64::from(layout.count) * 16;
        let ppisp_offset =
            layout.corrected_offset + pixel_bytes + u64::from(layout.count.div_ceil(64)) * 40 + 40;
        layout.output_bytes = ppisp_offset + 36;
        layout.grid_shards = options.grid_shards;
        layout.overexposure_scale =
            (2.0 * f64::from(options.overexposure_weight) / (3.0 * f64::from(layout.count))) as f32;
        Self {
            grid_bytes,
            pixel_bytes,
            ppisp_offset,
        }
    }
}

pub(crate) struct AppearanceVjpFrame {
    append_to_step: bool,
    buffers: ForwardBuffers,
    forward: ForwardLayout,
    adjoint: VjpLayout,
    slot: usize,
    grid_slot: usize,
    ppisp: bool,
    grid_kernel: &'static str,
    #[cfg(test)]
    pub(crate) fault: Option<TestAppearanceFault>,
}

pub(crate) struct AppearanceForwardFrame {
    pub(crate) corrected: Vec<[f32; 3]>,
    pub(crate) adjoint: Option<AppearanceVjpFrame>,
}

mod optimizer;
pub(crate) use optimizer::DeviceAppearance;

pub(crate) struct PendingAppearance {
    publication: BufferHandle,
    bytes: u64,
    slot: usize,
    grid_slot: usize,
    #[cfg(test)]
    pub(crate) invalid_q1_status: bool,
    #[cfg(test)]
    pub(crate) cancel_candidate: bool,
}

impl AppearanceVjpFrame {
    pub(crate) fn loss_render(
        &self,
        extent: (u32, u32),
    ) -> crate::gpu_pixel_adjoint::LossRender<'_> {
        crate::gpu_pixel_adjoint::LossRender::Appearance {
            buffer: &self.buffers.output,
            extent,
            size: self.forward.output_bytes,
            offset_words: (self.forward.corrected_offset / 4) as u32,
            defer_validation: self.append_to_step,
        }
    }
}

impl ForwardBuffers {
    fn pipeline(
        ctx: &mut GpuContext,
        entry: &str,
    ) -> Result<spirula_gpu::ComputePipelineHandle, DomainError> {
        Self::pipeline_with_spec(ctx, entry, SpecConstants::empty())
    }

    fn pipeline_with_spec(
        ctx: &mut GpuContext,
        entry: &str,
        spec: SpecConstants,
    ) -> Result<spirula_gpu::ComputePipelineHandle, DomainError> {
        let pipeline_label = entry.replace('_', "-");
        ctx.obtain_compute_pipeline(ComputePipelineDesc {
            source: SHADER.to_owned(),
            entry_point: entry.to_owned(),
            spec,
            bind_layout_version: 1,
            label: label("pipeline", &pipeline_label),
        })
    }

    fn dispatch(
        &self,
        ctx: &mut GpuContext,
        layout: &ForwardLayout,
        entry: &str,
        invocations: u32,
    ) -> Result<(), DomainError> {
        let pipeline = Self::pipeline(ctx, entry)?;
        ctx.dispatch_resident_render(
            &pipeline,
            &self.params,
            (&self.source, layout.source_bytes),
            (&self.output, layout.output_bytes),
            (&self.table, layout.table_bytes),
            invocations,
        )
    }

    fn dispatch_grid(
        &self,
        ctx: &mut GpuContext,
        layout: &ForwardLayout,
        grid: (&BufferHandle, u64),
        entry: &str,
        count: u32,
    ) -> Result<(), DomainError> {
        let pipeline = Self::pipeline(ctx, entry)?;
        ctx.dispatch_native_appearance_grid_vjp(
            &pipeline,
            &self.params,
            [
                (&self.source, layout.source_bytes),
                (&self.output, layout.output_bytes),
                (&self.table, layout.table_bytes),
                grid,
            ],
            count,
        )
    }
}

// No device has passed the three matched-workload rounds required by C11.
const GRID_VJP_16_DEFAULT_APPROVED: bool = false;

fn grid_entry(
    request: Option<&str>,
    measured_metal: bool,
    supports: impl Fn(u32) -> bool,
) -> &'static str {
    match request {
        None if measured_metal && supports(16) => "grid_vjp_16",
        Some("16") if supports(16) => "grid_vjp_16",
        Some("8") if supports(8) => "grid_vjp_8",
        _ => "grid_vjp_pixels",
    }
}

fn allocate(
    ctx: &mut GpuContext,
    name: &str,
    size: u64,
    usage: BufferUsage,
) -> Result<BufferHandle, DomainError> {
    ctx.create_training_buffer(BufferDesc {
        label: label("buffer", name),
        size,
        usage,
    })
}

fn stage(
    ctx: &mut GpuContext,
    input: &ForwardInput<'_>,
    layout: &ForwardLayout,
    cancel: &CancelToken,
) -> Result<ForwardBuffers, DomainError> {
    let flags = [
        (input.raw16, FLAGS_RAW16),
        (input.appearance.ppisp_enabled(), FLAGS_PPISP),
        (input.appearance.rgb_grid_enabled(), FLAGS_GRID),
        (
            !matches!(input.source.background(), AppearanceBackground::Clear),
            FLAGS_BLEND,
        ),
        (layout.stride == 7, FLAGS_PIXEL_BACKGROUND),
        (layout.stride == 8, FLAGS_DEVICE_RASTER),
        (input.display.is_some(), FLAGS_ENCODE),
        (
            input
                .display
                .as_ref()
                .is_some_and(|display| display.linear_input),
            FLAGS_LINEAR,
        ),
        (
            input
                .display
                .as_ref()
                .is_some_and(|display| display.ppisp_after_encode),
            FLAGS_PPISP_AFTER_ENCODE,
        ),
        (input.round_pre_grid, FLAGS_ROUND_PRE_GRID),
    ]
    .into_iter()
    .filter_map(|(enabled, flag)| enabled.then_some(flag))
    .sum();
    let app_layout = input.appearance.layout();
    let mut uniforms = [0; PARAM_BYTES as usize];
    let words = [
        input.extent.0,
        input.extent.1,
        layout.count,
        flags,
        app_layout.grid_w as u32,
        app_layout.grid_h as u32,
        app_layout.layers as u32,
        layout.grid_shards,
        (layout.corrected_offset / 4) as u32,
        if layout.corrected_offset != layout.pre_offset {
            (layout.pre_offset / 4) as u32
        } else {
            0
        },
        layout.grid_base,
        layout.stride,
    ]
    .map(u32::to_le_bytes);
    uniforms[..48].copy_from_slice(words.as_flattened());
    let background = input.source.background();
    if let AppearanceBackground::Constant(color) = background {
        uniforms[48..60].copy_from_slice(color.map(f32::to_le_bytes).as_flattened());
    }
    uniforms[60..64].copy_from_slice(&layout.overexposure_scale.to_le_bytes());
    if let Some(display) = &input.display {
        for (index, row) in display.matrix.iter().enumerate() {
            uniforms[64 + index * 16..76 + index * 16]
                .copy_from_slice(row.map(f32::to_le_bytes).as_flattened());
        }
    }
    let params = allocate(ctx, "params", PARAM_BYTES, BufferUsage::UNIFORM_UPLOAD)?;
    let source = match input.source {
        FrameSource::Device(image, ..) => image.buffer().clone(),
        _ => allocate(
            ctx,
            "source",
            layout.source_bytes,
            BufferUsage::STORAGE_COPY,
        )?,
    };
    let output = allocate(
        ctx,
        "output",
        layout.output_bytes,
        BufferUsage::STORAGE_COPY,
    )?;
    let table = allocate(ctx, "table", layout.table_bytes, BufferUsage::STORAGE_COPY)?;
    ctx.upload_buffer(&params, 0, &uniforms)?;
    ctx.upload_buffer(
        &output,
        0,
        [u32::MAX, u32::MAX, 0, 0]
            .map(u32::to_le_bytes)
            .as_flattened(),
    )?;
    if !matches!(input.source, FrameSource::Device(..)) {
        let mut source_data = bytes(layout.source_bytes)?;
        for index in 0..layout.count as usize {
            if index.is_multiple_of(1024) {
                cancel.check()?;
            }
            let (rgb, transmittance) = input.source.pixel_at(index);
            source_data.extend_from_slice(rgb.map(f32::to_le_bytes).as_flattened());
            if layout.stride > 3 {
                source_data.extend_from_slice(&transmittance.to_le_bytes());
            }
            if layout.stride == 7 {
                source_data.extend_from_slice(
                    background
                        .rgb_at(index)
                        .map(f32::to_le_bytes)
                        .as_flattened(),
                );
            }
        }
        ctx.upload_buffer(&source, 0, &source_data)?;
    }
    if let FrameSource::Device(_, _, Some(state)) = input.source {
        state.copy_table(ctx, &table, input)?;
        return Ok(ForwardBuffers {
            params,
            source,
            output,
            table,
        });
    }
    let mut table_data = bytes(layout.table_bytes)?;
    if input.appearance.ppisp_enabled() {
        let base = input.ppisp_slot * 9;
        for value in &input.appearance.ppisp_params[base..base + 9] {
            table_data.extend_from_slice(&value.to_le_bytes());
        }
    }
    if input.appearance.rgb_grid_enabled() {
        let size = app_layout.layers * app_layout.grid_h * app_layout.grid_w * 9;
        let base = input.grid_slot * size;
        for value in &input.appearance.grid[base..base + size] {
            table_data.extend_from_slice(&value.to_le_bytes());
        }
    }
    if table_data.is_empty() {
        table_data.extend_from_slice(&[0; 4]);
    }
    ctx.upload_buffer(&table, 0, &table_data)?;
    Ok(ForwardBuffers {
        params,
        source,
        output,
        table,
    })
}

fn bytes(size: u64) -> Result<Vec<u8>, DomainError> {
    let mut data = Vec::new();
    data.try_reserve_exact(size as usize).map_err(|_| {
        error(
            ErrorCode::AllocationFailed,
            "appearance byte allocation failed",
        )
    })?;
    Ok(data)
}

fn committed_readback(
    ctx: &mut GpuContext,
    buffer: &BufferHandle,
    offset: u64,
    size: u64,
    cancel: &CancelToken,
) -> Result<Vec<u8>, DomainError> {
    let ticket = ctx.readback_buffer(buffer, offset, size)?;
    cancel.check()?;
    let submission = ctx.submit()?;
    ctx.wait(submission, Some(Duration::from_secs(30)))?;
    cancel.check()?;
    ctx.map_readback(&ticket)
}

fn word(data: &[u8], index: usize) -> u32 {
    u32::from_le_bytes(data.as_chunks::<4>().0[index])
}

fn validate_status(data: &[u8]) -> Result<(), DomainError> {
    let first = word(data, 0);
    if first != u32::MAX {
        let kind = match word(data, 2) {
            1 => "NaN",
            2 => "infinity",
            3 => "exceeds finite binary16 range",
            _ => {
                return Err(error(
                    ErrorCode::IntegrityMismatch,
                    "invalid GPU appearance status",
                ));
            }
        };
        let bits = word(data, 3);
        return Err(error(
            ErrorCode::ValueOutOfRange,
            format!(
                "appearance render[{}].{} {kind} (bits {bits:#010x})",
                first / 3,
                first % 3
            ),
        )
        .with_context(ContextKey::Actual, f32::from_bits(bits).to_string())
        .expect("appearance input value"));
    }
    let output_error = word(data, 1);
    if output_error != u32::MAX {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            format!(
                "appearance output[{}].{} out of range",
                output_error / 3,
                output_error % 3
            ),
        ));
    }
    Ok(())
}

fn decode_rgb(data: &[u8], cancel: &CancelToken) -> Result<Vec<[f32; 3]>, DomainError> {
    let mut rgb = Vec::new();
    rgb.try_reserve_exact(data.len() / 12).map_err(|_| {
        error(
            ErrorCode::AllocationFailed,
            "appearance RGB allocation failed",
        )
    })?;
    for (index, pixel) in data.as_chunks::<12>().0.iter().enumerate() {
        if index.is_multiple_of(1024) {
            cancel.check()?;
        }
        rgb.push(std::array::from_fn(|channel| {
            f32::from_bits(word(pixel, channel))
        }));
    }
    Ok(rgb)
}

pub(crate) struct AppearanceBridge<'a> {
    pub(crate) appearance: &'a NativeDefaultAppearance,
    pub(crate) image: &'a spirula_render::CompositeImage,
    pub(crate) background: AppearanceBackground,
    pub(crate) frame_index: usize,
    pub(crate) extent: (u32, u32),
    pub(crate) storage: NativeImageStorageKind,
    pub(crate) host_budget: u64,
    pub(crate) gpu_budget: u64,
    #[cfg(test)]
    pub(crate) fault: Option<TestAppearanceFault>,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub(crate) enum TestAppearanceFault {
    Observe,
    MissingGridBinding,
    Budget,
    Cancel,
    Lost,
    Submit,
    Timeout,
    Map,
    Pending,
    InvalidPublication,
    InvalidGradient,
    CancelCandidate,
}

#[cfg(test)]
fn inject_appearance_fault(
    ctx: &mut GpuContext,
    cancel: &CancelToken,
    fault: Option<TestAppearanceFault>,
) {
    match fault {
        Some(TestAppearanceFault::Cancel) => {
            cancel.request(spirula_core::CancelReason::User);
        }
        Some(TestAppearanceFault::Lost) => ctx.inject_lost("appearance before submit"),
        Some(TestAppearanceFault::Submit) => ctx.inject_next_submit_error(),
        Some(TestAppearanceFault::Timeout) => ctx.inject_next_wait_timeout(),
        Some(TestAppearanceFault::Map) => ctx.inject_next_map_deadline(),
        _ => {}
    }
}

#[cfg(test)]
pub(crate) fn try_appearance_bridge(
    ctx: &mut GpuContext,
    bridge: AppearanceBridge<'_>,
    cancel: &CancelToken,
) -> Result<Option<Vec<[f32; 3]>>, DomainError> {
    try_appearance_frame(ctx, bridge, None, cancel)
        .map(|result| result.map(|frame| frame.corrected))
}

pub(crate) fn try_appearance_frame(
    ctx: &mut GpuContext,
    bridge: AppearanceBridge<'_>,
    vjp: Option<(AppearanceVjpPolicy, f32)>,
    cancel: &CancelToken,
) -> Result<Option<AppearanceForwardFrame>, DomainError> {
    cancel.check()?;
    if vjp.is_some() && bridge.storage != NativeImageStorageKind::Fp16Packed {
        return Err(error(
            ErrorCode::UnimplementedOption,
            "appearance device VJP requires packed FP16 storage",
        ));
    }
    let vjp = vjp.map(|(policy, overexposure_weight)| VjpOptions {
        policy,
        overexposure_weight,
        grid_shards: 8,
    });
    let slot = bridge.appearance.slot_for_frame_index(bridge.frame_index)?;
    let input = ForwardInput {
        extent: bridge.extent,
        source: FrameSource::Composite(bridge.image, bridge.background),
        display: None,
        appearance: bridge.appearance,
        ppisp_slot: slot,
        grid_slot: slot,
        raw16: bridge.storage == NativeImageStorageKind::Fp16Packed,
        round_pre_grid: bridge.storage == NativeImageStorageKind::Fp16Packed,
        save_pre_grid: bridge.appearance.rgb_grid_enabled()
            && vjp.is_some_and(|options| matches!(options.policy, AppearanceVjpPolicy::Save)),
    };
    run_frame(
        ctx,
        &input,
        bridge.host_budget,
        bridge.gpu_budget,
        cancel,
        vjp,
        #[cfg(test)]
        bridge.fault,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn device_appearance_frame(
    ctx: &mut GpuContext,
    raster: (
        &spirula_render::DeviceCompositeImage,
        AppearanceBackground,
        Option<&DeviceAppearance>,
    ),
    appearance: &NativeDefaultAppearance,
    frame_index: usize,
    policy: (AppearanceVjpPolicy, f32),
    budgets: (u64, u64),
    append_to_step: bool,
    cancel: &CancelToken,
) -> Result<AppearanceVjpFrame, DomainError> {
    let (image, background, state) = raster;
    let (policy, overexposure_weight) = policy;
    let slot = appearance.slot_for_frame_index(frame_index)?;
    let input = ForwardInput {
        extent: image.extent(),
        source: FrameSource::Device(image, background, state),
        display: None,
        appearance,
        ppisp_slot: slot,
        grid_slot: slot,
        raw16: true,
        round_pre_grid: true,
        save_pre_grid: appearance.rgb_grid_enabled() && matches!(policy, AppearanceVjpPolicy::Save),
    };
    run_frame_inner(
        ctx,
        &input,
        budgets.0,
        budgets.1,
        cancel,
        Some(VjpOptions {
            policy,
            overexposure_weight,
            grid_shards: 8,
        }),
        append_to_step,
        #[cfg(test)]
        None,
    )?
    .and_then(|frame| frame.adjoint)
    .ok_or_else(|| {
        error(
            ErrorCode::IntegrityMismatch,
            "device appearance forward did not retain its adjoint",
        )
    })
}

#[cfg(test)]
fn run_bridge(
    ctx: &mut GpuContext,
    input: &ForwardInput<'_>,
    host_budget: u64,
    gpu_budget: u64,
    cancel: &CancelToken,
    #[cfg(test)] fault: Option<TestAppearanceFault>,
) -> Result<Option<Vec<[f32; 3]>>, DomainError> {
    run_frame(ctx, input, host_budget, gpu_budget, cancel, None, fault)
        .map(|result| result.map(|frame| frame.corrected))
}

fn run_frame(
    ctx: &mut GpuContext,
    input: &ForwardInput<'_>,
    host_budget: u64,
    gpu_budget: u64,
    cancel: &CancelToken,
    vjp: Option<VjpOptions>,
    #[cfg(test)] fault: Option<TestAppearanceFault>,
) -> Result<Option<AppearanceForwardFrame>, DomainError> {
    run_frame_inner(
        ctx,
        input,
        host_budget,
        gpu_budget,
        cancel,
        vjp,
        false,
        #[cfg(test)]
        fault,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_frame_inner(
    ctx: &mut GpuContext,
    input: &ForwardInput<'_>,
    host_budget: u64,
    gpu_budget: u64,
    cancel: &CancelToken,
    vjp: Option<VjpOptions>,
    append_to_step: bool,
    #[cfg(test)] fault: Option<TestAppearanceFault>,
) -> Result<Option<AppearanceForwardFrame>, DomainError> {
    cancel.check()?;
    let mut layout = ForwardLayout::new(input)?;
    let mut adjoint = vjp.map(|options| VjpLayout::extend(&mut layout, input, options));
    let pending = ctx.pending_resource_counts();
    if !append_to_step
        && (pending.commands != 0
            || pending.buffers != 0
            || pending.textures != 0
            || pending.stagings != 0)
    {
        if adjoint.is_some() {
            return Err(error(
                ErrorCode::InvalidState,
                "appearance device VJP requires an empty recording queue before forward",
            ));
        }
        return Ok(None);
    }
    ctx.poll_host_lost();
    ctx.device_handle()?;
    let Some(report) = ctx.report().filter(|_| ctx.backend_is_host()) else {
        if adjoint.is_some() {
            return Err(error(
                ErrorCode::NoAdapter,
                "appearance device VJP requires a GPU",
            ));
        }
        return Ok(None);
    };
    let limits = report.device_limits;
    #[cfg(test)]
    let limits = if matches!(fault, Some(TestAppearanceFault::MissingGridBinding)) {
        spirula_gpu::DeviceLimitsSnapshot {
            max_storage_buffers_per_shader_stage: 3,
            ..limits
        }
    } else {
        limits
    };
    let device_source = matches!(input.source, FrameSource::Device(..));
    let host_rgb_bytes = if device_source { 0 } else { layout.rgb_bytes };
    let read_bytes = STATUS_BYTES + host_rgb_bytes;
    let accounting = ctx.resource_accounting();
    let binding_limit = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size);
    if vjp.is_some_and(|options| matches!(options.policy, AppearanceVjpPolicy::Auto))
        && let Some(backward) = adjoint.as_mut()
        && backward.grid_bytes > 0
    {
        let remaining = accounting
            .budget_limit
            .unwrap_or(u64::MAX)
            .min(gpu_budget)
            .saturating_sub(accounting.active_bytes());
        layout.try_save_grid(backward, read_bytes, remaining, binding_limit);
    }
    let largest = layout
        .source_bytes
        .max(layout.output_bytes)
        .max(layout.table_bytes)
        .max(
            adjoint
                .as_ref()
                .map_or(0, |vjp| vjp.grid_bytes * u64::from(layout.grid_shards)),
        );
    #[cfg(test)]
    let gpu_budget = if matches!(fault, Some(TestAppearanceFault::Budget)) {
        1
    } else {
        gpu_budget
    };
    if largest > binding_limit
        || ((device_source || adjoint.as_ref().is_some_and(|vjp| vjp.grid_bytes > 0))
            && limits.max_storage_buffers_per_shader_stage < 4)
        || !ctx.supports_native_appearance_dispatch(if adjoint.is_some() {
            layout.count
        } else {
            layout.count.div_ceil(2)
        })
    {
        if adjoint.is_some() {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "appearance device VJP exceeds GPU binding or dispatch limits",
            ));
        }
        return Ok(None);
    }
    if (layout.source_bytes * u64::from(!device_source))
        .max(layout.table_bytes)
        .max(read_bytes + host_rgb_bytes)
        > host_budget
    {
        if adjoint.is_some() {
            return Err(error(
                ErrorCode::AllocationFailed,
                "appearance device VJP forward exceeds host budget",
            ));
        }
        return Ok(None);
    }
    if accounting
        .active_bytes()
        .saturating_add(layout.peak_bytes(read_bytes))
        > accounting.budget_limit.unwrap_or(u64::MAX).min(gpu_budget)
    {
        return Err(error(
            ErrorCode::AllocationFailed,
            "appearance GPU peak exceeds budget",
        ));
    }
    let result = (|| {
        let buffers = stage(ctx, input, &layout, cancel)?;
        buffers.dispatch(ctx, &layout, "forward", layout.count.div_ceil(2))?;
        buffers.dispatch(ctx, &layout, "diagnose", 1)?;
        if adjoint.is_some() && input.appearance.rgb_grid_enabled() {
            ctx.record_stage_work_count(
                if layout.corrected_offset == layout.pre_offset {
                    "appearance_grid_replay"
                } else {
                    "appearance_grid_save"
                },
                1,
            );
        }
        let status_ticket = if append_to_step {
            None
        } else {
            Some(ctx.readback_buffer(&buffers.output, 0, STATUS_BYTES)?)
        };
        let rgb_ticket = if device_source {
            None
        } else {
            Some(ctx.readback_buffer(&buffers.output, layout.corrected_offset, layout.rgb_bytes)?)
        };
        #[cfg(test)]
        inject_appearance_fault(ctx, cancel, fault);
        cancel.check()?;
        if let Some(ticket) = status_ticket {
            let submission = ctx.submit()?;
            ctx.wait(submission, Some(Duration::from_secs(30)))?;
            cancel.check()?;
            let status = ctx.map_readback(&ticket)?;
            validate_status(&status)?;
        }
        let corrected = if let Some(ticket) = rgb_ticket {
            decode_rgb(&ctx.map_readback(&ticket)?, cancel)?
        } else {
            Vec::new()
        };
        let adjoint = adjoint.map(|adjoint| AppearanceVjpFrame {
            append_to_step,
            buffers,
            forward: layout,
            adjoint,
            slot: input.ppisp_slot,
            grid_slot: input.grid_slot,
            ppisp: input.appearance.ppisp_enabled(),
            grid_kernel: grid_entry(
                std::env::var("SPIRULA_GRID_VJP_SIDE").ok().as_deref(),
                GRID_VJP_16_DEFAULT_APPROVED,
                |side| ctx.supports_native_grid_square(side),
            ),
            #[cfg(test)]
            fault: None,
        });
        Ok(Some(AppearanceForwardFrame { corrected, adjoint }))
    })();
    if result.is_err() {
        ctx.abandon_unsubmitted_pending();
    }
    result
}

impl AppearanceVjpFrame {
    pub(crate) fn apply(
        self,
        ctx: &mut GpuContext,
        appearance: &mut NativeDefaultAppearance,
        gradients: &mut [spirula_render::PixelGradient],
        host_budget: u64,
        gpu_budget: u64,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        if gradients.len() != self.forward.count as usize {
            return Err(error(
                ErrorCode::IntegrityMismatch,
                "appearance VJP gradient shape differs",
            ));
        }
        let grid_scratch = self.admit(ctx, host_budget, gpu_budget, false, cancel)?;
        let result = self.apply_admitted(ctx, appearance, gradients, grid_scratch, None, cancel);
        if result.is_err() {
            ctx.abandon_unsubmitted_pending();
        }
        result.map(|_| ())
    }

    fn admit(
        &self,
        ctx: &GpuContext,
        host_budget: u64,
        gpu_budget: u64,
        device: bool,
        cancel: &CancelToken,
    ) -> Result<u64, DomainError> {
        cancel.check()?;
        let pending = ctx.pending_resource_counts();
        if !self.append_to_step
            && (pending.commands != 0
                || pending.buffers != 0
                || pending.textures != 0
                || pending.stagings != 0)
        {
            return Err(error(
                ErrorCode::InvalidState,
                "appearance VJP expects an empty recording queue",
            ));
        }
        let output_read = STATUS_BYTES
            + self.adjoint.pixel_bytes * u64::from(!device)
            + self.adjoint.grid_bytes
            + 36 * u64::from(self.ppisp);
        let grid_scratch = self.adjoint.grid_bytes * u64::from(self.forward.grid_shards);
        let gpu_extra = output_read * (1 + u64::from(self.append_to_step))
            + grid_scratch
            + self.forward.rgb_bytes * u64::from(!device);
        let accounting = ctx.resource_accounting();
        #[cfg(test)]
        let gpu_budget = if matches!(self.fault, Some(TestAppearanceFault::Budget)) {
            1
        } else {
            gpu_budget
        };
        if host_budget < output_read + self.adjoint.grid_bytes
            || accounting.active_bytes().saturating_add(gpu_extra)
                > gpu_budget.min(accounting.budget_limit.unwrap_or(u64::MAX))
        {
            return Err(error(
                ErrorCode::AllocationFailed,
                "appearance VJP peak exceeds budget",
            ));
        }
        Ok(grid_scratch)
    }

    pub(crate) fn apply_device(
        self,
        ctx: &mut GpuContext,
        appearance: &mut NativeDefaultAppearance,
        device_gradients: &BufferHandle,
        host_budget: u64,
        gpu_budget: u64,
        cancel: &CancelToken,
    ) -> Result<Option<PendingAppearance>, DomainError> {
        #[cfg(test)]
        if matches!(self.fault, Some(TestAppearanceFault::Pending)) {
            let pending = allocate(ctx, "test-pending", 4, BufferUsage::STORAGE_COPY)?;
            ctx.upload_buffer(&pending, 0, &[0; 4])?;
        }
        let grid_scratch = self.admit(ctx, host_budget, gpu_budget, true, cancel)?;
        let result = self.apply_admitted(
            ctx,
            appearance,
            &mut [],
            grid_scratch,
            Some(device_gradients),
            cancel,
        );
        if result.is_err() {
            ctx.abandon_unsubmitted_pending();
        }
        result
    }

    fn apply_admitted(
        self,
        ctx: &mut GpuContext,
        appearance: &mut NativeDefaultAppearance,
        gradients: &mut [spirula_render::PixelGradient],
        grid_scratch: u64,
        device_gradients: Option<&BufferHandle>,
        cancel: &CancelToken,
    ) -> Result<Option<PendingAppearance>, DomainError> {
        if let Some(device_gradients) = device_gradients {
            self.buffers.dispatch_grid(
                ctx,
                &self.forward,
                (device_gradients, u64::from(self.forward.count) * 32),
                "import_loss_adjoint",
                self.forward.count,
            )?;
        } else {
            let mut upstream = bytes(self.forward.rgb_bytes)?;
            for (index, gradient) in gradients.iter().enumerate() {
                if index.is_multiple_of(1024) {
                    cancel.check()?;
                }
                let rgb = gradient.rgb.map(|value| value as f32);
                if rgb.iter().any(|value| !value.is_finite()) {
                    return Err(error(
                        ErrorCode::ValueOutOfRange,
                        "appearance VJP has a nonfinite upstream gradient",
                    ));
                }
                upstream.extend_from_slice(rgb.map(f32::to_le_bytes).as_flattened());
            }
            ctx.upload_buffer(
                &self.buffers.output,
                self.forward.corrected_offset,
                &upstream,
            )?;
            drop(upstream);
        }
        let grid = if grid_scratch > 0 {
            let grid = allocate(ctx, "grid-vjp", grid_scratch, BufferUsage::STORAGE_COPY)?;
            self.buffers.dispatch_grid(
                ctx,
                &self.forward,
                (&grid, grid_scratch),
                self.grid_kernel,
                self.forward.count,
            )?;
            if self.forward.grid_shards > 1 {
                self.buffers.dispatch_grid(
                    ctx,
                    &self.forward,
                    (&grid, grid_scratch),
                    "grid_vjp_reduce",
                    (self.adjoint.grid_bytes / 4) as u32,
                )?;
            }
            Some(grid)
        } else {
            None
        };
        self.buffers
            .dispatch(ctx, &self.forward, "ppisp_vjp_pixels", self.forward.count)?;
        if let Some(device_gradients) = device_gradients {
            self.buffers.dispatch_grid(
                ctx,
                &self.forward,
                (device_gradients, u64::from(self.forward.count) * 32),
                "export_raster_adjoint",
                self.forward.count,
            )?;
        }
        if self.ppisp {
            self.buffers
                .dispatch(ctx, &self.forward, "ppisp_vjp_reduce", 10)?;
        }
        let ppisp_ticket = if self.ppisp && !self.append_to_step {
            Some(ctx.readback_buffer(&self.buffers.output, self.adjoint.ppisp_offset, 36)?)
        } else {
            None
        };
        let grid_ticket = grid
            .as_ref()
            .filter(|_| !self.append_to_step)
            .map(|grid| ctx.readback_buffer(grid, 0, self.adjoint.grid_bytes))
            .transpose()?;
        let ppisp_bytes = 36 * u64::from(self.ppisp);
        let grid_offset = STATUS_BYTES + ppisp_bytes;
        let publication_bytes = grid_offset + self.adjoint.grid_bytes;
        if self.append_to_step {
            let publication = allocate(
                ctx,
                "appearance-step-publication",
                publication_bytes,
                BufferUsage::STORAGE_COPY,
            )?;
            ctx.copy_buffer(&self.buffers.output, 0, &publication, 0, STATUS_BYTES)?;
            if self.ppisp {
                ctx.copy_buffer(
                    &self.buffers.output,
                    self.adjoint.ppisp_offset,
                    &publication,
                    STATUS_BYTES,
                    ppisp_bytes,
                )?;
            }
            if let Some(grid) = &grid {
                ctx.copy_buffer(grid, 0, &publication, grid_offset, self.adjoint.grid_bytes)?;
            }
            #[cfg(test)]
            if matches!(self.fault, Some(TestAppearanceFault::InvalidGradient)) {
                ctx.upload_buffer(&publication, STATUS_BYTES, &f32::NAN.to_le_bytes())?;
            }
            #[cfg(test)]
            inject_appearance_fault(ctx, cancel, self.fault);
            cancel.check()?;
            return Ok(Some(PendingAppearance {
                #[cfg(test)]
                cancel_candidate: matches!(self.fault, Some(TestAppearanceFault::CancelCandidate)),
                publication,
                bytes: publication_bytes,
                slot: self.slot,
                grid_slot: self.grid_slot,
                #[cfg(test)]
                invalid_q1_status: matches!(
                    self.fault,
                    Some(TestAppearanceFault::InvalidPublication)
                ),
            }));
        }
        let status = ctx.readback_buffer(&self.buffers.output, 0, STATUS_BYTES)?;
        let pixels = if device_gradients.is_some() {
            None
        } else {
            Some(ctx.readback_buffer(
                &self.buffers.output,
                self.forward.corrected_offset,
                self.adjoint.pixel_bytes,
            )?)
        };
        #[cfg(test)]
        inject_appearance_fault(ctx, cancel, self.fault);
        cancel.check()?;
        let submission = ctx.submit()?;
        ctx.wait(submission, Some(Duration::from_secs(30)))?;
        cancel.check()?;
        let publication = ctx.map_readback(&status)?;
        validate_status(&publication[..STATUS_BYTES as usize])?;
        let data = pixels
            .map(|ticket| ctx.map_readback(&ticket))
            .transpose()?
            .unwrap_or_default();
        let ppisp = ppisp_ticket
            .map(|ticket| ctx.map_readback(&ticket))
            .transpose()?;
        let grid = grid_ticket
            .map(|ticket| ctx.map_readback(&ticket))
            .transpose()?;
        if ppisp.is_some() || grid.is_some() {
            ctx.record_stage_work_count("appearance_gradient_readback", 1);
        }
        if data
            .as_chunks::<4>()
            .0
            .iter()
            .any(|word| !f32::from_le_bytes(*word).is_finite())
        {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "appearance VJP produced a nonfinite gradient",
            ));
        }
        stage_parameter_gradients(
            appearance,
            self.slot,
            self.grid_slot,
            ppisp.as_deref(),
            grid.as_deref(),
            cancel,
        )?;
        let ts_offset = self.forward.count as usize * 3;
        for (index, gradient) in gradients.iter_mut().enumerate() {
            if index.is_multiple_of(1024) {
                cancel.check()?;
            }
            gradient.rgb = std::array::from_fn(|channel| {
                f64::from(f32::from_bits(word(&data, 3 * index + channel)))
            });
            let transmittance = f32::from_bits(word(&data, ts_offset + index));
            if transmittance != 0.0 {
                let alpha = gradient.alpha as f32 - transmittance;
                if !alpha.is_finite() {
                    return Err(error(
                        ErrorCode::ValueOutOfRange,
                        "appearance VJP produced a nonfinite alpha gradient",
                    ));
                }
                gradient.alpha = f64::from(alpha);
            }
        }
        Ok(None)
    }
}

fn stage_parameter_gradients(
    appearance: &mut NativeDefaultAppearance,
    slot: usize,
    grid_slot: usize,
    ppisp: Option<&[u8]>,
    grid: Option<&[u8]>,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    if ppisp
        .unwrap_or_default()
        .as_chunks::<4>()
        .0
        .iter()
        .chain(grid.unwrap_or_default().as_chunks::<4>().0)
        .any(|word| !f32::from_le_bytes(*word).is_finite())
    {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "appearance VJP produced a nonfinite gradient",
        ));
    }
    if let Some(ppisp) = ppisp {
        let delta = std::array::from_fn(|index| f32::from_bits(word(ppisp, index)));
        appearance.accumulate_ppisp_slot_delta(slot, &delta)?;
    }
    if let Some(grid) = grid {
        let mut values = Vec::new();
        values
            .try_reserve_exact(grid.len() / 4)
            .map_err(|_| error(ErrorCode::AllocationFailed, "grid gradient reserve failed"))?;
        values.extend(
            grid.as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes),
        );
        appearance.scatter_grid_grad_for_slot(grid_slot, &values, cancel)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    mod cancellation;

    use super::*;
    use crate::fixed_appearance_vjp::{
        appearance_ppisp_no_crf_no_vig_vjp, apply_ppisp_no_crf_no_vig_pixel,
        rgb_bilagrid_ppisp_forward,
    };
    use crate::native_image16::{binary16_bits_to_f32, f32_to_binary16_bits_rte, pack_rgb_image16};
    use spirula_core::{ColorTransfer, TrainConfig, srgb_to_linear};
    use spirula_gpu::CapabilityRequest;
    use std::path::Path;

    fn gpu() -> Option<GpuContext> {
        match GpuContext::open(&CapabilityRequest::diagnose_default()) {
            Ok(ctx) => Some(ctx),
            Err(error) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "{error:?}"
                );
                None
            }
        }
    }

    fn appearance(ppisp: bool, grid: bool, cancel: &CancelToken) -> NativeDefaultAppearance {
        let mut dataset = spirula_io::load_colmap_dataset(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap"),
            &spirula_io::ColmapLoadConfig::default(),
            None,
        )
        .unwrap();
        let second_view = dataset.frames[0].clone();
        dataset.frames.push(second_view);
        dataset.split.train = (0..dataset.frames.len()).collect();
        dataset.split.eval.clear();
        dataset.split.validation.clear();
        let config = TrainConfig {
            quantization_level: 0,
            use_ppisp: ppisp,
            use_bilateral_grid: grid,
            depth_supervision_weight: 0.0,
            normal_supervision_weight: 0.0,
            ..Default::default()
        };
        let mut appearance = NativeDefaultAppearance::try_new(&config, &dataset, cancel).unwrap();
        assert!(appearance.layout().ncam > 1);
        for (index, weight) in appearance.ppisp_params.iter_mut().enumerate() {
            *weight = (index as f32 - 18.0) * 0.007;
        }
        for (index, weight) in appearance.grid.iter_mut().enumerate() {
            *weight = (index % 67) as f32 * 0.002 - 0.05;
        }
        appearance
    }

    fn half_round(value: f32) -> f32 {
        binary16_bits_to_f32(f32_to_binary16_bits_rte(value).unwrap())
    }

    fn compare(actual: &[[f32; 3]], expected: &[[f32; 3]]) {
        compare_channels(actual.as_flattened(), expected.as_flattened());
    }

    fn compare_channels(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() <= 2e-5 + 3e-5 * expected.abs(),
                "channel {index}: {actual} != {expected}"
            );
        }
    }

    #[test]
    fn c14_camera_gradients_adagrad_snapshot_and_reentry() {
        let Some(mut ctx) = gpu() else { return };
        let cancel = CancelToken::new();
        for (pp, grid) in [(true, true), (false, true), (true, false)] {
            let n = appearance(pp, grid, &cancel).layout().ncam;
            for first in 0..n {
                let mut cpu = appearance(pp, grid, &cancel);
                let mut host = appearance(pp, grid, &cancel);
                let mut state = None;
                for i in 0..=n {
                    let slot = (first + i) % n;
                    let grid_slot = (slot + 1) % n;
                    let mut data = [u32::MAX, u32::MAX, 0, 0]
                        .map(u32::to_le_bytes)
                        .as_flattened()
                        .to_vec();
                    let delta = [0.037f32; 9];
                    if pp {
                        data.extend_from_slice(delta.map(f32::to_le_bytes).as_flattened());
                        cpu.accumulate_ppisp_slot_delta(slot, &delta).unwrap();
                    }
                    if grid {
                        let values: Vec<_> = (0..cpu.grid.len() / n)
                            .map(|j| ((j % 13) as f32 - 6.) * 0.001)
                            .collect();
                        data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
                        cpu.scatter_grid_grad_for_slot(grid_slot, &values, &cancel)
                            .unwrap();
                    }
                    cpu.prepare_optim_step(&cancel).unwrap();
                    let bytes = data.len() as u64;
                    let publication =
                        allocate(&mut ctx, "test-adjoint", bytes, BufferUsage::STORAGE_COPY)
                            .unwrap();
                    ctx.upload_buffer(&publication, 0, &data).unwrap();
                    let pending = PendingAppearance {
                        publication,
                        bytes,
                        slot,
                        grid_slot,
                        invalid_q1_status: false,
                        cancel_candidate: false,
                    };
                    let next = pending
                        .encode(&mut ctx, &host, state.as_ref(), &cancel)
                        .unwrap();
                    let mut observed = appearance(pp, grid, &cancel);
                    let snapshot = next.snapshot(&mut ctx, &cancel).unwrap();
                    DeviceAppearance::restore(&mut observed, &snapshot);
                    if i == 0 {
                        // With zero initial sums, sqrt(a1) is |g|. The direction of
                        // the published displacement recovers its sign independently.
                        let (gp, gg) = cpu.staged_rgb_gradients();
                        for (g, x, y, a) in [
                            (
                                gp,
                                &cpu.ppisp_params,
                                &observed.ppisp_params,
                                &observed.ppisp_accum,
                            ),
                            (gg, &cpu.grid, &observed.grid, &observed.grid_accum),
                        ] {
                            let actual: Vec<_> = a
                                .iter()
                                .zip(x)
                                .zip(y)
                                .map(|((&a, &x), &y)| a.sqrt().copysign(x - y))
                                .collect();
                            compare_channels(&actual, g);
                        }
                    }
                    cpu.publish_optim_step();
                    compare_channels(&observed.ppisp_params, &cpu.ppisp_params);
                    compare_channels(&observed.grid, &cpu.grid);
                    compare_channels(&observed.ppisp_accum, &cpu.ppisp_accum);
                    compare_channels(&observed.grid_accum, &cpu.grid_accum);
                    if i + 1 == n {
                        host = observed;
                        state = None;
                    } else {
                        state = Some(next);
                    }
                }
            }
        }
    }

    #[test]
    fn automatic_grid_budget_and_binding_select_save_or_replay_before_dispatch() {
        let cancel = CancelToken::new();
        let app = appearance(true, true, &cancel);
        let rgb = vec![[0.5, 0.27, 0.11]; 4096];
        let input = ForwardInput {
            extent: (64, 64),
            source: FrameSource::Rgb(&rgb, None),
            display: None,
            appearance: &app,
            ppisp_slot: 1,
            grid_slot: 0,
            raw16: true,
            round_pre_grid: true,
            save_pre_grid: false,
        };
        let options = VjpOptions {
            policy: AppearanceVjpPolicy::Auto,
            overexposure_weight: 0.0,
            grid_shards: 1,
        };
        let mut layout = ForwardLayout::new(&input).unwrap();
        let mut backward = VjpLayout::extend(&mut layout, &input, options);
        let read = STATUS_BYTES + layout.rgb_bytes;
        let replay = layout.peak_bytes(read);
        let save = replay + layout.rgb_bytes + backward.grid_bytes;
        let binding = layout.output_bytes + layout.rgb_bytes;
        let offset = backward.ppisp_offset;
        layout.try_save_grid(&mut backward, read, save, binding - 1);
        assert_eq!(layout.corrected_offset, layout.pre_offset);
        assert_eq!(backward.ppisp_offset, offset);
        layout.try_save_grid(&mut backward, read, save, binding);
        assert_eq!(layout.output_bytes, binding);
        assert_eq!(backward.ppisp_offset, offset + layout.rgb_bytes);
        let Some(mut ctx) = gpu() else { return };
        let missing = run_frame(
            &mut ctx,
            &input,
            u64::MAX,
            u64::MAX,
            &cancel,
            Some(options),
            Some(TestAppearanceFault::MissingGridBinding),
        );
        assert_eq!(
            missing.err().expect("missing grid binding").code(),
            ErrorCode::ValueOutOfRange
        );
        assert_eq!(ctx.pending_resource_counts().commands, 0);
        let mut run = |budget| {
            let active = ctx.resource_accounting().active_bytes();
            run_frame(
                &mut ctx,
                &input,
                u64::MAX,
                active + budget,
                &cancel,
                Some(options),
                None,
            )
        };
        let err = run(replay - 1).err().expect("below Replay peak");
        assert_eq!(err.code(), ErrorCode::AllocationFailed);
        let low = run(save - 1).unwrap().unwrap();
        let high = run(save).unwrap().unwrap();
        assert_eq!(
            low.adjoint.unwrap().forward.corrected_offset,
            layout.pre_offset
        );
        assert_eq!(
            high.adjoint.unwrap().forward.corrected_offset,
            layout.corrected_offset
        );
        assert_eq!(low.corrected, high.corrected);
    }

    #[test]
    fn c04_loss_rows_preserve_scores_and_export_rgb_and_alpha() {
        let Some(mut ctx) = gpu() else { return };
        let cancel = CancelToken::new();
        let rgb = vec![[0.5002, 0.27, 0.11]; 65];
        let transmittance = vec![0.5; rgb.len()];
        let background = [0.0004, 0.07, 0.3];
        for policy in [AppearanceVjpPolicy::Save, AppearanceVjpPolicy::Replay] {
            let mut reference = appearance(true, true, &cancel);
            let mut device = appearance(true, true, &cancel);
            let forward = |ctx: &mut GpuContext, appearance: &NativeDefaultAppearance| {
                run_frame(
                    ctx,
                    &ForwardInput {
                        extent: (13, 5),
                        source: FrameSource::Rgb(&rgb, Some((background, &transmittance))),
                        display: None,
                        appearance,
                        ppisp_slot: 1,
                        grid_slot: 0,
                        raw16: true,
                        round_pre_grid: true,
                        save_pre_grid: matches!(policy, AppearanceVjpPolicy::Save),
                    },
                    u64::MAX,
                    u64::MAX,
                    &cancel,
                    Some(VjpOptions {
                        policy,
                        overexposure_weight: 0.0,
                        grid_shards: 8,
                    }),
                    None,
                )
                .unwrap()
                .unwrap()
                .adjoint
                .unwrap()
            };
            let rows: Vec<[f32; 8]> = (0..rgb.len())
                .map(|index| {
                    let scale = (index + 1) as f32 / 65.0;
                    [0.23 * scale, -0.08, 0.05, -0.125, 0.4, scale, 0.0, 0.0]
                })
                .collect();
            let mut expected: Vec<_> = rows
                .iter()
                .map(|row| spirula_render::PixelGradient {
                    rgb: row.first_chunk::<3>().unwrap().map(f64::from),
                    alpha: f64::from(row[3]),
                    expected_depth: f64::from(row[4]),
                    ..spirula_render::PixelGradient::ZERO
                })
                .collect();
            forward(&mut ctx, &reference)
                .apply(
                    &mut ctx,
                    &mut reference,
                    &mut expected,
                    u64::MAX,
                    u64::MAX,
                    &cancel,
                )
                .unwrap();
            let adjoint = forward(&mut ctx, &device);
            let row_bytes = rows.len() as u64 * 32;
            let buffer = allocate(
                &mut ctx,
                "c04-loss-rows",
                row_bytes,
                BufferUsage::STORAGE_COPY,
            )
            .unwrap();
            let packed: Vec<_> = rows
                .iter()
                .flatten()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            ctx.upload_buffer(&buffer, 0, &packed).unwrap();
            let submission = ctx.submit().unwrap();
            ctx.wait(submission, Some(Duration::from_secs(30))).unwrap();
            adjoint
                .apply_device(&mut ctx, &mut device, &buffer, u64::MAX, u64::MAX, &cancel)
                .unwrap();
            let actual = committed_readback(&mut ctx, &buffer, 0, row_bytes, &cancel).unwrap();
            let (actual, remainder) = actual.as_chunks::<32>();
            assert!(remainder.is_empty());
            assert_eq!(actual.len(), expected.len());
            for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                let values =
                    std::array::from_fn::<_, 4, _>(|channel| f32::from_bits(word(actual, channel)));
                compare_channels(&values[..3], &expected.rgb.map(|value| value as f32));
                compare_channels(&values[3..], &[expected.alpha as f32]);
                assert_eq!(&actual[16..], &packed[32 * index + 16..32 * index + 32]);
            }
            let (expected_ppisp, expected_grid) = reference.staged_rgb_gradients();
            let (actual_ppisp, actual_grid) = device.staged_rgb_gradients();
            compare_channels(actual_ppisp, expected_ppisp);
            compare_channels(actual_grid, expected_grid);
        }
    }

    #[test]
    fn device_appearance_ppisp_vjp_reduces_raw16_replay_across_workgroups() {
        let Some(mut ctx) = gpu() else { return };
        let cancel = CancelToken::new();
        let mut cpu_appearance = appearance(true, false, &cancel);
        let mut gpu_appearance = appearance(true, false, &cancel);
        let rgb: Vec<[f32; 3]> = (0..135)
            .map(|index| [0.5002, 0.09 + (index % 17) as f32 * 0.033, 0.36])
            .collect();
        let transmittance: Vec<f32> = (0..rgb.len())
            .map(|index| (index % 5) as f32 * 0.125)
            .collect();
        let background = [0.0016, 0.07, 0.3];
        let upstream: Vec<[f32; 3]> = (0..rgb.len())
            .map(|index| match index % 4 {
                0 => [0.0; 3],
                1 => [0.23, -0.08, 0.05],
                2 => [-0.11, 0.025, -0.13],
                _ => [0.001, 0.16, -0.06],
            })
            .collect();
        let input = ForwardInput {
            extent: (15, 9),
            source: FrameSource::Rgb(&rgb, Some((background, &transmittance))),
            display: None,
            appearance: &gpu_appearance,
            ppisp_slot: 1,
            grid_slot: 0,
            raw16: true,
            round_pre_grid: true,
            save_pre_grid: false,
        };
        let mut layout = ForwardLayout::new(&input).unwrap();
        let ts_offset = layout.output_bytes;
        let ts_bytes = u64::from(layout.count) * 4;
        let partial_bytes = u64::from(layout.count.div_ceil(64)) * 40;
        let parameter_offset = ts_offset + ts_bytes + partial_bytes;
        layout.output_bytes = parameter_offset + 40 + 36;
        let buffers = stage(&mut ctx, &input, &layout, &cancel).unwrap();
        buffers
            .dispatch(&mut ctx, &layout, "forward", layout.count.div_ceil(2))
            .unwrap();
        buffers.dispatch(&mut ctx, &layout, "diagnose", 1).unwrap();
        validate_status(
            &committed_readback(&mut ctx, &buffers.output, 0, STATUS_BYTES, &cancel).unwrap(),
        )
        .unwrap();
        let upstream_bytes: Vec<u8> = upstream
            .as_flattened()
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        ctx.upload_buffer(&buffers.output, layout.corrected_offset, &upstream_bytes)
            .unwrap();
        buffers
            .dispatch(&mut ctx, &layout, "ppisp_vjp_pixels", layout.count)
            .unwrap();
        buffers
            .dispatch(&mut ctx, &layout, "ppisp_vjp_reduce", 10)
            .unwrap();
        let result = committed_readback(
            &mut ctx,
            &buffers.output,
            layout.corrected_offset,
            layout.output_bytes - layout.corrected_offset,
            &cancel,
        )
        .unwrap();
        let cpu_blended: Vec<[f32; 3]> = rgb
            .iter()
            .zip(&transmittance)
            .map(|(rgb, &ts)| {
                std::array::from_fn(|channel| half_round(rgb[channel]) + ts * background[channel])
            })
            .collect();
        let (cpu_rgb, cpu_params) = appearance_ppisp_no_crf_no_vig_vjp(
            cpu_blended.as_flattened(),
            upstream.as_flattened(),
            &cpu_appearance.ppisp_params,
            1,
            9,
            15,
            cpu_appearance.layout().ncam,
        );
        let gpu_rgb = decode_rgb(&result[..layout.rgb_bytes as usize], &cancel).unwrap();
        compare_channels(gpu_rgb.as_flattened(), &cpu_rgb);
        let cpu_ts: Vec<_> = cpu_rgb
            .as_chunks::<3>()
            .0
            .iter()
            .map(|rgb| rgb.iter().zip(background).map(|(rgb, bg)| rgb * bg).sum())
            .collect();
        let gpu_ts: Vec<_> = (0..layout.count as usize)
            .map(|index| f32::from_bits(word(&result[layout.rgb_bytes as usize..], index)))
            .collect();
        compare_channels(&gpu_ts, &cpu_ts);
        let parameter_data = &result[(parameter_offset - layout.corrected_offset) as usize..];
        let reduced: [f32; 10] =
            std::array::from_fn(|index| f32::from_bits(word(parameter_data, index)));
        let gpu_params: [f32; 9] =
            std::array::from_fn(|index| f32::from_bits(word(parameter_data, 10 + index)));
        compare_channels(&gpu_params, &cpu_params[9..18]);
        let max_parameter_delta = gpu_params
            .iter()
            .zip(&cpu_params[9..18])
            .map(|(gpu, cpu)| (gpu - cpu).abs())
            .fold(0.0f32, f32::max);
        let partial_offset = (ts_offset + ts_bytes - layout.corrected_offset) as usize;
        let partial_data = &result[partial_offset..];
        let global_sum_error = (0..10)
            .map(|component| {
                let precise_sum: f64 = (0..layout.count.div_ceil(64) as usize)
                    .map(|group| {
                        f64::from(f32::from_bits(word(partial_data, group * 10 + component)))
                    })
                    .sum();
                (f64::from(reduced[component]) - precise_sum).abs()
            })
            .fold(0.0f64, f64::max);
        eprintln!(
            "PPISP max CPU/GPU parameter gradient delta: {max_parameter_delta:e}, \
            max device global sum error vs f64 sum of identical partials: {global_sum_error:e}"
        );
        let mut gpu_delta = vec![0.0; cpu_params.len()];
        gpu_delta[9..18].copy_from_slice(&gpu_params);
        cpu_appearance.accumulate_ppisp_delta(&cpu_params).unwrap();
        gpu_appearance.accumulate_ppisp_delta(&gpu_delta).unwrap();
        cpu_appearance.prepare_optim_step(&cancel).unwrap();
        gpu_appearance.prepare_optim_step(&cancel).unwrap();
        cpu_appearance.publish_optim_step();
        gpu_appearance.publish_optim_step();
        compare_channels(&gpu_appearance.ppisp_params, &cpu_appearance.ppisp_params);
        compare_channels(&gpu_appearance.ppisp_accum, &cpu_appearance.ppisp_accum);
        drop(buffers);
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
    }

    #[test]
    fn device_appearance_vjp_matches_cpu_on_both_sides_of_display_encoding() {
        use crate::fixed_appearance_vjp::apply_ppisp_no_crf_no_vig_vjp;
        use nalgebra::{Matrix3, Vector3};
        let Some(mut ctx) = gpu() else { return };
        let cancel = CancelToken::new();
        let rgb = [[0.18, 0.31, 0.74], [0.33, 0.69, 0.27], [0.47, 0.16, 0.31]];
        let matrix = [[0.94, 0.09, -0.03], [0.03, 0.91, 0.06], [0.04, 0.02, 0.94]];
        let transform = Matrix3::from_fn(|row, column| matrix[row][column]);
        let upstream = [0.23, -0.08, 0.05];
        for after in [false, true] {
            let mut app = appearance(true, false, &cancel);
            let params = *app.ppisp_params.first_chunk::<9>().unwrap();
            let input = ForwardInput {
                extent: (3, 1),
                source: FrameSource::Rgb(&rgb, None),
                display: Some(DisplayEncode {
                    matrix,
                    linear_input: after,
                    ppisp_after_encode: after,
                }),
                appearance: &app,
                ppisp_slot: 0,
                grid_slot: 0,
                raw16: true,
                round_pre_grid: true,
                save_pre_grid: false,
            };
            let vjp = VjpOptions {
                policy: AppearanceVjpPolicy::Replay,
                grid_shards: 1,
                overexposure_weight: 0.0,
            };
            let result = run_frame(
                &mut ctx,
                &input,
                64 << 20,
                64 << 20,
                &cancel,
                Some(vjp),
                None,
            )
            .unwrap()
            .unwrap();
            let mut gradients = [spirula_render::PixelGradient {
                rgb: upstream.map(f64::from),
                ..spirula_render::PixelGradient::ZERO
            }; 3];
            result
                .adjoint
                .unwrap()
                .apply(
                    &mut ctx,
                    &mut app,
                    &mut gradients,
                    64 << 20,
                    64 << 20,
                    &cancel,
                )
                .unwrap();
            let mut cpu_delta = [0.0; 9];
            for (&pixel, device) in rgb.iter().zip(gradients) {
                let pixel = pixel.map(half_round);
                let pre_encode = if after {
                    pixel
                } else {
                    apply_ppisp_no_crf_no_vig_pixel(pixel, &params)
                };
                let linear =
                    pre_encode.map(|value| if after { value } else { srgb_to_linear(value) });
                let converted = transform * Vector3::from(linear);
                let encoded: [f32; 3] = converted
                    .map(|value| ColorTransfer::Srgb.encode(value))
                    .into();
                let (encode_upstream, mut delta) = if after {
                    apply_ppisp_no_crf_no_vig_vjp(encoded, &params, upstream)
                } else {
                    (upstream, [0.0; 9])
                };
                let grad_converted =
                    converted.zip_map(&Vector3::from(encode_upstream), |value, gradient| {
                        if value < 0.0 {
                            0.0
                        } else if value < 0.0031308 {
                            12.92 * gradient
                        } else {
                            (1.055 / 2.4) * value.powf(1.0 / 2.4 - 1.0) * gradient
                        }
                    });
                let grad_linear = transform.transpose() * grad_converted;
                let grad: [f32; 3] = if after {
                    grad_linear.into()
                } else {
                    let grad_encoded = std::array::from_fn(|channel| {
                        let value = pre_encode[channel];
                        let slope = if value < 0.04045 {
                            1.0 / 12.92
                        } else {
                            2.4 / 1.055 * ((value + 0.055) / 1.055).powf(1.4)
                        };
                        grad_linear[channel] * slope
                    });
                    let (grad, delta_pre) =
                        apply_ppisp_no_crf_no_vig_vjp(pixel, &params, grad_encoded);
                    delta = delta_pre;
                    grad
                };
                compare_channels(&device.rgb.map(|value| value as f32), &grad);
                for (sum, add) in cpu_delta.iter_mut().zip(delta) {
                    *sum += add;
                }
            }
            compare_channels(&app.staged_rgb_gradients().0[..9], &cpu_delta);
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
        }
    }

    #[test]
    fn device_appearance_vjp_dispatches_across_65535_and_65536_groups() {
        let Some(mut ctx) = gpu() else { return };
        let cancel = CancelToken::new();
        let background = [0.0004; 3];
        let device_limit = ctx
            .report()
            .unwrap()
            .device_limits
            .max_compute_workgroups_per_dimension;
        for (extent, groups) in [((4080, 1028), 65_535), ((2048, 2048), 65_536)] {
            let count = (extent.0 * extent.1) as usize;
            assert_eq!(count.div_ceil(64), groups);
            let sentinels = [
                (0, [0.07, 0.03, -0.02]),
                (32_768 * 64 - 1, [-0.02, 0.03, 0.09]),
                (32_768 * 64, [0.11, -0.03, 0.07]),
                (count - 1, [0.05, 0.07, 0.12]),
            ];
            let mut cpu = appearance(true, true, &cancel);
            cpu.ppisp_params.fill(0.0);
            cpu.grid.fill(0.0);
            cpu.ppisp_accum.fill(0.125);
            cpu.grid_accum.fill(0.125);
            let frame_index = 1;
            let slot = cpu.slot_for_frame_index(frame_index).unwrap();
            let mut loss = vec![[0.0; 3]; count];
            for (index, gradient) in sentinels {
                loss[index] = gradient;
            }
            let cpu_rgb = cpu
                .backward_training_rgb(
                    loss.as_flattened(),
                    vec![[0.5002; 3]; count].as_flattened(),
                    vec![[0.5; 3]; count].as_flattened(),
                    frame_index,
                    extent.1 as usize,
                    extent.0 as usize,
                    &cancel,
                )
                .unwrap();
            drop(loss);
            let (cpu_ppisp, cpu_grid) = cpu.staged_rgb_gradients();
            let cpu_ppisp = cpu_ppisp.to_vec();
            let cpu_grid = cpu_grid.to_vec();
            assert!(cpu_ppisp.iter().any(|value| *value != 0.0));
            assert!(cpu_grid.iter().any(|value| *value != 0.0));
            cpu.prepare_optim_step(&cancel).unwrap();
            cpu.publish_optim_step();

            let raw = vec![[0.5002; 3]; count];
            let transmittance = vec![0.5; count];
            for (policy, policy_name) in [
                (AppearanceVjpPolicy::Save, "save"),
                (AppearanceVjpPolicy::Replay, "replay"),
            ] {
                let mut device = appearance(true, true, &cancel);
                device.ppisp_params.fill(0.0);
                device.grid.fill(0.0);
                device.ppisp_accum.fill(0.125);
                device.grid_accum.fill(0.125);
                let input = ForwardInput {
                    extent,
                    source: FrameSource::Rgb(&raw, Some((background, &transmittance))),
                    display: None,
                    appearance: &device,
                    ppisp_slot: slot,
                    grid_slot: slot,
                    raw16: true,
                    round_pre_grid: true,
                    save_pre_grid: matches!(policy, AppearanceVjpPolicy::Save),
                };
                let options = VjpOptions {
                    policy,
                    grid_shards: 8,
                    overexposure_weight: 0.0,
                };
                let result = run_frame(&mut ctx, &input, 1, 1 << 30, &cancel, Some(options), None);
                assert!(
                    matches!(result, Err(error) if error.code() == ErrorCode::AllocationFailed)
                );
                assert_eq!(ctx.pending_resource_counts().commands, 0);
                assert_eq!(ctx.resource_accounting().current_bytes, 0);

                ctx.start_stage_timing().unwrap();
                let frame = run_frame(
                    &mut ctx,
                    &input,
                    1 << 30,
                    1 << 30,
                    &cancel,
                    Some(options),
                    None,
                )
                .unwrap()
                .expect("explicit device VJP must not fall back");
                assert!(frame.corrected.iter().all(|pixel| *pixel == [0.5; 3]));
                drop(frame.corrected);
                let mut gradients = vec![spirula_render::PixelGradient::ZERO; count];
                for (index, gradient) in sentinels {
                    gradients[index].rgb = gradient.map(f64::from);
                }
                frame
                    .adjoint
                    .unwrap()
                    .apply(
                        &mut ctx,
                        &mut device,
                        &mut gradients,
                        1 << 30,
                        1 << 30,
                        &cancel,
                    )
                    .unwrap();
                let stages = ctx.finish_stage_timing().unwrap().stages;
                assert_eq!(stages["appearance_forward"].calls, 2);
                assert_eq!(stages["appearance_backward"].calls, 4);
                for (device, reference) in gradients.iter().zip(cpu_rgb.as_chunks::<3>().0) {
                    let expected_alpha = -reference.iter().map(|value| value * 0.0004).sum::<f32>();
                    compare_channels(&device.rgb.map(|value| value as f32), reference);
                    assert!((device.alpha as f32 - expected_alpha).abs() <= 2e-5);
                }
                let (device_ppisp, device_grid) = device.staged_rgb_gradients();
                compare_channels(device_ppisp, &cpu_ppisp);
                compare_channels(device_grid, &cpu_grid);
                device.prepare_optim_step(&cancel).unwrap();
                device.publish_optim_step();
                compare_channels(&device.ppisp_params, &cpu.ppisp_params);
                compare_channels(&device.grid, &cpu.grid);
                compare_channels(&device.ppisp_accum, &cpu.ppisp_accum);
                compare_channels(&device.grid_accum, &cpu.grid_accum);
                assert_eq!(ctx.resource_accounting().current_bytes, 0);
                eprintln!(
                    "{policy_name}: {groups} workgroups, device axis limit {device_limit}, forward=2 backward=4"
                );
            }
        }
    }

    #[test]
    fn grid_vjp_selects_only_supported_shapes() {
        for request in [None, Some("invalid"), Some("8"), Some("16")] {
            assert_eq!(grid_entry(request, true, |_| false), "grid_vjp_pixels");
        }
        assert_eq!(
            grid_entry(None, GRID_VJP_16_DEFAULT_APPROVED, |_| true),
            "grid_vjp_pixels"
        );
        assert_eq!(grid_entry(None, true, |_| true), "grid_vjp_16");
        assert_eq!(grid_entry(None, false, |_| true), "grid_vjp_pixels");
        assert_eq!(grid_entry(Some("base"), true, |_| true), "grid_vjp_pixels");
        assert_eq!(
            grid_entry(Some("16"), true, |side| side <= 8),
            "grid_vjp_pixels"
        );
        assert_eq!(grid_entry(Some("8"), false, |side| side == 8), "grid_vjp_8");
        assert_eq!(
            grid_entry(Some("16"), false, |side| side == 16),
            "grid_vjp_16"
        );
    }

    #[test]
    fn device_appearance_grid_vjp_save_replay_and_reduction_match_cpu() {
        let Some(mut ctx) = gpu() else { return };
        let cancel = CancelToken::new();
        let extent = (17, 13);
        let count = (extent.0 * extent.1) as usize;
        let rgb: Vec<_> = (0..count)
            .map(|index| [0.19 + (index % 19) as f32 * 0.022, 0.41, 0.8])
            .collect();
        let transmittance: Vec<_> = (0..count).map(|index| (index % 11) as f32 * 0.08).collect();
        let background = [0.023, 0.31, 0.13];
        let blended: Vec<[f32; 3]> = rgb
            .iter()
            .zip(&transmittance)
            .map(|(pixel, ts)| {
                std::array::from_fn(|channel| half_round(pixel[channel]) + ts * background[channel])
            })
            .collect();
        let upstream: Vec<_> = (0..count)
            .map(|index| {
                if index % 5 == 0 {
                    [0.0; 3]
                } else {
                    [0.23, -0.08, 0.05]
                }
            })
            .collect();
        for ppisp in [false, true] {
            let mut cpu = appearance(ppisp, true, &cancel);
            let frame = 1;
            let slot = cpu.slot_for_frame_index(frame).unwrap();
            let params = cpu.ppisp_params[9..18].first_chunk::<9>().unwrap();
            let pre: Vec<_> = blended
                .iter()
                .map(|&rgb| {
                    let pixel = if ppisp {
                        apply_ppisp_no_crf_no_vig_pixel(rgb, params)
                    } else {
                        rgb
                    };
                    pixel.map(half_round)
                })
                .collect();
            let mut expected_corrected = vec![[0.0; 3]; count];
            let layout = cpu.layout();
            rgb_bilagrid_ppisp_forward(
                pre.as_flattened(),
                &cpu.grid,
                slot as i32,
                extent.1 as usize,
                extent.0 as usize,
                layout.ncam,
                layout.layers,
                layout.grid_h,
                layout.grid_w,
                expected_corrected.as_flattened_mut(),
            );
            for pixel in &mut expected_corrected {
                *pixel = pixel.map(half_round);
            }
            let cpu_rgb = cpu
                .backward_training_rgb(
                    upstream.as_flattened(),
                    blended.as_flattened(),
                    pre.as_flattened(),
                    frame,
                    extent.1 as usize,
                    extent.0 as usize,
                    &cancel,
                )
                .unwrap();
            let cpu_alpha: Vec<_> = cpu_rgb
                .as_chunks::<3>()
                .0
                .iter()
                .map(|rgb| {
                    -rgb.iter()
                        .zip(background)
                        .map(|(value, bg)| value * bg)
                        .sum::<f32>()
                })
                .collect();
            let (cpu_ppisp, cpu_grid) = cpu.staged_rgb_gradients();
            let cpu_ppisp = cpu_ppisp.to_vec();
            let cpu_grid = cpu_grid.to_vec();
            cpu.prepare_optim_step(&cancel).unwrap();
            cpu.publish_optim_step();
            let mut direct_grid = Vec::new();
            let mut saved_output_bytes = 0;
            for (policy, shards, side) in [
                (AppearanceVjpPolicy::Save, 1, None),
                (AppearanceVjpPolicy::Save, 8, None),
                (AppearanceVjpPolicy::Replay, 8, None),
                (AppearanceVjpPolicy::Save, 8, Some("8")),
                (AppearanceVjpPolicy::Replay, 8, Some("8")),
                (AppearanceVjpPolicy::Save, 8, Some("16")),
                (AppearanceVjpPolicy::Replay, 8, Some("16")),
            ] {
                let mut device = appearance(ppisp, true, &cancel);
                let input = ForwardInput {
                    extent,
                    source: FrameSource::Rgb(&rgb, Some((background, &transmittance))),
                    display: None,
                    appearance: &device,
                    ppisp_slot: slot,
                    grid_slot: slot,
                    raw16: true,
                    round_pre_grid: true,
                    save_pre_grid: matches!(policy, AppearanceVjpPolicy::Save),
                };
                let options = VjpOptions {
                    policy,
                    grid_shards: shards,
                    overexposure_weight: 0.0,
                };
                let result = run_frame(
                    &mut ctx,
                    &input,
                    64 << 20,
                    64 << 20,
                    &cancel,
                    Some(options),
                    None,
                )
                .unwrap()
                .unwrap();
                for (actual, expected) in result
                    .corrected
                    .as_flattened()
                    .iter()
                    .zip(expected_corrected.as_flattened())
                {
                    let limit = crate::native_image16::IMAGE16_STORAGE_ABS_FLOOR
                        + crate::native_image16::IMAGE16_STORAGE_REL * expected.abs();
                    assert!((actual - expected).abs() <= limit, "{actual} != {expected}");
                }
                let mut adjoint = result.adjoint.unwrap();
                adjoint.grid_kernel =
                    grid_entry(side, false, |size| ctx.supports_native_grid_square(size));
                if input.save_pre_grid {
                    saved_output_bytes = adjoint.forward.output_bytes;
                } else {
                    assert_eq!(
                        saved_output_bytes - adjoint.forward.output_bytes,
                        count as u64 * 12
                    );
                }
                let mut grad: Vec<_> = upstream
                    .iter()
                    .map(|rgb| spirula_render::PixelGradient {
                        rgb: rgb.map(f64::from),
                        ..spirula_render::PixelGradient::ZERO
                    })
                    .collect();
                adjoint
                    .apply(
                        &mut ctx,
                        &mut device,
                        &mut grad,
                        64 << 20,
                        64 << 20,
                        &cancel,
                    )
                    .unwrap();
                let rgb: Vec<_> = grad
                    .iter()
                    .flat_map(|pixel| pixel.rgb.map(|value| value as f32))
                    .collect();
                let alpha: Vec<_> = grad.iter().map(|pixel| pixel.alpha as f32).collect();
                compare_channels(&rgb, &cpu_rgb);
                compare_channels(&alpha, &cpu_alpha);
                let (device_ppisp, device_grid) = device.staged_rgb_gradients();
                compare_channels(device_ppisp, &cpu_ppisp);
                compare_channels(device_grid, &cpu_grid);
                if shards == 1 {
                    direct_grid = device_grid.to_vec();
                } else {
                    let max_delta = device_grid
                        .iter()
                        .zip(&direct_grid)
                        .map(|(sharded, direct)| (sharded - direct).abs())
                        .fold(0.0f32, f32::max);
                    eprintln!("Bilagrid sharded vs direct accumulation max: {max_delta:e}");
                    compare_channels(device_grid, &direct_grid);
                }
                device.prepare_optim_step(&cancel).unwrap();
                device.publish_optim_step();
                compare_channels(&device.ppisp_params, &cpu.ppisp_params);
                compare_channels(&device.grid, &cpu.grid);
                compare_channels(&device.ppisp_accum, &cpu.ppisp_accum);
                compare_channels(&device.grid_accum, &cpu.grid_accum);
                assert_eq!(ctx.resource_accounting().current_bytes, 0);
            }
        }
    }

    #[test]
    fn device_appearance_packs_mixed_camera_slots_and_replays_pre_grid() {
        let Some(mut ctx) = gpu() else { return };
        let cancel = CancelToken::new();
        let appearance = appearance(true, true, &cancel);
        let rgb = [
            [0.09, 0.31, 0.73],
            [0.31, 0.04, 0.17],
            [0.8, 0.03, 0.42],
            [0.33, 0.36, 0.41],
            [0.18, 0.52, 0.05],
            [0.75, 0.61, 0.2],
            [0.000000029802322, -0.0, 0.00000008940697],
            [0.83, 0.74, 0.56],
            [0.39074707, 0.12506104, 0.9934082],
        ];
        let transmittance = [0.3, 0.1, 0.8, 0.2, 0.0, 0.1, 0.6, 0.1, 0.4];
        let background = [0.12, 0.05, 0.3];
        let matrix = [[0.91, 0.08, 0.01], [0.06, 0.9, 0.04], [0.03, 0.02, 0.95]];
        let expected_words = pack_rgb_image16(&rgb, &cancel).unwrap();
        let app_layout = appearance.layout();
        for after in [false, true] {
            let mut input = ForwardInput {
                extent: (3, 3),
                source: FrameSource::Rgb(&rgb, Some((background, &transmittance))),
                display: Some(DisplayEncode {
                    matrix,
                    linear_input: after,
                    ppisp_after_encode: after,
                }),
                appearance: &appearance,
                ppisp_slot: 1,
                grid_slot: 0,
                raw16: true,
                round_pre_grid: true,
                save_pre_grid: true,
            };
            let params = appearance.ppisp_params[9..18].first_chunk::<9>().unwrap();
            let mut expected_pre = [[0.0; 3]; 9];
            for (index, pixel) in rgb.iter().enumerate() {
                let mut value = std::array::from_fn(|channel| {
                    half_round(pixel[channel]) + transmittance[index] * background[channel]
                });
                if !after {
                    value = apply_ppisp_no_crf_no_vig_pixel(value, params).map(srgb_to_linear);
                }
                value = matrix.map(|row| {
                    ColorTransfer::Srgb
                        .encode(row[0] * value[0] + row[1] * value[1] + row[2] * value[2])
                });
                if after {
                    value = apply_ppisp_no_crf_no_vig_pixel(value, params);
                }
                expected_pre[index] = value.map(half_round);
            }
            let mut expected_corrected = [[0.0; 3]; 9];
            rgb_bilagrid_ppisp_forward(
                expected_pre.as_flattened(),
                &appearance.grid,
                0,
                3,
                3,
                app_layout.ncam,
                app_layout.layers,
                app_layout.grid_h,
                app_layout.grid_w,
                expected_corrected.as_flattened_mut(),
            );
            for value in expected_corrected.as_flattened_mut() {
                *value = half_round(*value);
            }
            let saved = ForwardLayout::new(&input).unwrap();
            let mut saved_pre = Vec::new();
            let mut saved_live = 0;
            for save in [true, false] {
                input.save_pre_grid = save;
                let layout = ForwardLayout::new(&input).unwrap();
                let buffers = stage(&mut ctx, &input, &layout, &cancel).unwrap();
                buffers
                    .dispatch(&mut ctx, &layout, "forward", layout.count.div_ceil(2))
                    .unwrap();
                buffers.dispatch(&mut ctx, &layout, "diagnose", 1).unwrap();
                let live_before_readback = ctx.resource_accounting().current_bytes;
                let captured =
                    committed_readback(&mut ctx, &buffers.output, 0, layout.output_bytes, &cancel)
                        .unwrap();
                validate_status(&captured).unwrap();
                let raw_size = (layout.pre_offset - STATUS_BYTES) as usize;
                assert_eq!(expected_words.len() * 4, raw_size);
                for (index, &expected) in expected_words.iter().enumerate() {
                    assert_eq!(word(&captured[STATUS_BYTES as usize..], index), expected);
                }
                compare(
                    &decode_rgb(&captured[layout.corrected_offset as usize..], &cancel).unwrap(),
                    &expected_corrected,
                );
                if save {
                    saved_live = live_before_readback;
                    saved_pre = decode_rgb(
                        &captured[layout.pre_offset as usize..layout.corrected_offset as usize],
                        &cancel,
                    )
                    .unwrap();
                    compare(&saved_pre, &expected_pre);
                } else {
                    assert_eq!(saved.peak_bytes(0) - layout.peak_bytes(0), layout.rgb_bytes);
                    assert_eq!(saved_live - live_before_readback, layout.rgb_bytes);
                    eprintln!(
                        "appearance live before submission: saved={saved_live}, replay={live_before_readback}, elided={}",
                        layout.rgb_bytes
                    );
                    buffers
                        .dispatch(&mut ctx, &layout, "replay", layout.count)
                        .unwrap();
                    let replay = committed_readback(
                        &mut ctx,
                        &buffers.output,
                        layout.corrected_offset,
                        layout.rgb_bytes,
                        &cancel,
                    )
                    .unwrap();
                    assert_eq!(saved_pre, decode_rgb(&replay, &cancel).unwrap());
                }
            }
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
        }
    }

    #[test]
    fn device_appearance_reports_first_channel_with_original_bits() {
        let Some(mut ctx) = gpu() else { return };
        let cancel = CancelToken::new();
        let appearance = appearance(true, true, &cancel);
        let nan = f32::from_bits(0x7fc12345);
        let mut rgb = vec![[0.1; 3]; 135];
        rgb[1][2] = -65505.0;
        rgb[128][0] = nan;
        rgb[134][1] = f32::INFINITY;
        for (raw16, index, kind, value) in [(true, 5, 3, -65505.0f32), (false, 384, 1, nan)] {
            let input = ForwardInput {
                extent: (135, 1),
                source: FrameSource::Rgb(&rgb, None),
                display: None,
                appearance: &appearance,
                ppisp_slot: 0,
                grid_slot: 0,
                raw16,
                round_pre_grid: false,
                save_pre_grid: false,
            };
            let layout = ForwardLayout::new(&input).unwrap();
            let buffers = stage(&mut ctx, &input, &layout, &cancel).unwrap();
            buffers
                .dispatch(&mut ctx, &layout, "forward", layout.count.div_ceil(2))
                .unwrap();
            buffers.dispatch(&mut ctx, &layout, "diagnose", 1).unwrap();
            let status =
                committed_readback(&mut ctx, &buffers.output, 0, STATUS_BYTES, &cancel).unwrap();
            assert_eq!(word(&status, 0), index);
            assert_eq!(word(&status, 2), kind);
            assert_eq!(word(&status, 3), value.to_bits());
            assert_eq!(
                validate_status(&status).unwrap_err().code(),
                ErrorCode::ValueOutOfRange
            );
        }
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
    }

    #[test]
    fn device_appearance_bridge_matches_cpu_loss_cotangent_and_update() {
        let Some(mut ctx) = gpu() else { return };
        let cancel = CancelToken::new();
        let raw = [[0.12, 0.3, 0.21], [0.62, 0.4, 0.32], [0.22, 0.43, 0.7]];
        let target = [[0.14, 0.22, 0.16], [0.51, 0.31, 0.23], [0.31, 0.24, 0.51]];
        let raw = raw.map(|rgb| rgb.map(half_round));
        let extent = (3, 1);
        let frame = 1;
        for (ppisp, grid) in [(true, false), (false, true), (true, true)] {
            let mut cpu = appearance(ppisp, grid, &cancel);
            let mut gpu = appearance(ppisp, grid, &cancel);
            let input = ForwardInput {
                appearance: &gpu,
                source: FrameSource::Rgb(&raw, None),
                display: None,
                ppisp_slot: 1,
                grid_slot: 1,
                extent,
                raw16: true,
                round_pre_grid: false,
                save_pre_grid: false,
            };
            assert!(
                run_bridge(&mut ctx, &input, 1, 64 << 20, &cancel, None)
                    .unwrap()
                    .is_none()
            );
            assert_eq!(ctx.pending_resource_counts().commands, 0);
            let corrected = run_bridge(&mut ctx, &input, 64 << 20, 64 << 20, &cancel, None)
                .unwrap()
                .expect("appearance bridge must run on this fixture");
            let expected = cpu
                .forward_training_rgb(raw.as_flattened(), frame, 1, 3)
                .unwrap();
            compare_channels(corrected.as_flattened(), &expected);
            let slot = cpu.slot_for_frame_index(frame).unwrap();
            let pre = if ppisp {
                let base = slot * 9;
                let params = cpu.ppisp_params[base..base + 9].first_chunk::<9>().unwrap();
                raw.map(|rgb| apply_ppisp_no_crf_no_vig_pixel(rgb, params))
            } else {
                raw
            };
            let upstream = |pixels: &[f32]| {
                pixels
                    .iter()
                    .zip(target.as_flattened())
                    .map(|(value, target)| value - target)
                    .collect::<Vec<_>>()
            };
            let cpu_raw_grad = cpu
                .backward_training_rgb(
                    &upstream(&expected),
                    raw.as_flattened(),
                    pre.as_flattened(),
                    frame,
                    1,
                    3,
                    &cancel,
                )
                .unwrap();
            let gpu_raw_grad = gpu
                .backward_training_rgb(
                    &upstream(corrected.as_flattened()),
                    raw.as_flattened(),
                    pre.as_flattened(),
                    frame,
                    1,
                    3,
                    &cancel,
                )
                .unwrap();
            compare_channels(&gpu_raw_grad, &cpu_raw_grad);
            let (cpu_ppisp_grad, cpu_grid_grad) = cpu.staged_rgb_gradients();
            let (gpu_ppisp_grad, gpu_grid_grad) = gpu.staged_rgb_gradients();
            compare_channels(gpu_ppisp_grad, cpu_ppisp_grad);
            compare_channels(gpu_grid_grad, cpu_grid_grad);
            cpu.prepare_optim_step(&cancel).unwrap();
            gpu.prepare_optim_step(&cancel).unwrap();
            cpu.publish_optim_step();
            gpu.publish_optim_step();
            compare_channels(&gpu.ppisp_params, &cpu.ppisp_params);
            compare_channels(&gpu.grid, &cpu.grid);
            compare_channels(&gpu.ppisp_accum, &cpu.ppisp_accum);
            compare_channels(&gpu.grid_accum, &cpu.grid_accum);
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
        }
    }
}
