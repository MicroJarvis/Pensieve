//! Native f32 SoA model consumption through the existing projection/sort/raster
//! owners. The adaptation is a bounded immutable per-view snapshot, not a new
//! trainable model or a device-resident optimizer. Historical SH0 APIs remain.
use crate::TrainingTileMask;
use crate::forward::{DeviceForwardState, SavedForward, TrainForwardState};
use crate::gpu_compositing::RetainedRasterInput;
use crate::gpu_raster_vjp::DeviceRasterGradients;
use crate::gpu_tiles::ProjectionRows;
use crate::gpu_view_color::ResidentColorAdjoints;
use crate::scene::NativeSnapshot;
use crate::sort_raster::{SortedTiles, TileOrder};
use crate::view_color::color_error;
use crate::{
    ColorSpace, CompositeImage, CpuProjectionVjp, CpuRasterScore, CpuRasterVjp, CpuSortRaster,
    CpuTileBuilder, DensifyAccumMode, ForwardStatePolicy, GpuProjectionVjp,
    GpuProjectionVjpOptions, GpuRasterScore, GpuRasterScoreOptions, GpuRasterVjp,
    GpuRasterVjpOptions, GpuSortRaster, GpuTileBuilder, GpuViewColor, ParameterGradient,
    PixelGradient, ProjectionVjpOptions, RasterPixelGradients, RasterScoreOptions,
    RasterScoreOutput, RasterVjpOptions, RasterVjpOutput, RenderPrimitive, RenderRequest,
    RenderThresholds, ScoreMapIdentity, SortedRaster, SourceGradient, TileBins,
    TrainingForwardOptions, TrainingForwardState, TrainingRenderBounds, ViewColorInput,
    ViewColorOptions, ViewColorOutput, evaluate_view_color,
};
use nalgebra::Vector3;
use sha2::{Digest, Sha256};
use spirula_core::{
    ActiveColorBasis, CancelToken, ColorBasis, DomainError, GaussianSplat, PinholeCamera, Quat,
    ReferenceModelTensors, SplatSet, WorkingColorSpace,
};
use spirula_gpu::GpuContext;
use std::sync::Arc;

const VIEW_COLOR_BACKWARD_CHUNK_ROWS: usize = 16_384;
const TRAINING_SORT_ONLY: bool = true;
const TRAINING_RETAIN_RASTER_INPUT: bool = true;

struct TensorHash<'a> {
    hash: &'a mut Sha256,
    block: [u8; 1024],
    used: usize,
}

impl<'a> TensorHash<'a> {
    fn new(hash: &'a mut Sha256) -> Self {
        Self {
            hash,
            block: [0; 1024],
            used: 0,
        }
    }

    fn push(&mut self, value: f32) {
        self.block[self.used..self.used + 4].copy_from_slice(&value.to_bits().to_le_bytes());
        self.used += 4;
        if self.used == self.block.len() {
            self.hash.update(self.block.as_slice());
            self.used = 0;
        }
    }

    fn finish(self) {
        self.hash.update(&self.block[..self.used]);
    }
}

#[test]
fn tensor_hash_chunks_preserve_original_little_endian_digest() {
    let mut expected = Sha256::new();
    let mut measured = Sha256::new();
    expected.update(b"native-model-prefix");
    measured.update(b"native-model-prefix");
    let mut payload = TensorHash::new(&mut measured);
    for index in 0..605 {
        let value = if index % 17 == 0 {
            -0.0
        } else {
            (index as f32 - 317.0) / 3.0
        };
        expected.update(value.to_bits().to_le_bytes());
        payload.push(value);
    }
    payload.finish();
    assert_eq!(measured.finalize(), expected.finalize());
}

/// A borrowed source. Input model (all capacity rows) remains caller-owned.
/// Storage color space is bound as metadata; display/image conversion is a
/// separate consumer, not an implicit clamp or color-space relabel here.
#[derive(Clone, Copy, Debug)]
pub struct NativeRenderRequest<'a> {
    camera: PinholeCamera,
    tensors: Option<ReferenceModelTensors<'a>>,
    count: usize,
    capacity: usize,
    basis: ActiveColorBasis,
    color_space: WorkingColorSpace,
    thresholds: RenderThresholds,
    cached_model_identity: Option<NativeModelIdentity>,
    device_rows: Option<DeviceModelRows<'a>>,
}

#[derive(Clone, Copy)]
pub struct DeviceModelRows<'a> {
    pub(crate) buffer: &'a spirula_gpu::BufferHandle,
    pub(crate) count: usize,
    pub(crate) stride: u32,
    pub(crate) bytes: u64,
    pub(crate) split_color: bool,
    basis: ColorBasis,
    identity: NativeModelIdentity,
}

impl std::fmt::Debug for DeviceModelRows<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DeviceModelRows")
            .field("count", &self.count)
            .field("stride", &self.stride)
            .finish_non_exhaustive()
    }
}

impl<'a> DeviceModelRows<'a> {
    pub fn adam_slot(
        buffer: &'a spirula_gpu::BufferHandle,
        count: usize,
        basis: ColorBasis,
        identity: NativeModelIdentity,
    ) -> Result<Self, DomainError> {
        let stride = (4 * (14 + basis.row_floats()) + 4) as u32;
        let bytes = (count as u64)
            .checked_mul(u64::from(stride) * 4)
            .filter(|&bytes| bytes > 0 && bytes <= u64::from(u32::MAX))
            .ok_or_else(|| color_error("invalid resident model binding range"))?;
        Ok(Self {
            buffer,
            count,
            stride,
            bytes,
            split_color: false,
            basis,
            identity,
        })
    }

    pub fn adam_slot_split_color(
        buffer: &'a spirula_gpu::BufferHandle,
        count: usize,
        basis: ColorBasis,
        identity: NativeModelIdentity,
    ) -> Result<Self, DomainError> {
        let mut rows = Self::adam_slot(buffer, count, basis, identity)?;
        rows.stride = 48;
        rows.split_color = true;
        Ok(rows)
    }
}

impl<'a> NativeRenderRequest<'a> {
    pub fn try_new(
        camera: PinholeCamera,
        tensors: ReferenceModelTensors<'a>,
        count: usize,
        basis: ActiveColorBasis,
        color_space: WorkingColorSpace,
        thresholds: RenderThresholds,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        let request = Self {
            camera,
            tensors: Some(tensors),
            count,
            capacity: tensors.means.len(),
            basis,
            color_space,
            thresholds,
            cached_model_identity: None,
            device_rows: None,
        };
        request.validate_tensors(cancel)?;
        Ok(request)
    }
    pub fn count(&self) -> usize {
        self.count
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    /// Share one source identity across operations on this immutable request.
    pub fn with_cached_source_digest(mut self, cancel: &CancelToken) -> Result<Self, DomainError> {
        self.cached_model_identity = Some(self.model_identity(cancel)?);
        Ok(self)
    }

    pub fn with_cached_model_identity(mut self, identity: NativeModelIdentity) -> Self {
        self.cached_model_identity = Some(identity);
        self
    }

    pub fn with_camera(mut self, camera: PinholeCamera) -> Self {
        self.camera = camera;
        self
    }
    /// GPU training kernels read parameters from the committed slot. Host
    /// tensors supply shape and are available to the staged render path.
    pub fn try_new_resident(
        camera: PinholeCamera,
        tensors: ReferenceModelTensors<'a>,
        basis: ActiveColorBasis,
        color_space: WorkingColorSpace,
        thresholds: RenderThresholds,
        rows: DeviceModelRows<'a>,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        cancel.check()?;
        if rows.basis != basis.stored() {
            return Err(color_error(
                "resident rows differ from the render model layout",
            ));
        }
        let request = Self {
            camera,
            tensors: Some(tensors),
            count: rows.count,
            capacity: tensors.means.len(),
            basis,
            color_space,
            thresholds,
            cached_model_identity: Some(rows.identity),
            device_rows: Some(rows),
        };
        request.validate_shape()?;
        Ok(request)
    }

    /// Training request backed solely by the committed GPU model slot.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new_device_resident(
        camera: PinholeCamera,
        capacity: usize,
        basis: ActiveColorBasis,
        color_space: WorkingColorSpace,
        thresholds: RenderThresholds,
        rows: DeviceModelRows<'a>,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        cancel.check()?;
        thresholds.validate()?;
        if rows.basis != basis.stored() || rows.count > capacity || capacity > i32::MAX as usize {
            return Err(color_error(
                "resident rows differ from the render model layout",
            ));
        }
        Ok(Self {
            camera,
            tensors: None,
            count: rows.count,
            capacity,
            basis,
            color_space,
            thresholds,
            cached_model_identity: Some(rows.identity),
            device_rows: Some(rows),
        })
    }

    fn host_tensors(&self) -> Result<ReferenceModelTensors<'a>, DomainError> {
        self.tensors
            .ok_or_else(|| color_error("render requires materialized model parameters"))
    }

    fn validate_shape(&self) -> Result<(), DomainError> {
        self.thresholds.validate()?;
        let cap = self.capacity();
        let t = self.host_tensors()?;
        if self.count == 0
            || self.count > cap
            || self.count > i32::MAX as usize
            || t.quats_wxyz.len() != cap
            || t.scales_log.len() != cap
            || t.opacities_logit.len() != cap
            || t.features_dc.len() != cap
            || cap.checked_mul(self.basis.stored().row_floats()) != Some(t.features_sh.len())
        {
            return Err(color_error(
                "native model shape differs from count/capacity/basis",
            ));
        }
        Ok(())
    }
    fn validate_tensors(&self, cancel: &CancelToken) -> Result<(), DomainError> {
        cancel.check()?;
        self.validate_shape()?;
        let cap = self.capacity();
        let t = self.host_tensors()?;
        for i in 0..cap {
            if i.is_multiple_of(1024) {
                cancel.check()?;
            }
            let stride = self.basis.stored().row_floats();
            let values = t.means[i]
                .iter()
                .chain(&t.quats_wxyz[i])
                .chain(t.scales_log[i].iter())
                .chain(std::iter::once(&t.opacities_logit[i]))
                .chain(t.features_dc[i].iter())
                .chain(&t.features_sh[i * stride..(i + 1) * stride]);
            if values.clone().any(|v| !v.is_finite())
                || (i >= self.count && values.clone().any(|v| v.to_bits() != 0))
                || (i < self.count && {
                    let norm = nalgebra::Vector4::from_row_slice(&t.quats_wxyz[i]).norm_squared();
                    !norm.is_finite() || norm <= 0.0
                })
            {
                return Err(color_error(
                    "native values must be finite, with fp32-normalizable active quaternions and positive-zero padding",
                ));
            }
        }
        cancel.check()
    }
    fn model_identity(&self, cancel: &CancelToken) -> Result<NativeModelIdentity, DomainError> {
        cancel.check()?;
        if let Some(identity) = self.cached_model_identity {
            return Ok(identity);
        }
        NativeModelIdentity::for_model(
            self.host_tensors()?,
            self.count,
            self.basis.stored(),
            self.color_space,
            cancel,
        )
    }
    fn digest(&self, model_identity: NativeModelIdentity) -> [u8; 32] {
        let mut hash = Sha256::new();
        hash.update(b"native-fp32-render-request-v3");
        hash.update(model_identity.as_bytes());
        for value in [
            u64::from(self.basis.sh_degree()),
            u64::from(self.camera.width()),
            u64::from(self.camera.height()),
        ] {
            hash.update(value.to_le_bytes());
        }
        for value in self
            .camera
            .intrinsics()
            .into_iter()
            .chain(self.camera.distortion().coefficients())
            .chain(self.camera.pose().rotation().iter().copied())
            .chain(self.camera.pose().translation().iter().copied())
            .chain([
                self.thresholds.alpha_cutoff,
                self.thresholds.early_out_transmittance,
            ])
        {
            hash.update(value.to_bits().to_le_bytes());
        }
        hash.finalize().into()
    }
    fn snapshot(
        &self,
        model_identity: NativeModelIdentity,
        cancel: &CancelToken,
    ) -> Result<RenderRequest, DomainError> {
        let tensors = self.host_tensors()?;
        let mut splats = Vec::with_capacity(self.count);
        for i in 0..self.count {
            if i.is_multiple_of(1024) {
                cancel.check()?;
            }
            splats.push(GaussianSplat::try_new(
                tensors.means[i].cast(),
                Quat::identity(),
                tensors.scales_log[i].cast(),
                f64::from(tensors.opacities_logit[i]),
                tensors.features_dc[i].cast(),
            )?);
        }
        let mut request = RenderRequest::try_new(
            self.camera,
            SplatSet::try_from_splats(splats)?,
            RenderPrimitive::Gaussian3d,
            ColorSpace::LinearRgb,
            0,
            self.thresholds,
        )?;
        request.native = Some(NativeSnapshot {
            raw_quats: tensors.quats_wxyz[..self.count].to_vec(),
            colors: vec![[0.0; 3]; self.count],
            source_digest: self.digest(model_identity),
        });
        Ok(request)
    }
    fn color_inputs(
        &self,
        bins: &crate::TileBins,
        upstream: Option<&RasterVjpOutput>,
        cancel: &CancelToken,
    ) -> Result<Vec<Option<ViewColorInput<'a>>>, DomainError> {
        self.color_inputs_range(bins, upstream, 0, self.count, cancel)
    }

    fn color_inputs_range(
        &self,
        bins: &crate::TileBins,
        upstream: Option<&RasterVjpOutput>,
        start: usize,
        end: usize,
        cancel: &CancelToken,
    ) -> Result<Vec<Option<ViewColorInput<'a>>>, DomainError> {
        if end < start || end > self.count {
            return Err(color_error("native color input range exceeds count"));
        }
        let tensors = self.host_tensors()?;
        let mut inputs = Vec::with_capacity(end - start);
        let direction_offset = self.direction_offset();
        let stride = self.basis.stored().row_floats();
        for i in start..end {
            if (i - start).is_multiple_of(256) {
                cancel.check()?;
            }
            inputs.push(bins.projected[i].map(|_| ViewColorInput {
                basis: self.basis,
                direction: tensors.means[i] + direction_offset,
                dc: tensors.features_dc[i],
                row: &tensors.features_sh[i * stride..(i + 1) * stride],
                upstream: upstream.map_or(Vector3::zeros(), |g| {
                    Vector3::from_row_slice(&g.gradients[i].color).cast()
                }),
            }));
        }
        Ok(inputs)
    }

    fn direction_offset(&self) -> Vector3<f32> {
        let view = self.camera.pose().rotation().transpose().cast::<f32>();
        let view_translation = -(view * self.camera.pose().translation().cast::<f32>());
        view.transpose() * view_translation
    }
}

#[derive(Clone, Copy, Debug)]
pub struct NativeRenderOptions {
    pub forward: TrainingForwardOptions,
    pub backward: GpuRasterVjpOptions,
    /// Total operation-local host peak, including saved forward in backward.
    /// Backward still stages against a scratch remainder: scratch bound is
    /// `backward_host_peak_bytes - retained_host_bound_bytes`, and the caller
    /// total is reduced by actual `state.retained_host_bytes` before that
    /// comparison and before inner per-kernel host checks.
    /// Borrowed source model, loss-gradient input and allocator/RSS excluded.
    pub max_host_bytes: u64,
    pub max_gpu_bytes: u64,
}
impl Default for NativeRenderOptions {
    fn default() -> Self {
        Self {
            forward: TrainingForwardOptions::default(),
            backward: GpuRasterVjpOptions::default(),
            max_host_bytes: 512 << 20,
            max_gpu_bytes: 512 << 20,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct NativeRenderBounds {
    pub forward_host_peak_bytes: u64,
    pub backward_host_peak_bytes: u64,
    pub gpu_peak_bytes: u64,
    pub gradient_payload_bytes: u64,
    pub snapshot_payload_bound_bytes: u64,
    pub retained_host_bound_bytes: u64,
}
impl NativeRenderBounds {
    pub fn for_request(
        request: &NativeRenderRequest<'_>,
        options: NativeRenderOptions,
    ) -> Result<Self, DomainError> {
        Self::for_model_shape(
            request.camera.width(),
            request.camera.height(),
            request.count(),
            request.capacity(),
            request.basis.stored(),
            options,
        )
    }

    pub fn for_model_shape(
        width: u32,
        height: u32,
        count: usize,
        capacity: usize,
        basis: ColorBasis,
        options: NativeRenderOptions,
    ) -> Result<Self, DomainError> {
        if options.forward.state_policy != ForwardStatePolicy::Save {
            return Err(color_error(
                "native backward currently requires Save policy",
            ));
        }
        if count == 0 || count > capacity || count > i32::MAX as usize {
            return Err(color_error("invalid native model count or capacity"));
        }
        let n = count as u64;
        let cap = capacity as u64;
        let base = TrainingRenderBounds::for_shape(width, height, n, options.forward)?;
        let snapshot = n
            .checked_mul((size_of::<GaussianSplat>() + 40) as u64)
            .and_then(|v| v.checked_add(4096))
            .ok_or_else(|| color_error("native snapshot bytes overflow"))?;
        let gradient = cap
            .checked_mul(14 + basis.row_floats() as u64)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| color_error("native gradient bytes overflow"))?;
        let (color_input, _, color_host, color_gpu) = crate::view_color_bounds(count as u32)?;
        let inputs = n * size_of::<Option<ViewColorInput<'_>>>() as u64;
        // Host stages are sequential: tile/sort/compose graph peak does not
        // retain the view-color packing/readback workspace, matching GPU's
        // max-across-stages device accounting. Color retains snapshot +
        // after-sort bins/sorted + max(descriptors+packed, color host peak).
        let sort_retained = crate::compositing::after_sort_retained_host_bytes(
            n,
            base.pair_bound,
            base.tiles,
            base.pixels,
        )?;
        let graph_stage = base
            .forward_host_peak_bytes
            .checked_add(snapshot)
            .ok_or_else(|| color_error("native forward graph bytes overflow"))?;
        let color_workspace = inputs
            .checked_add(color_input)
            .map(|pack| pack.max(color_host))
            .ok_or_else(|| color_error("native forward color pack overflow"))?;
        let color_stage = snapshot
            .checked_add(sort_retained)
            .and_then(|v| v.checked_add(color_workspace))
            .ok_or_else(|| color_error("native forward color bytes overflow"))?;
        let forward = graph_stage.max(color_stage);
        // Backward keeps saved forward retained; scratch is max of sequential
        // stage peaks shared with tightened_backward_scratch_bound.
        let backward_retained = base
            .forward_retained_host_bytes
            .checked_add(snapshot)
            .ok_or_else(|| color_error("native backward retained overflow"))?;
        let scratch = backward_scratch_stage_peak(
            n,
            cap,
            base.pair_bound,
            base.tiles,
            base.pixels,
            gradient,
        )?;
        let backward = backward_retained
            .checked_add(scratch)
            .ok_or_else(|| color_error("native backward peak overflow"))?;
        Ok(Self {
            forward_host_peak_bytes: forward,
            backward_host_peak_bytes: backward,
            gpu_peak_bytes: base
                .forward_gpu_peak_bytes
                .max(base.backward_gpu_peak_bytes)
                .max(color_gpu),
            gradient_payload_bytes: gradient,
            snapshot_payload_bound_bytes: snapshot,
            retained_host_bound_bytes: base
                .forward_retained_host_bytes
                .checked_add(snapshot)
                .ok_or_else(|| color_error("native retained bytes overflow"))?,
        })
    }
    fn admit(&self, options: NativeRenderOptions, backward: bool) -> Result<(), DomainError> {
        let host = if backward {
            self.backward_host_peak_bytes
        } else {
            self.forward_host_peak_bytes
        };
        let host_over = host > options.max_host_bytes;
        let gpu_over = self.gpu_peak_bytes > options.max_gpu_bytes;
        let state_over = self.retained_host_bound_bytes > options.forward.max_state_host_bytes;
        if host_over || gpu_over || state_over {
            let message = format!(
                "native render operation exceeds host/GPU bounds \
                 (phase_host={} forward_host={} max_host={} backward_host={} \
                 gpu_peak={} max_gpu={} retained={} max_state={})",
                host,
                self.forward_host_peak_bytes,
                options.max_host_bytes,
                self.backward_host_peak_bytes,
                self.gpu_peak_bytes,
                options.max_gpu_bytes,
                self.retained_host_bound_bytes,
                options.forward.max_state_host_bytes,
            );
            return Err(color_error(&message));
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct NativeForwardState {
    frame: NativeFrame,
    forward: TrainingForwardState,
}

/// GPU training forward data for the native owner.
#[derive(Debug)]
pub struct NativeTrainingForwardState {
    frame: NativeFrame,
    forward: NativeTrainingStorage,
    raster_input: Option<RetainedRasterInput>,
}

#[derive(Debug)]
enum NativeTrainingStorage {
    Full(TrainingForwardState),
    Compact(TrainForwardState),
    Device(DeviceForwardState),
}

#[derive(Debug)]
struct NativeFrame {
    request: NativeFrameRequest,
    model_identity: NativeModelIdentity,
    bounds: NativeRenderBounds,
    forward_options: TrainingForwardOptions,
    capacity: usize,
}

#[derive(Debug)]
enum NativeFrameRequest {
    Host(Arc<RenderRequest>),
    Resident(Arc<crate::scene::ResidentRenderFrame>),
}

impl NativeFrameRequest {
    fn input(&self) -> crate::scene::RenderInput<'_> {
        match self {
            Self::Host(request) => crate::scene::RenderInput::Host(request),
            Self::Resident(frame) => crate::scene::RenderInput::Resident(frame),
        }
    }
}

enum NativeSort {
    Full(SortedRaster),
    Train(SortedTiles),
}

impl NativeSort {
    fn order(&self, bins: &TileBins) -> TileOrder<'_> {
        match self {
            Self::Full(sorted) => sorted.order(),
            Self::Train(sorted) => sorted.order(bins),
        }
    }
}

impl NativeForwardState {
    /// Full-capacity, full-source-order native view radii. No allocation; caller
    /// owns accumulation across cameras and must preflight any collected buffer.
    /// Culled and inactive rows are zero. Values come from the projection stage,
    /// not from converting the pixel-space footprint.
    pub fn normalized_radii(&self) -> impl ExactSizeIterator<Item = f32> + '_ {
        self.frame.normalized_radii(ProjectionRows::Host(
            &self
                .forward
                .bins
                .as_ref()
                .expect("native Save bins")
                .projected,
        ))
    }
    pub fn image(&self) -> &CompositeImage {
        &self.forward.image
    }
    pub fn forward(&self) -> &TrainingForwardState {
        &self.forward
    }
    pub fn retained_host_bytes(&self) -> u64 {
        self.frame.retained_with(self.forward.retained_host_bytes)
    }
    pub fn bounds(&self) -> NativeRenderBounds {
        self.frame.bounds
    }
}

impl NativeTrainingForwardState {
    pub fn device_pair_count(&self) -> Option<u32> {
        match &self.forward {
            NativeTrainingStorage::Device(state) => Some(state.pair_count),
            _ => None,
        }
    }

    pub fn device_image(&self) -> Option<&crate::DeviceCompositeImage> {
        match &self.forward {
            NativeTrainingStorage::Device(state) => state.device_image.as_ref(),
            _ => None,
        }
    }

    pub fn materialize_image(
        &mut self,
        ctx: &mut GpuContext,
        cancel: &CancelToken,
    ) -> Result<&CompositeImage, DomainError> {
        if let NativeTrainingStorage::Device(state) = &mut self.forward {
            state.materialize_image(ctx, cancel)?;
        }
        Ok(self.image())
    }

    pub fn retains_gpu_raster_input(&self, ctx: &GpuContext) -> bool {
        self.raster_input
            .as_ref()
            .is_some_and(|input| input.is_on(ctx))
    }

    pub fn supports_device_raster_backward(&self, ctx: &GpuContext) -> bool {
        self.raster_input.as_ref().is_some_and(|input| {
            input.is_on(ctx) && GpuRasterVjp::supports_saved_device(ctx, self.saved(), input)
        })
    }

    fn saved(&self) -> SavedForward<'_> {
        match &self.forward {
            NativeTrainingStorage::Full(state) => SavedForward::Full(state),
            NativeTrainingStorage::Compact(state) => SavedForward::Train(state),
            NativeTrainingStorage::Device(state) => SavedForward::Device(state),
        }
    }

    /// Capacity-shaped radii for the materialized training path.
    ///
    /// When `device_radii` returns a handle, use that handle as the radius
    /// source for the device-loss training path.
    pub fn normalized_radii(&self) -> impl ExactSizeIterator<Item = f32> + '_ {
        self.frame
            .normalized_radii(self.saved().projected().expect("native Save projection"))
    }

    #[doc(hidden)]
    pub fn device_radii(&self) -> Option<EncodedProjectionRadii> {
        let ProjectionRows::Resident(output, rows) = self.saved().projected()? else {
            return None;
        };
        Some(EncodedProjectionRadii {
            output: output.clone(),
            rows,
            model_identity: self.frame.model_identity,
        })
    }

    pub fn image(&self) -> &CompositeImage {
        self.saved().image()
    }

    pub fn retained_host_bytes(&self) -> u64 {
        let bytes = match &self.forward {
            NativeTrainingStorage::Full(state) => state.retained_host_bytes,
            NativeTrainingStorage::Compact(state) => state.retained_host_bytes,
            NativeTrainingStorage::Device(state) => state.retained_host_bytes,
        };
        self.frame.retained_with(bytes)
    }

    pub fn validate_for_source(
        &self,
        source: &NativeRenderRequest<'_>,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        self.frame.validate_source(source, cancel)?;
        self.saved()
            .validate_for_request(self.frame.request.input())
    }

    pub fn backward_scratch_bound(&self) -> Result<u64, DomainError> {
        self.frame
            .backward_scratch_bound(&self.frame.bounds, self.saved())
    }
}

impl NativeFrame {
    fn normalized_radii<'a>(
        &self,
        projected: ProjectionRows<'a>,
    ) -> impl ExactSizeIterator<Item = f32> + 'a + use<'a> {
        (0..self.capacity).map(move |index| projected.radius(index).unwrap_or(0.0))
    }

    fn retained_with(&self, saved_bytes: u64) -> u64 {
        let snapshot_bytes = match &self.request {
            NativeFrameRequest::Host(request) => {
                let native = request.native.as_ref().expect("native");
                request.scene.len() * size_of::<GaussianSplat>()
                    + native.raw_quats.capacity() * 16
                    + native.colors.capacity() * 24
            }
            NativeFrameRequest::Resident(_) => 0,
        };
        saved_bytes + snapshot_bytes as u64 + 4096
    }
    fn validate_source(
        &self,
        source: &NativeRenderRequest<'_>,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        cancel.check()?;
        let digest = match &self.request {
            NativeFrameRequest::Host(request) => {
                request
                    .native
                    .as_ref()
                    .expect("native snapshot")
                    .source_digest
            }
            NativeFrameRequest::Resident(frame) => {
                if !source.device_rows.is_some_and(|rows| {
                    frame.model_slot
                        == (
                            rows.buffer.context_id(),
                            rows.buffer.generation(),
                            rows.buffer.id(),
                        )
                }) {
                    return Err(color_error(
                        "native backward requires the saved resident model slot",
                    ));
                }
                frame.source_digest
            }
        };
        if source.digest(source.model_identity(cancel)?) != digest {
            return Err(color_error(
                "native backward source differs from saved model/basis/camera/colors",
            ));
        }
        Ok(())
    }
}

/// Six full-capacity fp32 adjoint tensors; inactive rows and inactive SH
/// cells stay zero. Geometry and view-dependent mean gradients are summed.
#[derive(Debug)]
pub struct NativeModelGradients {
    pub means: Vec<Vector3<f32>>,
    pub quats_wxyz: Vec<[f32; 4]>,
    pub scales_log: Vec<Vector3<f32>>,
    pub opacities_logit: Vec<f32>,
    pub features_dc: Vec<Vector3<f32>>,
    pub features_sh: Vec<f32>,
    pub host_peak_bound_bytes: u64,
    model_identity: NativeModelIdentity,
}

enum ProjectionOutput {
    Dense(spirula_gpu::BufferHandle),
    Deferred(crate::gpu_projection_vjp::DeferredProjection),
}

pub struct EncodedProjectionGradients {
    output: ProjectionOutput,
    rows: usize,
    model_identity: NativeModelIdentity,
    raster_validation: Option<crate::gpu_raster_vjp::DeferredRasterValidation>,
}

pub struct EncodedProjectionRadii {
    output: spirula_gpu::BufferHandle,
    rows: usize,
    model_identity: NativeModelIdentity,
}

impl EncodedProjectionRadii {
    pub fn binding(
        &self,
        ctx: &GpuContext,
        rows: usize,
        model_identity: NativeModelIdentity,
    ) -> Result<(&spirula_gpu::BufferHandle, u64), DomainError> {
        if self.rows != rows
            || self.model_identity != model_identity
            || self.output.context_id() != ctx.id()
            || self.output.generation() != ctx.generation()
        {
            return Err(color_error(
                "queued projection radii differ from resident step",
            ));
        }
        Ok((&self.output, self.rows as u64 * 4))
    }
}

impl EncodedProjectionGradients {
    pub fn raster_validation(&self) -> Option<&crate::gpu_raster_vjp::DeferredRasterValidation> {
        self.raster_validation.as_ref()
    }

    /// Retained inputs for a single consumer of the resident slot.
    pub fn deferred_inputs(
        &self,
        source: u64,
    ) -> Option<impl Iterator<Item = (&spirula_gpu::BufferHandle, u64)>> {
        let ProjectionOutput::Deferred(data) = &self.output else {
            return None;
        };
        (source == data.source).then(|| {
            std::iter::once((&data.raster.0, data.raster.1))
                .chain(data.slots.iter().map(|(handle, size)| (handle, *size)))
        })
    }

    pub fn update_input(
        &self,
        ctx: &GpuContext,
        rows: usize,
        identity: NativeModelIdentity,
        source: u64,
    ) -> Result<(&spirula_gpu::BufferHandle, u64), DomainError> {
        if let ProjectionOutput::Deferred(data) = &self.output {
            if rows != self.rows
                || identity != self.model_identity
                || data.source != source
                || data.camera.context_id() != ctx.id()
                || data.camera.generation() != ctx.generation()
            {
                return Err(color_error(
                    "deferred projection differs from resident slot",
                ));
            }
            return Ok((&data.camera, 128));
        }
        self.binding(ctx, rows, identity)
    }

    /// Dense source-indexed FP32 rows with shader validation status in word 15.
    pub fn binding(
        &self,
        ctx: &GpuContext,
        rows: usize,
        model_identity: NativeModelIdentity,
    ) -> Result<(&spirula_gpu::BufferHandle, u64), DomainError> {
        let ProjectionOutput::Dense(output) = &self.output else {
            return Err(color_error("projection is deferred"));
        };
        if self.rows != rows
            || self.model_identity != model_identity
            || output.context_id() != ctx.id()
            || output.generation() != ctx.generation()
        {
            return Err(color_error(
                "queued projection gradients differ from resident step",
            ));
        }
        Ok((output, self.rows as u64 * 64))
    }
}

#[derive(Default)]
pub struct QueuedTrainingGradients {
    pub projection: Option<EncodedProjectionGradients>,
    pub colors: Vec<crate::EncodedViewColorChunk>,
}

/// Model-only identity, distinct from saved forward's camera/threshold digest.
/// Comparing identities is allocation-free; constructing one checks all shapes,
/// finite values, WXYZ validity and positive-zero capacity padding first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeModelIdentity([u8; 32]);
impl NativeModelIdentity {
    /// Runtime identity for one committed device slot. Exported host snapshots
    /// use the content digest constructed by `for_model`.
    pub fn for_device_step(
        device: spirula_gpu::DeviceHandle,
        slot: &spirula_gpu::BufferHandle,
        step: u64,
    ) -> Self {
        let mut hash = Sha256::new();
        hash.update(b"native-device-model-step-v1");
        for value in [
            device.context_id().get(),
            device.generation().get(),
            slot.id(),
            step,
        ] {
            hash.update(value.to_le_bytes());
        }
        Self(hash.finalize().into())
    }
    /// Stable digest bytes for source-bound metric/checkpoint provenance.
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    pub fn for_model(
        tensors: ReferenceModelTensors<'_>,
        count: usize,
        basis: ColorBasis,
        color_space: WorkingColorSpace,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        cancel.check()?;
        let cap = tensors.means.len();
        let stride = basis.row_floats();
        if count == 0
            || count > cap
            || count > i32::MAX as usize
            || tensors.quats_wxyz.len() != cap
            || tensors.scales_log.len() != cap
            || tensors.opacities_logit.len() != cap
            || tensors.features_dc.len() != cap
            || cap.checked_mul(stride) != Some(tensors.features_sh.len())
        {
            return Err(color_error("native model identity shape mismatch"));
        }
        let mut hash = Sha256::new();
        hash.update(b"native-model-only-f32-v1");
        for v in [
            count as u64,
            cap as u64,
            basis.sh_degree() as u64,
            basis.sb_lobes() as u64,
        ] {
            hash.update(v.to_le_bytes());
        }
        hash.update(color_space.gamut.name());
        hash.update([u8::from(color_space.linear)]);
        hash.update(color_space.transfer.name());
        let mut payload = TensorHash::new(&mut hash);
        for i in 0..cap {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            if i < count && tensors.quats_wxyz[i].iter().all(|x| *x == 0.0) {
                return Err(color_error(
                    "native model identity has zero active quaternion",
                ));
            }
            for v in tensors.means[i]
                .iter()
                .chain(&tensors.quats_wxyz[i])
                .chain(tensors.scales_log[i].iter())
                .chain(std::iter::once(&tensors.opacities_logit[i]))
                .chain(tensors.features_dc[i].iter())
                .chain(&tensors.features_sh[i * stride..(i + 1) * stride])
            {
                if !v.is_finite() || (i >= count && v.to_bits() != 0) {
                    return Err(color_error(
                        "native model identity requires finite values and zero padding",
                    ));
                }
                payload.push(*v);
            }
        }
        payload.finish();
        cancel.check()?;
        Ok(Self(hash.finalize().into()))
    }
}
impl NativeModelGradients {
    pub fn model_identity(&self) -> NativeModelIdentity {
        self.model_identity
    }

    /// Explicit raw-adjoint boundary for external differentiation/oracle input.
    /// Values are validated against the supplied current model. This is not an
    /// attestation that a renderer computed caller-supplied adjoints.
    pub fn bind_raw(
        tensors: ReferenceModelTensors<'_>,
        count: usize,
        basis: ColorBasis,
        color_space: WorkingColorSpace,
        adjoints: ReferenceModelTensors<'_>,
        max_host_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        let identity = NativeModelIdentity::for_model(tensors, count, basis, color_space, cancel)?;
        let cap = tensors.means.len();
        let stride = basis.row_floats();
        let bytes = (cap as u64)
            .checked_mul((14 + stride) as u64 * 4)
            .and_then(|v| v.checked_add(512))
            .ok_or_else(|| color_error("native adjoint bytes overflow"))?;
        if bytes > max_host_bytes {
            return Err(color_error("native adjoint copy exceeds host budget"));
        }
        if adjoints.means.len() != cap
            || adjoints.quats_wxyz.len() != cap
            || adjoints.scales_log.len() != cap
            || adjoints.opacities_logit.len() != cap
            || adjoints.features_dc.len() != cap
            || adjoints.features_sh.len() != cap * stride
        {
            return Err(color_error("native adjoint shape mismatch"));
        }
        for i in 0..cap {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            for v in adjoints.means[i]
                .iter()
                .chain(&adjoints.quats_wxyz[i])
                .chain(adjoints.scales_log[i].iter())
                .chain(std::iter::once(&adjoints.opacities_logit[i]))
                .chain(adjoints.features_dc[i].iter())
                .chain(&adjoints.features_sh[i * stride..(i + 1) * stride])
            {
                if !v.is_finite() || (i >= count && v.to_bits() != 0) {
                    return Err(color_error(
                        "native adjoints must be finite with zero padding",
                    ));
                }
            }
        }
        let result = Self {
            means: adjoints.means.to_vec(),
            quats_wxyz: adjoints.quats_wxyz.to_vec(),
            scales_log: adjoints.scales_log.to_vec(),
            opacities_logit: adjoints.opacities_logit.to_vec(),
            features_dc: adjoints.features_dc.to_vec(),
            features_sh: adjoints.features_sh.to_vec(),
            host_peak_bound_bytes: bytes,
            model_identity: identity,
        };
        cancel.check()?;
        Ok(result)
    }
}

pub struct NativeRenderer;
impl NativeRenderer {
    pub fn forward_cpu(
        source: &NativeRenderRequest<'_>,
        options: NativeRenderOptions,
        cancel: &CancelToken,
    ) -> Result<NativeForwardState, DomainError> {
        Self::forward_cpu_for_training_with_tile_mask(source, options, None, cancel)
    }

    /// CPU training forward with optional tile skipping for a raw supervision mask.
    pub fn forward_cpu_for_training_with_tile_mask(
        source: &NativeRenderRequest<'_>,
        options: NativeRenderOptions,
        mask: Option<TrainingTileMask>,
        cancel: &CancelToken,
    ) -> Result<NativeForwardState, DomainError> {
        cancel.check()?;
        if source.device_rows.is_some() {
            return Err(color_error(
                "CPU forward requires materialized model parameters",
            ));
        }
        let mut bounds = NativeRenderBounds::for_request(source, options)?;
        let mask_bytes = if let Some(mask) = &mask {
            mask.validate_grid(
                source.camera.width(),
                source.camera.height(),
                options.forward.composite.tile.tile_size,
            )?;
            mask.host_bytes()
        } else {
            0
        };
        bounds.forward_host_peak_bytes += 2 * mask_bytes;
        bounds.backward_host_peak_bytes += mask_bytes;
        bounds.retained_host_bound_bytes += mask_bytes;
        bounds.admit(options, false)?;
        let model_identity = source.model_identity(cancel)?;
        let mut request = source.snapshot(model_identity, cancel)?;
        let mut composite =
            crate::forward::preflight_with_tile_mask(&request, options.forward, mask_bytes)?;
        // Enforce the bound shared with sorting before tile pair emission.
        composite.tile.max_pairs = composite.tile.max_pairs.min(composite.sort.max_pairs);
        let bins = CpuTileBuilder::build_with_training_tile_mask(&request, composite.tile, mask)?;
        cancel.check()?;
        let sorted = CpuSortRaster::build(&bins, source.thresholds.alpha_cutoff, composite.sort)?;
        cancel.check()?;
        let inputs = source.color_inputs(&bins, None, cancel)?;
        let outputs = cpu_colors(&inputs, cancel)?;
        drop(inputs);
        assign_colors(&mut request, &outputs);
        drop(outputs);
        let image = crate::compositing::compose_from_sorted_cancellable(
            &bins,
            &sorted,
            &request.native.as_ref().expect("native").colors,
            source.thresholds.alpha_cutoff,
            source.thresholds.early_out_transmittance,
            composite,
            cancel,
        )?;
        let forward = crate::forward::finish_state(&request, options.forward, bins, sorted, image)?;
        cancel.check()?;
        Ok(NativeForwardState {
            frame: NativeFrame {
                request: NativeFrameRequest::Host(Arc::new(request)),
                model_identity,
                bounds,
                forward_options: options.forward,
                capacity: source.capacity(),
            },
            forward,
        })
    }
    pub fn forward_gpu(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        options: NativeRenderOptions,
        cancel: &CancelToken,
    ) -> Result<NativeForwardState, DomainError> {
        let (frame, bins, sorted, image, _) =
            Self::build_gpu_frame(ctx, source, options, true, false, None, cancel)?;
        let NativeSort::Full(sorted) = sorted else {
            unreachable!("full GPU forward requires coverage");
        };
        let forward = crate::forward::finish_state(
            frame.request.input().host()?,
            options.forward,
            bins,
            sorted,
            image,
        )?;
        cancel.check()?;
        Ok(NativeForwardState { frame, forward })
    }

    /// GPU training entry with coverage numerics checked by the compositor.
    pub fn forward_gpu_for_training(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        options: NativeRenderOptions,
        cancel: &CancelToken,
    ) -> Result<NativeTrainingForwardState, DomainError> {
        Self::forward_gpu_for_training_with_tile_mask(ctx, source, options, None, cancel)
    }

    /// Training forward with optional tile skipping for a raw supervision mask.
    pub fn forward_gpu_for_training_with_tile_mask(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        options: NativeRenderOptions,
        mask: Option<TrainingTileMask>,
        cancel: &CancelToken,
    ) -> Result<NativeTrainingForwardState, DomainError> {
        Self::forward_gpu_training(
            ctx,
            source,
            options,
            TRAINING_RETAIN_RASTER_INPUT,
            mask,
            false,
            cancel,
        )
    }

    #[doc(hidden)]
    pub fn forward_gpu_for_training_with_retained_input(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        options: NativeRenderOptions,
        retain_raster_input: bool,
        cancel: &CancelToken,
    ) -> Result<NativeTrainingForwardState, DomainError> {
        Self::forward_gpu_training(
            ctx,
            source,
            options,
            retain_raster_input,
            None,
            false,
            cancel,
        )
    }

    /// Retains device visibility and radii when the resident forward succeeds.
    #[doc(hidden)]
    pub fn forward_gpu_for_device_loss(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        options: NativeRenderOptions,
        cancel: &CancelToken,
    ) -> Result<NativeTrainingForwardState, DomainError> {
        Self::forward_gpu_training(ctx, source, options, true, None, true, cancel)
    }

    #[doc(hidden)]
    pub fn forward_gpu_with_recorded_tile_emission(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        options: NativeRenderOptions,
        cancel: &CancelToken,
    ) -> Result<NativeTrainingForwardState, DomainError> {
        Self::forward_gpu_recorded(ctx, source, options, false, cancel)
    }

    #[doc(hidden)]
    pub fn encode_gpu_training_forward(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        mut options: NativeRenderOptions,
        cancel: &CancelToken,
    ) -> Result<NativeTrainingForwardState, DomainError> {
        let macro_bins = options.forward.composite.tile.tile_size
            == crate::gpu_compositing::RASTER_TILE_SIZE
            && std::env::var_os("SPIRULA_RESIDENT_MACRO_BINS").is_some_and(|value| value == "1");
        if macro_bins {
            let tile_size = options.forward.composite.tile.tile_size;
            options.forward.composite.tile.tile_size = crate::gpu_compositing::MACRO_BIN_SIZE;
            match Self::forward_gpu_recorded(ctx, source, options, true, cancel) {
                Err(error)
                    if matches!(
                        error.code(),
                        spirula_core::ErrorCode::AllocationFailed
                            | spirula_core::ErrorCode::NoAdapter
                    ) =>
                {
                    options.forward.composite.tile.tile_size = tile_size;
                }
                result => return result,
            }
        }
        Self::forward_gpu_recorded(ctx, source, options, true, cancel)
    }

    fn forward_gpu_recorded(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        options: NativeRenderOptions,
        append_consumers: bool,
        cancel: &CancelToken,
    ) -> Result<NativeTrainingForwardState, DomainError> {
        let rows = source.device_rows.ok_or_else(|| {
            crate::tiles::error(
                spirula_core::ErrorCode::InvalidArgument,
                "model_rows",
                "recorded tile emission requires resident model rows",
            )
        })?;
        drop(ctx.begin_training_recording(0, cancel)?);
        let result = Self::build_device_training_frame(
            ctx,
            source,
            rows,
            options,
            (true, Some(append_consumers)),
            cancel,
        );
        if result.is_err() {
            ctx.abandon_unsubmitted_pending();
        }
        result
    }

    fn forward_gpu_training(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        options: NativeRenderOptions,
        retain_raster_input: bool,
        mask: Option<TrainingTileMask>,
        defer_image: bool,
        cancel: &CancelToken,
    ) -> Result<NativeTrainingForwardState, DomainError> {
        if !TRAINING_SORT_ONLY && mask.is_none() {
            let NativeForwardState { frame, forward } =
                Self::forward_gpu(ctx, source, options, cancel)?;
            return Ok(NativeTrainingForwardState {
                frame,
                forward: NativeTrainingStorage::Full(forward),
                raster_input: None,
            });
        }
        if let Some(rows) = source
            .device_rows
            .filter(|_| retain_raster_input && mask.is_none())
        {
            let pending = ctx.pending_resource_counts();
            if pending.commands != 0
                || pending.stagings != 0
                || pending.buffers != 0
                || pending.textures != 0
            {
                return Err(crate::tiles::error(
                    spirula_core::ErrorCode::InvalidArgument,
                    "pending_queue",
                    "device forward requires an empty unsubmitted queue",
                ));
            }
            let macro_bins = defer_image
                && options.forward.composite.tile.tile_size
                    == crate::gpu_compositing::RASTER_TILE_SIZE
                && std::env::var_os("SPIRULA_RESIDENT_MACRO_BINS")
                    .is_some_and(|value| value == "1");
            let result = if macro_bins {
                let mut macro_options = options;
                macro_options.forward.composite.tile.tile_size =
                    crate::gpu_compositing::MACRO_BIN_SIZE;
                match Self::build_device_training_frame(
                    ctx,
                    source,
                    rows,
                    macro_options,
                    (defer_image, None),
                    cancel,
                ) {
                    Err(error)
                        if matches!(
                            error.code(),
                            spirula_core::ErrorCode::AllocationFailed
                                | spirula_core::ErrorCode::NoAdapter
                        ) =>
                    {
                        ctx.abandon_unsubmitted_pending();
                        Self::build_device_training_frame(
                            ctx,
                            source,
                            rows,
                            options,
                            (defer_image, None),
                            cancel,
                        )
                    }
                    result => result,
                }
            } else {
                Self::build_device_training_frame(
                    ctx,
                    source,
                    rows,
                    options,
                    (defer_image, None),
                    cancel,
                )
            }
            .and_then(|mut state| {
                if !defer_image {
                    state.materialize_image(ctx, cancel)?;
                }
                Ok(state)
            });
            return match result {
                Ok(state) => Ok(state),
                Err(error) => {
                    ctx.abandon_unsubmitted_pending();
                    if source.tensors.is_some()
                        && matches!(
                            error.code(),
                            spirula_core::ErrorCode::AllocationFailed
                                | spirula_core::ErrorCode::NoAdapter
                        )
                    {
                        Self::finish_host_training_frame(
                            ctx,
                            source,
                            options,
                            retain_raster_input,
                            mask,
                            cancel,
                        )
                    } else {
                        Err(error)
                    }
                }
            };
        }
        Self::finish_host_training_frame(ctx, source, options, retain_raster_input, mask, cancel)
    }

    fn finish_host_training_frame(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        options: NativeRenderOptions,
        retain_raster_input: bool,
        mask: Option<TrainingTileMask>,
        cancel: &CancelToken,
    ) -> Result<NativeTrainingForwardState, DomainError> {
        let (frame, bins, sorted, image, raster_input) = Self::build_gpu_frame(
            ctx,
            source,
            options,
            false,
            retain_raster_input,
            mask,
            cancel,
        )?;
        let NativeSort::Train(sorted) = sorted else {
            unreachable!("training GPU forward requires sorted tiles");
        };
        let NativeFrameRequest::Host(request) = &frame.request else {
            unreachable!("host GPU forward requires a snapshot");
        };
        let forward = TrainForwardState::finish(request, options.forward, bins, sorted, image)?;
        cancel.check()?;
        Ok(NativeTrainingForwardState {
            frame,
            forward: NativeTrainingStorage::Compact(forward),
            raster_input,
        })
    }

    fn build_device_training_frame(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        rows: DeviceModelRows<'_>,
        options: NativeRenderOptions,
        (device_radii, recorded_emission): (bool, Option<bool>),
        cancel: &CancelToken,
    ) -> Result<NativeTrainingForwardState, DomainError> {
        cancel.check()?;
        let bounds = NativeRenderBounds::for_request(source, options)?;
        bounds.admit(options, false)?;
        let model_identity = source.model_identity(cancel)?;
        let request = Arc::new(crate::scene::ResidentRenderFrame {
            device_radii,
            camera: source.camera,
            count: source.count,
            thresholds: source.thresholds,
            source_digest: source.digest(model_identity),
            model_slot: (
                rows.buffer.context_id(),
                rows.buffer.generation(),
                rows.buffer.id(),
            ),
        });
        let mut composite = crate::forward::preflight_input(
            crate::scene::RenderInput::Resident(&request),
            options.forward,
            0,
        )?;
        composite.tile.max_pairs = composite.tile.max_pairs.min(composite.sort.max_pairs);
        let recorded_raster_limits = if let Some(append_consumers) = recorded_emission {
            let (width, height) = (source.camera.width(), source.camera.height());
            let (tiles_x, tiles_y) = composite.tile.dimensions(width, height, source.count)?;
            if u64::from(tiles_x) * u64::from(tiles_y)
                > composite.sort.max_tiles.min(u64::from(u32::MAX))
                || u64::from(width) * u64::from(height)
                    > composite.sort.max_pixels.min(u64::from(u32::MAX))
            {
                return Err(crate::sort_raster::range("extent"));
            }
            Some(crate::gpu_tiles::RecordedRasterLimits {
                append_consumers,
                forward_tests: composite.sort.max_raster_tests,
                macro_backward_visits: (composite.tile.tile_size
                    == crate::gpu_compositing::MACRO_BIN_SIZE)
                    .then_some(
                        options
                            .backward
                            .max_candidate_visits
                            .min(u64::from(u32::MAX)),
                    ),
            })
        } else {
            None
        };
        let tiles = GpuTileBuilder::build_device(
            ctx,
            &request,
            composite.tile,
            rows,
            recorded_raster_limits,
            cancel,
        )?;
        if device_radii && tiles.bin_size == crate::gpu_compositing::MACRO_BIN_SIZE {
            let visits = u64::from(tiles.pair_count) * u64::from(tiles.bin_size).pow(2);
            if tiles.raster_tests > composite.sort.max_raster_tests
                || visits
                    > options
                        .backward
                        .max_candidate_visits
                        .min(u64::from(u32::MAX))
            {
                return Err(crate::tiles::error(
                    spirula_core::ErrorCode::AllocationFailed,
                    "candidate_visits",
                    "resident macro bins exceed the raster work budget",
                ));
            }
        }
        let tile_count = u64::from(tiles.tiles_x) * u64::from(tiles.tiles_y);
        let pixels = u64::from(source.camera.width()) * u64::from(source.camera.height());
        if tile_count > composite.sort.max_tiles
            || tile_count > u64::from(u32::MAX)
            || pixels > composite.sort.max_pixels
            || pixels > u64::from(u32::MAX)
        {
            return Err(crate::sort_raster::range("extent"));
        }
        if tiles.raster_tests > composite.sort.max_raster_tests {
            return Err(crate::sort_raster::range("raster_tests"));
        }
        let sorted = GpuSortRaster::encode_device(ctx, &tiles, composite.sort, cancel)?;
        let colors = GpuViewColor::encode_resident(
            ctx,
            rows,
            source.basis,
            source.direction_offset(),
            tiles.projection.rows(),
            None,
            false,
            0..source.count,
            ViewColorOptions {
                max_host_bytes: options.max_host_bytes,
                max_gpu_bytes: options.max_gpu_bytes,
            },
            cancel,
        )?;
        let (image, raster_input) = crate::gpu_compositing::compose_device(
            ctx,
            &tiles,
            &sorted,
            &colors,
            &request,
            composite,
            options.max_gpu_bytes,
            options.backward.max_gpu_bytes,
            cancel,
        )?;
        let forward = DeviceForwardState::finish(&request, options.forward, tiles, image)?;
        Ok(NativeTrainingForwardState {
            frame: NativeFrame {
                request: NativeFrameRequest::Resident(request),
                model_identity,
                bounds,
                forward_options: options.forward,
                capacity: source.capacity(),
            },
            forward: NativeTrainingStorage::Device(forward),
            raster_input: Some(raster_input),
        })
    }

    fn build_gpu_frame(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        options: NativeRenderOptions,
        with_coverage: bool,
        retain_raster_input: bool,
        mask: Option<TrainingTileMask>,
        cancel: &CancelToken,
    ) -> Result<
        (
            NativeFrame,
            TileBins,
            NativeSort,
            CompositeImage,
            Option<RetainedRasterInput>,
        ),
        DomainError,
    > {
        cancel.check()?;
        let mut bounds = NativeRenderBounds::for_request(source, options)?;
        let mask_bytes = if let Some(mask) = &mask {
            mask.validate_grid(
                source.camera.width(),
                source.camera.height(),
                options.forward.composite.tile.tile_size,
            )?;
            mask.host_bytes()
        } else {
            0
        };
        bounds.forward_host_peak_bytes += 2 * mask_bytes;
        bounds.retained_host_bound_bytes += mask_bytes;
        bounds.gpu_peak_bytes += 3 * mask_bytes;
        bounds.admit(options, false)?;
        let model_identity = source.model_identity(cancel)?;
        let mut request = source.snapshot(model_identity, cancel)?;
        let mut composite =
            crate::forward::preflight_with_tile_mask(&request, options.forward, mask_bytes)?;
        // Enforce the bound shared with sorting before tile pair emission.
        composite.tile.max_pairs = composite.tile.max_pairs.min(composite.sort.max_pairs);
        let (bins, tiles) = GpuTileBuilder::build_training(
            ctx,
            &request,
            composite.tile,
            mask,
            source.device_rows,
            cancel,
        )?;
        let (sorted, sort) = if with_coverage {
            let (raster, metrics) = GpuSortRaster::build_cancellable(
                ctx,
                &bins,
                source.thresholds.alpha_cutoff,
                composite.sort,
                cancel,
            )?;
            (NativeSort::Full(raster), metrics)
        } else {
            let result = GpuSortRaster::build_with_coverage(
                ctx,
                &bins,
                source.thresholds.alpha_cutoff,
                composite.sort,
                false,
                cancel,
            )?;
            (NativeSort::Train(result.tiles), result.metrics)
        };
        let color_options = ViewColorOptions {
            max_host_bytes: options.max_host_bytes,
            max_gpu_bytes: options.max_gpu_bytes,
        };
        if let Some(rows) = source.device_rows {
            GpuViewColor::forward_resident(
                ctx,
                rows,
                source.basis,
                source.direction_offset(),
                &bins,
                &mut request.native.as_mut().expect("native").colors,
                color_options,
                cancel,
            )?;
        } else {
            let inputs = source.color_inputs(&bins, None, cancel)?;
            let (outputs, _) = GpuViewColor::run(ctx, inputs, color_options, cancel)?;
            assign_colors(&mut request, &outputs);
        }
        let result = crate::gpu_compositing::dispatch_composite_retaining(
            ctx,
            &bins,
            sorted.order(&bins),
            &request.native.as_ref().expect("native").colors,
            source.thresholds.alpha_cutoff,
            source.thresholds.early_out_transmittance,
            composite,
            tiles.accounted_peak_bound_bytes,
            sort.accounted_peak_bound_bytes,
            tiles.dispatch_count + sort.dispatch_count + 1,
            bounds.forward_host_peak_bytes,
            !with_coverage,
            retain_raster_input.then_some(options.max_gpu_bytes),
            cancel,
        );
        if result.is_err() {
            ctx.abandon_unsubmitted_pending();
        }
        let (image, _, raster_input) = result?;
        Ok((
            NativeFrame {
                request: NativeFrameRequest::Host(Arc::new(request)),
                model_identity,
                bounds,
                forward_options: options.forward,
                capacity: source.capacity(),
            },
            bins,
            sorted,
            image,
            raster_input,
        ))
    }
    pub fn backward_cpu(
        source: &NativeRenderRequest<'_>,
        state: &NativeForwardState,
        pixels: &[PixelGradient],
        options: NativeRenderOptions,
        cancel: &CancelToken,
    ) -> Result<NativeModelGradients, DomainError> {
        Self::backward_cpu_with_raster_gradients(source, state, pixels, options, cancel, |_| Ok(()))
    }

    /// Borrow the validated single-view raster rows before the projection VJP.
    /// Rows follow dense active-model source order, including zero rows for
    /// culled sources. `SourceGradient::opacity` is the original raster `f64`
    /// derivative with respect to projected opacity.
    ///
    /// The callback adds no renderer allocation. Stage any results until the
    /// full backward and enclosing training transaction succeed.
    pub fn backward_cpu_with_raster_gradients(
        source: &NativeRenderRequest<'_>,
        state: &NativeForwardState,
        pixels: &[PixelGradient],
        options: NativeRenderOptions,
        cancel: &CancelToken,
        observe: impl FnOnce(&[SourceGradient]) -> Result<(), DomainError>,
    ) -> Result<NativeModelGradients, DomainError> {
        cancel.check()?;
        if source.device_rows.is_some() {
            return Err(color_error(
                "CPU backward requires materialized model parameters",
            ));
        }
        let bounds = NativeRenderBounds::for_request(
            source,
            NativeRenderOptions {
                forward: state.frame.forward_options,
                ..options
            },
        )?;
        let scratch_host = backward_scratch_host_limit(
            &bounds,
            state.retained_host_bytes(),
            tightened_backward_scratch_bound(&bounds, state)?,
            options,
        )?;
        state.frame.validate_source(source, cancel)?;
        let raster = CpuRasterVjp::run_cancellable(
            state.frame.request.input().host()?,
            &state.forward,
            pixels,
            RasterVjpOptions {
                max_host_bytes: scratch_host,
            },
            cancel,
        )?;
        observe(&raster.gradients)?;
        let geometry = CpuProjectionVjp::run_cancellable(
            state.frame.request.input().host()?,
            &raster,
            ProjectionVjpOptions {
                max_host_bytes: scratch_host,
            },
            cancel,
        )?;
        let mut grads = seed_pose_gradients(
            source,
            state.frame.model_identity,
            &geometry,
            bounds,
            cancel,
        )?;
        drop(geometry);
        apply_chunked_view_color_cpu(
            source,
            state.forward.bins.as_ref().expect("saved"),
            &raster,
            &mut grads,
            cancel,
        )?;
        drop(raster);
        Ok(grads)
    }
    /// Consume a pixel score map into per-source densify raster statistics.
    /// Does not touch parameter gradients. Map identity must be declared.
    pub fn raster_score_cpu(
        source: &NativeRenderRequest<'_>,
        state: &NativeForwardState,
        score_map: &[f32],
        mode: DensifyAccumMode,
        identity: ScoreMapIdentity,
        options: NativeRenderOptions,
        cancel: &CancelToken,
    ) -> Result<RasterScoreOutput, DomainError> {
        cancel.check()?;
        // Saved forward is already caller-resident; do not re-admit the full
        // native forward host peak against the score scratch remainder.
        state.frame.validate_source(source, cancel)?;
        CpuRasterScore::run(
            &state.forward,
            score_map,
            mode,
            identity,
            RasterScoreOptions {
                max_host_bytes: options.max_host_bytes,
                max_tile_area_visits: options.backward.max_candidate_visits,
                arithmetic: crate::ScoreArithmetic::DeviceF32,
                ..RasterScoreOptions::default()
            },
            cancel,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn raster_score_gpu(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        state: &NativeForwardState,
        score_map: &[f32],
        mode: DensifyAccumMode,
        identity: ScoreMapIdentity,
        options: NativeRenderOptions,
        cancel: &CancelToken,
    ) -> Result<RasterScoreOutput, DomainError> {
        Self::raster_score_gpu_saved(
            ctx,
            source,
            &state.frame,
            SavedForward::Full(&state.forward),
            None,
            crate::gpu_raster_score::RasterScoreInput::Host(score_map),
            mode,
            identity,
            options,
            cancel,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn raster_score_gpu_for_training(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        state: &NativeTrainingForwardState,
        score_map: &[f32],
        mode: DensifyAccumMode,
        identity: ScoreMapIdentity,
        options: NativeRenderOptions,
        cancel: &CancelToken,
    ) -> Result<RasterScoreOutput, DomainError> {
        Self::raster_score_gpu_saved(
            ctx,
            source,
            &state.frame,
            state.saved(),
            state.raster_input.as_ref(),
            crate::gpu_raster_score::RasterScoreInput::Host(score_map),
            mode,
            identity,
            options,
            cancel,
        )
    }

    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn raster_score_device_adjoint_for_training(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        state: &NativeTrainingForwardState,
        adjoints: (&spirula_gpu::BufferHandle, bool),
        mode: DensifyAccumMode,
        identity: ScoreMapIdentity,
        options: NativeRenderOptions,
        cancel: &CancelToken,
    ) -> Result<RasterScoreOutput, DomainError> {
        Self::raster_score_gpu_saved(
            ctx,
            source,
            &state.frame,
            state.saved(),
            state.raster_input.as_ref(),
            crate::gpu_raster_score::RasterScoreInput::DeviceAdjoints {
                buffer: adjoints.0,
                square: adjoints.1,
            },
            mode,
            identity,
            options,
            cancel,
        )
    }

    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn encode_raster_score_device_adjoint(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        state: &NativeTrainingForwardState,
        adjoints: (&spirula_gpu::BufferHandle, bool),
        mode: DensifyAccumMode,
        identity: ScoreMapIdentity,
        options: NativeRenderOptions,
        cancel: &CancelToken,
    ) -> Result<crate::EncodedRasterScore, DomainError> {
        cancel.check()?;
        state.frame.validate_source(source, cancel)?;
        let retained = state.raster_input.as_ref().filter(|input| input.is_on(ctx));
        let (score, _) = GpuRasterScore::encode_saved(
            ctx,
            state.frame.request.input(),
            state.saved(),
            retained,
            crate::gpu_raster_score::RasterScoreInput::DeviceAdjoints {
                buffer: adjoints.0,
                square: adjoints.1,
            },
            mode,
            identity,
            Self::raster_score_options(options),
            true,
            cancel,
        )?;
        Ok(score)
    }

    #[allow(clippy::too_many_arguments)]
    fn raster_score_gpu_saved(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        frame: &NativeFrame,
        forward: SavedForward<'_>,
        retained_input: Option<&RetainedRasterInput>,
        score_map: crate::gpu_raster_score::RasterScoreInput<'_>,
        mode: DensifyAccumMode,
        identity: ScoreMapIdentity,
        options: NativeRenderOptions,
        cancel: &CancelToken,
    ) -> Result<RasterScoreOutput, DomainError> {
        cancel.check()?;
        // Saved forward is already caller-resident; score budgets are enforced
        // by GpuRasterScore against options.max_* only.
        frame.validate_source(source, cancel)?;
        let retained_input = retained_input.filter(|input| input.is_on(ctx));
        let (out, _) = GpuRasterScore::run_saved(
            ctx,
            frame.request.input(),
            forward,
            retained_input,
            score_map,
            mode,
            identity,
            Self::raster_score_options(options),
            cancel,
        )?;
        Ok(out)
    }

    fn raster_score_options(options: NativeRenderOptions) -> GpuRasterScoreOptions {
        GpuRasterScoreOptions {
            cpu: RasterScoreOptions {
                max_host_bytes: options.max_host_bytes,
                max_tile_area_visits: options.backward.max_candidate_visits,
                ..RasterScoreOptions::default()
            },
            max_gpu_bytes: options.max_gpu_bytes,
        }
    }

    pub fn backward_gpu(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        state: &NativeForwardState,
        pixels: &[PixelGradient],
        options: NativeRenderOptions,
        cancel: &CancelToken,
    ) -> Result<NativeModelGradients, DomainError> {
        Self::backward_gpu_with_raster_gradients(
            ctx,
            source,
            state,
            pixels,
            options,
            cancel,
            |_| Ok(()),
        )
    }

    /// Borrow the validated single-view raster rows from the existing GPU
    /// readback before the projection VJP. Rows follow dense active-model
    /// source order. `SourceGradient::opacity` is the decoded raster `f32`
    /// derivative widened exactly to `f64`.
    ///
    /// The callback adds no renderer allocation, GPU work or readback. Stage
    /// any results until the full backward and training transaction succeed.
    pub fn backward_gpu_with_raster_gradients(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        state: &NativeForwardState,
        pixels: &[PixelGradient],
        options: NativeRenderOptions,
        cancel: &CancelToken,
        observe: impl FnOnce(&[SourceGradient]) -> Result<(), DomainError>,
    ) -> Result<NativeModelGradients, DomainError> {
        Self::backward_gpu_saved(
            ctx,
            source,
            &state.frame,
            SavedForward::Full(&state.forward),
            None,
            state.retained_host_bytes(),
            RasterPixelGradients::Host(pixels),
            options,
            cancel,
            Some(observe),
            None,
            None,
            false,
            false,
        )
    }

    pub fn backward_gpu_for_training(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        state: &NativeTrainingForwardState,
        pixels: &[PixelGradient],
        options: NativeRenderOptions,
        cancel: &CancelToken,
        observe: impl FnOnce(&[SourceGradient]) -> Result<(), DomainError>,
    ) -> Result<NativeModelGradients, DomainError> {
        Self::backward_gpu_saved(
            ctx,
            source,
            &state.frame,
            state.saved(),
            state.raster_input.as_ref(),
            state.retained_host_bytes(),
            RasterPixelGradients::Host(pixels),
            options,
            cancel,
            Some(observe),
            None,
            None,
            false,
            false,
        )
    }

    pub fn resident_training_color_batch_gpu_bytes(
        rows: usize,
        coefficient_words: usize,
        consumer_bytes_per_chunk: u64,
    ) -> u64 {
        let rows = rows as u64;
        rows * (2 * 4 + 9 + coefficient_words) as u64 * 4
            + rows.div_ceil(VIEW_COLOR_BACKWARD_CHUNK_ROWS as u64)
                * (4096 + consumer_bytes_per_chunk)
    }

    fn resident_growth_buffers(
        ctx: &GpuContext,
        options: NativeRenderOptions,
        extent: (u32, u32),
        source_count: u32,
        basis: spirula_core::ColorBasis,
        pair_capacity: Option<u64>,
    ) -> Result<Vec<spirula_gpu::BufferDesc>, DomainError> {
        if !ctx.training_buffer_reuse_enabled() {
            return Ok(Vec::new());
        }
        // The smaller tile size bounds span storage for the macro-bin path too.
        let tile = options.forward.composite.tile;
        let projection =
            crate::gpu_tiles::resident_growth_projection(ctx, tile, extent, source_count)?;
        let colors = crate::gpu_view_color::resident_growth_view_colors(
            ctx,
            source_count,
            basis.row_floats(),
        )?;
        let composite = pair_capacity
            .map(|pairs| {
                let (tx, ty) = tile.dimensions(extent.0, extent.1, source_count as usize)?;
                crate::gpu_compositing::resident_growth_composite(
                    ctx,
                    extent,
                    u64::from(tx) * u64::from(ty),
                    source_count,
                    pairs
                        .min(tile.max_pairs)
                        .min(options.forward.composite.sort.max_pairs),
                    options.max_gpu_bytes,
                )
            })
            .transpose()?;
        Ok(std::iter::once(projection)
            .chain(colors.into_iter().flatten())
            .chain(composite)
            .collect())
    }

    /// Preview the same simultaneous, rounded leases used during migration.
    pub fn resident_growth_buffer_bytes(
        ctx: &GpuContext,
        options: NativeRenderOptions,
        extent: (u32, u32),
        source_count: u32,
        basis: spirula_core::ColorBasis,
        pair_capacity: Option<u64>,
    ) -> Result<u64, DomainError> {
        let descriptors = Self::resident_growth_buffers(
            ctx,
            options,
            extent,
            source_count,
            basis,
            pair_capacity,
        )?;
        ctx.training_migration_capacity(&descriptors)
    }

    /// Reserve count-dependent forward scratch alongside the new resident model.
    pub fn prepare_resident_growth_buffers(
        ctx: &mut GpuContext,
        options: NativeRenderOptions,
        extent: (u32, u32),
        source_count: u32,
        basis: spirula_core::ColorBasis,
        pair_capacity: Option<u64>,
    ) -> Result<(), DomainError> {
        let descriptors = Self::resident_growth_buffers(
            ctx,
            options,
            extent,
            source_count,
            basis,
            pair_capacity,
        )?;
        ctx.prepare_training_buffers(&descriptors)
    }

    pub fn retained_raster_gradients_gpu_bytes(source_count: usize) -> u64 {
        GpuRasterVjp::device_rows_bytes(source_count)
    }

    pub fn resident_training_projection_gpu_bytes(source_count: usize) -> u64 {
        crate::gpu_projection_vjp::device_projection_gpu_bytes(source_count)
    }

    pub fn can_fuse_training_raw_score(
        ctx: &GpuContext,
        source: &NativeRenderRequest<'_>,
        state: &NativeTrainingForwardState,
        mode: DensifyAccumMode,
        options: NativeRenderOptions,
    ) -> bool {
        let Some(input) = state.raster_input.as_ref().filter(|input| input.is_on(ctx)) else {
            return false;
        };
        let Some(host) = options
            .max_host_bytes
            .checked_sub(state.retained_host_bytes())
        else {
            return false;
        };
        source.device_rows.is_some()
            && GpuRasterVjp::saved_score_fits(
                ctx,
                state.saved(),
                input,
                source.count,
                mode,
                GpuRasterVjpOptions {
                    max_host_bytes: options.backward.max_host_bytes.min(host),
                    max_gpu_bytes: options.backward.max_gpu_bytes.min(options.max_gpu_bytes),
                    ..options.backward
                },
            )
    }

    /// Returns pose gradients and queued device color rows. The caller owns the
    /// pending batch, including abandonment on any error before submission.
    pub fn backward_gpu_for_training_queued_color(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        state: &NativeTrainingForwardState,
        pixels: &[PixelGradient],
        options: NativeRenderOptions,
        cancel: &CancelToken,
        observe: impl FnOnce(&[SourceGradient]) -> Result<(), DomainError>,
    ) -> Result<(NativeModelGradients, Vec<crate::EncodedViewColorChunk>), DomainError> {
        Self::backward_gpu_with_training_pixels(
            ctx,
            source,
            state,
            RasterPixelGradients::Host(pixels),
            options,
            cancel,
            true,
            observe,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn backward_gpu_with_training_pixels(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        state: &NativeTrainingForwardState,
        pixels: RasterPixelGradients<'_>,
        options: NativeRenderOptions,
        cancel: &CancelToken,
        queue_color: bool,
        observe: impl FnOnce(&[SourceGradient]) -> Result<(), DomainError>,
    ) -> Result<(NativeModelGradients, Vec<crate::EncodedViewColorChunk>), DomainError> {
        Self::backward_gpu_training_pixels(
            ctx,
            source,
            state,
            pixels,
            options,
            cancel,
            queue_color,
            Some(observe),
            None,
            false,
            false,
        )
        .map(|(gradients, queued)| (gradients, queued.colors))
    }

    /// Queues device gradients for resident Adam when saved raster is eligible.
    /// With a projection buffer, the returned host gradients carry only the
    /// model identity. The caller must consume or abandon the pending batch.
    pub fn backward_gpu_with_unobserved_training_pixels(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        state: &NativeTrainingForwardState,
        pixels: RasterPixelGradients<'_>,
        options: NativeRenderOptions,
        cancel: &CancelToken,
        raw_score: Option<(DensifyAccumMode, &mut [f32])>,
    ) -> Result<(NativeModelGradients, QueuedTrainingGradients), DomainError> {
        Self::encode_resident_training_backward(
            ctx,
            source,
            state,
            pixels,
            options,
            cancel,
            raw_score.map(|(mode, output)| (mode, Some(output))),
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_resident_training_backward(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        state: &NativeTrainingForwardState,
        pixels: RasterPixelGradients<'_>,
        options: NativeRenderOptions,
        cancel: &CancelToken,
        raw_score: Option<(DensifyAccumMode, Option<&mut [f32]>)>,
        defer_raster_validation: bool,
    ) -> Result<(NativeModelGradients, QueuedTrainingGradients), DomainError> {
        Self::encode_resident_update_inputs(
            ctx,
            source,
            state,
            pixels,
            options,
            cancel,
            raw_score,
            defer_raster_validation,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_resident_update_inputs(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        state: &NativeTrainingForwardState,
        pixels: RasterPixelGradients<'_>,
        options: NativeRenderOptions,
        cancel: &CancelToken,
        raw_score: Option<(DensifyAccumMode, Option<&mut [f32]>)>,
        defer_raster_validation: bool,
        defer_projection: bool,
    ) -> Result<(NativeModelGradients, QueuedTrainingGradients), DomainError> {
        Self::backward_gpu_training_pixels(
            ctx,
            source,
            state,
            pixels,
            options,
            cancel,
            true,
            None::<fn(&[SourceGradient]) -> Result<(), DomainError>>,
            raw_score,
            defer_raster_validation,
            defer_projection,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn backward_gpu_training_pixels(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        state: &NativeTrainingForwardState,
        pixels: RasterPixelGradients<'_>,
        options: NativeRenderOptions,
        cancel: &CancelToken,
        queue_color: bool,
        observe: Option<impl FnOnce(&[SourceGradient]) -> Result<(), DomainError>>,
        raw_score: Option<(DensifyAccumMode, Option<&mut [f32]>)>,
        defer_raster_validation: bool,
        defer_projection: bool,
    ) -> Result<(NativeModelGradients, QueuedTrainingGradients), DomainError> {
        let mut queued = QueuedTrainingGradients::default();
        if queue_color {
            queued
                .colors
                .reserve_exact(source.count.div_ceil(VIEW_COLOR_BACKWARD_CHUNK_ROWS));
        }
        let grads = Self::backward_gpu_saved(
            ctx,
            source,
            &state.frame,
            state.saved(),
            state.raster_input.as_ref(),
            state.retained_host_bytes(),
            pixels,
            options,
            cancel,
            observe,
            queue_color.then_some(&mut queued),
            raw_score,
            defer_raster_validation,
            defer_projection,
        )?;
        Ok((grads, queued))
    }

    #[allow(clippy::too_many_arguments)]
    fn backward_gpu_saved(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        frame: &NativeFrame,
        forward: SavedForward<'_>,
        retained_input: Option<&RetainedRasterInput>,
        live_forward: u64,
        pixels: RasterPixelGradients<'_>,
        options: NativeRenderOptions,
        cancel: &CancelToken,
        observe: Option<impl FnOnce(&[SourceGradient]) -> Result<(), DomainError>>,
        mut queued: Option<&mut QueuedTrainingGradients>,
        raw_score: Option<(DensifyAccumMode, Option<&mut [f32]>)>,
        defer_raster_validation: bool,
        defer_projection: bool,
    ) -> Result<NativeModelGradients, DomainError> {
        cancel.check()?;
        let bounds = NativeRenderBounds::for_request(
            source,
            NativeRenderOptions {
                forward: frame.forward_options,
                ..options
            },
        )?;
        let scratch_host = backward_scratch_host_limit(
            &bounds,
            live_forward,
            frame.backward_scratch_bound(&bounds, forward)?,
            options,
        )?;
        frame.validate_source(source, cancel)?;
        let mut backward = options.backward;
        let radius_bytes = match forward.projected() {
            Some(ProjectionRows::Resident(_, count)) => count as u64 * 4,
            _ => 0,
        };
        let gpu_budget = options.max_gpu_bytes.saturating_sub(radius_bytes);
        backward.max_host_bytes = backward.max_host_bytes.min(scratch_host);
        backward.max_gpu_bytes = backward.max_gpu_bytes.saturating_sub(radius_bytes);
        let retained_input = retained_input.filter(|input| input.is_on(ctx));
        if retained_input.is_some() {
            backward.max_gpu_bytes = backward.max_gpu_bytes.min(gpu_budget);
        }
        let mut raster_validation = None;
        let raster = if let Some(input) = retained_input
            && source.device_rows.is_some()
            && queued.is_some()
            && observe.is_none()
            && matches!(pixels, RasterPixelGradients::Device { .. })
            && GpuRasterVjp::supports_saved_device(ctx, forward, input)
        {
            let (device, _, validation) = GpuRasterVjp::run_saved_device(
                ctx,
                frame.request.input(),
                forward,
                input,
                pixels,
                backward,
                raw_score,
                defer_raster_validation,
                cancel,
            )?;
            raster_validation = validation;
            TrainingRasterAdjoints::Device(device)
        } else {
            if raw_score.is_some() {
                return Err(color_error(
                    "fused raw scores require saved device raster backward",
                ));
            }
            let (host, _) = GpuRasterVjp::run_saved(
                ctx,
                frame.request.input(),
                forward,
                retained_input,
                pixels,
                backward,
                cancel,
            )?;
            if let Some(observe) = observe {
                observe(&host.raster.gradients)?;
            }
            TrainingRasterAdjoints::Host(host.raster)
        };
        let gpu_scratch = gpu_budget
            .saturating_sub(retained_input.map_or(0, RetainedRasterInput::allocation_bytes));
        let projection_options = GpuProjectionVjpOptions {
            projection: ProjectionVjpOptions {
                max_host_bytes: scratch_host,
            },
            max_gpu_bytes: gpu_scratch,
        };
        let mut grads = match &raster {
            TrainingRasterAdjoints::Host(raster) => {
                let (geometry, _) = GpuProjectionVjp::run_with_device_rows(
                    ctx,
                    frame.request.input(),
                    raster,
                    projection_options,
                    source.device_rows,
                    cancel,
                )?;
                seed_pose_gradients(source, frame.model_identity, &geometry, bounds, cancel)?
            }
            TrainingRasterAdjoints::Device(raster) => {
                let rows = source.device_rows.expect("resident raster model rows");
                let output = if defer_projection {
                    ProjectionOutput::Deferred(GpuProjectionVjp::defer_projection(
                        ctx, raster, rows, cancel,
                    )?)
                } else {
                    ProjectionOutput::Dense(GpuProjectionVjp::encode_device_raster(
                        ctx,
                        raster,
                        rows,
                        projection_options,
                        cancel,
                    )?)
                };
                queued
                    .as_mut()
                    .expect("resident raster gradient consumer")
                    .projection = Some(EncodedProjectionGradients {
                    output,
                    rows: source.count,
                    model_identity: frame.model_identity,
                    raster_validation,
                });
                NativeModelGradients {
                    means: Vec::new(),
                    quats_wxyz: Vec::new(),
                    scales_log: Vec::new(),
                    opacities_logit: Vec::new(),
                    features_dc: Vec::new(),
                    features_sh: Vec::new(),
                    host_peak_bound_bytes: bounds.backward_host_peak_bytes,
                    model_identity: frame.model_identity,
                }
            }
        };
        let projected = forward.projected().expect("validated Save projection");
        let options = ViewColorOptions {
            max_host_bytes: scratch_host,
            max_gpu_bytes: gpu_scratch,
        };
        if let Some(queued) = queued {
            let stride = source.basis.stored().row_floats();
            let full_color_bytes =
                crate::gpu_view_color::resident_view_gradient_bytes(source.count as u64, stride);
            let full_device_output = matches!(&raster, TrainingRasterAdjoints::Device(_))
                && matches!(projected, ProjectionRows::Resident(..))
                && ctx.report().is_some_and(|report| {
                    let limits = report.device_limits;
                    full_color_bytes <= limits.max_storage_buffer_binding_size
                        && full_color_bytes <= limits.max_buffer_size
                        && source.count.div_ceil(64)
                            <= limits.max_compute_workgroups_per_dimension as usize
                });
            let chunk_rows = if full_device_output {
                source.count
            } else {
                VIEW_COLOR_BACKWARD_CHUNK_ROWS
            };
            for start in (0..source.count).step_by(chunk_rows) {
                let end = (start + chunk_rows).min(source.count);
                let chunk = if let Some(rows) = source.device_rows {
                    let adjoints = match &raster {
                        TrainingRasterAdjoints::Host(raster) => ResidentColorAdjoints::Host(raster),
                        TrainingRasterAdjoints::Device(raster) => {
                            ResidentColorAdjoints::Device(raster)
                        }
                    };
                    GpuViewColor::encode_resident_chunk(
                        ctx,
                        rows,
                        source.basis,
                        source.direction_offset(),
                        projected,
                        adjoints,
                        start..end,
                        options,
                        cancel,
                    )?
                } else {
                    let inputs = source.color_inputs_range(
                        forward.raster().expect("host Save state").0,
                        Some(raster.host()),
                        start,
                        end,
                        cancel,
                    )?;
                    GpuViewColor::encode_chunk(ctx, inputs, stride, options, cancel)?
                };
                queued.colors.push(chunk);
            }
        } else {
            apply_chunked_view_color_gpu(
                ctx,
                source,
                forward,
                raster.host(),
                &mut grads,
                options,
                cancel,
            )?;
        }
        drop(raster);
        Ok(grads)
    }
}

enum TrainingRasterAdjoints<'a> {
    Host(crate::RasterVjpOutput),
    Device(DeviceRasterGradients<'a>),
}

impl TrainingRasterAdjoints<'_> {
    fn host(&self) -> &crate::RasterVjpOutput {
        match self {
            Self::Host(raster) => raster,
            Self::Device(_) => unreachable!("device raster requires queued resident colors"),
        }
    }
}

/// Scratch bytes beyond retained forward for a finished Save state.
/// Rebuilds the same sequential stage max as the request upper bound, using
/// actual saved pair/tile counts when present. Geometry/raster stages use
/// active rows; pose SoA and gradient payload use physical capacity.
pub fn tightened_backward_scratch_bound(
    bounds: &NativeRenderBounds,
    state: &NativeForwardState,
) -> Result<u64, DomainError> {
    state
        .frame
        .backward_scratch_bound(bounds, SavedForward::Full(&state.forward))
}

impl NativeFrame {
    fn backward_scratch_bound(
        &self,
        bounds: &NativeRenderBounds,
        forward: SavedForward<'_>,
    ) -> Result<u64, DomainError> {
        let Some((pairs, tiles, _)) = forward.raster_shape() else {
            return Ok(bounds
                .backward_host_peak_bytes
                .saturating_sub(bounds.retained_host_bound_bytes));
        };
        backward_scratch_stage_peak(
            self.request.input().count() as u64,
            self.capacity as u64,
            pairs,
            tiles,
            {
                let (width, height) = forward.extent();
                u64::from(width) * u64::from(height)
            },
            bounds.gradient_payload_bytes,
        )
    }
}

/// Max host scratch beside retained forward across sequential backward stages:
/// raster; projection with raster retained; pose+geometry while seeding (with
/// raster still live); then full-capacity gradient + raster + chunked view-color.
fn backward_scratch_stage_peak(
    active: u64,
    capacity: u64,
    pairs: u64,
    tiles: u64,
    pixels: u64,
    gradient_bytes: u64,
) -> Result<u64, DomainError> {
    let raster = crate::gpu_raster_vjp::raster_byte_bounds(active, pairs, tiles, pixels)?;
    let active_u32 =
        u32::try_from(active).map_err(|_| color_error("native backward active exceeds u32"))?;
    let chunk = active_u32.min(VIEW_COLOR_BACKWARD_CHUNK_ROWS as u32);
    let (color_input, color_host) = if chunk == 0 {
        (0, 0)
    } else {
        let (color_input, _, color_host, _) = crate::view_color_bounds(chunk)?;
        (color_input, color_host)
    };
    let (_, _, parameter_host, _) =
        crate::gpu_projection_vjp::gpu_projection_byte_bounds(active_u32)?;
    let geometry_retained = active
        .checked_mul(size_of::<ParameterGradient>() as u64)
        .and_then(|v| v.checked_add(256))
        .ok_or_else(|| color_error("native backward geometry retained overflow"))?;
    let pose_soa = capacity
        .checked_mul((3 + 4 + 3 + 1) * 4)
        .and_then(|v| v.checked_add(256))
        .ok_or_else(|| color_error("native backward pose SoA overflow"))?;
    let chunk_inputs = u64::from(chunk)
        .checked_mul(size_of::<Option<ViewColorInput<'_>>>() as u64)
        .ok_or_else(|| color_error("native backward chunk inputs overflow"))?;
    let raster_stage = raster.host_peak;
    let projection_stage = raster
        .retained
        .checked_add(parameter_host)
        .ok_or_else(|| color_error("native backward projection stage overflow"))?;
    let seeding_stage = pose_soa
        .checked_add(geometry_retained)
        .and_then(|v| v.checked_add(raster.retained))
        .ok_or_else(|| color_error("native backward seeding stage overflow"))?;
    let pack_with_inputs = chunk_inputs
        .checked_add(color_input)
        .ok_or_else(|| color_error("native backward color pack overflow"))?;
    let color_workspace = pack_with_inputs.max(color_host);
    let color_stage = gradient_bytes
        .checked_add(raster.retained)
        .and_then(|v| v.checked_add(color_workspace))
        .and_then(|v| v.checked_add(4096))
        .ok_or_else(|| color_error("native backward color stage overflow"))?;
    Ok(raster_stage
        .max(projection_stage)
        .max(seeding_stage)
        .max(color_stage))
}

#[cfg(test)]
mod backward_scratch_stages {
    use super::*;

    fn expected_stage_peak(
        active: u64,
        capacity: u64,
        pairs: u64,
        tiles: u64,
        pixels: u64,
        gradient: u64,
    ) -> u64 {
        let raster =
            crate::gpu_raster_vjp::raster_byte_bounds(active, pairs, tiles, pixels).unwrap();
        let chunk = (active as u32).min(VIEW_COLOR_BACKWARD_CHUNK_ROWS as u32);
        let (color_input, _, color_host, _) = crate::view_color_bounds(chunk).unwrap();
        let (_, _, parameter_host, _) =
            crate::gpu_projection_vjp::gpu_projection_byte_bounds(active as u32).unwrap();
        let pose = capacity * ((3 + 4 + 3 + 1) * 4) + 256;
        let geometry = active * size_of::<ParameterGradient>() as u64 + 256;
        let chunk_inputs = u64::from(chunk) * size_of::<Option<ViewColorInput<'_>>>() as u64;
        let raster_stage = raster.host_peak;
        let projection_stage = raster.retained + parameter_host;
        let seeding_stage = pose + geometry + raster.retained;
        let color_stage =
            gradient + raster.retained + (chunk_inputs + color_input).max(color_host) + 4096;
        raster_stage
            .max(projection_stage)
            .max(seeding_stage)
            .max(color_stage)
    }

    #[test]
    fn stage_peak_excludes_full_color_from_raster_and_keeps_chunk_floor() {
        let n = 1_024u64;
        let pairs = 4_096u64;
        let tiles = 64u64;
        let pixels = 64u64 * 48;
        let gradient = n * (14 + 15) * 4;
        let peak = backward_scratch_stage_peak(n, n, pairs, tiles, pixels, gradient).unwrap();
        let expected = expected_stage_peak(n, n, pairs, tiles, pixels, gradient);
        assert_eq!(peak, expected);
        let raster = crate::gpu_raster_vjp::raster_byte_bounds(n, pairs, tiles, pixels).unwrap();
        let chunk = (n as u32).min(VIEW_COLOR_BACKWARD_CHUNK_ROWS as u32);
        let (color_input, _, color_host, _) = crate::view_color_bounds(chunk).unwrap();
        let chunk_inputs = u64::from(chunk) * size_of::<Option<ViewColorInput<'_>>>() as u64;
        let color_stage =
            gradient + raster.retained + (chunk_inputs + color_input).max(color_host) + 4096;
        assert!(
            peak >= color_stage,
            "chunk color floor must survive tiny raster"
        );
        assert!(peak >= raster.host_peak);
        let tiny = backward_scratch_stage_peak(n, n, 1, 1, pixels, gradient).unwrap();
        assert_eq!(tiny, color_stage);
        assert!(tiny <= peak);
        let padded_gradient = gradient * 2;
        let padded =
            backward_scratch_stage_peak(n, n * 2, pairs, tiles, pixels, padded_gradient).unwrap();
        assert_eq!(padded, color_stage + gradient);
        assert_eq!(
            padded,
            expected_stage_peak(n, n * 2, pairs, tiles, pixels, padded_gradient)
        );
    }

    #[test]
    fn truck_phase_floors_use_chunked_color_not_full_packed() {
        let n = 136_029u64;
        let pixels = 979u64 * 546;
        let forward = TrainingForwardOptions::default();
        let base = crate::TrainingRenderBounds::for_shape(979, 546, n, forward).unwrap();
        let gradient = n * (14 + 15) * 4;
        let peak = backward_scratch_stage_peak(n, n, base.pair_bound, base.tiles, pixels, gradient)
            .unwrap();
        assert_eq!(
            peak,
            expected_stage_peak(n, n, base.pair_bound, base.tiles, pixels, gradient)
        );
        let raster =
            crate::gpu_raster_vjp::raster_byte_bounds(n, base.pair_bound, base.tiles, pixels)
                .unwrap();
        let chunk = (n as u32).min(VIEW_COLOR_BACKWARD_CHUNK_ROWS as u32);
        let (cin, _, chost, _) = crate::view_color_bounds(chunk).unwrap();
        let (full_cin, _, full_chost, _) = crate::view_color_bounds(n as u32).unwrap();
        let chunk_inputs = u64::from(chunk) * size_of::<Option<ViewColorInput<'_>>>() as u64;
        let full_inputs = n * size_of::<Option<ViewColorInput<'_>>>() as u64;
        let color_stage = gradient + raster.retained + (chunk_inputs + cin).max(chost) + 4096;
        let seeding_stage = n * ((3 + 4 + 3 + 1) * 4)
            + 256
            + n * size_of::<ParameterGradient>() as u64
            + 256
            + raster.retained;
        let legacy_full_color = {
            let pose = n * ((3 + 4 + 3 + 1) * 4) + 256;
            pose + (full_inputs + full_cin).max(full_chost) + 4096
        };
        assert!(peak >= raster.host_peak);
        assert!(peak >= color_stage);
        assert!(peak >= seeding_stage);
        assert!(color_stage < legacy_full_color);
        assert!(peak < legacy_full_color);
    }
}

fn backward_scratch_host_limit(
    bounds: &NativeRenderBounds,
    live_forward: u64,
    scratch_bound: u64,
    options: NativeRenderOptions,
) -> Result<u64, DomainError> {
    // FT3 public contract: max_host_bytes is the total including saved forward.
    let scratch_limit = options
        .max_host_bytes
        .checked_sub(live_forward)
        .ok_or_else(|| {
            color_error(&format!(
                "native backward max_host_bytes {} cannot cover live forward {live_forward}",
                options.max_host_bytes,
            ))
        })?;
    if scratch_limit < scratch_bound || bounds.gpu_peak_bytes > options.max_gpu_bytes {
        return Err(color_error(&format!(
            "native backward exceeds remaining host/GPU bounds \
             (scratch_limit={scratch_limit} scratch_bound={scratch_bound} max_host={} \
             gpu_peak={} max_gpu={} backward_peak={} retained_bound={} live_forward={live_forward})",
            options.max_host_bytes,
            bounds.gpu_peak_bytes,
            options.max_gpu_bytes,
            bounds.backward_host_peak_bytes,
            bounds.retained_host_bound_bytes,
        )));
    }
    Ok(scratch_limit)
}

fn assign_colors(request: &mut RenderRequest, outputs: &[ViewColorOutput]) {
    for (target, output) in request
        .native
        .as_mut()
        .expect("native")
        .colors
        .iter_mut()
        .zip(outputs)
    {
        *target = output.color.map(f64::from).into();
    }
}
fn cpu_colors(
    inputs: &[Option<ViewColorInput<'_>>],
    cancel: &CancelToken,
) -> Result<Vec<ViewColorOutput>, DomainError> {
    let mut outputs = Vec::with_capacity(inputs.len());
    for (i, input) in inputs.iter().enumerate() {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        outputs.push(match input {
            Some(input) => evaluate_view_color(*input)?,
            None => ViewColorOutput {
                color: Vector3::zeros(),
                dc_gradient: Vector3::zeros(),
                direction_gradient: Vector3::zeros(),
                row_gradient: [0.0; 120],
            },
        });
    }
    Ok(outputs)
}
fn seed_pose_gradients(
    source: &NativeRenderRequest<'_>,
    model_identity: NativeModelIdentity,
    geometry: &crate::ParameterVjpOutput,
    bounds: NativeRenderBounds,
    cancel: &CancelToken,
) -> Result<NativeModelGradients, DomainError> {
    cancel.check()?;
    let cap = source.capacity();
    let mut result = NativeModelGradients {
        means: vec![Vector3::zeros(); cap],
        quats_wxyz: vec![[0.0; 4]; cap],
        scales_log: vec![Vector3::zeros(); cap],
        opacities_logit: vec![0.0; cap],
        features_dc: Vec::new(),
        features_sh: Vec::new(),
        host_peak_bound_bytes: bounds.backward_host_peak_bytes,
        model_identity,
    };
    for (i, g) in geometry.gradients.iter().enumerate().take(source.count) {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        result.means[i] = Vector3::from_row_slice(&g.mean).cast::<f32>();
        result.quats_wxyz[i] = g.rotation_wxyz.map(|v| v as f32);
        result.scales_log[i] = Vector3::from_row_slice(&g.scale_log).cast();
        result.opacities_logit[i] = g.opacity_logit as f32;
        if !result.means[i]
            .iter()
            .chain(&result.quats_wxyz[i])
            .chain(result.scales_log[i].iter())
            .chain(std::iter::once(&result.opacities_logit[i]))
            .all(|v| v.is_finite())
        {
            return Err(color_error("native parameter gradient overflows fp32"));
        }
    }
    cancel.check()?;
    Ok(result)
}

fn reserve_feature_gradients(
    result: &mut NativeModelGradients,
    source: &NativeRenderRequest<'_>,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    cancel.check()?;
    let cap = source.capacity();
    let stride = source.basis.stored().row_floats();
    if result.features_dc.len() != cap {
        result.features_dc = vec![Vector3::zeros(); cap];
    }
    if result.features_sh.len() != cap * stride {
        result.features_sh = vec![0.0; cap * stride];
    }
    cancel.check()?;
    Ok(())
}

fn apply_color_gradients_range(
    source: &NativeRenderRequest<'_>,
    result: &mut NativeModelGradients,
    start: usize,
    colors: &[ViewColorOutput],
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    cancel.check()?;
    let stride = source.basis.stored().row_floats();
    for (offset, color) in colors.iter().enumerate() {
        let i = start + offset;
        if i >= source.count {
            break;
        }
        if offset.is_multiple_of(256) {
            cancel.check()?;
        }
        result.means[i] += color.direction_gradient;
        result.features_dc[i] = color.dc_gradient;
        result.features_sh[i * stride..(i + 1) * stride]
            .copy_from_slice(&color.row_gradient[..stride]);
        if !result.means[i]
            .iter()
            .chain(result.features_dc[i].iter())
            .chain(&result.features_sh[i * stride..(i + 1) * stride])
            .all(|v| v.is_finite())
        {
            return Err(color_error("native parameter gradient overflows fp32"));
        }
    }
    cancel.check()?;
    Ok(())
}

fn apply_chunked_view_color_cpu(
    source: &NativeRenderRequest<'_>,
    bins: &crate::TileBins,
    raster: &RasterVjpOutput,
    grads: &mut NativeModelGradients,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    reserve_feature_gradients(grads, source, cancel)?;
    let mut start = 0;
    while start < source.count {
        let end = (start + VIEW_COLOR_BACKWARD_CHUNK_ROWS).min(source.count);
        let inputs = source.color_inputs_range(bins, Some(raster), start, end, cancel)?;
        let colors = cpu_colors(&inputs, cancel)?;
        drop(inputs);
        apply_color_gradients_range(source, grads, start, &colors, cancel)?;
        drop(colors);
        start = end;
    }
    Ok(())
}

fn apply_chunked_view_color_gpu(
    ctx: &mut GpuContext,
    source: &NativeRenderRequest<'_>,
    forward: SavedForward<'_>,
    raster: &RasterVjpOutput,
    grads: &mut NativeModelGradients,
    options: ViewColorOptions,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    reserve_feature_gradients(grads, source, cancel)?;
    let mut start = 0;
    while start < source.count {
        let end = (start + VIEW_COLOR_BACKWARD_CHUNK_ROWS).min(source.count);
        let colors = if let Some(rows) = source.device_rows {
            GpuViewColor::run_resident_chunk(
                ctx,
                rows,
                source.basis,
                source.direction_offset(),
                forward.projected().expect("validated Save projection"),
                raster,
                start..end,
                options,
                cancel,
            )?
        } else {
            let inputs = source.color_inputs_range(
                forward.raster().expect("host Save state").0,
                Some(raster),
                start,
                end,
                cancel,
            )?;
            GpuViewColor::run(ctx, inputs, options, cancel)?.0
        };
        apply_color_gradients_range(source, grads, start, &colors, cancel)?;
        drop(colors);
        start = end;
    }
    Ok(())
}

#[cfg(test)]
#[path = "native_projection_tests.rs"]
mod projection_tests;

#[cfg(test)]
#[path = "native_radius_tests.rs"]
mod radius_tests;
