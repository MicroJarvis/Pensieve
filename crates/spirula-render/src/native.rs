//! Native f32 SoA model consumption through the existing projection/sort/raster
//! owners. The adaptation is a bounded immutable per-view snapshot, not a new
//! trainable model or a device-resident optimizer. Historical SH0 APIs remain.
use crate::scene::NativeSnapshot;
use crate::view_color::color_error;
use crate::{
    ColorSpace, CompositeImage, CpuProjectionVjp, CpuRasterScore, CpuRasterVjp, CpuSortRaster,
    CpuTileBuilder, DensifyAccumMode, ForwardStatePolicy, GpuProjectionVjp,
    GpuProjectionVjpOptions, GpuRasterScore, GpuRasterScoreOptions, GpuRasterVjp,
    GpuRasterVjpOptions, GpuSortRaster, GpuTileBuilder, GpuViewColor, PixelGradient,
    ProjectionVjpOptions, RasterScoreOptions, RasterScoreOutput, RasterVjpOptions, RenderPrimitive,
    RenderRequest, RenderThresholds, ScoreMapIdentity, TrainingForwardOptions,
    TrainingForwardState, TrainingRenderBounds, ViewColorInput, ViewColorOptions, ViewColorOutput,
    evaluate_view_color,
};
use nalgebra::Vector3;
use sha2::{Digest, Sha256};
use spirula_core::{
    ActiveColorBasis, CancelToken, ColorBasis, DomainError, GaussianSplat, PinholeCamera, Quat,
    ReferenceModelTensors, SplatSet, WorkingColorSpace,
};
use spirula_gpu::GpuContext;

/// A borrowed source. Input model (all capacity rows) remains caller-owned.
/// Storage color space is bound as metadata; display/image conversion is a
/// separate consumer, not an implicit clamp or color-space relabel here.
#[derive(Clone, Copy, Debug)]
pub struct NativeRenderRequest<'a> {
    camera: PinholeCamera,
    tensors: ReferenceModelTensors<'a>,
    count: usize,
    basis: ActiveColorBasis,
    color_space: WorkingColorSpace,
    thresholds: RenderThresholds,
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
            tensors,
            count,
            basis,
            color_space,
            thresholds,
        };
        request.validate(cancel)?;
        Ok(request)
    }
    pub fn count(&self) -> usize {
        self.count
    }
    pub fn capacity(&self) -> usize {
        self.tensors.means.len()
    }
    fn validate(&self, cancel: &CancelToken) -> Result<(), DomainError> {
        cancel.check()?;
        self.thresholds.validate()?;
        let cap = self.capacity();
        let t = self.tensors;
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
    fn digest(&self, cancel: &CancelToken) -> Result<[u8; 32], DomainError> {
        let mut hash = Sha256::new();
        hash.update(b"native-fp32-render-request-v2-normalized-wxyz");
        for value in [
            self.count as u64,
            self.capacity() as u64,
            u64::from(self.basis.stored().sh_degree()),
            u64::from(self.basis.sb_lobes()),
            u64::from(self.basis.sh_degree()),
            u64::from(self.camera.width()),
            u64::from(self.camera.height()),
        ] {
            hash.update(value.to_le_bytes());
        }
        hash.update(self.color_space.gamut.name());
        hash.update([u8::from(self.color_space.linear)]);
        hash.update(self.color_space.transfer.name());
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
        let t = self.tensors;
        for i in 0..self.capacity() {
            if i.is_multiple_of(1024) {
                cancel.check()?;
            }
            for value in t.means[i]
                .iter()
                .chain(&t.quats_wxyz[i])
                .chain(t.scales_log[i].iter())
                .chain(std::iter::once(&t.opacities_logit[i]))
                .chain(t.features_dc[i].iter())
            {
                hash.update(value.to_bits().to_le_bytes());
            }
        }
        for (i, value) in t.features_sh.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.check()?;
            }
            hash.update(value.to_bits().to_le_bytes());
        }
        Ok(hash.finalize().into())
    }
    fn snapshot(&self, cancel: &CancelToken) -> Result<RenderRequest, DomainError> {
        let mut splats = Vec::with_capacity(self.count);
        for i in 0..self.count {
            if i.is_multiple_of(1024) {
                cancel.check()?;
            }
            splats.push(GaussianSplat::try_new(
                self.tensors.means[i].cast(),
                Quat::identity(),
                self.tensors.scales_log[i].cast(),
                f64::from(self.tensors.opacities_logit[i]),
                self.tensors.features_dc[i].cast(),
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
            raw_quats: self.tensors.quats_wxyz[..self.count].to_vec(),
            colors: vec![[0.0; 3]; self.count],
            source_digest: self.digest(cancel)?,
        });
        Ok(request)
    }
    fn color_inputs(
        &self,
        bins: &crate::TileBins,
        upstream: Option<&crate::RasterVjpOutput>,
        cancel: &CancelToken,
    ) -> Result<Vec<Option<ViewColorInput<'a>>>, DomainError> {
        let mut inputs = Vec::with_capacity(self.count);
        let view = self.camera.pose().rotation().transpose().cast::<f32>();
        let view_translation = -(view * self.camera.pose().translation().cast::<f32>());
        let direction_offset = view.transpose() * view_translation;
        let stride = self.basis.stored().row_floats();
        for i in 0..self.count {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            inputs.push(bins.projected[i].map(|_| ViewColorInput {
                basis: self.basis,
                direction: self.tensors.means[i] + direction_offset,
                dc: self.tensors.features_dc[i],
                row: &self.tensors.features_sh[i * stride..(i + 1) * stride],
                upstream: upstream.map_or(Vector3::zeros(), |g| {
                    Vector3::from_row_slice(&g.gradients[i].color).cast()
                }),
            }));
        }
        Ok(inputs)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct NativeRenderOptions {
    pub forward: TrainingForwardOptions,
    pub backward: GpuRasterVjpOptions,
    /// Total operation-local host peak, including saved forward in backward.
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
        if options.forward.state_policy != ForwardStatePolicy::Save {
            return Err(color_error(
                "native backward currently requires Save policy",
            ));
        }
        let base = TrainingRenderBounds::for_shape(
            request.camera.width(),
            request.camera.height(),
            request.count as u64,
            options.forward,
        )?;
        let n = request.count as u64;
        let cap = request.capacity() as u64;
        let snapshot = n
            .checked_mul((size_of::<GaussianSplat>() + 40) as u64)
            .and_then(|v| v.checked_add(4096))
            .ok_or_else(|| color_error("native snapshot bytes overflow"))?;
        let gradient = cap
            .checked_mul(14 + request.basis.stored().row_floats() as u64)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| color_error("native gradient bytes overflow"))?;
        let (_, _, color_host, color_gpu) = crate::view_color_bounds(request.count as u32)?;
        let inputs = n * size_of::<Option<ViewColorInput<'_>>>() as u64;
        // Sum conservative stage bounds rather than assuming GPU and host
        // readback lifetimes overlap less than they actually do.
        let forward = base
            .forward_host_peak_bytes
            .checked_add(snapshot)
            .and_then(|v| v.checked_add(inputs + color_host))
            .ok_or_else(|| color_error("native forward bytes overflow"))?;
        let backward = base
            .backward_host_peak_bytes
            .checked_add(base.forward_retained_host_bytes)
            .and_then(|v| v.checked_add(snapshot))
            .and_then(|v| v.checked_add(gradient))
            .and_then(|v| v.checked_add(inputs + color_host + 4096))
            .ok_or_else(|| color_error("native backward bytes overflow"))?;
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
        if host > options.max_host_bytes
            || self.gpu_peak_bytes > options.max_gpu_bytes
            || self.retained_host_bound_bytes > options.forward.max_state_host_bytes
        {
            return Err(color_error(
                "native render operation exceeds host/GPU bounds",
            ));
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct NativeForwardState {
    request: RenderRequest,
    forward: TrainingForwardState,
    bounds: NativeRenderBounds,
    forward_options: TrainingForwardOptions,
    capacity: usize,
}
impl NativeForwardState {
    /// Full-capacity, full-source-order native view radii. No allocation; caller
    /// owns accumulation across cameras and must preflight any collected buffer.
    /// Culled and inactive rows are zero. Values come from the projection stage,
    /// not from converting the pixel-space footprint.
    pub fn normalized_radii(&self) -> impl ExactSizeIterator<Item = f32> + '_ {
        let projected = &self
            .forward
            .bins
            .as_ref()
            .expect("native Save bins")
            .projected;
        (0..self.capacity).map(move |i| {
            projected
                .get(i)
                .and_then(|p| *p)
                .map_or(0.0, |p| p.normalized_radius as f32)
        })
    }
    pub fn image(&self) -> &CompositeImage {
        &self.forward.image
    }
    pub fn forward(&self) -> &TrainingForwardState {
        &self.forward
    }
    pub fn retained_host_bytes(&self) -> u64 {
        let native = self.request.native.as_ref().expect("native");
        self.forward.retained_host_bytes
            + (self.request.scene.len() * size_of::<GaussianSplat>()
                + native.raw_quats.capacity() * 16
                + native.colors.capacity() * 24) as u64
            + 4096
    }
    pub fn bounds(&self) -> NativeRenderBounds {
        self.bounds
    }
    fn validate(
        &self,
        source: &NativeRenderRequest<'_>,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        source.validate(cancel)?;
        if source.digest(cancel)?
            != self
                .request
                .native
                .as_ref()
                .expect("native snapshot")
                .source_digest
        {
            return Err(color_error(
                "native backward source differs from saved model/basis/camera/colors",
            ));
        }
        self.forward.validate_for_request(&self.request)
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

/// Model-only identity, distinct from saved forward's camera/threshold digest.
/// Comparing identities is allocation-free; constructing one checks all shapes,
/// finite values, WXYZ validity and positive-zero capacity padding first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeModelIdentity([u8; 32]);
impl NativeModelIdentity {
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
                hash.update(v.to_bits().to_le_bytes());
            }
        }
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
        source.validate(cancel)?;
        let bounds = NativeRenderBounds::for_request(source, options)?;
        bounds.admit(options, false)?;
        let mut request = source.snapshot(cancel)?;
        let mut composite = crate::forward::preflight(&request, options.forward)?;
        // Enforce the bound shared with sorting before tile pair emission.
        composite.tile.max_pairs = composite.tile.max_pairs.min(composite.sort.max_pairs);
        let bins = CpuTileBuilder::build(&request, composite.tile)?;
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
            request,
            forward,
            bounds,
            forward_options: options.forward,
            capacity: source.capacity(),
        })
    }
    pub fn forward_gpu(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        options: NativeRenderOptions,
        cancel: &CancelToken,
    ) -> Result<NativeForwardState, DomainError> {
        source.validate(cancel)?;
        let bounds = NativeRenderBounds::for_request(source, options)?;
        bounds.admit(options, false)?;
        let mut request = source.snapshot(cancel)?;
        let mut composite = crate::forward::preflight(&request, options.forward)?;
        // Enforce the bound shared with sorting before tile pair emission.
        composite.tile.max_pairs = composite.tile.max_pairs.min(composite.sort.max_pairs);
        let (bins, tiles) =
            GpuTileBuilder::build_cancellable(ctx, &request, composite.tile, cancel)?;
        let (sorted, sort) = GpuSortRaster::build_cancellable(
            ctx,
            &bins,
            source.thresholds.alpha_cutoff,
            composite.sort,
            cancel,
        )?;
        let inputs = source.color_inputs(&bins, None, cancel)?;
        let (outputs, _) = GpuViewColor::run(
            ctx,
            &inputs,
            ViewColorOptions {
                max_host_bytes: options.max_host_bytes,
                max_gpu_bytes: options.max_gpu_bytes,
            },
            cancel,
        )?;
        drop(inputs);
        assign_colors(&mut request, &outputs);
        drop(outputs);
        let result = crate::gpu_compositing::dispatch_composite(
            ctx,
            &bins,
            &sorted,
            &request.native.as_ref().expect("native").colors,
            source.thresholds.alpha_cutoff,
            source.thresholds.early_out_transmittance,
            composite,
            tiles.accounted_peak_bound_bytes,
            sort.accounted_peak_bound_bytes,
            tiles.dispatch_count + sort.dispatch_count + 1,
            bounds.forward_host_peak_bytes,
            cancel,
        );
        if result.is_err() {
            ctx.abandon_unsubmitted_pending();
        }
        let (image, _) = result?;
        let forward = crate::forward::finish_state(&request, options.forward, bins, sorted, image)?;
        cancel.check()?;
        Ok(NativeForwardState {
            request,
            forward,
            bounds,
            forward_options: options.forward,
            capacity: source.capacity(),
        })
    }
    pub fn backward_cpu(
        source: &NativeRenderRequest<'_>,
        state: &NativeForwardState,
        pixels: &[PixelGradient],
        options: NativeRenderOptions,
        cancel: &CancelToken,
    ) -> Result<NativeModelGradients, DomainError> {
        source.validate(cancel)?;
        let bounds = NativeRenderBounds::for_request(
            source,
            NativeRenderOptions {
                forward: state.forward_options,
                ..options
            },
        )?;
        bounds.admit(options, true)?;
        state.validate(source, cancel)?;
        let raster = CpuRasterVjp::run_cancellable(
            &state.request,
            &state.forward,
            pixels,
            RasterVjpOptions {
                max_host_bytes: options.max_host_bytes,
            },
            cancel,
        )?;
        let geometry = CpuProjectionVjp::run_cancellable(
            &state.request,
            &raster,
            ProjectionVjpOptions {
                max_host_bytes: options.max_host_bytes,
            },
            cancel,
        )?;
        let inputs = source.color_inputs(
            state.forward.bins.as_ref().expect("saved"),
            Some(&raster),
            cancel,
        )?;
        let colors = cpu_colors(&inputs, cancel)?;
        drop(inputs);
        finish_gradients(source, &geometry, &colors, bounds, cancel)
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
        source.validate(cancel)?;
        let bounds = NativeRenderBounds::for_request(
            source,
            NativeRenderOptions {
                forward: state.forward_options,
                ..options
            },
        )?;
        bounds.admit(options, false)?;
        state.validate(source, cancel)?;
        CpuRasterScore::run(
            &state.forward,
            score_map,
            mode,
            identity,
            RasterScoreOptions {
                max_host_bytes: options.max_host_bytes,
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
        source.validate(cancel)?;
        let bounds = NativeRenderBounds::for_request(
            source,
            NativeRenderOptions {
                forward: state.forward_options,
                ..options
            },
        )?;
        bounds.admit(options, false)?;
        state.validate(source, cancel)?;
        let (out, _) = GpuRasterScore::run_cancellable(
            ctx,
            &state.request,
            &state.forward,
            score_map,
            mode,
            identity,
            GpuRasterScoreOptions {
                cpu: RasterScoreOptions {
                    max_host_bytes: options.max_host_bytes,
                    ..RasterScoreOptions::default()
                },
                max_gpu_bytes: options.max_gpu_bytes,
            },
            cancel,
        )?;
        Ok(out)
    }

    pub fn backward_gpu(
        ctx: &mut GpuContext,
        source: &NativeRenderRequest<'_>,
        state: &NativeForwardState,
        pixels: &[PixelGradient],
        options: NativeRenderOptions,
        cancel: &CancelToken,
    ) -> Result<NativeModelGradients, DomainError> {
        source.validate(cancel)?;
        let bounds = NativeRenderBounds::for_request(
            source,
            NativeRenderOptions {
                forward: state.forward_options,
                ..options
            },
        )?;
        bounds.admit(options, true)?;
        state.validate(source, cancel)?;
        let (raster, _) = GpuRasterVjp::run_cancellable(
            ctx,
            &state.request,
            &state.forward,
            pixels,
            options.backward,
            cancel,
        )?;
        let (geometry, _) = GpuProjectionVjp::run_cancellable(
            ctx,
            &state.request,
            &raster.raster,
            GpuProjectionVjpOptions {
                projection: ProjectionVjpOptions {
                    max_host_bytes: options.max_host_bytes,
                },
                max_gpu_bytes: options.max_gpu_bytes,
            },
            cancel,
        )?;
        let inputs = source.color_inputs(
            state.forward.bins.as_ref().expect("saved"),
            Some(&raster.raster),
            cancel,
        )?;
        let (colors, _) = GpuViewColor::run(
            ctx,
            &inputs,
            ViewColorOptions {
                max_host_bytes: options.max_host_bytes,
                max_gpu_bytes: options.max_gpu_bytes,
            },
            cancel,
        )?;
        drop(inputs);
        finish_gradients(source, &geometry, &colors, bounds, cancel)
    }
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
fn finish_gradients(
    source: &NativeRenderRequest<'_>,
    geometry: &crate::ParameterVjpOutput,
    colors: &[ViewColorOutput],
    bounds: NativeRenderBounds,
    cancel: &CancelToken,
) -> Result<NativeModelGradients, DomainError> {
    cancel.check()?;
    let cap = source.capacity();
    let stride = source.basis.stored().row_floats();
    let mut result = NativeModelGradients {
        means: vec![Vector3::zeros(); cap],
        quats_wxyz: vec![[0.0; 4]; cap],
        scales_log: vec![Vector3::zeros(); cap],
        opacities_logit: vec![0.0; cap],
        features_dc: vec![Vector3::zeros(); cap],
        features_sh: vec![0.0; cap * stride],
        host_peak_bound_bytes: bounds.backward_host_peak_bytes,
        model_identity: NativeModelIdentity::for_model(
            source.tensors,
            source.count,
            source.basis.stored(),
            source.color_space,
            cancel,
        )?,
    };
    for (i, color) in colors.iter().enumerate().take(source.count) {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        let g = geometry.gradients[i];
        result.means[i] = Vector3::from_row_slice(&g.mean).cast::<f32>() + color.direction_gradient;
        result.quats_wxyz[i] = g.rotation_wxyz.map(|v| v as f32);
        result.scales_log[i] = Vector3::from_row_slice(&g.scale_log).cast();
        result.opacities_logit[i] = g.opacity_logit as f32;
        result.features_dc[i] = color.dc_gradient;
        result.features_sh[i * stride..(i + 1) * stride]
            .copy_from_slice(&color.row_gradient[..stride]);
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

#[cfg(test)]
#[path = "native_projection_tests.rs"]
mod projection_tests;

#[cfg(test)]
#[path = "native_radius_tests.rs"]
mod radius_tests;
