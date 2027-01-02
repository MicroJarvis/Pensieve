//! Forward-only viewer. The loader writes the three private Cube slices once.
//! Project the resident rows with Brush, then blend instanced footprints
//! directly into the shared attachment. No frame-sized image buffer.
use crate::{
    Preview, RenderCamera,
    compute::{preview::binding, with_scalar},
};
use brush_cube::{
    CubeCount, CubeDevice, CubeDim, CubeTensor, create_tensor, create_tensor_from_slice,
};
use brush_render::{
    camera::calculate_jacobian_clamp_limits,
    kernels::{helpers::PROJECTED_LANES_USIZE, project_visible},
    render::calc_tile_bounds,
    shaders::helpers::ProjectUniforms,
};
use cubecl::wgpu::{AutoCompiler, WgpuServer, wgpu::*};
use glam::{DMat3, DQuat, DVec3, Mat4, UVec2};
use pensieve_engine::PackedGaussians;
use pensieve_gpu::{
    Allocation, AssetError, AssetReleaseHook, AssetStore, Gpu, Handles, PlyStorage,
};
use pensieve_scene::Mask;
use pensieve_viewport::picking::{axial_depth, draw_order};
use pensieve_viewport::{
    DoubleBuffer, Frustum, ModelRequest, NativeImage, OrthographicProjection, ProjectionMode,
};
use std::collections::HashMap;
use std::sync::{
    Arc, Mutex, OnceLock, Weak,
    atomic::{AtomicU64, Ordering},
};
static SOURCE_SLICES: AtomicU64 = AtomicU64::new(0);
static PREVIEW_UPLOADS: AtomicU64 = AtomicU64::new(0);

type CenterPipelines = Arc<Mutex<HashMap<(u32, u32), RenderPipeline>>>;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct PreviewKey {
    asset: pensieve_scene::AssetId,
    source_version: [u64; 2],
    evaluation: Option<([usize; 3], u64, usize)>,
    local: [u32; 16],
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) struct SceneParameterKey {
    pub(super) asset: pensieve_scene::AssetId,
    pub(super) source_version: [u64; 2],
    pub(super) evaluation: Option<([usize; 3], u64, usize)>,
    pub(super) local: [u32; 16],
}

struct CachedPreview {
    model: Model,
    parameters: Arc<PackedGaussians>,
    evaluation: Option<Weak<pensieve_scene::EvaluatedScene>>,
    // The parameter tensors are created outside Gpu::create_buffer, so keep
    // their logical GPU and host charges with the cache entry itself.  An
    // in-flight submission retains the Arc until completion even when a
    // newer key evicts this entry.
    _gpu_allocation: Allocation,
    _cpu_allocation: Allocation,
}

struct CachedSceneParameters {
    cpu: Arc<PackedGaussians>,
    gpu: [CubeTensor; 3],
    evaluation: Option<Weak<pensieve_scene::EvaluatedScene>>,
    _gpu_allocation: Allocation,
    _cpu_allocation: Allocation,
}

#[derive(Default)]
struct PreviewCache {
    entries: HashMap<PreviewKey, Arc<CachedPreview>>,
    scene_parameters: HashMap<SceneParameterKey, Arc<CachedSceneParameters>>,
}

mod overlay;
mod picking;
mod scene;

type Failure = Box<dyn std::error::Error + Send + Sync>;
fn upload(error: impl std::fmt::Display) -> AssetError {
    AssetError::Upload(error.to_string())
}

#[derive(Clone)]
pub struct BrushViewer {
    pub(crate) device: CubeDevice,
    scatter_pipeline: std::sync::Arc<OnceLock<ComputePipeline>>,
    center_pipelines: CenterPipelines,
    preview_cache: Arc<Mutex<PreviewCache>>,
    resident_parameters: Arc<Mutex<HashMap<pensieve_scene::AssetId, [CubeTensor; 3]>>>,
    asset_release_hook: Option<Arc<AssetReleaseHook>>,
}

impl BrushViewer {
    pub(super) fn attach_cache_cleanup(&self, command: &mut CommandBuffer) {
        let cache = Arc::downgrade(&self.preview_cache);
        command.on_submitted_work_done(move || {
            if let Some(cache) = cache.upgrade() {
                let mut cache = cache.lock().unwrap();
                cache.entries.retain(|_, entry| {
                    entry
                        .evaluation
                        .as_ref()
                        .is_none_or(|anchor| anchor.strong_count() != 0)
                });
                cache.scene_parameters.retain(|_, world| {
                    world
                        .evaluation
                        .as_ref()
                        .is_none_or(|anchor| anchor.strong_count() != 0)
                });
            }
        });
    }

    pub fn attach(gpu: &Gpu) -> Result<(Self, Preview), Failure> {
        #[cfg(feature = "internal-training")]
        if gpu.handles().adapter().get_info().backend != Backend::Metal {
            return Err("internal-training requires Metal".into());
        }
        let (device, preview) = with_scalar(gpu, |scalar| scalar.render())?;
        let mut viewer = Self::from_device(device);
        let cache = Arc::downgrade(&viewer.preview_cache);
        let resident_parameters = Arc::downgrade(&viewer.resident_parameters);
        let hook: Arc<AssetReleaseHook> = Arc::new(move |asset| {
            if let Some(cache) = cache.upgrade() {
                let mut cache = cache.lock().unwrap();
                cache.entries.retain(|key, _| key.asset != asset);
                cache.scene_parameters.retain(|key, _| key.asset != asset);
            }
            if let Some(resident_parameters) = resident_parameters.upgrade() {
                resident_parameters.lock().unwrap().remove(&asset);
            }
        });
        gpu.register_asset_release_hook(hook.clone());
        viewer.asset_release_hook = Some(hook);
        Ok((viewer, preview))
    }

    pub(crate) fn from_device(device: CubeDevice) -> Self {
        Self {
            device,
            scatter_pipeline: Default::default(),
            center_pipelines: Default::default(),
            preview_cache: Default::default(),
            resident_parameters: Default::default(),
            asset_release_hook: None,
        }
    }

    pub(super) fn resident_parameters(
        &self,
        gpu: &Gpu,
        asset: pensieve_scene::AssetId,
    ) -> Result<[CubeTensor; 3], Failure> {
        if let Some(parameters) = self
            .resident_parameters
            .lock()
            .unwrap()
            .get(&asset)
            .cloned()
        {
            return Ok(parameters);
        }
        let mut parameters = None;
        let command = gpu.encode_asset(asset, |model: &Model| {
            parameters = Some(model.params.clone());
            Ok(gpu
                .handles()
                .device()
                .create_command_encoder(&Default::default())
                .finish())
        })?;
        gpu.handles().queue().submit([command]);
        let parameters = parameters.ok_or("missing resident parameters")?;
        self.resident_parameters
            .lock()
            .unwrap()
            .insert(asset, parameters.clone());
        Ok(parameters)
    }

    pub fn assets(&self, gpu: &Gpu) -> AssetStore {
        let device = self.device.clone();
        let max = gpu
            .handles()
            .device()
            .limits()
            .max_storage_buffer_binding_size;
        gpu.asset_store().with_storage(move |n, k| {
            let model = Model::new(&device, n, k, max)?;
            SOURCE_SLICES.fetch_add(model.params.len() as u64, Ordering::Relaxed);
            Ok(Box::new(model))
        })
    }

    /// Count actual persistent tensor allocations. Disposable preview
    /// models and the adapter's scratch tensors are excluded.
    pub fn source_allocations() -> u64 {
        SOURCE_SLICES.load(Ordering::Relaxed)
    }

    /// Count uploads into transient cached preview parameter buffers.
    /// Camera-only frames and cache hits do not increment this counter.
    pub fn preview_uploads(&self) -> u64 {
        PREVIEW_UPLOADS.load(Ordering::Relaxed)
    }

    /// Release every cached transient preview and its ledger charge.
    pub fn clear_preview_cache(&self) {
        let mut cache = self.preview_cache.lock().unwrap();
        cache.entries.clear();
        cache.scene_parameters.clear();
    }

    /// Release cached previews for one retired or replaced asset.
    pub fn release_preview_asset(&self, asset: pensieve_scene::AssetId) {
        let mut cache = self.preview_cache.lock().unwrap();
        cache.entries.retain(|key, _| key.asset != asset);
        cache.scene_parameters.retain(|key, _| key.asset != asset);
    }

    /// Explicit diagnostics only. Compare all three device slices bit-for-bit
    /// with the published immutable snapshot. Never a render input.
    pub fn check_parameters(gpu: &Gpu, id: pensieve_scene::AssetId) -> Result<(), Failure> {
        Self::inspect_parameters(gpu, id, |_, _, _| {})
    }

    /// Report the backing buffer label, slice offset and verified device
    /// bytes for transforms, SH and opacity without exposing a wgpu handle.
    pub fn inspect_parameters(
        gpu: &Gpu,
        id: pensieve_scene::AssetId,
        mut inspect: impl FnMut(u64, u64, &[u8]),
    ) -> Result<(), Failure> {
        use std::hash::{DefaultHasher, Hash, Hasher};
        let host = gpu.asset_store().get(id).ok_or("missing asset")?;
        let p = host.points().parameters();
        let command = gpu.encode_asset(id, |model: &Model| {
            for (t, values) in model
                .params
                .iter()
                .zip([p.transforms(), p.sh(), p.opacity_logits()])
            {
                let bytes = t.client.read_one(t.handle.clone())?;
                if !bytes
                    .iter()
                    .copied()
                    .eq(values.iter().flat_map(|v| v.to_ne_bytes()))
                {
                    return Err("resident parameters differ from host".into());
                }
                let lease = t
                    .client
                    .get_resource::<WgpuServer<AutoCompiler>>(t.handle.clone())
                    .map_err(upload)?;
                let r = lease.resource();
                let mut hash = DefaultHasher::new();
                r.buffer.hash(&mut hash);
                inspect(hash.finish(), r.offset, &bytes);
            }
            Ok(gpu
                .handles()
                .device()
                .create_command_encoder(&Default::default())
                .finish())
        })?;
        let index = gpu.handles().queue().submit([command]);
        gpu.handles().wait(Some(index))?;
        Ok(())
    }

    pub fn render(
        &self,
        gpu: &Gpu,
        frames: &mut DoubleBuffer,
        id: u64,
        request: ModelRequest,
    ) -> Result<SubmissionIndex, Failure> {
        frames.render(gpu, request.size(), id, |image| {
            self.encode(gpu, request, image)
        })
    }

    /// Only use this camera after the corresponding DoubleBuffer read lease
    /// is ready. An evaluated preview does not match the host point table.
    pub fn render_pickable(
        &self,
        gpu: &Gpu,
        frames: &mut DoubleBuffer,
        id: u64,
        request: ModelRequest,
    ) -> Result<pensieve_scene::camera::Camera, Failure> {
        if request.evaluated().is_some() {
            return Err("selection requires the original point table".into());
        }
        self.render_selection(gpu, frames, id, request)
    }

    /// A world-space tool can select against the evaluated source itself.
    /// Retain the exact camera used for this particular preview.
    pub fn render_selection(
        &self,
        gpu: &Gpu,
        frames: &mut DoubleBuffer,
        id: u64,
        request: ModelRequest,
    ) -> Result<pensieve_scene::camera::Camera, Failure> {
        let mut camera = None;
        frames.render(gpu, request.size(), id, |image| {
            self.encode_visible(gpu, request, image, &mut camera)
        })?;
        camera.ok_or_else(|| "missing viewport camera".into())
    }

    fn encode(
        &self,
        gpu: &Gpu,
        request: ModelRequest,
        image: &NativeImage,
    ) -> Result<CommandBuffer, Failure> {
        if request.asset().is_some() || request.instances().is_some() {
            self.encode_visible(gpu, request, image, &mut None)
        } else {
            draw(gpu, image, None, &[])
        }
    }

    fn encode_visible(
        &self,
        gpu: &Gpu,
        request: ModelRequest,
        image: &NativeImage,
        camera: &mut Option<pensieve_scene::camera::Camera>,
    ) -> Result<CommandBuffer, Failure> {
        if request.instances().is_some() {
            return self.encode_scene(gpu, &request, image, camera);
        }
        let asset = request.asset().ok_or("hidden asset")?;
        let center_pipelines = Arc::clone(&self.center_pipelines);
        gpu.encode_asset(asset, |model: &Model| {
            let store = gpu.asset_store();
            let host = store.get(asset).ok_or("missing asset")?;
            let evaluated = request.evaluated();
            if evaluated.is_some_and(|scene| !scene.matches_source(host.points())) {
                return Err("evaluated scene source is stale".into());
            }
            let local = request.preview_state().local;
            let transformed = local != Default::default();
            let (command, scene) =
                if transformed || evaluated.is_some_and(|s| s.has_parameter_override()) {
                    // Never write into a resident asset, even for one frame.
                    // Keep the transformed parameter plane with the cached
                    // model so camera-only frames do no CPU rebuild or upload.
                    let key = PreviewKey {
                        asset,
                        source_version: [
                            host.points().version().topology,
                            host.points().version().data,
                        ],
                        evaluation: request.evaluation_identity(),
                        local: local.matrix().to_cols_array().map(f32::to_bits),
                    };
                    let bytes = model.n as u64 * (11 + 3 * model.k as u64) * 4;
                    let cached = self.preview_cache.lock().unwrap();
                    let mut cache = cached;
                    cache.entries.retain(|_, entry| {
                        entry
                            .evaluation
                            .as_ref()
                            .is_none_or(|anchor| anchor.strong_count() != 0)
                    });
                    let cached = cache.entries.get(&key).cloned();
                    drop(cache);
                    let cached = if let Some(cached) = cached {
                        cached
                    } else {
                        let gpu_pending = gpu
                            .ledger()
                            .reserve_kind(pensieve_gpu::AllocationKind::Editing, bytes)?;
                        let cpu_pending = store
                            .cpu_ledger()
                            .reserve_kind(pensieve_gpu::AllocationKind::Editing, bytes)?;
                        let source = evaluated
                            .map_or_else(|| host.points().parameters(), |s| s.parameters());
                        let mut parameters = source.clone();
                        if transformed {
                            local.transform_preview(&mut parameters)?;
                        }
                        let parameters = Arc::new(parameters);
                        let max = image.device().limits().max_storage_buffer_binding_size;
                        let preview = Model::new(&self.device, model.n, model.k, max)?;
                        preview.finish(&parameters)?;
                        preview.write(
                            gpu.handles(),
                            0,
                            [
                                parameters.transforms(),
                                parameters.sh(),
                                parameters.opacity_logits(),
                            ]
                            .map(brush_cube::bytemuck::cast_slice),
                        )?;
                        PREVIEW_UPLOADS.fetch_add(1, Ordering::Relaxed);
                        let cached = Arc::new(CachedPreview {
                            model: preview,
                            parameters,
                            evaluation: request.evaluated().map(Arc::downgrade),
                            _gpu_allocation: gpu_pending.commit(),
                            _cpu_allocation: cpu_pending.commit(),
                        });
                        let mut cache = self.preview_cache.lock().unwrap();
                        // A new source revision supersedes older transient
                        // models for this asset. In-flight submissions retain
                        // their Arc until the completion callback runs.
                        cache
                            .entries
                            .retain(|candidate, _| candidate.asset != asset);
                        cache.entries.insert(key, cached.clone());
                        cached
                    };
                    let (command, scene) = cached.model.encode(
                        &self.device,
                        &request,
                        image,
                        gpu,
                        &cached.parameters,
                        &center_pipelines,
                    )?;
                    let cache = Arc::downgrade(&self.preview_cache);
                    command.on_submitted_work_done(move || {
                        drop(cached);
                        if let Some(cache) = cache.upgrade() {
                            let mut cache = cache.lock().unwrap();
                            cache.entries.retain(|_, entry| {
                                entry
                                    .evaluation
                                    .as_ref()
                                    .is_none_or(|anchor| anchor.strong_count() != 0)
                            });
                            cache.scene_parameters.retain(|_, world| {
                                world
                                    .evaluation
                                    .as_ref()
                                    .is_none_or(|anchor| anchor.strong_count() != 0)
                            });
                        }
                    });
                    (command, scene)
                } else {
                    model.encode(
                        &self.device,
                        &request,
                        image,
                        gpu,
                        host.points().parameters(),
                        &center_pipelines,
                    )?
                };
            *camera = Some(scene);
            Ok(command)
        })
    }

    /// One-shot offline export only. Composite premultiplied RGBA on the
    /// same black background as Studio and remove row alignment padding.
    pub fn export_rgb(&self, gpu: &Gpu, request: ModelRequest) -> Result<Vec<u8>, Failure> {
        let [width, height] = request.size();
        let handles = gpu.handles();
        let image = NativeImage::export(gpu, width, height)?;
        let texture = image.view().texture();
        let pitch = (width * 4).next_multiple_of(COPY_BYTES_PER_ROW_ALIGNMENT);
        let staging = gpu.create_buffer(&BufferDescriptor {
            label: Some("offline RGB export"),
            size: u64::from(pitch) * u64::from(height),
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })?;
        let buffer = staging.resource();
        let render = self.encode(gpu, request, &image)?;
        let mut copy = handles.device().create_command_encoder(&Default::default());
        copy.copy_texture_to_buffer(
            texture.as_image_copy(),
            TexelCopyBufferInfo {
                buffer,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(pitch),
                    rows_per_image: Some(height),
                },
            },
            texture.size(),
        );
        let index = handles.queue().submit([render, copy.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        buffer.map_async(MapMode::Read, .., move |result| {
            let _ = tx.send(result);
        });
        handles.wait(Some(index))?;
        rx.try_recv()??;
        let mut rgb = Vec::with_capacity(width as usize * height as usize * 3);
        {
            let data = buffer.get_mapped_range(..)?;
            for row in data.chunks_exact(pitch as usize) {
                for pixel in row[..width as usize * 4].as_chunks::<4>().0 {
                    rgb.extend_from_slice(&pixel[..3]);
                }
            }
        }
        buffer.unmap();
        Ok(rgb)
    }
}

struct Order {
    min: DVec3,
    max: DVec3,
    indices: CubeTensor,
}

struct Model {
    n: usize,
    k: usize,
    params: [CubeTensor; 3],
    order: OnceLock<Order>,
    inverse: CubeTensor,
    projected: CubeTensor,
    _scratch: Allocation,
}

impl Model {
    fn new(device: &CubeDevice, n: usize, k: usize, max: u64) -> Result<Self, AssetError> {
        const _: () = assert!(PROJECTED_LANES_USIZE == 9);
        if n as u64 * 4 * 10.max(3 * k as u64) > max {
            return Err(upload(format!(
                "Storage binding limit {max} bytes. Reduce points or SH degree."
            )));
        }
        let float = serde_json::from_str(r#""F32""#).map_err(upload)?;
        let uint = serde_json::from_str(r#""U32""#).map_err(upload)?;
        let charge = Gpu::global_ledger()
            .unwrap()
            .reserve_kind(pensieve_gpu::AllocationKind::Editing, 40 * n as u64 + 4)
            .map_err(|e| AssetError::Allocation(pensieve_gpu::AllocationError::Budget(e)))?;
        Ok(Self {
            n,
            k,
            params: [
                create_tensor([n, 10], device, float),
                create_tensor([n, k, 3], device, float),
                create_tensor([n], device, float),
            ],
            order: OnceLock::new(),
            inverse: create_tensor([1], device, uint),
            projected: create_tensor([n, 9], device, float),
            _scratch: charge.commit(),
        })
    }
}

impl PlyStorage for Model {
    fn write(&self, owner: &Handles, first: usize, fields: [&[u8]; 3]) -> Result<(), AssetError> {
        for (i, ((param, width), bytes)) in self
            .params
            .iter()
            .zip([10, 3 * self.k, 1])
            .zip(fields)
            .enumerate()
        {
            let lease = param
                .client
                .get_resource::<WgpuServer<AutoCompiler>>(param.handle.clone())
                .map_err(upload)?;
            let r = lease.resource();
            let start = (first * width * 4) as u64;
            if r.size != (self.n * width * 4) as u64 || start + bytes.len() as u64 > r.size {
                return Err(upload("invalid parameter slice"));
            }
            eprintln!(
                "model field={i} offset={} bytes={} buffer={:?}",
                r.offset + start,
                bytes.len(),
                r.buffer
            );
            owner
                .queue()
                .write_buffer(&r.buffer, r.offset + start, bytes);
        }
        Ok(())
    }

    fn finish(&self, model: &PackedGaussians) -> Result<(), AssetError> {
        // Keep the initial +Z order for resizes and resets.
        // Never permute parameters or stable point IDs.
        let rows = model.transforms().as_chunks::<10>().0;
        let mut min = DVec3::splat(f64::INFINITY);
        let mut max = -min;
        for t in rows {
            let p = DVec3::new(t[0].into(), t[1].into(), t[2].into());
            let radius = 2. * f64::from(t[7].max(t[8]).max(t[9])).exp();
            let norm = t[3..7].iter().map(|v| v * v).sum::<f32>();
            if !radius.is_finite()
                || radius > 1e18
                || !norm.is_finite()
                || norm <= f32::MIN_POSITIVE
            {
                return Err(upload("invalid Gaussian scale or rotation"));
            }
            min = min.min(p - radius);
            max = max.max(p + radius);
        }
        let mut ids: Vec<u32> = (0..self.n as u32).collect();
        ids.sort_unstable_by(|&a, &b| {
            rows[b as usize][2]
                .total_cmp(&rows[a as usize][2])
                .then(a.cmp(&b))
        });
        let device = &self.params[0].device;
        let uint = serde_json::from_str(r#""U32""#).map_err(upload)?;
        let indices = create_tensor_from_slice(&ids, device, uint);
        indices.client.flush().map_err(upload)?;
        self.order
            .set(Order { min, max, indices })
            .map_err(|_| upload("duplicate indexing"))
    }
}

impl Model {
    fn encode(
        &self,
        device: &CubeDevice,
        request: &ModelRequest,
        image: &NativeImage,
        gpu: &Gpu,
        parameters: &PackedGaussians,
        center_pipelines: &CenterPipelines,
    ) -> Result<(CommandBuffer, pensieve_scene::camera::Camera), Failure> {
        let order = self.order.get().ok_or("unfinished asset")?;
        let size = UVec2::from(request.size());
        let scene = request.camera(order.min, order.max)?;
        let lines = request.guide_lines(scene);
        let isolated = request
            .instance()
            .0
            .and_then(|node| request.isolated_ids(node));
        if request.projection() == ProjectionMode::Orthographic {
            let asset = request.asset().ok_or("hidden asset")?;
            let host = gpu.asset_store().get(asset).ok_or("missing asset")?;
            let transforms = parameters.transforms().as_chunks::<10>().0;
            let depth = axial_depth(scene);
            let mut rows: Vec<u32> = (0..self.n as u32)
                .filter(|&row| {
                    request.evaluated().map_or_else(
                        || host.points().masks().get(Mask::Visibility, row as usize) == Ok(true),
                        |evaluated| evaluated.is_visible(row as usize),
                    ) && isolated.is_none_or(|ids| {
                        host.points()
                            .point_at(host.points().version(), row as usize)
                            .is_ok_and(|point| ids.contains(&point.id))
                    }) && scene
                        .clip
                        .ndc_depth(depth(&transforms[row as usize]))
                        .is_some()
                })
                .collect();
            rows.sort_unstable_by(|&a, &b| {
                draw_order(
                    (depth(&transforms[a as usize]), a),
                    (depth(&transforms[b as usize]), b),
                )
            });
            if rows.is_empty() {
                return Ok((draw(gpu, image, None, &lines)?, scene));
            }
            let center = (order.min + order.max) * 0.5;
            let distance = if request.uses_authored_camera() {
                scene.pose.center().distance(center)
            } else {
                request
                    .navigation()
                    .focus_distance(Some((order.min, order.max)))
            };
            let ortho = OrthographicProjection::from_camera(scene, distance);
            let (_, state) = request.instance();
            let projected =
                project_orthographic(parameters, &rows, scene, ortho, state.tint, state.opacity);
            let owned = gpu.create_buffer(&BufferDescriptor {
                label: Some("orthographic projections"),
                size: projected.len() as u64 * 4,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })?;
            gpu.handles().queue().write_buffer(
                owned.resource(),
                0,
                brush_cube::bytemuck::cast_slice(&projected),
            );
            let centers = request
                .draw_centers()
                .then(|| {
                    upload_center_markers(
                        gpu,
                        parameters,
                        &rows,
                        scene,
                        Some(ortho),
                        &host,
                        request,
                        request.center_opacity(),
                    )
                })
                .transpose()?;
            let command = draw_owned(
                gpu,
                image,
                owned,
                centers,
                rows.len() as u32,
                &lines,
                true,
                center_pipelines,
            )?;
            return Ok((command, scene));
        }
        let camera = RenderCamera::try_from(scene)?.raw;
        let asset = request.asset().ok_or("hidden asset")?;
        let store = gpu.asset_store();
        let host = store.get(asset).ok_or("missing asset")?;
        let source_all_visible = host
            .points()
            .masks()
            .words(Mask::Visibility)
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum::<usize>()
            == self.n;
        let all_visible = request
            .evaluated()
            .map_or(source_all_visible, |evaluated| evaluated.all_visible())
            && isolated.is_none();
        let z = axial_depth(scene);
        let transforms = parameters.transforms().as_chunks::<10>().0;
        let centers = if request.draw_centers() {
            let mut rows = (0..self.n as u32)
                .filter(|&row| {
                    request.evaluated().map_or_else(
                        || host.points().masks().get(Mask::Visibility, row as usize) == Ok(true),
                        |evaluated| evaluated.is_visible(row as usize),
                    ) && isolated.is_none_or(|ids| {
                        host.points()
                            .point_at(host.points().version(), row as usize)
                            .is_ok_and(|point| ids.contains(&point.id))
                    }) && scene.clip.ndc_depth(z(&transforms[row as usize])).is_some()
                })
                .collect::<Vec<_>>();
            rows.sort_unstable_by(|&a, &b| {
                draw_order(
                    (z(&transforms[a as usize]), a),
                    (z(&transforms[b as usize]), b),
                )
            });
            (!rows.is_empty())
                .then(|| {
                    upload_center_markers(
                        gpu,
                        parameters,
                        &rows,
                        scene,
                        None,
                        &host,
                        request,
                        request.center_opacity(),
                    )
                })
                .transpose()?
        } else {
            None
        };
        // project_visible expects pre-culled, depth-ordered indices. Keep the
        // fit order immutable and only stream indices for a moving camera.
        let (indices, visible, charge) = if request.navigation() == Default::default()
            && !request.uses_authored_camera()
            && all_visible
        {
            (order.indices.clone(), self.n as u32, None)
        } else {
            let rows = parameters.transforms().as_chunks::<10>().0;
            let _scratch = store
                .cpu_ledger()
                .reserve_kind(pensieve_gpu::AllocationKind::Sorting, self.n as u64 * 4)?;
            let depth = |id: u32| z(&rows[id as usize]);
            let mut ids = Vec::with_capacity(self.n);
            ids.extend((0..self.n as u32).filter(|&i| {
                request.evaluated().map_or_else(
                    || host.points().masks().get(Mask::Visibility, i as usize) == Ok(true),
                    |evaluated| evaluated.is_visible(i as usize),
                ) && isolated.is_none_or(|ids| {
                    host.points()
                        .point_at(host.points().version(), i as usize)
                        .is_ok_and(|point| ids.contains(&point.id))
                }) && scene.clip.ndc_depth(depth(i)).is_some()
            }));
            if ids.is_empty() {
                return Ok((draw(gpu, image, None, &lines)?, scene));
            }
            ids.sort_unstable_by(|&a, &b| draw_order((depth(a), a), (depth(b), b)));
            let charge = Gpu::global_ledger()
                .unwrap()
                .reserve_kind(pensieve_gpu::AllocationKind::Sorting, ids.len() as u64 * 4)?;
            let uint = serde_json::from_str(r#""U32""#)?;
            (
                create_tensor_from_slice(&ids, device, uint),
                ids.len() as u32,
                Some(charge.commit_checked()?),
            )
        };
        self.project(
            device,
            camera,
            size,
            indices,
            visible,
            image.device().limits().max_compute_workgroups_per_dimension,
        )?;
        let n = self.n as u32;
        let client = device.client();
        let lease =
            client.get_resource::<WgpuServer<AutoCompiler>>(self.projected.handle.clone())?;
        let command = draw_with_centers(
            gpu,
            image,
            Some((binding(lease.resource(), 0, 36 * u64::from(n))?, visible)),
            centers,
            &lines,
            center_pipelines,
        )?;
        command.on_submitted_work_done(move || drop((lease, charge)));
        Ok((command, scene))
    }

    // Shared by the viewer and edit picking. Only the index order and
    // consumer differ. Both receive Brush's exact xy, conic and opacity.
    fn project(
        &self,
        device: &CubeDevice,
        camera: brush_render::camera::Camera,
        size: UVec2,
        indices: CubeTensor,
        visible: u32,
        limit: u32,
    ) -> Result<(), Failure> {
        let pinhole = camera.build_pinhole_params(size);
        let degree = self.k.isqrt() as u32 - 1;
        let n = self.n as u32;
        let uniforms = ProjectUniforms {
            viewmat: Mat4::from(camera.world_to_local()).to_cols_array_2d(),
            camera_model: camera.camera_model,
            camera_position: camera.position.extend(0.).to_array(),
            half_max_render_fov: 0.525 * (camera.fov_x as f32).hypot(camera.fov_y as f32),
            pinhole_params: pinhole,
            jacobian_clamp_limits: calculate_jacobian_clamp_limits(
                size,
                pinhole,
                camera.camera_model,
            ),
            img_size: size.into(),
            tile_bounds: calc_tile_bounds(size).into(),
            sh_degree: degree,
            total_splats: n,
            num_visible: visible,
            log_scale_offset: 0.,
        };
        let client = device.client();
        if self.params[0].device != *device {
            return Err("unexpected model device".into());
        }
        let [transforms, sh, opacity] = self.params.clone();
        let groups = visible.div_ceil(project_visible::WG_SIZE);
        let y = groups.div_ceil(limit);
        project_visible::project_visible_kernel::launch(
            &client,
            CubeCount::new_3d(groups.div_ceil(y), y, 1),
            CubeDim::new_1d(project_visible::WG_SIZE),
            transforms.into_tensor_arg(),
            sh.into_tensor_arg(),
            opacity.clone().into_tensor_arg(),
            opacity.into_tensor_arg(),
            indices.into_tensor_arg(),
            self.inverse.clone().into_tensor_arg(),
            self.projected.clone().into_tensor_arg(),
            uniforms.to_launch_object(),
            false,
            false,
            false,
            degree,
            camera.camera_model,
        );
        client.flush()?;
        Ok(())
    }
}

fn draw(
    gpu: &Gpu,
    image: &NativeImage,
    splats: Option<(BindGroupEntry<'_>, u32)>,
    lines: &[[f32; 2]],
) -> Result<CommandBuffer, Failure> {
    draw_frame(gpu, image, splats, None, None, lines, false, None)
}

fn draw_with_centers(
    gpu: &Gpu,
    image: &NativeImage,
    splats: Option<(BindGroupEntry<'_>, u32)>,
    centers: Option<pensieve_gpu::Managed<Buffer>>,
    lines: &[[f32; 2]],
    center_pipelines: &CenterPipelines,
) -> Result<CommandBuffer, Failure> {
    draw_frame(
        gpu,
        image,
        splats,
        None,
        centers,
        lines,
        false,
        Some(center_pipelines),
    )
}

fn project_orthographic(
    parameters: &PackedGaussians,
    rows: &[u32],
    camera: pensieve_scene::camera::Camera,
    ortho: OrthographicProjection,
    tint: [u8; 3],
    instance_opacity: u8,
) -> Vec<f32> {
    let jacobian = ortho.jacobian();
    let view_rotation = camera.pose.world_to_camera().matrix3;
    let tint = DVec3::from_array(tint.map(|channel| f64::from(channel) / 255.0));
    let instance_opacity = f64::from(instance_opacity) / 255.0;
    let mut result = Vec::with_capacity(rows.len() * 9);
    for &row in rows {
        let Some(point) = parameters.point(row as usize) else {
            result.extend([0.0; 9]);
            continue;
        };
        let world = DVec3::from_array(point.position.map(f64::from));
        let Ok(projected) = ortho.project_unbounded(world) else {
            result.extend([0.0; 9]);
            continue;
        };
        let pixel = projected.pixel;
        let q = point.rotation_wxyz;
        let rotation = DQuat::from_xyzw(
            f64::from(q[1]),
            f64::from(q[2]),
            f64::from(q[3]),
            f64::from(q[0]),
        )
        .normalize();
        let scale = DVec3::from_array(point.log_scale.map(f64::from).map(f64::exp));
        let local = DMat3::from_diagonal(scale);
        let basis = DMat3::from_quat(rotation) * local;
        let covariance = view_rotation * basis * basis.transpose() * view_rotation.transpose();
        let row0 = DVec3::from_array(jacobian[0]);
        let row1 = DVec3::from_array(jacobian[1]);
        let c00 = row0.dot(covariance * row0) + 0.3;
        let c01 = row0.dot(covariance * row1);
        let c11 = row1.dot(covariance * row1) + 0.3;
        let det = c00 * c11 - c01 * c01;
        if !det.is_finite() || det <= 0.0 || !pixel.is_finite() {
            result.extend([0.0; 9]);
            continue;
        }
        let conic = [c11 / det, -c01 / det, c00 / det];
        let opacity = (1.0 / (1.0 + (-f64::from(point.opacity_logit)).exp())) * instance_opacity;
        if !opacity.is_finite() || opacity < 1.0 / 255.0 {
            result.extend([0.0; 9]);
            continue;
        }
        let sh = point.sh.first().copied().unwrap_or([0.0; 3]);
        let color = DVec3::new(
            f64::from(sh[0]) * 0.282_094_8 + 0.5,
            f64::from(sh[1]) * 0.282_094_8 + 0.5,
            f64::from(sh[2]) * 0.282_094_8 + 0.5,
        ) * tint;
        result.extend([
            pixel.x as f32,
            pixel.y as f32,
            conic[0] as f32,
            conic[1] as f32,
            conic[2] as f32,
            opacity as f32,
            color.x as f32,
            color.y as f32,
            color.z as f32,
        ]);
    }
    result
}

#[allow(clippy::too_many_arguments)]
fn upload_center_markers(
    gpu: &Gpu,
    parameters: &PackedGaussians,
    rows: &[u32],
    camera: pensieve_scene::camera::Camera,
    ortho: Option<OrthographicProjection>,
    host: &pensieve_gpu::HostPoints,
    request: &ModelRequest,
    opacity_scale: f32,
) -> Result<pensieve_gpu::Managed<Buffer>, Failure> {
    let node = request.instance().0;
    let mut data = Vec::with_capacity(rows.len() * 4);
    for &row in rows {
        let Some(point) = parameters.point(row as usize) else {
            data.extend([2., 2., 0., 0.]);
            continue;
        };
        let world = DVec3::from_array(point.position.map(f64::from));
        let projected = ortho
            .map(|projection| projection.project_unbounded(world))
            .unwrap_or_else(|| Frustum(camera).project(world));
        let (position, opacity) = match projected {
            Ok(point) => {
                let alpha = f32::from(request.preview_state().opacity) / 255. * opacity_scale;
                let alpha = if alpha <= 0. {
                    0.
                } else {
                    alpha.clamp(0.2, 1.)
                };
                (point.ndc.truncate().as_vec2().to_array(), alpha)
            }
            Err(_) => ([2.; 2], 0.),
        };
        let selected = node
            .and_then(|node| request.selected_ids(node))
            .and_then(|ids| {
                host.points()
                    .point_at(host.points().version(), row as usize)
                    .ok()
                    .map(|p| ids.contains(&p.id))
            })
            .unwrap_or(false);
        let opacity = if request.center_overlay() || selected {
            opacity
        } else {
            0.
        };
        data.extend([
            position[0],
            position[1],
            opacity,
            if selected { 1. } else { 0. },
        ]);
    }
    let buffer = gpu.create_buffer_kind(
        pensieve_gpu::AllocationKind::Sorting,
        &BufferDescriptor {
            label: Some("GPU center markers"),
            size: data.len() as u64 * 4,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        },
    )?;
    gpu.handles().queue().write_buffer(
        buffer.resource(),
        0,
        brush_cube::bytemuck::cast_slice(&data),
    );
    Ok(buffer)
}

#[allow(clippy::too_many_arguments)]
fn draw_owned(
    gpu: &Gpu,
    image: &NativeImage,
    buffer: pensieve_gpu::Managed<Buffer>,
    centers: Option<pensieve_gpu::Managed<Buffer>>,
    count: u32,
    lines: &[[f32; 2]],
    orthographic: bool,
    center_pipelines: &CenterPipelines,
) -> Result<CommandBuffer, Failure> {
    let entry = BindGroupEntry {
        binding: 0,
        resource: buffer.resource().as_entire_binding(),
    };
    let command = draw_frame(
        gpu,
        image,
        Some((entry, count)),
        None,
        centers,
        lines,
        orthographic,
        Some(center_pipelines),
    )?;
    command.on_submitted_work_done(move || drop(buffer));
    Ok(command)
}

#[allow(clippy::too_many_arguments)]
fn draw_frame(
    gpu: &Gpu,
    image: &NativeImage,
    splats: Option<(BindGroupEntry<'_>, u32)>,
    scene: Option<pensieve_gpu::Managed<Buffer>>,
    centers: Option<pensieve_gpu::Managed<Buffer>>,
    lines: &[[f32; 2]],
    orthographic: bool,
    center_pipelines: Option<&CenterPipelines>,
) -> Result<CommandBuffer, Failure> {
    let device = image.device();
    let view = image.view();
    let size = view.texture().size();
    let mut encoder = device.create_command_encoder(&Default::default());
    let coverage = scene
        .as_ref()
        .map(|projection| {
            pensieve_gpu::picking::ScenePass::prepare(
                gpu,
                &mut encoder,
                projection.resource(),
                [size.width, size.height],
            )
        })
        .transpose()?;
    let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
        label: Some("PLY viewport"),
        color_attachments: &[Some(RenderPassColorAttachment {
            view,
            resolve_target: None,
            depth_slice: None,
            ops: Operations {
                load: LoadOp::Clear(Color::TRANSPARENT),
                store: StoreOp::Store,
            },
        })],
        ..Default::default()
    });
    eprintln!(
        "model attachment visible={} native={view:?}",
        splats.is_some() || coverage.is_some()
    );
    if let Some(tiles) = &coverage {
        tiles.draw(&mut pass);
    }
    if let Some((entry, n)) = splats {
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("PLY footprints"),
            source: ShaderSource::Wgsl(if orthographic {
                include_str!("viewer/orthographic.wgsl").into()
            } else {
                include_str!("viewer.wgsl").into()
            }),
        });
        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("PLY footprints"),
            layout: None,
            vertex: VertexState {
                module: &shader,
                entry_point: None,
                buffers: &[],
                compilation_options: PipelineCompilationOptions {
                    constants: &[("width", size.width.into()), ("height", size.height.into())],
                    ..Default::default()
                },
            },
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: None,
                compilation_options: Default::default(),
                targets: &[Some(ColorTargetState {
                    format: view.texture().format(),
                    blend: Some(BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let bind = device.create_bind_group(&BindGroupDescriptor {
            label: Some("PLY projection"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[entry],
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.draw(0..6, 0..n);
    }
    if let Some(centers) = centers.as_ref() {
        let pipelines = center_pipelines.ok_or("missing center pipeline cache")?;
        let pipeline = pipelines
            .lock()
            .unwrap()
            .entry((size.width, size.height))
            .or_insert_with(|| {
                let shader = device.create_shader_module(ShaderModuleDescriptor {
                    label: Some("GPU center overlay"),
                    source: ShaderSource::Wgsl(include_str!("viewer/centers.wgsl").into()),
                });
                device.create_render_pipeline(&RenderPipelineDescriptor {
                    label: Some("GPU center overlay"),
                    layout: None,
                    vertex: VertexState {
                        module: &shader,
                        entry_point: None,
                        buffers: &[],
                        compilation_options: PipelineCompilationOptions {
                            constants: &[
                                ("width", size.width.into()),
                                ("height", size.height.into()),
                            ],
                            ..Default::default()
                        },
                    },
                    fragment: Some(FragmentState {
                        module: &shader,
                        entry_point: None,
                        compilation_options: Default::default(),
                        targets: &[Some(ColorTargetState {
                            format: view.texture().format(),
                            blend: Some(BlendState::ALPHA_BLENDING),
                            write_mask: ColorWrites::ALL,
                        })],
                    }),
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    multiview_mask: None,
                    cache: None,
                })
            })
            .clone();
        let bind = device.create_bind_group(&BindGroupDescriptor {
            label: Some("GPU center positions"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[BindGroupEntry {
                binding: 0,
                resource: centers.resource().as_entire_binding(),
            }],
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.draw(0..6, 0..(centers.resource().size() / 16) as u32);
    }
    let vertices = (!lines.is_empty())
        .then(|| overlay::draw(gpu, &mut pass, view.texture().format(), lines))
        .transpose()?;
    drop(pass);
    let command = encoder.finish();
    if coverage.is_some() || vertices.is_some() || centers.is_some() {
        command.on_submitted_work_done(move || drop((scene, centers, coverage, vertices)));
    }
    Ok(command)
}
