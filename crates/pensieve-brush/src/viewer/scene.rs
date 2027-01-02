//! A single ordered nine-lane Brush projection shared by display and clicks.
//! The scene owner supplies visibility and immutable per-node publications.
use super::*;
use pensieve_gpu::{
    HostPoints, Managed,
    picking::{Identity, Picks, composite},
};
use pensieve_scene::PointRef;
use pensieve_scene::camera::Camera;
use pensieve_viewport::picking::{PickInstance, PickingMode, VISIBLE_CONTRIBUTION_THRESHOLD};
use pensieve_viewport::{
    Frustum, OrthographicProjection, ProjectionMode, SceneInstance, picking::PickQuery,
};
use std::sync::Arc;

struct Prepared<'a> {
    camera: Camera,
    ortho: Option<OrthographicProjection>,
    batches: Vec<Batch<'a>>,
    order: Vec<(Identity, usize, usize)>,
    host: pensieve_gpu::Reservation,
}

impl Batch<'_> {
    fn pack(&self, i: usize, camera: Camera, ortho: OrthographicProjection) -> Vec<f32> {
        super::project_orthographic(
            self.world.cpu(),
            &[self.rows[i]],
            camera,
            ortho,
            self.instance.state.tint,
            self.instance.state.opacity,
        )
    }
}

struct Batch<'a> {
    instance: &'a SceneInstance,
    host: Arc<HostPoints>,
    world: SceneParameters,
    rows: Vec<u32>,
    ranks: Vec<u32>,
}

enum SceneParameters {
    Resident {
        host: Arc<HostPoints>,
        gpu: Box<[CubeTensor; 3]>,
    },
    Cached(Arc<CachedSceneParameters>),
}

impl SceneParameters {
    fn cpu(&self) -> &PackedGaussians {
        match self {
            Self::Resident { host, .. } => host.points().parameters(),
            Self::Cached(world) => &world.cpu,
        }
    }

    fn gpu(&self) -> &[CubeTensor; 3] {
        match self {
            Self::Resident { gpu, .. } => gpu,
            Self::Cached(world) => &world.gpu,
        }
    }
}

struct Projection {
    camera: Camera,
    buffer: Option<Managed<Buffer>>,
    centers: Option<Managed<Buffer>>,
    ids: Vec<Identity>,
    _host: pensieve_gpu::Reservation,
}

impl BrushViewer {
    pub(super) fn encode_scene(
        &self,
        gpu: &Gpu,
        request: &ModelRequest,
        image: &NativeImage,
        camera: &mut Option<Camera>,
    ) -> Result<CommandBuffer, Failure> {
        let projection = self.scene_projection(gpu, request, None)?;
        *camera = Some(projection.camera);
        let mut command = draw_frame(
            gpu,
            image,
            None,
            projection.buffer,
            projection.centers,
            &request.guide_lines(projection.camera),
            request.projection() == ProjectionMode::Orthographic,
            Some(&self.center_pipelines),
        )?;
        self.attach_cache_cleanup(&mut command);
        Ok(command)
    }

    /// Use the same immutable scene and camera as the displayed frame.
    /// Query cropping affects coverage/readback only, never the camera fit.
    pub fn pick_scene(
        &self,
        gpu: &Gpu,
        request: &ModelRequest,
        query: PickQuery,
    ) -> Result<Picks, Failure> {
        let projection = self.scene_projection(gpu, request, Some(query.camera()))?;
        let Some(buffer) = projection.buffer else {
            return Ok(query.region().empty());
        };
        composite(
            gpu,
            query.region(),
            BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer(BufferBinding {
                    buffer: buffer.resource(),
                    offset: 0,
                    size: BufferSize::new(buffer.resource().size()),
                }),
            },
            &projection.ids,
        )
    }

    fn prepare_scene<'a>(
        &self,
        gpu: &Gpu,
        request: &'a ModelRequest,
        expected: Option<Camera>,
    ) -> Result<Prepared<'a>, Failure> {
        let store = gpu.asset_store();
        let instances = request.instances().ok_or("expected scene request")?;
        let mut total = 0usize;
        let mut batches = Vec::with_capacity(instances.len());
        for instance in instances {
            let host = store.get(instance.asset).ok_or("missing scene asset")?;
            let points = host.points();
            let evaluated = instance.evaluated.as_deref();
            if evaluated.is_some_and(|s| !s.matches_source(points)) {
                return Err("stale instance publication".into());
            }
            let local = instance.state.local;
            let key = SceneParameterKey {
                asset: instance.asset,
                source_version: [points.version().topology, points.version().data],
                evaluation: evaluated.map(|scene| {
                    (
                        scene.parameter_identity(),
                        scene.generation(),
                        scene.revision_identity(),
                    )
                }),
                local: local.matrix().to_cols_array().map(f32::to_bits),
            };
            let world =
                self.scene_parameters(gpu, key, instance.evaluated.clone(), points, local)?;
            total = total
                .checked_add(world.cpu().len())
                .ok_or("scene size overflow")?;
            batches.push(Batch {
                instance,
                host,
                world,
                rows: vec![],
                ranks: vec![],
            });
        }
        // World transforms, sort records, identities, local rows, scatter
        // ranks and packed GPU identity words (including allocation slack).
        let host = store.cpu_ledger().reserve_kind(
            pensieve_gpu::AllocationKind::Editing,
            (total as u64)
                .checked_mul(192)
                .ok_or("scene size overflow")?,
        )?;
        let mut min = DVec3::splat(f64::INFINITY);
        let mut max = -min;
        for batch in &mut batches {
            for (row, t) in batch
                .world
                .cpu()
                .transforms()
                .as_chunks::<10>()
                .0
                .iter()
                .enumerate()
            {
                if !batch
                    .host
                    .points()
                    .masks()
                    .get(Mask::Visibility, row)
                    .map_err(|_| "invalid mask")?
                    || batch
                        .instance
                        .evaluated
                        .as_ref()
                        .is_some_and(|s| !s.is_visible(row))
                    || request
                        .isolated_ids(batch.instance.node)
                        .is_some_and(|ids| {
                            batch
                                .host
                                .points()
                                .point_at(batch.host.points().version(), row)
                                .is_ok_and(|point| !ids.contains(&point.id))
                        })
                {
                    continue;
                }
                let p = glam::Vec3::from_slice(t).as_dvec3();
                let radius = 2. * f64::from(t[7].max(t[8]).max(t[9])).exp();
                if !p.is_finite() || !radius.is_finite() || radius > 1e18 {
                    return Err("invalid scene bounds".into());
                }
                min = min.min(p - radius);
                max = max.max(p + radius);
                batch.rows.push(u32::try_from(row)?);
            }
        }
        if !min.is_finite() {
            min = DVec3::ZERO;
            max = min;
        }
        let camera = request.camera(min, max)?;
        if expected.is_some_and(|other| other != camera) {
            return Err("query camera differs from scene".into());
        }
        let depth = axial_depth(camera);
        let mut order = Vec::with_capacity(total);
        for (source, batch) in batches.iter_mut().enumerate() {
            let points = batch.host.points();
            let transforms = batch.world.cpu().transforms().as_chunks::<10>().0;
            batch.rows.retain(|&row| {
                camera
                    .clip
                    .ndc_depth(depth(&transforms[row as usize]))
                    .is_some()
            });
            let [r, g, b] = batch.instance.state.tint;
            batch.ranks = vec![
                u32::from_le_bytes([r, g, b, batch.instance.state.opacity]);
                batch.rows.len() + 1
            ];
            for (i, &row) in batch.rows.iter().enumerate() {
                let id = Identity {
                    asset: batch.instance.asset,
                    instance: batch.instance.node,
                    stable_id: points
                        .point_at(points.version(), row as usize)
                        .map_err(|_| "invalid scene row")?
                        .id,
                    depth: depth(&transforms[row as usize]) as f32,
                };
                order.push((id, source, i));
            }
        }
        // Clip in f64, then use the f32 reported by the hit table. Source
        // and row are addresses only, never tie breakers.
        // Resolve original tie keys lazily. Merged rows retain their live
        // pick identity and their old order relative to unmerged siblings.
        let key = |(id, source, i): &(Identity, usize, usize)| {
            let mut key = *id;
            let batch = &batches[*source];
            if let Some(map) = batch.host.merge_map() {
                (key.instance, key.stable_id) =
                    map.depth_key(id.instance, batch.rows[*i] as usize, id.stable_id);
            }
            key
        };
        order.sort_unstable_by(|a, b| {
            a.0.depth
                .total_cmp(&b.0.depth)
                .then_with(|| key(a).depth_order(&key(b)))
                .then_with(|| a.0.depth_order(&b.0))
        });
        let ortho = (request.projection() == ProjectionMode::Orthographic).then(|| {
            request.navigation().orthographic_projection(
                camera,
                Some((min.to_array(), max.to_array())),
                request.uses_authored_camera(),
            )
        });
        Ok(Prepared {
            camera,
            ortho,
            batches,
            order,
            host,
        })
    }

    fn scene_parameters(
        &self,
        gpu: &Gpu,
        key: SceneParameterKey,
        evaluated: Option<Arc<pensieve_scene::EvaluatedScene>>,
        points: &pensieve_scene::AssetPoints,
        local: pensieve_scene::LocalTransform,
    ) -> Result<SceneParameters, Failure> {
        let parameter_override = evaluated
            .as_deref()
            .is_some_and(pensieve_scene::EvaluatedScene::has_parameter_override);
        if local == Default::default() && !parameter_override {
            return Ok(SceneParameters::Resident {
                host: gpu
                    .asset_store()
                    .get(key.asset)
                    .ok_or("missing scene asset")?,
                gpu: Box::new(self.resident_parameters(gpu, key.asset)?),
            });
        }
        let mut cache = self.preview_cache.lock().unwrap();
        if let Some(world) = cache.scene_parameters.get(&key).cloned() {
            if world
                .evaluation
                .as_ref()
                .is_none_or(|anchor| anchor.strong_count() != 0)
            {
                return Ok(SceneParameters::Cached(world));
            }
            cache.scene_parameters.remove(&key);
        }
        drop(cache);
        let source = evaluated.as_deref().map_or_else(
            || points.parameters(),
            pensieve_scene::EvaluatedScene::parameters,
        );
        let mut world = source.clone();
        if local != Default::default() {
            local.transform_preview(&mut world)?;
        }
        let bytes = (world.transforms().len() + world.sh().len() + world.opacity_logits().len())
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or("scene parameter size overflow")? as u64;
        let gpu_pending = gpu
            .ledger()
            .reserve_kind(pensieve_gpu::AllocationKind::Editing, bytes)?;
        let cpu_pending = gpu
            .asset_store()
            .cpu_ledger()
            .reserve_kind(pensieve_gpu::AllocationKind::Editing, bytes)?;
        let float = serde_json::from_str(r#""F32""#)?;
        let parameters = [
            create_tensor_from_slice(world.transforms(), &self.device, float),
            create_tensor_from_slice(world.sh(), &self.device, float),
            create_tensor_from_slice(world.opacity_logits(), &self.device, float),
        ];
        PREVIEW_UPLOADS.fetch_add(1, Ordering::Relaxed);
        let world = Arc::new(CachedSceneParameters {
            cpu: Arc::new(world),
            gpu: parameters,
            evaluation: evaluated.as_ref().map(Arc::downgrade),
            _gpu_allocation: gpu_pending.commit(),
            _cpu_allocation: cpu_pending.commit(),
        });
        let mut cache = self.preview_cache.lock().unwrap();
        cache.scene_parameters.retain(|candidate, _| {
            candidate.asset != key.asset
                || (candidate.source_version == key.source_version
                    && candidate.evaluation == key.evaluation)
        });
        cache.scene_parameters.insert(key, world.clone());
        Ok(SceneParameters::Cached(world))
    }

    fn scene_projection(
        &self,
        gpu: &Gpu,
        request: &ModelRequest,
        expected: Option<Camera>,
    ) -> Result<Projection, Failure> {
        let Prepared {
            camera,
            ortho,
            mut batches,
            order,
            host,
        } = self.prepare_scene(gpu, request, expected)?;
        if order.is_empty() {
            return Ok(Projection {
                camera,
                buffer: None,
                centers: None,
                ids: vec![],
                _host: host,
            });
        }
        if let Some(ortho) = ortho {
            let centers = request
                .draw_centers()
                .then(|| {
                    upload_centers(
                        gpu,
                        request,
                        &batches,
                        &order,
                        camera,
                        Some(ortho),
                        request.center_opacity(),
                    )
                })
                .transpose()?;
            let mut packed = Vec::with_capacity(order.len() * 9);
            let mut ids = Vec::with_capacity(order.len());
            for (id, source, i) in &order {
                packed.extend(batches[*source].pack(*i, camera, ortho));
                ids.push(*id);
            }
            let buffer = upload_projection(gpu, &packed)?;
            return Ok(Projection {
                camera,
                buffer: Some(buffer),
                centers,
                ids,
                _host: host,
            });
        }
        let device = gpu.handles().device();
        let bytes = u64::from(u32::try_from(order.len())?) * 36;
        if bytes > device.limits().max_storage_buffer_binding_size
            || order.len() > (u32::MAX / 9) as usize
        {
            return Err("scene projection exceeds device limits".into());
        }
        let centers = request
            .draw_centers()
            .then(|| {
                upload_centers(
                    gpu,
                    request,
                    &batches,
                    &order,
                    camera,
                    None,
                    request.center_opacity(),
                )
            })
            .transpose()?;
        let mut ids = Vec::with_capacity(order.len());
        for (rank, (id, source, i)) in order.into_iter().enumerate() {
            batches[source].ranks[i + 1] = rank as u32;
            ids.push(id);
        }
        let buffer = gpu.create_buffer(&BufferDescriptor {
            label: Some("ordered scene projection"),
            size: bytes,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        })?;
        let pipeline = self.scatter_pipeline.get_or_init(|| {
            let shader = device.create_shader_module(ShaderModuleDescriptor {
                label: Some("scatter projections"),
                source: ShaderSource::Wgsl(include_str!("scatter.wgsl").into()),
            });
            device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some("scatter projections"),
                layout: None,
                module: &shader,
                entry_point: None,
                compilation_options: Default::default(),
                cache: None,
            })
        });
        for batch in batches.iter().filter(|b| !b.rows.is_empty()) {
            let command = gpu.encode_asset(batch.instance.asset, |model: &Model| {
                self.scatter(gpu, model, batch, camera, pipeline, buffer.resource())
            })?;
            gpu.handles().queue().submit([command]);
        }
        Ok(Projection {
            camera,
            buffer: Some(buffer),
            centers,
            ids,
            _host: host,
        })
    }

    /// Rectangle and brush membership is defined by centers. Preserve display
    /// order within each occupied pixel, including peers that occlude the target.
    pub fn pick_scene_centers(
        &self,
        gpu: &Gpu,
        request: &ModelRequest,
        camera: Camera,
        active: PickInstance<'_>,
        mode: PickingMode,
        contains: impl Fn([f64; 2]) -> bool,
    ) -> Result<Vec<PointRef>, Failure> {
        let prepared = self.prepare_scene(gpu, request, Some(camera))?;
        let ortho = prepared.ortho.ok_or("parallel projection required")?;
        if !prepared.batches.iter().any(|b| {
            b.instance.node == active.node
                && std::ptr::eq(b.host.points(), active.points)
                && active.version == active.points.version()
        }) {
            return Err("scene selection target changed".into());
        }
        // Additional center bins, stable sort scratch, point references and mask.
        let _scratch = gpu.asset_store().cpu_ledger().reserve_kind(
            pensieve_gpu::AllocationKind::Editing,
            (prepared.order.len() as u64)
                .checked_mul(192)
                .ok_or("area selection size overflow")?,
        )?;
        let mut hits = Vec::new();
        let mut rows = Vec::new();
        for &(id, source, index) in &prepared.order {
            let batch = &prepared.batches[source];
            let row = batch.rows[index] as usize;
            let world =
                glam::Vec3::from_slice(&batch.world.cpu().transforms()[row * 10..]).as_dvec3();
            let Ok(center) = ortho.project_point(world) else {
                continue;
            };
            let selected = contains(center.to_array());
            let point = PointRef {
                version: active.version,
                id: id.stable_id,
            };
            if mode == PickingMode::Through {
                if selected && id.instance == active.node {
                    hits.push(point);
                }
            } else {
                rows.push((
                    center.floor().as_uvec2().to_array(),
                    source,
                    index,
                    point,
                    selected,
                ));
            }
        }
        rows.sort_by_key(|row| row.0);
        let [w, h] = request.size();
        let limit = (u64::from(w) * u64::from(h) / 16).min(4096) as usize;
        if limit == 0 && !rows.is_empty() {
            return Err("area readback exceeds frame budget".into());
        }
        let mut stacks = rows
            .chunk_by(|a, b| a.0 == b.0)
            .filter(|stack| {
                stack
                    .iter()
                    .any(|r| r.4 && prepared.batches[r.1].instance.node == active.node)
            })
            .peekable();
        while stacks.peek().is_some() {
            let mut packed = Vec::new();
            let mut cells = Vec::new();
            let mut points = Vec::new();
            let mut mask = Vec::new();
            for stack in stacks.by_ref().take(limit) {
                let [x, y] = stack[0].0;
                let first = u32::try_from(points.len())?;
                for &(_, source, index, point, selected) in stack {
                    let batch = &prepared.batches[source];
                    let i = points.len();
                    if i.is_multiple_of(128) {
                        mask.push([0u32; 4]);
                    }
                    if selected {
                        mask[i / 128][i / 32 % 4] |= 1 << (i % 32);
                    }
                    packed.extend(batch.pack(index, camera, ortho));
                    points.push((batch.instance.node, point));
                }
                cells.push([x, y, first, u32::try_from(points.len())?]);
            }
            let buffer = upload_projection(gpu, &packed)?;
            let winners = pensieve_gpu::picking::brush_winners(
                gpu,
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer(BufferBinding {
                        buffer: buffer.resource(),
                        offset: 0,
                        size: BufferSize::new(buffer.resource().size()),
                    }),
                },
                &cells,
                mode == PickingMode::Dominant,
                VISIBLE_CONTRIBUTION_THRESHOLD,
                &mask,
            )?;
            if winners.len() != cells.len() {
                return Err("incomplete scene readback".into());
            }
            for (winner, [_, _, start, end]) in winners.into_iter().zip(cells) {
                if winner == end {
                    continue;
                }
                if !(start..end).contains(&winner) {
                    return Err("invalid scene winner".into());
                }
                let (node, point) = points[winner as usize];
                if node == active.node {
                    hits.push(point);
                }
            }
        }
        Ok(hits)
    }

    fn scatter(
        &self,
        gpu: &Gpu,
        model: &Model,
        batch: &Batch<'_>,
        camera: Camera,
        pipeline: &ComputePipeline,
        target: &Buffer,
    ) -> Result<CommandBuffer, Failure> {
        let device = gpu.handles().device();
        let count = batch.rows.len() as u32;
        let limit = device.limits().max_compute_workgroups_per_dimension;
        let groups = count.div_ceil(64);
        let y = groups.div_ceil(limit);
        let overrides = batch.world.gpu();
        let charge = gpu
            .ledger()
            .reserve_kind(pensieve_gpu::AllocationKind::Editing, 40 * u64::from(count))?;
        let float = serde_json::from_str(r#""F32""#)?;
        let uint = serde_json::from_str(r#""U32""#)?;
        let mut params = model.params.clone();
        for (i, field) in overrides.iter().enumerate() {
            params[i] = field.clone();
        }
        // Never reuse an asset's mutable projection across instances.
        let scratch = Model {
            n: model.n,
            k: model.k,
            params,
            order: OnceLock::new(),
            inverse: model.inverse.clone(),
            projected: create_tensor([count as usize, 9], &self.device, float),
            _scratch: charge.commit(),
        };
        let ranks = gpu.create_buffer(&BufferDescriptor {
            label: Some("instance projection ranks"),
            size: batch.ranks.len() as u64 * 4,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })?;
        gpu.handles().queue().write_buffer(
            ranks.resource(),
            0,
            brush_cube::bytemuck::cast_slice(&batch.ranks),
        );
        let indices = create_tensor_from_slice(&batch.rows, &self.device, uint);
        scratch.project(
            &self.device,
            RenderCamera::try_from(camera)?.raw,
            camera.intrinsics.size(),
            indices,
            count,
            limit,
        )?;
        let lease = self
            .device
            .client()
            .get_resource::<WgpuServer<AutoCompiler>>(scratch.projected.handle.clone())?;
        let bind = device.create_bind_group(&BindGroupDescriptor {
            label: Some("instance projection"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                binding(lease.resource(), 0, 36 * u64::from(count))?,
                BindGroupEntry {
                    binding: 1,
                    resource: ranks.resource().as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: target.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(groups.div_ceil(y), y, 1);
        }
        let command = encoder.finish();
        command.on_submitted_work_done(move || drop((scratch, lease, ranks)));
        Ok(command)
    }
}

pub(super) fn upload_projection(gpu: &Gpu, packed: &[f32]) -> Result<Managed<Buffer>, Failure> {
    let size = std::mem::size_of_val(packed) as u64;
    if size
        > gpu
            .handles()
            .device()
            .limits()
            .max_storage_buffer_binding_size
    {
        return Err("orthographic projection exceeds device limits".into());
    }
    let buffer = gpu.create_buffer_kind(
        pensieve_gpu::AllocationKind::Sorting,
        &BufferDescriptor {
            label: Some("ordered orthographic projection"),
            size,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        },
    )?;
    gpu.handles().queue().write_buffer(
        buffer.resource(),
        0,
        brush_cube::bytemuck::cast_slice(packed),
    );
    Ok(buffer)
}

fn upload_centers(
    gpu: &Gpu,
    request: &ModelRequest,
    batches: &[Batch<'_>],
    order: &[(Identity, usize, usize)],
    camera: Camera,
    ortho: Option<OrthographicProjection>,
    opacity_scale: f32,
) -> Result<Managed<Buffer>, Failure> {
    let mut packed = Vec::with_capacity(order.len() * 4);
    for &(identity, source, index) in order {
        let batch = &batches[source];
        let row = batch.rows[index] as usize;
        let transform = batch.world.cpu().transforms().as_chunks::<10>().0[row];
        let world = glam::Vec3::from_slice(&transform).as_dvec3();
        let projected = ortho
            .map(|projection| projection.project_unbounded(world))
            .unwrap_or_else(|| Frustum(camera).project(world));
        let (position, opacity) = match projected {
            Ok(point) => {
                let alpha = f32::from(batch.instance.state.opacity) / 255. * opacity_scale;
                let alpha = if alpha <= 0. {
                    0.
                } else {
                    alpha.clamp(0.2, 1.)
                };
                (point.ndc.truncate().as_vec2().to_array(), alpha)
            }
            Err(_) => ([2.; 2], 0.),
        };
        let selected = request
            .selected_ids(identity.instance)
            .is_some_and(|ids| ids.contains(&identity.stable_id));
        let opacity = if request.center_overlay() || selected {
            opacity
        } else {
            0.
        };
        packed.extend_from_slice(&[
            position[0],
            position[1],
            opacity,
            if selected { 1. } else { 0. },
        ]);
    }
    upload_projection(gpu, &packed)
}
