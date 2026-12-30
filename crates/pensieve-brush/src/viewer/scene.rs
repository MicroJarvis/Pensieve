//! A single ordered nine-lane Brush projection shared by display and clicks.
//! The scene owner supplies visibility and immutable per-node publications.
use super::*;
use pensieve_gpu::{
    HostPoints, Managed,
    picking::{Identity, Picks, composite},
};
use pensieve_scene::camera::Camera;
use pensieve_viewport::{
    OrthographicProjection, ProjectionMode, SceneInstance, picking::PickQuery,
};
use std::sync::Arc;

struct Batch<'a> {
    instance: &'a SceneInstance,
    host: Arc<HostPoints>,
    world: PackedGaussians,
    rows: Vec<u32>,
    ranks: Vec<u32>,
}

struct Projection {
    camera: Camera,
    buffer: Option<Managed<Buffer>>,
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
        draw_frame(
            gpu,
            image,
            None,
            projection.buffer,
            &request.guide_lines(projection.camera),
            request.projection() == ProjectionMode::Orthographic,
        )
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

    fn scene_projection(
        &self,
        gpu: &Gpu,
        request: &ModelRequest,
        expected: Option<Camera>,
    ) -> Result<Projection, Failure> {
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
            // Copy-on-write: an affine changes only the transform plane.
            let world = evaluated
                .map_or_else(|| points.parameters(), |s| s.parameters())
                .clone();
            total = total
                .checked_add(world.len())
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
        let host = store.cpu_ledger().reserve(
            (total as u64)
                .checked_mul(192)
                .ok_or("scene size overflow")?,
        )?;
        let mut min = DVec3::splat(f64::INFINITY);
        let mut max = -min;
        for batch in &mut batches {
            let local = batch.instance.state.local;
            if local != Default::default() {
                local.transform_preview(&mut batch.world)?;
            }
            for (row, t) in batch
                .world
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
            let transforms = batch.world.transforms().as_chunks::<10>().0;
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
        if order.is_empty() {
            return Ok(Projection {
                camera,
                buffer: None,
                ids: vec![],
                _host: host,
            });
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
        if request.projection() == ProjectionMode::Orthographic {
            let center = (min + max) * 0.5;
            let distance = if request.uses_authored_camera() {
                camera.pose.center().distance(center)
            } else {
                request.navigation().focus_distance(Some((min, max)))
            };
            let focal = f64::from(request.size()[0].min(request.size()[1]).max(1));
            let height = f64::from(request.size()[1].max(1));
            let fov_y = 2.0 * (height / (2.0 * focal)).atan();
            let ortho = OrthographicProjection::from_camera_with_fov(camera, distance, fov_y);
            let mut packed = Vec::with_capacity(order.len() * 9);
            let mut ids = Vec::with_capacity(order.len());
            for (id, source, i) in &order {
                let row = batches[*source].rows[*i];
                packed.extend(super::project_orthographic(
                    &batches[*source].world,
                    &[row],
                    camera,
                    ortho,
                ));
                ids.push(*id);
            }
            let buffer = gpu.create_buffer(&BufferDescriptor {
                label: Some("ordered orthographic scene projection"),
                size: packed.len() as u64 * 4,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })?;
            gpu.handles().queue().write_buffer(
                buffer.resource(),
                0,
                brush_cube::bytemuck::cast_slice(&packed),
            );
            return Ok(Projection {
                camera,
                buffer: Some(buffer),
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
            ids,
            _host: host,
        })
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
        fn fields(p: &PackedGaussians) -> [&[f32]; 3] {
            [p.transforms(), p.sh(), p.opacity_logits()]
        }
        let source = fields(batch.host.points().parameters());
        let overrides = fields(&batch.world);
        let bytes = overrides
            .iter()
            .zip(source)
            .filter(|(field, ptr)| !std::ptr::eq(**field, *ptr))
            .map(|(field, _)| std::mem::size_of_val(*field) as u64)
            .sum::<u64>();
        let charge = gpu.ledger().reserve(bytes + 40 * u64::from(count))?;
        let float = serde_json::from_str(r#""F32""#)?;
        let uint = serde_json::from_str(r#""U32""#)?;
        let mut params = model.params.clone();
        for (i, field) in overrides.into_iter().enumerate() {
            if !std::ptr::eq(field, source[i]) {
                params[i] = create_tensor_from_slice(field, &self.device, float);
            }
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
