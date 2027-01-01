mod stroke;
use super::*;
use pensieve_gpu::picking::{Identity, Picks, composite};
use pensieve_scene::{EvaluatedScene, Mask, PointRef, camera::Camera};
use pensieve_viewport::OrthographicProjection;
use pensieve_viewport::click::{PixelPolygon, PixelRect};
use pensieve_viewport::picking::{
    LassoPoint, PickInstance, PickQuery, PickingMode, VISIBLE_CONTRIBUTION_THRESHOLD,
};
use std::collections::{BTreeMap, BTreeSet};

impl BrushViewer {
    /// Match the single-model fit in Model::finish, including hidden rows.
    /// Evaluated overrides get their own transient model at display time.
    pub fn local_pick_projection(
        &self,
        request: &ModelRequest,
        camera: Camera,
        instance: PickInstance<'_>,
    ) -> OrthographicProjection {
        let parameters = request
            .evaluated()
            .map_or_else(|| instance.points.parameters(), |scene| scene.parameters());
        let mut min = DVec3::splat(f64::INFINITY);
        let mut max = -min;
        for t in parameters.transforms().as_chunks::<10>().0 {
            let center = glam::Vec3::from_slice(t).as_dvec3();
            let radius = 2. * f64::from(t[7].max(t[8]).max(t[9])).exp();
            min = min.min(center - radius);
            max = max.max(center + radius);
        }
        request.navigation().orthographic_projection(
            camera,
            Some((min.to_array(), max.to_array())),
            request.uses_authored_camera(),
        )
    }

    /// Independent scratch for a locked edit snapshot. Never use the
    /// resident display model: training may have changed its row order.
    pub fn pick(
        &self,
        gpu: &Gpu,
        query: PickQuery,
        instances: &[PickInstance<'_>],
    ) -> Result<Picks, Failure> {
        let inputs: Vec<_> = instances.iter().map(|&input| (input, None)).collect();
        self.pick_evaluated(gpu, query, &inputs)
    }

    /// Pair each instance with the exact publication used to draw it.
    pub fn pick_evaluated(
        &self,
        gpu: &Gpu,
        query: PickQuery,
        instances: &[(PickInstance<'_>, Option<&EvaluatedScene>)],
    ) -> Result<Picks, Failure> {
        let camera = query.camera();
        let depth = axial_depth(camera);
        let mut nodes = BTreeSet::new();
        let mut assets = BTreeMap::new();
        let mut total = 0usize;
        for (instance, scene) in instances {
            if scene.is_some_and(|s| !s.matches_source(instance.points)) {
                return Err("stale evaluated picking source".into());
            }
            if instance.points.version() != instance.version || !nodes.insert(instance.node) {
                return Err("stale picking snapshot or duplicate instance".into());
            }
            // Instances of a shared asset must refer to one owner, even if
            // independent sessions happen to have equal numeric generations.
            if let Some(previous) = assets.insert(instance.version.asset, instance.points)
                && !std::ptr::eq(previous, instance.points)
            {
                return Err("inconsistent picking asset snapshots".into());
            }
            total = total
                .checked_add(instance.points.parameters().len())
                .ok_or("too many points")?;
        }
        // Reserve sort keys, compact parameters, ID/word tables, SH scratch and indices.
        let store = gpu.asset_store();
        let _host = store.cpu_ledger().reserve_kind(
            pensieve_gpu::AllocationKind::Editing,
            (total as u64)
                .checked_mul(160)
                .ok_or("pick size overflow")?,
        )?;
        let mut order = Vec::with_capacity(total);
        for (source, (instance, scene)) in instances.iter().enumerate() {
            let points = instance.points;
            let rows = scene
                .map_or_else(|| points.parameters(), |s| s.parameters())
                .transforms()
                .as_chunks::<10>()
                .0;
            for (row, transform) in rows.iter().enumerate() {
                // Hidden rows never enter the depth sort or either GPU pass.
                if !points
                    .masks()
                    .get(Mask::Visibility, row)
                    .map_err(|_| "invalid mask")?
                    || scene.is_some_and(|s| !s.is_visible(row))
                {
                    continue;
                }
                let z = depth(transform);
                if camera.clip.ndc_depth(z).is_some() {
                    let point = instance
                        .points
                        .point_at(instance.version, row)
                        .map_err(|_| "invalid pick row")?;
                    // Sort at the same precision as Identity.depth so that
                    // compositing and contribution ties use the same order.
                    order.push((
                        Identity {
                            depth: z as f32,
                            instance: instance.node,
                            stable_id: point.id,
                            asset: instance.version.asset,
                        },
                        row,
                        source,
                    ));
                }
            }
        }
        let n = order.len();
        if n == 0 {
            return Ok(query.region().empty());
        }
        order.sort_unstable_by(|(a, ..), (b, ..)| a.depth_order(b));
        let mut transforms = Vec::with_capacity(10 * n);
        let mut logits = Vec::with_capacity(n);
        let mut ids = Vec::with_capacity(n);
        for (identity, row, source) in order {
            let (instance, scene) = instances[source];
            let model = scene.map_or_else(|| instance.points.parameters(), |s| s.parameters());
            transforms.extend_from_slice(&model.transforms()[10 * row..10 * row + 10]);
            logits.push(model.opacity_logits()[row]);
            ids.push(identity);
        }

        self.project_picks(
            gpu,
            camera,
            &transforms,
            &logits,
            query.orthographic(),
            |projection| composite(gpu, query.region(), projection, &ids),
        )
    }

    /// Single-instance rectangle query. The caller holds the same edit
    /// lease through projection, readback and publication of the PointRefs.
    pub fn pick_rectangle(
        &self,
        gpu: &Gpu,
        camera: Camera,
        rect: PixelRect,
        instance: PickInstance<'_>,
        mode: PickingMode,
    ) -> Result<Vec<PointRef>, Failure> {
        self.pick_rectangle_evaluated(gpu, camera, rect, instance, None, mode)
    }

    pub fn pick_rectangle_with_projection(
        &self,
        gpu: &Gpu,
        camera: Camera,
        rect: PixelRect,
        instance: PickInstance<'_>,
        mode: PickingMode,
        orthographic: Option<OrthographicProjection>,
    ) -> Result<Vec<PointRef>, Failure> {
        self.pick_rectangle_evaluated_with_projection(
            gpu,
            camera,
            rect,
            instance,
            None,
            mode,
            orthographic,
        )
    }

    pub fn pick_rectangle_evaluated(
        &self,
        gpu: &Gpu,
        camera: Camera,
        rect: PixelRect,
        instance: PickInstance<'_>,
        scene: Option<&EvaluatedScene>,
        mode: PickingMode,
    ) -> Result<Vec<PointRef>, Failure> {
        self.pick_rectangle_evaluated_with_projection(
            gpu, camera, rect, instance, scene, mode, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pick_rectangle_evaluated_with_projection(
        &self,
        gpu: &Gpu,
        camera: Camera,
        rect: PixelRect,
        instance: PickInstance<'_>,
        scene: Option<&EvaluatedScene>,
        mode: PickingMode,
        orthographic: Option<OrthographicProjection>,
    ) -> Result<Vec<PointRef>, Failure> {
        let model = scene.map_or_else(|| instance.points.parameters(), |s| s.parameters());
        let store = gpu.asset_store();
        let _host = store.cpu_ledger().reserve_kind(
            pensieve_gpu::AllocationKind::Editing,
            (model.len() as u64)
                .checked_mul(160)
                .ok_or("rectangle size overflow")?,
        )?;
        let mut points = instance.rectangle_points_evaluated_with_projection(
            camera,
            rect,
            scene,
            orthographic,
        )?;
        let point_ref = |id| PointRef {
            version: instance.version,
            id,
        };
        if mode == PickingMode::Through || points.is_empty() {
            return Ok(points.into_iter().map(|p| point_ref(p.id)).collect());
        }
        points.sort_unstable_by(|a, b| {
            a.pixel
                .cmp(&b.pixel)
                .then_with(|| a.depth.total_cmp(&b.depth))
                .then_with(|| a.id.cmp(&b.id))
        });
        let n = points.len();
        let mut cells = Vec::new();
        let mut transforms = Vec::with_capacity(10 * n);
        let mut logits = Vec::with_capacity(n);
        for stack in points.chunk_by(|a, b| a.pixel == b.pixel) {
            let [x, y] = stack[0].pixel;
            let start = u32::try_from(logits.len())?;
            for p in stack {
                let offset = p.row * 10;
                transforms.extend_from_slice(&model.transforms()[offset..offset + 10]);
                logits.push(model.opacity_logits()[p.row]);
            }
            cells.push([x, y, start, u32::try_from(logits.len())?]);
        }
        let words = self.project_picks(
            gpu,
            camera,
            &transforms,
            &logits,
            orthographic,
            |projection| {
                pensieve_gpu::picking::rectangle_winners(
                    gpu,
                    projection,
                    &cells,
                    mode == PickingMode::Dominant,
                    VISIBLE_CONTRIBUTION_THRESHOLD,
                )
            },
        )?;
        Ok(points
            .into_iter()
            .enumerate()
            .filter(|(i, _)| words[i / 32] & (1 << (i % 32)) != 0)
            .map(|(_, p)| point_ref(p.id))
            .collect())
    }

    /// Single-instance polygon query. Polygon membership is evaluated by the
    /// GPU against projected centers, while visibility and depth use the same
    /// sparse center-stack partition as rectangle selection.
    pub fn pick_lasso(
        &self,
        gpu: &Gpu,
        camera: Camera,
        polygon: &PixelPolygon,
        instance: PickInstance<'_>,
        mode: PickingMode,
    ) -> Result<Vec<PointRef>, Failure> {
        if !polygon.is_valid() {
            return Err("invalid lasso polygon".into());
        }
        let model = instance.points.parameters();
        let points = instance.lasso_points(camera)?;
        self.pick_lasso_projected(gpu, camera, polygon, instance, model, points, mode, None)
    }

    pub fn pick_lasso_with_projection(
        &self,
        gpu: &Gpu,
        camera: Camera,
        polygon: &PixelPolygon,
        instance: PickInstance<'_>,
        mode: PickingMode,
        orthographic: Option<OrthographicProjection>,
    ) -> Result<Vec<PointRef>, Failure> {
        if !polygon.is_valid() {
            return Err("invalid lasso polygon".into());
        }
        let model = instance.points.parameters();
        let points = instance.lasso_points_with_projection(camera, orthographic)?;
        self.pick_lasso_projected(
            gpu,
            camera,
            polygon,
            instance,
            model,
            points,
            mode,
            orthographic,
        )
    }

    /// Evaluated counterpart used when crop or modifier visibility is part of
    /// the published frame. The source snapshot and evaluated publication are
    /// checked before any CPU or GPU allocation.
    pub fn pick_lasso_evaluated(
        &self,
        gpu: &Gpu,
        camera: Camera,
        polygon: &PixelPolygon,
        instance: PickInstance<'_>,
        scene: &EvaluatedScene,
        mode: PickingMode,
    ) -> Result<Vec<PointRef>, Failure> {
        if !polygon.is_valid() || !scene.matches_source(instance.points) {
            return Err("stale evaluated lasso source".into());
        }
        let model = scene.parameters();
        let points = instance.lasso_points_evaluated(camera, scene)?;
        self.pick_lasso_projected(gpu, camera, polygon, instance, model, points, mode, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn pick_lasso_projected(
        &self,
        gpu: &Gpu,
        camera: Camera,
        polygon: &PixelPolygon,
        instance: PickInstance<'_>,
        model: &pensieve_engine::PackedGaussians,
        mut points: Vec<LassoPoint>,
        mode: PickingMode,
        orthographic: Option<OrthographicProjection>,
    ) -> Result<Vec<PointRef>, Failure> {
        let point_ref = |id| PointRef {
            version: instance.version,
            id,
        };
        if points.is_empty() {
            return Ok(Vec::new());
        }
        let store = gpu.asset_store();
        let _host = store.cpu_ledger().reserve_kind(
            pensieve_gpu::AllocationKind::Editing,
            (model.len() as u64)
                .checked_mul(160)
                .ok_or("lasso size overflow")?,
        )?;
        points.sort_unstable_by(|a, b| {
            let ap = [a.pixel[0].floor(), a.pixel[1].floor()];
            let bp = [b.pixel[0].floor(), b.pixel[1].floor()];
            ap[0]
                .total_cmp(&bp[0])
                .then_with(|| ap[1].total_cmp(&bp[1]))
                .then_with(|| a.depth.total_cmp(&b.depth))
                .then_with(|| a.id.cmp(&b.id))
        });
        let n = points.len();
        let mut cells = Vec::new();
        let mut transforms = Vec::with_capacity(10 * n);
        let mut logits = Vec::with_capacity(n);
        for stack in points.chunk_by(|a, b| {
            a.pixel[0].floor() == b.pixel[0].floor() && a.pixel[1].floor() == b.pixel[1].floor()
        }) {
            let x = stack[0].pixel[0].floor();
            let y = stack[0].pixel[1].floor();
            let start = u32::try_from(logits.len())?;
            for p in stack {
                let offset = p.row * 10;
                transforms.extend_from_slice(&model.transforms()[offset..offset + 10]);
                logits.push(model.opacity_logits()[p.row]);
            }
            cells.push([
                u32::try_from(x as i64)?,
                u32::try_from(y as i64)?,
                start,
                u32::try_from(logits.len())?,
            ]);
        }
        let vertices = polygon.vertices.as_slice();
        let words = self.project_picks(
            gpu,
            camera,
            &transforms,
            &logits,
            orthographic,
            |projection| {
                pensieve_gpu::picking::lasso_winners(
                    gpu,
                    projection,
                    &cells,
                    vertices,
                    mode == PickingMode::Dominant,
                    mode == PickingMode::Through,
                    VISIBLE_CONTRIBUTION_THRESHOLD,
                )
            },
        )?;
        Ok(points
            .into_iter()
            .enumerate()
            .filter(|(i, _)| words[i / 32] & (1 << (i % 32)) != 0)
            .map(|(_, p)| point_ref(p.id))
            .collect())
    }

    fn project_picks<T>(
        &self,
        gpu: &Gpu,
        camera: Camera,
        transforms: &[f32],
        logits: &[f32],
        orthographic: Option<OrthographicProjection>,
        consume: impl FnOnce(BindGroupEntry<'_>) -> Result<T, Failure>,
    ) -> Result<T, Failure> {
        let n = logits.len();
        let limits = gpu.handles().device().limits();
        if n as u64 * 40 > limits.max_storage_buffer_binding_size || n > (u32::MAX / 10) as usize {
            return Err("pick projection exceeds device limits".into());
        }
        let size = camera.intrinsics.size();
        if let Some(orthographic) = orthographic {
            let model = pensieve_engine::PackedGaussians::from_parts(
                n,
                1,
                transforms.to_vec(),
                vec![0.; 3 * n],
                logits.to_vec(),
            )
            .map_err(|error| format!("orthographic picking parameters: {error:?}"))?;
            let rows: Vec<u32> = (0..n as u32).collect();
            let packed =
                super::project_orthographic(&model, &rows, camera, orthographic, [255; 3], 255);
            let buffer = super::scene::upload_projection(gpu, &packed)?;
            return consume(BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer(BufferBinding {
                    buffer: buffer.resource(),
                    offset: 0,
                    size: BufferSize::new(buffer.resource().size()),
                }),
            });
        }
        let render = RenderCamera::try_from(camera)?;
        // Degree-zero dummy coefficients: the shared projection kernel also
        // computes color, but the picking shader never reads lanes 6..9.
        let device = &self.device;
        let float = serde_json::from_str(r#""F32""#)?;
        let uint = serde_json::from_str(r#""U32""#)?;
        let charge = gpu.ledger().reserve_kind(
            pensieve_gpu::AllocationKind::Editing,
            4 * (n as u64 * (10 + 3 + 1 + 9 + 1) + 1),
        )?;
        let model = Model {
            n,
            k: 1,
            order: OnceLock::new(),
            params: [
                create_tensor_from_slice(transforms, device, float),
                create_tensor_from_slice(&vec![0f32; 3 * n], device, float),
                create_tensor_from_slice(logits, device, float),
            ],
            inverse: create_tensor([1], device, uint),
            projected: create_tensor([n, 9], device, float),
            _scratch: charge.commit(),
        };
        let indices = create_tensor_from_slice(&(0..n as u32).collect::<Vec<_>>(), device, uint);
        model.project(
            device,
            render.raw,
            size,
            indices,
            n as u32,
            limits.max_compute_workgroups_per_dimension,
        )?;
        let lease = device
            .client()
            .get_resource::<WgpuServer<AutoCompiler>>(model.projected.handle.clone())?;
        consume(binding(lease.resource(), 0, 36 * n as u64)?)
    }
}
