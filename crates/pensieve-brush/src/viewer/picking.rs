use super::*;
use pensieve_gpu::picking::{Identity, Picks, composite};
use pensieve_scene::{EvaluatedScene, Mask};
use pensieve_viewport::picking::{PickInstance, PickQuery};
use std::collections::{BTreeMap, BTreeSet};

impl BrushViewer {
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
        let size = camera.intrinsics.size();
        let render = RenderCamera::try_from(camera)?;
        let depth = axial_depth(camera);
        let limits = gpu.handles().device().limits();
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
        let _host = store.cpu_ledger().reserve(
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
                    order.push((z as f32, instance.node, point.id, row, source));
                }
            }
        }
        let n = order.len();
        if n == 0 {
            return Ok(query.region().empty());
        }
        if n as u64 * 40 > limits.max_storage_buffer_binding_size || n > (u32::MAX / 10) as usize {
            return Err("pick projection exceeds device limits".into());
        }
        order.sort_unstable_by(|&(az, an, ap, _, _), &(bz, bn, bp, _, _)| {
            az.total_cmp(&bz)
                .then_with(|| an.cmp(&bn))
                .then_with(|| ap.cmp(&bp))
        });
        let mut transforms = Vec::with_capacity(10 * n);
        let mut logits = Vec::with_capacity(n);
        let mut ids = Vec::with_capacity(n);
        for (depth, node, stable_id, row, source) in order {
            let (instance, scene) = instances[source];
            let model = scene.map_or_else(|| instance.points.parameters(), |s| s.parameters());
            transforms.extend_from_slice(&model.transforms()[10 * row..10 * row + 10]);
            logits.push(model.opacity_logits()[row]);
            ids.push(Identity {
                asset: instance.version.asset,
                instance: node,
                stable_id,
                depth,
            });
        }

        // Degree-zero dummy coefficients: the shared projection kernel also
        // computes color, but the picking shader never reads lanes 6..9.
        let device = &self.device;
        let float = serde_json::from_str(r#""F32""#)?;
        let uint = serde_json::from_str(r#""U32""#)?;
        let charge = gpu
            .ledger()
            .reserve(4 * (n as u64 * (10 + 3 + 1 + 9 + 1) + 1))?;
        let model = Model {
            n,
            k: 1,
            order: OnceLock::new(),
            params: [
                create_tensor_from_slice(&transforms, device, float),
                create_tensor_from_slice(&vec![0f32; 3 * n], device, float),
                create_tensor_from_slice(&logits, device, float),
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
        composite(
            gpu,
            query.region(),
            binding(lease.resource(), 0, 36 * n as u64)?,
            &ids,
        )
    }
}
