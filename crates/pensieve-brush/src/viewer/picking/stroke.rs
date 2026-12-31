use super::*;
use pensieve_viewport::OrthographicProjection;
use pensieve_viewport::click::PixelBrush;

impl BrushViewer {
    /// Resolve the complete stroke before publishing any edit. Sparse
    /// center stacks are indivisible, even for many coincident splats.
    pub fn pick_brush(
        &self,
        gpu: &Gpu,
        camera: Camera,
        stroke: &PixelBrush,
        instance: PickInstance<'_>,
        scene: Option<&EvaluatedScene>,
        mode: PickingMode,
    ) -> Result<Vec<PointRef>, Failure> {
        self.pick_brush_with_projection(gpu, camera, stroke, instance, scene, mode, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pick_brush_with_projection(
        &self,
        gpu: &Gpu,
        camera: Camera,
        stroke: &PixelBrush,
        instance: PickInstance<'_>,
        scene: Option<&EvaluatedScene>,
        mode: PickingMode,
        orthographic: Option<OrthographicProjection>,
    ) -> Result<Vec<PointRef>, Failure> {
        let model = scene.map_or_else(|| instance.points.parameters(), |s| s.parameters());
        let store = gpu.asset_store();
        let _host = store.cpu_ledger().reserve(
            (model.len() as u64)
                .checked_mul(160)
                .ok_or("brush size overflow")?,
        )?;
        let mut points =
            instance.brush_points_with_projection(camera, scene, stroke, orthographic)?;
        let point_ref = |id| PointRef {
            version: instance.version,
            id,
        };
        if mode == PickingMode::AllProjected {
            return Ok(points
                .into_iter()
                .filter(|(_, hit)| *hit)
                .map(|(p, _)| point_ref(p.id))
                .collect());
        }
        points.sort_unstable_by(|(a, _), (b, _)| {
            a.pixel
                .cmp(&b.pixel)
                .then_with(|| a.depth.total_cmp(&b.depth))
                .then_with(|| a.id.cmp(&b.id))
        });
        // One u32 per occupied cell. Cap each map at 4096 cells and
        // 1/16 of the frame's RGBA8 bytes, regardless of stroke bounds.
        let [w, h] = stroke.size();
        let max_cells = (u64::from(w) * u64::from(h) / 16).min(4096) as usize;
        let mut stacks = points
            .chunk_by(|a, b| a.0.pixel == b.0.pixel)
            .filter(|stack| stack.iter().any(|(_, hit)| *hit))
            .peekable();
        let mut hits = Vec::new();
        while stacks.peek().is_some() {
            if max_cells == 0 {
                return Err("brush readback exceeds frame budget".into());
            }
            let mut cells = Vec::new();
            let mut transforms = Vec::new();
            let mut logits = Vec::new();
            let mut ids = Vec::new();
            let mut mask = Vec::new();
            for stack in stacks.by_ref().take(max_cells) {
                let [x, y] = stack[0].0.pixel;
                let start = u32::try_from(ids.len())?;
                for (p, hit) in stack {
                    let i = ids.len();
                    if i.is_multiple_of(128) {
                        mask.push([0u32; 4]);
                    }
                    if *hit {
                        mask[i / 128][i / 32 % 4] |= 1 << (i % 32);
                    }
                    ids.push(p.id);
                    let offset = p.row * 10;
                    transforms.extend_from_slice(&model.transforms()[offset..offset + 10]);
                    logits.push(model.opacity_logits()[p.row]);
                }
                cells.push([x, y, start, u32::try_from(ids.len())?]);
            }
            let winners = self.project_picks(
                gpu,
                camera,
                &transforms,
                &logits,
                orthographic,
                |projection| {
                    pensieve_gpu::picking::brush_winners(
                        gpu,
                        projection,
                        &cells,
                        mode == PickingMode::DepthFiltered,
                        VISIBLE_CONTRIBUTION_THRESHOLD,
                        &mask,
                    )
                },
            )?;
            if winners.len() != cells.len() {
                return Err("incomplete brush readback".into());
            }
            for (winner, [_, _, start, end]) in winners.into_iter().zip(cells) {
                if winner == end {
                    continue;
                }
                let i = winner as usize;
                if !(start..end).contains(&winner)
                    || mask[i / 128][i / 32 % 4] & (1 << (i % 32)) == 0
                {
                    return Err("invalid brush winner".into());
                }
                hits.push(point_ref(ids[i]));
            }
        }
        Ok(hits)
    }
}
