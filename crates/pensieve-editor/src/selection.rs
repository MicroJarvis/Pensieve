//! One selection per instance. Only a scheduler-issued LockedInstance can
//! publish changes. Its shared borrow excludes release, preview and commit.
use crate::outlier::{self, NeighborhoodStat, OutlierQuery, OutlierSelection};
use pensieve_application::{
    editing::{EditError, EditFrame, EditKind},
    picking::{EditPicks, LockedInstance},
};
pub use pensieve_gpu::selection::Operation;
use pensieve_gpu::{
    Gpu,
    box_select::{self, BoxSelectQuery, BoxSelection},
    color_select::{self, ColorSelectQuery, ColorSelection},
    opacity_select::{self, OpacitySelectQuery, OpacitySelection},
    selection::{self, Bitmap, Layer},
    sphere_select::{self, SphereSelectQuery, SphereSelection},
};
use pensieve_scene::{
    InstanceState, Mask, PointError, PointRef, SceneNodeId, StablePointId, camera::Camera,
};
pub use pensieve_viewport::picking::{
    PickPoint, PickSelection, PickingMode, VISIBLE_CONTRIBUTION_THRESHOLD, select,
};
use pensieve_viewport::{
    Frustum, NativeImage, OrthographicProjection,
    picking::{PickInstance, PickQuery},
};
use std::collections::{BTreeMap, BTreeSet};

type Failure = Box<dyn std::error::Error + Send + Sync>;
type Ids = BTreeSet<StablePointId>;

#[derive(Clone)]
struct Entry {
    frame: EditFrame,
    ids: Ids,
    bitmap: Bitmap,
    outlier: Option<OutlierSelection>,
}

#[derive(Clone, Default)]
pub struct SelectionSet {
    instances: BTreeMap<SceneNodeId, Entry>,
}

impl SelectionSet {
    /// Published snapshot for diagnostics, including after its lock expires.
    /// Consumers of live selection must use selected() instead.
    pub fn published(&self, node: SceneNodeId) -> Option<(&EditFrame, &Ids)> {
        self.instances.get(&node).map(|e| (&e.frame, &e.ids))
    }

    pub fn read_words(&self, gpu: &Gpu, node: SceneNodeId) -> Result<Vec<u32>, Failure> {
        self.instances
            .get(&node)
            .ok_or(EditError::InvalidSelection)?
            .bitmap
            .read_words(gpu)
    }

    pub fn total_count(&self) -> usize {
        self.instances.values().map(|entry| entry.ids.len()).sum()
    }

    /// Return a copy of one instance's stable selection IDs for transaction
    /// checkpoints and application diagnostics.
    pub fn selected_ids(&self, node: SceneNodeId) -> Option<BTreeSet<StablePointId>> {
        self.instances.get(&node).map(|entry| entry.ids.clone())
    }

    fn current(&self, source: &LockedInstance<'_>) -> Result<&Entry, EditError> {
        let input = source.input();
        self.instances
            .get(&input.node)
            .filter(|entry| {
                entry.frame == *source.frame()
                    && entry.frame.snapshot.point_version == input.version
                    && input.points.version() == input.version
            })
            .ok_or(EditError::StaleFrame)
    }

    pub fn selected(&self, source: &LockedInstance<'_>) -> Result<&Ids, EditError> {
        Ok(&self.current(source)?.ids)
    }

    /// Freeze this instance's current selection (including color-query hits)
    /// for deterministic modifier replay after the live selection changes.
    pub fn modifier_scope(
        &self,
        source: &LockedInstance<'_>,
    ) -> Result<crate::ModifierScope, EditError> {
        Ok(crate::ModifierScope::Ids(self.selected(source)?.clone()))
    }

    pub fn outlier_stats(&self, node: SceneNodeId) -> Option<&[NeighborhoodStat]> {
        self.instances
            .get(&node)
            .and_then(|entry| entry.outlier.as_ref())
            .map(OutlierSelection::stats)
    }

    pub fn outlier_selection(&self, node: SceneNodeId) -> Option<&OutlierSelection> {
        self.instances.get(&node)?.outlier.as_ref()
    }

    /// Explicitly bind a new current frame. Transfer only live stable IDs
    /// from this same session. Never adopt inherited asset mask bits.
    pub fn sync(&mut self, gpu: &Gpu, source: &LockedInstance<'_>) -> Result<(), Failure> {
        let input = source.input();
        let snapshot = &source.frame().snapshot;
        if input.points.version() != input.version
            || snapshot.point_version != input.version
            || self.instances.values().any(|entry| {
                let old = &entry.frame.snapshot;
                old.point_version.asset == input.version.asset
                    && old.session_id != snapshot.session_id
            })
        {
            return Err(EditError::SnapshotChanged.into());
        }
        let mut ids = Ids::new();
        if let Some(old) = self.instances.get(&input.node) {
            let prior = &old.frame.snapshot;
            let version = prior.point_version;
            if prior.session_id != snapshot.session_id
                || version.asset != input.version.asset
                || version.data > input.version.data
                || version.topology > input.version.topology
                || (version == input.version && prior != snapshot)
            {
                return Err(EditError::SnapshotChanged.into());
            }
            if old.frame == *source.frame() {
                return Ok(());
            }
            for &id in &old.ids {
                match input.points.index_of(PointRef {
                    version: input.version,
                    id,
                }) {
                    Ok(_) => {
                        ids.insert(id);
                    }
                    Err(PointError::UnknownId(_)) => (), // retired since the last binding
                    Err(e) => return Err(EditError::Points(e).into()),
                }
            }
        }
        let words = pack(
            input,
            ids.iter().map(|&id| PointRef {
                version: input.version,
                id,
            }),
        )?;
        let next = stage(gpu, source, None, Operation::Replace, words, ids)?;
        self.instances.insert(input.node, next);
        Ok(())
    }

    /// Manual operations on one current instance. Resolve every operand,
    /// even for subtraction and intersection, before submitting GPU work.
    pub fn apply(
        &mut self,
        gpu: &Gpu,
        source: &LockedInstance<'_>,
        op: Operation,
        points: &[PointRef],
    ) -> Result<(), Failure> {
        let entry = self.current(source)?;
        if op == Operation::Clear && !points.is_empty() {
            return Err(EditError::InvalidSelection.into());
        }
        let words = pack(source.input(), points.iter().copied())?;
        let ids = combine(&entry.ids, op, points.iter().map(|p| p.id).collect());
        let next = stage(gpu, source, Some(&entry.bitmap), op, words, ids)?;
        let mut next = next;
        next.outlier = None;
        self.instances.insert(source.input().node, next);
        Ok(())
    }

    pub fn clear(&mut self, gpu: &Gpu, source: &LockedInstance<'_>) -> Result<(), Failure> {
        self.apply(gpu, source, Operation::Clear, &[])
    }

    /// Select points whose Brush-evaluated color is within the query's
    /// Euclidean threshold, then publish through the same bitmap operation
    /// contract as rectangle and lasso selection. The source borrow is the
    /// lease and snapshot gate. An evaluated scene is checked against the
    /// source again before any GPU allocation, and its visibility plus the
    /// source visibility mask are both applied to the query domain.
    pub fn apply_color_select(
        &mut self,
        gpu: &Gpu,
        source: &LockedInstance<'_>,
        query: ColorSelectQuery,
        op: Operation,
    ) -> Result<ColorSelection, Failure> {
        let entry = self.current(source)?;
        let input = source.input();
        let evaluated = source.evaluated();
        if evaluated.is_some_and(|scene| !scene.matches_source(input.points)) {
            return Err(EditError::StaleFrame.into());
        }
        let parameters =
            evaluated.map_or_else(|| input.points.parameters(), |scene| scene.parameters());
        color_select::validate_query(parameters, query)?;
        let visible: Vec<bool> = (0..parameters.len())
            .map(|row| {
                input.points.masks().get(Mask::Visibility, row) == Ok(true)
                    && evaluated.is_none_or(|scene| scene.is_visible(row))
            })
            .collect();
        let selection = color_select::select_gpu(gpu, parameters, &visible, query)?;
        let mut ids = Ids::new();
        for row in 0..parameters.len() {
            if selection
                .words()
                .get(row / 32)
                .is_some_and(|word| word & (1 << (row % 32)) != 0)
            {
                ids.insert(
                    input
                        .points
                        .point_at(input.version, row)
                        .map_err(EditError::Points)?
                        .id,
                );
            }
        }
        let ids = combine(&entry.ids, op, ids);
        let next = stage(
            gpu,
            source,
            Some(&entry.bitmap),
            op,
            selection.words().to_vec(),
            ids,
        )?;
        self.instances.insert(input.node, next);
        Ok(selection)
    }

    /// Select visible points by the sigmoid of their raw opacity logits, then
    /// publish through the existing bitmap operation contract. The closed
    /// bounds include four outward f32 steps. Both source and evaluated
    /// visibility restrict the query domain.
    /// Publish a previously evaluated opacity operand. The expensive query
    /// classification can therefore be shared by preview and commit while the
    /// bitmap operation remains transactional and snapshot-bound.
    pub fn apply_opacity_selection(
        &mut self,
        gpu: &Gpu,
        source: &LockedInstance<'_>,
        selection: &OpacitySelection,
        op: Operation,
    ) -> Result<(), Failure> {
        opacity_select::validate(OpacitySelectQuery::new(
            f32::from_bits(selection.replay().min_bits),
            f32::from_bits(selection.replay().max_bits),
        ))?;
        let entry = self.current(source)?;
        source.validate_publication(gpu)?;
        let input = source.input();
        if selection.rows() as usize != input.points.parameters().len() {
            return Err(EditError::StaleFrame.into());
        }
        let ids = ids_from_words(input, selection.words())?;
        let ids = combine(&entry.ids, op, ids);
        let next = stage(
            gpu,
            source,
            Some(&entry.bitmap),
            op,
            selection.words().to_vec(),
            ids,
        )?;
        self.instances.insert(input.node, next);
        Ok(())
    }

    pub fn apply_opacity_select(
        &mut self,
        gpu: &Gpu,
        source: &LockedInstance<'_>,
        query: OpacitySelectQuery,
        op: Operation,
    ) -> Result<OpacitySelection, Failure> {
        opacity_select::validate(query)?;
        let entry = self.current(source)?;
        source.validate_publication(gpu)?;
        let input = source.input();
        let evaluated = source.evaluated();
        if evaluated.is_some_and(|scene| !scene.matches_source(input.points)) {
            return Err(EditError::StaleFrame.into());
        }
        let parameters =
            evaluated.map_or_else(|| input.points.parameters(), |scene| scene.parameters());
        let visible: Vec<bool> = (0..parameters.len())
            .map(|row| {
                input.points.masks().get(Mask::Visibility, row) == Ok(true)
                    && evaluated.is_none_or(|scene| scene.is_visible(row))
            })
            .collect();
        let selection = opacity_select::select_gpu(gpu, parameters, &visible, query)?;
        let mut ids = Ids::new();
        for row in 0..parameters.len() {
            if selection
                .words()
                .get(row / 32)
                .is_some_and(|word| word & (1 << (row % 32)) != 0)
            {
                ids.insert(
                    input
                        .points
                        .point_at(input.version, row)
                        .map_err(EditError::Points)?
                        .id,
                );
            }
        }
        let ids = combine(&entry.ids, op, ids);
        let next = stage(
            gpu,
            source,
            Some(&entry.bitmap),
            op,
            selection.words().to_vec(),
            ids,
        )?;
        self.instances.insert(input.node, next);
        Ok(selection)
    }

    /// Classify final visible centers in world space. Publish only after the
    /// lock, source and evaluated snapshot have all been validated.
    pub fn apply_sphere_select(
        &mut self,
        gpu: &Gpu,
        source: &LockedInstance<'_>,
        state: InstanceState,
        query: SphereSelectQuery,
        op: Operation,
    ) -> Result<SphereSelection, Failure> {
        let query = query.normalized()?;
        self.apply_world(
            gpu,
            source,
            op,
            |points, visible| sphere_select::select_gpu(gpu, points, visible, state, query),
            SphereSelection::words,
        )
    }

    pub fn apply_box_select(
        &mut self,
        gpu: &Gpu,
        source: &LockedInstance<'_>,
        state: InstanceState,
        query: BoxSelectQuery,
        op: Operation,
    ) -> Result<BoxSelection, Failure> {
        let query = query.normalized()?;
        self.apply_world(
            gpu,
            source,
            op,
            |points, visible| box_select::select_gpu(gpu, points, visible, state, query),
            BoxSelection::words,
        )
    }

    fn apply_world<T>(
        &mut self,
        gpu: &Gpu,
        source: &LockedInstance<'_>,
        op: Operation,
        classify: impl FnOnce(&pensieve_engine::PackedGaussians, &[bool]) -> Result<T, Failure>,
        words: fn(&T) -> &[u32],
    ) -> Result<T, Failure> {
        if source.frame().edit_kind() != Some(EditKind::Select) {
            return Err(EditError::StaleLease.into());
        }
        if op == Operation::Clear {
            return Err(EditError::InvalidSelection.into());
        }
        let entry = self.current(source)?;
        source.validate_publication(gpu)?;
        let input = source.input();
        let evaluated = source.evaluated();
        if evaluated.is_some_and(|scene| !scene.matches_source(input.points)) {
            return Err(EditError::StaleFrame.into());
        }
        let parameters =
            evaluated.map_or_else(|| input.points.parameters(), |scene| scene.parameters());
        let visible: Vec<bool> = (0..parameters.len())
            .map(|row| {
                input.points.masks().get(Mask::Visibility, row) == Ok(true)
                    && evaluated.is_none_or(|scene| scene.is_visible(row))
            })
            .collect();
        let hits = classify(parameters, &visible)?;
        let bitmap = words(&hits);
        let operand = (0..parameters.len())
            .filter(|&row| bitmap[row / 32] & (1 << (row % 32)) != 0)
            .map(|row| input.points.point_at(input.version, row).map(|p| p.id))
            .collect::<Result<Ids, _>>()
            .map_err(EditError::Points)?;
        let ids = combine(&entry.ids, op, operand);
        let next = stage(gpu, source, Some(&entry.bitmap), op, bitmap.to_vec(), ids)?;
        self.instances.insert(input.node, next);
        Ok(hits)
    }

    /// Publish a complete selection for a currently locked instance. The
    /// prior bitmap is reused when possible, and all IDs are resolved against
    /// the same locked point version before the new GPU handle is published.
    /// A new frame with the same snapshot is accepted so a caller can refresh
    /// its lock frame without making a selection edit look stale.
    pub fn replace_ids(
        &mut self,
        gpu: &Gpu,
        source: &LockedInstance<'_>,
        ids: impl IntoIterator<Item = StablePointId>,
    ) -> Result<(), Failure> {
        let input = source.input();
        let previous = self.instances.get(&input.node).and_then(|entry| {
            (entry.frame.snapshot == source.frame().snapshot).then_some(&entry.bitmap)
        });
        if self.instances.contains_key(&input.node) && previous.is_none() {
            return Err(EditError::StaleFrame.into());
        }
        let ids: Ids = ids.into_iter().collect();
        let words = pack(
            input,
            ids.iter().map(|&id| PointRef {
                version: input.version,
                id,
            }),
        )?;
        let next = stage(gpu, source, previous, Operation::Replace, words, ids)?;
        let mut next = next;
        next.outlier = None;
        self.instances.insert(input.node, next);
        Ok(())
    }

    /// Select visible points with fewer than `query.min_neighbors` other
    /// visible points within `query.radius`, then publish the result through
    /// the real GPU bitmap and requested set operation. Coordinates are from
    /// the evaluated scene when present, otherwise the source asset.
    /// Publish a previously completed neighborhood operand without rerunning
    /// its CPU query. The caller must have fenced the source frame before
    /// retaining this result.
    pub fn apply_outlier_selection(
        &mut self,
        gpu: &Gpu,
        source: &LockedInstance<'_>,
        selection: &OutlierSelection,
        op: Operation,
    ) -> Result<(), Failure> {
        outlier::validate(OutlierQuery::new(
            f32::from_bits(selection.replay().radius_bits),
            f32::from_bits(selection.replay().min_neighbors_bits),
        ))?;
        let entry = self.current(source)?;
        source.validate_publication(gpu)?;
        let input = source.input();
        if selection.rows() as usize != input.points.parameters().len() {
            return Err(EditError::StaleFrame.into());
        }
        let ids = ids_from_words(input, selection.words())?;
        let ids_after = combine(&entry.ids, op, ids);
        let next = stage(
            gpu,
            source,
            Some(&entry.bitmap),
            op,
            selection.words().to_vec(),
            ids_after,
        )?;
        let mut next = next;
        next.outlier = Some(selection.clone());
        self.instances.insert(input.node, next);
        Ok(())
    }

    pub fn apply_outlier_select(
        &mut self,
        gpu: &Gpu,
        source: &LockedInstance<'_>,
        query: OutlierQuery,
        op: Operation,
    ) -> Result<OutlierSelection, Failure> {
        outlier::validate(query)?;
        let entry = self.current(source)?;
        source.validate_publication(gpu)?;
        let input = source.input();
        let evaluated = source.evaluated();
        if evaluated.is_some_and(|scene| !scene.matches_source(input.points)) {
            return Err(EditError::StaleFrame.into());
        }
        let parameters =
            evaluated.map_or_else(|| input.points.parameters(), |scene| scene.parameters());
        let visible: Vec<bool> = (0..parameters.len())
            .map(|row| {
                input.points.masks().get(Mask::Visibility, row) == Ok(true)
                    && evaluated.is_none_or(|scene| scene.is_visible(row))
            })
            .collect();
        let ids: Vec<StablePointId> = (0..parameters.len())
            .map(|row| {
                input
                    .points
                    .point_at(input.version, row)
                    .map(|point| point.id)
            })
            .collect::<Result<_, _>>()
            .map_err(EditError::Points)?;
        let selection = outlier::select_cpu(parameters, &visible, &ids, query)?;
        let selected_ids = ids
            .iter()
            .enumerate()
            .filter_map(|(row, id)| {
                selection
                    .words()
                    .get(row / 32)
                    .is_some_and(|word| word & (1 << (row % 32)) != 0)
                    .then_some(*id)
            })
            .collect::<Ids>();
        let ids_after = combine(&entry.ids, op, selected_ids);
        let next = stage(
            gpu,
            source,
            Some(&entry.bitmap),
            op,
            selection.words().to_vec(),
            ids_after,
        )?;
        let mut next = next;
        next.outlier = Some(selection.clone());
        self.instances.insert(input.node, next);
        Ok(selection)
    }

    /// Operate on the query's exact instance domain. A miss is an empty
    /// operand. Validate every contributor before dispatching the first one,
    /// then publish together even when several instances share one asset.
    pub fn apply_picks(
        &mut self,
        gpu: &Gpu,
        sources: &[LockedInstance<'_>],
        query: PickQuery,
        picks: EditPicks,
        mode: PickingMode,
        op: Operation,
    ) -> Result<(), Failure> {
        if op == Operation::Clear {
            return Err(EditError::InvalidSelection.into());
        }
        let hits = picks.accept_mode(query, sources, mode)?;
        let mut by_node = BTreeMap::new();
        for source in sources {
            self.current(source)?;
            by_node.insert(source.input().node, (source, Ids::new()));
        }
        for hit in hits.points {
            let (source, ids) = by_node
                .get_mut(&hit.instance)
                .ok_or(EditError::InvalidSelection)?;
            if hit.asset != source.input().version.asset {
                return Err(EditError::InvalidSelection.into());
            }
            ids.insert(hit.stable_id);
        }
        let mut edits = Vec::new();
        for (node, (source, operand)) in by_node {
            let input = source.input();
            let words = pack(
                input,
                operand.iter().map(|&id| PointRef {
                    version: input.version,
                    id,
                }),
            )?;
            let ids = combine(&self.instances[&node].ids, op, operand);
            edits.push((node, source, words, ids));
        }
        let mut staged = Vec::new();
        for (node, source, words, ids) in edits {
            staged.push((
                node,
                stage(
                    gpu,
                    source,
                    Some(&self.instances[&node].bitmap),
                    op,
                    words,
                    ids,
                )?,
            ));
        }
        self.instances.extend(staged);
        Ok(())
    }

    /// Encode into a NativeImage (including DoubleBuffer::render). With
    /// overlay=true keep the existing color and draw selected markers only.
    pub fn render(
        &self,
        gpu: &Gpu,
        image: &NativeImage,
        camera: Camera,
        instances: &[(&LockedInstance<'_>, InstanceState)],
        overlay: bool,
    ) -> Result<wgpu::CommandBuffer, Failure> {
        self.render_with_projection(gpu, image, camera, None, instances, overlay)
    }

    /// Orthographic-aware variant used by the Studio point viewport. The
    /// compatibility render entry point remains perspective-defaulted for
    /// existing checkpoint and Metal callers.
    pub fn render_with_projection(
        &self,
        gpu: &Gpu,
        image: &NativeImage,
        camera: Camera,
        orthographic: Option<OrthographicProjection>,
        instances: &[(&LockedInstance<'_>, InstanceState)],
        overlay: bool,
    ) -> Result<wgpu::CommandBuffer, Failure> {
        let size = image.view().texture().size();
        if camera.intrinsics.size().to_array() != [size.width, size.height] {
            return Err("selection camera extent mismatch".into());
        }
        let mut layers = Vec::new();
        for &(source, state) in instances {
            let bitmap = &self.current(source)?.bitmap;
            if !state.visible || state.opacity == 0 {
                continue;
            }
            let points = source.input().points;
            let transform = state.local.matrix().as_dmat4();
            let centers = source
                .evaluated()
                .map_or_else(|| points.parameters(), |scene| scene.parameters())
                .transforms()
                .as_chunks::<10>()
                .0
                .iter()
                .enumerate()
                .map(|(row, t)| {
                    let world = transform.transform_point3(
                        [f64::from(t[0]), f64::from(t[1]), f64::from(t[2])].into(),
                    );
                    if points.masks().get(Mask::Visibility, row) == Ok(true)
                        && source.evaluated().is_none_or(|scene| scene.is_visible(row))
                        && let Ok(p) = orthographic.map_or_else(
                            || Frustum(camera).project(world),
                            |projection| projection.project_unbounded(world),
                        )
                    {
                        return p.ndc.truncate().as_vec2().to_array();
                    }
                    [2.; 2]
                })
                .collect();
            layers.push(Layer {
                bitmap,
                centers,
                opacity: f32::from(state.opacity) / 255.,
            });
        }
        selection::render(gpu, image.view(), &layers, overlay)
    }
}

fn combine(old: &Ids, op: Operation, operand: Ids) -> Ids {
    match op {
        Operation::Replace => operand,
        Operation::Union => old | &operand,
        Operation::Intersect => old & &operand,
        Operation::Subtract => old - &operand,
        Operation::Clear => Ids::new(),
        Operation::Toggle => old ^ &operand,
    }
}

fn ids_from_words(input: PickInstance<'_>, words: &[u32]) -> Result<Ids, Failure> {
    let rows = input.points.parameters().len();
    if words.len() != rows.div_ceil(32) {
        return Err(EditError::StaleFrame.into());
    }
    let mut ids = Ids::new();
    for row in 0..rows {
        if words[row / 32] & (1 << (row % 32)) != 0 {
            ids.insert(
                input
                    .points
                    .point_at(input.version, row)
                    .map_err(EditError::Points)?
                    .id,
            );
        }
    }
    Ok(ids)
}

fn pack(
    input: PickInstance<'_>,
    points: impl Iterator<Item = PointRef>,
) -> Result<Vec<u32>, EditError> {
    if input.version != input.points.version() {
        return Err(EditError::SnapshotChanged);
    }
    let mut words = vec![0; input.points.parameters().len().div_ceil(32)];
    for point in points {
        let row = input.points.index_of(point)?;
        words[row / 32] |= 1 << (row % 32);
    }
    Ok(words)
}

fn stage(
    gpu: &Gpu,
    source: &LockedInstance<'_>,
    previous: Option<&Bitmap>,
    op: Operation,
    words: Vec<u32>,
    ids: Ids,
) -> Result<Entry, Failure> {
    let rows = u32::try_from(source.input().points.parameters().len())?;
    let bitmap = Bitmap::combine(gpu, rows, previous, op, &words)?;
    if bitmap.count() as usize != ids.len() {
        return Err("device selection count mismatch".into());
    }
    Ok(Entry {
        frame: source.frame().clone(),
        ids,
        bitmap,
        outlier: None,
    })
}

#[test]
fn stable_ids_are_resolved_in_the_current_order_only() {
    use pensieve_engine::PackedGaussians;
    use pensieve_scene::{AssetId, AssetPoints, EditMasks};

    let n = 33;
    let model =
        PackedGaussians::from_parts(n, 1, vec![0.; 10 * n], vec![0.; 3 * n], vec![0.; n]).unwrap();
    let mut points =
        AssetPoints::new(AssetId(4), model, EditMasks::new(n).unwrap(), 1 << 40).unwrap();
    let old = points.point_at(points.version(), 0).unwrap();
    points
        .permute(points.version(), &(0..n).rev().collect::<Vec<_>>())
        .unwrap();
    let input = PickInstance {
        node: SceneNodeId(7),
        points: &points,
        version: points.version(),
    };
    let live = PointRef {
        version: input.version,
        ..old
    };
    assert_eq!(pack(input, [live, live].into_iter()).unwrap(), [0, 1]);
    assert_eq!(
        pack(input, [old].into_iter()),
        Err(EditError::Points(PointError::WrongVersion))
    );
    assert_eq!(
        pack(
            PickInstance {
                version: old.version,
                ..input
            },
            std::iter::empty()
        ),
        Err(EditError::SnapshotChanged)
    );
}
