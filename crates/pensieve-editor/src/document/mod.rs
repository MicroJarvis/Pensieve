//! Branching document history. The root is editable scene metadata. Edges
//! contain only accepted editor deltas or merge participants. Version zero
//! denotes the root, and other versions are one-based append positions.
mod merge;
mod scene;
use crate::{
    DeltaOperation, EditCommandHistory, EditCommandState, EditCommandTarget, ModifierAdjustment,
    ModifierEvaluator, ModifierNode, SpatialDelta, Transform, command_history::id_delta,
    replay_spatial_delta,
};
pub use merge::Merge;
use pensieve_application::editing::{EditFrame, EditLease, EditScheduler};
pub use pensieve_application::retrain::{Baseline, Lineage};
use pensieve_gpu::Gpu;
use pensieve_scene::{
    AssetPoints, EvaluatedScene, MergeMap, PointRef, PointVersion, SceneNodeId, StablePointId,
    modifiers::ModifierScope,
};
pub use scene::{
    Calibration, Instance, Kind, LiveScene, Node, Scene, SceneEditError, SceneOperation,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

type Result<T> = std::result::Result<T, &'static str>;

#[derive(Clone, Debug, Default)]
struct Assets(BTreeMap<PointVersion, (Arc<AssetPoints>, ModifierEvaluator)>);

impl Assets {
    fn insert(&mut self, p: Arc<AssetPoints>) -> Result<()> {
        let version = p.version();
        let source = ModifierEvaluator::from_snapshot(
            p.snapshot_at(version)
                .map_err(|_| "missing asset snapshot")?,
        );
        if self.0.insert(version, (p, source)).is_some() {
            return Err("duplicate asset version");
        }
        Ok(())
    }
    fn points(&self, v: PointVersion) -> Result<&AssetPoints> {
        self.0
            .get(&v)
            .map(|p| p.0.as_ref())
            .ok_or("missing asset version")
    }
    fn source(&self, v: PointVersion) -> Result<&ModifierEvaluator> {
        self.0
            .get(&v)
            .map(|p| &p.1)
            .ok_or("missing evaluator source")
    }
}

fn valid_selection(points: &AssetPoints, ids: &BTreeSet<StablePointId>) -> bool {
    ids.iter().all(|&id| {
        points
            .index_of(PointRef {
                version: points.version(),
                id,
            })
            .is_ok()
    })
}

fn sync_node_equal(left: &Node, right: &Node) -> bool {
    if left.id != right.id
        || left.parent != right.parent
        || left.name != right.name
        || left.local != right.local
        || left.visible != right.visible
        || left.locked != right.locked
        || left.order != right.order
    {
        return false;
    }
    match (&left.kind, &right.kind) {
        (Kind::Group, Kind::Group) | (Kind::CropVolume, Kind::CropVolume) => true,
        (Kind::Camera(a), Kind::Camera(b)) => a == b,
        (Kind::Instance(a), Kind::Instance(b)) => {
            a.version == b.version && a.tint == b.tint && a.opacity == b.opacity
        }
        _ => false,
    }
}

fn sync_scene_equal(left: &Scene, right: &Scene) -> bool {
    left.id == right.id
        && left.animations == right.animations
        && left.nodes.len() == right.nodes.len()
        && left
            .nodes
            .iter()
            .zip(&right.nodes)
            .all(|(left, right)| sync_node_equal(left, right))
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Change {
    Edit {
        version: PointVersion,
        delta: Box<SpatialDelta>,
    },
    Merge(Merge),
    Scene(SceneChange),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SceneChange {
    pub operation: SceneOperation,
    pub before: Scene,
    pub after: Scene,
}

impl SceneChange {
    fn valid(&self) -> bool {
        if self.before == self.after
            || self.before.canonicalize().ok().as_ref() != Some(&self.before)
            || self.after.canonicalize().ok().as_ref() != Some(&self.after)
        {
            return false;
        }
        let before = self
            .before
            .nodes
            .iter()
            .map(|node| (node.id, node))
            .collect::<BTreeMap<_, _>>();
        let after = self
            .after
            .nodes
            .iter()
            .map(|node| (node.id, node))
            .collect::<BTreeMap<_, _>>();
        if before.len() != self.before.nodes.len()
            || after.len() != self.after.nodes.len()
            || before.keys().ne(after.keys())
            || self.before.id != self.after.id
            || self.before.animations != self.after.animations
            || self.before.selected != self.after.selected
            || self.before.preview != self.after.preview
            || self.before.camera != self.after.camera
        {
            return false;
        }
        let mut name_changes = 0;
        let mut visibility_changes = 0;
        let mut structure_changes = 0;
        let mut parent_changes = 0;
        let mut renamed_id = None;
        for id in before.keys() {
            let left = before[id];
            let right = after[id];
            if left.parent != right.parent || left.order != right.order {
                structure_changes += 1;
            }
            if left.parent != right.parent {
                parent_changes += 1;
            }
            if left.name != right.name {
                name_changes += 1;
                renamed_id = Some(*id);
            }
            if left.visible != right.visible {
                visibility_changes += 1;
            }
            if left.local != right.local || left.locked != right.locked {
                return false;
            }
            if matches!(self.operation, SceneOperation::Replace) {
                match (&left.kind, &right.kind) {
                    (Kind::Instance(left), Kind::Instance(right)) => {
                        if left.version == right.version && left != right {
                            return false;
                        }
                        if left.version != right.version
                            && (!right.selected.is_empty()
                                || !right.selections.is_empty()
                                || right
                                    .modifiers
                                    .iter()
                                    .any(|modifier| !matches!(modifier.scope, ModifierScope::All)))
                        {
                            return false;
                        }
                    }
                    (left, right) if left != right => return false,
                    _ => {}
                }
            } else if left.kind != right.kind {
                return false;
            }
        }
        match self.operation {
            SceneOperation::Rename => {
                name_changes == 1
                    && renamed_id.is_some_and(|id| scene::validate_name(&after[&id].name).is_ok())
                    && visibility_changes == 0
                    && structure_changes == 0
            }
            SceneOperation::Visibility => {
                visibility_changes == 1 && name_changes == 0 && structure_changes == 0
            }
            SceneOperation::Reparent => {
                structure_changes > 0
                    && parent_changes == 1
                    && name_changes == 0
                    && visibility_changes == 0
            }
            SceneOperation::Reorder => {
                structure_changes > 0
                    && parent_changes == 0
                    && name_changes == 0
                    && visibility_changes == 0
            }
            SceneOperation::ReparentWithIndex => {
                structure_changes > 0
                    && parent_changes <= 1
                    && name_changes == 0
                    && visibility_changes == 0
            }
            SceneOperation::Replace => {
                let changed = before
                    .iter()
                    .filter(|(id, left)| {
                        matches!((&left.kind, &after[id].kind),
                            (Kind::Instance(left), Kind::Instance(right))
                                if left.version != right.version)
                    })
                    .count();
                changed > 0
                    && name_changes == 0
                    && visibility_changes == 0
                    && structure_changes == 0
            }
        }
    }
}

impl Change {
    pub fn versions(&self) -> BTreeSet<PointVersion> {
        match self {
            Self::Edit { version, .. } => BTreeSet::from([*version]),
            Self::Merge(m) => m.inputs.iter().map(|i| i.1).chain([m.output]).collect(),
            Self::Scene(_) => BTreeSet::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    pub parent: usize,
    pub change: Change,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Timeline {
    pub entries: Vec<Entry>,
    pub tips: Vec<usize>,
    pub branch: usize,
    pub cursor: usize,
}

impl Default for Timeline {
    fn default() -> Self {
        Self {
            entries: vec![],
            tips: vec![0],
            branch: 0,
            cursor: 0,
        }
    }
}

impl Timeline {
    fn append(&mut self, change: Change) {
        let parent = self.cursor;
        self.entries.push(Entry { parent, change });
        self.cursor = self.entries.len();
        if self.tips[self.branch] == parent {
            self.tips[self.branch] = self.cursor;
        } else {
            self.branch = self.tips.len();
            self.tips.push(self.cursor);
        }
    }

    fn validate(&self) -> Result<()> {
        // Replay allocation of branch numbers so a prefix cannot be
        // presented as another branch, or a rejected redo hidden off-tree.
        let mut tips = vec![0];
        let mut leaves = BTreeMap::from([(0, 0)]);
        let mut outputs = BTreeSet::new();
        for (index, entry) in self.entries.iter().enumerate() {
            if entry.parent > index {
                return Err("history parent");
            }
            if let Change::Merge(m) = &entry.change
                && !outputs.insert(m.output.asset)
            {
                return Err("reused merge asset");
            }
            let branch = leaves.remove(&entry.parent).unwrap_or_else(|| {
                tips.push(0);
                tips.len() - 1
            });
            tips[branch] = index + 1;
            leaves.insert(index + 1, branch);
        }
        if self.tips != tips {
            return Err("history branch tips");
        }
        let tip = *tips.get(self.branch).ok_or("selected history branch")?;
        if self.cursor != 0 && !self.path(tip).contains(&self.cursor) {
            return Err("history cursor");
        }
        for entry in &self.entries {
            if let Change::Scene(change) = &entry.change
                && !change.valid()
            {
                return Err("scene history delta");
            }
        }
        Ok(())
    }

    /// Return the exact root-to-tip history path used by undo, redo and
    /// checkout. Version zero is the root and is represented by an empty path.
    pub fn path(&self, mut tip: usize) -> Vec<usize> {
        let mut path = vec![];
        while tip != 0 {
            path.push(tip);
            tip = self.entries[tip - 1].parent;
        }
        path.reverse();
        path
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct References {
    pub instances: usize,
    /// One per distinct version per command, across all branches.
    pub history: usize,
}

/// Result of synchronizing a viewer replacement into the editor document.
/// Stable point IDs are scoped to a PointVersion, so only modifiers that are
/// independent of point IDs survive a topology change.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReplaceReport {
    pub replaced_nodes: usize,
    pub preserved_global_modifiers: usize,
    pub cleared_modifiers: usize,
    pub cleared_selection: usize,
}

#[derive(Clone, Debug)]
pub struct Document {
    root: Scene,
    history: Timeline,
    live: LiveScene,
    assets: Assets,
}

impl Document {
    pub fn new(scene: Scene, points: impl IntoIterator<Item = Arc<AssetPoints>>) -> Result<Self> {
        Self::restore(scene, Timeline::default(), points)
    }

    pub fn restore(
        root: Scene,
        history: Timeline,
        points: impl IntoIterator<Item = Arc<AssetPoints>>,
    ) -> Result<Self> {
        Self::restore_checked(root, history, points, |_, _| Ok(()))
    }

    /// Verify each merge against a caller's immutable asset index, including
    /// inactive branches, without retaining inactive maps in the document.
    pub fn restore_checked(
        root: Scene,
        history: Timeline,
        points: impl IntoIterator<Item = Arc<AssetPoints>>,
        mut check: impl FnMut(&Merge, &MergeMap) -> Result<()>,
    ) -> Result<Self> {
        history.validate()?;
        let root = root.canonicalize().map_err(|_| "node identity or parent")?;
        let mut assets = Assets::default();
        for p in points {
            assets.insert(p)?;
        }
        // Process each edge once. Keep a temporary state only at unresolved
        // forks and the requested cursor. The common linear case moves it.
        let mut children = vec![0; history.entries.len() + 1];
        for entry in &history.entries {
            children[entry.parent] += 1;
        }
        let mut pending = BTreeMap::from([(0, LiveScene::build(root.clone(), &assets)?)]);
        let mut current = None;
        if history.cursor == 0 {
            current = Some(pending[&0].clone());
        }
        for (i, entry) in history.entries.iter().enumerate() {
            children[entry.parent] -= 1;
            let mut live = if children[entry.parent] == 0 {
                pending
                    .remove(&entry.parent)
                    .ok_or("missing history parent")?
            } else {
                pending[&entry.parent].clone()
            };
            live.apply(&entry.change, &assets)?;
            if let Change::Merge(m) = &entry.change {
                check(m, live.merge_map(m.output).ok_or("missing merge map")?)?;
            }
            if history.cursor == i + 1 {
                current = Some(live.clone());
            }
            if children[i + 1] != 0 {
                pending.insert(i + 1, live);
            }
        }
        Ok(Self {
            root,
            history,
            live: current.ok_or("missing cursor")?,
            assets,
        })
    }

    pub fn root(&self) -> &Scene {
        &self.root
    }
    pub fn history(&self) -> &Timeline {
        &self.history
    }
    pub fn live(&self) -> &LiveScene {
        &self.live
    }
    pub fn points(&self, v: PointVersion) -> Result<&AssetPoints> {
        self.assets.points(v)
    }

    /// Add newly published source snapshots and synchronize the live scene
    /// without replacing the document. Existing editor state is retained for
    /// nodes whose stable identity and PointVersion are unchanged, so local
    /// selection, modifier stacks and the document history survive viewer
    /// topology and transform refreshes.
    pub fn sync_scene(
        &mut self,
        scene: Scene,
        points: impl IntoIterator<Item = Arc<AssetPoints>>,
    ) -> Result<()> {
        self.sync_scene_report(scene, points).map(|_| ())
    }

    /// Synchronize a viewer scene and report compatibility cleanup explicitly.
    /// A replacement never remaps old StablePointId values into a new
    /// topology. Global modifiers are rebuilt against the new source and
    /// point-scoped modifiers and selections are discarded with a report.
    pub fn sync_scene_report(
        &mut self,
        scene: Scene,
        points: impl IntoIterator<Item = Arc<AssetPoints>>,
    ) -> std::result::Result<ReplaceReport, &'static str> {
        self.sync_scene_report_clearing(scene, points, &BTreeSet::new())
    }

    pub fn sync_scene_report_clearing(
        &mut self,
        scene: Scene,
        points: impl IntoIterator<Item = Arc<AssetPoints>>,
        clear_modifiers: &BTreeSet<u64>,
    ) -> std::result::Result<ReplaceReport, &'static str> {
        let scene = scene
            .canonicalize()
            .map_err(|_| "node identity or parent")?;
        let mut assets = self.assets.clone();
        for points in points {
            if !assets.0.contains_key(&points.version()) {
                assets.insert(points)?;
            }
        }
        if sync_scene_equal(&self.live.scene, &scene) {
            return Ok(ReplaceReport::default());
        }

        let old = self.live.clone();
        let mut scene = scene;
        let mut report = ReplaceReport::default();
        for node in &mut scene.nodes {
            let Kind::Instance(instance) = &mut node.kind else {
                continue;
            };
            let Some(previous) = old.instance(node.id).ok() else {
                continue;
            };
            if previous.version == instance.version {
                continue;
            }
            report.replaced_nodes += 1;
            let previous_editor = old.editor(node.id).ok();
            let points = assets.points(instance.version)?;
            let snapshot = points
                .snapshot_at(instance.version)
                .map_err(|_| "missing replacement snapshot")?;
            let mut compatible = ModifierEvaluator::from_snapshot(snapshot);
            let mut kept = Vec::new();
            if let Some(editor) = previous_editor {
                for modifier in editor.modifiers.nodes() {
                    if !clear_modifiers.contains(&node.id)
                        && matches!(modifier.scope, ModifierScope::All)
                        && compatible.add(modifier.clone()).is_ok()
                    {
                        kept.push(modifier.clone());
                        report.preserved_global_modifiers += 1;
                    } else {
                        report.cleared_modifiers += 1;
                    }
                }
                report.cleared_selection += editor.selected.len();
            }
            report.cleared_selection += instance.selected.len();
            report.cleared_selection += instance
                .selections
                .values()
                .map(BTreeSet::len)
                .sum::<usize>();
            instance.modifiers = kept;
            instance.selected.clear();
            instance.selections.clear();
            instance.stack_version = compatible.stack_version();
            instance.enabled =
                previous_editor.is_none_or(|editor| editor.modifiers.stack_enabled());
        }
        let mut next = LiveScene::build(scene.clone(), &assets)?;
        let preserved = next
            .scene
            .nodes
            .iter()
            .filter_map(|node| {
                if let Kind::Instance(instance) = &node.kind
                    && let Some(previous) = old
                        .node(node.id)
                        .ok()
                        .and_then(|_| old.editors.get(&node.id))
                    && old
                        .instance(node.id)
                        .ok()
                        .is_some_and(|current| current.version == instance.version)
                {
                    return Some((node.id, previous.clone()));
                }
                None
            })
            .collect::<Vec<_>>();
        for (id, previous) in preserved {
            next.editors.insert(id, previous);
            next.sync(id)?;
        }
        next.maps = old.maps;
        let before_nodes = old
            .scene
            .nodes
            .iter()
            .map(|node| (node.id, node))
            .collect::<BTreeMap<_, _>>();
        let after_nodes = scene
            .nodes
            .iter()
            .map(|node| (node.id, node))
            .collect::<BTreeMap<_, _>>();
        let operation = before_nodes
            .iter()
            .any(|(id, before)| {
                let Some(after) = after_nodes.get(id) else {
                    return false;
                };
                {
                    matches!((&before.kind, &after.kind),
                    (Kind::Instance(before), Kind::Instance(after))
                        if before.version != after.version)
                }
            })
            .then_some(SceneOperation::Replace);
        if let Some(operation) = operation {
            let change = SceneChange {
                operation,
                before: old.scene.clone(),
                after: scene,
            };
            if !change.valid() {
                return Err("scene replacement delta");
            }
            self.history.append(Change::Scene(change));
        }
        self.assets = assets;
        self.live = next;
        Ok(report)
    }

    pub fn can_undo(&self) -> bool {
        self.history.cursor > 0
    }

    pub fn can_redo(&self) -> bool {
        self.history
            .tips
            .get(self.history.branch)
            .is_some_and(|tip| *tip != self.history.cursor)
    }
    pub fn references(&self) -> BTreeMap<PointVersion, References> {
        let mut refs = BTreeMap::<_, References>::new();
        for v in self.live.scene.versions() {
            refs.entry(v).or_default().instances += 1;
        }
        for entry in &self.history.entries {
            for v in entry.change.versions() {
                refs.entry(v).or_default().history += 1;
            }
        }
        refs
    }

    /// Release unreferenced catalog entries. Never prune redo or other branches.
    pub fn collect(&mut self) -> usize {
        let refs = self.references();
        let count = self.assets.0.len();
        self.assets.0.retain(|v, _| refs.contains_key(v));
        count - self.assets.0.len()
    }

    pub fn evaluate(&mut self, id: u64) -> Result<EvaluatedScene> {
        let v = self.live.instance(id)?.version;
        self.live
            .editors
            .get_mut(&id)
            .ok_or("missing editor")?
            .modifiers
            .evaluate(self.assets.points(v)?)
            .map_err(|_| "evaluation")
    }

    /// Evaluate a set of scene instances in stable NodeId order. Each entry
    /// owns only its publication Arc. Instances sharing a source version keep
    /// the immutable source and any evaluator cache shared underneath.
    pub fn evaluate_instances(
        &mut self,
        ids: impl IntoIterator<Item = u64>,
    ) -> Result<BTreeMap<SceneNodeId, Arc<EvaluatedScene>>> {
        let mut evaluated = BTreeMap::new();
        for id in ids {
            let scene = self.evaluate(id)?;
            evaluated.insert(SceneNodeId(id), Arc::new(scene));
        }
        Ok(evaluated)
    }

    /// Evaluate only when the caller's PointVersion still names the live
    /// instance. This is the document-side fence used before a Studio frame
    /// consumes a queued evaluator result.
    pub fn evaluate_at(&mut self, id: u64, expected: PointVersion) -> Result<Arc<EvaluatedScene>> {
        if self.live.instance(id)?.version != expected {
            return Err("stale point version");
        }
        Ok(Arc::new(self.evaluate(id)?))
    }

    pub fn instance_version(&self, id: u64) -> Result<PointVersion> {
        Ok(self.live.instance(id)?.version)
    }

    /// Read source parameters without touching the evaluator or making a
    /// writable copy. The returned bytes are suitable for a before/after
    /// source-summary assertion.
    pub fn source_parameter_bytes(&self, id: u64) -> Result<Vec<u8>> {
        let points = self.assets.points(self.live.instance(id)?.version)?;
        let p = points.parameters();
        Ok(p.transforms()
            .iter()
            .chain(p.sh().iter())
            .chain(p.opacity_logits().iter())
            .flat_map(|value| value.to_ne_bytes())
            .collect())
    }

    /// Stable addresses for the immutable source planes. This is an audit
    /// helper for the zero-copy sibling-instance contract.
    pub fn source_parameter_identity(&self, id: u64) -> Result<[usize; 3]> {
        let points = self.assets.points(self.live.instance(id)?.version)?;
        let p = points.parameters();
        Ok([
            p.transforms().as_ptr() as usize,
            p.sh().as_ptr() as usize,
            p.opacity_logits().as_ptr() as usize,
        ])
    }

    pub fn target(&self, id: u64) -> Result<EditCommandTarget> {
        if self.live.world(id)?.2 {
            return Err("locked node");
        }
        Ok(EditCommandTarget {
            document_id: self.root.id,
            asset: self.live.instance(id)?.version.asset,
            instance: SceneNodeId(id),
        })
    }

    fn position(&self) -> (usize, usize, usize) {
        (
            self.history.branch,
            self.history.cursor,
            self.history.entries.len(),
        )
    }

    // A different instance or a merge is a document-level boundary. Never
    // let a single lease mutate another instance while navigating history.
    fn segment(&self, id: u64) -> (usize, Vec<&SpatialDelta>, usize) {
        let h = &self.history;
        let path = h.path(h.tips[h.branch]);
        let cursor = path.partition_point(|&v| v <= h.cursor);
        let delta = |v: usize| match &h.entries[v - 1].change {
            Change::Edit { delta, .. } if delta.target.instance.0 == id => Some(delta.as_ref()),
            _ => None,
        };
        let start = path[..cursor]
            .iter()
            .rposition(|&v| delta(v).is_none())
            .map_or(0, |i| i + 1);
        let base = if start == 0 { 0 } else { path[start - 1] };
        (
            base,
            path[start..].iter().map_while(|&v| delta(v)).collect(),
            cursor - start,
        )
    }

    /// Resume the current stack and selection under a fresh scheduler lease.
    /// The document retains the branch tree across these local interactions.
    pub fn bind(
        &self,
        id: u64,
        scheduler: &EditScheduler<(), (), ()>,
        lease: EditLease,
        frame: &EditFrame,
        gpu: &Gpu,
    ) -> Result<EditCommandHistory> {
        let mut h = EditCommandHistory::bind(scheduler, lease, frame, gpu, self.target(id)?)
            .map_err(|_| "edit lease")?;
        let (_, deltas, cursor) = self.segment(id);
        h.restore_segment(self.live.editor(id)?.clone(), &deltas, cursor)
            .map_err(|_| "edit segment")?;
        h.document_position = Some(self.position());
        h.restore_state(scheduler, frame, gpu)
            .map_err(|_| "edit publication")?;
        Ok(h)
    }

    /// Import a completed lease interaction, including its reachable redo.
    /// A stale source or failed edge leaves the entire document unchanged.
    pub fn record(&mut self, h: &EditCommandHistory) -> Result<()> {
        let id = h.target().instance.0;
        let version = self.live.instance(id)?.version;
        if self.target(id)? != h.target() || h.transaction_group().is_some() {
            return Err("unfinished or wrong edit");
        }
        let mut staged = self.clone();
        let mut skip = 0;
        if let Some(position) = h.document_position {
            if position != self.position() {
                return Err("stale document position");
            }
            let (base, segment, _) = self.segment(id);
            // Local versions above the restored range were created by this
            // lease. A new command after undo forks at the retained prefix.
            skip = h
                .records()
                .iter()
                .take_while(|r| r.version <= segment.len() as u64)
                .count();
            if !h
                .command_deltas()
                .take(skip)
                .eq(segment.into_iter().take(skip))
            {
                return Err("edit segment mismatch");
            }
            staged.checkout(self.history.branch, base)?;
            for _ in 0..skip {
                staged.redo()?;
            }
        }
        for delta in h.command_deltas().skip(skip) {
            staged.execute(Change::Edit {
                version,
                delta: Box::new(delta.clone()),
            })?;
        }
        for _ in 0..h.redo_len() {
            staged.undo()?;
        }
        let mut expected = Instance::new(version);
        expected.update(h.state());
        let mut actual = Instance::new(version);
        actual.update(staged.live.editor(id)?);
        let evaluated = h
            .state()
            .modifiers
            .clone()
            .evaluate(self.points(version)?)
            .map_err(|_| "stale edit")?;
        if expected != actual || !evaluated.matches_source(self.points(version)?) {
            return Err("stale edit state");
        }
        *self = staged;
        Ok(())
    }

    /// One committed operation on a detached, immutable publication.
    pub fn modify(&mut self, adjustment: ModifierAdjustment) -> Result<()> {
        let id = adjustment.target().instance.0;
        let version = self.live.instance(id)?.version;
        let state = self.live.editor(id)?;
        let (_, mut delta, _) =
            EditCommandHistory::prepare_modifier(state, self.points(version)?, adjustment)
                .map_err(|_| "modifier adjustment")?;
        delta.before_mode = state.application_mode;
        delta.after_mode = state.application_mode;
        self.execute(Change::Edit {
            version,
            delta: Box::new(delta),
        })
    }

    /// Commit a visibility modifier and selection clearing as one editor
    /// history record. Undo therefore restores both the modifier and the
    /// prior selection atomically.
    pub fn modify_and_select(
        &mut self,
        adjustment: ModifierAdjustment,
        before_selected: BTreeSet<StablePointId>,
        selected: BTreeSet<StablePointId>,
    ) -> Result<()> {
        let id = adjustment.target().instance.0;
        let version = self.live.instance(id)?.version;
        let state = self.live.editor(id)?;
        let (_, mut delta, _) =
            EditCommandHistory::prepare_modifier(state, self.points(version)?, adjustment)
                .map_err(|_| "modifier adjustment")?;
        delta.before_mode = state.application_mode;
        delta.after_mode = state.application_mode;
        delta.selection = id_delta(&before_selected, &selected);
        self.execute(Change::Edit {
            version,
            delta: Box::new(delta),
        })
    }

    pub fn select(&mut self, id: u64, selected: BTreeSet<StablePointId>) -> Result<()> {
        let state = self.live.editor(id)?;
        let version = self.live.instance(id)?.version;
        let mut delta = EditCommandHistory::make_delta(
            self.target(id)?,
            DeltaOperation::Selection,
            None,
            &state.modifiers,
            &state.modifiers,
            self.points(version)?,
        )
        .map_err(|_| "selection delta")?;
        delta.before_mode = state.application_mode;
        delta.after_mode = state.application_mode;
        delta.selection = id_delta(&state.selected, &selected);
        self.execute(Change::Edit {
            version,
            delta: Box::new(delta),
        })
    }

    fn scene_root_id(&self) -> u64 {
        self.root.id
    }

    fn is_virtual_root(&self, id: u64) -> bool {
        id == self.scene_root_id() && self.live.node(id).is_err()
    }

    fn stage_scene_change(
        &mut self,
        operation: SceneOperation,
        before: Scene,
        after: Scene,
    ) -> std::result::Result<(), SceneEditError> {
        let after = after.canonicalize().map_err(SceneEditError::InvalidScene)?;
        if before == after {
            return Err(SceneEditError::NoOp);
        }
        let mut next =
            LiveScene::build(after.clone(), &self.assets).map_err(SceneEditError::InvalidScene)?;
        next.maps = self.live.maps.clone();
        let change = SceneChange {
            operation,
            before,
            after,
        };
        if !change.valid() {
            return Err(SceneEditError::InvalidScene("scene delta"));
        }
        self.history.append(Change::Scene(change));
        self.live = next;
        Ok(())
    }

    pub fn rename(
        &mut self,
        id: u64,
        name: impl Into<String>,
    ) -> std::result::Result<(), SceneEditError> {
        if self.is_virtual_root(id) {
            return Err(SceneEditError::RootProtected);
        }
        let before = self.live.scene.clone();
        let mut after = before.clone();
        after.rename_node(id, name.into())?;
        self.stage_scene_change(SceneOperation::Rename, before, after)
    }

    pub fn set_visible(
        &mut self,
        id: u64,
        visible: bool,
    ) -> std::result::Result<(), SceneEditError> {
        if self.is_virtual_root(id) {
            return Err(SceneEditError::RootProtected);
        }
        let before = self.live.scene.clone();
        let mut after = before.clone();
        after.set_node_visible(id, visible)?;
        self.stage_scene_change(SceneOperation::Visibility, before, after)
    }

    pub fn set_node_visible(
        &mut self,
        id: u64,
        visible: bool,
    ) -> std::result::Result<(), SceneEditError> {
        self.set_visible(id, visible)
    }

    pub fn reparent(
        &mut self,
        id: u64,
        parent: Option<u64>,
    ) -> std::result::Result<(), SceneEditError> {
        if self.is_virtual_root(id) || parent.is_some_and(|id| self.is_virtual_root(id)) {
            return Err(SceneEditError::RootProtected);
        }
        let before = self.live.scene.clone();
        let current_parent = before
            .nodes
            .iter()
            .find(|node| node.id == id)
            .ok_or(SceneEditError::MissingNode(id))?
            .parent;
        if current_parent == parent {
            return Err(SceneEditError::NoOp);
        }
        let index = before
            .nodes
            .iter()
            .filter(|node| node.parent == parent && node.id != id)
            .position(|node| node.id > id)
            .unwrap_or_else(|| {
                before
                    .nodes
                    .iter()
                    .filter(|node| node.parent == parent && node.id != id)
                    .count()
            });
        let mut after = before.clone();
        after.reparent_node(id, parent, index)?;
        self.stage_scene_change(SceneOperation::Reparent, before, after)
    }

    pub fn reorder(&mut self, id: u64, index: usize) -> std::result::Result<(), SceneEditError> {
        if self.is_virtual_root(id) {
            return Err(SceneEditError::RootProtected);
        }
        let before = self.live.scene.clone();
        let parent = before
            .nodes
            .iter()
            .find(|node| node.id == id)
            .ok_or(SceneEditError::MissingNode(id))?
            .parent;
        let mut after = before.clone();
        after.reparent_node(id, parent, index)?;
        self.stage_scene_change(SceneOperation::Reorder, before, after)
    }

    pub fn reparent_with_index(
        &mut self,
        id: u64,
        parent: Option<u64>,
        index: usize,
    ) -> std::result::Result<(), SceneEditError> {
        if self.is_virtual_root(id) || parent.is_some_and(|id| self.is_virtual_root(id)) {
            return Err(SceneEditError::RootProtected);
        }
        let before = self.live.scene.clone();
        let mut after = before.clone();
        after.reparent_node(id, parent, index)?;
        self.stage_scene_change(SceneOperation::ReparentWithIndex, before, after)
    }

    fn execute(&mut self, change: Change) -> Result<()> {
        let mut next = self.live.clone();
        next.apply(&change, &self.assets)?;
        self.history.append(change);
        self.live = next;
        Ok(())
    }

    pub fn undo(&mut self) -> Result<bool> {
        let Some(index) = self.history.cursor.checked_sub(1) else {
            return Ok(false);
        };
        let entry = &self.history.entries[index];
        let parent = entry.parent;
        match &entry.change {
            Change::Edit { delta, .. } => {
                let mut next = self.live.clone();
                let id = delta.target.instance.0;
                replay_spatial_delta(
                    next.editors.get_mut(&id).ok_or("missing undo target")?,
                    delta,
                    false,
                )
                .map_err(|_| "undo delta")?;
                next.sync(id)?;
                self.live = next;
            }
            Change::Merge(_) => self.live = self.at(parent)?,
            Change::Scene(change) => self.live = self.scene_snapshot(&change.before)?,
        }
        self.history.cursor = parent;
        Ok(true)
    }

    pub fn redo(&mut self) -> Result<bool> {
        let mut next = self.history.tips[self.history.branch];
        if next == self.history.cursor {
            return Ok(false);
        }
        while self.history.entries[next - 1].parent != self.history.cursor {
            next = self.history.entries[next - 1].parent;
        }
        let mut live = self.live.clone();
        live.apply(&self.history.entries[next - 1].change, &self.assets)?;
        self.live = live;
        self.history.cursor = next;
        Ok(true)
    }

    fn at(&self, version: usize) -> Result<LiveScene> {
        let mut live = LiveScene::build(self.root.clone(), &self.assets)?;
        for index in self.history.path(version) {
            live.apply(&self.history.entries[index - 1].change, &self.assets)?;
        }
        Ok(live)
    }

    fn scene_snapshot(&self, scene: &Scene) -> Result<LiveScene> {
        let mut live = LiveScene::build(scene.clone(), &self.assets)?;
        live.maps = self.live.maps.clone();
        Ok(live)
    }

    pub fn checkout(&mut self, branch: usize, cursor: usize) -> Result<()> {
        let tip = *self.history.tips.get(branch).ok_or("unknown branch")?;
        if cursor != 0 && !self.history.path(tip).contains(&cursor) {
            return Err("off-branch cursor");
        }
        self.live = self.at(cursor)?;
        self.history.branch = branch;
        self.history.cursor = cursor;
        Ok(())
    }
}

impl LiveScene {
    fn apply(&mut self, change: &Change, assets: &Assets) -> Result<()> {
        match change {
            Change::Merge(m) => self.merge(m, assets),
            Change::Edit { version, delta } => {
                let id = delta.target.instance.0;
                if self.instance(id)?.version != *version
                    || self.world(id)?.2
                    || delta.target.asset != version.asset
                    || delta.target.document_id != self.scene.id
                {
                    return Err("edit target");
                }
                let points = assets.points(*version)?;
                let state = self.editor(id)?;
                let mut next = state.clone();
                let rebased_selection =
                    delta.operation != DeltaOperation::Selection && !delta.selection.is_empty();
                if rebased_selection {
                    let mut modifier_delta = delta.as_ref().clone();
                    modifier_delta.selection = Default::default();
                    replay_spatial_delta(&mut next, &modifier_delta, true)
                        .map_err(|_| "forward delta")?;
                    for id in &delta.selection.removed_ids {
                        next.selected.remove(id);
                    }
                    next.selected
                        .extend(delta.selection.added_ids.iter().copied());
                    let mut expected_before = state.clone();
                    expected_before.selected = next.selected.clone();
                    for id in &delta.selection.added_ids {
                        expected_before.selected.remove(id);
                    }
                    expected_before
                        .selected
                        .extend(delta.selection.removed_ids.iter().copied());
                    validate_delta(&expected_before, &next, delta, points)?;
                } else {
                    replay_spatial_delta(&mut next, delta, true).map_err(|_| "forward delta")?;
                    validate_delta(state, &next, delta, points)?;
                }
                self.editors.insert(id, next);
                self.sync(id)
            }
            Change::Scene(change) => {
                if !change.valid() || self.scene != change.before {
                    return Err("scene delta before");
                }
                let mut next = LiveScene::build(change.after.clone(), assets)?;
                next.maps = self.maps.clone();
                *self = next;
                Ok(())
            }
        }
    }
}

// Validate both the reversible patch and redundant observations (mask rows,
// matrices, changed attributes). In particular validate inactive branches.
fn validate_delta(
    before: &EditCommandState,
    after: &EditCommandState,
    d: &SpatialDelta,
    points: &AssetPoints,
) -> Result<()> {
    use DeltaOperation::*;
    let has_node = !matches!(d.operation, Selection | SortDefault | SetStackEnabled);
    if d.modifier.is_some() != has_node
        || d.modifier.is_some_and(|id| {
            !before
                .modifiers
                .nodes()
                .iter()
                .chain(after.modifiers.nodes())
                .any(|n| n.id == id)
        })
        || !valid_selection(points, &after.selected)
        || d.after_stack_version < d.before_stack_version
        || d.after_stack_version == u64::MAX
        || (d.operation == Selection && d.after_stack_version != d.before_stack_version)
    {
        return Err("delta identity or revision");
    }
    let transform = d.operation == Update
        && matches!(
            d.after.as_ref().map(|n| &n.modifier),
            Some(crate::Modifier::Transform(_))
        );
    if (!transform && d.after_mode != before.application_mode)
        || (transform
            && d.after_mode != 1
            && (d.after_mode != before.application_mode || !d.selection.is_empty()))
    {
        return Err("edit selection or mode");
    }
    if d.operation == SortDefault {
        let mut sorted = before.modifiers.clone();
        sorted.sort_default().map_err(|_| "sort revision")?;
        if sorted.nodes() != after.modifiers.nodes() {
            return Err("default order");
        }
    }
    let changed = before.modifiers.nodes() != after.modifiers.nodes()
        || before.modifiers.stack_enabled() != after.modifiers.stack_enabled();
    if changed && d.before_stack_version == d.after_stack_version {
        return Err("unchanged stack revision");
    }
    if matches!(d.operation, Add | Remove)
        && d.before_stack_version.checked_add(1) != Some(d.after_stack_version)
    {
        return Err("stack revision step");
    }
    let mut expected = EditCommandHistory::make_delta(
        d.target,
        d.operation,
        d.modifier,
        &before.modifiers,
        &after.modifiers,
        points,
    )
    .map_err(|_| "delta evaluation")?;
    expected.selection = id_delta(&before.selected, &after.selected);
    expected.before_mode = before.application_mode;
    expected.after_mode = after.application_mode;
    if expected.to_bytes() != d.to_bytes() {
        return Err("delta observations");
    }
    let mut reverse = after.clone();
    replay_spatial_delta(&mut reverse, d, false).map_err(|_| "inverse delta")?;
    if reverse.selected != before.selected
        || reverse.modifiers.nodes() != before.modifiers.nodes()
        || reverse.modifiers.stack_enabled() != before.modifiers.stack_enabled()
    {
        return Err("non-reversible delta");
    }
    Ok(())
}

/// Read the verified, non-owning #162 seals while the live store holds its lock.
pub fn branch_lineage(
    store: &pensieve_application::retrain::RunStore<'_>,
    run: pensieve_scene::TrainingRunId,
) -> std::result::Result<(Baseline, Lineage), crate::delivery::Error> {
    let seal = store.verify_baseline(run)?;
    let lineage = store
        .record(run)?
        .lineage
        .ok_or("missing retrain lineage")?;
    Ok((seal, lineage))
}

#[cfg(test)]
mod scene_commands_tests {
    use super::*;
    use pensieve_scene::{
        AssetId,
        modifiers::{Modifier, ModifierId, ModifierScope},
    };

    fn shared_points() -> Arc<AssetPoints> {
        let model = pensieve_engine::PackedGaussians::from_parts(
            2,
            1,
            [0.1, 0.25, 2., 1., 0., 0., 0., -2., -2., -2.].repeat(2),
            [0.4, 0.1, 0.3].repeat(2),
            vec![0.25; 2],
        )
        .unwrap();
        Arc::new(AssetPoints::fresh(AssetId(7), model).unwrap())
    }

    #[test]
    fn same_asset_instances_keep_selection_history_and_source_identity_separate() {
        let points = shared_points();
        let version = points.version();
        let mut document = Document::new(
            Scene {
                id: 7,
                nodes: vec![
                    Node::new(1, None, "Models", Kind::Group),
                    Node::new(2, Some(1), "Imports", Kind::Group),
                    Node::new(3, Some(2), "first", Kind::Instance(Instance::new(version))),
                    Node::new(4, Some(2), "second", Kind::Instance(Instance::new(version))),
                ],
                selected: Some(3),
                preview: Some(3),
                ..Default::default()
            },
            [points.clone()],
        )
        .unwrap();

        let before = document.source_parameter_bytes(3).unwrap();
        let identity = document.source_parameter_identity(3).unwrap();
        let evaluated = document.evaluate_instances([3, 4]).unwrap();
        assert_eq!(
            evaluated[&SceneNodeId(3)].source_identity(),
            evaluated[&SceneNodeId(4)].source_identity()
        );
        assert_eq!(
            evaluated[&SceneNodeId(3)].parameter_identity(),
            evaluated[&SceneNodeId(4)].parameter_identity()
        );

        document
            .select(3, [StablePointId(1)].into_iter().collect())
            .unwrap();
        document
            .select(4, [StablePointId(2)].into_iter().collect())
            .unwrap();
        assert_eq!(
            document.live().instance(3).unwrap().selected,
            [StablePointId(1)].into_iter().collect()
        );
        assert_eq!(
            document.live().instance(4).unwrap().selected,
            [StablePointId(2)].into_iter().collect()
        );
        document.reorder(4, 0).unwrap();
        assert_eq!(
            document.live().instance(3).unwrap().selected,
            [StablePointId(1)].into_iter().collect()
        );
        assert_eq!(
            document.live().instance(4).unwrap().selected,
            [StablePointId(2)].into_iter().collect()
        );
        assert_eq!(document.source_parameter_bytes(3).unwrap(), before);
        assert_eq!(document.source_parameter_identity(3).unwrap(), identity);
    }

    #[test]
    fn modify_and_select_replays_from_root_and_restores_selection_atomically() {
        let points = shared_points();
        let version = points.version();
        let mut document = Document::new(
            Scene {
                id: 100,
                nodes: vec![
                    Node::new(1, None, "Models", Kind::Group),
                    Node::new(2, Some(1), "model", Kind::Instance(Instance::new(version))),
                ],
                ..Default::default()
            },
            [points.clone()],
        )
        .unwrap();
        let before = BTreeSet::from([StablePointId(1), StablePointId(2)]);
        let target = document.target(2).unwrap();
        let mut hide = ModifierNode::new(ModifierId(1), Modifier::Hide);
        hide.scope = ModifierScope::ids(before.clone());
        document
            .modify_and_select(
                ModifierAdjustment::Add {
                    target,
                    node: hide,
                    merge_key: None,
                },
                before.clone(),
                BTreeSet::new(),
            )
            .unwrap();
        assert!(document.live().editor(2).unwrap().selected.is_empty());
        assert_eq!(
            document.live().editor(2).unwrap().modifiers.nodes().len(),
            1
        );

        let history = document.history().clone();
        let root = document.root().clone();
        let restored = Document::restore_checked(root, history, [points], |_, _| Ok(())).unwrap();
        assert_eq!(restored.live().editor(2).unwrap().selected, BTreeSet::new());
        assert_eq!(
            restored.live().editor(2).unwrap().modifiers.nodes().len(),
            1
        );

        assert!(document.undo().unwrap());
        assert_eq!(document.live().editor(2).unwrap().selected, before);
        assert!(
            document
                .live()
                .editor(2)
                .unwrap()
                .modifiers
                .nodes()
                .is_empty()
        );
        assert!(document.redo().unwrap());
        assert!(document.live().editor(2).unwrap().selected.is_empty());
        assert_eq!(
            document.live().editor(2).unwrap().modifiers.nodes().len(),
            1
        );

        document.checkout(0, 1).unwrap();
        assert!(document.live().editor(2).unwrap().selected.is_empty());
        assert_eq!(
            document.live().editor(2).unwrap().modifiers.nodes().len(),
            1
        );
        document.checkout(0, 0).unwrap();
        assert!(document.live().editor(2).unwrap().selected.is_empty());
        assert!(
            document
                .live()
                .editor(2)
                .unwrap()
                .modifiers
                .nodes()
                .is_empty()
        );
    }

    fn document() -> Document {
        Document::new(
            Scene {
                id: 100,
                nodes: vec![
                    Node::new(1, None, "A", Kind::Group),
                    Node::new(2, Some(1), "A-child", Kind::Group),
                    Node::new(3, None, "B", Kind::Group),
                    Node::new(4, Some(3), "B-child", Kind::Group),
                    Node::new(5, Some(3), "B-sibling", Kind::Group),
                ],
                ..Default::default()
            },
            [],
        )
        .unwrap()
    }

    fn ids(document: &Document) -> Vec<u64> {
        document
            .live()
            .scene()
            .nodes
            .iter()
            .map(|node| node.id)
            .collect()
    }

    #[test]
    fn names_validate_unicode_scalar_boundaries_and_root_protection() {
        let mut document = document();
        assert_eq!(
            document.rename(100, "root"),
            Err(SceneEditError::RootProtected)
        );
        assert_eq!(
            document.set_visible(100, false),
            Err(SceneEditError::RootProtected)
        );
        assert_eq!(
            document.rename(1, " \u{3000} "),
            Err(SceneEditError::InvalidName)
        );
        assert_eq!(
            document.rename(1, "🙂".repeat(129)),
            Err(SceneEditError::NameTooLong {
                chars: 129,
                max: 128
            })
        );
        document.rename(1, "中🙂".repeat(64)).unwrap();
        assert_eq!(document.history().cursor, 1);
        assert!(document.undo().unwrap());
        assert_eq!(document.live().node(1).unwrap().name, "A");
        assert!(document.redo().unwrap());
        assert_eq!(document.live().node(1).unwrap().name, "中🙂".repeat(64));
    }

    fn colliding_scene_and_node_document() -> Document {
        Document::new(
            Scene {
                id: 1,
                nodes: vec![
                    Node::new(1, None, "Node one", Kind::Group),
                    Node::new(2, None, "Node two", Kind::Group),
                    Node::new(3, Some(1), "Child", Kind::Group),
                ],
                ..Default::default()
            },
            [],
        )
        .unwrap()
    }

    #[test]
    fn scene_and_node_id_namespaces_are_distinct() {
        let mut document = colliding_scene_and_node_document();
        document.rename(1, "Renamed node").unwrap();
        document.set_visible(1, false).unwrap();
        document.reorder(1, 1).unwrap();
        document.reparent(2, Some(1)).unwrap();

        assert_eq!(document.live().node(1).unwrap().name, "Renamed node");
        assert!(!document.live().node(1).unwrap().visible);
        assert_eq!(document.live().node(2).unwrap().parent, Some(1));
        assert_eq!(
            document
                .live()
                .scene()
                .nodes
                .iter()
                .map(|node| node.id)
                .collect::<Vec<_>>(),
            [1, 2, 3]
        );
    }

    #[test]
    fn scene_changes_validate_names_and_reorder_shape() {
        let document = document();
        let before = document.root().clone();

        for name in [" \t", &"🙂".repeat(129)] {
            let mut after = before.clone();
            after.nodes[0].name = name.to_string();
            assert!(
                !SceneChange {
                    operation: SceneOperation::Rename,
                    before: before.clone(),
                    after,
                }
                .valid()
            );
        }

        let mut after = before.clone();
        after.reparent_node(5, Some(3), 0).unwrap();
        let after = after.canonicalize().unwrap();
        assert!(
            SceneChange {
                operation: SceneOperation::Reorder,
                before: before.clone(),
                after,
            }
            .valid()
        );

        let mut after = before.clone();
        after.reparent_node(2, Some(3), 0).unwrap();
        let after = after.canonicalize().unwrap();
        assert!(
            !SceneChange {
                operation: SceneOperation::Reorder,
                before,
                after,
            }
            .valid()
        );
    }

    #[test]
    fn visibility_inherits_effectively_without_mutating_children_and_is_reversible() {
        let mut document = document();
        document.set_visible(1, false).unwrap();
        assert!(!document.live().world(2).unwrap().1);
        assert!(document.live().node(2).unwrap().visible);
        assert!(document.undo().unwrap());
        assert!(document.live().world(2).unwrap().1);
        assert!(document.redo().unwrap());
        assert!(!document.live().world(2).unwrap().1);
    }

    #[test]
    fn reorder_and_cross_group_move_round_trip_exactly() {
        let mut document = document();
        let original = document.live().scene().clone();
        document.reorder(5, 0).unwrap();
        assert_eq!(ids(&document), [1, 2, 3, 5, 4]);
        document.reparent_with_index(2, Some(3), 0).unwrap();
        assert_eq!(ids(&document), [1, 3, 2, 5, 4]);
        assert!(document.undo().unwrap());
        assert_eq!(ids(&document), [1, 2, 3, 5, 4]);
        assert!(document.undo().unwrap());
        assert_eq!(*document.live().scene(), original);
        assert!(document.redo().unwrap());
        assert!(document.redo().unwrap());
        assert_eq!(ids(&document), [1, 3, 2, 5, 4]);
    }

    #[test]
    fn cycles_indices_and_no_ops_leave_history_and_state_untouched() {
        let mut document = document();
        let before = document.live().scene().clone();
        let cursor = document.history().cursor;
        assert!(matches!(
            document.reparent_with_index(1, Some(2), 0),
            Err(SceneEditError::Cycle { .. })
        ));
        assert_eq!(document.reorder(2, 0), Err(SceneEditError::NoOp));
        assert_eq!(document.rename(2, "A-child"), Err(SceneEditError::NoOp));
        assert_eq!(document.history().cursor, cursor);
        assert_eq!(*document.live().scene(), before);
    }

    #[test]
    fn legacy_zero_order_keeps_input_order_and_new_encoding_is_explicit() {
        let mut scene = Scene {
            id: 100,
            nodes: vec![
                Node::new(9, None, "nine", Kind::Group),
                Node::new(2, None, "two", Kind::Group),
            ],
            ..Default::default()
        };
        let canonical = scene.canonicalize().unwrap();
        assert_eq!(
            canonical
                .nodes
                .iter()
                .map(|node| node.id)
                .collect::<Vec<_>>(),
            [9, 2]
        );
        assert_eq!(
            canonical
                .nodes
                .iter()
                .map(|node| node.order)
                .collect::<Vec<_>>(),
            [1, 2]
        );
        scene.nodes = canonical.nodes;
        let bytes = serde_json::to_vec(&scene).unwrap();
        assert!(String::from_utf8(bytes).unwrap().contains("\"order\":1"));
    }

    #[test]
    fn legacy_json_and_malformed_scene_graphs_are_handled_closed() {
        let scene = document().root().clone();
        let mut legacy = serde_json::to_value(&scene).unwrap();
        for node in legacy["nodes"].as_array_mut().unwrap() {
            node.as_object_mut().unwrap().remove("order");
        }
        let restored: Scene = serde_json::from_value(legacy).unwrap();
        assert_eq!(
            restored
                .canonicalize()
                .unwrap()
                .nodes
                .iter()
                .map(|node| node.id)
                .collect::<Vec<_>>(),
            [1, 2, 3, 4, 5]
        );

        let mut duplicate = scene.clone();
        duplicate.nodes.push(duplicate.nodes[0].clone());
        assert_eq!(duplicate.canonicalize(), Err("duplicate scene node id"));

        let mut unknown_parent = scene.clone();
        unknown_parent.nodes[0].parent = Some(999);
        assert_eq!(unknown_parent.canonicalize(), Err("unknown scene parent"));

        let mut cycle = scene.clone();
        cycle.nodes[0].parent = Some(2);
        cycle.nodes[1].parent = Some(1);
        assert_eq!(cycle.canonicalize(), Err("scene parent cycle"));

        let mut duplicate_order = scene.clone();
        duplicate_order.nodes[0].order = 1;
        duplicate_order.nodes[2].order = 1;
        assert_eq!(
            duplicate_order.canonicalize(),
            Err("duplicate scene sibling order")
        );

        let before = document().live().scene().clone();
        let mut document = document();
        let cursor = document.history().cursor;
        assert_eq!(
            document.reparent_with_index(1, Some(999), 0),
            Err(SceneEditError::MissingNode(999))
        );
        assert_eq!(document.history().cursor, cursor);
        assert_eq!(document.live().scene(), &before);
    }

    #[test]
    fn composite_scene_commands_undo_and_redo_each_exact_snapshot() {
        let mut document = document();
        let snapshots = vec![document.live().scene().clone()];
        document.rename(1, "renamed").unwrap();
        let mut snapshots = snapshots;
        snapshots.push(document.live().scene().clone());
        document.set_visible(1, false).unwrap();
        snapshots.push(document.live().scene().clone());
        document.reorder(4, usize::MAX).unwrap();
        snapshots.push(document.live().scene().clone());
        document.reparent_with_index(2, Some(3), 0).unwrap();
        snapshots.push(document.live().scene().clone());

        for expected in snapshots[..snapshots.len() - 1].iter().rev() {
            assert!(document.undo().unwrap());
            assert_eq!(document.live().scene(), expected);
        }
        assert!(!document.undo().unwrap());
        for expected in snapshots.iter().skip(1) {
            assert!(document.redo().unwrap());
            assert_eq!(document.live().scene(), expected);
        }
        assert!(!document.redo().unwrap());
    }
}
