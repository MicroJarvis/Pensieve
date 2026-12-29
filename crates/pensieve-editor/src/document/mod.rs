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
};
pub use scene::{Calibration, Instance, Kind, LiveScene, Node, Scene};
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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Change {
    Edit {
        version: PointVersion,
        delta: Box<SpatialDelta>,
    },
    Merge(Merge),
}

impl Change {
    pub fn versions(&self) -> BTreeSet<PointVersion> {
        match self {
            Self::Edit { version, .. } => BTreeSet::from([*version]),
            Self::Merge(m) => m.inputs.iter().map(|i| i.1).chain([m.output]).collect(),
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
        Ok(())
    }

    fn path(&self, mut tip: usize) -> Vec<usize> {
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
                replay_spatial_delta(&mut next, delta, true).map_err(|_| "forward delta")?;
                validate_delta(state, &next, delta, points)?;
                self.editors.insert(id, next);
                self.sync(id)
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
    if (!transform
        && (d.after_mode != before.application_mode
            || (d.operation != Selection && !d.selection.is_empty())))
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
