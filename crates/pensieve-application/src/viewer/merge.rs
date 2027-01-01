//! Multi-instance commands use the ordinary transactional history. A replay
//! stages only a node delta. Asset residency belongs to the GPU catalog.
use super::*;
use crate::{
    delivery::{self, Error},
    editing::{Command, CommandHistory, HistoryMove, HistoryRecord},
    picking::LockedInstance,
};
use pensieve_brush::BrushViewer;
use pensieve_engine::PackedGaussians;
use pensieve_gpu::{AssetPin, Holder};
use pensieve_scene::{InstanceState, Mask, MergeMap, SourcePoint, modifiers::ModifierEvaluator};
use std::any::Any;

/// Capture before evaluating so a moved or redirected input cannot be
/// silently combined with an earlier viewport publication.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MergeTarget {
    target: Target,
    state: InstanceState,
    parent: Option<SceneNodeId>,
}

pub struct MergeInput<'a> {
    pub expected: MergeTarget,
    pub locked: LockedInstance<'a>,
    pub stack: &'a ModifierEvaluator,
}

impl Viewer {
    pub fn merge_target(&self, node: SceneNodeId) -> Result<MergeTarget, AssetError> {
        let target = self.target(node)?;
        Ok(MergeTarget {
            target,
            state: *self.project().unwrap().instance(node)?,
            parent: self.node(node)?.parent,
        })
    }
}

#[derive(Clone, Debug)]
struct Instance {
    id: SceneNodeId,
    version: PointVersion,
    node: SceneNode,
    state: InstanceState,
}

#[derive(Clone, Debug)]
struct Delta {
    before: Vec<Instance>,
    after: Instance,
    selected: Option<SceneNodeId>,
    preview: Option<SceneNodeId>,
}

struct Merge {
    delta: Delta,
    pins: Vec<AssetPin>,
}

// This transient command result never enters the history.
type Change = Option<(Delta, bool)>;

impl Command<Change> for Merge {
    fn apply(&self, change: &mut Change) -> Result<(), String> {
        *change = Some((self.delta.clone(), true));
        Ok(())
    }
    fn undo(&self, change: &mut Change) -> Result<(), String> {
        *change = Some((self.delta.clone(), false));
        Ok(())
    }
    fn label(&self) -> &str {
        "Merge models"
    }
    fn payload_bytes(&self) -> usize {
        self.delta.before.capacity() * size_of::<Instance>()
            + self
                .delta
                .before
                .iter()
                .map(|i| i.node.name.capacity())
                .sum::<usize>()
            + self.delta.after.node.name.capacity()
            + self.pins.capacity() * size_of::<AssetPin>()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Viewer {
    fn commit_merge(&mut self, change: &Change) -> Result<(), Error> {
        let (delta, forward) = change.as_ref().ok_or("missing merge delta")?;
        let mut project = self.project().ok_or("missing scene")?.clone();
        let one = std::slice::from_ref(&delta.after);
        let many = delta.before.as_slice();
        let (remove, insert) = if *forward { (many, one) } else { (one, many) };
        // Replaying into a hidden group would silently change visibility.
        for instance in many {
            let mut parent = instance.node.parent;
            while let Some(group) = parent {
                if self.hidden_groups.contains(&group) {
                    return Err("hidden merge parent".into());
                }
                parent = self.node(group)?.parent;
            }
        }
        let mut generations = Vec::with_capacity(remove.len());
        for i in remove {
            if project.nodes().get(&i.id) != Some(&i.node) || project.instance(i.id)? != &i.state {
                return Err("changed merge participant".into());
            }
            let next = self
                .replacements
                .get(&i.id)
                .copied()
                .unwrap_or(0)
                .checked_add(1)
                .ok_or("reference generation exhausted")?;
            generations.push((i.id, next));
            project.remove_node(i.id)?;
        }
        let asset = delta.after.version.asset;
        if *forward {
            project.add_asset(asset, delta.after.node.name.clone())?;
        } else {
            project.remove_asset(asset)?;
        }
        for i in insert {
            project.add_node(i.id, i.node.clone())?;
            project.set_instance(i.id, i.state)?;
        }
        let (selected, preview) = if *forward {
            (Some(delta.after.id), Some(delta.after.id))
        } else {
            (delta.selected, delta.preview)
        };
        if [selected, preview]
            .into_iter()
            .flatten()
            .any(|id| !project.nodes().contains_key(&id))
        {
            return Err("missing previous selection".into());
        }
        self.edit()?.replace_scene(project)?;
        self.replacements.extend(generations);
        self.selected = selected;
        self.preview = preview;
        Ok(())
    }
}

/// Retained allocation capacities. The entry buffer includes spare slots.
/// Pins borrow existing catalog tokens and need no additional allocation.
#[derive(Default, Clone, Copy, Debug, Eq, PartialEq)]
pub struct MergeStorage {
    pub entries: usize,
    pub spare: usize,
    pub commands: usize,
    pub labels: usize,
    pub nested: usize,
}

impl MergeStorage {
    pub fn bytes(self) -> usize {
        self.entries + self.spare + self.commands + self.labels + self.nested
    }
}

pub struct MergeHistory {
    owner: Arc<()>,
    history: CommandHistory<Change>,
}

impl MergeHistory {
    pub fn new(viewer: &Viewer) -> Self {
        Self {
            owner: viewer.identity.clone(),
            history: CommandHistory::new(),
        }
    }
    pub fn cursor(&self) -> usize {
        self.history.cursor()
    }
    pub fn can_undo(&self) -> bool {
        self.history.undo_len() > 0
    }
    pub fn can_redo(&self) -> bool {
        self.history.redo_len() > 0
    }
    pub fn records(&self) -> Vec<HistoryRecord> {
        self.history.records()
    }
    pub fn next_version(&self) -> u64 {
        self.history.next_version()
    }
    /// Diagnostic fingerprint covers the full live delta and redo branch,
    /// without reading or retaining any source payload.
    pub fn digest(&self) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        hash.update(self.cursor().to_le_bytes());
        hash.update(self.next_version().to_le_bytes());
        hash.update(self.history.generation().to_le_bytes());
        for (cmd, record) in self.history.commands() {
            let delta = &cmd.as_any().downcast_ref::<Merge>().unwrap().delta;
            hash.update(format!("{record:?}{delta:?}"));
        }
        hash.finalize().into()
    }

    pub fn storage(&self) -> MergeStorage {
        let mut bytes = MergeStorage {
            entries: self.history.entry_bytes(),
            spare: self.history.entry_capacity_bytes() - self.history.entry_bytes(),
            ..Default::default()
        };
        for (cmd, record) in self.history.commands() {
            bytes.commands += std::mem::size_of_val(cmd);
            bytes.labels += record.label.capacity();
            bytes.nested += cmd.payload_bytes();
        }
        bytes
    }

    fn check(&self, v: &mut Viewer) -> Result<(), Error> {
        if !Arc::ptr_eq(&self.owner, &v.identity) {
            return Err("wrong merge document".into());
        }
        v.edit()?;
        Ok(())
    }

    pub fn undo(&mut self, v: &mut Viewer) -> Result<bool, Error> {
        self.check(v)?;
        Ok(self
            .history
            .navigate(&mut None, HistoryMove::Undo, |c| v.commit_merge(c))?
            .is_some())
    }

    pub fn redo(&mut self, v: &mut Viewer) -> Result<bool, Error> {
        self.check(v)?;
        Ok(self
            .history
            .navigate(&mut None, HistoryMove::Redo, |c| v.commit_merge(c))?
            .is_some())
    }

    /// Consume current locked publications in node order. Each source is
    /// pinned once per record, even when several instances share it.
    pub fn execute(
        &mut self,
        v: &mut Viewer,
        brush: &BrushViewer,
        asset: AssetId,
        inputs: &[MergeInput<'_>],
    ) -> Result<PointVersion, Error> {
        self.check(v)?;
        if inputs.len() < 2 {
            return Err("merge requires at least two instances".into());
        }
        if v.versions.contains_key(&asset) || v.gpu.asset_status(asset).is_ok() {
            return Err(AssetError::Duplicate(asset).into());
        }
        let next = v.advance()?;
        let id = SceneNodeId(v.next_node);
        let visible: BTreeSet<_> = v
            .rows()
            .into_iter()
            .filter(|r| r.effective)
            .map(|r| r.id)
            .collect();
        let mut ordered = BTreeMap::new();
        let mut versions = BTreeMap::new();
        let mut before = Vec::with_capacity(inputs.len());
        let mut count = 0usize;
        let mut k = 0;
        let mut retired = v.last_merged;
        for input in inputs {
            let source = input.locked.input();
            let node = source.node;
            if !visible.contains(&node)
                || v.merge_target(node)? != input.expected
                || input.expected.target.expected != source.version
                || ordered.insert(node, input).is_some()
            {
                return Err("stale, hidden or duplicate merge participant".into());
            }
            input.locked.validate_publication(v.gpu())?;
            let host = v.resolve(source.version)?;
            if !std::ptr::eq(source.points, host.points()) {
                return Err("wrong locked asset".into());
            }
            let scene = input
                .locked
                .evaluated()
                .ok_or("missing evaluated merge input")?;
            input.stack.validate_result(source.points, scene)?;
            versions.insert(source.version.asset, source.version);
            retired = retired.max(source.points.last_issued());
            k = k.max(scene.parameters().sh_count());
            count = count
                .checked_add(visible_rows(scene, source.points).count())
                .ok_or("merge overflow")?;
        }
        if count == 0 || count > u32::MAX as usize {
            return Err("invalid visible point count".into());
        }
        let last = retired
            .checked_add(count as u64)
            .ok_or("merged IDs exhausted")?;
        let store = brush.assets(v.gpu());
        // Bound the gather, row index, map and SH promotion scratch. Actual
        // resident storage is admitted separately by the upload path.
        let _scratch = store.cpu_ledger().reserve_kind(
            pensieve_gpu::AllocationKind::SaveStaging,
            count as u64 * (96 + 8 * (11 + 3 * k as u64)),
        )?;
        let mut rows = Vec::with_capacity(count);
        let mut upload = store.begin(asset, count, k, count)?;
        for (node, input) in ordered {
            let source = input.locked.input();
            let state = input.expected.state;
            before.push(Instance {
                id: node,
                version: source.version,
                node: v.node(node)?.clone(),
                state,
            });
            let scene = input.locked.evaluated().unwrap();
            let mut indices: Vec<_> = visible_rows(scene, source.points).collect();
            if indices.is_empty() {
                continue;
            }
            indices.sort_unstable_by_key(|&row| scene.ids()[row]);
            let host = v.resolve(source.version)?;
            for &row in &indices {
                let stable = scene.ids()[row];
                let key = host
                    .merge_map()
                    .map_or((node, stable), |m| m.depth_key(node, row, stable));
                rows.push((
                    SourcePoint {
                        instance: node,
                        asset: source.version.asset,
                        stable,
                    },
                    key,
                ));
            }
            let mut model = delivery::gather(scene, &indices)?;
            state.bake_instance(&mut model)?;
            delivery::validate_model(&model)?;
            upload.write(&promote(model, k)?, || {})?;
        }
        let map = MergeMap::new(id, retired, rows).map_err(AssetError::Points)?;
        let sources = versions.into_values().collect::<Vec<_>>();
        let mut pins = Vec::with_capacity(sources.len() + 1);
        for &source in &sources {
            pins.push(v.resolve(source)?.pin(Holder::History)?);
        }
        let version = upload.finish_merged(map)?.publish()?;
        let commit = || -> Result<(), Error> {
            let record = Version::new(v.gpu(), version, None, Origin::Merge { sources })?;
            pins.push(
                v.gpu
                    .asset_store()
                    .get(asset)
                    .ok_or(AssetError::Missing(asset))?
                    .pin(Holder::History)?,
            );
            let after = Instance {
                id,
                version,
                state: Default::default(),
                node: SceneNode {
                    name: format!("Merged {}", asset.0),
                    kind: NodeKind::Instance(asset),
                    parent: Some(ROOT),
                },
            };
            let delta = Delta {
                before,
                after,
                selected: v.selected,
                preview: v.preview,
            };
            self.history.execute_boxed_with(
                &mut None,
                Box::new(Merge { delta, pins }),
                |a, b| a.coalesce(b),
                |c| v.commit_merge(c),
            )?;
            v.versions.insert(asset, record);
            v.next_node = next;
            v.last_merged = last;
            Ok(())
        };
        if let Err(e) = commit() {
            v.gpu.release_asset(asset)?;
            return Err(e);
        }
        Ok(version)
    }
}

fn visible_rows<'a>(
    scene: &'a EvaluatedScene,
    points: &'a pensieve_scene::AssetPoints,
) -> impl Iterator<Item = usize> + 'a {
    (0..scene.ids().len()).filter(|&row| {
        scene.is_visible(row) && points.masks().get(Mask::Visibility, row) == Ok(true)
    })
}

fn promote(model: PackedGaussians, k: usize) -> Result<PackedGaussians, Error> {
    if model.sh_count() == k {
        return Ok(model);
    }
    let mut sh = vec![0.; model.len() * k * 3];
    for (src, dest) in model
        .sh()
        .chunks_exact(model.sh_count() * 3)
        .zip(sh.chunks_exact_mut(k * 3))
    {
        dest[..src.len()].copy_from_slice(src);
    }
    let (transforms, _, opacity) = model.into_parts();
    PackedGaussians::from_parts(opacity.len(), k, transforms, sh, opacity)
        .map_err(|e| format!("SH promotion failed: {e:?}").into())
}
