//! Lock-bound editor commands over the real modifier and selection state.
//!
//! The generic history lives in application. This module supplies the normal
//! editor entry point that binds it to a #138 edit lease and a concrete scene
//! instance. Every mutation first reacquires the same `LockedInstance`, then
//! stages the GPU selection and only publishes the command history after all
//! target and snapshot checks have passed.

use crate::{
    Modifier, ModifierError, ModifierEvaluator, ModifierId, ModifierNode, Transform,
    selection::SelectionSet,
    spatial_delta::{
        DeltaOperation, MaskDelta, ModifierNodeSnapshot, ScopeDelta, SpatialDelta, TransformDelta,
        transform_matrix,
    },
};
use pensieve_application::{
    editing::{
        CoalesceResult, Command, CommandHistory, EditError, EditFrame, EditLease, EditScheduler,
        EditSnapshot, HistoryError, HistoryMove, HistoryRecord,
    },
    picking::LockedInstance,
};
use pensieve_gpu::Gpu;
use pensieve_scene::{AssetId, SceneNodeId, StablePointId, modifiers::ModifierScope};
use std::{
    any::Any,
    collections::BTreeSet,
    fmt,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

/// The document and concrete scene instance an editor history may mutate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EditCommandTarget {
    pub document_id: u64,
    pub asset: AssetId,
    pub instance: SceneNodeId,
}

/// One continuous Transform adjustment submitted through the bound editor
/// entry. The selected IDs are resolved against the same lock frame.
#[derive(Clone, Debug)]
pub struct TransformAdjustment {
    pub target: EditCommandTarget,
    pub modifier: ModifierId,
    pub transform: Transform,
    pub selected: Vec<StablePointId>,
    pub merge_key: Option<u64>,
}

/// A mutation of one modifier-stack entry. All variants use the same locked
/// editor entry as TransformAdjustment and therefore share its admission gate.
#[derive(Clone, Debug)]
pub enum ModifierAdjustment {
    Add {
        target: EditCommandTarget,
        node: ModifierNode,
        merge_key: Option<u64>,
    },
    Update {
        target: EditCommandTarget,
        modifier: ModifierId,
        value: Modifier,
        merge_key: Option<u64>,
    },
    Remove {
        target: EditCommandTarget,
        modifier: ModifierId,
        merge_key: Option<u64>,
    },
    SetEnabled {
        target: EditCommandTarget,
        modifier: ModifierId,
        enabled: bool,
        merge_key: Option<u64>,
    },
    SetScope {
        target: EditCommandTarget,
        modifier: ModifierId,
        scope: ModifierScope,
        merge_key: Option<u64>,
    },
    Reorder {
        target: EditCommandTarget,
        modifier: ModifierId,
        index: usize,
        merge_key: Option<u64>,
    },
    SetStackEnabled {
        target: EditCommandTarget,
        enabled: bool,
        merge_key: Option<u64>,
    },
}

impl ModifierAdjustment {
    fn target(&self) -> EditCommandTarget {
        match self {
            Self::Add { target, .. }
            | Self::Update { target, .. }
            | Self::Remove { target, .. }
            | Self::SetEnabled { target, .. }
            | Self::SetScope { target, .. }
            | Self::Reorder { target, .. }
            | Self::SetStackEnabled { target, .. } => *target,
        }
    }

    fn key(&self) -> Option<u64> {
        match self {
            Self::Add { merge_key, .. }
            | Self::Update { merge_key, .. }
            | Self::Remove { merge_key, .. }
            | Self::SetEnabled { merge_key, .. }
            | Self::SetScope { merge_key, .. }
            | Self::Reorder { merge_key, .. }
            | Self::SetStackEnabled { merge_key, .. } => *merge_key,
        }
    }
}

/// Observable editor state carried by each transactional command.
#[derive(Clone, Debug)]
pub struct EditCommandState {
    pub modifiers: ModifierEvaluator,
    pub selected: BTreeSet<StablePointId>,
    pub application_mode: u8,
}

#[derive(Debug)]
pub enum EditCommandError {
    Lock(EditError),
    History(HistoryError),
    Modifier(ModifierError),
    Selection(String),
    WrongTarget,
}

impl fmt::Display for EditCommandError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lock(error) => write!(f, "editor command lock rejected: {error}"),
            Self::History(error) => write!(f, "editor command history failed: {error}"),
            Self::Modifier(error) => write!(f, "editor modifier rejected: {error}"),
            Self::Selection(error) => write!(f, "editor selection rejected: {error}"),
            Self::WrongTarget => {
                f.write_str("editor command target does not match the bound instance")
            }
        }
    }
}

impl std::error::Error for EditCommandError {}

impl From<EditError> for EditCommandError {
    fn from(error: EditError) -> Self {
        Self::Lock(error)
    }
}

impl From<HistoryError> for EditCommandError {
    fn from(error: HistoryError) -> Self {
        Self::History(error)
    }
}

impl From<ModifierError> for EditCommandError {
    fn from(error: ModifierError) -> Self {
        Self::Modifier(error)
    }
}

struct EditorCommand {
    #[cfg(test)]
    before: EditCommandState,
    #[cfg(test)]
    after: EditCommandState,
    key: Option<u64>,
    label: &'static str,
    failures: FailurePlan,
    delta: SpatialDelta,
}

#[derive(Clone, Default)]
struct FailurePlan {
    apply: Option<Arc<AtomicBool>>,
    merge: Option<Arc<AtomicBool>>,
    undo: Option<Arc<AtomicBool>>,
    redo: Option<Arc<AtomicBool>>,
}

impl FailurePlan {
    fn take(slot: &Option<Arc<AtomicBool>>) -> bool {
        slot.as_ref()
            .is_some_and(|flag| flag.swap(false, Ordering::SeqCst))
    }
}

impl Command<EditCommandState> for EditorCommand {
    fn apply(&self, state: &mut EditCommandState) -> Result<(), String> {
        #[cfg(test)]
        {
            *state = self.after.clone();
        }
        #[cfg(not(test))]
        apply_delta(state, &self.delta, true)?;
        if FailurePlan::take(&self.failures.apply) {
            state.application_mode = 0xa1;
            return Err("injected editor apply failure".into());
        }
        Ok(())
    }

    fn undo(&self, state: &mut EditCommandState) -> Result<(), String> {
        #[cfg(test)]
        {
            *state = self.before.clone();
        }
        #[cfg(not(test))]
        apply_delta(state, &self.delta, false)?;
        if FailurePlan::take(&self.failures.undo) {
            state.application_mode = 0xa2;
            return Err("injected editor undo failure".into());
        }
        Ok(())
    }

    fn redo(&self, state: &mut EditCommandState) -> Result<(), String> {
        #[cfg(test)]
        {
            *state = self.after.clone();
        }
        #[cfg(not(test))]
        apply_delta(state, &self.delta, true)?;
        if FailurePlan::take(&self.failures.redo) {
            state.application_mode = 0xa3;
            return Err("injected editor redo failure".into());
        }
        Ok(())
    }

    fn merge_key(&self) -> Option<u64> {
        self.key
    }

    fn label(&self) -> &str {
        self.label
    }

    fn payload_bytes(&self) -> usize {
        self.delta.encoded_len()
    }

    fn coalesce(&self, next: &dyn Command<EditCommandState>) -> CoalesceResult<EditCommandState> {
        let Some(next) = next.as_any().downcast_ref::<Self>() else {
            return CoalesceResult::NotApplicable;
        };
        // The delta owns the identity: None denotes the stack, Some(0) a real node.
        let Some(delta) = self.delta.coalesce(&next.delta) else {
            return CoalesceResult::NotApplicable;
        };
        if FailurePlan::take(&next.failures.merge) {
            return CoalesceResult::Failed("injected editor merge failure".into());
        }
        CoalesceResult::Merged(Box::new(Self {
            #[cfg(test)]
            before: self.before.clone(),
            #[cfg(test)]
            after: next.after.clone(),
            key: self.key,
            label: self.label,
            failures: next.failures.clone(),
            delta,
        }))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// A concrete command-history facade for one document/asset instance.
pub struct EditCommandHistory {
    target: EditCommandTarget,
    snapshot: EditSnapshot,
    history: CommandHistory<EditCommandState>,
    state: EditCommandState,
    selection: SelectionSet,
    deltas: Vec<SpatialDelta>,
}

impl EditCommandHistory {
    /// Bind a new history to the scheduler's currently locked snapshot.
    /// `pick_instance` is the sole admission gate, so released, stale, or
    /// non-editing leases fail before stack or GPU selection allocation.
    pub fn bind<T, A, S>(
        scheduler: &EditScheduler<T, A, S>,
        lease: EditLease,
        frame: &EditFrame,
        gpu: &Gpu,
        target: EditCommandTarget,
    ) -> Result<Self, EditCommandError>
    where
        A: Clone + Default,
        S: Clone + Default,
    {
        let source = Self::validate_scheduler_target(scheduler, lease, frame, target)?;
        let snapshot = source
            .input()
            .points
            .snapshot_at(frame.snapshot.point_version)
            .map_err(EditError::Points)?;
        let state = EditCommandState {
            modifiers: ModifierEvaluator::from_snapshot(snapshot),
            selected: BTreeSet::new(),
            application_mode: 0,
        };
        let mut selection = SelectionSet::default();
        selection
            .replace_ids(gpu, &source, std::iter::empty())
            .map_err(|error| EditCommandError::Selection(error.to_string()))?;
        Ok(Self {
            target,
            snapshot: frame.snapshot.clone(),
            history: CommandHistory::new(),
            state,
            selection,
            deltas: Vec::new(),
        })
    }

    pub fn target(&self) -> EditCommandTarget {
        self.target
    }

    pub fn state(&self) -> &EditCommandState {
        &self.state
    }

    pub fn selection(&self) -> &SelectionSet {
        &self.selection
    }

    pub fn records(&self) -> Vec<HistoryRecord> {
        self.history.records()
    }

    /// Sparse payloads in the same order as `records()`.
    pub fn deltas(&self) -> &[SpatialDelta] {
        &self.deltas
    }

    pub fn delta_bytes(&self) -> usize {
        self.deltas.iter().map(SpatialDelta::encoded_len).sum()
    }

    pub fn current_version(&self) -> u64 {
        self.history.current_version()
    }

    pub fn next_version(&self) -> u64 {
        self.history.next_version()
    }

    pub fn generation(&self) -> u64 {
        self.history.generation()
    }

    pub fn transaction_group(&self) -> Option<u64> {
        self.history.transaction_group()
    }

    pub fn cursor(&self) -> usize {
        self.history.cursor()
    }

    pub fn valid_versions(&self) -> Vec<u64> {
        self.history.valid_versions()
    }

    pub fn undo_len(&self) -> usize {
        self.history.undo_len()
    }

    pub fn redo_len(&self) -> usize {
        self.history.redo_len()
    }

    pub fn begin_transaction<T, A, S>(
        &mut self,
        scheduler: &EditScheduler<T, A, S>,
        lease: EditLease,
        frame: &EditFrame,
        target: EditCommandTarget,
        group: u64,
    ) -> Result<(), EditCommandError>
    where
        A: Clone + Default,
        S: Clone + Default,
    {
        self.validate_target(scheduler, lease, frame, target)?;
        self.history.begin_transaction(group)?;
        Ok(())
    }

    pub fn end_transaction<T, A, S>(
        &mut self,
        scheduler: &EditScheduler<T, A, S>,
        lease: EditLease,
        frame: &EditFrame,
        target: EditCommandTarget,
    ) -> Result<(), EditCommandError>
    where
        A: Clone + Default,
        S: Clone + Default,
    {
        self.validate_target(scheduler, lease, frame, target)?;
        self.history.end_transaction()?;
        Ok(())
    }

    /// Apply a real #152 Transform through the #151 modifier stack. Repeated
    /// calls with the same modifier and interaction key coalesce into one
    /// command. Selection is staged against the same locked instance.
    pub fn execute_transform<T, A, S>(
        &mut self,
        scheduler: &EditScheduler<T, A, S>,
        lease: EditLease,
        frame: &EditFrame,
        gpu: &Gpu,
        adjustment: TransformAdjustment,
    ) -> Result<u64, EditCommandError>
    where
        A: Clone + Default,
        S: Clone + Default,
    {
        let source = self.validate_target(scheduler, lease, frame, adjustment.target)?;
        let selected: BTreeSet<_> = adjustment.selected.into_iter().collect();
        let mut after = self.state.clone();
        let node = ModifierNode::new(
            adjustment.modifier,
            Modifier::Transform(adjustment.transform),
        );
        if after
            .modifiers
            .nodes()
            .iter()
            .any(|entry| entry.id == adjustment.modifier)
        {
            after
                .modifiers
                .set_modifier(adjustment.modifier, node.modifier.clone())?;
        } else {
            after.modifiers.add(node)?;
        }
        after.selected = selected;
        after.application_mode = 1;
        let delta = Self::make_delta(
            adjustment.target,
            DeltaOperation::Update,
            Some(adjustment.modifier),
            &self.state.modifiers,
            &after.modifiers,
            &source,
        )?;
        let staged_selection =
            Self::stage_selection(&self.selection, gpu, &source, &after.selected)?;
        self.execute_state(
            after,
            staged_selection,
            adjustment.merge_key,
            "transform",
            delta,
        )
    }

    /// Execute an add, update, remove, scope, enable, reorder, or stack-enable
    /// operation through the same locked history entry.
    pub fn execute_modifier<T, A, S>(
        &mut self,
        scheduler: &EditScheduler<T, A, S>,
        lease: EditLease,
        frame: &EditFrame,
        gpu: &Gpu,
        adjustment: ModifierAdjustment,
    ) -> Result<u64, EditCommandError>
    where
        A: Clone + Default,
        S: Clone + Default,
    {
        let target = adjustment.target();
        let merge_key = adjustment.key();
        let source = self.validate_target(scheduler, lease, frame, target)?;
        let mut after = self.state.clone();
        let (modifier, operation, label) = match adjustment {
            ModifierAdjustment::Add { node, .. } => {
                let modifier = node.id;
                after.modifiers.add(node)?;
                (Some(modifier), DeltaOperation::Add, "modifier-add")
            }
            ModifierAdjustment::Update {
                modifier, value, ..
            } => {
                after.modifiers.set_modifier(modifier, value)?;
                (Some(modifier), DeltaOperation::Update, "modifier-update")
            }
            ModifierAdjustment::Remove { modifier, .. } => {
                after.modifiers.remove(modifier)?;
                (Some(modifier), DeltaOperation::Remove, "modifier-remove")
            }
            ModifierAdjustment::SetEnabled {
                modifier, enabled, ..
            } => {
                after.modifiers.set_enabled(modifier, enabled)?;
                (
                    Some(modifier),
                    DeltaOperation::SetEnabled,
                    "modifier-enabled",
                )
            }
            ModifierAdjustment::SetScope {
                modifier, scope, ..
            } => {
                after.modifiers.set_scope(modifier, scope)?;
                (Some(modifier), DeltaOperation::SetScope, "modifier-scope")
            }
            ModifierAdjustment::Reorder {
                modifier, index, ..
            } => {
                after.modifiers.reorder(modifier, index)?;
                (Some(modifier), DeltaOperation::Reorder, "modifier-reorder")
            }
            ModifierAdjustment::SetStackEnabled { enabled, .. } => {
                after.modifiers.set_stack_enabled(enabled)?;
                (None, DeltaOperation::SetStackEnabled, "stack-enabled")
            }
        };
        let delta = Self::make_delta(
            target,
            operation,
            modifier,
            &self.state.modifiers,
            &after.modifiers,
            &source,
        )?;
        let staged_selection =
            Self::stage_selection(&self.selection, gpu, &source, &after.selected)?;
        self.execute_state(after, staged_selection, merge_key, label, delta)
    }

    fn execute_state(
        &mut self,
        after: EditCommandState,
        staged_selection: SelectionSet,
        key: Option<u64>,
        label: &'static str,
        delta: SpatialDelta,
    ) -> Result<u64, EditCommandError> {
        let cursor = self.history.cursor();
        let at_tip = cursor == self.history.len();
        let mut delta = delta;
        delta.selection = id_delta(&self.state.selected, &after.selected);
        delta.before_mode = self.state.application_mode;
        delta.after_mode = after.application_mode;
        let command = EditorCommand {
            #[cfg(test)]
            before: self.state.clone(),
            #[cfg(test)]
            after: after.clone(),
            key,
            label,
            failures: FailurePlan::default(),
            delta: delta.clone(),
        };
        let version = self.history.execute(&mut self.state, command)?;
        // Replacing the last redo entry also leaves the total length unchanged.
        // Only an uninterrupted merge at the tip keeps the old cursor and length.
        if at_tip && self.history.len() == cursor {
            let last = &mut self.deltas[cursor - 1];
            *last = last
                .coalesce(&delta)
                .expect("history merged these same deltas");
        } else {
            self.deltas.truncate(cursor);
            self.deltas.push(delta);
        }
        self.selection = staged_selection;
        Ok(version)
    }

    pub fn undo<T, A, S>(
        &mut self,
        scheduler: &EditScheduler<T, A, S>,
        lease: EditLease,
        frame: &EditFrame,
        gpu: &Gpu,
        target: EditCommandTarget,
    ) -> Result<bool, EditCommandError>
    where
        A: Clone + Default,
        S: Clone + Default,
    {
        let source = self.validate_target(scheduler, lease, frame, target)?;
        self.navigate(gpu, &source, HistoryMove::Undo)
    }

    pub fn redo<T, A, S>(
        &mut self,
        scheduler: &EditScheduler<T, A, S>,
        lease: EditLease,
        frame: &EditFrame,
        gpu: &Gpu,
        target: EditCommandTarget,
    ) -> Result<bool, EditCommandError>
    where
        A: Clone + Default,
        S: Clone + Default,
    {
        let source = self.validate_target(scheduler, lease, frame, target)?;
        self.navigate(gpu, &source, HistoryMove::Redo)
    }

    pub fn seek<T, A, S>(
        &mut self,
        scheduler: &EditScheduler<T, A, S>,
        lease: EditLease,
        frame: &EditFrame,
        gpu: &Gpu,
        target: EditCommandTarget,
        version: u64,
    ) -> Result<(), EditCommandError>
    where
        A: Clone + Default,
        S: Clone + Default,
    {
        let source = self.validate_target(scheduler, lease, frame, target)?;
        self.navigate(gpu, &source, HistoryMove::Seek(version))
            .map(|_| ())
    }

    pub fn checkout<T, A, S>(
        &mut self,
        scheduler: &EditScheduler<T, A, S>,
        lease: EditLease,
        frame: &EditFrame,
        gpu: &Gpu,
        target: EditCommandTarget,
        version: u64,
    ) -> Result<(), EditCommandError>
    where
        A: Clone + Default,
        S: Clone + Default,
    {
        self.seek(scheduler, lease, frame, gpu, target, version)
    }

    fn validate_target<'a, T, A, S>(
        &self,
        scheduler: &'a EditScheduler<T, A, S>,
        lease: EditLease,
        frame: &'a EditFrame,
        target: EditCommandTarget,
    ) -> Result<LockedInstance<'a>, EditCommandError>
    where
        A: Clone + Default,
        S: Clone + Default,
    {
        if frame.snapshot != self.snapshot {
            return Err(EditError::SnapshotChanged.into());
        }
        if target != self.target {
            return Err(EditCommandError::WrongTarget);
        }
        Self::validate_scheduler_target(scheduler, lease, frame, target)
    }

    fn validate_scheduler_target<'a, T, A, S>(
        scheduler: &'a EditScheduler<T, A, S>,
        lease: EditLease,
        frame: &'a EditFrame,
        target: EditCommandTarget,
    ) -> Result<LockedInstance<'a>, EditCommandError>
    where
        A: Clone + Default,
        S: Clone + Default,
    {
        if target.asset != frame.snapshot.point_version.asset {
            return Err(EditCommandError::WrongTarget);
        }
        let source = scheduler.pick_instance(lease, frame, target.instance)?;
        if source.input().version.asset != target.asset {
            return Err(EditCommandError::WrongTarget);
        }
        Ok(source)
    }

    fn navigate(
        &mut self,
        gpu: &Gpu,
        source: &LockedInstance<'_>,
        movement: HistoryMove,
    ) -> Result<bool, EditCommandError> {
        let staged = self.history.navigate(&mut self.state, movement, |state| {
            Self::stage_selection(&self.selection, gpu, source, &state.selected)
        })?;
        let Some(selection) = staged else {
            return Ok(false);
        };
        self.selection = selection;
        Ok(true)
    }

    fn make_delta(
        target: EditCommandTarget,
        operation: DeltaOperation,
        modifier: Option<ModifierId>,
        before: &ModifierEvaluator,
        after: &ModifierEvaluator,
        source: &LockedInstance<'_>,
    ) -> Result<SpatialDelta, EditCommandError> {
        let before_index =
            modifier.and_then(|id| before.nodes().iter().position(|node| node.id == id));
        let after_index =
            modifier.and_then(|id| after.nodes().iter().position(|node| node.id == id));
        let before_node = modifier.and_then(|id| before.nodes().iter().find(|node| node.id == id));
        let after_node = modifier.and_then(|id| after.nodes().iter().find(|node| node.id == id));
        let before_transform = before_node.and_then(node_transform);
        let after_transform = after_node.and_then(node_transform);
        let transform = match (before_transform, after_transform) {
            (Some(before), Some(after)) => Some(TransformDelta {
                before,
                after,
                before_matrix: transform_matrix(before),
                after_matrix: transform_matrix(after),
            }),
            (None, Some(after)) => {
                let before = Transform::default();
                Some(TransformDelta {
                    before,
                    after,
                    before_matrix: transform_matrix(before),
                    after_matrix: transform_matrix(after),
                })
            }
            (Some(before), None) => {
                let after = Transform::default();
                Some(TransformDelta {
                    before,
                    after,
                    before_matrix: transform_matrix(before),
                    after_matrix: transform_matrix(after),
                })
            }
            (None, None) => None,
        };
        let before_scene = before
            .clone()
            .evaluate(source.input().points)
            .map_err(EditCommandError::Modifier)?;
        let after_scene = after
            .clone()
            .evaluate(source.input().points)
            .map_err(EditCommandError::Modifier)?;
        let before_visible = visible_ids(&before_scene)?;
        let after_visible = visible_ids(&after_scene)?;
        let added_ids = after_visible
            .difference(&before_visible)
            .copied()
            .collect::<Vec<_>>();
        let removed_ids = before_visible
            .difference(&after_visible)
            .copied()
            .collect::<Vec<_>>();
        let changed_ids = added_ids
            .iter()
            .chain(&removed_ids)
            .copied()
            .collect::<BTreeSet<_>>();
        let before_positions = positions(&before_scene, &changed_ids);
        let after_positions = positions(&after_scene, &changed_ids);
        Ok(SpatialDelta {
            target,
            operation,
            modifier,
            before: before_node.map(ModifierNodeSnapshot::from_node),
            after: after_node.map(ModifierNodeSnapshot::from_node),
            scope: ScopeDelta::between(
                before_node.map(|node| &node.scope),
                after_node.map(|node| &node.scope),
            ),
            before_index,
            after_index,
            transform,
            mask: MaskDelta {
                added_ids,
                removed_ids,
                before_positions,
                after_positions,
            },
            selection: MaskDelta::default(),
            before_stack_enabled: before.stack_enabled(),
            after_stack_enabled: after.stack_enabled(),
            before_stack_version: before.stack_version(),
            after_stack_version: after.stack_version(),
            before_mode: 0,
            after_mode: 0,
        })
    }

    fn stage_selection(
        selection: &SelectionSet,
        gpu: &Gpu,
        source: &LockedInstance<'_>,
        selected: &BTreeSet<StablePointId>,
    ) -> Result<SelectionSet, EditCommandError> {
        let mut staged = selection.clone();
        staged
            .replace_ids(gpu, source, selected.iter().copied())
            .map_err(|error| EditCommandError::Selection(error.to_string()))?;
        Ok(staged)
    }
}

fn id_delta(before: &BTreeSet<StablePointId>, after: &BTreeSet<StablePointId>) -> MaskDelta {
    MaskDelta {
        added_ids: after.difference(before).copied().collect(),
        removed_ids: before.difference(after).copied().collect(),
        ..MaskDelta::default()
    }
}

#[cfg(not(test))]
fn apply_ids(
    selected: &mut BTreeSet<StablePointId>,
    delta: &MaskDelta,
    forward: bool,
) -> Result<(), String> {
    let (added, removed) = if forward {
        (&delta.added_ids, &delta.removed_ids)
    } else {
        (&delta.removed_ids, &delta.added_ids)
    };
    for id in removed {
        if !selected.remove(id) {
            return Err(format!("selection ID {id:?} was not present during replay"));
        }
    }
    for id in added {
        if !selected.insert(*id) {
            return Err(format!(
                "selection ID {id:?} was already present during replay"
            ));
        }
    }
    Ok(())
}

#[cfg(not(test))]
fn node_from(
    snapshot: &ModifierNodeSnapshot,
    scope: &ScopeDelta,
    forward: bool,
) -> Result<ModifierNode, String> {
    let scope = match scope {
        ScopeDelta::Replace { before, after } => {
            if forward {
                after.clone()
            } else {
                before.clone()
            }
        }
        ScopeDelta::Same | ScopeDelta::Ids { .. } => ModifierScope::All,
    };
    Ok(snapshot.with_scope(scope))
}

#[cfg(not(test))]
fn apply_delta(
    state: &mut EditCommandState,
    delta: &SpatialDelta,
    forward: bool,
) -> Result<(), String> {
    let modifier = delta.modifier;
    match delta.operation {
        DeltaOperation::Add => {
            if forward {
                let node = delta.after.as_ref().ok_or("add delta has no after node")?;
                state
                    .modifiers
                    .add(node_from(node, &delta.scope, true)?)
                    .map_err(|e| e.to_string())?;
            } else {
                state
                    .modifiers
                    .remove(modifier.ok_or("add delta has no modifier")?)
                    .map_err(|e| e.to_string())?;
            }
        }
        DeltaOperation::Remove => {
            if forward {
                state
                    .modifiers
                    .remove(modifier.ok_or("remove delta has no modifier")?)
                    .map_err(|e| e.to_string())?;
            } else {
                let node = delta
                    .before
                    .as_ref()
                    .ok_or("remove delta has no before node")?;
                state
                    .modifiers
                    .add(node_from(node, &delta.scope, false)?)
                    .map_err(|e| e.to_string())?;
                if let Some(index) = delta.before_index {
                    state
                        .modifiers
                        .reorder(node.id, index)
                        .map_err(|e| e.to_string())?;
                }
            }
        }
        DeltaOperation::Update => match (delta.before.as_ref(), delta.after.as_ref()) {
            (None, Some(after)) if forward => {
                state
                    .modifiers
                    .add(node_from(after, &delta.scope, true)?)
                    .map_err(|e| e.to_string())?;
            }
            (Some(before), None) if !forward => {
                state
                    .modifiers
                    .add(node_from(before, &delta.scope, false)?)
                    .map_err(|e| e.to_string())?;
            }
            (Some(_), None) if forward => {
                state
                    .modifiers
                    .remove(modifier.ok_or("update delta has no modifier")?)
                    .map_err(|e| e.to_string())?;
            }
            (None, Some(_)) if !forward => {
                state
                    .modifiers
                    .remove(modifier.ok_or("update delta has no modifier")?)
                    .map_err(|e| e.to_string())?;
            }
            (Some(node), Some(_)) => {
                let value = if forward {
                    delta.after.as_ref().unwrap()
                } else {
                    node
                };
                let index = state
                    .modifiers
                    .nodes()
                    .iter()
                    .position(|entry| entry.id == value.id)
                    .ok_or("updated modifier disappeared")?;
                let current = state.modifiers.nodes()[index].clone();
                if current.modifier != value.modifier {
                    state
                        .modifiers
                        .set_modifier(value.id, value.modifier.clone())
                        .map_err(|e| e.to_string())?;
                }
                let current_scope = state.modifiers.nodes()[index].scope.clone();
                let next_scope = delta.scope.apply(&current_scope, forward)?;
                if current_scope != next_scope {
                    state
                        .modifiers
                        .set_scope(value.id, next_scope)
                        .map_err(|e| e.to_string())?;
                }
                if current.enabled != value.enabled {
                    state
                        .modifiers
                        .set_enabled(value.id, value.enabled)
                        .map_err(|e| e.to_string())?;
                }
            }
            _ => return Err("invalid update delta node pair".into()),
        },
        DeltaOperation::SetEnabled => {
            let node = if forward {
                delta.after.as_ref()
            } else {
                delta.before.as_ref()
            }
            .ok_or("enabled delta has no node")?;
            state
                .modifiers
                .set_enabled(node.id, node.enabled)
                .map_err(|e| e.to_string())?;
        }
        DeltaOperation::SetScope => {
            let id = modifier.ok_or("scope delta has no modifier")?;
            let index = state
                .modifiers
                .nodes()
                .iter()
                .position(|node| node.id == id)
                .ok_or("scoped modifier disappeared")?;
            let current = state.modifiers.nodes()[index].scope.clone();
            state
                .modifiers
                .set_scope(id, delta.scope.apply(&current, forward)?)
                .map_err(|e| e.to_string())?;
        }
        DeltaOperation::Reorder => {
            let id = modifier.ok_or("reorder delta has no modifier")?;
            let index = if forward {
                delta.after_index
            } else {
                delta.before_index
            }
            .ok_or("reorder delta has no index")?;
            state
                .modifiers
                .reorder(id, index)
                .map_err(|e| e.to_string())?;
        }
        DeltaOperation::SetStackEnabled => {
            state
                .modifiers
                .set_stack_enabled(if forward {
                    delta.after_stack_enabled
                } else {
                    delta.before_stack_enabled
                })
                .map_err(|e| e.to_string())?;
        }
    }
    state.modifiers.restore_stack_version(if forward {
        delta.after_stack_version
    } else {
        delta.before_stack_version
    });
    apply_ids(&mut state.selected, &delta.selection, forward)?;
    state.application_mode = if forward {
        delta.after_mode
    } else {
        delta.before_mode
    };
    Ok(())
}

/// Apply one persisted spatial delta through the same replay function used by
/// undo and redo. This is intentionally a narrow public seam for integration
/// tests and audit tools that need to replay a record against an equivalent
/// stable-ID row permutation.
#[cfg(not(test))]
pub fn replay_spatial_delta(
    state: &mut EditCommandState,
    delta: &SpatialDelta,
    forward: bool,
) -> Result<(), String> {
    apply_delta(state, delta, forward)
}

fn node_transform(node: &ModifierNode) -> Option<Transform> {
    match &node.modifier {
        Modifier::Transform(value) => Some(*value),
        Modifier::Crop(value) => Some(value.transform),
        _ => None,
    }
}

fn visible_ids(
    scene: &pensieve_scene::EvaluatedScene,
) -> Result<BTreeSet<StablePointId>, EditCommandError> {
    Ok(scene
        .ids()
        .iter()
        .enumerate()
        .filter_map(|(row, id)| scene.is_visible(row).then_some(id))
        .copied()
        .collect())
}

fn positions(
    scene: &pensieve_scene::EvaluatedScene,
    ids: &BTreeSet<StablePointId>,
) -> Vec<(StablePointId, usize)> {
    scene
        .ids()
        .iter()
        .enumerate()
        .filter_map(|(row, id)| ids.contains(id).then_some((*id, row)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use pensieve_application::editing::HistoryOperation;
    use pensieve_engine::PackedGaussians;
    use pensieve_scene::{AssetId, AssetPoints};

    fn points() -> AssetPoints {
        let parameters = PackedGaussians::from_parts(
            2,
            1,
            vec![
                0., 0., 2., 1., 0., 0., 0., -1., -1., -1., 1., 0., 2., 1., 0., 0., 0., -1., -1.,
                -1.,
            ],
            vec![0.; 6],
            vec![0.; 2],
        )
        .unwrap();
        AssetPoints::fresh(AssetId(159), parameters).unwrap()
    }

    fn state(
        points: &AssetPoints,
        modifier: ModifierId,
        x: f32,
        selected: u64,
    ) -> EditCommandState {
        let mut modifiers = ModifierEvaluator::new(points);
        modifiers
            .add(ModifierNode::new(
                modifier,
                Modifier::Transform(Transform {
                    translation: [x, 0., 0.],
                    ..Transform::default()
                }),
            ))
            .unwrap();
        EditCommandState {
            modifiers,
            selected: [StablePointId(selected)].into_iter().collect(),
            application_mode: selected as u8,
        }
    }

    fn command(
        before: &EditCommandState,
        after: &EditCommandState,
        modifier: ModifierId,
    ) -> EditorCommand {
        EditorCommand {
            before: before.clone(),
            after: after.clone(),
            key: Some(0x159),
            label: "test-transform",
            failures: FailurePlan::default(),
            delta: SpatialDelta {
                target: EditCommandTarget {
                    document_id: 0,
                    asset: AssetId(0),
                    instance: SceneNodeId(0),
                },
                operation: DeltaOperation::Update,
                modifier: Some(modifier),
                before: None,
                after: None,
                scope: ScopeDelta::Same,
                before_index: None,
                after_index: None,
                transform: None,
                mask: MaskDelta::default(),
                selection: MaskDelta::default(),
                before_stack_enabled: true,
                after_stack_enabled: true,
                before_stack_version: 0,
                after_stack_version: 0,
                before_mode: 0,
                after_mode: 0,
            },
        }
    }

    #[test]
    fn incompatible_delta_leaves_merge_failure_armed() {
        let points = points();
        let a = state(&points, ModifierId(0), 1., 1);
        let b = state(&points, ModifierId(0), 2., 2);
        let first = command(&a, &b, ModifierId(0));
        let mut second = command(&b, &a, ModifierId(0));
        let flag = Arc::new(AtomicBool::new(true));
        second.failures.merge = Some(flag.clone());
        second.delta.operation = DeltaOperation::Remove;
        assert!(matches!(
            first.coalesce(&second),
            CoalesceResult::NotApplicable
        ));
        assert!(flag.load(Ordering::SeqCst));
        second.delta.operation = DeltaOperation::Update;
        assert!(matches!(first.coalesce(&second), CoalesceResult::Failed(_)));
        assert!(!flag.load(Ordering::SeqCst));
    }

    #[test]
    fn real_modifier_state_faults_are_atomic_and_retryable() {
        let points = points();
        let initial = EditCommandState {
            modifiers: ModifierEvaluator::new(&points),
            selected: BTreeSet::new(),
            application_mode: 0,
        };
        let one = state(&points, ModifierId(1), 1., 1);
        let two = state(&points, ModifierId(2), 2., 2);
        let three = state(&points, ModifierId(3), 3., 1);
        let mut history = CommandHistory::new();
        let apply_failure = Arc::new(AtomicBool::new(true));
        let mut apply = command(&initial, &one, ModifierId(1));
        apply.failures.apply = Some(apply_failure);
        let mut failed_live = initial.clone();
        let before = failed_live.clone();
        assert!(matches!(
            history.execute(&mut failed_live, apply),
            Err(HistoryError::Command {
                operation: HistoryOperation::Execute,
                ..
            })
        ));
        assert_eq!(failed_live.modifiers.nodes(), before.modifiers.nodes());
        assert_eq!(history.records(), Vec::<HistoryRecord>::new());

        let mut live = initial.clone();
        history
            .execute(&mut live, command(&initial, &one, ModifierId(1)))
            .unwrap();
        let records = history.records();
        let merge_failure = Arc::new(AtomicBool::new(true));
        let mut merge = command(&one, &two, ModifierId(1));
        merge.failures.merge = Some(merge_failure);
        assert!(matches!(
            history.execute(&mut live, merge),
            Err(HistoryError::Command {
                operation: HistoryOperation::Coalesce,
                ..
            })
        ));
        assert_eq!(live.modifiers.nodes()[0].id, one.modifiers.nodes()[0].id);
        assert_eq!(history.records(), records);

        let undo_failure = Arc::new(AtomicBool::new(true));
        let mut undo = command(&one, &two, ModifierId(2));
        undo.key = None;
        undo.failures.undo = Some(undo_failure);
        history.execute(&mut live, undo).unwrap();
        let checkpoint = live.clone();
        assert!(matches!(
            history.undo(&mut live),
            Err(HistoryError::Command {
                operation: HistoryOperation::Undo,
                ..
            })
        ));
        assert_eq!(live.modifiers.nodes(), checkpoint.modifiers.nodes());
        assert_eq!(live.selected, checkpoint.selected);
        history.undo(&mut live).unwrap();
        assert_eq!(live.modifiers.nodes().len(), 1);
        assert_eq!(live.modifiers.nodes()[0].id, ModifierId(1));

        let redo_failure = Arc::new(AtomicBool::new(true));
        let mut redo = command(&one, &three, ModifierId(3));
        redo.key = None;
        redo.failures.redo = Some(redo_failure);
        history.execute(&mut live, redo).unwrap();
        history.undo(&mut live).unwrap();
        let redo_checkpoint = live.clone();
        assert!(matches!(
            history.redo(&mut live),
            Err(HistoryError::Command {
                operation: HistoryOperation::Redo,
                ..
            })
        ));
        assert_eq!(live.modifiers.nodes(), redo_checkpoint.modifiers.nodes());
        history.redo(&mut live).unwrap();
        assert_eq!(live.selected, three.selected);
        assert_eq!(live.modifiers.nodes()[0].id, ModifierId(3));

        let mut seek_history = CommandHistory::new();
        let mut seek_state = initial.clone();
        let a = seek_history
            .execute(&mut seek_state, command(&initial, &one, ModifierId(1)))
            .unwrap();
        let undo_k_failure = Arc::new(AtomicBool::new(true));
        let mut middle = command(&one, &two, ModifierId(2));
        middle.key = None;
        middle.failures.undo = Some(undo_k_failure);
        let b = seek_history.execute(&mut seek_state, middle).unwrap();
        let c = seek_history
            .execute(&mut seek_state, command(&two, &three, ModifierId(3)))
            .unwrap();
        let seek_checkpoint = seek_state.clone();
        assert!(matches!(
            seek_history.seek(&mut seek_state, 0),
            Err(HistoryError::Command {
                operation: HistoryOperation::Seek,
                ..
            })
        ));
        assert_eq!(
            seek_state.modifiers.nodes(),
            seek_checkpoint.modifiers.nodes()
        );
        assert_eq!(seek_history.current_version(), c);
        seek_history.seek(&mut seek_state, 0).unwrap();
        assert_eq!(seek_history.current_version(), 0);

        let redo_k_failure = Arc::new(AtomicBool::new(true));
        let mut forward_middle = command(&one, &two, ModifierId(2));
        forward_middle.key = None;
        forward_middle.failures.redo = Some(redo_k_failure);
        let mut forward_history = CommandHistory::new();
        let mut forward_state = initial.clone();
        let _ = forward_history
            .execute(&mut forward_state, command(&initial, &one, ModifierId(1)))
            .unwrap();
        let _ = forward_history
            .execute(&mut forward_state, forward_middle)
            .unwrap();
        let forward_version = forward_history
            .execute(&mut forward_state, command(&two, &three, ModifierId(3)))
            .unwrap();
        forward_history.seek(&mut forward_state, 0).unwrap();
        let forward_checkpoint = forward_state.clone();
        assert!(matches!(
            forward_history.seek(&mut forward_state, forward_version),
            Err(HistoryError::Command {
                operation: HistoryOperation::Seek,
                ..
            })
        ));
        assert_eq!(
            forward_state.modifiers.nodes(),
            forward_checkpoint.modifiers.nodes()
        );
        forward_history
            .seek(&mut forward_state, forward_version)
            .unwrap();
        assert_eq!(forward_history.current_version(), forward_version);
        assert!(b > a);
    }

    #[test]
    fn cloned_modifier_checkpoint_keeps_shared_source_and_cache_isolated() {
        let points = points();
        let mut live = ModifierEvaluator::new(&points);
        let checkpoint = live.clone();
        live.add(ModifierNode::new(
            ModifierId(9),
            Modifier::Transform(Transform {
                translation: [5., 0., 0.],
                ..Transform::default()
            }),
        ))
        .unwrap();
        assert!(checkpoint.nodes().is_empty());
        assert_eq!(checkpoint.source_version(), points.version());
        assert_eq!(checkpoint.stack_version(), 0);
        assert_eq!(live.source_version(), checkpoint.source_version());
    }
}
