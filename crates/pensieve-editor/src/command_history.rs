//! Lock-bound editor commands over the real modifier and selection state.
//!
//! The generic history lives in application. This module supplies the normal
//! editor entry point that binds it to a #138 edit lease and a concrete scene
//! instance. Every mutation first reacquires the same `LockedInstance`, then
//! stages the GPU selection and only publishes the command history after all
//! target and snapshot checks have passed.

use crate::{
    AttributeChanges, Modifier, ModifierError, ModifierEvaluator, ModifierId, ModifierNode,
    Transform,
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
#[cfg(test)]
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::{any::Any, collections::BTreeSet, fmt};

/// The document and concrete scene instance an editor history may mutate.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EditCommandTarget {
    pub document_id: u64,
    #[serde(with = "AssetNumber")]
    pub asset: AssetId,
    #[serde(with = "NodeNumber")]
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
    /// Stable §6.1 stage order. A single record even when several nodes move.
    SortDefault {
        target: EditCommandTarget,
        merge_key: Option<u64>,
    },
    SetStackEnabled {
        target: EditCommandTarget,
        enabled: bool,
        merge_key: Option<u64>,
    },
}

impl ModifierAdjustment {
    pub(crate) fn target(&self) -> EditCommandTarget {
        match self {
            Self::Add { target, .. }
            | Self::Update { target, .. }
            | Self::Remove { target, .. }
            | Self::SetEnabled { target, .. }
            | Self::SetScope { target, .. }
            | Self::Reorder { target, .. }
            | Self::SortDefault { target, .. }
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
            | Self::SortDefault { merge_key, .. }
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

impl std::error::Error for EditCommandError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Lock(error) => Some(error),
            Self::History(error) => Some(error),
            Self::Modifier(error) => Some(error),
            Self::Selection(_) | Self::WrongTarget => None,
        }
    }
}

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
    key: Option<u64>,
    label: &'static str,
    #[cfg(test)]
    failures: FailurePlan,
    delta: SpatialDelta,
}

#[cfg(test)]
#[derive(Clone, Default)]
struct FailurePlan {
    apply: Option<Arc<AtomicBool>>,
    merge: Option<Arc<AtomicBool>>,
    undo: Option<Arc<AtomicBool>>,
    redo: Option<Arc<AtomicBool>>,
}

#[cfg(test)]
impl FailurePlan {
    fn take(slot: &Option<Arc<AtomicBool>>) -> bool {
        slot.as_ref()
            .is_some_and(|flag| flag.swap(false, Ordering::SeqCst))
    }
}

impl Command<EditCommandState> for EditorCommand {
    fn apply(&self, state: &mut EditCommandState) -> Result<(), String> {
        apply_delta(state, &self.delta, true)?;
        #[cfg(test)]
        if FailurePlan::take(&self.failures.apply) {
            state.application_mode = 0xa1;
            return Err("injected editor apply failure".into());
        }
        Ok(())
    }

    fn undo(&self, state: &mut EditCommandState) -> Result<(), String> {
        apply_delta(state, &self.delta, false)?;
        #[cfg(test)]
        if FailurePlan::take(&self.failures.undo) {
            state.application_mode = 0xa2;
            return Err("injected editor undo failure".into());
        }
        Ok(())
    }

    fn redo(&self, state: &mut EditCommandState) -> Result<(), String> {
        apply_delta(state, &self.delta, true)?;
        #[cfg(test)]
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
        self.merge(next, None)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

fn editor(command: &dyn Command<EditCommandState>) -> &EditorCommand {
    command
        .as_any()
        .downcast_ref()
        .expect("private editor history")
}

impl EditorCommand {
    fn merge(
        &self,
        next: &Self,
        changes: Option<AttributeChanges>,
    ) -> CoalesceResult<EditCommandState> {
        if self.label != next.label {
            return CoalesceResult::NotApplicable;
        }
        // The delta owns the identity: None denotes the stack, Some(0) a real node.
        let Some(delta) = self.delta.compose(&next.delta, changes) else {
            return CoalesceResult::NotApplicable;
        };
        #[cfg(test)]
        if FailurePlan::take(&next.failures.merge) {
            return CoalesceResult::Failed("injected editor merge failure".into());
        }
        CoalesceResult::Merged(Box::new(Self {
            key: self.key,
            label: self.label,
            #[cfg(test)]
            failures: next.failures.clone(),
            delta,
        }))
    }
}

/// Capacity accounting for reachable commands (including redo) and their
/// public delta mirror. Excludes the live editor, the bound source, allocator
/// bookkeeping and temporary evaluation. Tree storage is a separate estimate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HistoryStorage {
    pub containers: usize,
    pub entries: usize,
    pub commands: usize,
    pub labels: usize,
    pub mirror: usize,
    pub nested: usize,
    pub trees_estimate: usize,
}

impl HistoryStorage {
    pub fn capacity_bytes(self) -> usize {
        self.containers + self.entries + self.commands + self.labels + self.mirror + self.nested
    }
}

/// A concrete command-history facade for one document/asset instance.
pub struct EditCommandHistory {
    _source: Option<pensieve_gpu::AssetPin>,
    bound_lease: EditLease,
    target: EditCommandTarget,
    snapshot: EditSnapshot,
    history: CommandHistory<EditCommandState>,
    state: EditCommandState,
    selection: SelectionSet,
    deltas: Vec<SpatialDelta>,
    pub(crate) document_position: Option<(usize, usize, usize)>,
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
        Self::bind_state(scheduler, lease, frame, gpu, target, state)
    }

    /// Bind a merge or a resumed editor view to an already published editor
    /// state. The caller supplies the exact modifier stack from the document,
    /// so evaluated viewport output and the merge admission fence share one
    /// immutable state instead of silently falling back to an empty stack.
    pub fn bind_with_state<T, A, S>(
        scheduler: &EditScheduler<T, A, S>,
        lease: EditLease,
        frame: &EditFrame,
        gpu: &Gpu,
        target: EditCommandTarget,
        state: EditCommandState,
    ) -> Result<Self, EditCommandError>
    where
        A: Clone + Default,
        S: Clone + Default,
    {
        Self::bind_state(scheduler, lease, frame, gpu, target, state)
    }

    fn bind_state<T, A, S>(
        scheduler: &EditScheduler<T, A, S>,
        lease: EditLease,
        frame: &EditFrame,
        gpu: &Gpu,
        target: EditCommandTarget,
        state: EditCommandState,
    ) -> Result<Self, EditCommandError>
    where
        A: Clone + Default,
        S: Clone + Default,
    {
        let source = Self::validate_scheduler_target(scheduler, lease, frame, target)?;
        let evaluated = state.modifiers.clone().evaluate(source.input().points)?;
        state
            .modifiers
            .validate_result(source.input().points, &evaluated)?;
        let mut selection = SelectionSet::default();
        selection
            .replace_ids(gpu, &source, state.selected.iter().copied())
            .map_err(|error| EditCommandError::Selection(error.to_string()))?;
        Ok(Self {
            target,
            bound_lease: lease,
            _source: scheduler.pin_history(lease, frame)?,
            snapshot: frame.snapshot.clone(),
            history: CommandHistory::new(),
            state,
            selection,
            deltas: Vec::new(),
            document_position: None,
        })
    }

    /// Bind a merge to the exact evaluation used by this instance's
    /// viewport. Borrowing the editor prevents edits until submission.
    pub fn merge_input<'a>(
        &'a self,
        scheduler: &'a EditScheduler<(), (), ()>,
        lease: EditLease,
        frame: &'a EditFrame,
        expected: crate::MergeTarget,
        scene: std::sync::Arc<pensieve_scene::EvaluatedScene>,
    ) -> Result<crate::MergeInput<'a>, EditCommandError> {
        if lease != self.bound_lease {
            return Err(EditError::StaleLease.into());
        }
        let locked = self
            .validate_target(scheduler, lease, frame, self.target)?
            .with_evaluated(scene)?;
        let stack = &self.state.modifiers;
        stack.validate_result(locked.input().points, locked.evaluated().unwrap())?;
        Ok(crate::MergeInput {
            expected,
            locked,
            stack,
        })
    }

    /// Reissue the bitmap under a fresh lease on the same session and snapshot.
    pub fn relock(
        &mut self,
        scheduler: &EditScheduler<(), (), ()>,
        lease: EditLease,
        frame: &EditFrame,
        gpu: &Gpu,
    ) -> Result<(), EditCommandError> {
        let source = self.validate_target(scheduler, lease, frame, self.target)?;
        self.selection =
            Self::stage_selection(&self.selection, gpu, &source, &self.state.selected)?;
        self.bound_lease = lease;
        Ok(())
    }

    /// Only stable ID differences survive in the reversible command.
    pub fn execute_selection(
        &mut self,
        scheduler: &EditScheduler<(), (), ()>,
        lease: EditLease,
        frame: &EditFrame,
        gpu: &Gpu,
        staged: &SelectionSet,
    ) -> Result<u64, EditCommandError> {
        let source = self.validate_target(scheduler, lease, frame, self.target)?;
        let mut after = self.state.clone();
        after.selected = staged.selected(&source)?.clone();
        let delta = Self::make_delta(
            self.target,
            DeltaOperation::Selection,
            None,
            &self.state.modifiers,
            &after.modifiers,
            source.input().points,
        )?;
        self.execute_state(after, gpu, None, "selection", delta, &source)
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

    pub fn command_deltas(&self) -> impl Iterator<Item = &SpatialDelta> {
        self.history.commands().map(|(c, _)| &editor(c).delta)
    }

    pub fn storage(&self) -> HistoryStorage {
        let mut bytes = HistoryStorage {
            containers: size_of_val(&self.history) + size_of_val(&self.deltas),
            entries: self.history.entry_capacity_bytes(),
            mirror: self.deltas.capacity() * size_of::<SpatialDelta>(),
            ..Default::default()
        };
        for (c, r) in self.history.commands() {
            bytes.commands += size_of_val(c);
            bytes.labels += r.label.capacity();
        }
        for d in self.command_deltas().chain(&self.deltas) {
            let b = d.retained_breakdown();
            bytes.nested += b.dynamic_bytes;
            bytes.trees_estimate += b.scope_bytes;
        }
        bytes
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
            source.input().points,
        )?;
        self.execute_state(
            after,
            gpu,
            adjustment.merge_key,
            "transform",
            delta,
            &source,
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
        let source = self.validate_target(scheduler, lease, frame, adjustment.target())?;
        let key = adjustment.key();
        let (after, delta, label) =
            Self::prepare_modifier(&self.state, source.input().points, adjustment)?;
        self.execute_state(after, gpu, key, label, delta, &source)
    }

    pub(crate) fn prepare_modifier(
        state: &EditCommandState,
        points: &pensieve_scene::AssetPoints,
        adjustment: ModifierAdjustment,
    ) -> Result<(EditCommandState, SpatialDelta, &'static str), EditCommandError> {
        let target = adjustment.target();
        let mut after = state.clone();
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
            ModifierAdjustment::SortDefault { .. } => {
                after.modifiers.sort_default()?;
                (None, DeltaOperation::SortDefault, "stack-sort")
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
            &state.modifiers,
            &after.modifiers,
            points,
        )?;
        Ok((after, delta, label))
    }

    /// Rebuild a contiguous, already validated instance segment. Do not
    /// coalesce across the lease boundary or upload intermediate bitmaps.
    pub(crate) fn restore_segment(
        &mut self,
        mut state: EditCommandState,
        deltas: &[&SpatialDelta],
        cursor: usize,
    ) -> Result<(), EditCommandError> {
        for delta in deltas[..cursor].iter().rev() {
            apply_delta(&mut state, delta, false).map_err(EditCommandError::Selection)?;
        }
        for &delta in deltas {
            let command = EditorCommand {
                label: match delta.operation {
                    DeltaOperation::Selection => "selection",
                    DeltaOperation::Add => "modifier-add",
                    DeltaOperation::Update
                        if delta.after_mode == 1 && delta.transform.is_some() =>
                    {
                        "transform"
                    }
                    DeltaOperation::Update => "modifier-update",
                    DeltaOperation::Remove => "modifier-remove",
                    DeltaOperation::SetScope => "modifier-scope",
                    DeltaOperation::SetEnabled => "modifier-enabled",
                    DeltaOperation::Reorder => "modifier-reorder",
                    DeltaOperation::SortDefault => "stack-sort",
                    DeltaOperation::SetStackEnabled => "stack-enabled",
                },
                key: None,
                delta: delta.clone(),
                #[cfg(test)]
                failures: FailurePlan::default(),
            };
            self.history.execute(&mut state, command)?;
            self.deltas.push(delta.clone());
        }
        self.history.seek(&mut state, cursor as u64)?;
        self.state = state;
        Ok(())
    }

    pub(crate) fn restore_state(
        &mut self,
        scheduler: &EditScheduler<(), (), ()>,
        frame: &EditFrame,
        gpu: &Gpu,
    ) -> Result<(), EditCommandError> {
        let source = self.validate_target(scheduler, self.bound_lease, frame, self.target)?;
        let points = source.input().points;
        let state = &self.state;
        let evaluated = state.modifiers.clone().evaluate(points)?;
        state.modifiers.validate_result(points, &evaluated)?;
        self.selection = Self::stage_selection(&self.selection, gpu, &source, &state.selected)?;
        Ok(())
    }

    fn execute_state(
        &mut self,
        after: EditCommandState,
        gpu: &Gpu,
        key: Option<u64>,
        label: &'static str,
        delta: SpatialDelta,
        source: &LockedInstance<'_>,
    ) -> Result<u64, EditCommandError> {
        let mut delta = delta;
        delta.selection = id_delta(&self.state.selected, &after.selected);
        delta.before_mode = self.state.application_mode;
        delta.after_mode = after.application_mode;
        let command = EditorCommand {
            key,
            label,
            #[cfg(test)]
            failures: FailurePlan::default(),
            delta,
        };
        let (version, staged_selection) = self.history.execute_boxed_with(
            &mut self.state,
            Box::new(command),
            |previous, next| {
                let a = editor(previous);
                let b = editor(next);
                if a.label != b.label
                    || a.delta.operation != b.delta.operation
                    || a.delta.modifier != b.delta.modifier
                {
                    return CoalesceResult::NotApplicable;
                }
                if a.delta.attributes().is_none() || b.delta.attributes().is_none() {
                    return a.coalesce(b);
                }
                // A middle change can be cancelled, clipped or overwritten by a
                // downstream modifier. Union or XOR of touched IDs is insufficient.
                let mut first = after.clone();
                let endpoints = || -> Result<_, String> {
                    apply_delta(&mut first, &b.delta, false)?;
                    apply_delta(&mut first, &a.delta, false)?;
                    let evaluate = |mut evaluator: ModifierEvaluator| {
                        evaluator
                            .evaluate(source.input().points)
                            .map_err(|e| e.to_string())
                    };
                    Ok(AttributeChanges::between(
                        &evaluate(first.modifiers)?,
                        &evaluate(after.modifiers)?,
                    ))
                };
                match endpoints() {
                    Ok(changes) => a.merge(b, Some(changes)),
                    Err(message) => CoalesceResult::Failed(message),
                }
            },
            |state| Self::stage_selection(&self.selection, gpu, source, &state.selected),
        )?;
        // Copy the exact accepted payload, including a coalesced replacement.
        // Truncating to the new cursor also drops a single replaced redo entry.
        self.deltas.truncate(self.history.cursor() - 1);
        let (last, _) = self.history.commands().next_back().unwrap();
        self.deltas.push(editor(last).delta.clone());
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
            state.modifiers.clone().evaluate(source.input().points)?;
            Self::stage_selection(&self.selection, gpu, source, &state.selected)
        })?;
        let Some(selection) = staged else {
            return Ok(false);
        };
        self.selection = selection;
        Ok(true)
    }

    pub(crate) fn make_delta(
        target: EditCommandTarget,
        operation: DeltaOperation,
        modifier: Option<ModifierId>,
        before: &ModifierEvaluator,
        after: &ModifierEvaluator,
        points: &pensieve_scene::AssetPoints,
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
        let is_attribute = [before_node, after_node].into_iter().flatten().any(|n| {
            matches!(
                n.modifier,
                Modifier::ColorCorrection(_) | Modifier::OpacityAdjustment(_)
            )
        }) && matches!(
            operation,
            DeltaOperation::Add
                | DeltaOperation::Remove
                | DeltaOperation::Update
                | DeltaOperation::SetScope
        );
        // Pure parameter stacks cannot change visibility. A switch or move in
        // such a stack needs only the new evaluation for admission.
        let visibility = before.nodes().iter().chain(after.nodes()).any(|n| {
            matches!(
                n.modifier,
                Modifier::Hide
                    | Modifier::LogicalDelete
                    | Modifier::Crop(_)
                    | Modifier::NoiseRemoval(_)
            )
        });
        let after_scene = after.clone().evaluate(points)?;
        let mut mask = MaskDelta::default();
        let mut changes = None;
        if is_attribute || visibility {
            let before_scene = before.clone().evaluate(points)?;
            if visibility {
                mask = visibility_changes(&before_scene, &after_scene);
            }
            if is_attribute {
                changes = Some(AttributeChanges::between(&before_scene, &after_scene));
            }
        }
        let mut scope =
            ScopeDelta::between(before_node.map(|n| &n.scope), after_node.map(|n| &n.scope));
        let mut snapshots = true;
        match operation {
            DeltaOperation::SortDefault => {
                let mut ids: Vec<_> = before.nodes().iter().map(|node| node.id).collect();
                let mut moves = Vec::new();
                for (to, node) in after.nodes().iter().enumerate() {
                    if ids[to] != node.id {
                        let from = ids
                            .iter()
                            .position(|id| *id == node.id)
                            .expect("sort preserves IDs");
                        moves.push((node.id, from, to));
                        ids.remove(from);
                        ids.insert(to, node.id);
                    }
                }
                scope = ScopeDelta::Order(moves);
            }
            DeltaOperation::SetEnabled => {
                snapshots = false;
                scope = ScopeDelta::NodeEnabled {
                    before: before_node.unwrap().enabled,
                    after: after_node.unwrap().enabled,
                };
            }
            DeltaOperation::Reorder => snapshots = false,
            _ => {
                if let Some(changes) = changes {
                    scope = ScopeDelta::Attributes {
                        patch: Box::new(scope),
                        changes: Box::new(changes),
                    };
                }
                if operation == DeltaOperation::SetScope {
                    snapshots = false;
                }
            }
        }
        Ok(SpatialDelta {
            target,
            operation,
            modifier,
            before: before_node
                .filter(|_| snapshots)
                .map(ModifierNodeSnapshot::from_node),
            after: after_node
                .filter(|_| snapshots)
                .map(ModifierNodeSnapshot::from_node),
            scope,
            before_index,
            after_index,
            transform: transform.filter(|_| snapshots),
            mask,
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

pub(crate) fn id_delta(
    before: &BTreeSet<StablePointId>,
    after: &BTreeSet<StablePointId>,
) -> MaskDelta {
    MaskDelta {
        added_ids: after.difference(before).copied().collect(),
        removed_ids: before.difference(after).copied().collect(),
        ..MaskDelta::default()
    }
}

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

fn node_from(
    snapshot: &ModifierNodeSnapshot,
    scope: &ScopeDelta,
    forward: bool,
) -> Result<ModifierNode, String> {
    let scope = match scope.patch() {
        ScopeDelta::Replace { before, after } => {
            if forward {
                after.clone()
            } else {
                before.clone()
            }
        }
        _ => ModifierScope::All,
    };
    Ok(snapshot.with_scope(scope))
}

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
            // The original fault fixtures replace a single node with a
            // different ID. The ordinary editor never emits that operation.
            #[cfg(test)]
            (Some(a), Some(b)) if a.id != b.id => {
                let (remove, insert) = if forward { (a, b) } else { (b, a) };
                state
                    .modifiers
                    .remove(remove.id)
                    .map_err(|e| e.to_string())?;
                state
                    .modifiers
                    .add(insert.with_scope(ModifierScope::All))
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
                let enabled = state.modifiers.nodes()[index].enabled;
                // PartialEq treats signed zeros as equal. Always restore the bits.
                state
                    .modifiers
                    .set_modifier(value.id, value.modifier.clone())
                    .map_err(|e| e.to_string())?;
                if !matches!(delta.scope.patch(), ScopeDelta::Same) {
                    let current_scope = &state.modifiers.nodes()[index].scope;
                    let next_scope = delta.scope.apply(current_scope, forward)?;
                    state
                        .modifiers
                        .set_scope(value.id, next_scope)
                        .map_err(|e| e.to_string())?;
                }
                if enabled != value.enabled {
                    state
                        .modifiers
                        .set_enabled(value.id, value.enabled)
                        .map_err(|e| e.to_string())?;
                }
            }
            _ => return Err("invalid update delta node pair".into()),
        },
        DeltaOperation::SetEnabled => {
            let (id, enabled) = if let ScopeDelta::NodeEnabled { before, after } = delta.scope {
                (
                    modifier.ok_or("enabled delta has no ID")?,
                    if forward { after } else { before },
                )
            } else {
                // Entries produced by the original spatial encoder.
                let node = if forward {
                    delta.after.as_ref()
                } else {
                    delta.before.as_ref()
                }
                .ok_or("enabled delta has no node")?;
                (node.id, node.enabled)
            };
            state
                .modifiers
                .set_enabled(id, enabled)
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
            let current = &state.modifiers.nodes()[index].scope;
            state
                .modifiers
                .set_scope(id, delta.scope.apply(current, forward)?)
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
        DeltaOperation::SortDefault => {
            let ScopeDelta::Order(moves) = &delta.scope else {
                return Err("missing sort moves".into());
            };
            let mut move_node = |id, from: usize, to| {
                if state.modifiers.nodes().get(from).is_none_or(|n| n.id != id) {
                    return Err("sort node binding changed".to_string());
                }
                state.modifiers.reorder(id, to).map_err(|e| e.to_string())
            };
            if forward {
                for &(id, from, to) in moves {
                    move_node(id, from, to)?;
                }
            } else {
                for &(id, from, to) in moves.iter().rev() {
                    move_node(id, to, from)?;
                }
            }
        }
        DeltaOperation::Selection => {}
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

fn visibility_changes(
    before: &pensieve_scene::EvaluatedScene,
    after: &pensieve_scene::EvaluatedScene,
) -> MaskDelta {
    let mut delta = MaskDelta::default();
    if !before.has_visibility() && !after.has_visibility() {
        return delta;
    }
    for (row, &id) in before.ids().iter().enumerate() {
        let visible = after.is_visible(row);
        if before.is_visible(row) != visible {
            if visible {
                delta.added_ids.push(id);
            } else {
                delta.removed_ids.push(id);
            }
            delta.before_positions.push((id, row));
            delta.after_positions.push((id, row));
        }
    }
    delta.added_ids.sort_unstable();
    delta.removed_ids.sort_unstable();
    delta
}

impl pensieve_application::retrain::RetrainHistory for EditCommandHistory {
    fn lease(&self) -> EditLease {
        self.bound_lease
    }
    fn snapshot(&self) -> &EditSnapshot {
        &self.snapshot
    }
    fn stack(&self) -> &ModifierEvaluator {
        &self.state.modifiers
    }
    fn version(&self) -> u64 {
        self.current_version()
    }
    fn cursor(&self) -> usize {
        self.cursor()
    }

    fn write_history(
        &self,
        out: &mut dyn std::io::Write,
    ) -> Result<(), pensieve_application::delivery::Error> {
        out.write_all(b"pensieve-edit-history-v1")?;
        for n in [
            self.target.document_id,
            self.target.asset.0,
            self.target.instance.0,
            self.current_version(),
            self.next_version(),
            self.generation(),
            self.cursor() as u64,
            self.state.modifiers.stack_version(),
            self.state.selected.len() as u64,
        ] {
            out.write_all(&n.to_le_bytes())?;
        }
        out.write_all(&[
            self.state.application_mode,
            u8::from(self.state.modifiers.stack_enabled()),
        ])?;
        for id in &self.state.selected {
            out.write_all(&id.0.to_le_bytes())?;
        }
        fn optional(out: &mut dyn std::io::Write, n: Option<u64>) -> std::io::Result<()> {
            out.write_all(&[u8::from(n.is_some())])?;
            out.write_all(&n.unwrap_or_default().to_le_bytes())
        }
        optional(out, self.transaction_group())?;
        for ((command, record), mirror) in self.history.commands().zip(&self.deltas) {
            let delta = &editor(command).delta;
            if delta != mirror {
                return Err("inconsistent command payload".into());
            }
            out.write_all(&record.version.to_le_bytes())?;
            optional(out, record.merge_key)?;
            optional(out, record.transaction_group)?;
            for bytes in [record.label.as_bytes(), delta.to_bytes().as_slice()] {
                out.write_all(&(bytes.len() as u64).to_le_bytes())?;
                out.write_all(bytes)?;
            }
        }
        if self.deltas.len() != self.history.len() {
            return Err("inconsistent command count".into());
        }
        Ok(())
    }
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
            key: Some(0x159),
            label: "test-transform",
            #[cfg(test)]
            failures: FailurePlan::default(),
            delta: SpatialDelta {
                target: EditCommandTarget {
                    document_id: 0,
                    asset: AssetId(0),
                    instance: SceneNodeId(0),
                },
                operation: DeltaOperation::Update,
                modifier: Some(modifier),
                before: before
                    .modifiers
                    .nodes()
                    .first()
                    .map(ModifierNodeSnapshot::from_node),
                after: after
                    .modifiers
                    .nodes()
                    .first()
                    .map(ModifierNodeSnapshot::from_node),
                scope: ScopeDelta::Same,
                before_index: None,
                after_index: None,
                transform: None,
                mask: MaskDelta::default(),
                selection: id_delta(&before.selected, &after.selected),
                before_stack_enabled: true,
                after_stack_enabled: true,
                before_stack_version: before.modifiers.stack_version(),
                after_stack_version: after.modifiers.stack_version(),
                before_mode: before.application_mode,
                after_mode: after.application_mode,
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

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(remote = "AssetId")]
struct AssetNumber(u64);

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(remote = "SceneNodeId")]
struct NodeNumber(u64);
