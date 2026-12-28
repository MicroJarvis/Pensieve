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
};
use pensieve_application::{
    editing::{
        CoalesceResult, Command, CommandHistory, EditError, EditFrame, EditLease, EditScheduler,
        HistoryError, HistoryRecord,
    },
    picking::LockedInstance,
};
use pensieve_gpu::Gpu;
use pensieve_scene::{AssetId, SceneNodeId, StablePointId};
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
    before: EditCommandState,
    after: EditCommandState,
    modifier: ModifierId,
    key: Option<u64>,
    label: &'static str,
    failures: FailurePlan,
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
        *state = self.after.clone();
        if FailurePlan::take(&self.failures.apply) {
            state.application_mode = 0xa1;
            return Err("injected editor apply failure".into());
        }
        Ok(())
    }

    fn undo(&self, state: &mut EditCommandState) -> Result<(), String> {
        *state = self.before.clone();
        if FailurePlan::take(&self.failures.undo) {
            state.application_mode = 0xa2;
            return Err("injected editor undo failure".into());
        }
        Ok(())
    }

    fn redo(&self, state: &mut EditCommandState) -> Result<(), String> {
        *state = self.after.clone();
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

    fn coalesce(&self, next: &dyn Command<EditCommandState>) -> CoalesceResult<EditCommandState> {
        let Some(next) = next.as_any().downcast_ref::<Self>() else {
            return CoalesceResult::NotApplicable;
        };
        if self.modifier != next.modifier {
            return CoalesceResult::NotApplicable;
        }
        if FailurePlan::take(&next.failures.merge) {
            return CoalesceResult::Failed("injected editor merge failure".into());
        }
        CoalesceResult::Merged(Box::new(Self {
            before: self.before.clone(),
            after: next.after.clone(),
            modifier: self.modifier,
            key: self.key,
            label: self.label,
            failures: next.failures.clone(),
        }))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// A concrete command-history facade for one document/asset instance.
pub struct EditCommandHistory {
    target: EditCommandTarget,
    history: CommandHistory<EditCommandState>,
    state: EditCommandState,
    selection: SelectionSet,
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
            history: CommandHistory::new(),
            state,
            selection,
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

    pub fn current_version(&self) -> u64 {
        self.history.current_version()
    }

    pub fn next_version(&self) -> u64 {
        self.history.next_version()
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
        let staged_selection = self.stage_selection(gpu, &source, &after.selected)?;
        let command = EditorCommand {
            before: self.state.clone(),
            after,
            modifier: adjustment.modifier,
            key: adjustment.merge_key,
            label: "transform",
            failures: FailurePlan::default(),
        };
        let version = self.history.execute(&mut self.state, command)?;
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
        let before = self.history.current_version();
        let changed = self.history.undo(&mut self.state)?;
        if !changed {
            return Ok(false);
        }
        let staged = match self.stage_selection(gpu, &source, &self.state.selected) {
            Ok(selection) => selection,
            Err(error) => {
                self.history.seek(&mut self.state, before)?;
                return Err(error);
            }
        };
        self.selection = staged;
        Ok(true)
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
        let before = self.history.current_version();
        let changed = self.history.redo(&mut self.state)?;
        if !changed {
            return Ok(false);
        }
        let staged = match self.stage_selection(gpu, &source, &self.state.selected) {
            Ok(selection) => selection,
            Err(error) => {
                self.history.seek(&mut self.state, before)?;
                return Err(error);
            }
        };
        self.selection = staged;
        Ok(true)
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
        let before = self.history.current_version();
        self.history.seek(&mut self.state, version)?;
        let staged = match self.stage_selection(gpu, &source, &self.state.selected) {
            Ok(selection) => selection,
            Err(error) => {
                self.history.seek(&mut self.state, before)?;
                return Err(error);
            }
        };
        self.selection = staged;
        Ok(())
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

    fn stage_selection(
        &self,
        gpu: &Gpu,
        source: &LockedInstance<'_>,
        selected: &BTreeSet<StablePointId>,
    ) -> Result<SelectionSet, EditCommandError> {
        let mut staged = self.selection.clone();
        staged
            .replace_ids(gpu, source, selected.iter().copied())
            .map_err(|error| EditCommandError::Selection(error.to_string()))?;
        Ok(staged)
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
            before: before.clone(),
            after: after.clone(),
            modifier,
            key: Some(0x159),
            label: "test-transform",
            failures: FailurePlan::default(),
        }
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
