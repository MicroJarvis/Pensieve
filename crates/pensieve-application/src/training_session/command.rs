//! Transactional command history for editor state.
//!
//! Commands carry the small delta needed to apply and reverse an edit. The
//! history only owns command objects, so large source assets and GPU resources
//! stay outside the history. `S: Clone` is used for a temporary failure
//! checkpoint. Editor state should therefore keep source and GPU allocations
//! behind shared handles and clone only its cheap publication metadata.

use std::{any::Any, error::Error, fmt};

/// The path that failed while processing a command history request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HistoryOperation {
    Execute,
    Coalesce,
    Undo,
    Redo,
    Seek,
}

/// A cursor movement that closes the current interaction on success.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HistoryMove {
    Undo,
    Redo,
    Seek(u64),
}

/// An error returned by a command history operation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HistoryError {
    Command {
        operation: HistoryOperation,
        index: usize,
        message: String,
    },
    UnknownVersion(u64),
    VersionExhausted,
}

impl fmt::Display for HistoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Command {
                operation,
                index,
                message,
            } => write!(
                f,
                "command history {operation:?} failed at {index}: {message}"
            ),
            Self::UnknownVersion(version) => write!(f, "unknown history version {version}"),
            Self::VersionExhausted => f.write_str("command history version exhausted"),
        }
    }
}

impl Error for HistoryError {}

/// The result of asking a command to coalesce a subsequent command.
///
/// `Failed` is distinct from `NotApplicable`. A failed merge aborts the whole
/// transaction and leaves both the state and history unchanged.
pub enum CoalesceResult<S> {
    Merged(Box<dyn Command<S>>),
    NotApplicable,
    Failed(String),
}

/// A reversible, incremental edit.
///
/// Methods take `&self` so a failed operation cannot leave command-internal
/// bookkeeping half-mutated. A command should stage any state changes before
/// publishing them, while `CommandHistory` restores the temporary state
/// checkpoint if a command returns an error after partial writes.
pub trait Command<S>: 'static {
    /// Apply the command to the live state.
    fn apply(&self, state: &mut S) -> Result<(), String>;

    /// Reverse the command from the live state.
    fn undo(&self, state: &mut S) -> Result<(), String>;

    /// Re-apply the command. Commands with a distinct redo path may override
    /// this method.
    fn redo(&self, state: &mut S) -> Result<(), String> {
        self.apply(state)
    }

    /// Interaction key used for implicit coalescing. Include the operation and
    /// object identity in the key when separate objects must never merge.
    fn merge_key(&self) -> Option<u64> {
        None
    }

    /// Human-readable metadata retained with the history record.
    fn label(&self) -> &str {
        "command"
    }

    /// Serialized delta bytes retained by this command. Large source assets
    /// and GPU resources must stay outside the command object.
    fn payload_bytes(&self) -> usize {
        0
    }

    /// Build one replacement command from two already-applied commands.
    /// Implementations must leave `self` unchanged when returning `Failed`.
    fn coalesce(&self, _next: &dyn Command<S>) -> CoalesceResult<S> {
        CoalesceResult::NotApplicable
    }

    /// Downcasting is an extension point for command families that merge
    /// typed deltas.
    fn as_any(&self) -> &dyn Any;
}

/// Immutable metadata for one currently reachable history entry.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HistoryRecord {
    pub version: u64,
    pub label: String,
    pub merge_key: Option<u64>,
    pub transaction_group: Option<u64>,
    pub payload_bytes: usize,
}

struct Entry<S> {
    command: Box<dyn Command<S>>,
    record: HistoryRecord,
    generation: u64,
}

/// A linear, branch-pruning command history with monotonic versions.
pub struct CommandHistory<S> {
    entries: Vec<Entry<S>>,
    cursor: usize,
    next_version: u64,
    generation: u64,
    transaction_group: Option<u64>,
}

impl<S> Default for CommandHistory<S> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            cursor: 0,
            next_version: 1,
            generation: 0,
            transaction_group: None,
        }
    }
}

impl<S: 'static> CommandHistory<S> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn cursor(&self) -> usize {
        self.cursor
    }

    pub fn undo_len(&self) -> usize {
        self.cursor
    }

    pub fn redo_len(&self) -> usize {
        self.entries.len().saturating_sub(self.cursor)
    }

    pub fn can_undo(&self) -> bool {
        self.cursor != 0
    }

    pub fn can_redo(&self) -> bool {
        self.cursor != self.entries.len()
    }

    /// Version zero is the initial state. Versions of pruned or coalesced
    /// entries are intentionally absent.
    pub fn current_version(&self) -> u64 {
        self.cursor
            .checked_sub(1)
            .and_then(|index| self.entries.get(index))
            .map_or(0, |entry| entry.record.version)
    }

    /// The next monotonic version that will be assigned to a successful
    /// command. It is observable for branch and allocation diagnostics.
    pub fn next_version(&self) -> u64 {
        self.next_version
    }

    /// Interaction boundary shared by the implicit key and explicit group.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn transaction_group(&self) -> Option<u64> {
        self.transaction_group
    }

    pub fn records(&self) -> Vec<HistoryRecord> {
        self.entries
            .iter()
            .map(|entry| entry.record.clone())
            .collect()
    }

    /// Live entry slots, including the redo branch. Excludes spare capacity.
    pub fn entry_bytes(&self) -> usize {
        std::mem::size_of_val(self.entries.as_slice())
    }

    /// Includes unused entry slots. Commands and label allocations are separate.
    pub fn entry_capacity_bytes(&self) -> usize {
        self.entries.capacity() * size_of::<Entry<S>>()
    }

    /// Read-only inspection of actual payloads, including reachable redo entries.
    pub fn commands(&self) -> impl DoubleEndedIterator<Item = (&dyn Command<S>, &HistoryRecord)> {
        self.entries
            .iter()
            .map(|entry| (entry.command.as_ref(), &entry.record))
    }

    pub fn valid_versions(&self) -> Vec<u64> {
        std::iter::once(0)
            .chain(self.entries.iter().map(|entry| entry.record.version))
            .collect()
    }

    /// Start a named transaction group. Commands in the same group may merge
    /// even when they have no interaction key.
    pub fn begin_transaction(&mut self, group: u64) -> Result<(), HistoryError> {
        self.generation = self.next_generation()?;
        self.transaction_group = Some(group);
        Ok(())
    }

    /// End the current explicit group and prevent the next command from
    /// merging with the previous command.
    pub fn end_transaction(&mut self) -> Result<(), HistoryError> {
        self.generation = self.next_generation()?;
        self.transaction_group = None;
        Ok(())
    }

    /// Execute and append a command, coalescing it with the current entry when
    /// the interaction key or explicit transaction group allows it.
    pub fn execute<C>(&mut self, state: &mut S, command: C) -> Result<u64, HistoryError>
    where
        S: Clone,
        C: Command<S>,
    {
        self.execute_boxed(state, Box::new(command))
    }

    pub fn execute_boxed(
        &mut self,
        state: &mut S,
        command: Box<dyn Command<S>>,
    ) -> Result<u64, HistoryError>
    where
        S: Clone,
    {
        self.execute_boxed_with(
            state,
            command,
            |previous, next| previous.coalesce(next),
            |_| Ok(()),
        )
        .map(|(v, ())| v)
    }

    /// Use an ephemeral merge context (for example a locked evaluator).
    /// The callback runs only after the ordinary interaction and branch checks.
    /// Stage dependent resources after the merge succeeds, before publishing
    /// the version, replacing an entry, or truncating a branch.
    pub fn execute_boxed_with<R, E: From<HistoryError>>(
        &mut self,
        state: &mut S,
        command: Box<dyn Command<S>>,
        merge: impl FnOnce(&dyn Command<S>, &dyn Command<S>) -> CoalesceResult<S>,
        stage: impl FnOnce(&S) -> Result<R, E>,
    ) -> Result<(u64, R), E>
    where
        S: Clone,
    {
        if self.next_version == u64::MAX {
            return Err(HistoryError::VersionExhausted.into());
        }
        let checkpoint = state.clone();
        if let Err(message) = command.apply(state) {
            *state = checkpoint;
            return Err(HistoryError::Command {
                operation: HistoryOperation::Execute,
                index: self.cursor,
                message,
            }
            .into());
        }

        let version = self.next_version;
        let record = HistoryRecord {
            version,
            label: command.label().to_owned(),
            merge_key: command.merge_key(),
            transaction_group: self.transaction_group,
            payload_bytes: command.payload_bytes(),
        };
        let previous_index = self.cursor.checked_sub(1);
        let can_merge = self.cursor == self.entries.len()
            && previous_index.is_some_and(|index| {
                let previous = &self.entries[index];
                previous.generation == self.generation
                    && if self.transaction_group.is_some() {
                        previous.record.transaction_group == self.transaction_group
                    } else {
                        previous.record.transaction_group.is_none()
                            && record.merge_key.is_some()
                            && previous.record.merge_key == record.merge_key
                    }
            });

        let replacement = if let Some(index) = previous_index.filter(|_| can_merge) {
            match merge(self.entries[index].command.as_ref(), command.as_ref()) {
                CoalesceResult::Merged(merged) => Some((index, merged)),
                CoalesceResult::NotApplicable => None,
                CoalesceResult::Failed(message) => {
                    *state = checkpoint;
                    return Err(HistoryError::Command {
                        operation: HistoryOperation::Coalesce,
                        index,
                        message,
                    }
                    .into());
                }
            }
        } else {
            None
        };

        let resource = match stage(state) {
            Ok(resource) => resource,
            Err(error) => {
                *state = checkpoint;
                return Err(error);
            }
        };
        if let Some((index, merged)) = replacement {
            let mut record = record;
            record.payload_bytes = merged.payload_bytes();
            self.entries[index] = Entry {
                command: merged,
                record,
                generation: self.generation,
            };
            self.next_version += 1;
            return Ok((version, resource));
        }

        // Redo entries are discarded only after the new command has fully
        // succeeded. A failed command therefore preserves the old branch.
        self.entries.truncate(self.cursor);
        self.entries.push(Entry {
            command,
            record,
            generation: self.generation,
        });
        self.cursor = self.entries.len();
        self.next_version += 1;
        Ok((version, resource))
    }

    pub fn undo(&mut self, state: &mut S) -> Result<bool, HistoryError>
    where
        S: Clone,
    {
        self.navigate(state, HistoryMove::Undo, |_| Ok(()))
            .map(|result| result.is_some())
    }

    pub fn redo(&mut self, state: &mut S) -> Result<bool, HistoryError>
    where
        S: Clone,
    {
        self.navigate(state, HistoryMove::Redo, |_| Ok(()))
            .map(|result| result.is_some())
    }

    pub fn seek(&mut self, state: &mut S, version: u64) -> Result<(), HistoryError>
    where
        S: Clone,
    {
        self.navigate(state, HistoryMove::Seek(version), |_| Ok(()))
            .map(|_| ())
    }

    /// Replay on one private checkpoint and stage any dependent resource
    /// (such as a GPU selection) before publishing the new state and cursor.
    /// A no-op returns None without calling stage or closing the interaction.
    pub fn navigate<R, E>(
        &mut self,
        state: &mut S,
        movement: HistoryMove,
        stage: impl FnOnce(&S) -> Result<R, E>,
    ) -> Result<Option<R>, E>
    where
        S: Clone,
        E: From<HistoryError>,
    {
        let (target, operation) = match movement {
            HistoryMove::Undo if self.can_undo() => (self.cursor - 1, HistoryOperation::Undo),
            HistoryMove::Redo if self.can_redo() => (self.cursor + 1, HistoryOperation::Redo),
            HistoryMove::Undo | HistoryMove::Redo => return Ok(None),
            HistoryMove::Seek(version) if version == self.current_version() => return Ok(None),
            HistoryMove::Seek(0) => (0, HistoryOperation::Seek),
            HistoryMove::Seek(version) => {
                let index = self
                    .entries
                    .binary_search_by_key(&version, |entry| entry.record.version)
                    .map_err(|_| HistoryError::UnknownVersion(version))?;
                (index + 1, HistoryOperation::Seek)
            }
        };
        let generation = self.next_generation()?;
        let mut staged = state.clone();
        for index in (target..self.cursor).rev() {
            self.entries[index]
                .command
                .undo(&mut staged)
                .map_err(|message| HistoryError::Command {
                    operation,
                    index,
                    message,
                })?;
        }
        for (index, entry) in self
            .entries
            .iter()
            .enumerate()
            .take(target)
            .skip(self.cursor)
        {
            entry
                .command
                .redo(&mut staged)
                .map_err(|message| HistoryError::Command {
                    operation,
                    index,
                    message,
                })?;
        }
        let resource = stage(&staged)?;
        *state = staged;
        self.cursor = target;
        self.generation = generation;
        Ok(Some(resource))
    }

    pub fn checkout(&mut self, state: &mut S, version: u64) -> Result<(), HistoryError>
    where
        S: Clone,
    {
        self.seek(state, version)
    }

    fn next_generation(&self) -> Result<u64, HistoryError> {
        self.generation
            .checked_add(1)
            .ok_or(HistoryError::VersionExhausted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug, Eq, PartialEq)]
    struct State {
        value: i32,
        selected: bool,
        application_mode: u8,
    }

    #[derive(Clone)]
    struct Delta {
        before: i32,
        after: i32,
        key: Option<u64>,
        label: &'static str,
        fail_apply: bool,
        fail_undo: bool,
        fail_redo: bool,
        fail_merge: bool,
    }

    impl Delta {
        fn new(before: i32, after: i32, key: Option<u64>) -> Self {
            Self {
                before,
                after,
                key,
                label: "delta",
                fail_apply: false,
                fail_undo: false,
                fail_redo: false,
                fail_merge: false,
            }
        }
    }

    impl Command<State> for Delta {
        fn apply(&self, state: &mut State) -> Result<(), String> {
            state.value = self.after;
            if self.fail_apply {
                state.selected = true;
                return Err("injected apply failure".into());
            }
            Ok(())
        }

        fn undo(&self, state: &mut State) -> Result<(), String> {
            state.value = self.before;
            if self.fail_undo {
                state.application_mode = 7;
                return Err("injected undo failure".into());
            }
            Ok(())
        }

        fn redo(&self, state: &mut State) -> Result<(), String> {
            state.value = self.after;
            if self.fail_redo {
                state.application_mode = 8;
                return Err("injected redo failure".into());
            }
            Ok(())
        }

        fn merge_key(&self) -> Option<u64> {
            self.key
        }

        fn label(&self) -> &str {
            self.label
        }

        fn coalesce(&self, next: &dyn Command<State>) -> CoalesceResult<State> {
            let Some(next) = next.as_any().downcast_ref::<Self>() else {
                return CoalesceResult::NotApplicable;
            };
            if self.fail_merge {
                return CoalesceResult::Failed("injected merge failure".into());
            }
            CoalesceResult::Merged(Box::new(Self {
                before: self.before,
                after: next.after,
                key: self.key,
                label: self.label,
                fail_apply: false,
                fail_undo: self.fail_undo,
                fail_redo: next.fail_redo,
                fail_merge: false,
            }))
        }

        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    fn initial_state() -> State {
        State {
            value: 0,
            selected: false,
            application_mode: 1,
        }
    }

    #[test]
    fn coalesces_same_interaction_and_undoes_once() {
        let mut history = CommandHistory::new();
        let mut state = initial_state();
        history
            .execute(&mut state, Delta::new(0, 1, Some(4)))
            .unwrap();
        history
            .execute(&mut state, Delta::new(1, 2, Some(4)))
            .unwrap();
        history
            .execute(&mut state, Delta::new(2, 3, Some(4)))
            .unwrap();
        assert_eq!(state.value, 3);
        assert_eq!(history.len(), 1);
        assert_eq!(history.undo_len(), 1);
        history.undo(&mut state).unwrap();
        assert_eq!(state.value, 0);
        history.redo(&mut state).unwrap();
        assert_eq!(state.value, 3);
    }

    #[test]
    fn keys_groups_and_boundaries_control_merging() {
        let mut history = CommandHistory::new();
        let mut state = initial_state();
        history
            .execute(&mut state, Delta::new(0, 1, Some(1)))
            .unwrap();
        history
            .execute(&mut state, Delta::new(1, 2, Some(2)))
            .unwrap();
        history
            .execute(&mut state, Delta::new(2, 3, Some(1)))
            .unwrap();
        assert_eq!(history.len(), 3);
        history.begin_transaction(9).unwrap();
        history.execute(&mut state, Delta::new(3, 4, None)).unwrap();
        history
            .execute(&mut state, Delta::new(4, 5, Some(99)))
            .unwrap();
        history.end_transaction().unwrap();
        assert_eq!(history.len(), 4);
        assert_eq!(history.records()[3].transaction_group, Some(9));
    }

    #[test]
    fn branching_prunes_redo_and_keeps_versions_monotonic() {
        let mut history = CommandHistory::new();
        let mut state = initial_state();
        let a = history.execute(&mut state, Delta::new(0, 1, None)).unwrap();
        let b = history.execute(&mut state, Delta::new(1, 2, None)).unwrap();
        let c = history.execute(&mut state, Delta::new(2, 3, None)).unwrap();
        history.seek(&mut state, a).unwrap();
        assert_eq!(history.redo_len(), 2);
        let d = history.execute(&mut state, Delta::new(1, 4, None)).unwrap();
        assert_eq!(state.value, 4);
        assert_eq!(history.valid_versions(), vec![0, a, d]);
        assert!(d > c && c > b);
        assert_eq!(
            history.seek(&mut state, b),
            Err(HistoryError::UnknownVersion(b))
        );
        assert_eq!(state.value, 4);
    }

    #[test]
    fn same_key_after_two_undos_preserves_branch_base() {
        let mut history = CommandHistory::new();
        let mut state = initial_state();
        for key in 1..=3 {
            let before = state.value;
            let mut command = Delta::new(before, before + 10, Some(key));
            // Calling A's merge callback after undo would fail the new branch.
            command.fail_merge = key == 1;
            history.execute(&mut state, command).unwrap();
        }
        history.undo(&mut state).unwrap();
        history.undo(&mut state).unwrap();
        assert_eq!((history.generation(), history.redo_len()), (2, 2));
        let records = history.records();
        let mut failed = Delta::new(10, 40, Some(1));
        failed.fail_apply = true;
        assert!(history.execute(&mut state, failed).is_err());
        assert_eq!(history.records(), records);
        assert_eq!(
            (history.next_version(), history.generation(), state.value),
            (4, 2, 10)
        );
        history
            .execute(&mut state, Delta::new(10, 40, Some(1)))
            .unwrap();
        assert_eq!(history.valid_versions(), [0, 1, 4]);
        assert_eq!((history.redo_len(), state.value), (0, 40));
        history.undo(&mut state).unwrap();
        assert_eq!((history.current_version(), state.value), (1, 10));
    }

    #[test]
    fn same_key_after_round_trip_starts_new_interaction() {
        for seek in [false, true] {
            let mut history = CommandHistory::new();
            let mut state = initial_state();
            history
                .execute(&mut state, Delta::new(0, 10, Some(1)))
                .unwrap();
            if seek {
                history.seek(&mut state, 0).unwrap();
                history.checkout(&mut state, 1).unwrap();
            } else {
                history.undo(&mut state).unwrap();
                history.redo(&mut state).unwrap();
            }
            assert_eq!(history.generation(), 2);
            history
                .execute(&mut state, Delta::new(10, 40, Some(1)))
                .unwrap();
            assert_eq!(history.valid_versions(), [0, 1, 2]);
            history.undo(&mut state).unwrap();
            assert_eq!((history.current_version(), state.value), (1, 10));
        }
    }

    #[test]
    fn generation_exhaustion_rejects_moves_but_allows_noops() {
        let mut history = CommandHistory::new();
        let mut state = initial_state();
        history.begin_transaction(42).unwrap();
        history
            .execute(&mut state, Delta::new(0, 10, None))
            .unwrap();
        history.generation = u64::MAX;
        assert!(!history.redo(&mut state).unwrap());
        history.seek(&mut state, 1).unwrap();
        assert_eq!(
            history.undo(&mut state),
            Err(HistoryError::VersionExhausted)
        );
        assert_eq!(
            history.checkout(&mut state, 0),
            Err(HistoryError::VersionExhausted)
        );
        assert_eq!(
            history.end_transaction(),
            Err(HistoryError::VersionExhausted)
        );
        assert_eq!((history.current_version(), state.value), (1, 10));
        assert_eq!(
            (history.generation(), history.transaction_group()),
            (u64::MAX, Some(42))
        );
    }

    #[test]
    fn failed_execute_and_merge_restore_state_and_history() {
        let mut history = CommandHistory::new();
        let mut state = initial_state();
        let mut first = Delta::new(0, 1, Some(1));
        first.fail_merge = true;
        history.execute(&mut state, first).unwrap();
        let records = history.records();
        let version = history.current_version();
        let mut failed = Delta::new(1, 2, Some(2));
        failed.fail_apply = true;
        assert!(matches!(
            history.execute(&mut state, failed),
            Err(HistoryError::Command {
                operation: HistoryOperation::Execute,
                ..
            })
        ));
        assert_eq!(
            state,
            State {
                value: 1,
                ..initial_state()
            }
        );
        assert_eq!(history.records(), records);
        assert_eq!(history.current_version(), version);

        let mut merge_failure = Delta::new(1, 3, Some(1));
        merge_failure.fail_merge = true;
        assert!(matches!(
            history.execute(&mut state, merge_failure),
            Err(HistoryError::Command {
                operation: HistoryOperation::Coalesce,
                ..
            })
        ));
        assert_eq!(
            state,
            State {
                value: 1,
                ..initial_state()
            }
        );
        assert_eq!(history.records(), records);
    }

    #[test]
    fn failures_in_undo_redo_and_seek_are_atomic() {
        let mut history = CommandHistory::new();
        let mut state = initial_state();
        let first = history.execute(&mut state, Delta::new(0, 1, None)).unwrap();
        let second = Delta::new(1, 2, None);
        history.execute(&mut state, second).unwrap();
        let mut failing_undo = Delta::new(2, 3, None);
        failing_undo.fail_undo = true;
        history.execute(&mut state, failing_undo).unwrap();
        let before = state.clone();
        assert!(matches!(
            history.undo(&mut state),
            Err(HistoryError::Command {
                operation: HistoryOperation::Undo,
                ..
            })
        ));
        assert_eq!(state, before);
        assert_eq!(history.current_version(), 3);
        assert_eq!(history.generation(), 0);

        let before = state.clone();
        assert!(matches!(
            history.seek(&mut state, first),
            Err(HistoryError::Command {
                operation: HistoryOperation::Seek,
                ..
            })
        ));
        assert_eq!(state, before);

        assert_eq!(history.generation(), 0);
        let mut redo_history = CommandHistory::new();
        let mut redo_state = initial_state();
        let first = redo_history
            .execute(&mut redo_state, Delta::new(0, 1, None))
            .unwrap();
        let mut second = Delta::new(1, 2, None);
        second.fail_redo = true;
        let second_version = redo_history.execute(&mut redo_state, second).unwrap();
        redo_history.undo(&mut redo_state).unwrap();
        let before = redo_state.clone();
        assert!(matches!(
            redo_history.redo(&mut redo_state),
            Err(HistoryError::Command {
                operation: HistoryOperation::Redo,
                ..
            })
        ));
        assert_eq!(redo_state, before);
        assert!(matches!(
            redo_history.seek(&mut redo_state, second_version),
            Err(HistoryError::Command {
                operation: HistoryOperation::Seek,
                ..
            })
        ));
        assert_eq!(redo_state, before);
        assert_eq!(redo_history.current_version(), first);
        assert_eq!(redo_history.generation(), 1);
    }

    #[test]
    fn invalid_seek_and_empty_undo_are_side_effect_free() {
        let mut history = CommandHistory::new();
        let mut state = initial_state();
        assert!(!history.undo(&mut state).unwrap());
        assert_eq!(
            history.seek(&mut state, 42),
            Err(HistoryError::UnknownVersion(42))
        );
        assert_eq!(state, initial_state());
    }
}
