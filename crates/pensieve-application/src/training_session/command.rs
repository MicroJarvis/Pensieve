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

    pub fn records(&self) -> Vec<HistoryRecord> {
        self.entries
            .iter()
            .map(|entry| entry.record.clone())
            .collect()
    }

    pub fn valid_versions(&self) -> Vec<u64> {
        std::iter::once(0)
            .chain(self.entries.iter().map(|entry| entry.record.version))
            .collect()
    }

    /// Start a named transaction group. Commands in the same group may merge
    /// even when they have no interaction key.
    pub fn begin_transaction(&mut self, group: u64) -> Result<(), HistoryError> {
        self.bump_generation()?;
        self.transaction_group = Some(group);
        Ok(())
    }

    /// End the current explicit group and prevent the next command from
    /// merging with the previous command.
    pub fn end_transaction(&mut self) -> Result<(), HistoryError> {
        self.bump_generation()?;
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
        if self.next_version == u64::MAX {
            return Err(HistoryError::VersionExhausted);
        }
        let checkpoint = state.clone();
        if let Err(message) = command.apply(state) {
            *state = checkpoint;
            return Err(HistoryError::Command {
                operation: HistoryOperation::Execute,
                index: self.cursor,
                message,
            });
        }

        let version = self.next_version;
        let record = HistoryRecord {
            version,
            label: command.label().to_owned(),
            merge_key: command.merge_key(),
            transaction_group: self.transaction_group,
        };
        let previous_index = self.cursor.checked_sub(1);
        let can_merge = previous_index.is_some_and(|index| {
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
            match self.entries[index].command.coalesce(command.as_ref()) {
                CoalesceResult::Merged(merged) => Some((index, merged)),
                CoalesceResult::NotApplicable => None,
                CoalesceResult::Failed(message) => {
                    *state = checkpoint;
                    return Err(HistoryError::Command {
                        operation: HistoryOperation::Coalesce,
                        index,
                        message,
                    });
                }
            }
        } else {
            None
        };

        if let Some((index, merged)) = replacement {
            // A successful command from a historical cursor starts a new
            // branch even when it coalesces with the cursor's last entry.
            self.entries.truncate(self.cursor);
            self.entries[index] = Entry {
                command: merged,
                record,
                generation: self.generation,
            };
            self.next_version += 1;
            return Ok(version);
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
        Ok(version)
    }

    pub fn undo(&mut self, state: &mut S) -> Result<bool, HistoryError>
    where
        S: Clone,
    {
        let Some(index) = self.cursor.checked_sub(1) else {
            return Ok(false);
        };
        let checkpoint = state.clone();
        if let Err(message) = self.entries[index].command.undo(state) {
            *state = checkpoint;
            return Err(HistoryError::Command {
                operation: HistoryOperation::Undo,
                index,
                message,
            });
        }
        self.cursor = index;
        Ok(true)
    }

    pub fn redo(&mut self, state: &mut S) -> Result<bool, HistoryError>
    where
        S: Clone,
    {
        let Some(index) = (self.cursor < self.entries.len()).then_some(self.cursor) else {
            return Ok(false);
        };
        let checkpoint = state.clone();
        if let Err(message) = self.entries[index].command.redo(state) {
            *state = checkpoint;
            return Err(HistoryError::Command {
                operation: HistoryOperation::Redo,
                index,
                message,
            });
        }
        self.cursor = index + 1;
        Ok(true)
    }

    /// Seek to any currently reachable version. The whole seek is atomic even
    /// if one of its intermediate undo or redo operations fails.
    pub fn seek(&mut self, state: &mut S, version: u64) -> Result<(), HistoryError>
    where
        S: Clone,
    {
        let target = self
            .entries
            .iter()
            .position(|entry| entry.record.version == version)
            .map_or_else(|| (version == 0).then_some(0), |index| Some(index + 1))
            .ok_or(HistoryError::UnknownVersion(version))?;
        if target == self.cursor {
            return Ok(());
        }

        let checkpoint = state.clone();
        let original_cursor = self.cursor;
        while self.cursor > target {
            let index = self.cursor - 1;
            if let Err(message) = self.entries[index].command.undo(state) {
                *state = checkpoint;
                self.cursor = original_cursor;
                return Err(HistoryError::Command {
                    operation: HistoryOperation::Seek,
                    index,
                    message,
                });
            }
            self.cursor -= 1;
        }
        while self.cursor < target {
            let index = self.cursor;
            if let Err(message) = self.entries[index].command.redo(state) {
                *state = checkpoint;
                self.cursor = original_cursor;
                return Err(HistoryError::Command {
                    operation: HistoryOperation::Seek,
                    index,
                    message,
                });
            }
            self.cursor += 1;
        }
        Ok(())
    }

    pub fn checkout(&mut self, state: &mut S, version: u64) -> Result<(), HistoryError>
    where
        S: Clone,
    {
        self.seek(state, version)
    }

    fn bump_generation(&mut self) -> Result<(), HistoryError> {
        self.generation = self
            .generation
            .checked_add(1)
            .ok_or(HistoryError::VersionExhausted)?;
        Ok(())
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
    fn coalescing_from_a_cursor_also_prunes_redo() {
        let mut history = CommandHistory::new();
        let mut state = initial_state();
        let a = history
            .execute(&mut state, Delta::new(0, 1, Some(7)))
            .unwrap();
        history
            .execute(&mut state, Delta::new(1, 2, Some(8)))
            .unwrap();
        let c = history
            .execute(&mut state, Delta::new(2, 3, Some(9)))
            .unwrap();
        history.seek(&mut state, a).unwrap();
        let d = history
            .execute(&mut state, Delta::new(1, 4, Some(7)))
            .unwrap();
        assert_eq!(state.value, 4);
        assert_eq!(history.redo_len(), 0);
        assert_eq!(history.valid_versions(), vec![0, d]);
        assert!(d > c);
        history.undo(&mut state).unwrap();
        assert_eq!(state.value, 0);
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

        let before = state.clone();
        assert!(matches!(
            history.seek(&mut state, first),
            Err(HistoryError::Command {
                operation: HistoryOperation::Seek,
                ..
            })
        ));
        assert_eq!(state, before);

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
