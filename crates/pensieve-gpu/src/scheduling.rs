//! Cooperative priority scheduling for the single registered GPU owner.
//!
//! A boundary is the only place where a new operation may be admitted. The
//! current operation must finish before another one is selected, which makes
//! training-step and edit ordering explicit while leaving GPU completion
//! callbacks free to arrive later or be stale.

use std::{
    collections::VecDeque,
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT_SCHEDULER_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum Priority {
    Camera,
    Edit,
    Training,
    Save,
    Background,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Work<T> {
    Render { sequence: u64, pose: T },
    Edit { sequence: u64 },
    Train,
    Save { batch: u64 },
    Background { task: u64 },
    Idle,
}

impl<T> Work<T> {
    pub fn priority(&self) -> Option<Priority> {
        match self {
            Self::Render { .. } => Some(Priority::Camera),
            Self::Edit { .. } => Some(Priority::Edit),
            Self::Train => Some(Priority::Training),
            Self::Save { .. } => Some(Priority::Save),
            Self::Background { .. } => Some(Priority::Background),
            Self::Idle => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct QueueState {
    pub camera: bool,
    pub edits: usize,
    pub training: bool,
    pub saves: usize,
    pub background: usize,
    pub in_flight: Option<Priority>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Flight {
    Legacy { priority: Priority, work_token: u64 },
    Ticket(DispatchToken),
}

/// Opaque identity for a dispatched operation.
///
/// The legacy [`Work`] value remains available for Studio and callers that
/// already complete synchronously. Product paths that receive callbacks use
/// [`Dispatch`], which also carries the scheduler instance identity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DispatchToken {
    scheduler_id: u64,
    priority: Priority,
    token: u64,
}

/// A work item together with the scheduler identity that admitted it.
#[derive(Debug, PartialEq, Eq)]
pub struct Dispatch<T> {
    work: Work<T>,
    token: DispatchToken,
}

impl<T> Dispatch<T> {
    pub fn work(&self) -> &Work<T> {
        &self.work
    }

    pub fn into_work(self) -> Work<T> {
        self.work
    }

    pub fn token(&self) -> DispatchToken {
        self.token
    }
}

/// One pending camera is retained, and it is always the newest sequence.
/// Other operations retain FIFO order within their own priority.
pub struct Scheduler<T> {
    scheduler_id: u64,
    next_token: Option<u64>,
    newest_camera: Option<u64>,
    pending_camera: Option<(u64, T)>,
    edits: VecDeque<u64>,
    training: bool,
    saves: VecDeque<u64>,
    background: VecDeque<u64>,
    in_flight: Option<Flight>,
    camera_streak: u8,
}

impl<T> Default for Scheduler<T> {
    fn default() -> Self {
        Self {
            scheduler_id: NEXT_SCHEDULER_ID
                .try_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                    current.checked_add(1)
                })
                .expect("GPU scheduler identity exhausted"),
            next_token: Some(1),
            newest_camera: None,
            pending_camera: None,
            edits: VecDeque::new(),
            training: false,
            saves: VecDeque::new(),
            background: VecDeque::new(),
            in_flight: None,
            camera_streak: 0,
        }
    }
}

impl<T> Scheduler<T> {
    /// Queue a camera pose. The returned sequence was discarded, either
    /// because it was already superseded or because it was stale on arrival.
    pub fn request_camera(&mut self, sequence: u64, pose: T) -> Option<u64> {
        if self.newest_camera.is_some_and(|last| last >= sequence) {
            return Some(sequence);
        }
        let previous = self.pending_camera.replace((sequence, pose));
        self.newest_camera = Some(sequence);
        previous.map(|(old, _)| old)
    }

    /// Compatibility spelling for existing viewport callers.
    pub fn request(&mut self, sequence: u64, pose: T) -> Option<u64> {
        self.request_camera(sequence, pose)
    }

    pub fn pending_camera(&self) -> Option<(u64, &T)> {
        self.pending_camera
            .as_ref()
            .map(|(sequence, pose)| (*sequence, pose))
    }

    pub fn request_edit(&mut self, sequence: u64) {
        self.edits.push_back(sequence);
    }

    pub fn request_training(&mut self) {
        self.training = true;
    }

    pub fn request_save(&mut self, batch: u64) {
        self.saves.push_back(batch);
    }

    pub fn request_background(&mut self, task: u64) {
        self.background.push_back(task);
    }

    pub fn state(&self) -> QueueState {
        QueueState {
            camera: self.pending_camera.is_some(),
            edits: self.edits.len(),
            training: self.training,
            saves: self.saves.len(),
            background: self.background.len(),
            in_flight: self.in_flight.map(|flight| match flight {
                Flight::Legacy { priority, .. } => priority,
                Flight::Ticket(token) => token.priority,
            }),
        }
    }

    /// Reserve a legacy slot for synchronous completion with `complete`.
    pub fn dispatch_boundary(&mut self) -> Option<Work<T>> {
        let Dispatch { work, token } = self.take_next()?;
        self.in_flight = Some(Flight::Legacy {
            priority: token.priority,
            work_token: legacy_token(&work),
        });
        Some(work)
    }

    /// Reserve a slot that can only be released with its instance-bound ticket.
    pub fn dispatch_ticket(&mut self) -> Option<Dispatch<T>> {
        let dispatch = self.take_next()?;
        self.in_flight = Some(Flight::Ticket(dispatch.token));
        Some(dispatch)
    }

    /// Admit only the newest camera request, leaving every structural queue
    /// untouched.  Edit snapshots use this path while they are pausing,
    /// paused, or locked so observation cannot consume Train, Edit, or Save.
    pub fn dispatch_camera_ticket(&mut self) -> Option<Dispatch<T>> {
        if self.in_flight.is_some() {
            return None;
        }
        let token = self.next_token?;
        let (sequence, pose) = self.pending_camera.take()?;
        self.next_token = token.checked_add(1);
        self.camera_streak = 0;
        let dispatch = Dispatch {
            work: Work::Render { sequence, pose },
            token: DispatchToken {
                scheduler_id: self.scheduler_id,
                priority: Priority::Camera,
                token,
            },
        };
        self.in_flight = Some(Flight::Ticket(dispatch.token));
        Some(dispatch)
    }

    fn take_next(&mut self) -> Option<Dispatch<T>> {
        if self.in_flight.is_some() {
            return None;
        }
        let token = self.next_token?;
        let work = self.dispatch(false);
        let priority = work.priority()?;
        self.next_token = token.checked_add(1);
        Some(Dispatch {
            work,
            token: DispatchToken {
                scheduler_id: self.scheduler_id,
                priority,
                token,
            },
        })
    }

    /// Preserve the original camera/training probe API for callers that do
    /// not yet own completion callbacks. Product code uses `dispatch_boundary`.
    pub fn dispatch(&mut self, training_ready: bool) -> Work<T> {
        let training_pending = training_ready || self.training;
        let other_work_pending = training_pending
            || !self.edits.is_empty()
            || !self.saves.is_empty()
            || !self.background.is_empty();
        if (self.camera_streak < 2 || !other_work_pending)
            && let Some((sequence, pose)) = self.pending_camera.take()
        {
            self.camera_streak += 1;
            Work::Render { sequence, pose }
        } else if let Some(sequence) = self.edits.pop_front() {
            self.camera_streak = 0;
            Work::Edit { sequence }
        } else if training_pending {
            self.training = false;
            self.camera_streak = 0;
            Work::Train
        } else if let Some(batch) = self.saves.pop_front() {
            self.camera_streak = 0;
            Work::Save { batch }
        } else if let Some(task) = self.background.pop_front() {
            self.camera_streak = 0;
            Work::Background { task }
        } else {
            self.camera_streak = 0;
            Work::Idle
        }
    }

    /// Complete only a legacy dispatch. A bare work value carries no ticket
    /// identity, even when borrowed from the currently active dispatch.
    pub fn complete(&mut self, work: &Work<T>, success: bool) -> bool {
        let Some(Flight::Legacy {
            priority,
            work_token,
        }) = self.in_flight
        else {
            return false;
        };
        if work.priority() != Some(priority) || legacy_token(work) != work_token {
            return false;
        }
        self.in_flight = None;
        success
    }

    /// Return whether a callback token still owns this scheduler's slot.
    pub fn ticket_is_current(&self, dispatch: &Dispatch<T>) -> bool {
        self.in_flight == Some(Flight::Ticket(dispatch.token))
    }

    /// Complete only the instance-bound operation represented by `dispatch`.
    pub fn complete_ticket(&mut self, dispatch: &Dispatch<T>, success: bool) -> bool {
        self.complete_ticket_checked(dispatch, success)
            .unwrap_or(false)
    }

    /// Complete an instance-bound ticket and distinguish an accepted failure
    /// from a stale ticket. The returned value is the worker result.
    pub fn complete_ticket_checked(
        &mut self,
        dispatch: &Dispatch<T>,
        success: bool,
    ) -> Option<bool> {
        if !self.ticket_is_current(dispatch) {
            return None;
        }
        self.in_flight = None;
        Some(success)
    }

    pub fn cancel_pending(&mut self, priority: Priority) -> usize {
        match priority {
            Priority::Camera => usize::from(self.pending_camera.take().is_some()),
            Priority::Edit => {
                let count = self.edits.len();
                self.edits.clear();
                count
            }
            Priority::Training => usize::from(std::mem::take(&mut self.training)),
            Priority::Save => {
                let count = self.saves.len();
                self.saves.clear();
                count
            }
            Priority::Background => {
                let count = self.background.len();
                self.background.clear();
                count
            }
        }
    }
}

fn legacy_token<T>(work: &Work<T>) -> u64 {
    match work {
        Work::Render { sequence, .. } => *sequence,
        Work::Edit { sequence } => *sequence,
        Work::Train => 0,
        Work::Save { batch } => *batch,
        Work::Background { task } => *task,
        Work::Idle => panic!("idle work cannot be in flight"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_priority_and_step_boundary() {
        let mut scheduler = Scheduler::default();
        scheduler.request_background(90);
        scheduler.request_save(80);
        scheduler.request_training();
        scheduler.request_edit(70);
        scheduler.request_camera(2, "new");
        scheduler.request_camera(1, "stale");
        assert!(scheduler.state().camera);

        let camera = scheduler.dispatch_boundary().unwrap();
        assert_eq!(
            camera,
            Work::Render {
                sequence: 2,
                pose: "new"
            }
        );
        assert!(scheduler.dispatch_boundary().is_none());
        assert!(scheduler.complete(&camera, true));

        let edit = scheduler.dispatch_boundary().unwrap();
        assert_eq!(edit, Work::Edit { sequence: 70 });
        assert!(scheduler.complete(&edit, true));
        let train = scheduler.dispatch_boundary().unwrap();
        assert_eq!(train, Work::Train);
        assert!(scheduler.complete(&train, true));
        let save = scheduler.dispatch_boundary().unwrap();
        assert_eq!(save, Work::Save { batch: 80 });
        assert!(scheduler.complete(&save, true));
        assert_eq!(
            scheduler.dispatch_boundary(),
            Some(Work::Background { task: 90 })
        );
    }

    #[test]
    fn camera_coalesces_pending_and_stale_completion_cannot_unlock() {
        let mut scheduler = Scheduler::default();
        scheduler.request_camera(1, "old");
        let old = scheduler.dispatch_boundary().unwrap();
        scheduler.request_camera(2, "new");
        scheduler.request_camera(3, "latest");
        assert!(scheduler.state().camera);
        assert!(!scheduler.complete(
            &Work::Render {
                sequence: 99,
                pose: "bad"
            },
            true
        ));
        assert_eq!(scheduler.state().in_flight, Some(Priority::Camera));
        assert!(scheduler.complete(&old, true));
        let latest = scheduler.dispatch_boundary().unwrap();
        assert_eq!(
            latest,
            Work::Render {
                sequence: 3,
                pose: "latest"
            }
        );
    }

    #[test]
    fn failure_cancel_empty_and_reschedule_are_safe() {
        let mut scheduler = Scheduler::<()>::default();
        scheduler.request_training();
        let train = scheduler.dispatch_boundary().unwrap();
        assert!(!scheduler.complete(&train, false));
        assert_eq!(scheduler.state().in_flight, None);
        scheduler.request_save(1);
        let save = scheduler.dispatch_boundary().unwrap();
        assert_eq!(save, Work::Save { batch: 1 });
        assert_eq!(scheduler.cancel_pending(Priority::Background), 0);
        assert_eq!(scheduler.cancel_pending(Priority::Save), 0);
        assert!(scheduler.complete(&save, true));
        assert_eq!(scheduler.dispatch_boundary(), None);
    }

    #[test]
    fn instance_bound_tickets_cannot_cross_scheduler_slots() {
        let mut first = Scheduler::<()>::default();
        let mut second = Scheduler::<()>::default();
        first.request_training();
        second.request_training();
        let first_train = first.dispatch_ticket().unwrap();
        let second_train = second.dispatch_ticket().unwrap();
        assert_eq!(first_train.work(), &Work::Train);
        assert_eq!(second_train.work(), &Work::Train);
        assert_ne!(first_train.token(), second_train.token());

        assert!(!second.complete_ticket(&first_train, true));
        assert!(second.ticket_is_current(&second_train));
        assert!(first.complete_ticket(&first_train, true));
        assert!(second.complete_ticket(&second_train, true));
    }

    #[test]
    fn training_tickets_are_unique_within_one_scheduler() {
        let mut scheduler = Scheduler::<()>::default();
        scheduler.request_training();
        let first = scheduler.dispatch_ticket().unwrap();
        assert!(scheduler.complete_ticket(&first, true));
        scheduler.request_training();
        let second = scheduler.dispatch_ticket().unwrap();
        assert_ne!(first.token().token, second.token().token);
        assert!(!scheduler.complete_ticket(&first, true));
        assert!(scheduler.ticket_is_current(&second));
        assert!(scheduler.complete_ticket(&second, true));
    }

    #[test]
    fn camera_burst_yields_to_training_without_dropping_latest_pose() {
        let mut scheduler = Scheduler::default();
        scheduler.request_training();
        scheduler.request_camera(1, "first");
        let first = scheduler.dispatch_boundary().unwrap();
        assert_eq!(
            first,
            Work::Render {
                sequence: 1,
                pose: "first"
            }
        );
        assert!(scheduler.complete(&first, true));

        scheduler.request_camera(2, "second");
        let second = scheduler.dispatch_boundary().unwrap();
        assert_eq!(
            second,
            Work::Render {
                sequence: 2,
                pose: "second"
            }
        );
        assert!(scheduler.complete(&second, true));

        scheduler.request_camera(3, "latest");
        let train = scheduler.dispatch_boundary().unwrap();
        assert_eq!(train, Work::Train);
        assert!(scheduler.complete(&train, true));
        let latest = scheduler.dispatch_boundary().unwrap();
        assert_eq!(
            latest,
            Work::Render {
                sequence: 3,
                pose: "latest"
            }
        );
    }

    #[test]
    fn legacy_work_cannot_release_a_training_ticket() {
        let mut scheduler = Scheduler::<()>::default();
        scheduler.request_training();
        let old = scheduler.dispatch_ticket().unwrap();
        assert!(scheduler.complete_ticket(&old, true));
        scheduler.request_training();
        let current = scheduler.dispatch_ticket().unwrap();
        scheduler.request_edit(41);
        let queued = scheduler.state();
        for work in [old.work(), current.work()] {
            for success in [true, false] {
                assert!(!scheduler.complete(work, success));
                assert!(scheduler.ticket_is_current(&current));
                assert!(scheduler.dispatch_boundary().is_none());
                assert_eq!(scheduler.state(), queued);
            }
        }
        assert_eq!(scheduler.complete_ticket_checked(&old, false), None);
        assert_eq!(
            scheduler.complete_ticket_checked(&current, true),
            Some(true)
        );

        let edit = scheduler.dispatch_boundary().unwrap();
        assert_eq!(edit, Work::Edit { sequence: 41 });
        assert!(!scheduler.complete_ticket(&current, true));
        assert!(scheduler.complete(&edit, true));
        scheduler.request_training();
        let legacy = scheduler.dispatch_boundary().unwrap();
        assert!(!scheduler.complete_ticket(&old, true));
        assert!(scheduler.complete(&legacy, true));
        assert_eq!(scheduler.state(), QueueState::default());
    }
}
