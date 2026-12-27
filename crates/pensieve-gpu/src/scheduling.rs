//! Cooperative priority scheduling for the single registered GPU owner.
//!
//! A boundary is the only place where a new operation may be admitted. The
//! current operation must finish before another one is selected, which makes
//! training-step and edit ordering explicit while leaving GPU completion
//! callbacks free to arrive later or be stale.

use std::collections::VecDeque;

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
struct Flight {
    priority: Priority,
    token: u64,
}

/// One pending camera is retained, and it is always the newest sequence.
/// Other operations retain FIFO order within their own priority.
pub struct Scheduler<T> {
    newest_camera: Option<u64>,
    pending_camera: Option<(u64, T)>,
    edits: VecDeque<u64>,
    training: bool,
    saves: VecDeque<u64>,
    background: VecDeque<u64>,
    in_flight: Option<Flight>,
}

impl<T> Default for Scheduler<T> {
    fn default() -> Self {
        Self {
            newest_camera: None,
            pending_camera: None,
            edits: VecDeque::new(),
            training: false,
            saves: VecDeque::new(),
            background: VecDeque::new(),
            in_flight: None,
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
            in_flight: self.in_flight.map(|flight| flight.priority),
        }
    }

    /// Select the strict priority order at a legal GPU boundary. The returned
    /// operation owns the in-flight slot until `complete` accepts its token.
    pub fn dispatch_boundary(&mut self) -> Option<Work<T>> {
        if self.in_flight.is_some() {
            return None;
        }
        let work = if let Some((sequence, pose)) = self.pending_camera.take() {
            Work::Render { sequence, pose }
        } else if let Some(sequence) = self.edits.pop_front() {
            Work::Edit { sequence }
        } else if self.training {
            self.training = false;
            Work::Train
        } else if let Some(batch) = self.saves.pop_front() {
            Work::Save { batch }
        } else {
            let task = self.background.pop_front()?;
            Work::Background { task }
        };
        self.in_flight = Some(Flight::from_work(&work));
        Some(work)
    }

    /// Preserve the original camera/training probe API for callers that do
    /// not yet own completion callbacks. Product code uses `dispatch_boundary`.
    pub fn dispatch(&mut self, training_ready: bool) -> Work<T> {
        if let Some((sequence, pose)) = self.pending_camera.take() {
            Work::Render { sequence, pose }
        } else if let Some(sequence) = self.edits.pop_front() {
            Work::Edit { sequence }
        } else if training_ready || self.training {
            self.training = false;
            Work::Train
        } else if let Some(batch) = self.saves.pop_front() {
            Work::Save { batch }
        } else if let Some(task) = self.background.pop_front() {
            Work::Background { task }
        } else {
            Work::Idle
        }
    }

    /// Complete a task only if the callback still belongs to the active slot.
    /// A stale callback cannot unlock a newer operation.
    pub fn complete(&mut self, work: &Work<T>, success: bool) -> bool {
        let Some(expected) = self.in_flight else {
            return false;
        };
        let actual = Flight::from_work(work);
        if expected != actual {
            return false;
        }
        self.in_flight = None;
        success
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

impl Flight {
    fn from_work<T>(work: &Work<T>) -> Self {
        match work {
            Work::Render { sequence, .. } => Self {
                priority: Priority::Camera,
                token: *sequence,
            },
            Work::Edit { sequence } => Self {
                priority: Priority::Edit,
                token: *sequence,
            },
            Work::Train => Self {
                priority: Priority::Training,
                token: 0,
            },
            Work::Save { batch } => Self {
                priority: Priority::Save,
                token: *batch,
            },
            Work::Background { task } => Self {
                priority: Priority::Background,
                token: *task,
            },
            Work::Idle => panic!("idle work cannot be in flight"),
        }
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
}
