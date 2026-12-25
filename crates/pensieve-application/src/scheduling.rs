//! Cooperative scheduling on one GPU owner. Poll only between completed operations.

#[derive(Debug, PartialEq, Eq)]
pub enum Work<T> {
    Render { sequence: u64, pose: T },
    Train,
    Idle,
}

/// One pending camera, ordered by input sequence even across late deliveries.
pub struct Scheduler<T> {
    newest: Option<u64>,
    pending: Option<T>,
}

impl<T> Default for Scheduler<T> {
    fn default() -> Self {
        Self {
            newest: None,
            pending: None,
        }
    }
}

impl<T> Scheduler<T> {
    /// Returns the sequence discarded, including a stale incoming request.
    pub fn request(&mut self, sequence: u64, pose: T) -> Option<u64> {
        if self.newest.is_some_and(|last| last >= sequence) {
            return Some(sequence);
        }
        let previous = self.newest.replace(sequence);
        self.pending.replace(pose).and(previous)
    }

    /// Call after draining inputs due at this boundary. Never queue future steps.
    pub fn dispatch(&mut self, training: bool) -> Work<T> {
        match self.pending.take() {
            Some(pose) => Work::Render {
                sequence: self.newest.unwrap(),
                pose,
            },
            None if training => Work::Train,
            None => Work::Idle,
        }
    }
}

#[test]
fn latest_at_step_boundary_then_resume() {
    let mut scheduler = Scheduler::default();
    assert_eq!(scheduler.dispatch(false), Work::Idle);
    assert_eq!(scheduler.dispatch(true), Work::Train);
    assert_eq!(scheduler.request(0, "first"), None);
    assert_eq!(scheduler.request(2, "last"), Some(0));
    assert_eq!(scheduler.request(1, "late"), Some(1));
    assert_eq!(
        scheduler.dispatch(true),
        Work::Render {
            sequence: 2,
            pose: "last"
        }
    );
    assert_eq!(scheduler.request(2, "duplicate"), Some(2));
    assert_eq!(scheduler.dispatch(true), Work::Train);
    assert_eq!(scheduler.dispatch(true), Work::Train);
    assert_eq!(scheduler.request(u64::MAX, "browse"), None);
    assert_eq!(
        scheduler.dispatch(false),
        Work::Render {
            sequence: u64::MAX,
            pose: "browse"
        }
    );
    assert_eq!(scheduler.dispatch(false), Work::Idle);
}
