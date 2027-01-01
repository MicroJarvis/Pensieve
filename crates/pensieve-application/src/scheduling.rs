//! Application-facing GPU scheduling entry points.
//!
//! The queue lives with the registered GPU owner so Studio, headless jobs and
//! future editor operations cannot silently invent separate priority rules.
use crate::{
    SessionError, StepOutcome, StepRecord, TaskHandle, TrainingFailure, TrainingSession,
    TrainingWorker,
};
pub use pensieve_gpu::scheduling::{
    Dispatch, DispatchToken, Priority, QueueState, Scheduler, Work,
};

/// A product dispatch owns the GPU admission token and, for training, the
/// corresponding TrainingSession task handle.
#[derive(Debug, PartialEq)]
pub struct ScheduledWork<T> {
    dispatch: Dispatch<T>,
    training_task: Option<TaskHandle>,
}

impl<T> ScheduledWork<T> {
    pub fn work(&self) -> &Work<T> {
        self.dispatch.work()
    }

    pub fn training_task(&self) -> Option<TaskHandle> {
        self.training_task
    }
}

/// Application entry point that binds the cooperative GPU scheduler to the
/// TrainingSession task-slot and lifecycle.
pub struct TrainingScheduler<T, W> {
    scheduler: Scheduler<T>,
    session: TrainingSession<W>,
}

impl<T, W> TrainingScheduler<T, W> {
    pub fn new(session: TrainingSession<W>) -> Self {
        Self {
            scheduler: Scheduler::default(),
            session,
        }
    }

    pub fn session(&self) -> &TrainingSession<W> {
        &self.session
    }

    pub fn session_mut(&mut self) -> &mut TrainingSession<W> {
        &mut self.session
    }

    pub fn state(&self) -> QueueState {
        self.scheduler.state()
    }

    pub fn request_camera(&mut self, sequence: u64, pose: T) -> Option<u64> {
        self.scheduler.request_camera(sequence, pose)
    }

    pub fn request_edit(&mut self, sequence: u64) {
        self.scheduler.request_edit(sequence);
    }

    pub fn request_training(&mut self) {
        self.scheduler.request_training();
    }

    pub fn request_save(&mut self, batch: u64) {
        self.scheduler.request_save(batch);
    }

    pub fn request_background(&mut self, task: u64) {
        self.scheduler.request_background(task);
    }

    pub fn cancel_pending(&mut self, priority: Priority) -> usize {
        self.scheduler.cancel_pending(priority)
    }

    /// Dispatch at a legal GPU boundary and, for training, reserve the
    /// TrainingSession task slot before exposing the work to a worker.
    pub fn dispatch_boundary(&mut self) -> Option<ScheduledWork<T>> {
        let dispatch = self.scheduler.dispatch_ticket()?;
        let training_task = if matches!(dispatch.work(), Work::Train) {
            match self.session.dispatch_step() {
                Ok(task) => Some(task),
                Err(_) => {
                    let _ = self.scheduler.complete_ticket_checked(&dispatch, false);
                    return None;
                }
            }
        } else {
            None
        };
        Some(ScheduledWork {
            dispatch,
            training_task,
        })
    }

    /// Admit observation without allowing queued Train, Edit, or Save work to
    /// cross an active edit pause or lock boundary.
    pub fn dispatch_camera_only(&mut self) -> Option<ScheduledWork<T>> {
        let dispatch = self.scheduler.dispatch_camera_ticket()?;
        Some(ScheduledWork {
            dispatch,
            training_task: None,
        })
    }

    pub fn complete(&mut self, work: &ScheduledWork<T>, success: bool) -> bool {
        self.complete_checked(work, success).unwrap_or(false)
    }

    /// Distinguish an accepted render error from a stale callback. Only the
    /// former may update the preview's retry state and diagnostic.
    pub fn complete_checked(&mut self, work: &ScheduledWork<T>, success: bool) -> Option<bool> {
        if work.training_task.is_some() {
            return None;
        }
        self.scheduler
            .complete_ticket_checked(&work.dispatch, success)
    }

    // A caller can advance or replace the session through session_mut while
    // the original GPU ticket is still live. Validate both owners together.
    pub(crate) fn current_task(&self, work: &ScheduledWork<T>) -> Result<TaskHandle, SessionError> {
        let task = work.training_task.ok_or(SessionError::StaleTask)?;
        if !self.scheduler.ticket_is_current(&work.dispatch) || !self.session.task_is_current(task)
        {
            return Err(SessionError::StaleTask);
        }
        Ok(task)
    }

    /// Apply a worker callback only when both the scheduler ticket and the
    /// TrainingSession task handle are current. Stale callbacks leave both
    /// slots untouched, so a later valid callback can still complete.
    pub fn complete_training(
        &mut self,
        work: &ScheduledWork<T>,
        task: TaskHandle,
        result: Result<StepOutcome, TrainingFailure>,
    ) -> Result<StepRecord, SessionError> {
        if self.current_task(work)? != task {
            return Err(SessionError::StaleTask);
        }
        match self.session.complete_step(task, result) {
            Ok(record) => {
                self.scheduler
                    .complete_ticket_checked(&work.dispatch, true)
                    .ok_or(SessionError::StaleTask)?;
                Ok(record)
            }
            Err(error) if matches!(error, SessionError::StepFailed(_)) => {
                self.scheduler
                    .complete_ticket_checked(&work.dispatch, false)
                    .ok_or(SessionError::StaleTask)?;
                Err(error)
            }
            Err(error) => Err(error),
        }
    }

    /// Run the deterministic or engine-backed worker owned by the session and
    /// complete the same product dispatch through the callback boundary.
    pub fn run_training_step(&mut self, work: &ScheduledWork<T>) -> Result<StepRecord, SessionError>
    where
        W: TrainingWorker,
    {
        let task = self.current_task(work)?;
        match self.session.run_dispatched_step(task) {
            Ok(record) => {
                self.scheduler
                    .complete_ticket_checked(&work.dispatch, true)
                    .ok_or(SessionError::StaleTask)?;
                Ok(record)
            }
            Err(error) if matches!(error, SessionError::StepFailed(_)) => {
                self.scheduler
                    .complete_ticket_checked(&work.dispatch, false)
                    .ok_or(SessionError::StaleTask)?;
                Err(error)
            }
            Err(error) => Err(error),
        }
    }

    pub fn cancel_training(&mut self, work: &ScheduledWork<T>) -> Result<(), SessionError> {
        self.current_task(work)?;
        self.session.cancel()?;
        self.scheduler
            .complete_ticket_checked(&work.dispatch, false)
            .ok_or(SessionError::StaleTask)?;
        Ok(())
    }

    pub fn stop_training(&mut self, work: &ScheduledWork<T>) -> Result<(), SessionError> {
        self.current_task(work)?;
        self.session.stop()?;
        self.scheduler
            .complete_ticket_checked(&work.dispatch, false)
            .ok_or(SessionError::StaleTask)?;
        Ok(())
    }

    pub fn fail_training(
        &mut self,
        work: &ScheduledWork<T>,
        failure: TrainingFailure,
    ) -> Result<(), SessionError> {
        self.current_task(work)?;
        let result = self.session.fail(failure);
        self.scheduler
            .complete_ticket_checked(&work.dispatch, false)
            .ok_or(SessionError::StaleTask)?;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_arrival_and_batch_resume_are_deterministic() {
        let mut scheduler = Scheduler::default();
        scheduler.request_training();
        scheduler.request_save(10);
        scheduler.request_background(20);
        assert_eq!(scheduler.dispatch_boundary(), Some(Work::Train));
        scheduler.request_edit(30);
        scheduler.request_camera(1, "camera");
        let train = Work::Train;
        assert!(scheduler.complete(&train, true));
        assert_eq!(
            scheduler.dispatch_boundary(),
            Some(Work::Render {
                sequence: 1,
                pose: "camera"
            })
        );
        let camera = Work::Render {
            sequence: 1,
            pose: "camera",
        };
        assert!(scheduler.complete(&camera, true));
        assert_eq!(
            scheduler.dispatch_boundary(),
            Some(Work::Edit { sequence: 30 })
        );
        let edit = Work::Edit { sequence: 30 };
        assert!(scheduler.complete(&edit, true));
        assert_eq!(
            scheduler.dispatch_boundary(),
            Some(Work::Save { batch: 10 })
        );
    }
}
