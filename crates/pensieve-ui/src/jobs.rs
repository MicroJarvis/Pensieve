//! DRAW-09. The UI thread serializes producer snapshots and user actions.
//! A job ID is never reused, including after clearing the history.
use pensieve_application::loading::{Progress, Stage};
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

mod diagnostics;
mod view;
pub use diagnostics::{Diagnostic, LOG_LIMIT, Level, Log, Problem};
pub use view::{Action, Panel};
#[cfg(test)]
mod tests;

const CARD_DELAY: Duration = Duration::from_millis(200);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Id(u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Import,
    Export,
    Training,
    Runtime,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Target {
    Asset(pensieve_scene::AssetId),
    File(PathBuf),
}

#[derive(Debug, PartialEq, Eq)]
pub enum State {
    Queued,
    Running,
    Paused,
    Cancelling,
    Stopped,
    Succeeded(Target),
    Failed(Diagnostic),
    Cancelled,
}

impl State {
    pub fn terminal(&self) -> bool {
        matches!(
            self,
            Self::Succeeded(_) | Self::Failed(_) | Self::Cancelled | Self::Stopped
        )
    }
}

pub struct Job {
    id: Id,
    kind: Kind,
    created: Instant,
    finished: Option<Instant>,
    state: State,
    progress: Option<Progress>,
    cancel_sent: bool,
}

impl Job {
    pub fn state(&self) -> &State {
        &self.state
    }

    pub fn progress(&self) -> Option<&Progress> {
        self.progress.as_ref()
    }

    /// Freeze elapsed time on completion so even a late repaint cannot flash a fast job.
    pub fn visible(&self, now: Instant) -> bool {
        self.finished
            .unwrap_or(now)
            .saturating_duration_since(self.created)
            >= CARD_DELAY
    }

    fn cancellable(&self) -> bool {
        !self.cancel_sent
            && matches!(self.state, State::Queued | State::Running | State::Paused)
            && self
                .progress
                .as_ref()
                .is_none_or(|p| !matches!(p.stage, Stage::Finalizing | Stage::Finished))
    }
}

#[derive(Default)]
pub struct Jobs {
    next: u64,
    records: Vec<Job>,
    pub log: Log,
}

impl Jobs {
    pub fn enqueue(&mut self, kind: Kind, now: Instant) -> Id {
        self.next += 1;
        let id = Id(self.next);
        self.records.push(Job {
            id,
            kind,
            created: now,
            finished: None,
            state: State::Queued,
            progress: None,
            cancel_sent: false,
        });
        id
    }

    pub fn get(&self, id: Id) -> Option<&Job> {
        self.records.iter().rev().find(|j| j.id == id)
    }

    fn active(&mut self, id: Id) -> Option<&mut Job> {
        self.records
            .iter_mut()
            .rev()
            .find(|j| j.id == id && !j.state.terminal())
    }

    /// Terminal snapshots are resolved separately, after the producer publishes.
    pub fn update(&mut self, id: Id, progress: Progress) {
        if progress.result.is_some() || progress.stage == Stage::Finished {
            return;
        }
        if let Some(job) = self.active(id) {
            if job
                .progress
                .as_ref()
                .is_some_and(|p| p.stage == Stage::Finalizing)
                || (job.state == State::Cancelling && !progress.cancelling)
            {
                return;
            }
            if progress.cancelling {
                job.state = State::Cancelling;
                job.cancel_sent = true;
            } else if job.state == State::Queued {
                job.state = State::Running;
            }
            job.progress = Some(progress);
        }
    }

    pub fn set_running(&mut self, id: Id) -> bool {
        let Some(job) = self.active(id) else {
            return false;
        };
        if matches!(job.state, State::Queued | State::Paused) {
            job.state = State::Running;
            return true;
        }
        job.state == State::Running
    }

    pub fn pause(&mut self, id: Id) -> bool {
        let Some(job) = self.active(id) else {
            return false;
        };
        if job.state != State::Running {
            return false;
        }
        job.state = State::Paused;
        true
    }

    pub fn resume(&mut self, id: Id) -> bool {
        let Some(job) = self.active(id) else {
            return false;
        };
        if job.state != State::Paused {
            return false;
        }
        job.state = State::Running;
        true
    }

    /// Mark delivery before calling the producer. A rejected request (already
    /// committing) must not later be retried or invent a cancelled outcome.
    pub fn cancel(&mut self, id: Id, request: impl FnOnce() -> bool) -> bool {
        let Some(job) = self.active(id).filter(|j| j.cancellable()) else {
            return false;
        };
        job.cancel_sent = true;
        if !request() {
            return false;
        }
        job.state = State::Cancelling;
        if let Some(p) = &mut job.progress {
            p.cancelling = true;
        }
        true
    }

    pub fn finish(&mut self, id: Id, outcome: State, now: Instant) -> bool {
        if !outcome.terminal() {
            return false;
        }
        let Some(job) = self.active(id) else {
            return false;
        };
        let (level, line) = match &outcome {
            State::Failed(error) => (Level::Error, error.details()),
            State::Cancelled => (Level::Warning, "Cancelled".into()),
            State::Stopped => (Level::Info, "Stopped".into()),
            _ => (Level::Info, "Succeeded".into()),
        };
        job.finished = Some(now);
        job.state = outcome;
        self.log.push(level, &format!("#{} {line}", id.0));
        true
    }

    pub fn counts(&self) -> (usize, usize) {
        let active = self.records.iter().filter(|j| !j.state.terminal()).count();
        let failed = self
            .records
            .iter()
            .filter(|j| matches!(j.state, State::Failed(_)))
            .count();
        (active, failed)
    }

    /// Only forget UI records. The result and its lifetime belong to the producer.
    pub fn clear_completed(&mut self) {
        self.records.retain(|j| !j.state.terminal());
    }
}
