//! One editor lease, one frozen revision and at most one trailing request.
//! The storage adapter owns the project's exclusive lock for this entire lifetime.
use super::SaveMonitor;
use serde::{Deserialize, Serialize};
use std::{
    io,
    path::Path,
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

/// Closing flushes the latest edits as a recovery point. Only an explicit
/// manual save promotes a recovery point to a stable version.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    Auto,
    Close,
    Manual,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stamp {
    pub source: Source,
    pub unix_ms: u64,
}

/// Implemented on the storage side of the editor -> application boundary.
/// finish alone must never be interpreted as a successful publication.
pub trait SaveBackend {
    type Progress: Copy + Send + 'static;
    type Step;
    type Error: std::error::Error;

    fn revision(&self) -> u64;
    /// On explicit retry, re-open and confirm a visible but unsynced commit.
    /// Never replay the pointer replacement.
    fn reconcile(&mut self) -> Result<Option<(u64, Source)>, Self::Error>;
    fn start(
        &mut self,
        batch: usize,
        report: impl FnMut(Self::Progress) -> bool + Send + 'static,
    ) -> Result<i64, Self::Error>;
    fn is_finished(&self) -> bool;
    fn cancel(&self);
    fn finish_and_publish(
        &mut self,
        stamp: Stamp,
        cancelled: bool,
        observe: impl FnMut(Self::Step, &Path) -> io::Result<()>,
    ) -> Result<(), Self::Error>;
}

struct Flight<P> {
    revision: u64,
    generation: i64,
    source: Source,
    monitor: SaveMonitor<P>,
    cancelled: bool,
}

pub struct Coordinator<S: SaveBackend> {
    session: S,
    batch: usize,
    observer: Arc<dyn Fn(S::Progress) -> bool + Send + Sync>,
    active: Option<Flight<S::Progress>>,
    pending: Option<Source>,
    published: Option<(u64, Option<Source>)>,
    published_count: u64,
}

impl<S: SaveBackend> Coordinator<S> {
    /// A newly opened document starts clean. Pass dirty=true for an editor
    /// supplied with unsaved edits, even if its local revision is still zero.
    pub fn new(session: S, dirty: bool, source: Option<Source>) -> Self {
        Self {
            published: (!dirty).then(|| (session.revision(), source)),
            session,
            batch: 32,
            observer: Arc::new(|_| true),
            active: None,
            pending: None,
            published_count: 0,
        }
    }

    /// A batch observer runs on the real writer thread and may cancel it.
    pub fn with_batches(
        mut self,
        batch: usize,
        observe: impl Fn(S::Progress) -> bool + Send + Sync + 'static,
    ) -> Self {
        self.batch = batch;
        self.observer = Arc::new(observe);
        self
    }

    pub fn session(&self) -> &S {
        &self.session
    }
    pub fn session_mut(&mut self) -> &mut S {
        &mut self.session
    }
    pub fn is_dirty(&self) -> bool {
        self.published
            .is_none_or(|(rev, _)| rev != self.session.revision())
    }
    pub fn generation_in_flight(&self) -> Option<i64> {
        self.active.as_ref().map(|a| a.generation)
    }
    pub fn published_count(&self) -> u64 {
        self.published_count
    }
    pub fn take_progress(&self) -> Option<S::Progress> {
        self.active.as_ref()?.monitor.take_progress()
    }

    pub fn request(&mut self, source: Source) -> Result<(), S::Error> {
        let revision = self.session.revision();
        if let Some(active) = &mut self.active {
            if active.revision == revision && !active.cancelled {
                active.source = active.source.max(source);
            } else {
                self.pending = Some(source.max(self.pending.unwrap_or(Source::Auto)));
            }
            return Ok(());
        }
        if source != Source::Auto
            && let Some((saved, kind)) = self.session.reconcile()?
        {
            self.published = Some((saved, Some(kind)));
            self.published_count += 1;
        }
        // A trailing manual request survives a failed earlier freeze. An
        // explicit cancellation only cancels requests made up to that point.
        let source = source.max(self.pending.unwrap_or(Source::Auto));
        // A clean autosave still needs a manual promotion, even after restart.
        if !self.is_dirty()
            && (source != Source::Manual
                || self.published == Some((revision, Some(Source::Manual))))
        {
            return Ok(());
        }
        // Even a clean promotion must remain outstanding on failure.
        self.published = None;
        let observer = self.observer.clone();
        let (monitor, mut progress) = SaveMonitor::channel();
        let generation = self
            .session
            .start(self.batch, move |p| progress(p) && observer(p))?;
        self.pending = None;
        self.active = Some(Flight {
            revision,
            generation,
            source,
            monitor,
            cancelled: false,
        });
        Ok(())
    }

    pub fn cancel(&mut self) {
        if let Some(active) = &mut self.active {
            self.pending = None;
            active.cancelled = true;
            active.monitor.cancel();
            self.session.cancel();
        }
    }

    /// Poll from the event loop. A newer edit remains dirty until its own
    /// publication, even if the frozen writer completed successfully.
    pub fn poll(&mut self) -> Result<(), S::Error> {
        if self.active.is_some() && self.session.is_finished() {
            self.complete(|_, _| Ok(()))?;
        }
        Ok(())
    }

    fn complete(
        &mut self,
        observe: impl FnMut(S::Step, &Path) -> io::Result<()>,
    ) -> Result<(), S::Error> {
        let active = self.active.take().expect("active save");
        let stamp = Stamp {
            source: active.source,
            unix_ms: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as u64,
        };
        self.session
            .finish_and_publish(stamp, active.cancelled, observe)?;
        self.published = Some((active.revision, Some(active.source)));
        self.published_count += 1;
        if let Some(next) = self.pending {
            self.request(next)?;
        }
        Ok(())
    }

    pub fn wait_with(
        &mut self,
        mut observe: impl FnMut(S::Step, &Path) -> io::Result<()>,
    ) -> Result<(), S::Error> {
        while self.active.is_some() {
            self.complete(&mut observe)?;
        }
        Ok(())
    }
    pub fn wait(&mut self) -> Result<(), S::Error> {
        self.wait_with(|_, _| Ok(()))
    }
    pub fn close(&mut self) -> Result<(), S::Error> {
        self.request(Source::Close)?;
        self.wait()
    }
}
