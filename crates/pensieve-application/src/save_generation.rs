//! UI bridge for SaveSession::start. Keep only the most recent batch so a
//! blocked event loop never stalls the writer or queues unbounded progress.
use pensieve_core::Cancellation;
use std::sync::{Arc, Mutex};

#[derive(Clone)]
pub struct SaveMonitor<P> {
    latest: Arc<Mutex<Option<P>>>,
    cancellation: Cancellation,
}

impl<P: Send + 'static> SaveMonitor<P> {
    /// Create a fresh observer and cancellation scope per generation.
    pub fn channel() -> (Self, impl FnMut(P) -> bool + Send + 'static) {
        let latest = Arc::new(Mutex::new(None));
        let cancellation = Cancellation::default();
        let monitor = Self {
            latest: latest.clone(),
            cancellation: cancellation.clone(),
        };
        (monitor, move |progress| {
            *latest.lock().unwrap() = Some(progress);
            !cancellation.is_cancelled()
        })
    }

    pub fn take_progress(&self) -> Option<P> {
        self.latest.lock().unwrap().take()
    }

    /// Publish a UI-visible progress sample without waiting for the writer
    /// callback.  This is used for the commit and published boundaries, which
    /// occur after the staging worker has stopped reporting batches.
    pub fn report(&self, progress: P) {
        *self.latest.lock().unwrap() = Some(progress);
    }
    pub fn cancel(&self) {
        self.cancellation.cancel();
    }
}

mod coordinator;
mod recovery;
pub use coordinator::*;
pub use recovery::*;
