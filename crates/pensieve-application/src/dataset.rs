//! Deterministic, bounded host prefetch. The consumer owns the committed
//! cursor. The producer may run ahead but never commits a sampling decision.
use pensieve_engine::{BatchError, BatchLoader, HostBatch};
use pensieve_io::dataset::{View, ViewError, synthetic_views};
use pensieve_io::media::MediaError;
use pensieve_reconstruction::{ImageId, Reconstruction};
use pensieve_scene::camera::{Camera, ClipPlanes};
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use tokio::sync::{Semaphore, mpsc};

#[derive(Debug, PartialEq, Eq)]
pub enum LoadError {
    Views(ViewError),
    DuplicateEvaluation(ImageId),
    UnknownEvaluation(ImageId),
    NoTrainingViews,
    InvalidCapacity,
    Spawn(std::io::ErrorKind),
    Batch(ImageId, BatchError<MediaError>),
    WorkerPanicked,
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "dataset load failed: {self:?}")
    }
}
impl std::error::Error for LoadError {}

/// The composition root chooses an implementation for each producer.
pub type Loader = dyn BatchLoader<View, Camera, MediaError>;

pub struct Dataset {
    training: Arc<[View]>,
    evaluation: Vec<View>,
}

impl Dataset {
    /// Hold out by stable image ID, preserving manifest order within each
    /// split. Use the same immutable fixture root as Reconstruction::new.
    pub fn synthetic(
        model: &Reconstruction,
        root: &Path,
        clip: ClipPlanes,
        evaluation: &[ImageId],
    ) -> Result<Self, LoadError> {
        let mut held = BTreeSet::new();
        for &id in evaluation {
            if !held.insert(id) {
                return Err(LoadError::DuplicateEvaluation(id));
            }
        }
        let views = synthetic_views(model, root, clip).map_err(LoadError::Views)?;
        let (evaluation, training): (Vec<_>, Vec<_>) =
            views.into_iter().partition(|v| held.remove(&v.id()));
        if let Some(id) = held.pop_first() {
            return Err(LoadError::UnknownEvaluation(id));
        }
        if training.is_empty() {
            return Err(LoadError::NoTrainingViews);
        }
        Ok(Self {
            training: training.into(),
            evaluation,
        })
    }

    pub fn evaluation(&self) -> &[View] {
        &self.evaluation
    }

    pub fn training_ids(&self) -> impl Iterator<Item = ImageId> + '_ {
        self.training.iter().map(View::id)
    }

    /// Capacity counts complete samples and reservations for in-flight
    /// decodes together. A returned sample belongs to the consumer.
    pub fn prefetch(
        &self,
        cursor: Cursor,
        capacity: usize,
        loader: Box<Loader>,
    ) -> Result<Prefetch, LoadError> {
        self.start(cursor, capacity, loader, None)
    }

    fn start(
        &self,
        cursor: Cursor,
        capacity: usize,
        loader: Box<Loader>,
        order: Option<Vec<usize>>,
    ) -> Result<Prefetch, LoadError> {
        if !(1..=Semaphore::MAX_PERMITS).contains(&capacity) {
            return Err(LoadError::InvalidCapacity);
        }
        let views = self.training.clone();
        let (sender, receiver) = mpsc::channel(capacity);
        let worker = thread::Builder::new()
            .name("training-views".into())
            .spawn(move || produce(&views, cursor, sender, loader, order))
            .map_err(|e| LoadError::Spawn(e.kind()))?;
        Ok(Prefetch {
            views: self.training.clone(),
            cursor,
            receiver,
            worker: Some(worker),
        })
    }
}

pub mod context;
pub use pensieve_engine::checkpoint::Cursor;
use pensieve_engine::checkpoint::{SampleStream, permutation};

impl SampleStream<Camera> for Prefetch {
    fn cursor(&self) -> Cursor {
        self.cursor()
    }

    fn training_ids(&self) -> Vec<u64> {
        self.views.iter().map(|view| view.id().0).collect()
    }

    fn receive(&mut self) -> Option<(pensieve_engine::TrainingSample, Box<dyn HostBatch<Camera>>)> {
        self.next()?
            .ok()
            .map(|sample| (pensieve_engine::TrainingSample(sample.id.0), sample.batch))
    }
}

pub struct Sample {
    pub id: ImageId,
    pub batch: Box<dyn HostBatch<Camera>>,
}

fn produce(
    views: &[View],
    cursor: Cursor,
    sender: mpsc::Sender<Result<Sample, LoadError>>,
    mut loader: Box<Loader>,
    order: Option<Vec<usize>>,
) {
    let len = views.len() as u64;
    // A cold producer consumes the validated permutation directly, even
    // at offset zero. Only subsequent epochs require a new shuffle.
    let mut order = order.unwrap_or_else(|| {
        let mut initial = vec![0; views.len()];
        permutation(&mut initial, cursor.seed, cursor.position / len);
        initial
    });
    for position in cursor.position..u64::MAX {
        // Reserve BEFORE opening either file. Closing the receiver wakes a
        // producer waiting on a full queue, even with no further consumption.
        let Ok(permit) = pollster::block_on(sender.reserve()) else {
            break;
        };
        let offset = (position % len) as usize;
        if offset == 0 && position != cursor.position {
            permutation(&mut order, cursor.seed, position / len);
        }
        let view = &views[order[offset]];
        let id = view.id();
        match loader.load(view) {
            Ok(batch) => permit.send(Ok(Sample { id, batch })),
            Err(e) => {
                permit.send(Err(LoadError::Batch(id, e)));
                break;
            }
        }
    }
}

pub struct Prefetch {
    views: Arc<[View]>,
    cursor: Cursor,
    receiver: mpsc::Receiver<Result<Sample, LoadError>>,
    worker: Option<JoinHandle<()>>,
}

impl Prefetch {
    pub fn cursor(&self) -> Cursor {
        self.cursor
    }

    pub fn queued(&self) -> usize {
        self.receiver.len()
    }

    /// Includes the producer's reservation, if any.
    pub fn occupied(&self) -> usize {
        self.receiver.max_capacity() - self.receiver.capacity()
    }

    /// Synchronous barrier. Allow an active decode to finish, join the
    /// producer and discard every unread batch without moving the cursor.
    pub fn cancel(&mut self) -> Result<(), LoadError> {
        self.receiver.close();
        let joined = self.worker.take().map(JoinHandle::join);
        while self.receiver.try_recv().is_ok() {}
        if matches!(joined, Some(Err(_))) {
            return Err(LoadError::WorkerPanicked);
        }
        Ok(())
    }
}

impl Iterator for Prefetch {
    type Item = Result<Sample, LoadError>;

    fn next(&mut self) -> Option<Self::Item> {
        match pollster::block_on(self.receiver.recv()) {
            Some(Ok(sample)) => {
                self.cursor.position += 1;
                Some(Ok(sample))
            }
            Some(Err(e)) => Some(Err(e)),
            None => self.cancel().err().map(Err),
        }
    }
}

impl Drop for Prefetch {
    fn drop(&mut self) {
        let _ = self.cancel();
    }
}

#[cfg(test)]
mod tests;
