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
        if !(1..=Semaphore::MAX_PERMITS).contains(&capacity) {
            return Err(LoadError::InvalidCapacity);
        }
        let views = self.training.clone();
        let (sender, receiver) = mpsc::channel(capacity);
        let worker = thread::Builder::new()
            .name("training-views".into())
            .spawn(move || produce(&views, cursor, sender, loader))
            .map_err(|e| LoadError::Spawn(e.kind()))?;
        Ok(Prefetch {
            cursor,
            receiver,
            worker: Some(worker),
        })
    }
}

/// Resume against the same ordered split. Position counts successfully
/// delivered samples across epochs, with u64::MAX denoting exhaustion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cursor {
    pub seed: u64,
    pub position: u64,
}

// Fisher-Yates with a fixed SplitMix64 stream per epoch. Multiply-high avoids
// selecting from just the low bits and uses the same arithmetic on all hosts.
fn permutation(order: &mut [usize], seed: u64, epoch: u64) {
    for (index, slot) in order.iter_mut().enumerate() {
        *slot = index;
    }
    let mut state = seed ^ epoch.wrapping_mul(0xd1342543de82ef95);
    for i in (1..order.len()).rev() {
        state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;
        let index = ((u128::from(z) * (i as u128 + 1)) >> 64) as usize;
        order.swap(i, index);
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
) {
    let mut order = vec![0; views.len()];
    let len = views.len() as u64;
    for position in cursor.position..u64::MAX {
        // Reserve BEFORE opening either file. Closing the receiver wakes a
        // producer waiting on a full queue, even with no further consumption.
        let Ok(permit) = pollster::block_on(sender.reserve()) else {
            break;
        };
        let offset = (position % len) as usize;
        if offset == 0 || position == cursor.position {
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
