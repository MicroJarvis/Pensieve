//! Background import of regular PLY files. Only a complete, drained job can publish.
use pensieve_core::Cancellation;
use pensieve_gpu::{
    AllocationError, AssetError, AssetStore, OverBudget, PendingUpload, Reservation, StagedAsset,
};
use pensieve_io::ply::{self, BATCH_ROWS, PlyDecoder, PlyError};
use pensieve_io::sog;
use pensieve_scene::{AssetId, PointVersion};
use std::{
    io,
    path::PathBuf,
    sync::{
        Arc, Condvar, Mutex,
        mpsc::{self, TrySendError},
    },
    thread,
    time::Duration,
};
use tokio::{
    fs::File,
    io::{AsyncBufReadExt, AsyncReadExt, BufReader},
    sync::Notify,
};

const CHUNK: usize = 64 * 1024;
const QUEUE: usize = 2;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Stage {
    #[default]
    Reading,
    Converting,
    Uploading,
    Indexing,
    Finalizing,
    Finished,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Progress {
    pub stage: Stage,
    pub bytes: u64,
    pub file_bytes: u64,
    pub points: usize,
    pub converted: usize,
    pub uploaded: usize,
    pub indexed: usize,
    pub gpu_reserved: u64,
    pub in_flight: bool,
    pub backpressure: usize,
    pub cancelling: bool,
    pub result: Option<Result<PointVersion, LoadError>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadError {
    Cancelled,
    Read(String),
    Ply(Arc<PlyError>),
    Sog(String),
    Budget {
        resource: &'static str,
        detail: OverBudget,
    },
    Upload(String),
    Worker(String),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled => f.write_str("Cancelled"),
            Self::Budget {
                resource,
                detail: b,
            } => write!(
                f,
                "{resource} budget exceeded. Need {} bytes, {} available of {}. Close assets, reduce points or SH degree, or raise the {resource} budget by at least {} bytes.",
                b.requested,
                b.available,
                b.limit,
                b.requested - b.available
            ),
            Self::Read(e) => write!(f, "Cannot read model file. {e}"),
            Self::Ply(e) => match e.as_ref() {
                PlyError::Input {
                    field,
                    byte,
                    problem,
                    ..
                } => {
                    write!(f, "Invalid PLY. ")?;
                    match problem {
                        ply::Problem::Truncated => write!(f, "File ends early"),
                        ply::Problem::NonFinite => write!(f, "Non-finite value"),
                        ply::Problem::Header => f.write_str("Header"),
                        ply::Problem::UnsupportedEncoding => f.write_str("Unsupported encoding"),
                        ply::Problem::UnsupportedType => f.write_str("Unsupported type"),
                        ply::Problem::UnsupportedProperty => f.write_str("Unsupported property"),
                        ply::Problem::Duplicate => f.write_str("Duplicate field"),
                        ply::Problem::Missing => f.write_str("Missing field"),
                        ply::Problem::InvalidNumber => f.write_str("Invalid number"),
                        ply::Problem::TrailingData => f.write_str("Trailing data"),
                        ply::Problem::Decoder(_) => f.write_str("Decoder error"),
                    }?;
                    write!(f, " ({field}, byte {byte})")
                }
                PlyError::DuplicateAsset(_) => f.write_str("Invalid PLY. Duplicate asset"),
                PlyError::UnknownAsset(_) => f.write_str("Invalid PLY. Unknown asset"),
                PlyError::Points(_) => f.write_str("Invalid PLY. Point data is invalid"),
            },
            Self::Sog(e) => write!(f, "Invalid SOG. {e}"),
            Self::Upload(e) => write!(f, "GPU upload failed. {e}"),
            Self::Worker(e) => write!(f, "Load failed. {e}"),
        }
    }
}
impl std::error::Error for LoadError {}
impl From<PlyError> for LoadError {
    fn from(e: PlyError) -> Self {
        Self::Ply(Arc::new(e))
    }
}
impl From<AssetError> for LoadError {
    fn from(e: AssetError) -> Self {
        match e {
            AssetError::PointBudget(detail) => {
                let detail = match detail {
                    pensieve_gpu::BudgetError::Points {
                        used,
                        requested,
                        limit,
                    } => pensieve_gpu::OverBudget {
                        requested,
                        available: limit.saturating_sub(used),
                        limit,
                    },
                    _ => pensieve_gpu::OverBudget {
                        requested: 0,
                        available: 0,
                        limit: 0,
                    },
                };
                Self::Budget {
                    resource: "GPU",
                    detail,
                }
            }
            AssetError::HostBudget(detail) => Self::Budget {
                resource: "CPU",
                detail,
            },
            AssetError::Allocation(AllocationError::Budget(detail)) => Self::Budget {
                resource: "GPU",
                detail,
            },
            e => Self::Upload(e.to_string()),
        }
    }
}
impl From<io::Error> for LoadError {
    fn from(e: io::Error) -> Self {
        Self::Read(e.to_string())
    }
}

#[derive(Default)]
struct State {
    progress: Mutex<Progress>,
    wake: Notify,
    finished: Condvar,
    token: Cancellation,
}

impl State {
    fn check(&self) -> Result<(), LoadError> {
        if self.token.is_cancelled() || self.progress.lock().unwrap().cancelling {
            Err(LoadError::Cancelled)
        } else {
            Ok(())
        }
    }
}

/// Drop requests cancellation without joining on the caller's thread.
/// Poll until result is present before relying on reclaimed reservations.
pub struct Load(Arc<State>);

impl Load {
    /// A nonzero interval rate-limits payload reads to one 64 KiB chunk per interval.
    pub fn start(
        store: AssetStore,
        id: AssetId,
        path: PathBuf,
        decoder: impl PlyDecoder + Send + Sync + 'static,
        interval: Duration,
    ) -> io::Result<Self> {
        Self::spawn(store, id, path, decoder, interval, |_| Ok(()))
    }

    /// Background import for a complete bundled or directory SOG package.
    /// SOG is decoded and validated before any GPU asset is published.
    pub fn start_sog(
        store: AssetStore,
        id: AssetId,
        path: PathBuf,
        interval: Duration,
    ) -> io::Result<Self> {
        let state = Arc::new(State::default());
        let shared = state.clone();
        thread::Builder::new()
            .name("sog-load".into())
            .spawn(move || {
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    Job {
                        state: &shared,
                        store,
                        id,
                        observe: &|_| Ok(()),
                    }
                    .prepare_sog(path, interval)
                }))
                .unwrap_or_else(|_| Err(LoadError::Worker("background task panicked".into())));
                let cancelled = {
                    let mut p = shared.progress.lock().unwrap();
                    p.stage = Stage::Finalizing;
                    p.cancelling
                };
                let result = if cancelled {
                    drop(outcome);
                    Err(LoadError::Cancelled)
                } else {
                    outcome.and_then(|asset| asset.publish().map_err(LoadError::from))
                };
                let mut p = shared.progress.lock().unwrap();
                p.gpu_reserved = 0;
                p.in_flight = false;
                p.stage = Stage::Finished;
                p.result = Some(result);
                shared.finished.notify_all();
            })?;
        Ok(Self(state))
    }

    fn spawn(
        store: AssetStore,
        id: AssetId,
        path: PathBuf,
        decoder: impl PlyDecoder + Send + Sync + 'static,
        interval: Duration,
        observe: impl Fn(Event) -> Result<(), LoadError> + Send + Sync + 'static,
    ) -> io::Result<Self> {
        let state = Arc::new(State::default());
        let shared = state.clone();
        thread::Builder::new()
            .name("ply-load".into())
            .spawn(move || {
                let job = Job {
                    state: &shared,
                    store,
                    id,
                    observe: &observe,
                };
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let prepared = job.prepare(path, decoder, interval)?;
                    observe(Event::Publish)?;
                    Ok(prepared)
                }))
                .unwrap_or_else(|_| Err(LoadError::Worker("background task panicked".into())));
                // Seal under the same short lock as cancel, then release the
                // lock before committing or dropping potentially large buffers.
                let cancelled = {
                    let mut p = shared.progress.lock().unwrap();
                    p.stage = Stage::Finalizing;
                    p.cancelling
                };
                let result = if cancelled {
                    drop(outcome);
                    Err(LoadError::Cancelled)
                } else {
                    outcome.and_then(|asset| asset.publish().map_err(LoadError::from))
                };
                let mut p = shared.progress.lock().unwrap();
                p.gpu_reserved = 0;
                p.in_flight = false;
                p.stage = Stage::Finished;
                p.result = Some(result);
                shared.finished.notify_all();
            })?;
        Ok(Self(state))
    }

    /// Block a headless caller until publication or a terminal error.
    pub fn wait(self) -> Result<PointVersion, LoadError> {
        let p = self.0.progress.lock().unwrap();
        let p = self
            .0
            .finished
            .wait_while(p, |p| p.result.is_none())
            .unwrap();
        p.result.clone().expect("terminal load")
    }

    pub fn progress(&self) -> Progress {
        self.0.progress.lock().unwrap().clone()
    }

    /// True exactly once if cancellation won against final publication.
    pub fn cancel(&self) -> bool {
        let mut p = self.0.progress.lock().unwrap();
        if matches!(p.stage, Stage::Finalizing | Stage::Finished) || p.cancelling {
            return false;
        }
        p.cancelling = true;
        self.0.token.cancel();
        self.0.wake.notify_one();
        true
    }
}

impl Drop for Load {
    fn drop(&mut self) {
        self.cancel();
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Event {
    Read,
    Full,
    Submitted,
    Publish,
}

struct Job<'a> {
    state: &'a State,
    store: AssetStore,
    id: AssetId,
    observe: &'a (dyn Fn(Event) -> Result<(), LoadError> + Sync),
}

struct ReadFile {
    bytes: Vec<u8>,
    upload: PendingUpload,
    _file: Reservation,
    _working: Reservation,
}

impl Job<'_> {
    fn reserve_cpu(&self, bytes: u64) -> Result<Reservation, LoadError> {
        self.store
            .cpu_ledger()
            .reserve(bytes)
            .map_err(|detail| LoadError::Budget {
                resource: "CPU",
                detail,
            })
    }

    fn begin_upload(
        &self,
        count: usize,
        k: usize,
        batch: usize,
    ) -> Result<PendingUpload, LoadError> {
        let mut batch = batch.max(1);
        let mut retried_after_single_reclaim = false;
        loop {
            match self.store.begin(self.id, count, k, batch) {
                Ok(upload) => return Ok(upload),
                Err(error @ AssetError::Allocation(AllocationError::Budget(_))) => {
                    self.store.reclaim_for_admission();
                    if batch == 1 {
                        if retried_after_single_reclaim {
                            return Err(error.into());
                        }
                        retried_after_single_reclaim = true;
                    } else {
                        batch = batch.div_ceil(2);
                        retried_after_single_reclaim = false;
                    }
                }
                Err(error) => return Err(error.into()),
            }
        }
    }

    fn prepare(
        &self,
        path: PathBuf,
        decoder: impl PlyDecoder + Sync,
        interval: Duration,
    ) -> Result<StagedAsset, LoadError> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()?;
        let mut input = runtime.block_on(async {
            tokio::select! {
                biased;
                _ = self.state.wake.notified() => Err(LoadError::Cancelled),
                read = self.read(path, interval) => read,
            }
        })?;
        drop(runtime);
        self.state.check()?;
        self.state.progress.lock().unwrap().stage = Stage::Converting;
        self.pipeline(&input.bytes, &decoder, &mut input.upload)?;
        self.state.check()?;
        let points = self.state.progress.lock().unwrap().points;
        self.state.progress.lock().unwrap().stage = Stage::Indexing;
        self.state.progress.lock().unwrap().indexed = 0;
        self.state.check()?;
        let staged = input.upload.finish()?;
        self.state.progress.lock().unwrap().indexed = points;
        Ok(staged)
    }

    fn prepare_sog(&self, path: PathBuf, interval: Duration) -> Result<StagedAsset, LoadError> {
        if !interval.is_zero() {
            let deadline = std::time::Instant::now() + interval;
            while std::time::Instant::now() < deadline {
                self.state.check()?;
                std::thread::sleep(
                    deadline
                        .saturating_duration_since(std::time::Instant::now())
                        .min(Duration::from_millis(10)),
                );
            }
        }
        self.state.check()?;
        self.state.progress.lock().unwrap().stage = Stage::Reading;
        let read_charge = if path.is_dir() {
            None
        } else {
            Some(self.reserve_cpu(std::fs::metadata(&path)?.len())?)
        };
        let token = self.state.token.clone();
        let decoded = sog::read_with(
            &path,
            || token.check().map_err(|_| sog::SogError::Cancelled),
            |event| {
                token.check().map_err(|_| sog::SogError::Cancelled)?;
                let mut p = self.state.progress.lock().unwrap();
                match event {
                    sog::ReadProgress::Reading { bytes, total } => {
                        p.stage = Stage::Reading;
                        p.bytes = bytes;
                        p.file_bytes = total;
                    }
                    sog::ReadProgress::Converting { points, total } => {
                        p.stage = Stage::Converting;
                        p.points = total;
                        p.converted = points;
                    }
                }
                Ok(())
            },
        )
        .map_err(|e| match e {
            sog::SogError::Cancelled => LoadError::Cancelled,
            e => LoadError::Sog(e.to_string()),
        })?;
        drop(read_charge);
        self.state.check()?;
        self.state.progress.lock().unwrap().points = decoded.count;
        let mut upload = self.begin_upload(decoded.count, decoded.model.sh_count(), BATCH_ROWS)?;
        let upload_batch = upload.batch_size().max(1);
        let stride = (11 + 3 * decoded.model.sh_count()) as u64 * 4;
        self.state.progress.lock().unwrap().gpu_reserved =
            decoded.count as u64 * stride + upload_batch.min(decoded.count) as u64 * stride;
        self.state.progress.lock().unwrap().stage = Stage::Uploading;
        for first in (0..decoded.count).step_by(upload_batch) {
            self.state.check()?;
            let end = (first + upload_batch).min(decoded.count);
            let indexes: Vec<usize> = (first..end).collect();
            let rows = decoded
                .model
                .gather(&indexes)
                .map_err(|e| LoadError::Upload(format!("SOG batch {first}..{end}: {e:?}")))?;
            upload.write(&rows, || {})?;
            let mut progress = self.state.progress.lock().unwrap();
            progress.converted = end;
            progress.uploaded = end;
            drop(progress);
            self.state.check()?;
        }
        self.state.check()?;
        self.state.progress.lock().unwrap().stage = Stage::Indexing;
        self.state.progress.lock().unwrap().indexed = 0;
        self.state.check()?;
        let staged = upload.finish()?;
        self.state.progress.lock().unwrap().indexed = decoded.count;
        Ok(staged)
    }

    async fn read(&self, path: PathBuf, interval: Duration) -> Result<ReadFile, LoadError> {
        if !tokio::fs::metadata(&path).await?.is_file() {
            return Err(LoadError::Read("Select a regular file".into()));
        }
        let file = File::open(path).await?;
        let size = file.metadata().await?.len();
        self.state.progress.lock().unwrap().file_bytes = size;
        // Limit the input to the admitted length even if it grows during import.
        let file_charge = self.reserve_cpu(size)?;
        let length = usize::try_from(size).map_err(|_| LoadError::Read("File too large".into()))?;
        // Keep the buffered reader (including any prefetch) across admission.
        // The size cap also covers a missing delimiter or an overlong comment.
        let mut file = BufReader::new(file);
        let cap = length.min(ply::HEADER_LIMIT + 1);
        let mut bytes = Vec::with_capacity(cap);
        let mut header = (&mut file).take(cap as u64);
        loop {
            let start = bytes.len();
            if header.read_until(b'\n', &mut bytes).await? == 0
                || bytes[start..].trim_ascii() == b"end_header"
            {
                break;
            }
        }
        self.state.progress.lock().unwrap().bytes = bytes.len() as u64;
        let (count, k) = ply::dimensions(&bytes)?;
        self.state.progress.lock().unwrap().points = count;
        let n = count as u64;
        let stride = 4 * (11 + 3 * k as u64);
        // Two simultaneous decoders, the bounded queue and the consumer.
        let working = self.reserve_cpu(
            CHUNK as u64
                + n.min(BATCH_ROWS as u64) * ((QUEUE as u64 + 1) * stride + 2 * 4 * (stride + 12)),
        )?;
        let upload = self.begin_upload(count, k, BATCH_ROWS)?;
        let upload_batch = upload.batch_size();
        self.state.progress.lock().unwrap().gpu_reserved =
            n * stride + upload_batch.min(count) as u64 * stride;
        bytes
            .try_reserve_exact(length - bytes.len())
            .map_err(|e| LoadError::Read(e.to_string()))?;
        while bytes.len() < length {
            self.state.check()?;
            if !interval.is_zero() {
                tokio::time::sleep(interval).await;
            }
            let start = bytes.len();
            bytes.resize(length.min(start + CHUNK), 0);
            file.read_exact(&mut bytes[start..]).await?;
            self.state.progress.lock().unwrap().bytes = bytes.len() as u64;
            (self.observe)(Event::Read)?;
        }
        if file.read(&mut [0]).await? != 0 {
            return Err(LoadError::Read("File changed. Reopen it.".into()));
        }
        Ok(ReadFile {
            bytes,
            upload,
            _file: file_charge,
            _working: working,
        })
    }

    fn pipeline(
        &self,
        bytes: &[u8],
        decoder: &(impl PlyDecoder + Sync),
        upload: &mut PendingUpload,
    ) -> Result<(), LoadError> {
        let (tx, rx) = mpsc::sync_channel(QUEUE);
        thread::scope(|scope| {
            let producer = scope.spawn(move || {
                let mut batches = ply::Batches::new(bytes)?;
                while let Some((a, b)) = batches.pair() {
                    self.state.check()?;
                    let (left, right) =
                        rayon::join(|| a.decode(decoder), || b.map(|w| w.decode(decoder)));
                    for rows in [Some(left), right].into_iter().flatten() {
                        self.state.check()?;
                        let rows = rows?;
                        self.state.progress.lock().unwrap().converted += rows.len();
                        match tx.try_send(rows) {
                            Ok(()) => (),
                            Err(TrySendError::Full(rows)) => {
                                self.state.progress.lock().unwrap().backpressure += 1;
                                (self.observe)(Event::Full)?;
                                if tx.send(rows).is_err() {
                                    return Ok(());
                                }
                            }
                            Err(TrySendError::Disconnected(_)) => return Ok(()),
                        }
                    }
                }
                batches.finish()?;
                Ok::<(), LoadError>(())
            });
            // Move the receiver into the consumer. All early returns disconnect
            // a blocked send *before* scope joins the Rayon producer.
            let upload_batch = upload.batch_size().max(1);
            for rows in rx {
                self.state.check()?;
                self.state.progress.lock().unwrap().stage = Stage::Uploading;
                for first in (0..rows.len()).step_by(upload_batch) {
                    let end = (first + upload_batch).min(rows.len());
                    let indexes: Vec<usize> = (first..end).collect();
                    let batch = rows.gather(&indexes).map_err(|e| {
                        LoadError::Upload(format!("PLY upload batch {first}..{end}: {e:?}"))
                    })?;
                    let mut observed = Ok(());
                    upload.write(&batch, || {
                        self.state.progress.lock().unwrap().in_flight = true;
                        observed = (self.observe)(Event::Submitted);
                    })?;
                    self.state.progress.lock().unwrap().in_flight = false;
                    observed?;
                    self.state.check()?;
                    self.state.progress.lock().unwrap().uploaded += batch.len();
                }
            }
            producer
                .join()
                .map_err(|_| LoadError::Worker("decoder panicked".into()))?
        })
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests;
