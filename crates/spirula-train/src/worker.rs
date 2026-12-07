//! P5-F01: bounded data/step scheduling on the application-owned worker thread.
//! No application session state, threads, or terminal-event history live here.

use std::mem::size_of;
use std::sync::mpsc::{SyncSender, TrySendError};
use std::time::Instant;

use spirula_core::{
    CancelToken, ContextKey, DomainError, ErrorCode, ProgressMetric, ProgressSnapshot,
};
use spirula_io::{
    BoundedDatasetLoader, BoundedLoaderConfig, LoadedRgbFrame, ParsedDataset, PreparedDataset,
    SamplerState,
};

use crate::TrainPlan;

fn error(code: ErrorCode, field: &str, message: &str) -> DomainError {
    DomainError::try_new(code, message)
        .expect("training worker error")
        .with_context(ContextKey::Field, field)
        .expect("training worker field")
}

#[derive(Clone, Debug)]
pub struct TrainingWorkerOptions {
    /// Actual batch size, bounded by the resolved plan's maximum. The final
    /// batch of an epoch may be shorter; a batch never crosses epochs.
    pub batch_size: usize,
    pub loader: BoundedLoaderConfig,
}

impl Default for TrainingWorkerOptions {
    fn default() -> Self {
        Self {
            batch_size: 1,
            loader: BoundedLoaderConfig::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepSchedule {
    /// Zero-based step about to execute; the first update is step 0, matching C++.
    pub step: u64,
    /// Training termination horizon (`num_iterations` / plan.resolved.iterations).
    pub total_steps: u64,
    /// LR / schedule time domain (`max_steps`). Independent of [`Self::total_steps`].
    pub lr_max_steps: u64,
    pub epoch: u64,
    /// Signals evaluation due after this successful update. Evaluation itself
    /// belongs to P5-F04, and does not run in the scheduler.
    pub evaluate_after: bool,
    /// Budget left after loader, batch and sampler payload bounds. The step
    /// implementation must account model/optimizer/render state within this.
    pub kernel_host_byte_budget: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrainingStepResult {
    pub loss: f64,
    pub splats: u64,
}

/// The same boundary for fake tests and the real GPU optimizer (P5-F02).
/// `Err` must leave the model/optimizer unchanged. `Ok` acknowledges one fully
/// committed update; validate model/gradient/metrics before committing. A late
/// cancellation after commit must return `Ok`, so sampling cannot get out of sync.
pub trait TrainingStep {
    fn execute(
        &mut self,
        plan: &TrainPlan,
        dataset: &ParsedDataset,
        batch: &[LoadedRgbFrame],
        schedule: StepSchedule,
        cancel: &CancelToken,
    ) -> Result<TrainingStepResult, DomainError>;
}

#[derive(Clone, Debug, PartialEq)]
pub struct TrainingProgress {
    /// Assigned by the application owner. Preserve this when forwarding and
    /// discard reports for older runs; the scheduler never assigns session IDs.
    pub run_tag: u64,
    pub epoch: u64,
    pub batch_frames: usize,
    pub evaluate_due: bool,
    pub snapshot: ProgressSnapshot,
}

#[derive(Clone, Debug)]
pub struct TrainingRunReport {
    pub final_progress: TrainingProgress,
    pub dropped_progress: u64,
}

/// Owns data sampling and committed step count only. Application remains the
/// unique session owner and decides admission, pause, save, terminal and retry.
pub struct TrainingWorker {
    plan: TrainPlan,
    loader: BoundedDatasetLoader,
    sampler: SamplerState,
    batch_size: usize,
    completed_steps: u64,
    host_payload_peak_bound: u64,
    started: Instant,
    latest: TrainingProgress,
    dropped_progress: u64,
    kernel_contract_broken: bool,
}

enum WorkerDataset {
    Parsed(Box<ParsedDataset>),
    Prepared(PreparedDataset),
}

impl WorkerDataset {
    fn dataset(&self) -> &ParsedDataset {
        match self {
            Self::Parsed(dataset) => dataset,
            Self::Prepared(prepared) => prepared.dataset(),
        }
    }
}

impl TrainingWorker {
    pub fn new(
        run_tag: u64,
        plan: TrainPlan,
        dataset: ParsedDataset,
        options: TrainingWorkerOptions,
    ) -> Result<Self, DomainError> {
        Self::new_inner(
            run_tag,
            plan,
            WorkerDataset::Parsed(Box::new(dataset)),
            options,
        )
    }

    /// Content-bound production input. Historical callers may still use `new`.
    pub fn new_prepared(
        run_tag: u64,
        plan: TrainPlan,
        prepared: PreparedDataset,
        options: TrainingWorkerOptions,
    ) -> Result<Self, DomainError> {
        if plan.dataset.dataset_id != prepared.identity().digest {
            return Err(error(
                ErrorCode::IntegrityMismatch,
                "dataset_id",
                "prepared content differs from the training plan",
            ));
        }
        Self::new_inner(run_tag, plan, WorkerDataset::Prepared(prepared), options)
    }

    fn new_inner(
        run_tag: u64,
        plan: TrainPlan,
        input: WorkerDataset,
        options: TrainingWorkerOptions,
    ) -> Result<Self, DomainError> {
        plan.verify_digest()?;
        crate::plan::validate_loaded_plan(&plan)?;
        // A historical plan remains readable, but execution must pass today's
        // pinned production guards before loader/sampler allocation.
        let loaded = spirula_core::LoadedTrainConfig::parse(&plan.config)?;
        crate::reference_admission::validate_reference_training_options(&loaded.config)?;
        if run_tag == 0
            || options.batch_size == 0
            || options.batch_size as u64 > plan.resolved.max_train_batch_size
        {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "worker",
                "run tag and batch size must be positive and within the plan",
            ));
        }
        let dataset = input.dataset();
        validate_dataset(&plan, dataset)?;
        let batch_size = options.batch_size.min(dataset.split.train.len());
        let max_rgb = u64::from(plan.dataset.max_width)
            .checked_mul(u64::from(plan.dataset.max_height))
            .and_then(|v| v.checked_mul(3));
        let max_path = dataset
            .frames
            .iter()
            .map(|f| f.path.as_os_str().len())
            .max()
            .unwrap_or(0) as u64;
        let image_identity_bytes = match &input {
            WorkerDataset::Prepared(prepared) => prepared.image_identity_bytes(),
            WorkerDataset::Parsed(_) => 0,
        };
        let peak = max_rgb
            .and_then(|v| v.checked_add(size_of::<LoadedRgbFrame>() as u64 + max_path))
            .and_then(|v| v.checked_mul(batch_size as u64))
            .and_then(|v| v.checked_add(options.loader.cache_byte_cap))
            .and_then(|v| v.checked_add(options.loader.in_flight_decode_byte_cap))
            .and_then(|v| {
                v.checked_add(
                    (dataset.split.train.len() as u64)
                        .checked_mul(2 * size_of::<usize>() as u64)?,
                )
            })
            .and_then(|v| v.checked_add(4096))
            .and_then(|v| v.checked_add(image_identity_bytes))
            .ok_or_else(|| {
                error(
                    ErrorCode::ValueOutOfRange,
                    "host_bytes",
                    "worker payload bound overflow",
                )
            })?
            .max(dataset.frames.len() as u64 + 4096);
        if peak >= plan.budget.host_bytes {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "host_bytes",
                "loader, batch and sampler leave no kernel host budget",
            ));
        }
        validate_splits(&plan, dataset)?;
        // No loader threads or image allocation before the aggregate preflight.
        let loader = match input {
            WorkerDataset::Parsed(dataset) => BoundedDatasetLoader::new(*dataset, options.loader)?,
            WorkerDataset::Prepared(dataset) => {
                BoundedDatasetLoader::new_prepared(dataset, options.loader)?
            }
        };
        let sampler = loader.new_sampler()?;
        let latest = TrainingProgress {
            run_tag,
            epoch: 0,
            batch_frames: 0,
            evaluate_due: false,
            snapshot: ProgressSnapshot::try_new(
                0,
                Some(plan.resolved.iterations),
                0,
                0,
                None,
                vec![],
            )?,
        };
        Ok(Self {
            plan,
            loader,
            sampler,
            batch_size,
            completed_steps: 0,
            host_payload_peak_bound: peak,
            started: Instant::now(),
            latest,
            dropped_progress: 0,
            kernel_contract_broken: false,
        })
    }

    pub fn plan(&self) -> &TrainPlan {
        &self.plan
    }
    pub fn dataset(&self) -> &ParsedDataset {
        self.loader.dataset()
    }
    pub fn sampler(&self) -> &SamplerState {
        &self.sampler
    }
    pub fn latest(&self) -> &TrainingProgress {
        &self.latest
    }
    pub fn completed_steps(&self) -> u64 {
        self.completed_steps
    }

    /// Restore the committed sampler/step boundary from a validated snapshot.
    /// The dataset order must match the loader's train split; the next call to
    /// `advance` continues at the first unconsumed frame.
    pub fn resume_from_state(
        mut self,
        sampler: SamplerState,
        completed_steps: u64,
    ) -> Result<Self, DomainError> {
        if completed_steps > self.plan.resolved.iterations {
            return Err(error(
                ErrorCode::IntegrityMismatch,
                "step",
                "checkpoint step exceeds plan iterations",
            ));
        }
        let expected = self.loader.dataset().split.train.clone();
        let mut actual = sampler.frame_indices.clone();
        let mut sorted_expected = expected;
        actual.sort_unstable();
        sorted_expected.sort_unstable();
        let mut canonical = SamplerState::new(sampler.seed, &sorted_expected)?;
        canonical.set_epoch(sampler.epoch);
        if actual != sorted_expected
            || sampler.cursor > sampler.frame_indices.len()
            || sampler.frame_indices != canonical.frame_indices
        {
            return Err(error(
                ErrorCode::IntegrityMismatch,
                "sampler",
                "checkpoint sampler does not match the dataset split or canonical epoch order",
            ));
        }
        self.sampler = sampler;
        self.completed_steps = completed_steps;
        self.latest = TrainingProgress {
            run_tag: self.latest.run_tag,
            epoch: self.sampler.epoch,
            batch_frames: 0,
            evaluate_due: false,
            snapshot: ProgressSnapshot::try_new(
                completed_steps,
                Some(self.plan.resolved.iterations),
                0,
                0,
                None,
                vec![],
            )?,
        };
        Ok(self)
    }
    pub fn retry_failed_frame(&self, frame_index: usize) -> Result<bool, DomainError> {
        self.loader.retry_failed(frame_index)
    }
    pub fn loader_metrics(&self) -> spirula_io::LoaderMetrics {
        self.loader.metrics()
    }
    /// Accounted worker payload, excluding the moved-in parsed metadata/plan,
    /// decoder internals, allocator/driver overhead and the step kernel.
    pub fn host_payload_peak_bound_bytes(&self) -> u64 {
        self.host_payload_peak_bound
    }

    /// Execute at most one update. An exhausted run returns None. Cancellation,
    /// decode and execution errors preserve the previous sampler/step boundary.
    pub fn advance(
        &mut self,
        kernel: &mut impl TrainingStep,
        cancel: &CancelToken,
    ) -> Result<Option<TrainingProgress>, DomainError> {
        if self.kernel_contract_broken {
            return Err(error(
                ErrorCode::InvalidState,
                "kernel",
                "a kernel published an invalid committed result; rebuild the worker",
            ));
        }
        if self.completed_steps == self.plan.resolved.iterations {
            return Ok(None);
        }
        cancel.check()?;
        let mut candidate = self.sampler.clone();
        if candidate.remaining() == 0 {
            if candidate.epoch == u64::MAX {
                return Err(error(
                    ErrorCode::ValueOutOfRange,
                    "epoch",
                    "sampler epoch overflow",
                ));
            }
            candidate.next_epoch();
        }
        let batch = self
            .loader
            .next_batch(&mut candidate, self.batch_size, Some(cancel))?;
        cancel.check()?;
        let next_step = self.completed_steps + 1;
        let evaluate_after = next_step == self.plan.resolved.iterations
            || next_step.is_multiple_of(self.plan.resolved.eval_interval);
        let schedule = StepSchedule {
            step: self.completed_steps,
            total_steps: self.plan.resolved.iterations,
            lr_max_steps: self.plan.resolved.max_steps,
            epoch: candidate.epoch,
            evaluate_after,
            kernel_host_byte_budget: self.plan.budget.host_bytes - self.host_payload_peak_bound,
        };
        let result = kernel.execute(&self.plan, self.loader.dataset(), &batch, schedule, cancel)?;
        // Success is the commit acknowledgement, even if cancel arrived in the
        // final instructions of the kernel. Do not check cancel before counting it.
        self.sampler = candidate;
        self.completed_steps = next_step;
        self.latest = TrainingProgress {
            run_tag: self.latest.run_tag,
            epoch: self.sampler.epoch,
            batch_frames: batch.len(),
            evaluate_due: evaluate_after,
            snapshot: ProgressSnapshot {
                step: next_step,
                total_steps: Some(self.plan.resolved.iterations),
                splats: result.splats,
                elapsed_ms: self.started.elapsed().as_millis().min(u128::from(u64::MAX)) as u64,
                eta_ms: None,
                metrics: vec![ProgressMetric {
                    name: "loss".into(),
                    value: result.loss,
                }],
            },
        };
        // An invalid successful result violates the kernel contract; record the
        // acknowledged commit then stop, rather than silently losing the step.
        if let Err(err) = self.latest.snapshot.validate() {
            self.kernel_contract_broken = true;
            return Err(err);
        }
        if result.splats > self.plan.resolved.max_splats {
            self.kernel_contract_broken = true;
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "splats",
                "kernel exceeded planned splat count",
            ));
        }
        Ok(Some(self.latest.clone()))
    }

    /// Convenience loop for a headless/application worker. Progress is lossy,
    /// terminal state is returned directly and never shares this bounded queue.
    pub fn run(
        &mut self,
        kernel: &mut impl TrainingStep,
        cancel: &CancelToken,
        progress: &SyncSender<TrainingProgress>,
    ) -> Result<TrainingRunReport, DomainError> {
        while let Some(event) = self.advance(kernel, cancel)? {
            match progress.try_send(event) {
                Ok(()) => {}
                Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {
                    self.dropped_progress = self.dropped_progress.saturating_add(1);
                }
            }
        }
        Ok(TrainingRunReport {
            final_progress: self.latest.clone(),
            dropped_progress: self.dropped_progress,
        })
    }
}

fn validate_dataset(plan: &TrainPlan, dataset: &ParsedDataset) -> Result<(), DomainError> {
    let expected = &plan.dataset;
    if dataset.split.train.len() as u64 != expected.train_images
        || dataset.split.eval.len() as u64 != expected.eval_images
        || dataset.split.validation.len() as u64 != expected.validation_images
        || dataset.points.num() as u64 != expected.point_count
        || dataset.frames.iter().map(|f| f.width).max() != Some(expected.max_width)
        || dataset.frames.iter().map(|f| f.height).max() != Some(expected.max_height)
    {
        return Err(error(
            ErrorCode::IntegrityMismatch,
            "dataset",
            "dataset dimensions, split or point count differ from the plan",
        ));
    }
    Ok(())
}

fn validate_splits(plan: &TrainPlan, dataset: &ParsedDataset) -> Result<(), DomainError> {
    let overlap_eval = spirula_core::LoadedTrainConfig::parse(&plan.config)?
        .config
        .eval_mode
        == "all";
    let mut seen = vec![0u8; dataset.frames.len()];
    for (indices, flag) in [
        (&dataset.split.train, 1u8),
        (&dataset.split.eval, 2),
        (&dataset.split.validation, 4),
    ] {
        for &index in indices {
            let Some(previous) = seen.get_mut(index) else {
                return Err(error(
                    ErrorCode::InvalidArgument,
                    "split",
                    "split index is out of range",
                ));
            };
            if *previous & flag != 0
                || (!overlap_eval && *previous != 0)
                || (flag == 4 && *previous & 1 != 0)
            {
                return Err(error(
                    ErrorCode::InvalidArgument,
                    "split",
                    "duplicate or conflicting split indices",
                ));
            }
            *previous |= flag;
        }
    }
    Ok(())
}
