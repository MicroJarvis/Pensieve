use super::{NativeUniformSamplerSnapshot, NativeUniformSchedule, copy, reserve};
use crate::{BoundedSamplerTraceSink, ParsedDataset, SamplerState, SamplerTraceBoundary};
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode};

fn error(code: ErrorCode, message: &str) -> DomainError {
    DomainError::try_new(code, message)
        .expect("sampler error")
        .with_context(ContextKey::Field, "native_deficit_schedule")
        .expect("sampler field")
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeficitSamplingConfig {
    pub power: f32,
    pub max_ratio: f32,
}

impl Default for DeficitSamplingConfig {
    fn default() -> Self {
        Self {
            power: 0.5,
            max_ratio: 8.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DeficitViewStat {
    pub sum: f32,
    pub count: u32,
}

impl DeficitViewStat {
    /// Reduce the latest raster backward for one camera. Supply `(source_index,
    /// screen_opacity_gradient)` in raster dispatch order, including zero rows,
    /// and the packed per-splat visit words from before the optimizer update.
    /// An empty reduction clears the camera row. The caller skips replacement
    /// if the camera mapping or raster gradient buffer was unavailable.
    ///
    /// The pinned B1 shader sums integer render counts within each 256-row
    /// workgroup. This CPU version folds the resulting floats in workgroup
    /// order. GPU atomic ordering can change rounding for sums above `2^24`.
    pub fn from_raster_rows(
        pre_optimizer_visits: &[u32],
        rows: impl IntoIterator<Item = (usize, f32)>,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        cancel.check()?;
        let mut stat = Self::default();
        let mut group_sum = 0u32;
        for (row, (source_index, screen_opacity_gradient)) in rows.into_iter().enumerate() {
            if row.is_multiple_of(256) {
                cancel.check()?;
                stat.sum += group_sum as f32;
                group_sum = 0;
            }
            let visits = pre_optimizer_visits.get(source_index).ok_or_else(|| {
                error(
                    ErrorCode::InvalidArgument,
                    "raster source index outside pre-optimizer visits",
                )
            })?;
            if !screen_opacity_gradient.is_finite() {
                return Err(error(
                    ErrorCode::ValueOutOfRange,
                    "screen opacity gradient must be finite",
                ));
            }
            if screen_opacity_gradient != 0.0 {
                group_sum += visits & 0xffff;
                stat.count = stat.count.checked_add(1).ok_or_else(|| {
                    error(
                        ErrorCode::ValueOutOfRange,
                        "view contribution count overflow",
                    )
                })?;
            }
        }
        cancel.check()?;
        stat.sum += group_sum as f32;
        Ok(stat)
    }

    /// Publish the complete current view table before issuing this logical step.
    pub const fn publication_due(enabled: bool, logical_step: u64) -> bool {
        enabled && logical_step != 0 && logical_step.is_multiple_of(100)
    }
}

/// IO-only counterpart of pinned DataManager CPU deficit scheduling for B1,
/// divisor 1 and unsplit pinhole views. The caller supplies the full input-view
/// stats table, including held-out rows. Stats are read at the next epoch build.
/// The public production schedule admission remains separate.
#[derive(Debug)]
pub struct NativeDeficitSchedule {
    config: DeficitSamplingConfig,
    stats: Vec<DeficitViewStat>,
    groups: NativeUniformSchedule,
    view: SamplerState,
    trace: SamplerTraceBoundary,
    pending_epoch: Option<(NativeUniformSchedule, SamplerState)>,
}

impl NativeDeficitSchedule {
    /// Peak sampler payload includes resident and speculative epochs (up to
    /// twice train membership each), the input stats table and weight scratch.
    /// Trace/snapshot storage is accounted for separately.
    pub fn host_peak_bound(train_count: usize, input_count: usize) -> Result<u64, DomainError> {
        let uniform = NativeUniformSchedule::host_peak_bound(train_count)?;
        if input_count < train_count || input_count > i32::MAX as usize {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "input count outside native range",
            ));
        }
        Ok(uniform
            + 2 * train_count as u64 * size_of::<usize>() as u64
            + input_count as u64 * (size_of::<DeficitViewStat>() + 2 * size_of::<f32>()) as u64)
    }

    pub fn owner_host_peak_bound(
        train_count: usize,
        input_count: usize,
    ) -> Result<u64, DomainError> {
        Ok(Self::host_peak_bound(train_count, input_count)?
            + 2 * train_count as u64 * size_of::<usize>() as u64
            + input_count as u64 * size_of::<DeficitViewStat>() as u64)
    }

    pub fn from_dataset(
        dataset: &ParsedDataset,
        seed: u64,
        config: DeficitSamplingConfig,
        max_host_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        cancel.check()?;
        let input_count = dataset.frames.len();
        if Self::host_peak_bound(dataset.split.train.len(), input_count)? > max_host_bytes {
            return Err(error(
                ErrorCode::AllocationFailed,
                "deficit sampler exceeds host budget",
            ));
        }
        if !config.power.is_finite() || !config.max_ratio.is_finite() {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "deficit parameters must be finite",
            ));
        }
        for (index, frame) in dataset.frames.iter().enumerate() {
            if index.is_multiple_of(256) {
                cancel.check()?;
            }
            if frame.model != spirula_core::CameraModel::Pinhole
                || frame.redistort.source_model != -1
                || frame.dist_coeffs.iter().any(|value| *value != 0.0)
            {
                return Err(error(
                    ErrorCode::UnimplementedOption,
                    "deficit stats require one undistorted pinhole view per input",
                ));
            }
        }
        let mut groups = NativeUniformSchedule::rewound_groups(dataset, seed, 1, cancel)?;
        let view = groups.build_epoch(cancel)?;
        let mut stats = reserve(input_count)?;
        stats.resize(input_count, DeficitViewStat::default());
        cancel.check()?;
        Ok(Self {
            config,
            stats,
            groups,
            view,
            trace: SamplerTraceBoundary::new_cpu_deficit(),
            pending_epoch: None,
        })
    }

    /// Replace the complete table at an idle boundary. A zero count marks an
    /// unknown input. A rejected publication leaves the previous table intact.
    pub fn set_view_stats(
        &mut self,
        stats: &[DeficitViewStat],
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        cancel.check()?;
        self.trace.require_idle()?;
        if stats.len() != self.stats.len() {
            return Err(error(
                ErrorCode::InvalidArgument,
                "view stats must cover every input",
            ));
        }
        for (index, stat) in stats.iter().enumerate() {
            if index.is_multiple_of(256) {
                cancel.check()?;
            }
            if stat.count != 0 && (!stat.sum.is_finite() || stat.sum < 0.0) {
                return Err(error(
                    ErrorCode::ValueOutOfRange,
                    "known view sums must be finite and nonnegative",
                ));
            }
        }
        cancel.check()?;
        self.stats.copy_from_slice(stats);
        Ok(())
    }

    pub fn committed_view(&self) -> &SamplerState {
        &self.view
    }

    pub fn committed_step(&self) -> u64 {
        self.trace.committed_step()
    }

    pub fn rng_draws(&self) -> u64 {
        self.groups.rng_draws()
    }

    pub fn issue(
        &mut self,
        sink: &mut BoundedSamplerTraceSink,
        cancel: &CancelToken,
    ) -> Result<usize, DomainError> {
        cancel.check()?;
        self.trace.require_idle()?;
        if self.view.remaining() == 0 {
            let (groups, view) = self.groups.prepare_next_deficit_epoch(
                &self.stats,
                self.config,
                Self::host_peak_bound(self.groups.grouped.len(), self.stats.len())?,
                cancel,
            )?;
            let ids = self.trace.issue(&view, sink, cancel)?;
            self.pending_epoch = Some((groups, view));
            Ok(ids[0])
        } else {
            Ok(self.trace.issue(&self.view, sink, cancel)?[0])
        }
    }

    pub fn complete(
        &mut self,
        frame_id: usize,
        sink: &mut BoundedSamplerTraceSink,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        self.trace.complete(frame_id, sink, cancel)
    }

    pub fn consume(
        &mut self,
        frame_id: usize,
        sink: &mut BoundedSamplerTraceSink,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        self.trace.consume(frame_id, sink, cancel)
    }

    /// Admit the commit event while leaving the cursor and epoch unpublished.
    pub fn admit_commit_success(
        &mut self,
        sink: &mut BoundedSamplerTraceSink,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        let view = match &self.pending_epoch {
            Some((_, view)) => view,
            None => &self.view,
        };
        self.trace.admit_commit_success(view, sink, cancel)
    }

    /// Publish the step after successful commit admission. Infallible under
    /// the same precondition as `SamplerTraceBoundary::publish_commit_success`.
    pub fn publish_commit_success(&mut self) -> u64 {
        if let Some((_, view)) = &mut self.pending_epoch {
            let step = self.trace.publish_commit_success(view);
            (self.groups, self.view) = self.pending_epoch.take().expect("pending epoch");
            step
        } else {
            self.trace.publish_commit_success(&mut self.view)
        }
    }

    pub fn retract_commit_admit(
        &mut self,
        sink: &mut BoundedSamplerTraceSink,
    ) -> Result<(), DomainError> {
        self.trace.retract_commit_admit(sink)
    }

    pub fn commit_success(
        &mut self,
        sink: &mut BoundedSamplerTraceSink,
        cancel: &CancelToken,
    ) -> Result<u64, DomainError> {
        self.admit_commit_success(sink, cancel)?;
        Ok(self.publish_commit_success())
    }

    pub fn abort(
        &mut self,
        reason: impl Into<String>,
        sink: &mut BoundedSamplerTraceSink,
    ) -> Result<(), DomainError> {
        self.trace.abort(reason, sink)?;
        self.pending_epoch = None;
        Ok(())
    }

    pub fn snapshot_host_bytes(&self) -> u64 {
        self.groups.snapshot_host_bytes_for_view(&self.view)
            + (size_of::<Self>() - size_of::<NativeUniformSamplerSnapshot>()) as u64
            + self.stats.len() as u64 * size_of::<DeficitViewStat>() as u64
    }

    /// Clone an idle in-memory boundary, including RNG, shuffled groups, the
    /// realized epoch and cursor, the latest stats and trace sequence numbers.
    pub fn snapshot(
        &self,
        max_snapshot_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        cancel.check()?;
        self.trace.require_idle()?;
        if self.snapshot_host_bytes() > max_snapshot_bytes {
            return Err(error(
                ErrorCode::AllocationFailed,
                "deficit sampler snapshot exceeds host budget",
            ));
        }
        let (groups, view, trace) = self
            .groups
            .snapshot(&self.view, &self.trace, max_snapshot_bytes, cancel)?
            .restore();
        Ok(Self {
            config: self.config,
            stats: copy(&self.stats, cancel)?,
            groups,
            view,
            trace,
            pending_epoch: None,
        })
    }
}

impl NativeUniformSchedule {
    /// Build the next B1 epoch from the published view stats without changing
    /// this sampler. Group state and its RNG publish with the committed view.
    pub fn prepare_next_deficit_epoch(
        &self,
        stats: &[DeficitViewStat],
        config: DeficitSamplingConfig,
        max_host_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<(Self, SamplerState), DomainError> {
        cancel.check()?;
        if self.batch_size != 1 {
            return Err(error(
                ErrorCode::UnimplementedOption,
                "deficit sampler requires batch size one",
            ));
        }
        if NativeDeficitSchedule::host_peak_bound(self.grouped.len(), stats.len())? > max_host_bytes
        {
            return Err(error(
                ErrorCode::AllocationFailed,
                "next deficit epoch exceeds sampler budget",
            ));
        }
        for chunk in self.grouped.chunks(256) {
            cancel.check()?;
            if chunk.iter().any(|&index| index >= stats.len()) {
                return Err(error(
                    ErrorCode::InvalidArgument,
                    "view stats must cover every training frame index",
                ));
            }
        }
        let mut next = self.copy_for_epoch(self.next_epoch_number()?, cancel)?;
        let view = build_epoch(&mut next, stats, config, cancel)?;
        Ok((next, view))
    }
}

fn view_weights(
    stats: &[DeficitViewStat],
    config: DeficitSamplingConfig,
    cancel: &CancelToken,
) -> Result<Vec<f32>, DomainError> {
    let mut means = reserve(stats.len())?;
    let mut known = reserve(stats.len())?;
    for (index, stat) in stats.iter().enumerate() {
        if index.is_multiple_of(256) {
            cancel.check()?;
        }
        if stat.count == 0 {
            means.push(-1.0);
        } else {
            let mean = (f64::from(stat.sum) / f64::from(stat.count)) as f32;
            known.push(mean);
            means.push(mean);
        }
    }
    if known.is_empty() {
        return Ok(Vec::new());
    }
    let middle = known.len() / 2;
    let (_, &mut reference, _) = known.select_nth_unstable_by(middle, f32::total_cmp);
    let max_ratio = config.max_ratio.max(1.0);
    for (index, mean) in means.iter_mut().enumerate() {
        if index.is_multiple_of(256) {
            cancel.check()?;
        }
        *mean = if *mean < 0.0 {
            1.0
        } else {
            ((reference + 1.0) / (*mean + 1.0))
                .clamp(1.0 / max_ratio, max_ratio)
                .powf(config.power)
        };
        if !mean.is_finite() || *mean <= 0.0 {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "deficit weight must be finite and positive",
            ));
        }
    }
    Ok(means)
}

fn build_epoch(
    groups: &mut NativeUniformSchedule,
    stats: &[DeficitViewStat],
    config: DeficitSamplingConfig,
    cancel: &CancelToken,
) -> Result<SamplerState, DomainError> {
    let weights = view_weights(stats, config, cancel)?;
    if weights.is_empty() {
        return groups.build_epoch(cancel);
    }
    groups.shuffle_groups(cancel)?;
    let limit = 2 * groups.grouped.len();
    let mut order = reserve(limit)?;
    for span in groups.offsets.windows(2) {
        let indices = &groups.grouped[span[0]..span[1]];
        let mut sum = 0.0;
        for (position, &index) in indices.iter().enumerate() {
            if position.is_multiple_of(256) {
                cancel.check()?;
            }
            sum += f64::from(weights[index]);
        }
        let begin = order.len();
        for (position, &index) in indices.iter().enumerate() {
            if position.is_multiple_of(256) {
                cancel.check()?;
            }
            let expected = indices.len() as f64 * f64::from(weights[index]) / sum.max(1e-30);
            let whole = expected.floor();
            let draw = groups.rng.next()? as f64 / 18_446_744_073_709_551_616.0;
            let copies = whole as usize + usize::from(draw < expected - whole);
            if copies > limit - order.len() {
                return Err(error(
                    ErrorCode::AllocationFailed,
                    "deficit epoch exceeds multiplicity bound",
                ));
            }
            let end = order.len() + copies;
            while order.len() < end {
                cancel.check()?;
                order.resize((order.len() + 256).min(end), index);
            }
        }
        if order.len() == begin {
            if indices.len() > limit - order.len() {
                return Err(error(
                    ErrorCode::AllocationFailed,
                    "deficit fallback exceeds multiplicity bound",
                ));
            }
            for chunk in indices.chunks(256) {
                cancel.check()?;
                order.extend_from_slice(chunk);
            }
        }
        groups.rng.shuffle(&mut order[begin..], cancel)?;
    }
    groups.rng.shuffle(&mut order, cancel)?;
    Ok(SamplerState {
        version: 1,
        seed: groups.seed,
        epoch: groups.epoch,
        cursor: 0,
        frame_indices: order,
    })
}
