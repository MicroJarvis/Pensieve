//! Read-only held-out rendering and offline image metrics.
//!
//! The evaluator owns no training state. A renderer supplies one immutable
//! model snapshot before and after each run, and the evaluator rejects a run
//! when that identity changes. Rendered frames are compared with the authored
//! [`View`] raster at the view's calibrated dimensions.
//!
//! Schema 2 records the session ID and full source point version in both
//! snapshots. Schema 1 archives can still be read, but cannot authorize a
//! session render. A standalone PLY has an import version and no session.
//! [`crate::EngineWorker`] uses [`pensieve_engine::TrainingEngine::committed_model`]
//! and rejects missing or stale backend rows with [`EvaluationError::SnapshotChanged`].

mod brush;
pub(crate) use brush::digest as parameter_digest;
pub use brush::{BrushHeldOutRenderer, EvaluationModel, EvaluationSource};

use pensieve_core::Cancellation;
use pensieve_engine::ModelRevision;
use pensieve_io::dataset::View;
use pensieve_scene::PointVersion;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::BTreeMap, fmt, fs, io, path::Path};

const C1: f64 = 0.01 * 0.01;
const C2: f64 = 0.03 * 0.03;

/// A metric requested by a run. PSNR and SSIM are built-in and have no
/// external payload. LPIPS remains explicit so a caller cannot accidentally
/// turn a missing license into a fabricated score.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum Metric {
    Psnr,
    Ssim,
    Lpips,
}

impl Metric {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Psnr => "PSNR",
            Self::Ssim => "SSIM",
            Self::Lpips => "LPIPS",
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LicenseStatus {
    pub available: bool,
    pub reason: String,
    pub evidence: Option<String>,
}

impl LicenseStatus {
    pub fn available(reason: impl Into<String>, evidence: impl Into<String>) -> Self {
        Self {
            available: true,
            reason: reason.into(),
            evidence: Some(evidence.into()),
        }
    }

    pub fn unavailable(reason: impl Into<String>) -> Self {
        Self {
            available: false,
            reason: reason.into(),
            evidence: None,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LicenseManifest {
    pub psnr: LicenseStatus,
    pub ssim: LicenseStatus,
    pub lpips: LicenseStatus,
}

impl Default for LicenseManifest {
    fn default() -> Self {
        Self {
            psnr: LicenseStatus::available("built-in mathematical metric", "Pensieve application"),
            ssim: LicenseStatus::available("built-in mathematical metric", "Pensieve application"),
            lpips: LicenseStatus::unavailable(
                "LPIPS is disabled because VGG and calibration-weight authorization is unverified",
            ),
        }
    }
}

impl LicenseManifest {
    pub fn status(&self, metric: Metric) -> &LicenseStatus {
        match metric {
            Metric::Psnr => &self.psnr,
            Metric::Ssim => &self.ssim,
            Metric::Lpips => &self.lpips,
        }
    }

    pub fn statuses(&self) -> BTreeMap<String, LicenseStatus> {
        [Metric::Psnr, Metric::Ssim, Metric::Lpips]
            .into_iter()
            .map(|metric| (metric.as_str().to_owned(), self.status(metric).clone()))
            .collect()
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvaluationConfig {
    pub model_revision: u64,
    pub metrics: Vec<Metric>,
    pub licenses: LicenseManifest,
    /// Caller-owned fields are retained verbatim in the archive for audit.
    pub external: BTreeMap<String, Value>,
}

impl EvaluationConfig {
    pub fn new(revision: ModelRevision, metrics: impl IntoIterator<Item = Metric>) -> Self {
        Self {
            model_revision: revision.0,
            metrics: metrics.into_iter().collect(),
            licenses: LicenseManifest::default(),
            external: BTreeMap::new(),
        }
    }

    pub fn validate(&self) -> Result<(), EvaluationError> {
        if self.metrics.is_empty() {
            return Err(EvaluationError::InvalidConfig(
                "at least one metric must be requested".into(),
            ));
        }
        let mut seen = BTreeMap::new();
        for metric in &self.metrics {
            if seen.insert(*metric, ()).is_some() {
                return Err(EvaluationError::InvalidConfig(format!(
                    "metric {} is requested more than once",
                    metric.as_str()
                )));
            }
            let status = self.licenses.status(*metric);
            if *metric == Metric::Lpips && status.available {
                return Err(EvaluationError::UnlicensedMetric {
                    metric: *metric,
                    reason: LicenseManifest::default().lpips.reason,
                });
            }
            if !status.available {
                return Err(EvaluationError::UnlicensedMetric {
                    metric: *metric,
                    reason: status.reason.clone(),
                });
            }
        }
        Ok(())
    }
}

/// An observation of the committed model. An externally supplied snapshot
/// is only an expectation, never evidence of what Brush rendered.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ModelSnapshot {
    /// Absent for standalone assets and legacy archives.
    #[serde(default)]
    pub session_id: Option<u64>,
    /// The worker's version for a session, the import version for an asset.
    /// Legacy archives and renderers without a point model have no version.
    #[serde(default)]
    pub point_version: Option<PointVersion>,
    pub revision: u64,
    pub training_step: u64,
    pub optimizer_generation: u64,
    pub refinement_generation: u64,
    pub parameter_digest: String,
}

impl ModelSnapshot {
    pub fn for_revision(revision: ModelRevision, parameter_digest: impl Into<String>) -> Self {
        Self {
            session_id: None,
            point_version: None,
            revision: revision.0,
            training_step: 0,
            optimizer_generation: 0,
            refinement_generation: 0,
            parameter_digest: parameter_digest.into(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum MetricValue {
    Finite(f64),
    PositiveInfinity,
}

impl MetricValue {
    fn from_f64(value: f64) -> Result<Self, EvaluationError> {
        if value == f64::INFINITY {
            Ok(Self::PositiveInfinity)
        } else if value.is_finite() {
            Ok(Self::Finite(value))
        } else {
            Err(EvaluationError::NonFiniteMetric)
        }
    }

    pub fn as_f64(self) -> f64 {
        match self {
            Self::Finite(value) => value,
            Self::PositiveInfinity => f64::INFINITY,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum MetricResult {
    Available { value: MetricValue },
    Unavailable { reason: String },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ViewMetrics {
    pub id: u64,
    /// Exact training step that produced the evaluated model.
    #[serde(default)]
    pub step: u64,
    pub size: [u32; 2],
    pub psnr: Option<MetricResult>,
    pub ssim: Option<MetricResult>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvaluationSummary {
    /// Exact training step associated with every metric in this summary.
    #[serde(default)]
    pub step: u64,
    pub view_count: usize,
    pub metrics: BTreeMap<String, MetricResult>,
    pub per_view: Vec<ViewMetrics>,
    pub licenses: BTreeMap<String, LicenseStatus>,
}

impl EvaluationSummary {
    /// Preserve a visible evaluation row when rendering or decoding fails.
    /// Missing metrics are explicit and carry the bilingual-ready technical
    /// reason for the UI to display without altering the training state.
    pub fn unavailable(step: u64, views: &[View], reason: impl Into<String>) -> Self {
        let reason = reason.into();
        let unavailable = || MetricResult::Unavailable {
            reason: reason.clone(),
        };
        let per_view = views
            .iter()
            .map(|view| ViewMetrics {
                id: view.id().0,
                step,
                size: view.camera().intrinsics.size().to_array(),
                psnr: Some(unavailable()),
                ssim: Some(unavailable()),
            })
            .collect();
        Self {
            step,
            view_count: views.len(),
            metrics: BTreeMap::from([
                ("PSNR".into(), unavailable()),
                ("SSIM".into(), unavailable()),
            ]),
            per_view,
            licenses: LicenseManifest::default().statuses(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvaluationArchive {
    pub schema: u32,
    pub command: Vec<String>,
    pub exit_code: i32,
    pub config: EvaluationConfig,
    pub summary: EvaluationSummary,
    pub snapshot_before: ModelSnapshot,
    pub snapshot_after: ModelSnapshot,
    pub snapshot_unchanged: bool,
    pub negative_controls: BTreeMap<String, String>,
}

impl EvaluationArchive {
    pub const SCHEMA: u32 = 2;

    pub fn write_json(&self, path: &Path) -> Result<(), EvaluationError> {
        self.validate()?;
        let bytes = serde_json::to_vec_pretty(self).map_err(EvaluationError::ArchiveJson)?;
        atomic_write(path, &bytes).map_err(EvaluationError::ArchiveIo)
    }

    fn validate(&self) -> Result<(), EvaluationError> {
        for result in self.summary.metrics.values() {
            validate_metric_result(result)?;
        }
        for view in &self.summary.per_view {
            for result in [&view.psnr, &view.ssim].into_iter().flatten() {
                validate_metric_result(result)?;
            }
        }
        Ok(())
    }
}

fn validate_metric_result(result: &MetricResult) -> Result<(), EvaluationError> {
    if let MetricResult::Available {
        value: MetricValue::Finite(value),
    } = result
        && !value.is_finite()
    {
        return Err(EvaluationError::NonFiniteMetric);
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq)]
pub struct RenderedFrame {
    pub size: [u32; 2],
    pub rgb: Vec<[f32; 3]>,
}

impl RenderedFrame {
    pub fn from_rgb8(size: [u32; 2], bytes: &[u8]) -> Result<Self, EvaluationError> {
        let pixels = pixel_count(size)?;
        if bytes.len() != pixels.checked_mul(3).ok_or(EvaluationError::SizeOverflow)? {
            return Err(EvaluationError::SizeMismatch {
                view: None,
                expected: size,
                actual: [0, 0],
            });
        }
        Ok(Self {
            size,
            rgb: bytes
                .as_chunks::<3>()
                .0
                .iter()
                .map(|pixel| {
                    [
                        f32::from(pixel[0]) / 255.0,
                        f32::from(pixel[1]) / 255.0,
                        f32::from(pixel[2]) / 255.0,
                    ]
                })
                .collect(),
        })
    }
}

/// Renderer boundary used by application jobs and deterministic tests.
pub trait HeldOutRenderer {
    type Error: fmt::Display;

    fn snapshot(&self) -> ModelSnapshot;

    /// Fallible validation for renderers with a separate resident copy.
    fn checked_snapshot(&self) -> Result<ModelSnapshot, EvaluationError> {
        Ok(self.snapshot())
    }

    fn render(&mut self, view: &View) -> Result<RenderedFrame, Self::Error>;
}

#[derive(Debug)]
pub enum EvaluationError {
    EmptyHeldOut,
    InvalidConfig(String),
    UnlicensedMetric {
        metric: Metric,
        reason: String,
    },
    Cancelled,
    Render {
        view: u64,
        message: String,
    },
    Decode {
        view: u64,
        message: String,
    },
    SizeMismatch {
        view: Option<u64>,
        expected: [u32; 2],
        actual: [u32; 2],
    },
    NonFinitePixels {
        view: u64,
        side: &'static str,
    },
    NonFiniteMetric,
    SnapshotChanged,
    SizeOverflow,
    ArchiveIo(io::Error),
    ArchiveJson(serde_json::Error),
}

impl fmt::Display for EvaluationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyHeldOut => f.write_str("held-out evaluation requires at least one view"),
            Self::InvalidConfig(error) => write!(f, "invalid evaluation config: {error}"),
            Self::UnlicensedMetric { metric, reason } => {
                write!(f, "metric {} is unavailable: {reason}", metric.as_str())
            }
            Self::Cancelled => f.write_str("offline evaluation cancelled"),
            Self::Render { view, message } => write!(f, "render failed for view {view}: {message}"),
            Self::Decode { view, message } => {
                write!(f, "reference decode failed for view {view}: {message}")
            }
            Self::SizeMismatch {
                view,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "size mismatch for view {view:?}: expected {expected:?}, got {actual:?}"
                )
            }
            Self::NonFinitePixels { view, side } => {
                write!(f, "non-finite {side} pixels for view {view}")
            }
            Self::NonFiniteMetric => f.write_str("metric result is non-finite"),
            Self::SnapshotChanged => {
                f.write_str("model snapshot changed during read-only evaluation")
            }
            Self::SizeOverflow => f.write_str("image size overflow"),
            Self::ArchiveIo(error) => write!(f, "evaluation archive I/O failed: {error}"),
            Self::ArchiveJson(error) => {
                write!(f, "evaluation archive serialization failed: {error}")
            }
        }
    }
}

impl std::error::Error for EvaluationError {}

/// An in-memory result retains rendered frames so a caller can archive the
/// exact output alongside the metrics and configuration.
#[derive(Debug)]
pub struct EvaluationRun {
    pub summary: EvaluationSummary,
    pub snapshot_before: ModelSnapshot,
    pub snapshot_after: ModelSnapshot,
    pub frames: Vec<(u64, RenderedFrame)>,
}

impl EvaluationRun {
    pub fn archive(
        &self,
        config: EvaluationConfig,
        command: Vec<String>,
        exit_code: i32,
        negative_controls: BTreeMap<String, String>,
    ) -> EvaluationArchive {
        EvaluationArchive {
            schema: EvaluationArchive::SCHEMA,
            command,
            exit_code,
            config,
            summary: self.summary.clone(),
            snapshot_before: self.snapshot_before.clone(),
            snapshot_after: self.snapshot_after.clone(),
            snapshot_unchanged: self.snapshot_before == self.snapshot_after,
            negative_controls,
        }
    }

    /// Write one self-contained run directory. Rendered RGB frames are kept
    /// next to the JSON archive so a later audit can compare pixels and
    /// metrics without rerunning the model.
    pub fn write_archive(
        &self,
        directory: &Path,
        config: EvaluationConfig,
        command: Vec<String>,
        exit_code: i32,
        negative_controls: BTreeMap<String, String>,
    ) -> Result<EvaluationArchive, EvaluationError> {
        fs::create_dir_all(directory).map_err(EvaluationError::ArchiveIo)?;
        let frames = directory.join("rendered");
        fs::create_dir_all(&frames).map_err(EvaluationError::ArchiveIo)?;
        for (id, frame) in &self.frames {
            check_finite(*id, "rendered", &frame.rgb)?;
            let expected_pixels = pixel_count(frame.size)?;
            if frame.rgb.len() != expected_pixels {
                return Err(EvaluationError::SizeMismatch {
                    view: Some(*id),
                    expected: frame.size,
                    actual: [0, 0],
                });
            }
            let pixels = frame
                .rgb
                .iter()
                .flat_map(|pixel| {
                    pixel.map(|channel| (channel.clamp(0.0, 1.0) * 255.0).round() as u8)
                })
                .collect::<Vec<_>>();
            let image = image::RgbImage::from_raw(frame.size[0], frame.size[1], pixels)
                .ok_or(EvaluationError::SizeOverflow)?;
            image
                .save(frames.join(format!("view-{id}.png")))
                .map_err(|error| EvaluationError::ArchiveIo(io::Error::other(error)))?;
        }
        let archive = self.archive(config, command, exit_code, negative_controls);
        archive.write_json(&directory.join("archive.json"))?;
        Ok(archive)
    }
}

pub fn evaluate<R: HeldOutRenderer>(
    config: &EvaluationConfig,
    views: &[View],
    renderer: &mut R,
    cancellation: &Cancellation,
) -> Result<EvaluationRun, EvaluationError> {
    config.validate()?;
    if views.is_empty() {
        return Err(EvaluationError::EmptyHeldOut);
    }
    let before = renderer.checked_snapshot()?;
    // Defer propagation until the closing read, even on cancellation, decode
    // failure or a renderer error. A changed model invalidates every outcome.
    let result = evaluate_views(config, views, renderer, cancellation, &before);
    let after = renderer.checked_snapshot()?;
    if before != after {
        return Err(EvaluationError::SnapshotChanged);
    }
    check_cancel(cancellation)?;
    let (summary, frames) = result?;
    Ok(EvaluationRun {
        summary,
        snapshot_before: before,
        snapshot_after: after,
        frames,
    })
}

type EvaluatedViews = (EvaluationSummary, Vec<(u64, RenderedFrame)>);

fn evaluate_views<R: HeldOutRenderer>(
    config: &EvaluationConfig,
    views: &[View],
    renderer: &mut R,
    cancellation: &Cancellation,
    before: &ModelSnapshot,
) -> Result<EvaluatedViews, EvaluationError> {
    check_cancel(cancellation)?;
    if before.revision != config.model_revision {
        return Err(EvaluationError::InvalidConfig(format!(
            "config revision {} does not match snapshot {}",
            config.model_revision, before.revision
        )));
    }
    let mut view_metrics = Vec::with_capacity(views.len());
    let mut frames = Vec::with_capacity(views.len());
    let mut psnr = Vec::with_capacity(views.len());
    let mut ssim = Vec::with_capacity(views.len());

    for view in views {
        check_cancel(cancellation)?;
        let id = view.id().0;
        let camera_size = view.camera().intrinsics.size().to_array();
        let reference = view
            .decode()
            .map_err(|error| EvaluationError::Decode {
                view: id,
                message: error.to_string(),
            })?
            .to_rgb8();
        let actual = [reference.width(), reference.height()];
        if actual != camera_size {
            return Err(EvaluationError::SizeMismatch {
                view: Some(id),
                expected: camera_size,
                actual,
            });
        }
        let target = reference
            .pixels()
            .map(|pixel| {
                [
                    f32::from(pixel[0]) / 255.0,
                    f32::from(pixel[1]) / 255.0,
                    f32::from(pixel[2]) / 255.0,
                ]
            })
            .collect::<Vec<_>>();
        check_cancel(cancellation)?;
        let rendered = renderer.render(view);
        check_cancel(cancellation)?;
        let rendered = rendered.map_err(|error| EvaluationError::Render {
            view: id,
            message: error.to_string(),
        })?;
        if rendered.size != camera_size {
            return Err(EvaluationError::SizeMismatch {
                view: Some(id),
                expected: camera_size,
                actual: rendered.size,
            });
        }
        if rendered.rgb.len() != target.len() {
            return Err(EvaluationError::SizeMismatch {
                view: Some(id),
                expected: camera_size,
                actual: rendered.size,
            });
        }
        check_finite(id, "reference", &target)?;
        check_finite(id, "rendered", &rendered.rgb)?;
        let view_psnr = psnr_value(&rendered.rgb, &target)?;
        let view_ssim = ssim_value(&rendered.rgb, &target)?;
        check_cancel(cancellation)?;
        psnr.push(view_psnr);
        ssim.push(view_ssim);
        view_metrics.push(ViewMetrics {
            id,
            step: before.training_step,
            size: camera_size,
            psnr: config
                .metrics
                .contains(&Metric::Psnr)
                .then_some(MetricResult::Available { value: view_psnr }),
            ssim: config
                .metrics
                .contains(&Metric::Ssim)
                .then_some(MetricResult::Available { value: view_ssim }),
        });
        frames.push((id, rendered));
    }

    let mut summary_metrics = BTreeMap::new();
    for metric in &config.metrics {
        let result = match metric {
            Metric::Psnr => MetricResult::Available {
                value: MetricValue::from_f64(mean_metric(&psnr))?,
            },
            Metric::Ssim => MetricResult::Available {
                value: MetricValue::from_f64(mean_metric(&ssim))?,
            },
            Metric::Lpips => unreachable!("license-gated metrics are validated above"),
        };
        summary_metrics.insert(metric.as_str().into(), result);
    }
    Ok((
        EvaluationSummary {
            step: before.training_step,
            view_count: views.len(),
            metrics: summary_metrics,
            per_view: view_metrics,
            licenses: config.licenses.statuses(),
        },
        frames,
    ))
}

fn check_cancel(cancellation: &Cancellation) -> Result<(), EvaluationError> {
    cancellation.check().map_err(|_| EvaluationError::Cancelled)
}

fn pixel_count(size: [u32; 2]) -> Result<usize, EvaluationError> {
    if size.contains(&0) {
        return Err(EvaluationError::SizeOverflow);
    }
    usize::try_from(u64::from(size[0]) * u64::from(size[1]))
        .map_err(|_| EvaluationError::SizeOverflow)
}

fn check_finite<T: Copy + Into<f64>>(
    view: u64,
    side: &'static str,
    pixels: &[[T; 3]],
) -> Result<(), EvaluationError> {
    if pixels
        .iter()
        .flat_map(|pixel| pixel.iter())
        .any(|value| !(*value).into().is_finite())
    {
        return Err(EvaluationError::NonFinitePixels { view, side });
    }
    Ok(())
}

fn psnr_value(
    prediction: &[[f32; 3]],
    target: &[[f32; 3]],
) -> Result<MetricValue, EvaluationError> {
    let mut squared = 0.0_f64;
    for (prediction, target) in prediction.iter().zip(target) {
        for channel in 0..3 {
            let difference = f64::from(prediction[channel]) - f64::from(target[channel]);
            squared += difference * difference;
        }
    }
    let denominator = prediction
        .len()
        .checked_mul(3)
        .ok_or(EvaluationError::SizeOverflow)? as f64;
    let mse = squared / denominator.max(1.0);
    MetricValue::from_f64(if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (1.0 / mse).log10()
    })
}

fn ssim_value(
    prediction: &[[f32; 3]],
    target: &[[f32; 3]],
) -> Result<MetricValue, EvaluationError> {
    let count = prediction
        .len()
        .checked_mul(3)
        .ok_or(EvaluationError::SizeOverflow)? as f64;
    let (mut mean_p, mut mean_t) = (0.0_f64, 0.0_f64);
    for (prediction, target) in prediction.iter().zip(target) {
        for channel in 0..3 {
            mean_p += f64::from(prediction[channel]);
            mean_t += f64::from(target[channel]);
        }
    }
    mean_p /= count.max(1.0);
    mean_t /= count.max(1.0);
    let (mut variance_p, mut variance_t, mut covariance) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (prediction, target) in prediction.iter().zip(target) {
        for channel in 0..3 {
            let p = f64::from(prediction[channel]) - mean_p;
            let t = f64::from(target[channel]) - mean_t;
            variance_p += p * p;
            variance_t += t * t;
            covariance += p * t;
        }
    }
    variance_p /= count.max(1.0);
    variance_t /= count.max(1.0);
    covariance /= count.max(1.0);
    let denominator = (mean_p * mean_p + mean_t * mean_t + C1) * (variance_p + variance_t + C2);
    let value = ((2.0 * mean_p * mean_t + C1) * (2.0 * covariance + C2)) / denominator;
    MetricValue::from_f64(value)
}

fn mean_metric(values: &[MetricValue]) -> f64 {
    if values
        .iter()
        .any(|value| matches!(value, MetricValue::PositiveInfinity))
    {
        f64::INFINITY
    } else {
        values.iter().map(|value| value.as_f64()).sum::<f64>() / values.len() as f64
    }
}

fn atomic_write(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    io::Write::write_all(&mut tmp, bytes)?;
    tmp.as_file().sync_all()?;
    tmp.persist(path).map(|_| ()).map_err(|error| error.error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgb};
    use pensieve_reconstruction::{
        Calibration, Camera as ModelCamera, CameraId, Frame, Image, Manifest, Raster,
        Reconstruction, Scale, ScalePolicy, Source, VERSION, WorldFrame, WorldToCamera,
    };
    use pensieve_scene::camera::ClipPlanes;
    use tempfile::TempDir;

    struct FakeRenderer {
        snapshot: ModelSnapshot,
        frames: BTreeMap<u64, RenderedFrame>,
        fail: bool,
    }

    impl HeldOutRenderer for FakeRenderer {
        type Error = &'static str;
        fn snapshot(&self) -> ModelSnapshot {
            self.snapshot.clone()
        }
        fn render(&mut self, view: &View) -> Result<RenderedFrame, Self::Error> {
            if self.fail {
                return Err("forced failure");
            }
            self.frames
                .get(&view.id().0)
                .cloned()
                .ok_or("missing frame")
        }
    }

    fn views() -> (TempDir, Vec<View>) {
        let root = tempfile::tempdir().unwrap();
        let mut manifest = Manifest {
            version: VERSION,
            source: Source::External("pensieve-synthetic".into()),
            source_version: "offline-eval-test".into(),
            world_frame: WorldFrame::RightHandedXRightYDownZForward,
            scale: Scale::Unknown,
            cameras: vec![ModelCamera {
                id: CameraId(1),
                calibration: Calibration {
                    width: 2,
                    height: 1,
                    model: "PINHOLE".into(),
                    parameters: vec![2., 2., 1., 0.5],
                },
            }],
            images: vec![],
            frames: vec![],
            points: vec![],
        };
        for id in [7_u64, 8] {
            let path = format!("{id}.png");
            ImageBuffer::<Rgb<u8>, _>::from_raw(2, 1, vec![id as u8, 20, 30, 40, 50, 60])
                .unwrap()
                .save(root.path().join(&path))
                .unwrap();
            let raster = Raster {
                path,
                width: 2,
                height: 1,
            };
            manifest.images.push(Image {
                id: pensieve_reconstruction::ImageId(id),
                original: raster,
                mask: None,
                keypoints: vec![],
            });
            manifest.frames.push(Frame {
                image_id: pensieve_reconstruction::ImageId(id),
                camera_id: CameraId(1),
                world_to_camera: WorldToCamera {
                    rotation_wxyz: [1., 0., 0., 0.],
                    translation: [0., 0., 0.],
                },
            });
        }
        let model = Reconstruction::new(manifest, root.path(), ScalePolicy::AllowUnknown).unwrap();
        let all = pensieve_io::dataset::synthetic_views(
            &model,
            root.path(),
            ClipPlanes::new(0.1, 100.).unwrap(),
        )
        .unwrap();
        (root, all)
    }

    fn snapshot() -> ModelSnapshot {
        ModelSnapshot::for_revision(ModelRevision(3), "abc")
    }
    fn frame(size: [u32; 2], value: f32) -> RenderedFrame {
        RenderedFrame {
            size,
            rgb: vec![[value; 3]; (size[0] * size[1]) as usize],
        }
    }

    #[test]
    fn fixed_images_match_independent_psnr_and_ssim_reference() {
        let (_root, views) = views();
        let mut frames = BTreeMap::new();
        for view in &views {
            frames.insert(view.id().0, frame([2, 1], 0.5));
        }
        let mut renderer = FakeRenderer {
            snapshot: snapshot(),
            frames,
            fail: false,
        };
        let config = EvaluationConfig::new(ModelRevision(3), [Metric::Psnr, Metric::Ssim]);
        let run = evaluate(&config, &views, &mut renderer, &Cancellation::default()).unwrap();
        let expected_psnr = views
            .iter()
            .map(|view| {
                let target = view.decode().unwrap().to_rgb8();
                let squared = target
                    .pixels()
                    .flat_map(|pixel| pixel.0)
                    .map(|channel| (0.5 - f64::from(channel) / 255.0).powi(2))
                    .sum::<f64>();
                10.0 * (1.0 / (squared / 6.0)).log10()
            })
            .sum::<f64>()
            / views.len() as f64;
        let actual = run.summary.metrics["PSNR"].as_available().as_f64();
        assert!((actual - expected_psnr).abs() < 1e-6);
        let expected_ssim = views
            .iter()
            .map(|view| {
                let target = view.decode().unwrap().to_rgb8();
                let mut mean = 0.0;
                for pixel in target.pixels() {
                    for channel in pixel.0 {
                        mean += f64::from(f32::from(channel) / 255.0);
                    }
                }
                mean /= 6.0;
                let mut var = 0.0;
                for pixel in target.pixels() {
                    for c in pixel.0 {
                        var += (f64::from(f32::from(c) / 255.0) - mean).powi(2);
                    }
                }
                var /= 6.0;
                ((2.0 * 0.5 * mean + C1) * (2.0 * 0.0 + C2))
                    / ((0.25 + mean * mean + C1) * (var + 0.0 + C2))
            })
            .sum::<f64>()
            / views.len() as f64;
        let actual_ssim = run.summary.metrics["SSIM"].as_available().as_f64();
        eprintln!(
            "PSNR={actual} reference={expected_psnr} SSIM={actual_ssim} reference={expected_ssim} tolerance=1e-6"
        );
        assert!((actual_ssim - expected_ssim).abs() < 1e-6);
    }

    #[test]
    fn rejects_empty_size_nonfinite_unlicensed_cancel_and_failure() {
        let (_root, views) = views();
        let config = EvaluationConfig::new(ModelRevision(3), [Metric::Psnr]);
        let mut renderer = FakeRenderer {
            snapshot: snapshot(),
            frames: BTreeMap::new(),
            fail: false,
        };
        assert!(matches!(
            evaluate(&config, &[], &mut renderer, &Cancellation::default()),
            Err(EvaluationError::EmptyHeldOut)
        ));
        let mut bad = EvaluationConfig::new(ModelRevision(3), [Metric::Lpips]);
        assert!(matches!(
            evaluate(&bad, &views, &mut renderer, &Cancellation::default()),
            Err(EvaluationError::UnlicensedMetric { .. })
        ));
        bad.licenses.lpips = LicenseStatus::available("caller claim", "unverified");
        assert!(matches!(
            evaluate(&bad, &views, &mut renderer, &Cancellation::default()),
            Err(EvaluationError::UnlicensedMetric { .. })
        ));
        let cancel = Cancellation::default();
        cancel.cancel();
        assert!(matches!(
            evaluate(&config, &views, &mut renderer, &cancel),
            Err(EvaluationError::Cancelled)
        ));
        renderer.fail = true;
        assert!(matches!(
            evaluate(&config, &views, &mut renderer, &Cancellation::default()),
            Err(EvaluationError::Render { .. })
        ));
        renderer.fail = false;
        renderer.frames.insert(
            7,
            RenderedFrame {
                size: [1, 1],
                rgb: vec![[0.; 3]],
            },
        );
        assert!(matches!(
            evaluate(&config, &views, &mut renderer, &Cancellation::default()),
            Err(EvaluationError::SizeMismatch { .. })
        ));
        renderer.frames.insert(
            7,
            RenderedFrame {
                size: [2, 1],
                rgb: vec![[f32::NAN; 3]; 2],
            },
        );
        assert!(matches!(
            evaluate(&config, &views, &mut renderer, &Cancellation::default()),
            Err(EvaluationError::NonFinitePixels { .. })
        ));
    }

    #[test]
    fn unavailable_summary_keeps_exact_step_and_explicit_reason() {
        let (_root, views) = views();
        let summary = EvaluationSummary::unavailable(37, &views, "validation render failed");
        assert_eq!(summary.step, 37);
        assert_eq!(summary.view_count, views.len());
        assert!(matches!(
            summary.metrics.get("PSNR"),
            Some(MetricResult::Unavailable { reason }) if reason == "validation render failed"
        ));
        assert!(summary.per_view.iter().all(|view| {
            view.step == 37
                && matches!(
                    &view.psnr,
                    Some(MetricResult::Unavailable { reason }) if reason == "validation render failed"
                )
        }));
    }

    #[test]
    fn archive_serialization_rejects_nonfinite_negative_control() {
        let (_root, views) = views();
        let mut frames = BTreeMap::new();
        for view in &views {
            frames.insert(view.id().0, frame([2, 1], 0.5));
        }
        let mut renderer = FakeRenderer {
            snapshot: snapshot(),
            frames,
            fail: false,
        };
        let config = EvaluationConfig::new(ModelRevision(3), [Metric::Psnr]);
        let mut run = evaluate(&config, &views, &mut renderer, &Cancellation::default()).unwrap();
        run.summary.metrics.insert(
            "negative-control".into(),
            MetricResult::Available {
                value: MetricValue::Finite(f64::NAN),
            },
        );
        let archive = run.archive(config, vec!["test".into()], 1, BTreeMap::new());
        let error = archive.write_json(&tempfile::tempdir().unwrap().path().join("archive.json"));
        assert!(matches!(error, Err(EvaluationError::NonFiniteMetric)));
    }

    #[test]
    fn archive_round_trips_config_summary_external_fields_and_license_state() {
        let (_root, views) = views();
        let mut frames = BTreeMap::new();
        for view in &views {
            frames.insert(view.id().0, frame([2, 1], 0.5));
        }
        let mut renderer = FakeRenderer {
            snapshot: snapshot(),
            frames,
            fail: false,
        };
        let mut config = EvaluationConfig::new(ModelRevision(3), [Metric::Psnr, Metric::Ssim]);
        config.external.insert(
            "source_digest".into(),
            Value::String("fixture-redacted".into()),
        );
        let run = evaluate(&config, &views, &mut renderer, &Cancellation::default()).unwrap();
        let archive = run.archive(
            config,
            vec!["pensieve-eval".into(), "--offline".into()],
            0,
            BTreeMap::from([("lpips-request".into(), "rejected-unlicensed".into())]),
        );
        let bytes = serde_json::to_vec(&archive).unwrap();
        let decoded: EvaluationArchive = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(decoded, archive);
        assert_eq!(decoded.config.external["source_digest"], "fixture-redacted");
        assert!(!decoded.summary.licenses["LPIPS"].available);
        assert!(decoded.snapshot_unchanged);
    }

    #[test]
    fn final_render_cancellation_and_snapshot_change_priority() {
        use std::cell::Cell;
        struct Probe {
            reads: Cell<usize>,
            rendered: usize,
            cancel: Cancellation,
            cancel_at: &'static str,
            mutate: bool,
            fail: bool,
        }

        impl HeldOutRenderer for Probe {
            type Error = &'static str;

            fn snapshot(&self) -> ModelSnapshot {
                self.reads.set(self.reads.get() + 1);
                if self.reads.get() == 2 && self.cancel_at == "closing read" {
                    self.cancel.cancel();
                }
                let mut current = snapshot();
                if self.rendered == 2 && self.mutate {
                    current.training_step += 1;
                }
                current
            }

            fn render(&mut self, _: &View) -> Result<RenderedFrame, Self::Error> {
                self.rendered += 1;
                if self.rendered == 2 {
                    if self.cancel_at == "final render" {
                        self.cancel.cancel();
                    }
                    if self.fail {
                        return Err("render failed");
                    }
                }
                Ok(frame([2, 1], 0.5))
            }
        }

        let (_root, views) = views();
        let config = EvaluationConfig::new(ModelRevision(3), [Metric::Psnr]);
        for (cancel_at, fail) in [
            ("never", false),
            ("never", true),
            ("final render", false),
            ("closing read", false),
        ] {
            for mutate in [false, true] {
                let cancel = Cancellation::default();
                let mut probe = Probe {
                    reads: Cell::new(0),
                    rendered: 0,
                    cancel: cancel.clone(),
                    cancel_at,
                    mutate,
                    fail,
                };
                let result = evaluate(&config, &views, &mut probe, &cancel);
                assert_eq!((probe.rendered, probe.reads.get()), (2, 2));
                eprintln!(
                    "cancel_at={cancel_at} fail={fail} mutate={mutate} result={:?}",
                    result.as_ref().err()
                );
                if mutate {
                    assert!(matches!(result, Err(EvaluationError::SnapshotChanged)));
                } else if fail {
                    assert!(matches!(
                        result,
                        Err(EvaluationError::Render { view: 8, .. })
                    ));
                } else if cancel_at != "never" {
                    assert!(matches!(result, Err(EvaluationError::Cancelled)));
                } else {
                    result.unwrap();
                }
            }
        }
    }

    trait MetricResultExt {
        fn as_available(&self) -> MetricValue;
    }
    impl MetricResultExt for MetricResult {
        fn as_available(&self) -> MetricValue {
            match self {
                MetricResult::Available { value } => *value,
                MetricResult::Unavailable { .. } => panic!("unavailable"),
            }
        }
    }
}
