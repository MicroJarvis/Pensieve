//! Single-use handoff. Only private, same-job photo inspections can enter training.
use crate::external::{self, Job};
use pensieve_core::Cancellation;
use pensieve_io::colmap::{self, Masks};
pub use pensieve_reconstruction::external::Frontend;
use pensieve_reconstruction::{Reconstruction, Scale, ScalePolicy, admission::import_reviewed};
use pensieve_viewport::inspection::Overlay;
use sha2::{Digest, Sha256};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Source {
    #[default]
    ReviewedFrontend,
    LoopMapFixture,
    PhotoJob,
    Existing,
    Tool(Frontend),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Purpose {
    LocalFixture,
    Training,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Input(String),
    Process(external::Failure),
    Unreviewed,
    Stale,
    Unconfirmed,
    Denied,
}

/// Identity survives moves but cannot be recreated from a displayed number
/// or even identical input bytes in a second window.
#[derive(Clone)]
pub struct Revision(Arc<Identity>);

struct Identity {
    generation: u64,
    source: Source,
    digest: String,
}

impl Revision {
    pub fn generation(&self) -> u64 {
        self.0.generation
    }
    pub fn source(&self) -> Source {
        self.0.source
    }
    pub fn digest(&self) -> &str {
        &self.0.digest
    }
}

pub struct Inspection {
    root: PathBuf,
    revision: Revision,
    model: Reconstruction,
    views: Vec<Overlay>,
    pixels: Vec<Vec<u8>>,
    original_available: Vec<bool>,
    checked: Instant,
    confirmed: bool,
}

impl Inspection {
    pub fn revision(&self) -> &Revision {
        &self.revision
    }
    pub fn model(&self) -> &Reconstruction {
        &self.model
    }
    pub fn views(&self) -> &[Overlay] {
        &self.views
    }
    pub fn rgb(&self, index: usize) -> &[u8] {
        &self.pixels[index]
    }

    pub fn original_available(&self, index: usize) -> bool {
        self.original_available.get(index).copied().unwrap_or(false)
    }
    pub fn confirmed(&self) -> bool {
        self.confirmed
    }

    pub fn registered_views(&self) -> usize {
        self.views
            .iter()
            .filter(|view| {
                !view.tracks.is_empty()
                    && view
                        .tracks
                        .iter()
                        .all(|track| track.residual().is_some_and(|residual| residual <= 12.))
            })
            .count()
    }

    pub fn registration_rate(&self) -> f32 {
        if self.views.is_empty() {
            0.
        } else {
            self.registered_views() as f32 / self.views.len() as f32
        }
    }
}

pub struct Wizard {
    generation: u64,
    current: Option<Box<Inspection>>,
    lifetime: Duration,
}

// Only tiny, project-generated fixtures are admitted. Use original files
// (including every mask and table), not just paths or normalized metadata.
const V1: &[&str] = &["a.png", "b.png", "c.png", "fixture.json", "mask.png"];
const LOOPMAP: &[&str] = &[
    "images/10.png",
    "images/2.png",
    "images/图 3.png",
    "samples.json",
];
const TABLES: &[&str] = &[
    "images/b.png",
    "images/c.png",
    "images/sub/a.png",
    "images/图 4.png",
    "masks/b.png.png",
    "masks/c.png.png",
    "masks/sub/a.png.png",
    "masks/图 4.png.png",
    "sparse/0/cameras.bin",
    "sparse/0/images.bin",
    "sparse/0/points3D.bin",
];

fn input(e: impl std::fmt::Display) -> Error {
    Error::Input(e.to_string())
}

fn optional_original(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            matches!(
                extension.to_ascii_lowercase().as_str(),
                "png" | "jpg" | "jpeg" | "tif" | "tiff"
            )
        })
}

fn fingerprint(root: &Path, source: Source, copy: Option<&Path>) -> Result<String, Error> {
    let names = match source {
        Source::ReviewedFrontend => V1,
        Source::LoopMapFixture => LOOPMAP,
        Source::Existing => TABLES,
        Source::PhotoJob | Source::Tool(_) => return Err(Error::Denied),
    };
    let mut hash = Sha256::new();
    for name in names {
        let path = root.join(name);
        let metadata = match path.symlink_metadata() {
            Ok(metadata) if metadata.is_file() => Some(metadata),
            Ok(_) => return Err(Error::Input(name.to_string())),
            Err(error)
                if error.kind() == std::io::ErrorKind::NotFound && optional_original(&path) =>
            {
                None
            }
            Err(error) => return Err(input(error)),
        };
        if metadata.is_some() && !path.canonicalize().map_err(input)?.starts_with(root) {
            return Err(Error::Input(name.to_string()));
        }
        let mut data = Vec::new();
        if metadata.is_some() {
            fs::File::open(&path)
                .map_err(input)?
                .take(65537)
                .read_to_end(&mut data)
                .map_err(input)?;
        }
        if metadata.is_none() {
            hash.update(name.as_bytes());
            hash.update(b"<missing-original>");
            continue;
        }
        if data.len() > 65536 {
            return Err(Error::Unreviewed);
        }
        hash.update(name.as_bytes());
        hash.update([0]);
        hash.update((data.len() as u64).to_le_bytes());
        hash.update(&data);
        if let Some(dir) = copy {
            let out = dir.join(name);
            fs::create_dir_all(out.parent().unwrap()).map_err(input)?;
            fs::write(out, data).map_err(input)?;
        }
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn job_digest(root: &Path, model: &Reconstruction) -> Result<String, Error> {
    let mut hash = Sha256::new();
    hash.update(model.to_json().map_err(input)?);
    for image in &model.manifest().images {
        let path = root.join(&image.original.path);
        hash.update(image.original.path.as_bytes());
        match fs::read(path) {
            Ok(data) => hash.update(Sha256::digest(data)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                hash.update(b"<missing-original>")
            }
            Err(error) => return Err(input(error)),
        }
    }
    Ok(format!("{:x}", hash.finalize()))
}

impl Wizard {
    pub fn new(lifetime: Duration) -> Self {
        Self {
            generation: 0,
            current: None,
            lifetime,
        }
    }

    pub fn current(&self) -> Option<&Inspection> {
        self.current.as_deref()
    }

    /// Back, cancellation, source changes and field edits all revoke immediately.
    pub fn reset(&mut self) {
        self.current = None;
    }

    /// A process failure must revoke even if it left a valid partial result.
    /// A successful job still requires exactly the reviewed result and rasters.
    pub fn run_frontend(
        &mut self,
        job: &Job,
        cancel: &Cancellation,
        root: &Path,
    ) -> Result<(), Error> {
        self.reset();
        #[cfg(target_os = "macos")]
        if job.is_research() {
            return Err(Error::Denied);
        }
        let candidate = external::run(Some(job), cancel, |_| {})
            .map_err(Error::Process)?
            .ok_or(Error::Denied)?;
        let result = fs::read(candidate.output()).map_err(input)?;
        self.load(Source::ReviewedFrontend, root, Some(&result))?;
        if cancel.check().is_err() {
            self.reset();
            return Err(Error::Stale);
        }
        Ok(())
    }

    pub fn inspect(&mut self, source: Source, root: &Path) -> Result<(), Error> {
        if let Source::Tool(tool) = source {
            self.reset();
            // No discovery, executable or format grant from the UI.
            tool.authorize(None).map_err(|denial| {
                Error::Process(external::Failure {
                    stage: external::Stage::Admission,
                    problem: external::Problem::Denied(denial),
                })
            })?;
            return Err(Error::Denied);
        }
        self.load(source, root, None)
    }

    fn load(&mut self, source: Source, root: &Path, candidate: Option<&[u8]>) -> Result<(), Error> {
        self.reset();
        let root = root.canonicalize().map_err(input)?;
        // Parse and render the same isolated bytes. Never reopen mutable user
        // files to draw an overlay or pass their paths to the receiver.
        let copy = tempfile::tempdir().map_err(input)?;
        let dir = copy.path();
        let digest = fingerprint(&root, source, Some(dir))?;
        let model = match source {
            Source::PhotoJob | Source::Tool(_) => return Err(Error::Denied),
            Source::ReviewedFrontend => {
                let bytes = fs::read(dir.join("fixture.json")).map_err(input)?;
                if candidate.is_some_and(|data| data != bytes) {
                    return Err(Error::Unreviewed);
                }
                import_reviewed(&bytes, dir, ScalePolicy::RequireMetric).map_err(input)?
            }
            Source::LoopMapFixture => {
                // #125's analytic three-view scene, including all three PNGs.
                // No user NPZ, personal job output or executable is authorized.
                if digest != "78f0f52662ae8fc170b9ef0111e0909953f66a3ee8a5622ebfcb91cfc9c45a1e" {
                    return Err(Error::Unreviewed);
                }
                let samples = fs::read(dir.join("samples.json")).map_err(input)?;
                pensieve_io::loopmap::import(
                    &samples,
                    dir,
                    ScalePolicy::AllowUnknown,
                    pensieve_reconstruction::loopmap::Profile::SyntheticExact,
                )
                .map_err(input)?
                .model()
                .clone()
            }
            Source::Existing => {
                // tools/recheck_handoff.py: #122 masked and its off-axis control.
                if !matches!(
                    digest.as_str(),
                    "5109aab1d51bda8d9e6ee25f479999c222d9fd4265a7fa8bdc15c1280bd20319"
                        | "c519745a41a117f3200ab9351c4583b94df98c24d25928a6e30b3ce90bdc51bb"
                ) {
                    return Err(Error::Unreviewed);
                }
                colmap::read(
                    &dir.join("sparse/0"),
                    dir,
                    Masks::Required,
                    "synthetic-122",
                    Scale::Unknown,
                    ScalePolicy::AllowUnknown,
                )
                .map_err(input)?
            }
        };
        self.install(root, source, digest, model, dir)
    }

    pub(crate) fn inspect_job(&mut self, root: &Path, model: &Reconstruction) -> Result<(), Error> {
        self.reset();
        if model.manifest().source != pensieve_reconstruction::Source::LoopMap
            || model.manifest().source_version != pensieve_reconstruction::loopmap::LOCAL_VERSION
        {
            return Err(Error::Denied);
        }
        let digest = job_digest(root, model)?;
        self.install(
            root.to_owned(),
            Source::PhotoJob,
            digest,
            model.clone(),
            root,
        )
    }

    fn install(
        &mut self,
        root: PathBuf,
        source: Source,
        digest: String,
        model: Reconstruction,
        dir: &Path,
    ) -> Result<(), Error> {
        let manifest = model.manifest();
        let mut views = Vec::new();
        let mut pixels = Vec::new();
        let mut original_available = Vec::new();
        for image in &manifest.images {
            // Reconstruction guarantees both joins and all track indices.
            let frame = manifest
                .frames
                .iter()
                .find(|f| f.image_id == image.id)
                .unwrap();
            let camera = manifest
                .cameras
                .iter()
                .find(|c| c.id == frame.camera_id)
                .unwrap();
            let mut view = Overlay::new(
                image.id.0,
                camera.id.0,
                camera.calibration.intrinsics().map_err(input)?,
                frame.world_to_camera.pose().map_err(input)?,
            );
            for point in &manifest.points {
                for obs in point.observations.iter().filter(|o| o.image_id == image.id) {
                    view.observe(
                        point.id.0,
                        point.xyz,
                        obs.keypoint_index,
                        image.keypoints[obs.keypoint_index as usize],
                    );
                }
            }
            views.push(view);
            match image::open(dir.join(&image.original.path)) {
                Ok(image) => {
                    pixels.push(image.into_rgb8().into_raw());
                    original_available.push(true);
                }
                Err(_) => {
                    let size = camera.calibration.intrinsics().map_err(input)?.size();
                    let pixels_len = usize::try_from(size.x)
                        .ok()
                        .and_then(|width| {
                            usize::try_from(size.y)
                                .ok()
                                .and_then(|height| width.checked_mul(height))
                        })
                        .and_then(|pixels| pixels.checked_mul(3))
                        .ok_or_else(|| input("original image size overflow"))?;
                    pixels.push(vec![0; pixels_len]);
                    original_available.push(false);
                }
            }
        }
        self.generation = self.generation.checked_add(1).ok_or(Error::Stale)?;
        self.current = Some(Box::new(Inspection {
            revision: Revision(Arc::new(Identity {
                generation: self.generation,
                source,
                digest,
            })),
            root,
            model,
            views,
            pixels,
            original_available,
            checked: Instant::now(),
            confirmed: false,
        }));
        Ok(())
    }

    fn validate(&mut self, revision: &Revision) -> Result<&mut Inspection, Error> {
        let current = self.current.as_ref().ok_or(Error::Stale)?;
        // PhotoJob directories are private TempDirs exclusively owned by the
        // running Dataset and are re-verified via job_digest on every confirm
        // and deliver, so user review wait time must not expire them.
        let expired =
            revision.source() != Source::PhotoJob && current.checked.elapsed() >= self.lifetime;
        if !Arc::ptr_eq(&revision.0, &current.revision.0)
            || (if revision.source() == Source::PhotoJob {
                job_digest(&current.root, &current.model)
            } else {
                fingerprint(&current.root, revision.source(), None)
            })
            .as_deref()
                != Ok(revision.digest())
            || expired
        {
            self.reset();
            return Err(Error::Stale);
        }
        Ok(self.current.as_mut().unwrap())
    }

    pub fn confirm(&mut self, revision: &Revision) -> Result<(), Error> {
        self.validate(revision)?.confirmed = true;
        Ok(())
    }

    /// Consume before the callback, including when it unwinds. Fixture reviews
    /// can never authorize training.
    pub fn deliver(
        &mut self,
        revision: &Revision,
        purpose: Option<Purpose>,
        receive: impl FnOnce(&Revision, &Reconstruction),
    ) -> Result<(), Error> {
        if !self.validate(revision)?.confirmed {
            return Err(Error::Unconfirmed);
        }
        let inspected = self.current.take().unwrap();
        let expected = if revision.source() == Source::PhotoJob {
            Purpose::Training
        } else {
            Purpose::LocalFixture
        };
        if purpose != Some(expected) {
            return Err(Error::Denied);
        }
        receive(&inspected.revision, &inspected.model);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
