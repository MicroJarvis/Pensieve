//! A read-only export of one published asset revision. No GPU commands, editor
//! mutations or filesystem calls on the dispatching thread.
use pensieve_core::Cancellation;
use pensieve_engine::PackedGaussians;
use pensieve_gpu::{Allocation, AllocationKind, AssetPin, Gpu, Holder, HostPoints};
use pensieve_io::{
    ply_export::{self, PlyExportOptions},
    sog::{self, SogVersion, SogWriteOptions},
};
use pensieve_scene::{AssetPoints, EvaluatedScene, InstanceState, Mat4, PointVersion, modifiers};
use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::UNIX_EPOCH,
};

#[derive(Clone, Copy, Debug)]
pub enum Format {
    Ply(PlyExportOptions),
    Sog(SogVersion),
}

/// The packed buffers are copy-on-write. A live Studio source also pins the
/// ledger entry, so retirement cannot free its charge during a background read.
pub struct Source {
    version: PointVersion,
    model: PackedGaussians,
    pins: Vec<AssetPin>,
}

impl Source {
    pub fn capture(points: &AssetPoints, version: PointVersion) -> Result<Self, Failure> {
        if points.version() != version {
            return Err(Failure::Source);
        }
        Ok(Self {
            version,
            model: points.parameters().clone(),
            pins: Vec::new(),
        })
    }

    pub fn published(host: &HostPoints, version: PointVersion) -> Result<Self, Failure> {
        let mut source = Self::capture(host.points(), version)?;
        source
            .pins
            .push(host.pin(Holder::Snapshot).map_err(|_| Failure::Source)?);
        Ok(source)
    }

    /// Freeze the current evaluated modifier result for export. The source
    /// asset remains pinned and immutable while the visible evaluated rows
    /// become the payload consumed by the codec worker.
    pub fn evaluated(
        host: &HostPoints,
        version: PointVersion,
        scene: &EvaluatedScene,
    ) -> Result<Self, Failure> {
        Self::evaluated_with_options(host, version, scene, false, true)
    }

    pub fn evaluated_with_options(
        host: &HostPoints,
        version: PointVersion,
        scene: &EvaluatedScene,
        preserve_mask: bool,
        strip_logically_deleted: bool,
    ) -> Result<Self, Failure> {
        if preserve_mask && strip_logically_deleted {
            return Err(Failure::ConflictingOptions);
        }
        if scene.source_version() != version || !scene.matches_source(host.points()) {
            return Err(Failure::Source);
        }
        let rows = (0..scene.ids().len())
            .filter(|&row| preserve_mask || scene.is_visible(row))
            .filter(|&row| !strip_logically_deleted || !scene.is_logically_deleted(row))
            .collect::<Vec<_>>();
        if rows.is_empty() {
            return Err(Failure::Empty);
        }
        let mut source = Self::published(host, version)?;
        source.model = scene
            .parameters()
            .gather(&rows)
            .map_err(|_| Failure::Source)?;
        Ok(source)
    }

    /// Freeze one instance's source and complete world transform. The source
    /// model remains copy-on-write and the residency pin is carried into the
    /// asynchronous export worker.
    pub fn instance(self, world: Mat4, tint: [u8; 3], opacity: u8) -> InstanceSource {
        InstanceSource {
            source: self,
            world,
            tint,
            opacity,
        }
    }

    /// Compose frozen instances without touching their source assets. Every
    /// instance gets its own world transform before rows are appended, and SH
    /// degree promotion is done once for the output model.
    pub fn compose(instances: Vec<InstanceSource>) -> Result<Self, Failure> {
        if instances.is_empty() {
            return Err(Failure::Empty);
        }
        let version = instances[0].source.version;
        let sh_count = instances
            .iter()
            .map(|item| item.source.model.sh_count())
            .max()
            .ok_or(Failure::Empty)?;
        let mut output: Option<PackedGaussians> = None;
        let mut pins = Vec::new();
        for instance in instances {
            if instance.source.model.is_empty() {
                continue;
            }
            let mut model = instance.source.model.clone();
            modifiers::transform_matrix_preview(instance.world, &mut model)
                .map_err(|error| Failure::Encode(error.to_string()))?;
            let state = InstanceState {
                tint: instance.tint,
                opacity: instance.opacity,
                ..Default::default()
            };
            if state.tint != [255; 3] || state.opacity != 255 {
                state
                    .bake_instance(&mut model)
                    .map_err(|error| Failure::Encode(error.to_string()))?;
            }
            if model.sh_count() != sh_count {
                model = promote(model, sh_count)?;
            }
            if let Some(target) = &mut output {
                target
                    .append(&model)
                    .map_err(|error| Failure::Encode(format!("append failed: {error:?}")))?;
            } else {
                output = Some(model);
            }
            pins.extend(instance.source.pins);
        }
        let model = output.ok_or(Failure::Empty)?;
        Ok(Self {
            version,
            model,
            pins,
        })
    }
}

pub struct InstanceSource {
    source: Source,
    world: Mat4,
    tint: [u8; 3],
    opacity: u8,
}

fn promote(model: PackedGaussians, sh_count: usize) -> Result<PackedGaussians, Failure> {
    if model.sh_count() == sh_count {
        return Ok(model);
    }
    let mut sh = vec![0.; model.len() * sh_count * 3];
    for (source, target) in model
        .sh()
        .chunks_exact(model.sh_count() * 3)
        .zip(sh.chunks_exact_mut(sh_count * 3))
    {
        target[..source.len()].copy_from_slice(source);
    }
    let (transforms, _, opacity) = model.into_parts();
    PackedGaussians::from_parts(opacity.len(), sh_count, transforms, sh, opacity)
        .map_err(|error| Failure::Encode(format!("SH promotion failed: {error:?}")))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Encoding,
    Writing,
    Publishing,
    Cancelling,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Failure {
    Cancelled,
    Source,
    Empty,
    Extension,
    Exists,
    TargetChanged,
    TargetSymlink,
    TargetAppeared,
    AtomicUnsupported,
    V2Sh4,
    Encode(String),
    Io(String),
    Worker,
    ConflictingOptions,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DestinationIdentity {
    Missing,
    File {
        device: u64,
        inode: u64,
        modified_ns: u128,
        size: u64,
    },
}

impl DestinationIdentity {
    pub fn capture(path: &Path) -> Result<Self, Failure> {
        let metadata = match fs::symlink_metadata(path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Self::Missing),
            Err(error) => return Err(Failure::Io(error.to_string())),
        };
        if metadata.file_type().is_symlink() {
            return Err(Failure::TargetSymlink);
        }
        if !metadata.is_file() {
            return Err(Failure::TargetChanged);
        }
        Ok(Self::File {
            device: device_id(&metadata),
            inode: inode_id(&metadata),
            modified_ns: modified_ns(&metadata),
            size: metadata.len(),
        })
    }

    fn matches(&self, path: &Path) -> Result<(), Failure> {
        let current = Self::capture(path)?;
        match (self, current) {
            (Self::Missing, Self::Missing) => Ok(()),
            (Self::Missing, Self::File { .. }) => Err(Failure::TargetAppeared),
            (
                Self::File {
                    device,
                    inode,
                    modified_ns,
                    size,
                },
                Self::File {
                    device: current_device,
                    inode: current_inode,
                    modified_ns: current_modified,
                    size: current_size,
                },
            ) if (*device, *inode, *modified_ns, *size)
                == (
                    current_device,
                    current_inode,
                    current_modified,
                    current_size,
                ) =>
            {
                Ok(())
            }
            (Self::File { .. }, Self::Missing) => Err(Failure::TargetChanged),
            (Self::File { .. }, Self::File { .. }) => Err(Failure::TargetChanged),
        }
    }

    pub fn summary(&self) -> String {
        match self {
            Self::Missing => "missing".into(),
            Self::File {
                device,
                inode,
                modified_ns,
                size,
            } => format!("dev={device} ino={inode} mtime_ns={modified_ns} size={size}"),
        }
    }
}

fn modified_ns(metadata: &fs::Metadata) -> u128 {
    metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |duration| duration.as_nanos())
}

#[cfg(unix)]
fn device_id(metadata: &fs::Metadata) -> u64 {
    use std::os::unix::fs::MetadataExt;
    metadata.dev()
}

#[cfg(unix)]
fn inode_id(metadata: &fs::Metadata) -> u64 {
    use std::os::unix::fs::MetadataExt;
    metadata.ino()
}

#[cfg(windows)]
fn device_id(metadata: &fs::Metadata) -> u64 {
    use std::os::windows::fs::MetadataExt;
    metadata.volume_serial_number().unwrap_or_default() as u64
}

#[cfg(windows)]
fn inode_id(metadata: &fs::Metadata) -> u64 {
    use std::os::windows::fs::MetadataExt;
    metadata.file_index().unwrap_or_default()
}

#[cfg(not(any(unix, windows)))]
fn device_id(_: &fs::Metadata) -> u64 {
    0
}

#[cfg(not(any(unix, windows)))]
fn inode_id(_: &fs::Metadata) -> u64 {
    0
}

impl From<io::Error> for Failure {
    fn from(error: io::Error) -> Self {
        if error.kind() == io::ErrorKind::AlreadyExists {
            Self::Exists
        } else {
            Self::Io(error.to_string())
        }
    }
}

#[derive(Clone, Debug)]
pub struct Progress {
    pub stage: Stage,
    pub percent: u8,
    pub result: Option<Result<(), Failure>>,
}

struct Shared {
    cancel: Cancellation,
    progress: Mutex<Progress>,
    _staging: Option<Allocation>,
}

#[derive(Clone, Debug)]
enum Publication {
    NoReplace,
    Replace(DestinationIdentity),
}

/// Lock only for small state transitions, never across encoding, IO or drop
/// of the pinned source. Claiming Publishing closes the cancellation window.
impl Shared {
    fn update(&self, stage: Stage, percent: u8) {
        let mut p = self.progress.lock().unwrap();
        if p.stage != Stage::Cancelling {
            p.stage = stage;
            p.percent = percent;
        }
    }

    fn check(&self) -> Result<(), Failure> {
        self.cancel.check().map_err(|_| Failure::Cancelled)
    }

    fn run(
        &self,
        source: &Source,
        format: Format,
        path: &Path,
        publication: &Publication,
    ) -> Result<(), Failure> {
        self.check()?;
        let model = &source.model;
        let extension = match format {
            Format::Ply(_) => "ply",
            Format::Sog(version) => {
                if version == SogVersion::V2 && model.sh_count() == 25 {
                    return Err(Failure::V2Sh4);
                }
                version
                    .validate_shape(model.len(), model.sh_count())
                    .map_err(|e| Failure::Encode(e.to_string()))?;
                "sog"
            }
        };
        if !path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(extension))
        {
            return Err(Failure::Extension);
        }
        match publication {
            Publication::NoReplace => match fs::symlink_metadata(path) {
                Ok(_) => return Err(Failure::Exists),
                Err(e) if e.kind() == io::ErrorKind::NotFound => (),
                Err(e) => return Err(e.into()),
            },
            Publication::Replace(identity) => identity.matches(path)?,
        }
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let mut temp = tempfile::Builder::new()
            .prefix(".pensieve-")
            .suffix(".tmp")
            .tempfile_in(parent)?;
        let encoded = self.encode(source, format, temp.as_file_mut());
        // An external rename can detach the open handle from its original
        // pathname. Never publish or unlink the replacement in that case.
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let owned = temp.as_file().metadata()?;
            if !fs::symlink_metadata(temp.path())
                .is_ok_and(|entry| entry.dev() == owned.dev() && entry.ino() == owned.ino())
            {
                temp.disable_cleanup(true);
                return Err(Failure::Io("staging file changed".into()));
            }
        }
        encoded?;
        self.update(Stage::Publishing, 99);
        self.check()?;
        let temp = temp.into_temp_path();
        match publication {
            Publication::NoReplace => {
                crate::pipeline::publish_export(temp, path).map_err(|e| Failure::from(e.error))
            }
            Publication::Replace(identity) => {
                identity.matches(path)?;
                if !cfg!(any(unix, windows)) {
                    return Err(Failure::AtomicUnsupported);
                }
                let temporary = temp.to_path_buf();
                match fs::rename(&temporary, path) {
                    Ok(()) => {
                        let _ = temp.keep();
                        Ok(())
                    }
                    Err(error) if cfg!(windows) && error.kind() == io::ErrorKind::AlreadyExists => {
                        Err(Failure::AtomicUnsupported)
                    }
                    Err(error) if error.kind() == io::ErrorKind::CrossesDevices => {
                        Err(Failure::AtomicUnsupported)
                    }
                    Err(error) => Err(Failure::Io(error.to_string())),
                }
            }
        }
    }

    fn encode(
        &self,
        source: &Source,
        format: Format,
        mut temp: &mut fs::File,
    ) -> Result<(), Failure> {
        let model = &source.model;
        match format {
            Format::Ply(options) => {
                ply_export::write_binary(
                    &mut temp,
                    source.version,
                    model,
                    options,
                    &self.cancel,
                    |done| {
                        self.update(Stage::Writing, (done * 98 / model.len()) as u8);
                    },
                )
                .map_err(|e| match e {
                    ply_export::PlyExportError::Io(e) => e.into(),
                    _ => Failure::Encode(e.to_string()),
                })?;
            }
            Format::Sog(version) => {
                let bytes = sog::encode_with(
                    model,
                    SogWriteOptions { version },
                    &self.cancel,
                    |percent| {
                        self.update(Stage::Encoding, (u16::from(percent) * 4 / 5) as u8);
                    },
                )
                .map_err(|e| Failure::Encode(e.to_string()))?;
                let mut written = 0;
                for chunk in bytes.chunks(64 * 1024) {
                    self.check()?;
                    temp.write_all(chunk)?;
                    written += chunk.len();
                    self.update(Stage::Writing, 80 + (18 * written / bytes.len()) as u8);
                }
            }
        }
        self.check()?;
        temp.sync_all()?;
        Ok(())
    }
}

pub struct Export(Arc<Shared>);

impl Export {
    pub fn start(source: Source, format: Format, path: PathBuf) -> Result<Self, Failure> {
        Self::start_with_publication(source, format, path, Publication::NoReplace)
    }

    pub fn start_overwrite(
        source: Source,
        format: Format,
        path: PathBuf,
        identity: DestinationIdentity,
    ) -> Result<Self, Failure> {
        Self::start_with_publication(source, format, path, Publication::Replace(identity))
    }

    fn start_with_publication(
        source: Source,
        format: Format,
        path: PathBuf,
        publication: Publication,
    ) -> Result<Self, Failure> {
        let staging = Gpu::global_cpu_ledger()
            .map(|ledger| {
                let bytes = match format {
                    Format::Ply(_) => {
                        ply_export::estimated_bytes(source.model.len(), source.model.sh_count())
                    }
                    Format::Sog(version) => {
                        version.estimated_bytes(source.model.len(), source.model.sh_count())
                    }
                };
                ledger
                    .reserve_kind(AllocationKind::SaveStaging, bytes)
                    .map_err(|error| {
                        Failure::Io(format!("Host SaveStaging budget exceeded: {error}"))
                    })
                    .and_then(|reservation| {
                        reservation.commit_checked().map_err(|error| {
                            Failure::Io(format!("Host SaveStaging allocation failed: {error}"))
                        })
                    })
            })
            .transpose()?;
        let shared = Arc::new(Shared {
            cancel: Cancellation::default(),
            progress: Mutex::new(Progress {
                stage: Stage::Encoding,
                percent: 0,
                result: None,
            }),
            _staging: staging,
        });
        let worker = shared.clone();
        std::thread::Builder::new()
            .name("asset-export".into())
            .spawn(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    worker.run(&source, format, &path, &publication)
                }))
                .unwrap_or(Err(Failure::Worker));
                drop(source);
                let mut p = worker.progress.lock().unwrap();
                if result.is_ok() {
                    p.percent = 100;
                }
                p.result = Some(if worker.cancel.is_cancelled() {
                    Err(Failure::Cancelled)
                } else {
                    result
                });
            })?;
        Ok(Self(shared))
    }

    pub fn progress(&self) -> Progress {
        self.0.progress.lock().unwrap().clone()
    }

    pub fn cancel(&self) -> bool {
        let mut p = self.0.progress.lock().unwrap();
        if p.result.is_some() || matches!(p.stage, Stage::Cancelling | Stage::Publishing) {
            return false;
        }
        p.stage = Stage::Cancelling;
        self.0.cancel.cancel();
        true
    }
}

impl Drop for Export {
    fn drop(&mut self) {
        self.cancel();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pensieve_engine::PackedGaussians;
    use pensieve_scene::{AssetId, AssetPoints};
    use std::{fs, path::Path, time::Duration};

    fn source() -> AssetPoints {
        AssetPoints::fresh(
            AssetId(901),
            PackedGaussians::from_parts(
                1,
                4,
                vec![1., 2., 3., 1., 0., 0., 0., 0., 0., 0.],
                (0..12).map(|value| value as f32 * 0.1).collect(),
                vec![0.],
            )
            .unwrap(),
        )
        .unwrap()
    }

    fn wait(export: &Export) -> Result<(), Failure> {
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(result) = export.progress().result {
                return result;
            }
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }
    }

    #[test]
    fn overwrite_requires_the_confirmed_identity_and_preserves_external_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.sog");
        fs::write(&path, b"old-bytes").unwrap();
        let asset = source();
        let identity = DestinationIdentity::capture(&path).unwrap();
        fs::write(&path, b"external-change").unwrap();
        let export = Export::start_overwrite(
            Source::capture(&asset, asset.version()).unwrap(),
            Format::Sog(SogVersion::V3),
            path.clone(),
            identity,
        )
        .unwrap();
        assert_eq!(wait(&export), Err(Failure::TargetChanged));
        assert_eq!(fs::read(&path).unwrap(), b"external-change");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn overwrite_atomically_replaces_an_unchanged_regular_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.sog");
        fs::write(&path, b"old-bytes").unwrap();
        let asset = source();
        let identity = DestinationIdentity::capture(&path).unwrap();
        let export = Export::start_overwrite(
            Source::capture(&asset, asset.version()).unwrap(),
            Format::Sog(SogVersion::V3),
            path.clone(),
            identity,
        )
        .unwrap();
        wait(&export).unwrap();
        assert_ne!(fs::read(&path).unwrap(), b"old-bytes");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn missing_confirmed_target_rejects_a_file_that_appears_before_publish() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.sog");
        let asset = source();
        let identity = DestinationIdentity::capture(&path).unwrap();
        fs::write(&path, b"foreign").unwrap();
        let export = Export::start_overwrite(
            Source::capture(&asset, asset.version()).unwrap(),
            Format::Sog(SogVersion::V3),
            path.clone(),
            identity,
        )
        .unwrap();
        assert_eq!(wait(&export), Err(Failure::TargetAppeared));
        assert_eq!(fs::read(&path).unwrap(), b"foreign");
    }

    #[cfg(unix)]
    #[test]
    fn a_target_that_becomes_a_symlink_is_rejected_without_following_it() {
        use std::os::unix::fs::symlink;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.sog");
        let outside = dir.path().join("outside.sog");
        fs::write(&path, b"old-bytes").unwrap();
        fs::write(&outside, b"outside").unwrap();
        let asset = source();
        let identity = DestinationIdentity::capture(&path).unwrap();
        fs::remove_file(&path).unwrap();
        symlink(&outside, &path).unwrap();
        let export = Export::start_overwrite(
            Source::capture(&asset, asset.version()).unwrap(),
            Format::Sog(SogVersion::V3),
            path.clone(),
            identity,
        )
        .unwrap();
        assert_eq!(wait(&export), Err(Failure::TargetSymlink));
        assert_eq!(fs::read(&outside).unwrap(), b"outside");
        assert!(
            fs::read_link(path)
                .unwrap()
                .ends_with(Path::new("outside.sog"))
        );
    }

    #[test]
    fn composing_shared_instances_freezes_each_world_transform_without_source_mutation() {
        let asset = source();
        let original = asset.parameters().clone();
        let first = Source::capture(&asset, asset.version()).unwrap().instance(
            Mat4::from_translation([10., 0., 0.].into()),
            [255; 3],
            255,
        );
        let second = Source::capture(&asset, asset.version()).unwrap().instance(
            Mat4::from_scale_rotation_translation(
                [2., 3., 4.].into(),
                pensieve_scene::Quat::from_rotation_z(0.5),
                [-5., 1., 0.].into(),
            ),
            [255; 3],
            255,
        );
        let composed = Source::compose(vec![first, second]).unwrap();
        assert_eq!(composed.model.len(), 2);
        assert_eq!(composed.model.sh_count(), 4);
        assert_eq!(composed.model.transforms()[0..3], [11., 2., 3.]);
        assert_ne!(&composed.model.transforms()[10..13], &[11., 2., 3.]);
        assert_eq!(asset.parameters().transforms(), original.transforms());
        assert_eq!(asset.parameters().sh(), original.sh());
    }
}
