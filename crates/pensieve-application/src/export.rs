//! A read-only export of one published asset revision. No GPU commands, editor
//! mutations or filesystem calls on the dispatching thread.
use pensieve_core::Cancellation;
use pensieve_engine::PackedGaussians;
use pensieve_gpu::{AssetPin, Holder, HostPoints};
use pensieve_io::{
    ply_export::{self, PlyExportOptions},
    sog::{self, SogVersion, SogWriteOptions},
};
use pensieve_scene::{AssetPoints, PointVersion};
use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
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
    pin: Option<AssetPin>,
}

impl Source {
    pub fn capture(points: &AssetPoints, version: PointVersion) -> Result<Self, Failure> {
        if points.version() != version {
            return Err(Failure::Source);
        }
        Ok(Self {
            version,
            model: points.parameters().clone(),
            pin: None,
        })
    }

    pub fn published(host: &HostPoints, version: PointVersion) -> Result<Self, Failure> {
        let mut source = Self::capture(host.points(), version)?;
        source.pin = Some(host.pin(Holder::Snapshot).map_err(|_| Failure::Source)?);
        Ok(source)
    }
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
    Extension,
    Exists,
    V2Sh4,
    Encode(String),
    Io(String),
    Worker,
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

    fn run(&self, source: &Source, format: Format, path: &Path) -> Result<(), Failure> {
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
        // Fast rejection is advisory. Publication itself is always no-replace.
        match fs::symlink_metadata(path) {
            Ok(_) => return Err(Failure::Exists),
            Err(e) if e.kind() == io::ErrorKind::NotFound => (),
            Err(e) => return Err(e.into()),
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
        crate::pipeline::publish_export(temp.into_temp_path(), path)
            .map_err(|e| Failure::from(e.error))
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
        let shared = Arc::new(Shared {
            cancel: Cancellation::default(),
            progress: Mutex::new(Progress {
                stage: Stage::Encoding,
                percent: 0,
                result: None,
            }),
        });
        let worker = shared.clone();
        std::thread::Builder::new()
            .name("asset-export".into())
            .spawn(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    worker.run(&source, format, &path)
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
