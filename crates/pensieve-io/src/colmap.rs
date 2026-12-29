//! Structural import of the COLMAP 3.11 sparse binary layout. The caller
//! owns an immutable dataset and must establish rights independently. No
//! solver discovery, execution, admission grant, or inferred metric scale.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, ErrorKind, Read};
use std::path::Path;

use pensieve_reconstruction::{
    Calibration, Camera, CameraId, Code, Diagnostic, Frame, Image, ImageId, Manifest, Observation,
    PointId, Raster, Reconstruction, Scale, ScalePolicy, Source, SparsePoint, VERSION, WorldFrame,
    WorldToCamera,
};

use crate::media;

mod write;
pub use write::write_sparse;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Masks {
    /// Explicitly opt out for a dataset with no masks.
    None,
    /// Require masks/<image name>.png for every registered image.
    Required,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Table {
        name: &'static str,
        offset: u64,
        cause: Failure,
    },
    Contract(Diagnostic),
    Raster {
        path: String,
        cause: media::Failure,
    },
}

#[derive(Debug, PartialEq, Eq)]
pub enum Failure {
    Read(ErrorKind),
    NotFile,
    Truncated,
    TrailingBytes,
    ReservedId,
    UnsupportedModel(i32),
    DimensionOverflow,
    InvalidName,
    DuplicateName,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Table {
                name,
                offset,
                cause,
            } => write!(f, "{name}@{offset}: {cause:?}"),
            Self::Contract(diagnostic) => diagnostic.fmt(f),
            Self::Raster { path, cause } => write!(f, "{path}: {cause:?}"),
        }
    }
}

impl std::error::Error for Error {}

struct Table {
    name: &'static str,
    input: BufReader<File>,
    offset: u64,
    length: u64,
}

impl Table {
    fn open(dir: &Path, name: &'static str) -> Result<Self, Error> {
        let error = |cause| Error::Table {
            name,
            offset: 0,
            cause,
        };
        let path = dir.join(name);
        let meta = path
            .symlink_metadata()
            .map_err(|e| error(Failure::Read(e.kind())))?;
        if !meta.is_file() {
            return Err(error(Failure::NotFile));
        }
        let file = File::open(path).map_err(|e| error(Failure::Read(e.kind())))?;
        Ok(Self {
            name,
            input: BufReader::new(file),
            offset: 0,
            length: meta.len(),
        })
    }

    fn error(&self, cause: Failure) -> Error {
        Error::Table {
            name: self.name,
            offset: self.offset,
            cause,
        }
    }

    fn bytes<const N: usize>(&mut self) -> Result<[u8; N], Error> {
        let mut bytes = [0; N];
        self.input.read_exact(&mut bytes).map_err(|e| {
            self.error(match e.kind() {
                ErrorKind::UnexpectedEof => Failure::Truncated,
                kind => Failure::Read(kind),
            })
        })?;
        self.offset += N as u64;
        Ok(bytes)
    }

    fn u64(&mut self) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }

    // Camera, image and point2D indices reserve all ones. Only the point3D
    // field inside an image uses that sentinel to mean "unmatched".
    fn id(&mut self) -> Result<u32, Error> {
        let value = u32::from_le_bytes(self.bytes()?);
        if value == u32::MAX {
            return Err(self.error(Failure::ReservedId));
        }
        Ok(value)
    }

    fn doubles<const N: usize>(&mut self) -> Result<[f64; N], Error> {
        let mut values = [0.; N];
        for value in &mut values {
            *value = f64::from_le_bytes(self.bytes()?);
        }
        Ok(values)
    }

    // Check division before looping. Never reserve memory from a wire count.
    fn count(&mut self, min_bytes: u64) -> Result<u64, Error> {
        let n = self.u64()?;
        if n > self.length.saturating_sub(self.offset) / min_bytes {
            return Err(self.error(Failure::Truncated));
        }
        Ok(n)
    }

    fn image_name(&mut self) -> Result<String, Error> {
        let mut bytes = Vec::new();
        loop {
            let [byte] = self.bytes()?;
            if byte == 0 {
                break;
            }
            if bytes.len() == 4096 {
                return Err(self.error(Failure::InvalidName));
            }
            bytes.push(byte);
        }
        let name = String::from_utf8(bytes).map_err(|_| self.error(Failure::InvalidName))?;
        if !valid_name(&name) {
            return Err(self.error(Failure::InvalidName));
        }
        Ok(name)
    }

    fn finish(self) -> Result<(), Error> {
        if self.offset != self.length {
            return Err(self.error(Failure::TrailingBytes));
        }
        Ok(())
    }
}

fn valid_name(name: &str) -> bool {
    name.len() <= 4096
        && !(name.contains(['\\', ':'])
            || name.chars().any(char::is_control)
            || name
                .split('/')
                .any(|part| matches!(part.trim(), "" | "." | "..")))
}

fn cameras(dir: &Path) -> Result<Vec<Camera>, Error> {
    let mut table = Table::open(dir, "cameras.bin")?;
    let mut cameras = Vec::new();
    for _ in 0..table.count(48)? {
        let id = CameraId(table.id()?.into());
        let (model, n) = match i32::from_le_bytes(table.bytes()?) {
            0 => ("SIMPLE_PINHOLE", 3),
            1 => ("PINHOLE", 4),
            4 => ("OPENCV", 8),
            other => return Err(table.error(Failure::UnsupportedModel(other))),
        };
        let width = table
            .u64()?
            .try_into()
            .map_err(|_| table.error(Failure::DimensionOverflow))?;
        let height = table
            .u64()?
            .try_into()
            .map_err(|_| table.error(Failure::DimensionOverflow))?;
        let mut parameters = Vec::new();
        for _ in 0..n {
            parameters.push(table.doubles::<1>()?[0]);
        }
        cameras.push(Camera {
            id,
            calibration: Calibration {
                width,
                height,
                model: model.into(),
                parameters,
            },
        });
    }
    table.finish()?;
    Ok(cameras)
}

fn images(
    dir: &Path,
    masks: Masks,
    manifest: &mut Manifest,
) -> Result<Vec<Vec<Option<PointId>>>, Error> {
    let mut sizes = BTreeMap::new();
    for (i, camera) in manifest.cameras.iter().enumerate() {
        let size = (camera.calibration.width, camera.calibration.height);
        if sizes.insert(camera.id, size).is_some() {
            return Err(Error::Contract(Diagnostic {
                field: format!("cameras[{i}].id"),
                code: Code::DuplicateId,
            }));
        }
    }
    let mut names = BTreeSet::new();
    let mut links = Vec::new();
    let mut table = Table::open(dir, "images.bin")?;
    for i in 0..table.count(73)? {
        let id = ImageId(table.id()?.into());
        let world_to_camera = WorldToCamera {
            rotation_wxyz: table.doubles()?,
            translation: table.doubles()?,
        };
        let camera_id = CameraId(table.id()?.into());
        let &(width, height) = sizes.get(&camera_id).ok_or_else(|| {
            Error::Contract(Diagnostic {
                field: format!("frames[{i}].camera_id"),
                code: Code::MissingCamera(camera_id),
            })
        })?;
        let name = table.image_name()?;
        let raster = |path| Raster {
            path,
            width,
            height,
        };
        let original = raster(format!("images/{name}"));
        let mask = (masks == Masks::Required).then(|| raster(format!("masks/{name}.png")));
        if !names.insert(name) {
            return Err(table.error(Failure::DuplicateName));
        }
        let mut row = Vec::new();
        let mut keypoints = Vec::new();
        for _ in 0..table.count(24)? {
            keypoints.push(table.doubles()?);
            let point = table.u64()?;
            row.push((point != u64::MAX).then_some(PointId(point)));
        }
        links.push(row);
        manifest.images.push(Image {
            id,
            original,
            mask,
            keypoints,
        });
        manifest.frames.push(Frame {
            image_id: id,
            camera_id,
            world_to_camera,
        });
    }
    table.finish()?;
    Ok(links)
}

fn points(dir: &Path) -> Result<Vec<SparsePoint>, Error> {
    let mut table = Table::open(dir, "points3D.bin")?;
    let mut points = Vec::new();
    for _ in 0..table.count(51)? {
        let id = PointId(table.u64()?);
        if id.0 == u64::MAX {
            return Err(table.error(Failure::ReservedId));
        }
        let xyz = table.doubles()?;
        let rgb = table.bytes()?;
        let [error_px] = table.doubles()?;
        let mut observations = Vec::new();
        for _ in 0..table.count(8)? {
            observations.push(Observation {
                image_id: ImageId(table.id()?.into()),
                keypoint_index: table.id()?,
            });
        }
        points.push(SparsePoint {
            id,
            xyz,
            rgb,
            error_px,
            observations,
        });
    }
    table.finish()?;
    Ok(points)
}

/// Load all three tables from 'model' and resolve names under 'root/images'.
/// 'source_version' is supplied by the caller, as the binary has no version.
/// Keep original raster axes, file order and unnormalized WXYZ coefficients.
pub fn read(
    model: &Path,
    root: &Path,
    masks: Masks,
    source_version: &str,
    scale: Scale,
    policy: ScalePolicy,
) -> Result<Reconstruction, Error> {
    let (manifest, links) = tables(model, masks, source_version, scale)?;
    import_linked(manifest, links, root, policy)
}

/// Read geometry when referenced rasters may be offline. Names resolve under
/// images/ as in read(). No masks are inferred. This is not media admission.
pub fn read_sparse(model: &Path, source_version: &str, scale: Scale) -> Result<Manifest, Error> {
    let (manifest, links) = tables(model, Masks::None, source_version, scale)?;
    manifest
        .validate_linked_graph(links, ScalePolicy::AllowUnknown)
        .map_err(Error::Contract)?;
    Ok(manifest)
}

type LinkedTables = (Manifest, Vec<Vec<Option<PointId>>>);

fn tables(
    model: &Path,
    masks: Masks,
    source_version: &str,
    scale: Scale,
) -> Result<LinkedTables, Error> {
    let mut manifest = Manifest {
        version: VERSION,
        source: Source::Colmap,
        source_version: source_version.to_owned(),
        world_frame: WorldFrame::RightHandedXRightYDownZForward,
        scale,
        cameras: cameras(model)?,
        images: Vec::new(),
        frames: Vec::new(),
        points: Vec::new(),
    };
    let links = images(model, masks, &mut manifest)?;
    manifest.points = points(model)?;
    Ok((manifest, links))
}

/// Common final validation for existing-data adapters with reverse links.
/// Verifies the graph and decodes the original rasters. No solver is run.
pub fn import_linked(
    manifest: Manifest,
    links: Vec<Vec<Option<PointId>>>,
    root: &Path,
    policy: ScalePolicy,
) -> Result<Reconstruction, Error> {
    let result = Reconstruction::new_with_point_links(manifest, links, root, policy)
        .map_err(Error::Contract)?;
    // Contract checks paths and stored dimensions. Decode one raster at a
    // time as well, so a valid header cannot hide a truncated payload.
    check_media(&result, root)?;
    Ok(result)
}

/// Decode one raster at a time, including the optional masks.
pub fn check_media(result: &Reconstruction, root: &Path) -> Result<(), Error> {
    for image in &result.manifest().images {
        for (raster, is_mask) in std::iter::once((&image.original, false))
            .chain(image.mask.iter().map(|mask| (mask, true)))
        {
            let failure = |cause| Error::Raster {
                path: raster.path.clone(),
                cause,
            };
            let (pixels, _) = media::decode(&root.join(&raster.path)).map_err(failure)?;
            if is_mask && pixels.as_luma8().is_none() {
                return Err(failure(media::Failure::MaskFormat));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
