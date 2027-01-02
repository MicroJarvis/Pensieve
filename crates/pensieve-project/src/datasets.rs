//! External media are addressed relative to one explicit root. Geometry and
//! file identity remain readable even if the entire volume is unavailable.
use crate::{Project, ProjectError, Result, records::*};
use pensieve_io::colmap;
use pensieve_reconstruction::{
    ImageId, Manifest, Raster, Reconstruction, Scale, ScalePolicy, Source,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io,
    path::{Component, Path, PathBuf},
};

const INDEX: &str = "dataset.json";
const FILES: [&str; 4] = [INDEX, "cameras.bin", "images.bin", "points3D.bin"];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sampling {
    pub image_scale: f64,
    pub train: Vec<ImageId>,
    pub validation: Vec<ImageId>,
    /// Zero-based training sample index -> source image ID.
    pub sample_to_image: Vec<ImageId>,
}

impl Sampling {
    fn validate(&self, m: &Manifest) -> Result<()> {
        let ids: BTreeSet<_> = m.images.iter().map(|i| i.id).collect();
        let split: BTreeSet<_> = self.train.iter().chain(&self.validation).copied().collect();
        if !self.image_scale.is_finite()
            || self.image_scale <= 0.
            || self.train.is_empty()
            || ids != split
            || ids.len() != self.train.len() + self.validation.len()
            || self.sample_to_image.len() != self.train.len()
            || self.sample_to_image.iter().collect::<BTreeSet<_>>() != self.train.iter().collect()
        {
            return Err(ProjectError::Invalid(
                "invalid split, image scale or sample mapping",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileReference {
    pub relative: String,
    pub sha256: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageReference {
    pub image_id: ImageId,
    pub image: FileReference,
    pub mask: Option<FileReference>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetIndex {
    pub dataset_id: String,
    pub root: PathBuf,
    pub source: Source,
    pub source_version: String,
    pub scale: Scale,
    pub sampling: Sampling,
    pub references: Vec<ImageReference>,
    frame_order: Vec<ImageId>,
    tables: [[u8; 32]; 3],
}

#[derive(Clone, Debug, PartialEq)]
pub struct Dataset {
    index: DatasetIndex,
    manifest: Manifest,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum MediaKind {
    Image,
    Mask,
}

pub type DatasetReconnect = (String, PathBuf, BTreeMap<(ImageId, MediaKind), String>);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaProblem {
    Missing,
    Inaccessible,
    Changed,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MissingMedia {
    pub dataset_id: String,
    pub image_id: ImageId,
    pub kind: MediaKind,
    pub path: PathBuf,
    pub problem: MediaProblem,
}

fn relative(path: &str) -> Result<()> {
    if path.contains(['\\', ':'])
        || path.chars().any(char::is_control)
        || path.split('/').any(|s| matches!(s.trim(), "" | "." | ".."))
    {
        return Err(ProjectError::Invalid("invalid relative media path"));
    }
    Ok(())
}

fn fingerprint(root: &Path, name: &str) -> Result<[u8; 32]> {
    relative(name)?;
    let path = root.join(name).canonicalize()?;
    if !path.starts_with(root) {
        return Err(ProjectError::Invalid("media outside dataset root"));
    }
    hash_file(&path)
}

fn tables(dir: &Path) -> Result<[[u8; 32]; 3]> {
    Ok([
        hash_file(&dir.join(FILES[1]))?,
        hash_file(&dir.join(FILES[2]))?,
        hash_file(&dir.join(FILES[3]))?,
    ])
}

impl DatasetIndex {
    fn validate(&self, id: &str) -> Result<()> {
        if self.dataset_id != id
            || !self.root.is_absolute()
            || self.root.components().any(|c| c == Component::ParentDir)
            || matches!(&self.source, Source::External(name) if name.trim().is_empty())
        {
            return Err(ProjectError::Invalid("invalid dataset identity or root"));
        }
        let mut names = BTreeSet::new();
        for r in &self.references {
            for f in std::iter::once(&r.image).chain(&r.mask) {
                relative(&f.relative)?;
                if !names.insert(&f.relative) {
                    return Err(ProjectError::Invalid("duplicate media path"));
                }
            }
        }
        Ok(())
    }

    fn problems(&self) -> Vec<MissingMedia> {
        let mut problems = vec![];
        for r in &self.references {
            for (kind, file) in [
                (MediaKind::Image, Some(&r.image)),
                (MediaKind::Mask, r.mask.as_ref()),
            ] {
                let Some(file) = file else { continue };
                let problem = match fingerprint(&self.root, &file.relative) {
                    Ok(hash) if hash == file.sha256 => continue,
                    Ok(_) => MediaProblem::Changed,
                    Err(ProjectError::Io(e)) if e.kind() == io::ErrorKind::NotFound => {
                        MediaProblem::Missing
                    }
                    Err(_) => MediaProblem::Inaccessible,
                };
                problems.push(MissingMedia {
                    dataset_id: self.dataset_id.clone(),
                    image_id: r.image_id,
                    kind,
                    path: self.root.join(&file.relative),
                    problem,
                });
            }
        }
        problems
    }
}

fn read_index(dir: &Path, id: &str) -> Result<DatasetIndex> {
    let index: DatasetIndex = decode(&file_bytes(&dir.join(INDEX))?)?;
    index.validate(id)?;
    Ok(index)
}

fn read(dir: &Path, id: &str) -> Result<Dataset> {
    let index = read_index(dir, id)?;
    let mut manifest =
        colmap::read_sparse(dir, &index.source_version, index.scale).map_err(io::Error::other)?;
    if index.tables != tables(dir)?
        || manifest.images.len() != index.references.len()
        || manifest.frames.len() != index.frame_order.len()
    {
        return Err(ProjectError::Invalid("dataset index and tables disagree"));
    }
    manifest.source = index.source.clone();
    index.sampling.validate(&manifest)?;
    for (image, r) in manifest.images.iter_mut().zip(&index.references) {
        if r.image_id != image.id {
            return Err(ProjectError::Invalid("wrong image reference"));
        }
        image.original.path.clone_from(&r.image.relative);
        image.mask = r.mask.as_ref().map(|mask| Raster {
            path: mask.relative.clone(),
            ..image.original.clone()
        });
    }
    // COLMAP stores one frame inline per image. P2 also preserves frame order.
    let mut frames: BTreeMap<_, _> = manifest.frames.drain(..).map(|f| (f.image_id, f)).collect();
    for id in &index.frame_order {
        manifest.frames.push(
            frames
                .remove(id)
                .ok_or(ProjectError::Invalid("invalid frame order"))?,
        );
    }
    Ok(Dataset { index, manifest })
}

impl Dataset {
    pub fn index(&self) -> &DatasetIndex {
        &self.index
    }

    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// Recheck bytes and decode before handing a reopened record to P2.
    pub fn reconstruction(&self) -> Result<Reconstruction> {
        if !self.index.problems().is_empty() {
            return Err(ProjectError::Invalid("missing or changed media"));
        }
        let root = &self.index.root;
        let model = Reconstruction::new(self.manifest.clone(), root, ScalePolicy::AllowUnknown)
            .map_err(io::Error::other)?;
        colmap::check_media(&model, root).map_err(io::Error::other)?;
        Ok(model)
    }
}

impl Project {
    pub fn dataset_ids(&self) -> Result<Vec<String>> {
        self.record_ids(DATASETS)
    }

    pub fn dataset(&self, id: &str) -> Result<Dataset> {
        self.revalidate()?;
        read(&self.record(DATASETS, id)?, id)
    }

    /// Reports every missing, unreadable or altered external reference.
    pub fn missing_media(&self) -> Result<Vec<MissingMedia>> {
        let mut missing = vec![];
        for id in self.dataset_ids()? {
            missing.extend(read_index(&self.record(DATASETS, &id)?, &id)?.problems());
        }
        Ok(missing)
    }

    pub fn save_dataset(
        &mut self,
        id: &str,
        model: &Reconstruction,
        root: &Path,
        sampling: Sampling,
    ) -> Result<()> {
        check_id(id)?;
        let root = root.canonicalize()?;
        let m = model.manifest();
        sampling.validate(m)?;
        let reference = |r: &Raster| -> Result<FileReference> {
            Ok(FileReference {
                relative: r.path.clone(),
                sha256: fingerprint(&root, &r.path)?,
            })
        };
        let mut references = Vec::new();
        for image in &m.images {
            references.push(ImageReference {
                image_id: image.id,
                image: reference(&image.original)?,
                mask: image.mask.as_ref().map(reference).transpose()?,
            });
        }
        self.save_record(DATASETS, id, &FILES, |project, previous, dir| {
            colmap::write_sparse(dir, model)?;
            let index = DatasetIndex {
                dataset_id: id.to_owned(),
                root,
                source: m.source.clone(),
                source_version: m.source_version.clone(),
                scale: m.scale,
                sampling,
                references,
                frame_order: m.frames.iter().map(|f| f.image_id).collect(),
                tables: tables(dir)?,
            };
            if let Some(old) = previous {
                let old = read(old, id)?;
                if old.index != index && project.dataset_in_use(id)? {
                    return Err(ProjectError::Invalid("dataset in use by a run"));
                }
            }
            write_json(&dir.join(INDEX), &index)?;
            let saved = read(dir, id)?;
            if &saved.manifest != m || saved.index != index {
                return Err(ProjectError::Changed);
            }
            saved.reconstruction()?;
            Ok(())
        })
    }

    /// Replace the root and optionally remap individual files to new relative
    /// names. Verify the complete candidate before publishing any changes.
    pub fn reconnect_dataset(
        &mut self,
        id: &str,
        root: &Path,
        renamed: BTreeMap<(ImageId, MediaKind), String>,
    ) -> Result<()> {
        self.reconnect_datasets(vec![(id.to_owned(), root.to_owned(), renamed)])
    }

    /// Reconnect several datasets as one directory exchange. Every candidate
    /// is decoded before the staged datasets directory becomes visible, so a
    /// failed match cannot leave a partially updated project.
    pub fn reconnect_datasets(&mut self, updates: Vec<DatasetReconnect>) -> Result<()> {
        self.reconnect_datasets_inner(updates, true)
    }

    /// Restore a previously recorded mapping without requiring the old media
    /// root to still exist. This is the undo/redo path and intentionally keeps
    /// the original SHA-256 references for a later reconnect.
    pub fn restore_dataset_mappings(&mut self, updates: Vec<DatasetReconnect>) -> Result<()> {
        self.reconnect_datasets_inner(updates, false)
    }

    fn reconnect_datasets_inner(
        &mut self,
        updates: Vec<DatasetReconnect>,
        verify_media: bool,
    ) -> Result<()> {
        if updates.is_empty() {
            return Ok(());
        }
        let _guard = self.guard_legacy_write()?;
        if self.metadata.format_version != crate::FORMAT_VERSION {
            return Err(ProjectError::Invalid("migrate before editing"));
        }
        let mut indexes = Vec::with_capacity(updates.len());
        for (id, root, mut renamed) in updates {
            let dataset = self.dataset(&id)?;
            let mut index = dataset.index().clone();
            index.root = match root.canonicalize() {
                Ok(path) => path,
                Err(error) if error.kind() == io::ErrorKind::NotFound => {
                    std::path::absolute(root).map_err(ProjectError::from)?
                }
                Err(error) => return Err(error.into()),
            };
            for reference in &mut index.references {
                for (kind, file) in [
                    (MediaKind::Image, Some(&mut reference.image)),
                    (MediaKind::Mask, reference.mask.as_mut()),
                ] {
                    if let Some(file) = file
                        && let Some(path) = renamed.remove(&(reference.image_id, kind))
                    {
                        file.relative = path;
                    }
                }
            }
            if !renamed.is_empty() {
                return Err(ProjectError::Invalid("unknown media reference"));
            }
            index.validate(&id)?;
            if verify_media {
                let mut manifest = dataset.manifest().clone();
                for (image, reference) in manifest.images.iter_mut().zip(&index.references) {
                    image.original.path.clone_from(&reference.image.relative);
                    image.mask = reference.mask.as_ref().map(|mask| Raster {
                        path: mask.relative.clone(),
                        ..image.original.clone()
                    });
                }
                Dataset {
                    index: index.clone(),
                    manifest,
                }
                .reconstruction()?;
            }
            indexes.push((id, index));
        }

        let parent = self.root.join(DATASETS);
        let stage = crate::storage::stage(&self.root)?;
        crate::storage::copy_tree(&parent, stage.path())?;
        for (id, index) in indexes {
            let path = stage.path().join(id).join(INDEX);
            fs::remove_file(&path)?;
            write_json(&path, &index)?;
        }
        File::open(stage.path())?.sync_all()?;
        self.revalidate()?;
        crate::storage::publish(stage.path(), &parent, true)?;
        if let Err(error) = crate::storage::sync_parent(&parent) {
            let _ = stage.keep();
            return Err(error);
        }
        Ok(())
    }
}
