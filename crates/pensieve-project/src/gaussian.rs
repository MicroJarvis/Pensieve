//! Immutable version directories. Only a newly published directory adds an
//! index entry. Shared blocks stay at their original path and inode.
mod binary;
mod verify;

use crate::{Project, ProjectError::Invalid, Result, records};
use pensieve_scene::{AssetId, AssetPoints, PointVersion, StablePointId};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{fs::File, io::Write, path::Path};

const FORMAT: u32 = 1;
const CATALOG: &str = "assets";
const MANIFEST: &str = "manifest.json";
const CHECKSUM: &str = "manifest.sha256";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssetSource {
    pub version: PointVersion,
    /// (target stable ID, source stable ID). A source can have many children.
    pub inherited: Vec<(StablePointId, StablePointId)>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssetLineage {
    /// The last saved revision in this namespace, or the prior publication
    /// for a fresh namespace (e.g. reimport or bake).
    pub parent_version: Option<PointVersion>,
    pub sources: Vec<AssetSource>,
}

impl AssetLineage {
    fn dependencies(&self) -> impl Iterator<Item = PointVersion> + '_ {
        self.parent_version
            .into_iter()
            .chain(self.sources.iter().map(|s| s.version))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Chunk {
    pub owner: PointVersion,
    pub file: String,
    pub start: usize,
    pub count: usize,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssetIndex {
    pub format_version: u32,
    pub version: PointVersion,
    pub lineage: AssetLineage,
    pub last_issued: u64,
    /// None denotes an exhausted namespace.
    pub next_stable_id: Option<u64>,
    pub point_count: usize,
    pub chunk_size: usize,
    pub sh_degree: u32,
    pub chunks: Vec<Chunk>,
    /// Zero-based blocks newly written by this publication.
    pub dirty_chunks: Vec<usize>,
}

#[derive(Debug)]
pub struct GaussianAsset {
    pub index: AssetIndex,
    pub points: AssetPoints,
}

pub(super) fn name(v: PointVersion) -> String {
    format!("gaussian-{}-{}-{}", v.asset.0, v.topology, v.data)
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn write(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = File::create_new(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

impl Project {
    /// Enumerate directory keys only. Loading checks the complete reference graph.
    pub fn gaussian_versions(&self) -> Result<Vec<PointVersion>> {
        let mut versions = Vec::new();
        for id in self.record_ids(CATALOG)? {
            let Some(key) = id.strip_prefix("gaussian-") else {
                continue;
            };
            let mut fields = key.split('-');
            let mut next = || {
                fields
                    .next()
                    .and_then(|s| s.parse().ok())
                    .ok_or(Invalid("invalid Gaussian key"))
            };
            let version = PointVersion {
                asset: AssetId(next()?),
                topology: next()?,
                data: next()?,
            };
            if name(version) != id {
                return Err(Invalid("invalid Gaussian key"));
            }
            versions.push(version);
        }
        versions.sort_by_key(|v| (v.asset, v.data));
        if versions
            .windows(2)
            .any(|w| w[0].asset == w[1].asset && w[0].data == w[1].data)
        {
            return Err(Invalid("ambiguous Gaussian generation"));
        }
        Ok(versions)
    }

    /// No scene mutation or partial result on error.
    pub fn gaussian_asset(&self, version: PointVersion) -> Result<GaussianAsset> {
        let versions = self.gaussian_versions()?;
        let dir = self.record(CATALOG, &name(version))?;
        let (index, snapshot) = verify::read(self, &versions, version, &dir)?;
        let points =
            AssetPoints::restore(snapshot).map_err(|_| Invalid("invalid Gaussian snapshot"))?;
        Ok(GaussianAsset { index, points })
    }

    /// Publish exactly one new immutable revision. Dirty detection compares
    /// encoded bits, including NaNs, signed zero, masks and editing state.
    pub fn save_gaussian_asset(
        &mut self,
        points: &AssetPoints,
        lineage: AssetLineage,
        chunk_size: usize,
    ) -> Result<AssetIndex> {
        self.write_asset(points, lineage, chunk_size, |_| Ok(()))
    }

    pub(super) fn write_asset(
        &mut self,
        points: &AssetPoints,
        lineage: AssetLineage,
        chunk_size: usize,
        mut written: impl FnMut(usize) -> Result<()>,
    ) -> Result<AssetIndex> {
        let version = points.version();
        let versions = self.gaussian_versions()?;
        if versions
            .iter()
            .any(|v| v.asset == version.asset && v.data >= version.data)
        {
            return Err(Invalid("stale or duplicate Gaussian version"));
        }
        let parent = lineage
            .parent_version
            .map(|v| verify::manifest(&self.record(CATALOG, &name(v))?, v))
            .transpose()?;
        let mut result = None;
        self.save_record(CATALOG, &name(version), &[], |project, old, dir| {
            if old.is_some() {
                return Err(Invalid("duplicate Gaussian version"));
            }
            let index = plan(
                points,
                lineage,
                chunk_size,
                parent.as_ref(),
                |file, bytes| {
                    write(&dir.join(file), bytes)?;
                    written(bytes.len())?;
                    #[cfg(test)]
                    if FAIL_AFTER_CHUNK.take() {
                        return Err(Invalid("injected after Gaussian chunk"));
                    }
                    Ok(())
                },
            )?;
            let bytes = records::write_json(&dir.join(MANIFEST), &index)?;
            write(&dir.join(CHECKSUM), digest(&bytes).as_bytes())?;
            let (checked, _) = verify::read(project, &versions, version, dir)?;
            if checked != index {
                return Err(Invalid("staged Gaussian index changed"));
            }
            result = Some(index);
            Ok(())
        })?;
        result.ok_or(Invalid("missing Gaussian index"))
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static FAIL_AFTER_CHUNK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) fn plan(
    points: &AssetPoints,
    lineage: AssetLineage,
    chunk_size: usize,
    parent: Option<&AssetIndex>,
    mut emit: impl FnMut(&str, &[u8]) -> Result<()>,
) -> Result<AssetIndex> {
    if chunk_size == 0 {
        return Err(Invalid("zero Gaussian chunk size"));
    }
    let version = points.version();
    let snapshot = points
        .history()
        .last()
        .filter(|s| s.version == version)
        .ok_or(Invalid("missing current snapshot"))?;
    let sh_degree = snapshot.parameters.sh_count().isqrt() as u32 - 1;
    let mut index = AssetIndex {
        format_version: FORMAT,
        version,
        lineage,
        last_issued: points.last_issued(),
        next_stable_id: points.last_issued().checked_add(1),
        point_count: snapshot.ids.len(),
        chunk_size,
        sh_degree,
        chunks: Vec::new(),
        dirty_chunks: Vec::new(),
    };
    for (i, rows) in snapshot.ids.chunks(chunk_size).enumerate() {
        let start = i * chunk_size;
        let bytes = binary::encode(snapshot, start, rows.len(), sh_degree)?;
        let sha256 = digest(&bytes);
        if let Some(shared) = parent
            .and_then(|p| p.chunks.get(i))
            .filter(|c| c.sha256 == sha256)
        {
            index.chunks.push(shared.clone());
            continue;
        }
        let file = format!("{i}.bin");
        emit(&file, &bytes)?;
        index.chunks.push(Chunk {
            owner: version,
            file,
            start,
            count: rows.len(),
            bytes: bytes.len() as u64,
            sha256,
        });
        index.dirty_chunks.push(i);
    }
    Ok(index)
}

pub(super) fn manifest(root: &Path, version: PointVersion) -> Result<AssetIndex> {
    verify::manifest(&root.join(CATALOG).join(name(version)), version)
}

// Only recognized, complete #169 payloads can be swept outside a seal.
pub(crate) fn validate_loose(path: &Path, index: &AssetIndex, number: usize) -> Result<()> {
    let bytes = records::file_bytes(path)?;
    let field = |offset| -> Result<usize> {
        let b = bytes
            .get(offset..offset + 8)
            .ok_or(Invalid("truncated orphan block"))?;
        usize::try_from(u64::from_le_bytes(b.try_into().unwrap()))
            .map_err(|_| Invalid("invalid orphan range"))
    };
    let start = field(12)?;
    let count = field(20)?;
    if Some(start) != number.checked_mul(index.chunk_size) || count == 0 || count > index.chunk_size
    {
        return Err(Invalid("invalid orphan range"));
    }
    let chunk = Chunk {
        owner: index.version,
        file: format!("{number}.bin"),
        start,
        count,
        bytes: bytes.len() as u64,
        sha256: digest(&bytes),
    };
    binary::Rows::default().decode(&bytes, &chunk, index.sh_degree)
}
