use super::{AssetIndex, CATALOG, CHECKSUM, FORMAT, MANIFEST, binary::Rows, digest, name};
use crate::{Project, ProjectError::Invalid, Result, records};
use pensieve_scene::{PointSnapshot, PointVersion, StablePointId};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    io,
    path::Path,
};

pub(super) fn manifest(dir: &Path, version: PointVersion) -> Result<AssetIndex> {
    let bytes = records::file_bytes(&dir.join(MANIFEST))?;
    if records::file_bytes(&dir.join(CHECKSUM))? != digest(&bytes).as_bytes() {
        return Err(Invalid("Gaussian manifest checksum"));
    }
    let index: AssetIndex = records::decode(&bytes)?;
    if index.format_version != FORMAT {
        return Err(Invalid("unsupported Gaussian manifest version"));
    }
    if index.version != version {
        return Err(Invalid("Gaussian version mismatch"));
    }
    if index.sh_degree > 4 {
        return Err(Invalid("unsupported Gaussian SH degree"));
    }
    if index.next_stable_id != index.last_issued.checked_add(1) {
        return Err(Invalid("invalid stable ID allocator"));
    }
    if index.chunk_size == 0 {
        return Err(Invalid("zero Gaussian chunk size"));
    }
    let mut start = 0;
    let mut dirty = Vec::new();
    for (i, c) in index.chunks.iter().enumerate() {
        if c.file != format!("{i}.bin") {
            return Err(Invalid("unsafe Gaussian chunk path"));
        }
        if c.start != start
            || c.count == 0
            || c.count != index.chunk_size.min(index.point_count - start)
        {
            return Err(Invalid("invalid Gaussian chunk range"));
        }
        start += c.count;
        if c.owner == version {
            dirty.push(i);
        }
    }
    if start != index.point_count {
        return Err(Invalid("Gaussian point total"));
    }
    if dirty != index.dirty_chunks {
        return Err(Invalid("invalid dirty chunk index"));
    }
    Ok(index)
}

struct Verified {
    index: AssetIndex,
    ids: HashMap<StablePointId, (usize, Option<StablePointId>)>,
}

fn validate_identity(
    index: AssetIndex,
    points: &PointSnapshot,
    previous: Option<&Verified>,
    dependencies: &BTreeMap<PointVersion, Verified>,
) -> Result<Verified> {
    let mut ids = HashMap::new();
    for (i, (&id, &parent)) in points.ids.iter().zip(&points.parents).enumerate() {
        if id.0 > index.last_issued {
            return Err(Invalid("stable ID above allocator"));
        }
        if ids.insert(id, (i, parent)).is_some() {
            return Err(Invalid("duplicate stable ID"));
        }
    }
    if let Some(old) = previous {
        let same_topology = index.version.topology == old.index.version.topology;
        if index.last_issued < old.index.last_issued {
            return Err(Invalid("stable ID allocator regressed"));
        }
        if same_topology
            && (index.last_issued != old.index.last_issued
                || index.point_count != old.index.point_count
                || index.sh_degree != old.index.sh_degree)
        {
            return Err(Invalid("Gaussian topology changed"));
        }
        for (id, &(row, parent)) in &ids {
            if id.0 <= old.index.last_issued {
                let &(old_row, old_parent) =
                    old.ids.get(id).ok_or(Invalid("retired stable ID reused"))?;
                if parent != old_parent || same_topology && old_row != row {
                    return Err(Invalid("stable point identity changed"));
                }
            } else if let Some(source) = parent
                && source.0 <= old.index.last_issued
                && !old.ids.contains_key(&source)
            {
                return Err(Invalid("retired stable parent"));
            }
        }
    }
    let mut targets = HashSet::new();
    let mut versions = BTreeSet::new();
    for source in &index.lineage.sources {
        if !versions.insert(source.version) {
            return Err(Invalid("duplicate Gaussian source"));
        }
        let source_ids = &dependencies[&source.version].ids;
        for &(target, origin) in &source.inherited {
            if !ids.contains_key(&target)
                || !source_ids.contains_key(&origin)
                || !targets.insert(target)
            {
                return Err(Invalid("invalid stable ID inheritance"));
            }
            // Within one namespace a surviving point keeps its own ID.
            // A new child can only name its recorded direct parent.
            if source.version.asset == index.version.asset {
                let expected = if source_ids.contains_key(&target) {
                    Some(target)
                } else {
                    ids[&target].1
                };
                if expected != Some(origin) {
                    return Err(Invalid("inconsistent stable ID inheritance"));
                }
            }
        }
    }
    Ok(Verified { index, ids })
}

fn payload(
    project: &Project,
    dir: &Path,
    index: &AssetIndex,
    parent: Option<&Verified>,
) -> Result<PointSnapshot> {
    let mut rows = Rows::default();
    for (i, chunk) in index.chunks.iter().enumerate() {
        let shared = parent
            .and_then(|p| p.index.chunks.get(i))
            .filter(|old| old.sha256 == chunk.sha256);
        let path = if chunk.owner == index.version {
            if shared.is_some() {
                return Err(Invalid("redundant dirty Gaussian chunk"));
            }
            dir.join(&chunk.file)
        } else {
            if shared != Some(chunk) {
                return Err(Invalid("invalid shared Gaussian chunk"));
            }
            project
                .record(CATALOG, &name(chunk.owner))?
                .join(&chunk.file)
        };
        let meta = path.symlink_metadata().map_err(|e| {
            if e.kind() == io::ErrorKind::NotFound {
                Invalid("missing Gaussian chunk")
            } else {
                e.into()
            }
        })?;
        if !meta.is_file() {
            return Err(Invalid("unsafe Gaussian chunk file"));
        }
        if meta.len() < chunk.bytes {
            return Err(Invalid("truncated Gaussian chunk"));
        }
        if meta.len() > chunk.bytes {
            return Err(Invalid("oversized Gaussian chunk"));
        }
        let bytes = records::file_bytes(&path)?;
        if digest(&bytes) != chunk.sha256 {
            return Err(Invalid("Gaussian chunk checksum"));
        }
        rows.decode(&bytes, chunk, index.sh_degree)?;
    }
    rows.finish(index)
}

// Visit dependencies before dependents without recursion on untrusted input.
// Discard parameter buffers after each revision, and identities after last use.
pub(super) fn read(
    project: &Project,
    catalog: &[PointVersion],
    version: PointVersion,
    dir: &Path,
) -> Result<(AssetIndex, PointSnapshot)> {
    let mut pending = vec![(version, false)];
    let mut visiting = BTreeSet::new();
    let mut indices = BTreeMap::new();
    let mut order = Vec::new();
    let mut uses = BTreeMap::new();
    while let Some((v, exit)) = pending.pop() {
        if exit {
            visiting.remove(&v);
            order.push(v);
            continue;
        }
        if !visiting.insert(v) {
            return Err(Invalid("cyclic Gaussian lineage"));
        }
        if indices.contains_key(&v) {
            visiting.remove(&v);
            continue;
        }
        let position = catalog.partition_point(|p| (p.asset, p.data) < (v.asset, v.data));
        let index = if v == version {
            manifest(dir, v)?
        } else {
            if catalog.get(position) != Some(&v) {
                return Err(Invalid("missing Gaussian source version"));
            }
            manifest(&project.record(CATALOG, &name(v))?, v)?
        };
        let prior = catalog[..position]
            .last()
            .copied()
            .filter(|p| p.asset == v.asset);
        if index.lineage.parent_version.filter(|p| p.asset == v.asset) != prior
            || prior.is_some_and(|p| v.topology < p.topology)
        {
            return Err(Invalid("invalid Gaussian predecessor"));
        }
        pending.push((v, true));
        for dependency in index.lineage.dependencies() {
            *uses.entry(dependency).or_insert(0usize) += 1;
            pending.push((dependency, false));
        }
        indices.insert(v, index);
    }
    let mut verified = BTreeMap::new();
    for v in order {
        let index = indices.remove(&v).unwrap();
        let parent = index.lineage.parent_version.map(|p| &verified[&p]);
        let path = if v == version {
            dir.to_owned()
        } else {
            project.record(CATALOG, &name(v))?
        };
        let points = payload(project, &path, &index, parent)?;
        let previous = parent.filter(|p| p.index.version.asset == v.asset);
        let record = validate_identity(index, &points, previous, &verified)?;
        if v == version {
            return Ok((record.index, points));
        }
        for dep in record.index.lineage.dependencies() {
            let count = uses.get_mut(&dep).unwrap();
            *count -= 1;
            if *count == 0 {
                verified.remove(&dep);
            }
        }
        verified.insert(v, record);
    }
    Err(Invalid("missing Gaussian version"))
}
