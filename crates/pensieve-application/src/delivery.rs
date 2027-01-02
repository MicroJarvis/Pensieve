//! Publish the model and its lineage as one no-replace transaction.
use pensieve_brush::BrushPly;
pub use pensieve_core::Cancellation;
use pensieve_engine::PackedGaussians;
pub use pensieve_io::delivery::{BakeMode, Format, Provenance};
use pensieve_io::{
    delivery::{self, METADATA},
    ply,
    sog::{self, SogVersion, SogWriteOptions},
};
use pensieve_scene::{
    AssetId, AssetPoints, EvaluatedScene,
    modifiers::{ModifierEvaluator, ModifierNode},
};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{self, BufWriter, Write},
    path::Path,
};

pub type Error = Box<dyn std::error::Error + Send + Sync>;

fn stack_hash(enabled: bool, nodes: &[ModifierNode]) -> Result<String, Error> {
    Ok(format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(&(enabled, nodes))?)
    ))
}

// Bind even a permutation of otherwise valid IDs to the original payload.
fn lineage_hash(meta: &Provenance) -> Result<String, Error> {
    let mut hash = Sha256::new();
    serde_json::to_writer(
        &mut hash,
        &(
            meta.schema,
            meta.format,
            meta.source,
            meta.sh_count,
            meta.stack_version,
            &meta.stack_sha256,
            &meta.model_sha256,
            &meta.source_stable_ids,
        ),
    )?;
    Ok(format!("{:x}", hash.finalize()))
}

pub(crate) fn validate_model(model: &PackedGaussians) -> Result<(), Error> {
    if model
        .transforms()
        .iter()
        .chain(model.sh())
        .chain(model.opacity_logits())
        .any(|v| !v.is_finite())
        || model.transforms().as_chunks::<10>().0.iter().any(|row| {
            let norm = row[3..7].iter().map(|v| v * v).sum::<f32>();
            !norm.is_finite() || norm <= f32::MIN_POSITIVE
        })
    {
        return Err("invalid evaluated Gaussian".into());
    }
    Ok(())
}

fn write_file(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> io::Result<()>,
) -> io::Result<()> {
    let mut out = BufWriter::new(File::create_new(path)?);
    write(&mut out)?;
    out.flush()?;
    out.get_ref().sync_all()
}

pub(crate) fn commit(stage: &Path, root: &Path) -> io::Result<()> {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        use rustix::fs::{CWD, RenameFlags, renameat_with};
        renameat_with(CWD, stage, CWD, root, RenameFlags::NOREPLACE)?;
        Ok(())
    }
    #[cfg(target_os = "windows")]
    {
        // Directory rename cannot replace an existing directory on Windows.
        fs::rename(stage, root)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        let _ = (stage, root);
        Err(io::ErrorKind::Unsupported.into())
    }
}

pub(crate) fn gather(scene: &EvaluatedScene, rows: &[usize]) -> Result<PackedGaussians, Error> {
    let model = scene
        .parameters()
        .gather(rows)
        .map_err(|e| format!("gather failed: {e:?}"))?;
    validate_model(&model)?;
    Ok(model)
}

/// Deliver an already evaluated, current edit. The caller allocates a fresh
/// ID for Bake. No hidden row or editing mask enters the new asset.
pub fn deliver(
    points: &AssetPoints,
    stack: &ModifierEvaluator,
    scene: &EvaluatedScene,
    format: Format,
    root: &Path,
    cancel: &Cancellation,
) -> Result<Provenance, Error> {
    cancel.check()?;
    stack.validate_result(points, scene)?;
    if matches!(format, Format::Bake { asset, .. } if asset == scene.asset().0) {
        return Err("bake requires a new asset ID".into());
    }
    if root.file_name().is_none() || root.try_exists()? {
        return Err("invalid or existing delivery destination".into());
    }
    // Both #135 and #136 emit input row order. SOG sorts codebook values,
    // not points. Use exactly one gather list for the payload and lineage.
    let rows: Vec<_> = (0..scene.ids().len())
        .filter(|&i| match format {
            Format::Bake {
                mode: BakeMode::PreserveMask,
                ..
            } => true,
            Format::Bake {
                mode: BakeMode::CompactLogicalDeleted,
                ..
            }
            | Format::Ply
            | Format::SogV2
            | Format::SogV3 => scene.is_visible(i) && !scene.is_logically_deleted(i),
        })
        .collect();
    if rows.is_empty() {
        return Err("cannot deliver an empty visibility mask".into());
    }
    let model = gather(scene, &rows)?;
    let parent = root
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let stage = tempfile::Builder::new()
        .prefix(".pensieve-delivery-")
        .tempdir_in(parent)?;
    let path = stage.path().join(format.filename());
    match format {
        Format::Bake { .. } => write_file(&path, |out| delivery::encode_bake(&model, out))?,
        Format::Ply => {
            // #135 needs the source version in the header but deliberately
            // drops all editing state. Do not clone an uncompressed snapshot.
            let snapshot = pensieve_scene::PointSnapshot {
                version: scene.source_version(),
                last_issued: points.last_issued(),
                ids: rows.iter().map(|&i| scene.ids()[i]).collect(),
                parameters: model,
                attributes: rows
                    .iter()
                    .map(|&i| points.attributes()[i].clone())
                    .collect(),
                parents: rows.iter().map(|&i| points.parents()[i]).collect(),
                masks: pensieve_scene::EditMasks::new(rows.len())
                    .map_err(|e| format!("masks: {e:?}"))?,
            };
            BrushPly::write_snapshot(&snapshot, &path, Default::default(), cancel)?;
        }
        Format::SogV2 | Format::SogV3 => {
            let version = if format == Format::SogV2 {
                SogVersion::V2
            } else {
                SogVersion::V3
            };
            sog::write_noclobber(&path, &model, SogWriteOptions { version }, cancel)?;
        }
    }
    cancel.check()?;
    let mut hash = Sha256::new();
    io::copy(&mut File::open(&path)?, &mut hash)?;
    let mut metadata = Provenance {
        schema: 1,
        lineage_sha256: String::new(),
        format,
        sh_count: scene.parameters().sh_count(),
        source: scene.source_version(),
        stack_version: stack.stack_version(),
        stack_enabled: stack.stack_enabled(),
        nodes: stack.nodes().to_vec(),
        stack_sha256: stack_hash(stack.stack_enabled(), stack.nodes())?,
        model_sha256: format!("{:x}", hash.finalize()),
        source_stable_ids: rows.iter().map(|&i| scene.ids()[i]).collect(),
    };
    metadata.lineage_sha256 = lineage_hash(&metadata)?;
    write_file(&stage.path().join(METADATA), |out| {
        serde_json::to_writer(out, &metadata)?;
        Ok(())
    })?;
    cancel.check()?;
    commit(stage.path(), root)?;
    let _ = stage.keep();
    Ok(metadata)
}

/// Reopen without a source asset or evaluator. Exports get a caller-assigned
/// local ID. Bakes must retain the ID recorded at publication.
pub fn reopen(root: &Path, id: AssetId) -> Result<(AssetPoints, Provenance), Error> {
    let meta: Provenance = serde_json::from_slice(&fs::read(root.join(METADATA))?)?;
    if meta.schema != 1
        || meta.source.asset == id
        || meta.lineage_sha256 != lineage_hash(&meta)?
        || meta.stack_sha256 != stack_hash(meta.stack_enabled, &meta.nodes)?
    {
        return Err("invalid delivery provenance or destination identity".into());
    }
    let bytes = fs::read(root.join(meta.format.filename()))?;
    if meta.model_sha256 != format!("{:x}", Sha256::digest(&bytes)) {
        return Err("delivery payload digest mismatch".into());
    }
    let model = match meta.format {
        Format::Bake { asset, .. } => {
            if asset != id.0 {
                return Err("wrong baked asset ID".into());
            }
            delivery::decode_bake(&bytes, meta.source_stable_ids.len(), meta.sh_count)?
        }
        Format::Ply => ply::read(&bytes, &BrushPly).map_err(|e| format!("invalid PLY: {e:?}"))?,
        Format::SogV2 | Format::SogV3 => {
            let read = sog::read_bytes(&bytes)?;
            if (read.version == SogVersion::V2) != (meta.format == Format::SogV2) {
                return Err("wrong SOG version".into());
            }
            read.model
        }
    };
    meta.validate(&model)?;
    validate_model(&model)?;
    let points = AssetPoints::fresh(id, model).map_err(|e| format!("invalid asset: {e:?}"))?;
    Ok((points, meta))
}
