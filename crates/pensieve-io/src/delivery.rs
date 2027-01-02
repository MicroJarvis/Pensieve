//! A delivery directory carries one model and its row provenance. The bake
//! payload is the three unmodified little-endian FP32 planes, including WXYZ.
use pensieve_engine::PackedGaussians;
use pensieve_scene::{PointVersion, StablePointId, modifiers::ModifierNode};
use serde::{Deserialize, Serialize};
use std::{collections::HashSet, io};

pub const METADATA: &str = "provenance.json";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum BakeMode {
    PreserveMask,
    #[default]
    CompactLogicalDeleted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Format {
    Bake {
        asset: u64,
        #[serde(default)]
        mode: BakeMode,
    },
    Ply,
    SogV2,
    SogV3,
}

impl Format {
    pub fn filename(self) -> &'static str {
        match self {
            Self::Bake { .. } => "gaussians.f32",
            Self::Ply => "model.ply",
            Self::SogV2 | Self::SogV3 => "model.sog",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Provenance {
    pub schema: u32,
    pub format: Format,
    pub sh_count: usize,
    pub source: PointVersion,
    pub stack_version: u64,
    pub stack_enabled: bool,
    pub nodes: Vec<ModifierNode>,
    pub stack_sha256: String,
    pub model_sha256: String,
    pub lineage_sha256: String,
    /// Indexed by zero-based baked or exported row, never by a live source slot.
    pub source_stable_ids: Vec<StablePointId>,
}

impl Provenance {
    pub fn validate(&self, model: &PackedGaussians) -> io::Result<()> {
        let mut ids = HashSet::new();
        if self.schema != 1
            || self.sh_count != model.sh_count()
            || model.is_empty()
            || model.len() != self.source_stable_ids.len()
            || self
                .source_stable_ids
                .iter()
                .any(|id| id.0 == 0 || !ids.insert(*id))
        {
            return Err(io::Error::other("invalid delivery row mapping"));
        }
        Ok(())
    }
}

pub fn decode_bake(bytes: &[u8], n: usize, k: usize) -> io::Result<PackedGaussians> {
    if !matches!(k, 1 | 4 | 9 | 16 | 25) || n.checked_mul((11 + k * 3) * 4) != Some(bytes.len()) {
        return Err(io::Error::other("invalid baked payload size"));
    }
    let mut words = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes);
    PackedGaussians::from_parts(
        n,
        k,
        words.by_ref().take(n * 10).collect(),
        words.by_ref().take(n * k * 3).collect(),
        words.collect(),
    )
    .map_err(|e| io::Error::other(format!("invalid baked layout: {e:?}")))
}

pub fn encode_bake(model: &PackedGaussians, mut out: impl io::Write) -> io::Result<()> {
    for word in model
        .transforms()
        .iter()
        .chain(model.sh())
        .chain(model.opacity_logits())
    {
        out.write_all(&word.to_le_bytes())?;
    }
    Ok(())
}
