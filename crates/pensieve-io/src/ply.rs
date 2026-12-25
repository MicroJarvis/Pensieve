//! Strict 3DGS PLY import. See docs/architecture.md for the wire contract.
//! The project owns one collection. No batch is published before EOF.
use pensieve_engine::{LayoutError, PackedGaussians};
use pensieve_scene::{AssetId, AssetPoints, EditMasks, PointError, PointVersion};
use std::collections::HashMap;

mod parse;

/// Bound the temporary PLY supplied to the adapter independently of N.
pub const BATCH_ROWS: usize = 4096;

/// Validated little-endian PLY. Only the parser can construct one.
pub struct PlyBatch<'a> {
    bytes: &'a [u8],
    sh_count: usize,
}

impl PlyBatch<'_> {
    pub fn bytes(&self) -> &[u8] {
        self.bytes
    }

    pub fn sh_count(&self) -> usize {
        self.sh_count
    }
}

/// Backend port. The returned rows must preserve source order and raw FP32 values.
pub trait PlyDecoder {
    fn decode(&self, batch: PlyBatch<'_>) -> Result<PackedGaussians, DecodeError>;
}

#[derive(Debug, PartialEq, Eq)]
pub enum DecodeError {
    Reader(String),
    Missing(&'static str),
    Shape,
    Layout(LayoutError),
}

#[derive(Debug, PartialEq, Eq)]
pub enum Problem {
    Header,
    UnsupportedEncoding,
    UnsupportedType,
    UnsupportedProperty,
    Duplicate,
    Missing,
    InvalidNumber,
    NonFinite,
    Truncated,
    TrailingData,
    Decoder(DecodeError),
}

#[derive(Debug, PartialEq, Eq)]
pub enum PlyError {
    /// Byte offsets and vertex indices start at zero. Lines start at one.
    Input {
        field: String,
        byte: usize,
        line: Option<usize>,
        vertex: Option<usize>,
        problem: Problem,
    },
    DuplicateAsset(AssetId),
    UnknownAsset(AssetId),
    Points(PointError),
}

#[derive(Clone, Copy, Debug)]
pub enum Import {
    New(AssetId),
    Append(PointVersion),
    Reimport(PointVersion),
}

#[derive(Default)]
pub struct PlyAssets {
    assets: HashMap<AssetId, AssetPoints>,
}

impl PlyAssets {
    pub fn get(&self, id: AssetId) -> Option<&AssetPoints> {
        self.assets.get(&id)
    }

    /// Validate and stage every batch before a single call to the point owner.
    /// A caller-assigned ID is unique within this project collection.
    pub fn import(
        &mut self,
        target: Import,
        bytes: &[u8],
        decoder: &impl PlyDecoder,
    ) -> Result<PointVersion, PlyError> {
        match target {
            Import::New(id) => {
                if self.assets.contains_key(&id) {
                    return Err(PlyError::DuplicateAsset(id));
                }
                let model = parse::read(bytes, decoder)?;
                let masks = EditMasks::new(model.len())
                    .map_err(|e| PlyError::Points(PointError::Masks(e)))?;
                let points = AssetPoints::new(id, model, masks, 0).map_err(PlyError::Points)?;
                let version = points.version();
                self.assets
                    .try_reserve(1)
                    .map_err(|_| PlyError::Points(PointError::AllocationFailed))?;
                self.assets.insert(id, points);
                Ok(version)
            }
            Import::Append(version) | Import::Reimport(version) => {
                let asset = self
                    .assets
                    .get_mut(&version.asset)
                    .ok_or(PlyError::UnknownAsset(version.asset))?;
                if version != asset.version() {
                    return Err(PlyError::Points(PointError::WrongVersion));
                }
                let model = parse::read(bytes, decoder)?;
                match target {
                    Import::Append(_) => asset.append(version, &model),
                    _ => asset.reimport(version, model),
                }
                .map_err(PlyError::Points)?;
                Ok(asset.version())
            }
        }
    }
}
