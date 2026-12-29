//! Little-endian rows. A block is independent of its owning revision so
//! unchanged rows can be referenced across publications.
use super::{AssetIndex, Chunk, FORMAT};
use crate::{ProjectError::Invalid, Result};
use pensieve_engine::PackedGaussians;
use pensieve_scene::{EditMasks, Mask, PointAttributes, PointSnapshot, SceneNodeId, StablePointId};

const MAGIC: &[u8; 8] = b"PNSVGAUS";
const HEADER: usize = 36;

fn header(start: usize, count: usize, degree: u32, k: usize) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    out.extend(FORMAT.to_le_bytes());
    out.extend((start as u64).to_le_bytes());
    out.extend((count as u64).to_le_bytes());
    out.extend(degree.to_le_bytes());
    out.extend((k as u32).to_le_bytes());
    out
}

pub(super) fn encode(
    snapshot: &PointSnapshot,
    start: usize,
    count: usize,
    degree: u32,
) -> Result<Vec<u8>> {
    let p = &snapshot.parameters;
    let k = p.sh_count();
    let mut out = header(start, count, degree, k);
    for i in start..start + count {
        let attrs = &snapshot.attributes[i];
        out.extend(snapshot.ids[i].0.to_le_bytes());
        out.extend(snapshot.parents[i].map_or(0, |id| id.0).to_le_bytes());
        let bit = |mask| {
            snapshot
                .masks
                .get(mask, i)
                .map(u8::from)
                .map_err(|_| Invalid("mask length"))
        };
        out.push(bit(Mask::Visibility)? | (bit(Mask::Selection)? << 1));
        for f in p.transforms()[10 * i..10 * (i + 1)]
            .iter()
            .chain(&p.sh()[3 * k * i..3 * k * (i + 1)])
            .chain(&p.opacity_logits()[i..=i])
        {
            out.extend(f.to_le_bytes());
        }
        out.extend(attrs.local.to_le_bytes());
        out.extend((attrs.overrides.len() as u64).to_le_bytes());
        for (node, value) in &attrs.overrides {
            out.extend(node.0.to_le_bytes());
            out.extend(value.to_le_bytes());
        }
    }
    Ok(out)
}

fn take<const N: usize>(bytes: &mut &[u8]) -> Result<[u8; N]> {
    let (field, rest) = bytes
        .split_first_chunk::<N>()
        .ok_or(Invalid("truncated Gaussian row"))?;
    *bytes = rest;
    Ok(*field)
}

#[derive(Default)]
pub(super) struct Rows {
    ids: Vec<StablePointId>,
    parents: Vec<Option<StablePointId>>,
    attributes: Vec<PointAttributes>,
    flags: Vec<u8>,
    transforms: Vec<f32>,
    sh: Vec<f32>,
    logits: Vec<f32>,
}

impl Rows {
    pub(super) fn decode(&mut self, mut bytes: &[u8], chunk: &Chunk, degree: u32) -> Result<()> {
        let k = (degree as usize + 1).pow(2);
        if bytes.get(..8) != Some(MAGIC) {
            return Err(Invalid("invalid Gaussian chunk magic"));
        }
        if bytes.get(8..12) != Some(&FORMAT.to_le_bytes()) {
            return Err(Invalid("unsupported Gaussian chunk version"));
        }
        let expected = header(chunk.start, chunk.count, degree, k);
        if bytes.get(12..28) != Some(&expected[12..28]) {
            return Err(Invalid("Gaussian chunk header range"));
        }
        if bytes.get(28..HEADER) != Some(&expected[28..]) {
            return Err(Invalid("Gaussian chunk SH shape"));
        }
        bytes = &bytes[HEADER..];
        for _ in 0..chunk.count {
            let id = u64::from_le_bytes(take(&mut bytes)?);
            let parent = u64::from_le_bytes(take(&mut bytes)?);
            let [flags] = take(&mut bytes)?;
            if flags & !3 != 0 {
                return Err(Invalid("invalid Gaussian mask"));
            }
            if id == 0 {
                return Err(Invalid("zero stable ID"));
            }
            if parent >= id {
                return Err(Invalid("invalid stable parent"));
            }
            self.flags.push(flags);
            self.ids.push(StablePointId(id));
            self.parents
                .push((parent != 0).then_some(StablePointId(parent)));
            for (dst, width) in [
                (&mut self.transforms, 10),
                (&mut self.sh, 3 * k),
                (&mut self.logits, 1),
            ] {
                for _ in 0..width {
                    dst.push(f32::from_le_bytes(take(&mut bytes)?));
                }
            }
            let mut attrs = PointAttributes {
                local: i64::from_le_bytes(take(&mut bytes)?),
                ..Default::default()
            };
            let overrides = u64::from_le_bytes(take(&mut bytes)?);
            for _ in 0..overrides {
                let node = SceneNodeId(u64::from_le_bytes(take(&mut bytes)?));
                let value = i64::from_le_bytes(take(&mut bytes)?);
                if attrs.overrides.insert(node, value).is_some() {
                    return Err(Invalid("duplicate node override"));
                }
            }
            self.attributes.push(attrs);
        }
        if !bytes.is_empty() {
            return Err(Invalid("trailing Gaussian chunk data"));
        }
        Ok(())
    }

    pub(super) fn finish(self, index: &AssetIndex) -> Result<PointSnapshot> {
        let n = self.ids.len();
        let k = (index.sh_degree as usize + 1).pow(2);
        let parameters = PackedGaussians::from_parts(n, k, self.transforms, self.sh, self.logits)
            .map_err(|_| Invalid("invalid Gaussian layout"))?;
        let mut masks = EditMasks::new(n).map_err(|_| Invalid("mask allocation"))?;
        for (row, flags) in self.flags.into_iter().enumerate() {
            for (mask, bit) in [(Mask::Visibility, 1), (Mask::Selection, 2)] {
                masks
                    .set(mask, row, flags & bit != 0)
                    .map_err(|_| Invalid("mask length"))?;
            }
        }
        Ok(PointSnapshot {
            version: index.version,
            last_issued: index.last_issued,
            ids: self.ids,
            parents: self.parents,
            attributes: self.attributes,
            masks,
            parameters,
        })
    }
}
