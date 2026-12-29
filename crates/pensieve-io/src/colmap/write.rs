//! COLMAP 3.11 sparse tables, in original manifest order.
use super::{BTreeMap, BTreeSet, Reconstruction, valid_name};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, "unrepresentable COLMAP field")
}

fn id(n: u64) -> io::Result<[u8; 4]> {
    if n >= u64::from(u32::MAX) {
        return Err(invalid());
    }
    Ok((n as u32).to_le_bytes())
}

fn doubles(out: &mut impl Write, values: &[f64]) -> io::Result<()> {
    for v in values {
        out.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn table(
    path: &Path,
    count: usize,
    rows: impl FnOnce(&mut BufWriter<File>) -> io::Result<()>,
) -> io::Result<()> {
    let mut out = BufWriter::new(File::create_new(path)?);
    out.write_all(&(count as u64).to_le_bytes())?;
    rows(&mut out)?;
    out.flush()?;
    out.get_ref().sync_all()
}

/// Write to an unpublished staging directory. The caller owns cleanup and
/// publication of the three files together. Strip only the P2 images/ prefix.
pub fn write_sparse(dir: &Path, model: &Reconstruction) -> io::Result<()> {
    let m = model.manifest();
    table(&dir.join("cameras.bin"), m.cameras.len(), |out| {
        for camera in &m.cameras {
            let c = &camera.calibration;
            let code: i32 = match c.model.as_str() {
                "SIMPLE_PINHOLE" => 0,
                "PINHOLE" => 1,
                "OPENCV" => 4,
                _ => return Err(invalid()),
            };
            out.write_all(&id(camera.id.0)?)?;
            out.write_all(&code.to_le_bytes())?;
            out.write_all(&u64::from(c.width).to_le_bytes())?;
            out.write_all(&u64::from(c.height).to_le_bytes())?;
            doubles(out, &c.parameters)?;
        }
        Ok(())
    })?;
    let mut links = BTreeMap::new();
    table(&dir.join("points3D.bin"), m.points.len(), |out| {
        for p in &m.points {
            if p.id.0 == u64::MAX {
                return Err(invalid());
            }
            out.write_all(&p.id.0.to_le_bytes())?;
            doubles(out, &p.xyz)?;
            out.write_all(&p.rgb)?;
            out.write_all(&p.error_px.to_le_bytes())?;
            out.write_all(&(p.observations.len() as u64).to_le_bytes())?;
            for obs in &p.observations {
                out.write_all(&id(obs.image_id.0)?)?;
                out.write_all(&id(obs.keypoint_index.into())?)?;
                links.insert((obs.image_id, obs.keypoint_index as usize), p.id.0);
            }
        }
        Ok(())
    })?;
    let frames: BTreeMap<_, _> = m.frames.iter().map(|f| (f.image_id, f)).collect();
    let mut names = BTreeSet::new();
    table(&dir.join("images.bin"), m.images.len(), |out| {
        for image in &m.images {
            let frame = frames[&image.id];
            let path = &image.original.path;
            let name = path.strip_prefix("images/").unwrap_or(path);
            if !valid_name(name) || !names.insert(name) {
                return Err(invalid());
            }
            out.write_all(&id(image.id.0)?)?;
            doubles(out, &frame.world_to_camera.rotation_wxyz)?;
            doubles(out, &frame.world_to_camera.translation)?;
            out.write_all(&id(frame.camera_id.0)?)?;
            out.write_all(name.as_bytes())?;
            out.write_all(&[0])?;
            out.write_all(&(image.keypoints.len() as u64).to_le_bytes())?;
            for (i, xy) in image.keypoints.iter().enumerate() {
                doubles(out, xy)?;
                let link = links.get(&(image.id, i)).copied().unwrap_or(u64::MAX);
                out.write_all(&link.to_le_bytes())?;
            }
        }
        Ok(())
    })
}
