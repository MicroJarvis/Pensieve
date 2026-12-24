//! Physical pixel geometry for internal media preprocessing. The source pose
//! stays right handed even when a mirrored raster changes image handedness.

use glam::{DVec2, DVec3, UVec2, Vec2Swizzles};
use image::metadata::Orientation;
use pensieve_scene::camera::{CameraError, Distortion, Intrinsics};

#[derive(Clone, Copy, Debug)]
pub struct RasterMapping {
    source: Intrinsics,
    processed: Intrinsics,
    swap: bool,
    signs: DVec2,
    scale: DVec2,
}

impl RasterMapping {
    /// Output size is specified *after* EXIF orientation. None keeps that size.
    pub fn new(
        source: Intrinsics,
        orientation: Orientation,
        output: Option<[u32; 2]>,
    ) -> Result<Self, CameraError> {
        use Orientation::*;
        let (swap, signs) = match orientation {
            NoTransforms => (false, DVec2::ONE),
            FlipHorizontal => (false, DVec2::new(-1., 1.)),
            Rotate180 => (false, DVec2::NEG_ONE),
            FlipVertical => (false, DVec2::new(1., -1.)),
            Rotate90FlipH => (true, DVec2::ONE),
            Rotate90 => (true, DVec2::new(-1., 1.)),
            Rotate270FlipH => (true, DVec2::NEG_ONE),
            Rotate270 => (true, DVec2::new(1., -1.)),
        };
        let permute = |v: DVec2| if swap { v.yx() } else { v };
        let oriented = permute(source.size().as_dvec2());
        let size = output.map(UVec2::from).unwrap_or(oriented.as_uvec2());
        let scale = size.as_dvec2() / oriented;
        let center = reflect(permute(source.center()), signs, oriented) * scale;
        let focal = permute(source.focal()) * scale;
        // Brown-Conrady displacement is 2(q·v)v + |v|²q, q = (p2,p1).
        // q follows the same orthogonal transformation as normalized rays.
        let lens = match source.distortion() {
            Distortion::None => Distortion::None,
            Distortion::OpenCv { k1, k2, p1, p2 } => {
                let q = signs * permute(DVec2::new(p2, p1));
                Distortion::OpenCv {
                    k1,
                    k2,
                    p1: q.y,
                    p2: q.x,
                }
            }
        };
        let processed = Intrinsics::new(size, focal, center, lens)?;
        Ok(Self {
            source,
            processed,
            swap,
            signs,
            scale,
        })
    }

    pub fn source(&self) -> Intrinsics {
        self.source
    }

    pub fn processed(&self) -> Intrinsics {
        self.processed
    }

    fn permute(&self, v: DVec2) -> DVec2 {
        if self.swap { v.yx() } else { v }
    }

    /// Apply to the result of the original world-to-camera pose, then project
    /// with processed(). Reflections cannot be encoded in a rotation quaternion.
    pub fn camera_point(&self, point: DVec3) -> DVec3 {
        (self.signs * self.permute(point.truncate())).extend(point.z)
    }

    pub fn to_processed(&self, pixel: DVec2) -> DVec2 {
        let extent = self.permute(self.source.size().as_dvec2());
        reflect(self.permute(pixel), self.signs, extent) * self.scale
    }

    pub fn to_source(&self, pixel: DVec2) -> DVec2 {
        let extent = self.permute(self.source.size().as_dvec2());
        self.permute(reflect(pixel / self.scale, self.signs, extent))
    }

    /// Inverse nearest-neighbour lookup for an output pixel. Resolve exact
    /// ties toward the larger oriented index, *then* undo the reflection.
    pub fn source_index(&self, [x, y]: [u32; 2]) -> Option<[u32; 2]> {
        let [w, h] = self.processed.size().to_array();
        if x >= w || y >= h {
            return None;
        }
        let [a, b] = self.source.size().to_array();
        let (u, v) = if self.swap { (b, a) } else { (a, b) };
        let i = nearest(x, u, w, self.signs.x);
        let j = nearest(y, v, h, self.signs.y);
        Some(if self.swap { [j, i] } else { [i, j] })
    }
}

fn reflect(pixel: DVec2, signs: DVec2, extent: DVec2) -> DVec2 {
    DVec2::select(signs.cmplt(DVec2::ZERO), extent - pixel, pixel)
}

fn nearest(index: u32, input: u32, output: u32, sign: f64) -> u32 {
    // floor((i + 1/2) * input / output), without rounding at ties.
    let i =
        ((u64::from(index) * u64::from(input) + u64::from(input / 2)) / u64::from(output)) as u32;
    if sign < 0.0 { input - 1 - i } else { i }
}
