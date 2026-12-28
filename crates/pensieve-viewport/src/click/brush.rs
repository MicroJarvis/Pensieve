//! A closed disk swept along an open polyline. Only the footprint is
//! clipped: clamping individual samples would invent segments along an edge.
use super::PixelViewport;
use glam::DVec2;

#[derive(Clone, Debug, PartialEq)]
pub struct PixelBrush {
    path: Vec<DVec2>,
    radius: f64,
    size: [u32; 2],
}

impl PixelViewport {
    /// Logical screen points and radius, relative to the same framebuffer
    /// origin as pixel(). Retain sub-pixel positions through the entire sweep.
    pub fn brush(self, path: &[[f32; 2]], radius: f32) -> Option<PixelBrush> {
        let (origin, _) = self.physical_bounds()?;
        if path.is_empty()
            || !radius.is_finite()
            || radius <= 0.
            || path.iter().flatten().any(|p| !p.is_finite())
        {
            return None;
        }
        // Like physical(), also round-trip exact pixel centers. In particular
        // (origin + n + 0.5) / DPI can lose a few ulps at fractional DPI.
        let physical = |v: f32| {
            let x = self.physical(v);
            let center = x.floor() + 0.5;
            if v == center as f32 / self.pixels_per_point {
                center
            } else {
                x
            }
        };
        let brush = PixelBrush {
            size: self.size,
            radius: physical(radius),
            path: path
                .iter()
                .map(|&[x, y]| DVec2::new(physical(x) - origin[0], physical(y) - origin[1]))
                .collect(),
        };
        let intersects = brush.segments().any(|(a, b)| brush.intersects(a, b));
        intersects.then_some(brush)
    }
}

impl PixelBrush {
    pub fn size(&self) -> [u32; 2] {
        self.size
    }

    pub fn radius(&self) -> f64 {
        self.radius
    }

    fn segments(&self) -> impl Iterator<Item = (DVec2, DVec2)> + '_ {
        // The first sample contributes a disk even in a one-sample gesture.
        std::iter::once(self.path[0])
            .chain(self.path.iter().copied())
            .zip(self.path.iter().copied())
    }

    /// Test a continuous projected center, including tangencies and both caps.
    pub fn contains(&self, pixel: [f64; 2]) -> bool {
        let p = DVec2::from(pixel);
        p.cmpge(DVec2::ZERO).all()
            && p.cmplt(self.extent()).all()
            && self
                .segments()
                .any(|(a, b)| distance_test(a, b, p, self.radius, true))
    }

    fn extent(&self) -> DVec2 {
        DVec2::new(self.size[0].into(), self.size[1].into())
    }

    fn intersects(&self, a: DVec2, b: DVec2) -> bool {
        let max = self.extent();
        // For disjoint segments the minimum distance occurs at an endpoint
        // of either segment. Also test crossings through opposite sides.
        let mut enter: f64 = 0.;
        let mut exit: f64 = 1.;
        for axis in 0..2 {
            let delta = b[axis] - a[axis];
            if delta == 0. {
                if a[axis] < 0. || a[axis] > max[axis] {
                    exit = -1.;
                }
            } else {
                let lo = -a[axis] / delta;
                let hi = (max[axis] - a[axis]) / delta;
                enter = enter.max(lo.min(hi));
                exit = exit.min(lo.max(hi));
            }
        }
        if enter <= exit {
            return true;
        }
        let r2 = self.radius * self.radius;
        for p in [a, b] {
            let q = p.clamp(DVec2::ZERO, max);
            let d2 = p.distance_squared(q);
            if d2 < r2 || (d2 == r2 && q.cmplt(max).all()) {
                return true;
            }
        }
        [
            DVec2::ZERO,
            DVec2::new(max.x, 0.),
            DVec2::new(0., max.y),
            max,
        ]
        .into_iter()
        .any(|p| distance_test(a, b, p, self.radius, p == DVec2::ZERO))
    }
}

// Compare squared distances without dividing or normalizing. This preserves
// exact tangencies for collinear subdivisions and handles coincident samples.
fn distance_test(a: DVec2, b: DVec2, p: DVec2, r: f64, inclusive: bool) -> bool {
    let d = b - a;
    let (lhs, rhs) = if (p - a).dot(d) <= 0. {
        (p.distance_squared(a), r * r)
    } else if (p - b).dot(d) >= 0. {
        (p.distance_squared(b), r * r)
    } else {
        // Anchor at the nearer cap. For very long crossings, subtracting
        // an enormous endpoint from p could erase the entire viewport.
        let cross = if a.abs().min(b.abs()).max_element() > 1e12 {
            d.perp_dot(p) + a.perp_dot(b)
        } else if p.distance_squared(a) < p.distance_squared(b) {
            d.perp_dot(p - a)
        } else {
            d.perp_dot(p - b)
        };
        (cross.powi(2), r * r * d.length_squared())
    };
    lhs < rhs || (inclusive && lhs == rhs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_footprint_without_clamping_the_path() {
        let view = PixelViewport {
            min: [0.; 2],
            max: [100.; 2],
            size: [100; 2],
            pixels_per_point: 1.,
        };
        for path in [
            &[[-10., 1.], [1., -10.]],
            &[[-1., 20.], [-1., 80.]],
            &[[101., 0.], [101., 90.]],
        ] {
            assert!(view.brush(path, 0.75).is_none());
        }
        assert!(view.brush(&[[101., 10.]], 1.).is_none());
        assert!(view.brush(&[[-1., 10.]], 1.).unwrap().contains([0., 10.]));
        let path = [[5., 10.], [-30., 10.], [-30., 90.], [5., 90.]];
        let sweep = view.brush(&path, 2.).unwrap();
        assert!(!sweep.contains([0., 50.]));
        assert!(sweep.contains([7., 10.]));
        assert!(!sweep.contains([7.001, 10.]));
        let diagonal = view.brush(&[[-20., -20.], [120., 120.]], 0.1).unwrap();
        assert!(diagonal.contains([50.25, 50.25]));
        assert!(!diagonal.contains([50.25, 50.5]));
        let huge = view.brush(&[[-1e20, -1e20], [1e20, 1e20]], 0.1).unwrap();
        assert!(huge.contains([50.25, 50.25]));
        assert!(!huge.contains([50.25, 50.5]));
    }
}
