//! Logical coordinates of a pixel-aligned, one-to-one framebuffer image.
//! The right and bottom edges belong to the surrounding UI.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PixelViewport {
    pub min: [f32; 2],
    pub max: [f32; 2],
    pub pixels_per_point: f32,
    pub size: [u32; 2],
}

/// A normalized, half-open rectangle in physical framebuffer pixels.
/// `origin + extent` is clipped to the viewport size. Zero extent represents
/// a degenerate or fully outside drag and must never be replayed as a miss.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PixelRect {
    pub origin: [u32; 2],
    pub extent: [u32; 2],
}

impl PixelRect {
    pub const EMPTY: Self = Self {
        origin: [0, 0],
        extent: [0, 0],
    };

    pub fn is_empty(self) -> bool {
        self.extent[0] == 0 || self.extent[1] == 0
    }

    pub fn end(self) -> [u32; 2] {
        [
            self.origin[0].saturating_add(self.extent[0]),
            self.origin[1].saturating_add(self.extent[1]),
        ]
    }
}

impl PixelViewport {
    fn physical_bounds(self) -> Option<([f64; 2], [f64; 2])> {
        let scale = f64::from(self.pixels_per_point);
        if !scale.is_finite() || scale <= 0. || self.size.contains(&0) {
            return None;
        }
        let min = [
            (f64::from(self.min[0]) * scale).round(),
            (f64::from(self.min[1]) * scale).round(),
        ];
        let max = [
            (f64::from(self.max[0]) * scale).round(),
            (f64::from(self.max[1]) * scale).round(),
        ];
        (max[0] - min[0] == f64::from(self.size[0]) && max[1] - min[1] == f64::from(self.size[1]))
            .then_some((min, max))
    }

    // A logical f32 at an exact grid edge can round either way when
    // multiplied back by fractional DPI. Preserve all other fractions.
    fn physical(self, p: f32) -> f64 {
        let x = f64::from(p) * f64::from(self.pixels_per_point);
        let edge = x.round() as f32;
        if p == edge / self.pixels_per_point {
            f64::from(edge)
        } else {
            x
        }
    }

    pub fn pixel(self, pointer: [f32; 2]) -> Option<[u32; 2]> {
        let (origin, max) = self.physical_bounds()?;
        let axis = |i: usize| {
            let p = f64::from(pointer[i]);
            if !p.is_finite() || p < f64::from(self.min[i]) || p >= f64::from(self.max[i]) {
                return None;
            }
            let screen = self.physical(pointer[i]).floor();
            let pixel = screen - origin[i];
            (pixel >= 0. && screen < max[i]).then_some(pixel as u32)
        };
        Some([axis(0)?, axis(1)?])
    }

    /// Cover every pixel cell intersecting the clipped half-open drag.
    /// Exact upper edges are exclusive. Empty intersections are not clicks.
    pub fn rectangle(self, first: [f32; 2], second: [f32; 2]) -> Option<PixelRect> {
        let (origin, max) = self.physical_bounds()?;
        if !first.iter().chain(&second).all(|v| v.is_finite()) {
            return None;
        }
        let mut rect = PixelRect::EMPTY;
        for i in 0..2 {
            let a = self.physical(first[i]);
            let b = self.physical(second[i]);
            let lo = a.min(b).max(origin[i]);
            let hi = a.max(b).min(max[i]);
            if lo >= hi {
                return Some(PixelRect::EMPTY);
            }
            rect.origin[i] = (lo.floor() - origin[i]) as u32;
            rect.extent[i] = (hi.ceil() - lo.floor()) as u32;
        }
        Some(rect)
    }
}

#[test]
fn physical_edges_and_fractional_dpi_are_half_open() {
    for scale in [1., 1.25, 1.5, 2., 2.5] {
        for [w, h] in [[257, 129], [537, 295]] {
            let logical = |x: f32, y: f32| [(331. + x) / scale, (97. + y) / scale];
            let view = PixelViewport {
                min: logical(0., 0.),
                max: logical(w as f32, h as f32),
                pixels_per_point: scale,
                size: [w, h],
            };
            assert_eq!(view.pixel(view.min), Some([0, 0]));
            for x in 0..w {
                let p = logical(x as f32, 0.);
                assert_eq!(view.pixel(p), Some([x, 0]));
                assert_eq!(
                    view.pixel([p[0].next_down(), p[1]]),
                    x.checked_sub(1).map(|i| [i, 0])
                );
            }
            for y in 0..h {
                assert_eq!(
                    view.pixel(logical(w as f32 - 0.5, y as f32 + 0.5)),
                    Some([w - 1, y])
                );
            }
            for p in [
                logical(w as f32, 0.),
                logical(0., h as f32),
                logical(0., -0.01),
                [f32::NAN, 0.],
                [view.min[0], f32::INFINITY],
            ] {
                assert_eq!(view.pixel(p), None);
            }
            for bad in [0., -1., f32::NAN, f32::INFINITY] {
                assert_eq!(
                    PixelViewport {
                        pixels_per_point: bad,
                        ..view
                    }
                    .pixel(view.min),
                    None
                );
            }
            assert_eq!(
                PixelViewport {
                    size: [w - 1, h],
                    ..view
                }
                .pixel(view.min),
                None
            );
        }
    }
}

#[test]
fn rectangles_are_direction_independent_offset_aware_and_clipped() {
    let scale = 2.5;
    let view = PixelViewport {
        min: [125.2, 77.6],
        max: [125.2 + 13. * 0.4, 77.6 + 9. * 0.4],
        pixels_per_point: scale,
        size: [13, 9],
    };
    let a = [(313. + 1.) / scale, (194. + 2.) / scale];
    let b = [(313. + 8.) / scale, (194. + 7.) / scale];
    let expected = PixelRect {
        origin: [1, 2],
        extent: [7, 5],
    };
    for (first, second) in [(a, b), ([b[0], a[1]], [a[0], b[1]]), (b, a)] {
        assert_eq!(view.rectangle(first, second), Some(expected));
    }
    assert_eq!(
        view.rectangle([view.min[0] - 10., view.min[1] - 10.], b),
        Some(PixelRect {
            origin: [0, 0],
            extent: [8, 7],
        })
    );
    assert_eq!(
        view.rectangle(
            [view.max[0] + 1., view.max[1] + 1.],
            [view.max[0] + 2., view.max[1] + 2.]
        ),
        Some(PixelRect::EMPTY)
    );
    assert_eq!(view.rectangle(a, a), Some(PixelRect::EMPTY));
}

#[test]
fn fractional_cells_and_exact_edges_in_all_directions() {
    for scale in [1., 1.25, 1.5, 2., 2.5] {
        let pos = |x: f32, y: f32| [(331. + x) / scale, (97. + y) / scale];
        let view = PixelViewport {
            min: pos(0., 0.),
            max: pos(257., 129.),
            pixels_per_point: scale,
            size: [257, 129],
        };
        for (a, b, origin, extent) in [
            (pos(10.2, 20.2), pos(15.9, 25.9), [10, 20], [6, 6]),
            (pos(10.2, 20.2), pos(10.8, 20.8), [10, 20], [1, 1]),
            (pos(10., 20.), pos(15., 25.), [10, 20], [5, 5]),
            (pos(-3., -5.), pos(257., 129.), [0, 0], [257, 129]),
            (pos(256.1, 128.5), pos(300., 140.), [256, 128], [1, 1]),
            (pos(2.2, 1.), pos(2.2, 4.), [0, 0], [0, 0]),
            (pos(1., 1.3), pos(4., 1.3), [0, 0], [0, 0]),
            (pos(-4., 3.), pos(0., 4.), [0, 0], [0, 0]),
        ] {
            let c = [a[0], b[1]];
            let d = [b[0], a[1]];
            for (p, q) in [(a, b), (b, a), (c, d), (d, c)] {
                assert_eq!(view.rectangle(p, q), Some(PixelRect { origin, extent }));
            }
        }
        assert!(view.rectangle(view.min, [f32::NAN, 1.]).is_none());
    }
}
