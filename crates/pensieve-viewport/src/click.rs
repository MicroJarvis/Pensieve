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
/// a degenerate or fully outside drag and has an empty selection operand.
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

    pub fn pixel(self, pointer: [f32; 2]) -> Option<[u32; 2]> {
        let (origin, max) = self.physical_bounds()?;
        let scale = f64::from(self.pixels_per_point);
        let axis = |i: usize| {
            let p = f64::from(pointer[i]);
            if !p.is_finite() || p < f64::from(self.min[i]) || p >= f64::from(self.max[i]) {
                return None;
            }
            let screen = (p * scale).floor();
            let pixel = screen - origin[i];
            (pixel >= 0. && screen < max[i]).then_some(pixel as u32)
        };
        Some([axis(0)?, axis(1)?])
    }

    /// Normalize a drag in logical screen coordinates and clip it to the
    /// physical framebuffer. Pixel cells touched by either endpoint are part
    /// of the half-open result. A zero-area drag returns an empty rectangle.
    pub fn rectangle(self, first: [f32; 2], second: [f32; 2]) -> Option<PixelRect> {
        let (origin, _) = self.physical_bounds()?;
        if !first.iter().chain(second.iter()).all(|v| v.is_finite()) {
            return None;
        }
        let scale = f64::from(self.pixels_per_point);
        let physical = |p: f32| {
            let x = f64::from(p) * scale;
            let edge = x.round() as f32;
            if p == edge / self.pixels_per_point {
                f64::from(edge)
            } else {
                x.floor()
            }
        };
        let a = [
            physical(first[0]) - origin[0],
            physical(first[1]) - origin[1],
        ];
        let b = [
            physical(second[0]) - origin[0],
            physical(second[1]) - origin[1],
        ];
        let lo = [a[0].min(b[0]), a[1].min(b[1])];
        let hi = [a[0].max(b[0]), a[1].max(b[1])];
        let extent = [f64::from(self.size[0]), f64::from(self.size[1])];
        if lo == hi || lo[0] >= extent[0] || lo[1] >= extent[1] || hi[0] <= 0. || hi[1] <= 0. {
            return Some(PixelRect::EMPTY);
        }
        let start = [lo[0].floor().max(0.) as u32, lo[1].floor().max(0.) as u32];
        let end = [
            hi[0].ceil().min(extent[0]).max(0.) as u32,
            hi[1].ceil().min(extent[1]).max(0.) as u32,
        ];
        (end[0] > start[0] && end[1] > start[1])
            .then_some(PixelRect {
                origin: start,
                extent: [end[0] - start[0], end[1] - start[1]],
            })
            .or(Some(PixelRect::EMPTY))
    }
}

#[test]
fn physical_edges_and_fractional_dpi_are_half_open() {
    for scale in [1., 1.5, 2., 2.5] {
        for [w, h] in [[257, 129], [537, 295]] {
            let logical = |x: f32, y: f32| [(331. + x) / scale, (97. + y) / scale];
            let view = PixelViewport {
                min: logical(0., 0.),
                max: logical(w as f32, h as f32),
                pixels_per_point: scale,
                size: [w, h],
            };
            for x in 0..w {
                let p = logical(x as f32 + 0.5, 0.5);
                assert_eq!(view.pixel(p), Some([x, 0]));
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
