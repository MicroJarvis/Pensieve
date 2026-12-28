//! Logical coordinates of a pixel-aligned, one-to-one framebuffer image.
//! The right and bottom edges belong to the surrounding UI.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PixelViewport {
    pub min: [f32; 2],
    pub max: [f32; 2],
    pub pixels_per_point: f32,
    pub size: [u32; 2],
}

impl PixelViewport {
    pub fn pixel(self, pointer: [f32; 2]) -> Option<[u32; 2]> {
        let scale = self.pixels_per_point;
        if !scale.is_finite() || scale <= 0. {
            return None;
        }
        let axis = |i: usize| {
            let (lo, hi, p) = (self.min[i], self.max[i], pointer[i]);
            let n = self.size[i];
            if !(lo <= p && p < hi) || !p.is_finite() || n == 0 {
                return None;
            }
            // Round the aligned image edges in screen space, before subtracting
            // the origin. A stale pre-resize rectangle is not a valid image.
            let origin = (lo * scale).round();
            if (hi * scale).round() - origin != n as f32 {
                return None;
            }
            // A physical boundary divided by a fractional DPI may round down
            // in f32. Compare against its representable logical coordinate.
            let x = f64::from(p) * f64::from(scale);
            let edge = x.round() as f32;
            let screen = if p == edge / scale {
                edge
            } else {
                x.floor() as f32
            };
            let pixel = screen - origin;
            (0. <= pixel && pixel < n as f32).then_some(pixel as u32)
        };
        Some([axis(0)?, axis(1)?])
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
