use brush_dataset::scene::SceneBatch;
use brush_render::{AlphaMode, camera::Camera};
use glam::Vec2;
pub(super) const SIDE: u32 = 32;

pub(super) fn camera() -> Camera {
    Camera {
        fov_x: 1.,
        fov_y: 1.,
        center_uv: Vec2::splat(0.5),
        ..Default::default()
    }
}

pub(super) fn target() -> SceneBatch {
    let mut pixels = [[0i32; SIDE as usize]; SIDE as usize];
    for (y, row) in pixels.iter_mut().enumerate() {
        for (x, pixel) in row.iter_mut().enumerate() {
            *pixel = i32::from_le_bytes([(x * 8) as u8, (y * 8) as u8, 64, 255]);
        }
    }
    SceneBatch {
        img_packed: pixels.into(),
        has_alpha: false,
        alpha_mode: AlphaMode::Transparent,
        camera: camera(),
    }
}
