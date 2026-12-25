//! One fixture and training path for #105 and #106. Private to the two tests.
use super::synthetic::{camera, target};
use brush_cube::{CubeDevice, CubeTensor};
use brush_render::{
    Splats, TextureMode, bounding_box::BoundingBox, burn_glue::resolve_to_cube_float,
    camera::Camera, gaussian_splats::SplatRenderMode, render_splats,
};
use brush_train::{config::TrainConfig, train::SplatTrainer};
use glam::{Quat, Vec3, uvec2};
use pollster::block_on;
pub(super) const N: usize = 1_000_000;
pub(super) const SEED: u64 = 105;
pub(super) const SECOND: u64 = 1_000_000_000;
pub(super) const DRAG: u64 = 20 * SECOND;
pub(super) const RELEASE: u64 = 50 * SECOND;
pub(super) const END: u64 = 70 * SECOND;

pub(super) fn model(device: &CubeDevice) -> Splats {
    // Stratified square with seeded depth and nonzero directional coefficients.
    let mut state = SEED as u32;
    let mut random = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as f32 / 16777216.0
    };
    let mut xyz = Vec::with_capacity(N * 3);
    let mut sh = Vec::with_capacity(N * 48);
    for i in 0..N {
        let x = (i % 1000) as f32 * 0.002 - 0.999;
        let y = (i / 1000) as f32 * 0.002 - 0.999;
        xyz.extend([x, y, 1.8 + random() * 0.4]);
        sh.extend([x, y, 0.5]);
        sh.extend([0.02 * random(); 45]);
    }
    let mut m = Splats::from_raw(
        xyz,
        [1., 0., 0., 0.].repeat(N),
        vec![-6.5; 3 * N],
        sh,
        vec![-1.5; N],
        SplatRenderMode::Default,
        &device.clone().into(),
    );
    m.transforms = m.transforms.map(|v| v.autodiff().require_grad());
    m.sh_coeffs = m.sh_coeffs.map(|v| v.autodiff().require_grad());
    m.raw_opacities = m.raw_opacities.map(|v| v.autodiff().require_grad());
    m
}

fn orbit(yaw: f32) -> Camera {
    let rotation = Quat::from_rotation_y(yaw);
    let pivot = Vec3::new(0., 0., 2.);
    Camera {
        rotation,
        position: pivot - rotation * pivot,
        fov_x: 2. * ((0.5_f64).tan() * 16. / 9.).atan(),
        ..camera()
    }
}

pub(super) fn packed(model: &Splats, device: &CubeDevice, yaw: f32) -> (CubeTensor, u32, u32) {
    // Drop only autodiff metadata on a shallow view of the current optimizer output.
    let mut view = model.clone();
    view.transforms = view.transforms.map(|v| v.inner());
    view.sh_coeffs = view.sh_coeffs.map(|v| v.inner());
    view.raw_opacities = view.raw_opacities.map(|v| v.inner());
    let size = uvec2(1920, 1080);
    let (image, aux) = block_on(render_splats(
        view,
        &orbit(yaw),
        size,
        Vec3::ZERO,
        None,
        TextureMode::Packed,
    ));
    let image = resolve_to_cube_float(image);
    assert_eq!(image.device, *device);
    assert_eq!(image.client.service_id(), device.client().service_id());
    assert_eq!(
        image.handle.size_in_used(),
        size.element_product() as u64 * 4
    );
    assert_eq!(aux.img_size, size);
    assert!(aux.num_visible > 0 && aux.num_intersections > 0);
    block_on(image.client.sync_buffers([&image.handle])).unwrap();
    (image, aux.num_visible, aux.num_intersections)
}

pub(super) fn train(
    trainer: &mut SplatTrainer,
    m: Splats,
    device: &CubeDevice,
) -> (Splats, u32, f32) {
    let (next, stats) = block_on(trainer.step(target(), m));
    assert_eq!(stats.loss.device(), device.clone().into());
    let loss: f32 = stats.loss.try_into_scalar().unwrap();
    assert!(loss.is_finite() && stats.num_visible > 0);
    // Force lazy optimizer updates, including parameters not needed for the loss.
    let params = [
        resolve_to_cube_float(next.transforms.val().inner()),
        resolve_to_cube_float(next.sh_coeffs.val().inner()),
        resolve_to_cube_float(next.raw_opacities.val().inner()),
    ];
    for t in &params {
        assert_eq!(t.device, *device);
        assert_eq!(t.client.service_id(), device.client().service_id());
    }
    block_on(
        device
            .client()
            .sync_buffers(params.iter().map(|t| &t.handle)),
    )
    .unwrap();
    (next, stats.num_visible, loss)
}

#[derive(Clone, Copy)]
pub(super) struct Pose {
    pub(super) input: u64,
    pub(super) yaw: f32,
}

pub(super) fn trajectory(browse: bool) -> impl Iterator<Item = Pose> {
    // 5 ms ticks with a gap inside each second for interleaving training.
    (if browse { -4000..10000 } else { 0..6000 })
        .filter(|i| !(80..100).contains(&(i32::rem_euclid(*i, 200))))
        .map(|i| Pose {
            input: (i + 4000) as u64 * 5_000_000,
            yaw: 0.55 * (i as f32 * std::f32::consts::TAU / 1200.).sin(),
        })
}

pub(super) fn trainer(splats: &Splats) -> SplatTrainer {
    SplatTrainer::new_seeded(
        &TrainConfig {
            total_train_iters: 30_000,
            lpips_loss_weight: 0.0,
            background_noise_strength: 0.,
            mean_noise_weight: 0.,
            ssim_weight: 0.,
            ..Default::default()
        },
        &splats.device(),
        BoundingBox::from_min_max(Vec3::new(-1., -1., 1.8), Vec3::new(1., 1., 2.2)),
        SEED,
    )
}
