//! Complete allowlist for the local #128 fixture. No user paths or external
//! models. Verify the *borrowed bytes we upload*, even for a custom HostBatch.
use super::*;
use glam::{DQuat, DVec3};
use pensieve_scene::camera::{ClipPlanes, Intrinsics, Pose};

pub(super) const SIDE: usize = 32;
pub(super) const IDS: [u64; 4] = [41, 93, 17, 3];
pub(super) const STEPS: u32 = 8;
pub(super) const SEED: u64 = 128;

pub(super) fn config() -> TrainConfig {
    TrainConfig {
        total_train_iters: STEPS,
        lpips_loss_weight: 0.0,
        mean_noise_weight: 0.,
        background_noise_strength: 0.,
        background_color: vec![0.; 3],
        match_alpha_weight: 0.,
        ssim_weight: 0.,
        min_scale_factor: 0.,
        ..Default::default()
    }
}

pub(super) fn points() -> Vec<f32> {
    vec![
        -0.44, -0.37, 2., 0.38, -0.31, 2.17, -0.32, 0.41, 1.89, 0.41, 0.36, 2.09,
    ]
}

pub(super) fn model() -> PackedGaussians {
    // An anisotropic SH1 asset exercises rotation, DC and higher-band rates.
    PackedGaussians::try_from(SplatFields {
        positions: points(),
        rotations_wxyz: [1., 0., 0., 0.].repeat(4),
        log_scales: [-1.9, -2.25, -2.05].repeat(4),
        sh: [0.45, -0.2, 0.3, 0., 0., 0., 0., 0., 0., 0., 0., 0.].repeat(4),
        opacity_logits: vec![0.5; 4],
        sh_count: 4,
    })
    .expect("fixed model layout")
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Target {
    Base,
    HiddenWhite,
    VisibleWhite,
}

pub(super) fn pixel(id: u64, x: usize, y: usize, target: Target) -> [u8; 4] {
    let active = x + y / 4 >= 19;
    let alpha = if active { 255 } else { 0 };
    match (target, active) {
        (Target::HiddenWhite, false) | (Target::VisibleWhite, true) => [255, 255, 255, alpha],
        _ => [id as u8, (2 * x + y) as u8, (y + 9) as u8, alpha],
    }
}

fn camera(id: u64) -> Camera {
    Camera {
        intrinsics: Intrinsics::from_colmap([32, 32].into(), "PINHOLE", &[29., 31., 16., 16.])
            .unwrap(),
        pose: Pose::new(DQuat::IDENTITY, DVec3::new(id as f64 / 1024., 0., 0.)).unwrap(),
        clip: ClipPlanes::new(0.1, 10.).unwrap(),
    }
}

pub(super) fn unpack(
    sample: TrainingSample,
    batch: &dyn HostBatch<Camera>,
) -> Result<(RenderCamera, TensorData), StepError> {
    let id = sample.0;
    let view = batch.camera();
    let bytes = batch.rgba();
    if !IDS.contains(&id)
        || !batch.masked()
        || !batch.has_alpha()
        || view != camera(id)
        || bytes.len() != 4 * SIDE * SIDE
        || ![Target::Base, Target::HiddenWhite, Target::VisibleWhite]
            .into_iter()
            .any(|target| {
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .enumerate()
                    .all(|(i, rgba)| *rgba == pixel(id, i % SIDE, i / SIDE, target))
            })
    {
        return Err(StepError::InvalidBatch);
    }
    let converted = RenderCamera::try_from(view).map_err(|_| StepError::InvalidBatch)?;
    let pixels: Vec<i32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(i32::from_le_bytes)
        .collect();
    Ok((converted, TensorData::new(pixels, [SIDE, SIDE])))
}
