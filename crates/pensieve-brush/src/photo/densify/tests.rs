use super::*;

#[test]
fn densification_config_validation_and_schedules() {
    let default_cfg = DensificationConfig::default();
    default_cfg.validate().unwrap();
    assert!((default_cfg.ssim_weight - 0.2).abs() < 1e-6);
    assert!(!default_cfg.should_refine(1));
    assert!(!default_cfg.should_refine(99));
    assert!(default_cfg.should_refine(100));
    assert!(!default_cfg.should_refine(150));
    assert!(default_cfg.should_refine(200));
    assert!(default_cfg.should_refine(15_000));
    assert!(!default_cfg.should_refine(15_100));

    // Opacity reset only runs mid-training with >= 500 steps remaining before refine_stop.
    assert!(default_cfg.should_reset_opacity(3_000));
    assert!(default_cfg.should_reset_opacity(12_000));
    assert!(!default_cfg.should_reset_opacity(15_000));

    let short = DensificationConfig::for_total_steps(80);
    short.validate().unwrap();
    assert_eq!(short.refine_start, 20);
    assert_eq!(short.refine_every, 20);
    assert_eq!(short.refine_stop, 60);
    assert_eq!(short.opacity_reset_every, 0);
    assert!(short.should_refine(20));
    assert!(short.should_refine(40));
    assert!(short.should_refine(60));
    assert!(!short.should_refine(80));

    let smoke = DensificationConfig::for_total_steps(8);
    smoke.validate().unwrap();
    assert!(!smoke.should_refine(8));

    let disabled = DensificationConfig::disabled();
    disabled.validate().unwrap();
    assert!(!disabled.should_refine(100));

    // Reject invalid settings.
    for mut bad in [
        DensificationConfig {
            ssim_weight: -0.1,
            ..default_cfg
        },
        DensificationConfig {
            ssim_weight: 1.5,
            ..default_cfg
        },
        DensificationConfig {
            ssim_weight: f32::NAN,
            ..default_cfg
        },
        DensificationConfig {
            refine_every: 0,
            ..default_cfg
        },
        DensificationConfig {
            refine_start: 200,
            refine_stop: 100,
            ..default_cfg
        },
        DensificationConfig {
            max_splats: 0,
            ..default_cfg
        },
        DensificationConfig {
            min_splats: 0,
            ..default_cfg
        },
        DensificationConfig {
            prune_opacity_threshold: 1.0,
            ..default_cfg
        },
    ] {
        assert!(bad.validate().is_err(), "expected error for {bad:?}");
        bad.enabled = false;
        if bad.ssim_weight.is_finite() && (0.0..=1.0).contains(&bad.ssim_weight) {
            assert!(bad.validate().is_ok());
        }
    }
}

#[cfg(target_os = "macos")]
mod metal {
    use super::*;
    use crate::{BrushViewer, PhotoTrainer, RenderCamera, SplatFields};
    use brush_loss::{ImageLossConfig, image_loss_eval, psnr};
    use brush_render::{TextureMode, render_splats};
    use glam::Quat;
    use image::{Rgb, RgbImage};
    use pensieve_engine::{LearningRates, checkpoint::Binding, retrain::Schedule};
    use pensieve_gpu::Source as GpuSource;
    use pensieve_reconstruction::{
        Calibration, Camera as Sensor, CameraId, Frame, Image, ImageId, Manifest, Raster,
        Reconstruction, Scale, ScalePolicy, Source as ReconstructionSource,
        VERSION as RECON_VERSION, WorldFrame, WorldToCamera,
    };
    use pensieve_scene::camera::ClipPlanes;

    fn run_in_child(test_name: &str, env_var: &str, body: impl FnOnce()) {
        if std::env::var_os(env_var).is_none() {
            let full = concat!(module_path!(), "::");
            let suffix = full.split_once("::").unwrap().1;
            let exact = format!("{suffix}{test_name}");
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", &exact, "--nocapture"])
                .env(env_var, "1")
                .status()
                .unwrap();
            assert!(status.success(), "{exact} child failed with {status}");
            return;
        }
        body();
    }

    fn open_metal() -> (Gpu, BrushViewer) {
        let source = block_on(GpuSource::request(wgpu::Backends::METAL)).unwrap();
        let gpu = Gpu::register(block_on(source.open()).unwrap()).unwrap();
        let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
        drop(preview);
        (gpu, brush)
    }

    fn assert_four_ledgers_zero(gpu: &Gpu) {
        gpu.handles().wait(None).unwrap();
        let host = gpu.asset_store().cpu_ledger().snapshot();
        let dev = gpu.ledger().snapshot();
        assert_eq!(
            (host.active, host.reserved, dev.active, dev.reserved),
            (0, 0, 0, 0),
            "Host/GPU four-ledger did not drain: host={host:?} gpu={dev:?}"
        );
    }

    fn make_textured_views(side: u32, translations: &[[f64; 3]]) -> (tempfile::TempDir, Vec<View>) {
        let dir = tempfile::tempdir().unwrap();
        let focal = f64::from(side) * 1.1;
        let mut manifest = Manifest {
            version: RECON_VERSION,
            source: ReconstructionSource::External("pensieve-synthetic".into()),
            source_version: "ssim-densify-test".into(),
            world_frame: WorldFrame::RightHandedXRightYDownZForward,
            scale: Scale::Unknown,
            cameras: vec![Sensor {
                id: CameraId(1),
                calibration: Calibration {
                    width: side,
                    height: side,
                    model: "PINHOLE".into(),
                    parameters: vec![focal, focal, f64::from(side) / 2.0, f64::from(side) / 2.0],
                },
            }],
            images: vec![],
            frames: vec![],
            points: vec![],
        };
        for (idx, &t) in translations.iter().enumerate() {
            let id = (idx + 1) as u64;
            let filename = format!("view_{id}.png");
            // Project each pixel ray onto the 3D plane z = 2.0 so multi-view
            // camera translations are 100% 3D-geometrically consistent.
            let img = RgbImage::from_fn(side, side, |x, y| {
                let u = (x as f64 + 0.5 - f64::from(side) / 2.0) / focal;
                let v = (y as f64 + 0.5 - f64::from(side) / 2.0) / focal;
                let depth = 2.0 + t[2];
                let wx = (u * depth - t[0]) as f32;
                let wy = (v * depth - t[1]) as f32;
                let r2 = wx * wx + wy * wy;
                if r2 > 0.32 {
                    Rgb([0, 0, 0])
                } else {
                    // 4x4 high-contrast colored tiles on the 3D plane.
                    let gx = ((wx + 0.6) * 5.0).floor() as i32;
                    let gy = ((wy + 0.6) * 5.0).floor() as i32;
                    let checker = (gx + gy).rem_euclid(2) == 0;
                    if wx < 0.0 && wy < 0.0 {
                        if checker {
                            Rgb([235, 55, 45])
                        } else {
                            Rgb([130, 35, 190])
                        }
                    } else if wx >= 0.0 && wy < 0.0 {
                        if checker {
                            Rgb([45, 225, 70])
                        } else {
                            Rgb([230, 175, 40])
                        }
                    } else if wx < 0.0 && wy >= 0.0 {
                        if checker {
                            Rgb([50, 110, 240])
                        } else {
                            Rgb([40, 215, 210])
                        }
                    } else if checker {
                        Rgb([240, 235, 70])
                    } else {
                        Rgb([230, 75, 165])
                    }
                }
            });
            img.save(dir.path().join(&filename)).unwrap();
            manifest.images.push(Image {
                id: ImageId(id),
                original: Raster {
                    path: filename,
                    width: side,
                    height: side,
                },
                mask: None,
                keypoints: vec![],
            });
            manifest.frames.push(Frame {
                image_id: ImageId(id),
                camera_id: CameraId(1),
                world_to_camera: WorldToCamera {
                    rotation_wxyz: [1.0, 0.0, 0.0, 0.0],
                    translation: t,
                },
            });
        }
        let recon = Reconstruction::new(manifest, dir.path(), ScalePolicy::AllowUnknown).unwrap();
        let views = pensieve_io::dataset::synthetic_views(
            &recon,
            dir.path(),
            ClipPlanes::new(0.1, 20.0).unwrap(),
        )
        .unwrap();
        (dir, views)
    }

    fn eval_psnr_and_ssim(trainer: &PhotoTrainer, view: &View) -> (f32, f32) {
        let scene = view.camera();
        let camera = RenderCamera::try_from(scene).unwrap();
        let size = scene.intrinsics.size();
        let mut eval_model = trainer.model.clone();
        eval_model.transforms = eval_model.transforms.map(|v| v.inner());
        eval_model.sh_coeffs = eval_model.sh_coeffs.map(|v| v.inner());
        eval_model.raw_opacities = eval_model.raw_opacities.map(|v| v.inner());
        let (pred_rgba, _) = block_on(render_splats(
            eval_model,
            &camera.raw,
            size,
            Vec3::ZERO,
            None,
            TextureMode::Float,
        ));
        let pred_rgb = pred_rgba.slice(s![.., .., 0..3]);
        let rgb = view.decode().unwrap().into_rgb8().into_raw();
        let w = size.x as usize;
        let h = size.y as usize;
        let packed: Vec<i32> = rgb
            .as_chunks::<3>()
            .0
            .iter()
            .map(|&[r, g, b]| i32::from_le_bytes([r, g, b, 255]))
            .collect();
        let gt_packed =
            Tensor::<2, Int>::from_data(TensorData::new(packed, [h, w]), &pred_rgb.device());
        let ssim_map = image_loss_eval(
            pred_rgb.clone(),
            gt_packed,
            ImageLossConfig {
                l1_weight: 0.0,
                ssim_weight: 1.0,
                composite_bg: None,
                mask: false,
                alpha_weight: 0.0,
            },
        );
        let ssim: f32 = ssim_map.mean().try_into_scalar().unwrap();
        let target_f32: Vec<f32> = rgb.into_iter().map(|b| f32::from(b) / 255.0).collect();
        let target =
            Tensor::<3>::from_data(TensorData::new(target_f32, [h, w, 3]), &pred_rgb.device());
        let psnr_val: f32 = psnr(pred_rgb, target).try_into_scalar().unwrap();
        (psnr_val, ssim)
    }

    fn test_rates() -> LearningRates {
        LearningRates {
            position: 4e-3,
            rotation: 4e-3,
            scale: 1e-2,
            color_dc: 2.5e-2,
            color_rest: 2.5e-3,
            opacity: 4e-2,
        }
    }

    #[test]
    fn ssim_loss_gradient_small_images_and_quaternion_math_metal() {
        run_in_child(
            "ssim_loss_gradient_small_images_and_quaternion_math_metal",
            "PENSIEVE_DENSIFY_TEST_SSIM",
            || {
                let (gpu, brush) = open_metal();
                {
                    let (_dir, views) = make_textured_views(32, &[[0.0, 0.0, 0.0]]);
                    // Check quaternion rotation helper matches glam on Metal.
                    let q = Quat::from_euler(glam::EulerRot::XYZ, 0.3, -0.5, 0.7).normalize();
                    let v = Vec3::new(0.4, -0.2, 0.8);
                    let expected = q * v;
                    let seed_fields = SplatFields {
                        positions: vec![
                            -0.25, -0.25, 2.0, 0.25, -0.25, 2.0, -0.25, 0.25, 2.0, 0.25, 0.25, 2.0,
                        ],
                        rotations_wxyz: [1.0, 0.0, 0.0, 0.0].repeat(4),
                        log_scales: [-1.4, -1.5, -1.6].repeat(4),
                        sh: [0.0, 0.0, 0.0].repeat(4),
                        opacity_logits: vec![1.0; 4],
                        sh_count: 1,
                    };
                    let mut trainer = brush
                        .photo_trainer(101, seed_fields)
                        .unwrap()
                        .with_densification(DensificationConfig::disabled())
                        .unwrap();
                    let dev = trainer.model.device().inner();
                    let q_t = Tensor::<2>::from_data(
                        TensorData::new(vec![q.w, q.x, q.y, q.z], [1, 4]),
                        &dev,
                    );
                    let v_t =
                        Tensor::<2>::from_data(TensorData::new(vec![v.x, v.y, v.z], [1, 3]), &dev);
                    let rot_out = read_vec_2d(&quaternion_vec_multiply(q_t, v_t)).unwrap();
                    assert!(
                        (Vec3::from_slice(&rot_out) - expected).length() < 1e-5,
                        "quat mismatch: got {rot_out:?} expected {expected:?}"
                    );

                    // Exact-match check for 0.8 L1 + 0.2 * (1 - SSIM) == 0.0.
                    let pred_exact = Tensor::<3>::from_data(
                        TensorData::new(vec![0.5_f32; 16 * 16 * 3], [16, 16, 3]),
                        &trainer.model.device(),
                    );
                    let packed_exact = Tensor::<2, Int>::from_data(
                        TensorData::new(
                            vec![i32::from_le_bytes([128, 128, 128, 255]); 16 * 16],
                            [16, 16],
                        ),
                        &dev,
                    );
                    let near_zero: f32 = composite_rgb_loss_from_packed(
                        pred_exact,
                        packed_exact,
                        UVec2::new(16, 16),
                        0.2,
                    )
                    .inner()
                    .try_into_scalar()
                    .unwrap();
                    assert!(
                        near_zero.is_finite() && (0.0..0.01).contains(&near_zero),
                        "expected near-zero loss on matching images, got {near_zero}"
                    );

                    // Multi-step optimization: loss decreases, SSIM rises, PSNR rises.
                    let (psnr_before, ssim_before) = eval_psnr_and_ssim(&trainer, &views[0]);
                    let first = trainer.step(&views[0], test_rates()).unwrap();
                    let mut last = first;
                    for _ in 1..40 {
                        last = trainer.step(&views[0], test_rates()).unwrap();
                        assert!(last.loss.is_finite() && last.loss >= 0.0);
                    }
                    let (psnr_after, ssim_after) = eval_psnr_and_ssim(&trainer, &views[0]);
                    println!(
                        "SSIM_GRAD loss {:.5}->{:.5} ssim {:.4}->{:.4} psnr {:.2}->{:.2} dB",
                        first.loss, last.loss, ssim_before, ssim_after, psnr_before, psnr_after
                    );
                    assert!(
                        last.loss < first.loss * 0.75,
                        "loss did not drop: {} -> {}",
                        first.loss,
                        last.loss
                    );
                    assert!(
                        ssim_after > ssim_before + 0.1,
                        "SSIM did not rise (wrong sign?): {ssim_before} -> {ssim_after}"
                    );
                    assert!(
                        psnr_after > psnr_before + 0.5,
                        "PSNR did not improve: {psnr_before} -> {psnr_after}"
                    );
                    let snap = trainer.snapshot(40).unwrap();
                    assert_eq!(snap.len(), 4);

                    // Small resolution boundary safety (< 11px and exact 11px).
                    for side in [4_u32, 8, 10, 11] {
                        let (_small_dir, small_views) =
                            make_textured_views(side, &[[0.0, 0.0, 0.0]]);
                        let m = trainer.step(&small_views[0], test_rates()).unwrap();
                        assert!(
                            m.loss.is_finite() && m.loss >= 0.0,
                            "small view {side}x{side} produced invalid loss {}",
                            m.loss
                        );
                    }
                }
                drop(brush);
                assert_four_ledgers_zero(&gpu);
            },
        );
    }

    #[test]
    fn adaptive_densify_clone_split_prune_budget_and_quality_metal() {
        run_in_child(
            "adaptive_densify_clone_split_prune_budget_and_quality_metal",
            "PENSIEVE_DENSIFY_TEST_FULL",
            || {
                let (gpu, brush) = open_metal();
                {
                    let (_dir, views) = make_textured_views(
                        48,
                        &[
                            [-0.08, 0.0, 0.0],
                            [0.08, 0.0, 0.0],
                            [0.0, -0.08, 0.0],
                            [0.0, 0.08, 0.0],
                        ],
                    );

                    // Seed: 4 small splats (eligible for clone), 4 larger splats (eligible for split),
                    // 2 low-opacity floaters (pruned by opacity), 1 oversized splat (pruned by scale).
                    let make_seed = || SplatFields {
                        positions: vec![
                            // 4 small splats
                            -0.25, -0.25, 2.0, 0.25, -0.25, 2.0, -0.25, 0.25, 2.0, 0.25, 0.25, 2.0,
                            // 4 larger splats
                            -0.12, -0.12, 2.02, 0.12, -0.12, 2.02, -0.12, 0.12, 2.02, 0.12, 0.12,
                            2.02, // 2 low-opacity floaters
                            0.0, 0.0, 1.9, 0.05, 0.05, 1.95, // 1 oversized floater
                            0.0, 0.0, 2.1,
                        ],
                        rotations_wxyz: [1.0, 0.0, 0.0, 0.0].repeat(11),
                        log_scales: [
                            // 4 small (exp(-4.6) ~= 0.01 < extent * 0.08)
                            [-4.6, -4.6, -4.6],
                            [-4.6, -4.6, -4.6],
                            [-4.6, -4.6, -4.6],
                            [-4.6, -4.6, -4.6],
                            // 4 large (exp(-1.5) ~= 0.22 > extent * 0.08)
                            [-1.5, -1.6, -1.7],
                            [-1.5, -1.6, -1.7],
                            [-1.5, -1.6, -1.7],
                            [-1.5, -1.6, -1.7],
                            // 2 low-opacity floaters
                            [-2.0, -2.0, -2.0],
                            [-2.0, -2.0, -2.0],
                            // 1 oversized floater (exp(5.5) ~= 244 >> extent * 10)
                            [5.5, 5.5, 5.5],
                        ]
                        .into_iter()
                        .flatten()
                        .collect(),
                        sh: [0.0, 0.0, 0.0].repeat(11),
                        opacity_logits: vec![
                            1.0, 1.0, 1.0, 1.0, // small
                            0.8, 0.8, 0.8, 0.8, // large
                            -8.5, -8.5, // low-opacity floaters (sigmoid < 0.00025 < 0.005)
                            0.5,  // oversized floater
                        ],
                        sh_count: 1,
                    };

                    // 1. Baseline: fixed topology, pure L1.
                    let mut baseline = brush
                        .photo_trainer(201, make_seed())
                        .unwrap()
                        .with_densification(DensificationConfig {
                            enabled: false,
                            ssim_weight: 0.0,
                            ..DensificationConfig::default()
                        })
                        .unwrap();

                    // 2. Upgraded: 0.8 L1 + 0.2 SSIM + adaptive clone/split/prune.
                    let adaptive_cfg = DensificationConfig {
                        enabled: true,
                        refine_start: 12,
                        refine_every: 12,
                        refine_stop: 48,
                        growth_grad_threshold: 1e-4,
                        split_scale_fraction: 0.06,
                        growth_select_fraction: 1.0,
                        prune_opacity_threshold: 0.005,
                        max_world_scale_multiplier: 5.0,
                        max_screen_radius: 0.5,
                        max_splats: 64,
                        min_splats: 1,
                        opacity_reset_every: 0,
                        opacity_reset_value: 0.01,
                        ssim_weight: DEFAULT_SSIM_WEIGHT,
                    };
                    let mut upgraded = brush
                        .photo_trainer(202, make_seed())
                        .unwrap()
                        .with_densification(adaptive_cfg)
                        .unwrap();

                    let total_steps = 96u32;
                    let rates = test_rates();
                    let mut total_pruned = 0usize;
                    let mut total_cloned = 0usize;
                    let mut total_split = 0usize;
                    for step in 0..total_steps {
                        let view = &views[step as usize % views.len()];
                        let b = baseline.step(view, rates).unwrap();
                        let u = upgraded.step(view, rates).unwrap();
                        assert!(b.loss.is_finite() && u.loss.is_finite());
                        if let Some(summary) = upgraded.last_refine()
                            && summary.step == step + 1
                        {
                            println!("REFINE_STEP {summary:?}");
                            total_pruned += summary.pruned;
                            total_cloned += summary.cloned;
                            total_split += summary.split;
                            assert!(summary.after <= adaptive_cfg.max_splats as usize);
                        }
                    }

                    let (base_psnr, base_ssim) = eval_psnr_and_ssim(&baseline, &views[0]);
                    let (up_psnr, up_ssim) = eval_psnr_and_ssim(&upgraded, &views[0]);
                    println!(
                        "QUALITY_COMPARE baseline(n={}, psnr={:.2}dB, ssim={:.4}) upgraded(n={}, psnr={:.2}dB, ssim={:.4}, pruned={}, cloned={}, split={})",
                        baseline.num_splats(),
                        base_psnr,
                        base_ssim,
                        upgraded.num_splats(),
                        up_psnr,
                        up_ssim,
                        total_pruned,
                        total_cloned,
                        total_split,
                    );
                    assert_eq!(baseline.num_splats(), 11);
                    assert!(
                        total_pruned >= 3,
                        "expected floaters pruned, got {total_pruned}"
                    );
                    assert!(total_cloned > 0, "expected clones, got {total_cloned}");
                    assert!(total_split > 0, "expected splits, got {total_split}");
                    assert!(
                        upgraded.num_splats() > 11 && upgraded.num_splats() <= 64,
                        "unexpected upgraded splat count {}",
                        upgraded.num_splats()
                    );
                    assert!(
                        up_psnr > base_psnr + 0.5,
                        "upgraded PSNR ({up_psnr}) did not beat fixed baseline ({base_psnr})"
                    );
                    assert!(
                        up_ssim > base_ssim + 0.02,
                        "upgraded SSIM ({up_ssim}) did not beat fixed baseline ({base_ssim})"
                    );
                    let snap = upgraded.snapshot(total_steps).unwrap();
                    assert_eq!(snap.len(), upgraded.num_splats());

                    // 3. Budget cap test: at max_splats, growth stops while prune STILL works.
                    let mut capped = brush
                        .photo_trainer(203, make_seed())
                        .unwrap()
                        .with_densification(DensificationConfig {
                            refine_start: 4,
                            refine_every: 4,
                            refine_stop: 8,
                            growth_grad_threshold: 0.0,
                            growth_select_fraction: 1.0,
                            max_splats: 8,
                            ..adaptive_cfg
                        })
                        .unwrap();
                    for step in 0..8 {
                        capped.step(&views[step % views.len()], rates).unwrap();
                        assert!(
                            capped.num_splats() <= 11 && (step < 3 || capped.num_splats() <= 8),
                            "cap exceeded at step {}: {}",
                            step + 1,
                            capped.num_splats()
                        );
                    }
                    let cap_summary = capped.last_refine().unwrap();
                    assert!(capped.num_splats() <= 8, "final count exceeded cap 8");
                    assert_eq!(
                        cap_summary.cloned + cap_summary.split,
                        0,
                        "should not grow when at max_splats cap"
                    );

                    // 4. Non-finite pruning + non-empty safety floor test.
                    let all_low_opacity = SplatFields {
                        positions: vec![0.0, 0.0, 2.0, 0.1, 0.0, 2.0, -0.1, 0.0, 2.0],
                        rotations_wxyz: [1.0, 0.0, 0.0, 0.0].repeat(3),
                        log_scales: [-2.0, -2.0, -2.0].repeat(3),
                        sh: [0.0; 9].to_vec(),
                        opacity_logits: vec![-9.0, -9.5, -10.0],
                        sh_count: 1,
                    };
                    let mut floor_trainer = brush
                        .photo_trainer(204, all_low_opacity)
                        .unwrap()
                        .with_densification(DensificationConfig {
                            refine_start: 2,
                            refine_every: 2,
                            refine_stop: 4,
                            growth_grad_threshold: 1e6,
                            min_splats: 1,
                            max_splats: 16,
                            ..adaptive_cfg
                        })
                        .unwrap();
                    // Inject a NaN into splat 2's opacity logit before refine.
                    floor_trainer.step(&views[0], rates).unwrap();
                    floor_trainer.model.raw_opacities =
                        floor_trainer.model.raw_opacities.map(|t| {
                            let inner = t.inner();
                            let bad =
                                Tensor::<1>::from_floats([-9.0, -9.5, f32::NAN], &inner.device());
                            Tensor::from_inner(bad).require_grad()
                        });
                    floor_trainer.step(&views[1], rates).unwrap();
                    let floor_summary = floor_trainer.last_refine().unwrap();
                    println!("FLOOR_PRUNE {floor_summary:?}");
                    assert_eq!(floor_summary.non_finite_pruned, 1);
                    assert_eq!(floor_summary.after, 1);
                    assert_eq!(floor_trainer.num_splats(), 1);
                    // Subsequent step must stay finite and non-panicking.
                    let after_floor = floor_trainer.step(&views[2], rates).unwrap();
                    assert!(after_floor.loss.is_finite());
                    assert_eq!(floor_trainer.snapshot(3).unwrap().len(), 1);

                    // 5. Adaptive StepBoundary pause/lock/verify/resume after densification.
                    let mut boundary_trainer = brush
                        .photo_trainer(205, make_seed())
                        .unwrap()
                        .with_densification(DensificationConfig {
                            refine_start: 4,
                            refine_every: 4,
                            refine_stop: 8,
                            growth_grad_threshold: 1e-4,
                            growth_select_fraction: 1.0,
                            max_splats: 32,
                            ..adaptive_cfg
                        })
                        .unwrap();
                    let schedule = Schedule {
                        initial: rates,
                        position_end: rates.position,
                        steps: 6,
                    };
                    let binding = Binding {
                        dataset: [7; 32],
                        run: 205,
                        asset: 2205,
                        lineage: None,
                    };
                    let mut gate = boundary_trainer
                        .adaptive_step_boundary(&gpu, binding, &views, schedule)
                        .unwrap();
                    for _ in 0..4 {
                        gate.begin_step().unwrap();
                        gate.finish_step_detailed().unwrap();
                        gate.flush().unwrap();
                    }
                    let locked = gate.lock_snapshot().unwrap();
                    gate.verify_snapshot(&locked).unwrap();
                    assert_ne!(locked.model.len(), 11, "expected topology update at step 4");
                    let edit_view = pensieve_application::editing::EditScheduler::<(), (), ()>::checkpoint_view_from_photo_snapshot(
                        pensieve_application::TrainingConfig {
                            max_steps: 6,
                            rates,
                            ..Default::default()
                        },
                        &locked,
                        None,
                    )
                    .unwrap();
                    assert_eq!(edit_view.session().completed_steps(), 4);
                    // Resume and finish steps 5..=6.
                    for _ in 4..6 {
                        gate.begin_step().unwrap();
                        gate.finish_step_detailed().unwrap();
                        gate.flush().unwrap();
                    }
                    let final_locked = gate.lock_snapshot().unwrap();
                    gate.verify_snapshot(&final_locked).unwrap();
                    assert_eq!(final_locked.manifest.step, 6);
                }
                drop(brush);
                assert_four_ledgers_zero(&gpu);
            },
        );
    }
}
