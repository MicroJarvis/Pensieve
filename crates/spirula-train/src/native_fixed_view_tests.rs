use super::*;
use crate::{DatasetSummary, GpuCapabilitySnapshot, TrainPlanRequest, resolve_train_plan};
use spirula_gpu::CapabilityRequest;
use spirula_io::{
    ColmapLoadConfig, PreparedDataset, load_colmap_dataset, temp_harness::TempHarness,
};
use std::path::PathBuf;

fn data() -> (TempHarness, ParsedDataset) {
    let temp = TempHarness::new().unwrap();
    let root =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap");
    let mut ds = load_colmap_dataset(&root, &ColmapLoadConfig::default(), None).unwrap();
    for i in 1..=2 {
        let mut f = ds.frames[0].clone();
        f.image_id = 30 + i;
        f.name = format!("held-{i}.png");
        f.path = temp.child(&f.name).unwrap();
        let rgb = vec![if i == 1 { 60 } else { 190 }; (f.width * f.height * 3) as usize];
        let png =
            spirula_io::preview::encode_preview_png_rgb8(f.width, f.height, &rgb, 1 << 20).unwrap();
        std::fs::write(&f.path, png).unwrap();
        f.c2w[3] += i as f64 * 0.01;
        ds.frames.push(f);
    }
    ds.split.train = vec![0];
    ds.split.eval = vec![1, 2];
    (temp, ds)
}

fn config() -> TrainConfig {
    TrainConfig {
        num_iterations: 4,
        max_steps: Some(4),
        sh_degree: 1,
        sb_lobes: 0,
        cap_max: 32,
        min_init_fraction: 0.0,
        preallocate_splat_tensors: true,
        quantization_level: 0,
        use_fused_proj_bwd_optim: false,
        use_per_splat_bias_correction: true,
        split_batch: false,
        progressive_resolution: false,
        progressive_splat_budget: false,
        scale_init: Some(0.3),
        use_ppisp: false,
        use_bilateral_grid: false,
        use_bilateral_grid_for_geometry: false,
        load_masks: false,
        load_depths: false,
        load_normals: false,
        warp_spherical_to_pinhole: false,
        exif_orientation: "none".into(),
        image_color_gamut: "Rec.709".into(),
        image_color_is_linear: Some(false),
        ..Default::default()
    }
}

fn owner(
    ds: ParsedDataset,
    config: TrainConfig,
    gpu: GpuCapabilitySnapshot,
) -> NativeModelOwnerStep {
    let cancel = CancelToken::new();
    let mut prepared = PreparedDataset::prepare(ds, &cancel).unwrap();
    prepared
        .bind_colmap_masks(&config, &cancel, 8 << 20)
        .unwrap();
    let ds = prepared.dataset();
    let mut req = TrainPlanRequest::new(
        config.clone(),
        DatasetSummary {
            dataset_id: prepared.identity().digest.clone(),
            train_images: ds.split.train.len() as u64,
            eval_images: ds.split.eval.len() as u64,
            validation_images: 0,
            point_count: ds.points.num() as u64,
            max_width: ds.frames.iter().map(|f| f.width).max().unwrap(),
            max_height: ds.frames.iter().map(|f| f.height).max().unwrap(),
        },
        Some(gpu.clone()),
    );
    if !gpu.is_synthetic_host_test() {
        req = req.with_production_gpu_guard();
    }
    NativeModelOwnerStep::try_new(
        resolve_train_plan(&req).unwrap(),
        config,
        prepared,
        BoundedLoaderConfig {
            worker_count: 1,
            cache_byte_cap: 1 << 20,
            in_flight_decode_byte_cap: 2 << 20,
            seed: 42,
            ..Default::default()
        },
        Default::default(),
        &cancel,
    )
    .unwrap()
}

fn masked_data() -> (TempHarness, ParsedDataset, PathBuf) {
    let (temp, mut dataset) = data();
    let train_path = temp.prepare_file("images/tiny.png").unwrap();
    std::fs::copy(&dataset.frames[0].path, &train_path).unwrap();
    dataset.frames[0].path = train_path;
    dataset.dataset_dir = temp.path().to_path_buf();
    let mask_path = temp.prepare_file("masks/tiny_mask.png").unwrap();
    let half_valid_gray_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x40\x00\x00\x00\x30\
        \x08\x00\x00\x00\x00\x84\x20\x23\xc3\x00\x00\x00\x29IDAT\x78\x9c\xed\xcc\xb1\x0d\x00\
        \x00\x0c\xc2\x30\xfe\x7f\xba\x3d\x81\x19\xc9\xd9\xe3\xa4\x74\xa5\xf6\x03\x00\x00\x00\x00\x00\x00\
        \x00\x00\x80\x59\xe0\x01\xf8\xf3\xfa\x4c\x14\x90\x52\xdc\x00\x00\x00\x00IEND\xae\x42\x60\x82";
    std::fs::write(&mask_path, half_valid_gray_png).unwrap();
    (temp, dataset, mask_path)
}

#[test]
fn masked_training_cpu_alpha_supervision_is_optional_and_content_bound() {
    let (_temp, dataset, mask_path) = masked_data();
    let masked = TrainConfig {
        load_masks: true,
        apply_loss_for_mask: Some(false),
        densify_loss_map_mode: "none".into(),
        ..config()
    };
    let gpu = GpuCapabilitySnapshot::host_test();
    let mut control = owner(
        dataset.clone(),
        TrainConfig {
            load_masks: false,
            ..masked.clone()
        },
        gpu.clone(),
    );
    let mut masked_rgb = owner(dataset.clone(), masked.clone(), gpu.clone());
    let mut masked_alpha = owner(
        dataset,
        TrainConfig {
            apply_loss_for_mask: Some(true),
            ..masked
        },
        gpu,
    );
    for training in [&mut control, &mut masked_rgb, &mut masked_alpha] {
        nondegenerate_diagnostic_seed(training);
    }
    let cancel = CancelToken::new();
    let control = control.execute_cpu(None, &cancel).unwrap();
    let rgb = masked_rgb.execute_cpu(None, &cancel).unwrap();
    let alpha = masked_alpha.execute_cpu(None, &cancel).unwrap();
    assert!(control.loss_value > 0.0);
    assert!(rgb.loss_value > 0.0);
    assert!((rgb.loss_value - control.loss_value).abs() > 1e-4);
    assert!(alpha.loss_value > rgb.loss_value);
    assert_ne!(
        masked_alpha.lifecycle().optimizer().first(),
        masked_rgb.lifecycle().optimizer().first()
    );
    let before = fingerprint(&masked_alpha);
    std::fs::write(mask_path, b"changed after prepare").unwrap();
    let error = masked_alpha.execute_cpu(None, &cancel).unwrap_err();
    assert_eq!(error.code(), ErrorCode::IntegrityMismatch);
    assert_eq!(masked_alpha.committed_trace_steps(), 1);
    assert_eq!(fingerprint(&masked_alpha), before);
}

#[test]
fn masked_training_gpu_matches_cpu_alpha_update() {
    let Some(mut ctx) = open() else { return };
    let (_temp, dataset, _) = masked_data();
    let base = TrainConfig {
        load_masks: true,
        num_loss_scales: 1,
        loss_scale_min_pixels: 0,
        densify_loss_map_mode: "none".into(),
        ..config()
    };
    let capabilities = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
    let cancel = CancelToken::new();
    for alpha_supervision in [false, true] {
        let active = TrainConfig {
            apply_loss_for_mask: Some(alpha_supervision),
            ..base.clone()
        };
        let mut cpu = owner(
            dataset.clone(),
            active.clone(),
            GpuCapabilitySnapshot::host_test(),
        );
        let mut gpu = owner(dataset.clone(), active, capabilities.clone());
        nondegenerate_diagnostic_seed(&mut cpu);
        nondegenerate_diagnostic_seed(&mut gpu);
        let cpu_step = cpu.execute_cpu(None, &cancel).unwrap();
        let gpu_step = gpu.execute_gpu(&mut ctx, &cancel).unwrap();
        assert!(cpu_step.loss_value > 0.0);
        assert!((cpu_step.loss_value - gpu_step.loss_value).abs() <= 2e-5);
        let cpu_moments = cpu.lifecycle().optimizer().first();
        let gpu_moments = gpu.lifecycle().optimizer().first();
        assert_eq!(cpu_moments.len(), gpu_moments.len());
        for (cpu_value, gpu_value) in cpu_moments.iter().zip(gpu_moments) {
            assert!((cpu_value - gpu_value).abs() <= 2e-5);
        }
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
    }
}

fn open() -> Option<GpuContext> {
    match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(c) => Some(c),
        Err(e) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "{e:?}"
            );
            None
        }
    }
}

fn fingerprint(owner: &NativeModelOwnerStep) -> String {
    format!(
        "{:?}/{:?}/{:?}/{:?}/{:?}/{:?}",
        owner.model,
        owner.lifecycle.owner_fingerprint(),
        owner.sampler,
        owner.trace.committed_step(),
        owner.published_raw_score_map,
        owner.published_raster_score
    )
}

fn nondegenerate_diagnostic_seed(owner: &mut NativeModelOwnerStep) {
    // Explicit controlled probe, not a production initialization policy. The
    // default isotropic cross-run sensitivity remains a separate open gate.
    install_diagnostic_seed(owner, false);
}

fn install_diagnostic_seed(owner: &mut NativeModelOwnerStep, bright: bool) {
    let cancel = CancelToken::new();
    let mut seed =
        crate::initialize_seed_points(&owner.dataset().points, &owner.config, 512 << 20, &cancel)
            .unwrap();
    for scale in &mut seed.scales_log[..seed.layout.count] {
        scale[0] += 0.2;
        scale[1] -= 0.1;
    }
    if bright {
        for index in 0..seed.layout.count {
            seed.opacities_logit[index] = 4.0;
            seed.features_dc[index].fill(16.0);
        }
    }
    owner.model =
        ReferenceSplatModel::try_from_seed(seed, &owner.config, 512 << 20, &cancel).unwrap();
    owner.lifecycle = NativeFp32StepLifecycle::fresh(&owner.model, 512 << 20, &cancel).unwrap();
}

#[test]
fn constant_color_reaches_training_loss_and_heldout_rgb() {
    let (temp, mut dataset) = data();
    let train_image = temp.child("train-background.png").unwrap();
    std::fs::copy(&dataset.frames[1].path, &train_image).unwrap();
    dataset.frames[0].name = "train-background.png".into();
    dataset.frames[0].path = train_image;
    for frame in &mut dataset.frames[..2] {
        frame.c2w = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -100.0,
        ];
    }
    let cancel = CancelToken::new();
    let gpu = GpuCapabilitySnapshot::host_test();
    let mut clear = owner(dataset.clone(), config(), gpu.clone());
    let mut colored = owner(
        dataset,
        TrainConfig {
            background_color: [0.25; 3],
            ..config()
        },
        gpu,
    );
    let result = colored
        .evaluate_fixed_view_cpu(1, Default::default(), &cancel)
        .unwrap();
    let difference = (0.25 - f64::from(60.0_f32 / 255.0)).abs();
    let expected = -20.0 * difference.log10();
    let actual = result.metrics.scene_psnr.as_f64();
    assert!((actual - expected).abs() < 2e-4, "{actual} vs {expected}");

    let clear_loss = clear.execute_cpu(None, &cancel).unwrap().loss_value;
    let colored_loss = colored.execute_cpu(None, &cancel).unwrap().loss_value;
    assert!(colored_loss < clear_loss);
}

#[test]
fn linear_rec709_targets_are_encoded_for_training_and_heldout() {
    let (temp, mut dataset) = data();
    let train_image = temp.child("linear-rec709.png").unwrap();
    std::fs::copy(&dataset.frames[1].path, &train_image).unwrap();
    dataset.frames[0].name = "linear-rec709.png".into();
    dataset.frames[0].path = train_image;
    for frame in &mut dataset.frames[..2] {
        frame.c2w = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -100.0,
        ];
    }
    let gpu = GpuCapabilitySnapshot::host_test();
    let mut nonlinear = owner(dataset.clone(), config(), gpu.clone());
    let mut linear = owner(
        dataset,
        TrainConfig {
            image_color_is_linear: Some(true),
            splat_color_is_linear: Some(false),
            ..config()
        },
        gpu,
    );
    let cancel = CancelToken::new();
    let reference = 1.055 * (60.0_f64 / 255.0).powf(1.0 / 2.4) - 0.055;
    let expected = -20.0 * reference.log10();
    let result = linear
        .evaluate_fixed_view_cpu(1, Default::default(), &cancel)
        .unwrap();
    assert!((result.metrics.scene_psnr.as_f64() - expected).abs() < 2e-5);
    assert!(
        linear.execute_cpu(None, &cancel).unwrap().loss_value
            > nonlinear.execute_cpu(None, &cancel).unwrap().loss_value
    );
}

#[test]
fn wide_gamut_targets_match_reference_display_rgb_and_luminance() {
    let sample = [255, 128, 10];
    for (transfer, reference, luma) in [
        (
            ColorTransfer::Srgb,
            [1.052_437_4, 0.466_932_54, 0.0],
            0.557_698_37,
        ),
        (
            ColorTransfer::Filmic,
            [0.855_813_7, 0.514_005_9, 0.0],
            0.549_563,
        ),
    ] {
        let target = NativeRgb8Target::new(WorkingColorSpace {
            gamut: ColorGamut::DciP3,
            linear: false,
            transfer,
        });
        let rgb = target.decode(sample);
        for (actual, reference) in rgb.into_iter().zip(reference) {
            assert!((actual - reference).abs() < 2e-7);
        }
        let measured = sampled_frame_luminance(1, &sample, target).unwrap();
        assert!((measured - luma).abs() < 2e-7);
    }
}

#[test]
fn random_background_heldout_uses_last_committed_draw() {
    let (_temp, mut dataset) = data();
    for frame in &mut dataset.frames[..2] {
        frame.c2w = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -100.0,
        ];
    }
    let mut training = owner(
        dataset,
        TrainConfig {
            background_mode: "random".into(),
            background_noise_warmup: 4,
            background_noise_pre_warmup: 0.25,
            ..config()
        },
        GpuCapabilitySnapshot::host_test(),
    );
    let cancel = CancelToken::new();
    let evaluate = |training: &NativeModelOwnerStep, reference: [f64; 3]| {
        let result = training
            .evaluate_fixed_view_cpu(1, Default::default(), &cancel)
            .unwrap();
        let target = f64::from(60.0_f32 / 255.0);
        let mse = reference
            .map(|channel| (channel - target).powi(2))
            .iter()
            .sum::<f64>()
            / 3.0;
        let expected = -10.0 * mse.log10();
        assert!((result.metrics.scene_psnr.as_f64() - expected).abs() < 2e-5);
    };
    evaluate(&training, [0.5; 3]);
    training.execute_cpu(None, &cancel).unwrap();
    evaluate(&training, [0.375, 0.552_036_166, 0.495_578_647]);
    let stopped = CancelToken::new();
    stopped.request(spirula_core::CancelReason::User);
    assert!(training.execute_cpu(None, &stopped).is_err());
    evaluate(&training, [0.375, 0.552_036_166, 0.495_578_647]);
}

#[test]
fn patterned_background_drives_training_and_heldout_on_cpu() {
    let (_temp, mut dataset) = data();
    dataset.frames[1].c2w = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -100.0,
    ];
    let active = TrainConfig {
        background_mode: "pseudorandom".into(),
        background_noise_pre_warmup: 1.0,
        densify_loss_map_mode: "none".into(),
        ..config()
    };
    let gpu = GpuCapabilitySnapshot::host_test();
    let mut plain = owner(
        dataset.clone(),
        TrainConfig {
            background_mode: "color".into(),
            ..active.clone()
        },
        gpu.clone(),
    );
    let mut patterned = owner(dataset, active, gpu);
    nondegenerate_diagnostic_seed(&mut plain);
    nondegenerate_diagnostic_seed(&mut patterned);
    let cancel = CancelToken::new();
    let baseline = plain.execute_cpu(None, &cancel).unwrap();
    let updated = patterned.execute_cpu(None, &cancel).unwrap();
    assert!((baseline.loss_value - updated.loss_value).abs() > 1e-4);
    assert_ne!(
        plain.lifecycle().optimizer().first(),
        patterned.lifecycle().optimizer().first()
    );
    let result = patterned
        .evaluate_fixed_view_cpu(1, Default::default(), &cancel)
        .unwrap();
    let width = result.camera.width();
    let height = result.camera.height();
    let mut squared_error = 0.0;
    for row in 0..height {
        for _ in 0..width {
            let blue = if row < 26 { 0.0 } else { 1.0 };
            let target = f64::from(60.0_f32 * (1.0 / 255.0));
            squared_error += 2.0 * target.powi(2) + (blue - target).powi(2);
        }
    }
    let mse = squared_error / (3.0 * f64::from(width) * f64::from(height));
    let expected = -10.0 * mse.log10();
    let actual = result.metrics.scene_psnr.as_f64();
    assert!((actual - expected).abs() < 2e-5, "{actual} vs {expected}");
}

#[test]
fn patterned_background_gpu_matches_cpu_loss_and_opacity_update() {
    let Some(mut ctx) = open() else { return };
    let (_temp, dataset) = data();
    let capabilities = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
    let cancel = CancelToken::new();
    for mode in ["noise", "pseudorandom"] {
        let active = TrainConfig {
            background_mode: mode.into(),
            background_noise_pre_warmup: 0.75,
            background_match_luminance: true,
            overexposure_reg: 2.0,
            densify_loss_map_mode: "none".into(),
            ..config()
        };
        let mut cpu = owner(
            dataset.clone(),
            active.clone(),
            GpuCapabilitySnapshot::host_test(),
        );
        let mut gpu = owner(dataset.clone(), active, capabilities.clone());
        install_diagnostic_seed(&mut cpu, true);
        install_diagnostic_seed(&mut gpu, true);
        let cpu_step = cpu.execute_cpu(None, &cancel).unwrap();
        let gpu_step = gpu.execute_gpu(&mut ctx, &cancel).unwrap();
        assert!((cpu_step.loss_value - gpu_step.loss_value).abs() <= 2e-5);
        let cpu_parameters = cpu.model.tensors().opacities_logit;
        let gpu_parameters = gpu.model.tensors().opacities_logit;
        assert_eq!(cpu_parameters.len(), gpu_parameters.len());
        for (cpu_value, gpu_value) in cpu_parameters.iter().zip(gpu_parameters) {
            assert!((cpu_value - gpu_value).abs() <= 2e-5, "{mode}");
        }
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
    }
}

#[test]
fn random_background_luminance_accounts_for_current_ppisp_exposure() {
    let (temp, mut dataset) = data();
    let train_image = temp.child("matched-luminance.png").unwrap();
    std::fs::copy(&dataset.frames[1].path, &train_image).unwrap();
    dataset.frames[0].name = "matched-luminance.png".into();
    dataset.frames[0].path = train_image;
    dataset.frames[0].c2w = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -100.0,
    ];
    let base = TrainConfig {
        background_mode: "random".into(),
        background_noise_pre_warmup: 0.0,
        use_ppisp: true,
        ..config()
    };
    let gpu = GpuCapabilitySnapshot::host_test();
    let mut plain = owner(dataset.clone(), base.clone(), gpu.clone());
    let mut matched = owner(
        dataset,
        TrainConfig {
            background_match_luminance: true,
            ..base
        },
        gpu,
    );
    for training in [&mut plain, &mut matched] {
        training.appearance.as_mut().unwrap().ppisp_params[0] = 1.0;
    }
    let cancel = CancelToken::new();
    assert!(plain.execute_cpu(None, &cancel).unwrap().loss_value > 0.1);
    assert!(matched.execute_cpu(None, &cancel).unwrap().loss_value.abs() < 2e-6);
}

#[test]
fn overexposure_changes_first_cpu_update_without_changing_reported_loss() {
    let (_temp, dataset) = data();
    let base = TrainConfig {
        background_color: [0.15, 0.3, 0.55],
        ..config()
    };
    let gpu = GpuCapabilitySnapshot::host_test();
    let mut control = owner(dataset.clone(), base.clone(), gpu.clone());
    let mut regularized = owner(
        dataset,
        TrainConfig {
            overexposure_reg: 4.0,
            ..base
        },
        gpu,
    );
    let cancel = CancelToken::new();
    for training in [&mut control, &mut regularized] {
        install_diagnostic_seed(training, true);
    }
    let control_step = control.execute_cpu(None, &cancel).unwrap();
    let regularized_step = regularized.execute_cpu(None, &cancel).unwrap();
    assert_eq!(regularized_step.loss_value, control_step.loss_value);
    assert_ne!(
        regularized.lifecycle().optimizer().first(),
        control.lifecycle().optimizer().first()
    );
}

#[test]
fn random_background_overexposure_gpu_matches_cpu_color_moments() {
    let Some(mut ctx) = open() else { return };
    let (_temp, dataset) = data();
    let active = TrainConfig {
        background_mode: "random".into(),
        background_match_luminance: true,
        overexposure_reg: 4.0,
        ..config()
    };
    let cancel = CancelToken::new();
    let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
    let mut cpu_owner = owner(
        dataset.clone(),
        active.clone(),
        GpuCapabilitySnapshot::host_test(),
    );
    let mut gpu_owner = owner(dataset, active, gpu);
    install_diagnostic_seed(&mut cpu_owner, true);
    install_diagnostic_seed(&mut gpu_owner, true);
    let cpu = cpu_owner.execute_cpu(None, &cancel).unwrap();
    let gpu = gpu_owner.execute_gpu(&mut ctx, &cancel).unwrap();
    assert_eq!(cpu.frame_index, gpu.frame_index);
    assert!((cpu.loss_value - gpu.loss_value).abs() < 2e-5);
    let stride = 14 + cpu_owner.model.layout().basis().row_floats();
    let cpu_moments = cpu_owner.lifecycle().optimizer().first();
    let gpu_moments = gpu_owner.lifecycle().optimizer().first();
    for (cpu, gpu) in cpu_moments
        .chunks_exact(stride)
        .zip(gpu_moments.chunks_exact(stride))
    {
        for (&cpu, &gpu) in cpu[11..14].iter().zip(&gpu[11..14]) {
            assert!(
                (cpu - gpu).abs() <= 2e-5 + 3e-5 * cpu.abs(),
                "{cpu} vs {gpu}"
            );
        }
    }
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn first_cpu_step_scales_rgb_and_ssim_by_sampled_reference_luma() {
    let (temp, mut dataset) = data();
    let train_image = temp.child("train-luminance.png").unwrap();
    std::fs::copy(&dataset.frames[1].path, &train_image).unwrap();
    dataset.frames[0].name = "train-luminance.png".into();
    dataset.frames[0].path = train_image;
    let cancel = CancelToken::new();
    let gpu = GpuCapabilitySnapshot::host_test();
    let mut base = owner(dataset.clone(), config(), gpu.clone());
    let mut normalized = owner(
        dataset,
        TrainConfig {
            loss_luminance_normalization: 1.0,
            ..config()
        },
        gpu,
    );
    let base = base.execute_cpu(None, &cancel).unwrap().loss_value;
    let normalized = normalized.execute_cpu(None, &cancel).unwrap().loss_value;
    let luminance = 60.0_f32 * (1.0 / 255.0);
    let expected = base * f64::from(0.5 / luminance);
    assert!(base > 0.0);
    assert!((normalized - expected).abs() < 2e-6);
}

#[test]
fn constant_color_gpu_matches_cpu_for_visible_splats() {
    let Some(mut ctx) = open() else { return };
    let (_temp, dataset) = data();
    let config = TrainConfig {
        background_color: [0.15, 0.3, 0.55],
        ..config()
    };
    let cancel = CancelToken::new();
    let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
    let mut cpu_owner = owner(
        dataset.clone(),
        config.clone(),
        GpuCapabilitySnapshot::host_test(),
    );
    let mut gpu_owner = owner(dataset, config, gpu);
    nondegenerate_diagnostic_seed(&mut cpu_owner);
    nondegenerate_diagnostic_seed(&mut gpu_owner);

    let cpu = cpu_owner
        .evaluate_fixed_view_cpu(1, Default::default(), &cancel)
        .unwrap();
    let gpu = gpu_owner
        .evaluate_fixed_view_gpu(&mut ctx, 1, Default::default(), &cancel)
        .unwrap();
    assert_eq!(cpu.model_identity, gpu.model_identity);
    assert!((cpu.metrics.scene_psnr.as_f64() - gpu.metrics.scene_psnr.as_f64()).abs() <= 2e-5);
    let cpu = cpu_owner.execute_cpu(None, &cancel).unwrap();
    let gpu = gpu_owner.execute_gpu(&mut ctx, &cancel).unwrap();
    assert_eq!(cpu.frame_index, gpu.frame_index);
    assert!((cpu.loss_value - gpu.loss_value).abs() <= 2e-5);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn heldout_real_gpu_and_cpu_metrics_bind_identity_and_leave_training_unchanged() {
    let Some(mut ctx) = open() else { return };
    let (_tmp, ds) = data();
    let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
    let mut candidate = owner(ds.clone(), config(), gpu.clone());
    let mut control = owner(ds, config(), gpu);
    nondegenerate_diagnostic_seed(&mut candidate);
    nondegenerate_diagnostic_seed(&mut control);
    let cancel = CancelToken::new();
    candidate.execute_gpu(&mut ctx, &cancel).unwrap();
    control.execute_gpu(&mut ctx, &cancel).unwrap();
    let before = fingerprint(&candidate);
    let bounds = candidate.fixed_view_bounds(1, &cancel).unwrap();
    let budget = NativeModelOwnerBudgets {
        max_host_bytes: bounds.host_peak_bytes,
        max_gpu_bytes: bounds.gpu_peak_bytes,
    };
    let gpu_metric = candidate
        .evaluate_fixed_view_gpu(&mut ctx, 1, budget, &cancel)
        .unwrap();
    assert_eq!(fingerprint(&candidate), before);
    let cpu_metric = candidate
        .evaluate_fixed_view_cpu(1, budget, &cancel)
        .unwrap();
    assert_eq!(fingerprint(&candidate), before);
    assert_eq!(gpu_metric.prepared_digest, candidate.prepared_digest);
    assert_eq!(gpu_metric.plan_digest, candidate.plan.digest);
    assert_eq!(gpu_metric.model_identity, cpu_metric.model_identity);
    assert_eq!(gpu_metric.logical_step, 1);
    assert_eq!(gpu_metric.committed_trace_steps, 1);
    assert_eq!(gpu_metric.sh_degree, 1);
    assert_eq!(gpu_metric.image_id, 31);
    assert_eq!(gpu_metric.metrics.per_image[0].frame_id, "held-1.png");
    let difference =
        (gpu_metric.metrics.scene_psnr.as_f64() - cpu_metric.metrics.scene_psnr.as_f64()).abs();
    eprintln!(
        "fixed-view actual GPU PSNR={} CPU={} absdiff={} hostbound={} gpubound={} actualcontextpeak={}",
        gpu_metric.metrics.scene_psnr.as_f64(),
        cpu_metric.metrics.scene_psnr.as_f64(),
        difference,
        bounds.host_peak_bytes,
        bounds.gpu_peak_bytes,
        ctx.resource_accounting().peak_bytes
    );
    assert!(difference <= 2e-5);
    let other = candidate
        .evaluate_fixed_view_cpu(2, Default::default(), &cancel)
        .unwrap();
    assert_ne!(other.metrics.scene_psnr, gpu_metric.metrics.scene_psnr);
    assert_eq!(other.metrics.per_image[0].frame_id, "held-2.png");
    assert_ne!(other.camera, gpu_metric.camera);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    candidate.execute_gpu(&mut ctx, &cancel).unwrap();
    control.execute_gpu(&mut ctx, &cancel).unwrap();
    assert_eq!(candidate.sampler, control.sampler);
    assert_eq!(
        candidate.trace.committed_step(),
        control.trace.committed_step()
    );
    let a = candidate.lifecycle.owner_fingerprint();
    let b = control.lifecycle.owner_fingerprint();
    assert_eq!(a.steps, b.steps);
    assert_eq!(a.logical_step, b.logical_step);
    let flatten = |owner: &NativeModelOwnerStep| {
        let t = owner.model.tensors();
        t.means
            .iter()
            .flat_map(|x| x.iter())
            .chain(t.quats_wxyz.iter().flatten())
            .chain(t.scales_log.iter().flat_map(|x| x.iter()))
            .chain(t.opacities_logit.iter())
            .chain(t.features_dc.iter().flat_map(|x| x.iter()))
            .chain(t.features_sh.iter())
            .copied()
            .collect::<Vec<_>>()
    };
    let pa = flatten(&candidate);
    let pb = flatten(&control);
    let mut worst = 0.0_f32;
    for (x, y) in pa
        .iter()
        .chain(&a.first)
        .chain(&a.second)
        .zip(pb.iter().chain(&b.first).chain(&b.second))
    {
        worst = worst.max((x - y).abs());
        assert!(
            (x - y).abs() <= 2e-5 + 3e-5 * y.abs(),
            "post-eval control x={x} y={y}"
        );
    }
    eprintln!(
        "independent GPU training continuation maxabs={worst}; per-owner eval nonmutation exact"
    );
}

#[test]
fn fixed_view_bounds_include_prepared_input() {
    let (_tmp, ds) = data();
    let owner = owner(ds, config(), GpuCapabilitySnapshot::host_test());
    let cancel = CancelToken::new();
    let input = owner.prepared_input_bytes();
    let meta = owner.plan_config_bytes();
    assert!(input > 0);
    assert!(meta > 0);
    let bounds = owner.fixed_view_bounds(1, &cancel).unwrap();
    assert!(
        bounds.host_peak_bytes >= input + meta + owner.model().retained_host_bytes(),
        "host={} input={} meta={} model={}",
        bounds.host_peak_bytes,
        input,
        meta,
        owner.model().retained_host_bytes()
    );
}

#[test]
fn common_gpu_eval_elides_coverage_and_matches_diagnostic_psnr() {
    let Some(mut ctx) = open() else { return };
    let (_tmp, dataset) = data();
    let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
    let owner = owner(dataset, config(), gpu);
    let cancel = CancelToken::new();
    let before = fingerprint(&owner);
    let start = ctx.work_counters();
    let diagnostic = owner
        .evaluate_fixed_view_gpu(&mut ctx, 1, Default::default(), &cancel)
        .unwrap();
    let diagnostic_work = ctx.work_counters().since(start);
    let start = ctx.work_counters();
    let common = owner
        .evaluate_common_view(Some(&mut ctx), 1, Default::default(), &cancel)
        .unwrap();
    let common_work = ctx.work_counters().since(start);
    assert_eq!(common.psnr, diagnostic.metrics.scene_psnr);
    assert_eq!(common_work.submissions + 1, diagnostic_work.submissions);
    assert_eq!(common_work.readback_maps + 1, diagnostic_work.readback_maps);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    assert_eq!(fingerprint(&owner), before);
}

#[test]
fn eval_admission_budget_and_gpu_faults_preserve_full_owner_then_retry() {
    let Some(mut ctx) = open() else { return };
    let (_tmp, ds) = data();
    let gpu = GpuCapabilitySnapshot::from_device_report(ctx.report().unwrap());
    let mut owner = owner(ds, config(), gpu);
    let cancel = CancelToken::new();
    owner.execute_gpu(&mut ctx, &cancel).unwrap();
    let before = fingerprint(&owner);
    let bounds = owner.fixed_view_bounds(1, &cancel).unwrap();
    let exact = NativeModelOwnerBudgets {
        max_host_bytes: bounds.host_peak_bytes,
        max_gpu_bytes: bounds.gpu_peak_bytes,
    };
    {
        let _reader = owner.fixed_view_guard.lock().unwrap();
        let allocated = ctx.resource_accounting().allocated_bytes;
        assert_eq!(
            owner
                .evaluate_fixed_view_gpu(&mut ctx, 1, exact, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidState
        );
        assert_eq!(ctx.resource_accounting().allocated_bytes, allocated);
    }
    for index in [0, 3, usize::MAX] {
        assert_eq!(
            owner
                .evaluate_fixed_view_gpu(&mut ctx, index, exact, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidArgument
        );
    }
    for budget in [
        NativeModelOwnerBudgets {
            max_host_bytes: exact.max_host_bytes - 1,
            ..exact
        },
        NativeModelOwnerBudgets {
            max_gpu_bytes: exact.max_gpu_bytes - 1,
            ..exact
        },
    ] {
        let allocated = ctx.resource_accounting().allocated_bytes;
        assert_eq!(
            owner
                .evaluate_fixed_view_gpu(&mut ctx, 1, budget, &cancel)
                .unwrap_err()
                .code(),
            ErrorCode::AllocationFailed
        );
        assert_eq!(ctx.resource_accounting().allocated_bytes, allocated);
    }
    let canceled = CancelToken::new();
    canceled.request(spirula_core::CancelReason::User);
    assert_eq!(
        owner
            .evaluate_fixed_view_gpu(&mut ctx, 1, exact, &canceled)
            .unwrap_err()
            .code(),
        ErrorCode::Canceled
    );
    for fault in 0..3 {
        match fault {
            0 => ctx.inject_next_submit_error(),
            1 => ctx.inject_next_scope_error(spirula_gpu::ScopeErrorInject::OutOfMemory {
                requested_bytes: Some(4),
                current_bytes: Some(0),
                budget_bytes: Some(3),
            }),
            _ => ctx.inject_next_wait_timeout(),
        }
        let e = owner
            .evaluate_fixed_view_gpu(&mut ctx, 1, exact, &cancel)
            .unwrap_err();
        assert_eq!(
            e.code(),
            if fault == 1 {
                ErrorCode::AllocationFailed
            } else {
                ErrorCode::SubmitFailed
            }
        );
        assert_eq!(fingerprint(&owner), before);
        ctx.wait_retained_submissions(Some(std::time::Duration::from_secs(30)))
            .unwrap();
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
        owner
            .evaluate_fixed_view_gpu(&mut ctx, 1, exact, &cancel)
            .unwrap();
        assert_eq!(fingerprint(&owner), before);
    }
}

#[test]
fn full_sh_eval_is_not_training_warmup_and_source_color_rejection_is_explicit() {
    let (_tmp, ds) = data();
    let mut owner = owner(ds, config(), GpuCapabilitySnapshot::host_test());
    let cancel = CancelToken::new();
    let step = owner.execute_cpu(None, &cancel).unwrap();
    assert_eq!(step.active_sh, 0);
    // Deliberately set nonzero higher SH in a diagnostic test model. This does
    // not introduce a production mutation API or pretend zero-initialized SH
    // proves that eval uses the full basis.
    let mut seed =
        crate::initialize_seed_points(&owner.dataset().points, &owner.config, 512 << 20, &cancel)
            .unwrap();
    for row in 0..seed.layout.count {
        let stride = seed.layout.color_basis.row_floats();
        for v in &mut seed.features_sh[row * stride..(row + 1) * stride] {
            *v = 0.8;
        }
    }
    owner.model =
        ReferenceSplatModel::try_from_seed(seed, &owner.config, 512 << 20, &cancel).unwrap();
    let old = owner.lifecycle.owner_fingerprint();
    owner.lifecycle = NativeFp32StepLifecycle::from_imported(
        &owner.model,
        old.first,
        old.second,
        old.steps,
        old.visits,
        old.scores,
        old.logical_step,
        512 << 20,
        &cancel,
    )
    .unwrap();
    let full = owner
        .evaluate_fixed_view_cpu(1, Default::default(), &cancel)
        .unwrap();
    let frame = owner
        .loader
        .read_indexed(1, 1 << 20, Some(&cancel))
        .unwrap();
    let meta = &owner.dataset().frames[1];
    let layout = owner.model.layout();
    let req = NativeRenderRequest::try_new(
        camera_from_meta(meta).unwrap(),
        owner.model.tensors(),
        layout.count(),
        layout.basis().activate_sh(0),
        layout.color_space(),
        owner.thresholds,
        &cancel,
    )
    .unwrap();
    let forward = NativeRenderer::forward_cpu(&req, Default::default(), &cancel).unwrap();
    let pred: Vec<_> = forward
        .image()
        .pixels
        .iter()
        .map(|p| clamp_eval_prediction(p.rgb).unwrap())
        .collect();
    let gt: Vec<_> = frame
        .rgb()
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| {
            [
                p[0] as f32 / 255.0,
                p[1] as f32 / 255.0,
                p[2] as f32 / 255.0,
            ]
        })
        .collect();
    let warm = crate::evaluate_native_psnr(
        &[crate::NativeEvalImage {
            frame_index: 1,
            frame_id: &meta.name,
            width: meta.width,
            height: meta.height,
            prediction: &pred,
            target: &gt,
        }],
        Default::default(),
        &cancel,
    )
    .unwrap();
    assert_ne!(full.metrics.scene_psnr, warm.scene_psnr);
    assert_eq!(
        clamp_eval_prediction([-0.3, 0.4, 2.0]).unwrap(),
        [0.0, 0.4, 1.0]
    );
    for bad in [f64::NAN, f64::INFINITY, f64::MAX] {
        assert_eq!(
            clamp_eval_prediction([bad, 0.0, 0.0]).unwrap_err().code(),
            ErrorCode::ValueOutOfRange
        );
    }
    let mut appearance_ok = owner.config.clone();
    appearance_ok.use_ppisp = true;
    appearance_ok.use_bilateral_grid = true;
    admit_fixed_view_config(&appearance_ok).unwrap();
    for mode in ["noise", "pseudorandom"] {
        let mut background = owner.config.clone();
        background.background_mode = mode.into();
        admit_fixed_view_config(&background).unwrap();
    }
    for change in 0..7 {
        let mut bad = owner.config.clone();
        match change {
            0 => bad.image_color_is_linear = None,
            1 => bad.image_color_gamut.clear(),
            2 => bad.deblur_training_images = true,
            3 => bad.exif_orientation = "orient".into(),
            4 => bad.background_mode = "sh".into(),
            5 => bad.warp_to_pinhole = true,
            _ => bad.train_resolution_divisor = 2.0,
        }
        assert_eq!(
            admit_fixed_view_config(&bad).unwrap_err().code(),
            ErrorCode::UnimplementedOption
        );
    }
    let mut bad = owner.config.clone();
    bad.splat_color_is_linear = Some(true);
    assert_eq!(
        admit_fixed_view_config(&bad).unwrap_err().code(),
        ErrorCode::UnimplementedOption
    );
}

#[test]
fn changed_prepared_bytes_cannot_be_substituted_for_heldout_gt() {
    let (_tmp, ds) = data();
    let eval_path = ds.frames[1].path.clone();
    let owner = owner(ds, config(), GpuCapabilitySnapshot::host_test());
    let mut bytes = std::fs::read(&eval_path).unwrap();
    let at = bytes.len() / 2;
    bytes[at] ^= 1;
    std::fs::write(eval_path, bytes).unwrap();
    assert_eq!(
        owner
            .evaluate_fixed_view_cpu(1, Default::default(), &CancelToken::new())
            .unwrap_err()
            .code(),
        ErrorCode::IntegrityMismatch
    );
}

#[test]
fn evaluation_pixel_conversion_checks_cancellation_at_every_chunk_and_rejects_shapes() {
    let pixels = vec![
        spirula_render::CompositePixel {
            rgb: [0.3, 0.4, 0.5],
            ..Default::default()
        };
        4096
    ];
    let rgb = vec![128; 4096 * 3];
    let mut total = 0;
    fixed_view_pixels(
        &pixels,
        &rgb,
        4096,
        NativeRgb8Target::Display,
        None,
        &mut || {
            total += 1;
            Ok(())
        },
    )
    .unwrap();
    assert!(total >= 6);
    for at in 1..=total {
        let mut calls = 0;
        let cancel = CancelToken::new();
        let e = fixed_view_pixels(
            &pixels,
            &rgb,
            4096,
            NativeRgb8Target::Display,
            None,
            &mut || {
                calls += 1;
                if calls == at {
                    cancel.request(spirula_core::CancelReason::User);
                }
                cancel.check()
            },
        )
        .unwrap_err();
        assert_eq!(e.code(), ErrorCode::Canceled);
    }
    let error = fixed_view_pixels(
        &pixels,
        &rgb,
        4095,
        NativeRgb8Target::Display,
        None,
        &mut || Ok(()),
    )
    .unwrap_err();
    assert_eq!(error.code(), ErrorCode::IntegrityMismatch);
}

#[test]
fn heldout_pressure_accounts_resources_and_returns_independently_recomputable_metric() {
    let Some(mut training_ctx) = open() else {
        return;
    };
    let (tmp, mut ds) = data();
    ds.frames[1].width = 161;
    ds.frames[1].height = 119;
    ds.frames[1].intrins = [130.0, 130.0, 80.5, 59.5];
    ds.frames[1].path = tmp.child("pressure.png").unwrap();
    let rgb: Vec<u8> = (0..161 * 119 * 3).map(|i| (i % 251) as u8).collect();
    let png = spirula_io::preview::encode_preview_png_rgb8(161, 119, &rgb, 1 << 20).unwrap();
    std::fs::write(&ds.frames[1].path, png).unwrap();
    let source = ds.points.points.clone();
    ds.points.points = (0..65)
        .map(|i| {
            let mut p = source[i % source.len()].clone();
            p.point3d_id = i as u64 + 1;
            p.xyz[0] += (i / 4) as f64 * 0.001;
            p
        })
        .collect();
    let mut cfg = config();
    cfg.cap_max = 128;
    let gpu = GpuCapabilitySnapshot::from_device_report(training_ctx.report().unwrap());
    let mut owner = owner(ds, cfg, gpu);
    nondegenerate_diagnostic_seed(&mut owner);
    let cancel = CancelToken::new();
    owner.execute_gpu(&mut training_ctx, &cancel).unwrap();
    assert_eq!(owner.model.layout().count(), 65);
    let Some(mut eval_ctx) = open() else { return };
    let bounds = owner.fixed_view_bounds(1, &cancel).unwrap();
    let budget = NativeModelOwnerBudgets {
        max_host_bytes: bounds.host_peak_bytes,
        max_gpu_bytes: bounds.gpu_peak_bytes,
    };
    let start = std::time::Instant::now();
    let gpu = owner
        .evaluate_fixed_view_gpu(&mut eval_ctx, 1, budget, &cancel)
        .unwrap();
    let gpu_ms = start.elapsed().as_secs_f64() * 1000.0;
    let cpu = owner
        .evaluate_fixed_view_cpu(
            1,
            NativeModelOwnerBudgets {
                max_gpu_bytes: 0,
                ..budget
            },
            &cancel,
        )
        .unwrap();
    assert!((gpu.metrics.scene_psnr.as_f64() - cpu.metrics.scene_psnr.as_f64()).abs() <= 2e-5);
    let accounting = eval_ctx.resource_accounting();
    assert!(accounting.peak_bytes <= bounds.gpu_peak_bytes);
    assert_eq!(accounting.current_bytes, 0);
    eprintln!(
        "heldout161x119/65: GPUwall_ms={gpu_ms} hostbound={} gpubound={} accountedpeak={} PSNRdelta={}",
        bounds.host_peak_bytes,
        bounds.gpu_peak_bytes,
        accounting.peak_bytes,
        (gpu.metrics.scene_psnr.as_f64() - cpu.metrics.scene_psnr.as_f64()).abs()
    );
}

#[test]
fn empty_overlap_distorted_and_converted_input_paths_are_not_silently_evaluated() {
    let (_tmp, mut ds) = data();
    ds.split.eval.clear();
    let no_eval = owner(ds, config(), GpuCapabilitySnapshot::host_test());
    assert_eq!(
        no_eval
            .fixed_view_bounds(1, &CancelToken::new())
            .unwrap_err()
            .code(),
        ErrorCode::InvalidArgument
    );
    let (_tmp, mut ds) = data();
    ds.split.eval.push(0);
    let overlap = owner(ds, config(), GpuCapabilitySnapshot::host_test());
    assert_eq!(
        overlap
            .fixed_view_bounds(0, &CancelToken::new())
            .unwrap_err()
            .code(),
        ErrorCode::InvalidArgument
    );
    let (_tmp, mut ds) = data();
    ds.frames[1].dist_coeffs[0] = 0.1;
    let distorted = owner(ds, config(), GpuCapabilitySnapshot::host_test());
    assert_eq!(
        distorted
            .fixed_view_bounds(1, &CancelToken::new())
            .unwrap_err()
            .code(),
        ErrorCode::UnimplementedOption
    );
    let (_tmp, mut ds) = data();
    ds.frames[1].path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/images/mask_4x2.png");
    ds.frames[1].width = 4;
    ds.frames[1].height = 2;
    let converted = owner(ds, config(), GpuCapabilitySnapshot::host_test());
    assert_eq!(
        converted
            .evaluate_fixed_view_cpu(1, Default::default(), &CancelToken::new())
            .unwrap_err()
            .code(),
        ErrorCode::UnimplementedOption
    );
}
