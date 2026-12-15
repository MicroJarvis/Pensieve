//! Formal `spirula train` configured native route (FT1 / FT2).
//!
//! Preserves historical `--out` PNG/checkpoint behavior elsewhere. GPU step
//! commits follow `SPIRULA_REQUIRE_RENDER_GPU` skip policy.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

fn spirula_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_spirula"))
}

fn tiny_colmap() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap")
}

fn run(args: &[&str], budget: Duration) -> Output {
    run_command(Command::new(spirula_bin()).args(args), budget)
}

fn run_command(command: &mut Command, budget: Duration) -> Output {
    let mut child = command
        .env("SPIRULA_ERROR_CODES", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn spirula");
    let deadline = Instant::now() + budget;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return child.wait_with_output().expect("output"),
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(20));
            }
            Ok(None) | Err(_) => {
                let _ = child.kill();
                return child.wait_with_output().expect("killed output");
            }
        }
    }
}

#[test]
fn configured_medium_q1_defaults_to_resident_and_can_run_staged() {
    let dataset = tiny_colmap();
    let dir = temp_dir("medium-q1");
    let config = dir.join("medium.json");
    write_supported_config(&config);
    let body = fs::read_to_string(&config)
        .unwrap()
        .replace("\"quantization_level\": 0", "\"quantization_level\": 1")
        .replace(
            "\"use_fused_proj_bwd_optim\": false",
            "\"use_fused_proj_bwd_optim\": true",
        )
        .replace(
            "\"cap_max\": 64,",
            &format!(
                "\"cap_max\": 64, \"max_train_batch_size\": 1, \"view_sampling\": \"uniform\",\
                 \"output_dir_prefix\": {dir:?}, \"output_dir_name\": \"output\","
            ),
        );
    fs::write(&config, body).unwrap();

    for expected_resident in [true, false] {
        let mut command = Command::new(spirula_bin());
        command
            .args([
                "train",
                "--dataset",
                dataset.to_str().unwrap(),
                "--config",
                config.to_str().unwrap(),
                "--steps",
                "2",
                "--seed",
                "42",
            ])
            .env_remove("SPIRULA_RESIDENT_DENSE_PUBLICATION")
            .env_remove("SPIRULA_GPU_STAGE_TIMING")
            .env("SPIRULA_GPU_FUSION", "both");
        if expected_resident {
            command.env_remove("SPIRULA_RESIDENT_LEVEL1");
        } else {
            command.env("SPIRULA_RESIDENT_LEVEL1", "0");
        }
        let out = run_command(&mut command, Duration::from_secs(180));
        let stderr = String::from_utf8_lossy(&out.stderr);
        if out.status.code() == Some(1)
            && stderr.contains("SP-GPU-001")
            && std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none()
        {
            break;
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert_eq!(out.status.code(), Some(0), "{stderr}\n{stdout}");
        eprintln!("{stdout}");
        let steps: Vec<_> = stdout
            .lines()
            .filter(|line| json_event_name(line) == Some("StepCommitted"))
            .collect();
        assert_eq!(steps.len(), 2, "{stdout}");
        let paths: Vec<_> = stderr
            .lines()
            .filter(|l| l.starts_with("train-path "))
            .collect();
        assert_eq!(paths.len(), steps.len(), "{stderr}");
        for (i, path) in paths.iter().enumerate() {
            for field in [
                format!("step={}", i + 1),
                format!("optimizer_resident={expected_resident}"),
                "full_chain_resident=false".into(),
                "timestamps=probe_disabled".into(),
                "probe_submissions=0".into(),
                "executed=split".into(),
                "fusion_reason=probe_required".into(),
                format!(
                    "quantization={}",
                    if expected_resident { "gpu" } else { "cpu" }
                ),
            ] {
                assert!(
                    path.split_whitespace().any(|v| v == field),
                    "{field}: {path}"
                );
            }
            if !expected_resident {
                assert!(path.contains("optimizer:"), "{path}");
            }
        }
        for step in steps {
            let retained = json_f64_field(step, "retained_optimizer_device_bytes").unwrap();
            assert_eq!(retained > 0.0, expected_resident, "{step}");
            assert!(step.contains("\"resident_fallback_reason\":null"), "{step}");
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn medium_q1_ppisp_grid_defaults_to_device_after_cold_start() {
    let dir = temp_dir("medium-q1-appearance");
    let config = dir.join("medium.json");
    write_supported_config(&config);
    let body = fs::read_to_string(&config).unwrap()
        .replace("\"quantization_level\": 0", "\"quantization_level\": 1")
        .replace("\"use_fused_proj_bwd_optim\": false", "\"use_fused_proj_bwd_optim\": true")
        .replace("\"use_ppisp\": false", "\"use_ppisp\": true")
        .replace("\"use_bilateral_grid\": false", "\"use_bilateral_grid\": true")
        .replace("\"cap_max\": 64,", &format!(r#""cap_max": 64, "max_train_batch_size": 1, "view_sampling": "uniform", "output_dir_prefix": {dir:?}, "output_dir_name": "output","#));
    let mut baseline = Vec::new();
    for policy in ["default", "save", "replay", "unsupported"] {
        let unsupported = policy == "unsupported";
        let cfg = if unsupported {
            body.replacen('{', r#"{"loss_saturation_threshold": 0.8,"#, 1)
        } else {
            body.clone()
        };
        fs::write(&config, cfg).unwrap();
        let mut command = Command::new(spirula_bin());
        for (key, _) in std::env::vars_os() {
            if key.to_string_lossy().starts_with("SPIRULA_") && key != "SPIRULA_REQUIRE_RENDER_GPU"
            {
                command.env_remove(key);
            }
        }
        if matches!(policy, "save" | "replay") {
            command
                .env("SPIRULA_GPU_Q1_CHAIN", "1")
                .env("SPIRULA_GPU_APPEARANCE_VJP", policy);
        }
        command
            .args(["train", "--dataset"])
            .arg(tiny_colmap())
            .arg("--config")
            .arg(&config)
            .args(["--steps", "2", "--seed", "42"]);
        let out = run_command(&mut command, Duration::from_secs(180));
        let stderr = String::from_utf8_lossy(&out.stderr);
        if policy == "default"
            && out.status.code() == Some(1)
            && stderr.contains("SP-GPU-001")
            && std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none()
        {
            break;
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success(), "{policy}: {stderr} {stdout}");
        let paths: Vec<_> = stderr
            .lines()
            .filter(|line| line.starts_with("train-path "))
            .collect();
        let residency: Vec<_> = stderr
            .lines()
            .filter(|line| line.starts_with("train-residency "))
            .collect();
        let steps: Vec<_> = stdout
            .lines()
            .filter(|line| json_event_name(line) == Some("StepCommitted"))
            .collect();
        assert_eq!(paths.len(), 2, "{stderr}");
        assert_eq!(residency.len(), 2, "{stderr}");
        assert_eq!(steps.len(), 2, "{stdout}");
        for (i, path) in paths.iter().enumerate() {
            let hot = i == 1 && !unsupported;
            let row = residency[i];
            assert!(row.starts_with(&format!("train-residency step={} ", i + 1)));
            assert!(row.contains(&format!("cpu_appearance={} ", !hot)), "{row}");
            if hot {
                assert!(row.contains("appearance_gradient_readbacks=0 "), "{row}");
            }
            for field in [
                "forward=gpu",
                "vjp=gpu",
                "update=gpu",
                "quantization=gpu",
                "full_chain_resident=false",
                if hot {
                    "appearance_update=gpu"
                } else {
                    "appearance_update=cpu"
                },
                if hot {
                    "q1_device_chain=true"
                } else {
                    "q1_device_chain=false"
                },
                if hot {
                    "loss=gpu"
                } else {
                    "loss=gpu_host_bridge"
                },
            ] {
                assert!(
                    path.split_whitespace().any(|v| v == field),
                    "{policy} {field}: {path}"
                );
            }
            if !hot {
                assert!(
                    path.contains(if i == 0 {
                        "chain:q1_cold_or_staged"
                    } else {
                        "chain:q1_chain_not_admitted"
                    }),
                    "{path}"
                );
            }
            let row = [
                "step_index",
                "frame_index",
                "splats",
                "upload_bytes",
                "readback_bytes",
                "submissions",
                "waits",
                "readback_maps",
                "loss",
            ]
            .map(|key| json_f64_field(steps[i], key).unwrap());
            assert_eq!(row[0], (i + 1) as f64);
            if hot {
                assert!(!path.contains("gradient_readback"), "{path}");
                assert!(row[4] <= 152.0, "{row:?}");
                assert_eq!(row[5..8], [2.0; 3]);
            }
            if policy == "default" {
                baseline.push(row);
            } else if !unsupported {
                assert_eq!(row[..8], baseline[i][..8]);
                assert!(
                    (row[8] - baseline[i][8]).abs() <= 1e-6,
                    "{row:?} {baseline:?}"
                );
            }
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

fn json_event_name(line: &str) -> Option<&str> {
    let key = "\"event\":\"";
    let start = line.find(key)? + key.len();
    let end = line[start..].find('"')? + start;
    Some(&line[start..end])
}

fn json_f64_field(line: &str, field: &str) -> Option<f64> {
    let key = format!("\"{field}\":");
    let start = line.find(&key)? + key.len();
    let rest = line[start..].trim_start();
    let end = rest.find([',', '}']).unwrap_or(rest.len());
    rest[..end].trim().parse().ok()
}

fn write_supported_config_inactive_default_budget(path: &Path) {
    write_supported_config(path);
    let explicit = fs::read_to_string(path).unwrap();
    let implicit = explicit.replace("  \"progressive_splat_budget\": false,\n", "");
    assert_ne!(explicit, implicit);
    fs::write(path, implicit).unwrap();
}

fn write_supported_config(path: &Path) {
    fs::write(
        path,
        r#"{
  "schema_version": 1,
  "preset": "3dgs",
  "quality": "medium",
  "quantization_level": 0,
  "use_fused_proj_bwd_optim": false,
  "progressive_resolution": false,
  "progressive_splat_budget": false,
  "use_ppisp": false,
  "use_bilateral_grid": false,
  "use_bilateral_grid_for_geometry": false,
  "load_masks": true,
  "load_depths": true,
  "load_normals": true,
  "warp_to_pinhole": false,
  "warp_spherical_to_pinhole": false,
  "exif_orientation": "none",
  "image_color_gamut": "Rec.709",
  "image_color_is_linear": false,
  "splat_color_gamut": "Rec.709",
  "splat_color_is_linear": false,
  "background_mode": "color",
  "background_color": [0.0, 0.0, 0.0],
  "background_match_luminance": false,
  "noise_lr": 0.0,
  "noise_lr_final": 0.0,
  "refine_every": 0,
  "max_screen_size_clip_hardness": 1.0,
  "max_world_size": Infinity,
  "sh_degree": 2,
  "cap_max": 64,
  "min_init_fraction": 0.0,
  "preallocate_splat_tensors": true,
  "use_per_splat_bias_correction": true,
  "num_iterations": 2,
  "max_steps": 30000,
  "scale_init": 0.3,
  "steps_per_save": 0
}"#,
    )
    .unwrap();
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "spirula-train-configured-{tag}-{}-{}",
        std::process::id(),
        Instant::now().elapsed().as_nanos()
    ));
    fs::create_dir(&dir).unwrap();
    dir
}

#[test]
fn help_and_capabilities_list_configured_train_without_claiming_medium() {
    let help = run(&["help"], Duration::from_secs(5));
    assert_eq!(help.status.code(), Some(0));
    let help_out = String::from_utf8_lossy(&help.stdout);
    assert!(help_out.contains("spirula train --dataset"));
    assert!(help_out.contains("--config"));
    assert!(help_out.contains("--diagnostic-eval-index"));
    assert!(help_out.contains("train-native-owner"));
    assert!(
        !help_out.contains("unavailable: train")
            && !help_out.to_lowercase().contains("default medium is ready"),
        "help must not claim medium is ready: {help_out}"
    );

    let caps = run(&["capabilities"], Duration::from_secs(5));
    assert_eq!(caps.status.code(), Some(0));
    let caps_out = String::from_utf8_lossy(&caps.stdout);
    assert!(caps_out.contains("train,") || caps_out.contains("train "));
    assert!(caps_out.contains("explicit split execution"));
    assert!(caps_out.contains("periodic/final model PLY"));
    assert!(!caps_out.contains("unavailable: train"));
}

#[test]
fn default_medium_rejects_before_expensive_work() {
    let dataset = tiny_colmap();
    let out = run(
        &[
            "train",
            "--dataset",
            dataset.to_str().unwrap(),
            "--steps",
            "1",
        ],
        Duration::from_secs(30),
    );
    assert_eq!(out.status.code(), Some(1));
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(err.lines().filter(|l| l.starts_with("error:")).count(), 1);
    assert!(
        err.contains("quantization_level")
            || err.contains("appearance")
            || err.contains("noise_lr")
            || err.contains("refine_every")
            || err.contains("SP-INP-004"),
        "must reject real medium unsupported field, stderr={err}"
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        !stdout
            .lines()
            .any(|l| json_event_name(l) == Some("StepCommitted")),
        "must not commit steps on medium reject: {stdout}"
    );
    assert!(
        !stdout
            .lines()
            .any(|l| json_event_name(l) == Some("SetupAdmitted")),
        "must reject before setup admission/allocation: {stdout}"
    );
}

#[test]
fn missing_init_ply_rejects_before_setup_admitted() {
    let dataset = tiny_colmap();
    let dir = temp_dir("missing-init-ply");
    let config = dir.join("supported.json");
    write_supported_config(&config);
    let source = fs::read_to_string(&config).unwrap();
    fs::write(
        &config,
        source.replace(
            "\"cap_max\": 64,",
            &format!(
                "\"init_ply\": {:?}, \"cap_max\": 64,",
                dir.join("missing.ply")
            ),
        ),
    )
    .unwrap();

    let out = run(
        &[
            "train",
            "--dataset",
            dataset.to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--steps",
            "1",
        ],
        Duration::from_secs(30),
    );
    let _ = fs::remove_dir_all(&dir);
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("SP-IO-001") && stderr.contains("PLY: cannot open"),
        "stderr={stderr}"
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(stdout.lines().find_map(json_event_name), None, "{stdout}");
}

#[test]
fn invalid_init_ply_cap_rejects_before_loading_dataset() {
    let dir = temp_dir("init-ply-invalid-cap");
    let config = dir.join("supported.json");
    write_supported_config(&config);
    let source = fs::read_to_string(&config).unwrap();
    for invalid_cap in [-1, 0] {
        fs::write(
            &config,
            source.replace(
                "\"cap_max\": 64,",
                &format!("\"init_ply\": \"missing.ply\", \"cap_max\": {invalid_cap},"),
            ),
        )
        .unwrap();
        let out = run(
            &[
                "train",
                "--dataset",
                dir.join("nonexistent-dataset").to_str().unwrap(),
                "--config",
                config.to_str().unwrap(),
                "--steps",
                "1",
            ],
            Duration::from_secs(30),
        );
        assert_eq!(out.status.code(), Some(1));
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("cap_max"), "stderr={stderr}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert_eq!(stdout.lines().find_map(json_event_name), None, "{stdout}");
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn configured_init_ply_add_points_commits_and_saves_on_gpu() {
    let dataset = tiny_colmap();
    let dir = temp_dir("init-ply-gpu");
    let config = dir.join("supported.json");
    let model =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/splats/tiny_splat.ply");
    write_supported_config(&config);
    let source = fs::read_to_string(&config).unwrap();
    fs::write(
        &config,
        source
            .replace(
                "\"cap_max\": 64,",
                &format!(
                    "\"init_ply\": {model:?}, \"init_ply_add_points\": true, \"cap_max\": 4,\
                     \"output_dir_prefix\": {dir:?}, \"output_dir_name\": \"output\",\
                     \"max_train_batch_size\": 1, \"view_sampling\": \"uniform\",\
                     \"save_only_latest_checkpoint\": false,"
                ),
            )
            .replace("\"steps_per_save\": 0", "\"steps_per_save\": 2"),
    )
    .unwrap();

    let out = run(
        &[
            "train",
            "--dataset",
            dataset.to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--steps",
            "4",
        ],
        Duration::from_secs(180),
    );
    let saved_models = ["step-000000002.ply", "step-000000004.ply"]
        .map(|name| fs::read(dir.join("output").join(name)));
    let _ = fs::remove_dir_all(&dir);
    let stderr = String::from_utf8_lossy(&out.stderr);
    if out.status.code() == Some(1)
        && stderr.contains("SP-GPU-001")
        && std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none()
    {
        return;
    }
    assert_eq!(out.status.code(), Some(0), "stderr={stderr}");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let steps: Vec<_> = stdout
        .lines()
        .filter(|line| json_event_name(line) == Some("StepCommitted"))
        .collect();
    assert_eq!(steps.len(), 4, "{stdout}");
    for step in steps {
        assert_eq!(json_f64_field(step, "splats"), Some(4.0), "{step}");
        assert!(
            json_f64_field(step, "retained_optimizer_device_bytes")
                .is_some_and(|bytes| bytes > 0.0),
            "expected the production Q0 resident optimizer: {step}",
        );
    }
    let [periodic, final_model] = saved_models;
    assert_ne!(
        periodic.expect("periodic PLY"),
        final_model.expect("final PLY")
    );
}

#[test]
fn present_mask_sidecar_rejects_before_setup_admitted() {
    let tiny = tiny_colmap();
    let dir = temp_dir("mask-sidecar");
    let dataset = dir.join("ds");
    fs::create_dir_all(dataset.join("images")).unwrap();
    for name in ["cameras.txt", "images.txt", "points3D.txt"] {
        fs::copy(tiny.join(name), dataset.join(name)).unwrap();
    }
    fs::copy(
        tiny.join("images/tiny.png"),
        dataset.join("images/tiny.png"),
    )
    .unwrap();
    fs::create_dir_all(dataset.join("masks")).unwrap();
    fs::write(dataset.join("masks/tiny_mask.png"), b"sidecar").unwrap();
    let config = dir.join("supported.json");
    write_supported_config(&config);
    let out = run(
        &[
            "train",
            "--dataset",
            dataset.to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--steps",
            "1",
        ],
        Duration::from_secs(60),
    );
    let _ = fs::remove_dir_all(&dir);
    assert_eq!(out.status.code(), Some(1));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("load_masks") || err.contains("mask") || err.contains("SP-INP-004"),
        "stderr={err}"
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        !stdout
            .lines()
            .any(|l| json_event_name(l) == Some("SetupAdmitted")),
        "stdout={stdout}"
    );
    assert!(
        !stdout
            .lines()
            .any(|l| json_event_name(l) == Some("Started")),
        "stdout={stdout}"
    );
}

#[test]
fn rgba_source_rejects_before_setup_even_with_load_masks_false() {
    let tiny = tiny_colmap();
    let dir = temp_dir("rgba-src");
    let dataset = dir.join("ds");
    fs::create_dir_all(dataset.join("images")).unwrap();
    for name in ["cameras.txt", "images.txt", "points3D.txt"] {
        fs::copy(tiny.join(name), dataset.join(name)).unwrap();
    }
    fs::write(
        dataset.join("images/tiny.png"),
        [
            137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 2, 0, 0, 0, 2,
            8, 6, 0, 0, 0, 114, 182, 13, 36, 0, 0, 0, 20, 73, 68, 65, 84, 120, 156, 99, 96, 100,
            98, 110, 96, 97, 101, 251, 207, 0, 99, 0, 0, 21, 234, 3, 41, 165, 186, 10, 230, 0, 0,
            0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
        ],
    )
    .unwrap();
    let config = dir.join("supported.json");
    write_supported_config(&config);
    let body = fs::read_to_string(&config)
        .unwrap()
        .replace("\"load_masks\": true", "\"load_masks\": false")
        .replace("\"load_depths\": true", "\"load_depths\": false")
        .replace("\"load_normals\": true", "\"load_normals\": false");
    fs::write(&config, body).unwrap();
    let out = run(
        &[
            "train",
            "--dataset",
            dataset.to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--steps",
            "1",
        ],
        Duration::from_secs(60),
    );
    let _ = fs::remove_dir_all(&dir);
    assert_eq!(out.status.code(), Some(1));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("image_type")
            || err.contains("alpha")
            || err.contains("RGB")
            || err.contains("SP-INP-004"),
        "stderr={err}"
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        !stdout
            .lines()
            .any(|l| json_event_name(l) == Some("SetupAdmitted"))
    );
    assert!(
        !stdout
            .lines()
            .any(|l| json_event_name(l) == Some("Started"))
    );
}

#[test]
fn default_rgb_fp32_appearance_executes_one_step() {
    let dir = temp_dir("rgb-fp32");
    let config = dir.join("rgb.json");
    write_supported_config(&config);
    let mut cfg = fs::read_to_string(&config).unwrap();
    for field in [
        "use_ppisp",
        "use_bilateral_grid",
        "use_bilateral_grid_for_geometry",
    ] {
        cfg = cfg.replace(
            &format!("\"{field}\": false"),
            &format!("\"{field}\": true"),
        );
    }
    for field in ["load_masks", "load_depths", "load_normals"] {
        cfg = cfg.replace(
            &format!("\"{field}\": true"),
            &format!("\"{field}\": false"),
        );
    }
    fs::write(&config, cfg).unwrap();
    let out = run(
        &[
            "train",
            "--dataset",
            tiny_colmap().to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--steps",
            "1",
        ],
        Duration::from_secs(180),
    );
    let _ = fs::remove_dir_all(&dir);
    match out.status.code() {
        Some(0) => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                stdout
                    .lines()
                    .any(|l| json_event_name(l) == Some("SetupAdmitted"))
            );
            assert!(
                stdout
                    .lines()
                    .any(|l| json_event_name(l) == Some("StepCommitted"))
            );
        }
        Some(1) => {
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none()
                    && stderr.contains("SP-GPU-001"),
                "rgb fp32 train failed: {stderr}"
            );
        }
        other => panic!(
            "unexpected exit {other:?}: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ),
    }
}

#[test]
fn one_sided_noise_rejects_before_training() {
    let dir = temp_dir("noise");
    let config = dir.join("noise.json");
    write_supported_config(&config);
    let body = fs::read_to_string(&config).unwrap().replace(
        "\"noise_lr\": 0.0,\n  \"noise_lr_final\": 0.0,",
        "\"noise_lr\": 160.0,\n  \"noise_lr_final\": 0.0,",
    );
    fs::write(&config, body).unwrap();
    let out = run(
        &[
            "train",
            "--dataset",
            tiny_colmap().to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--steps",
            "1",
        ],
        Duration::from_secs(30),
    );
    let _ = fs::remove_dir_all(&dir);
    assert_eq!(out.status.code(), Some(1));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("noise_lr") || err.contains("SP-INP-004"),
        "stderr={err}"
    );
}

#[test]
fn seed_zero_rejects_usage_or_session_before_dataset() {
    let out = run(
        &[
            "train",
            "--dataset",
            tiny_colmap().to_str().unwrap(),
            "--steps",
            "1",
            "--seed",
            "0",
        ],
        Duration::from_secs(5),
    );
    assert_ne!(out.status.code(), Some(0));
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(err.lines().filter(|l| l.starts_with("error:")).count(), 1);
    assert!(err.contains("seed") || err.contains("SP-"), "stderr={err}");
}

#[test]
fn mixed_legacy_and_native_flags_reject_usage() {
    let out = run(
        &[
            "train",
            "--dataset",
            tiny_colmap().to_str().unwrap(),
            "--out",
            "x.png",
            "--config",
            "c.json",
        ],
        Duration::from_secs(5),
    );
    assert_eq!(out.status.code(), Some(2));
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(err.lines().filter(|l| l.starts_with("error:")).count(), 1);
}

#[test]
fn inactive_default_progressive_budget_commits_two_steps_on_gpu() {
    let dataset = tiny_colmap();
    let dir = temp_dir("ft2-default-budget");
    let config = dir.join("supported.json");
    write_supported_config_inactive_default_budget(&config);

    let out = run(
        &[
            "train",
            "--dataset",
            dataset.to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--steps",
            "2",
            "--seed",
            "42",
        ],
        Duration::from_secs(180),
    );
    let _ = fs::remove_dir_all(&dir);
    match out.status.code() {
        Some(0) => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let events: Vec<_> = stdout.lines().filter_map(json_event_name).collect();
            assert_eq!(
                events.first().copied(),
                Some("SetupAdmitted"),
                "stdout={stdout}"
            );
            let started = stdout
                .lines()
                .find(|line| json_event_name(line) == Some("Started"))
                .unwrap();
            assert!(
                started.contains("\"mode\":\"Gpu\""),
                "expected GPU owner: {started}"
            );
            assert!(
                started.contains("\"max_steps\":2"),
                "run length must be CLI steps, not LR horizon: {started}"
            );
            assert_eq!(
                events
                    .iter()
                    .filter(|event| **event == "StepCommitted")
                    .count(),
                2,
                "stdout={stdout}"
            );
            for line in stdout
                .lines()
                .filter(|line| json_event_name(line) == Some("StepCommitted"))
            {
                let loss = json_f64_field(line, "loss").expect("loss field");
                assert!(loss.is_finite(), "loss must be finite: {line}");
            }
            assert!(events.contains(&"Finished"), "stdout={stdout}");
        }
        Some(1) => {
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none()
                    && stderr.contains("SP-GPU-001"),
                "configured train failed: {stderr}"
            );
        }
        other => panic!(
            "unexpected exit {other:?}: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ),
    }
}

#[test]
fn active_progressive_resolution_rejects_before_setup_admitted() {
    let dir = temp_dir("ft2-progressive-resolution");
    let config = dir.join("supported.json");
    write_supported_config_inactive_default_budget(&config);
    let body = fs::read_to_string(&config).unwrap().replace(
        "\"progressive_resolution\": false",
        "\"progressive_resolution\": true",
    );
    fs::write(&config, body).unwrap();
    let out = run(
        &[
            "train",
            "--dataset",
            tiny_colmap().to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--steps",
            "2",
        ],
        Duration::from_secs(30),
    );
    let _ = fs::remove_dir_all(&dir);
    assert_eq!(out.status.code(), Some(1));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.is_empty(), "stdout must stay empty: {stdout}");
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        err.lines()
            .filter(|line| line.starts_with("error:"))
            .count(),
        1
    );
    assert!(
        err.contains("progressive_resolution") || err.contains("progressive"),
        "stderr={err}"
    );
    assert!(
        !stdout
            .lines()
            .any(|line| json_event_name(line) == Some("SetupAdmitted")),
        "must reject before setup: {stdout}"
    );
}

#[test]
fn supported_config_commits_owner_steps_preserving_horizon_and_non_diagnostic_shape() {
    let dataset = tiny_colmap();
    assert!(Path::new(&dataset).is_dir());
    let dir = temp_dir("ok");
    let config = dir.join("supported.json");
    write_supported_config(&config);

    let out = run(
        &[
            "train",
            "--dataset",
            dataset.to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--steps",
            "2",
            "--seed",
            "42",
        ],
        Duration::from_secs(180),
    );
    let _ = fs::remove_dir_all(&dir);
    match out.status.code() {
        Some(0) => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let events: Vec<_> = stdout.lines().filter_map(json_event_name).collect();
            assert_eq!(
                events.first().copied(),
                Some("SetupAdmitted"),
                "stdout={stdout}"
            );
            assert!(events.contains(&"Started"), "stdout={stdout}");
            let started = stdout
                .lines()
                .find(|l| json_event_name(l) == Some("Started"))
                .unwrap();
            assert!(
                started.contains("\"max_steps\":2"),
                "run length must be num_iterations/CLI steps, not LR horizon: {started}"
            );
            assert_eq!(
                events.iter().filter(|e| **e == "StepCommitted").count(),
                2,
                "stdout={stdout}"
            );
            assert!(events.contains(&"Finished"), "stdout={stdout}");
            let step = stdout
                .lines()
                .find(|l| json_event_name(l) == Some("StepCommitted"))
                .unwrap();
            assert!(
                step.contains("\"splats\":"),
                "stdout step line missing splats: {step}"
            );
        }
        Some(1) => assert!(
            std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
            "required GPU configured train failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ),
        other => panic!(
            "unexpected exit {other:?}: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ),
    }
}

#[test]
fn truck_env_invalid_directory_fails_not_skips() {
    let out = Command::new(spirula_bin())
        .args([
            "train",
            "--dataset",
            "/no/such/spirula/truck/dataset",
            "--steps",
            "1",
        ])
        .env("SPIRULA_ERROR_CODES", "1")
        .env("SPIRULA_TRUCK_DATASET", "/no/such/spirula/truck/dataset")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .unwrap();
    assert_ne!(out.status.code(), Some(0));
    assert_eq!(
        String::from_utf8_lossy(&out.stderr)
            .lines()
            .filter(|l| l.starts_with("error:"))
            .count(),
        1
    );
}

#[test]
fn diagnostic_eval_index_duplicate_flag_rejects_usage() {
    let out = run(
        &[
            "train",
            "--dataset",
            tiny_colmap().to_str().unwrap(),
            "--steps",
            "1",
            "--diagnostic-eval-index",
            "0",
            "--diagnostic-eval-index",
            "1",
        ],
        Duration::from_secs(5),
    );
    assert_eq!(out.status.code(), Some(2));
}

#[test]
fn diagnostic_eval_index_mixed_with_legacy_out_rejects_usage() {
    let out = run(
        &[
            "train",
            "--dataset",
            tiny_colmap().to_str().unwrap(),
            "--out",
            "x.png",
            "--diagnostic-eval-index",
            "0",
        ],
        Duration::from_secs(5),
    );
    assert_eq!(out.status.code(), Some(2));
}

#[test]
fn diagnostic_eval_index_train_frame_rejects_before_setup_admitted() {
    let tiny = tiny_colmap();
    let dir = temp_dir("diag-train-frame");
    let dataset = dir.join("ds");
    fs::create_dir_all(dataset.join("images")).unwrap();
    fs::write(
        dataset.join("cameras.txt"),
        "1 PINHOLE 128 100 200.0 180.0 64.0 50.0\n",
    )
    .unwrap();
    let mut images = String::from("# images\n");
    for i in 0..16 {
        let name = format!("{i:06}.png");
        fs::copy(
            tiny.join("images/tiny.png"),
            dataset.join("images").join(&name),
        )
        .unwrap();
        images.push_str(&format!(
            "{id} 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1 {name}\n\n",
            id = i + 1
        ));
    }
    fs::write(dataset.join("images.txt"), images).unwrap();
    fs::copy(tiny.join("points3D.txt"), dataset.join("points3D.txt")).unwrap();
    let config = dir.join("supported.json");
    write_supported_config(&config);
    let out = run(
        &[
            "train",
            "--dataset",
            dataset.to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--steps",
            "1",
            "--eval-mode",
            "interval",
            "--eval-interval",
            "8",
            "--diagnostic-eval-index",
            "1",
        ],
        Duration::from_secs(60),
    );
    let _ = fs::remove_dir_all(&dir);
    assert_eq!(out.status.code(), Some(1));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("fixed-view index must belong exclusively to held-out eval split"),
        "stderr={err}"
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        !stdout
            .lines()
            .any(|l| json_event_name(l) == Some("SetupAdmitted"))
    );
}

#[test]
fn diagnostic_eval_index_out_of_range_rejects_before_setup() {
    let dir = temp_dir("diag-oob");
    let config = dir.join("supported.json");
    write_supported_config(&config);
    let out = run(
        &[
            "train",
            "--dataset",
            tiny_colmap().to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--steps",
            "1",
            "--diagnostic-eval-index",
            "99999",
        ],
        Duration::from_secs(60),
    );
    let _ = fs::remove_dir_all(&dir);
    assert_eq!(out.status.code(), Some(1));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        !stdout
            .lines()
            .any(|l| json_event_name(l) == Some("SetupAdmitted"))
    );
}

#[test]
fn diagnostic_eval_index_on_eval_split_emits_evaluated_when_gpu_available() {
    let tiny = tiny_colmap();
    let dir = temp_dir("diag-ok");
    let dataset = dir.join("ds");
    fs::create_dir_all(dataset.join("images")).unwrap();
    fs::write(
        dataset.join("cameras.txt"),
        "1 PINHOLE 128 100 200.0 180.0 64.0 50.0\n",
    )
    .unwrap();
    let mut images = String::from("# images\n");
    for i in 0..16 {
        let name = format!("{i:06}.png");
        fs::copy(
            tiny.join("images/tiny.png"),
            dataset.join("images").join(&name),
        )
        .unwrap();
        images.push_str(&format!(
            "{id} 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1 {name}\n\n",
            id = i + 1
        ));
    }
    fs::write(dataset.join("images.txt"), images).unwrap();
    fs::copy(tiny.join("points3D.txt"), dataset.join("points3D.txt")).unwrap();
    let config = dir.join("supported.json");
    write_supported_config(&config);
    let mut body = fs::read_to_string(&config).unwrap();
    for field in ["load_masks", "load_depths", "load_normals"] {
        body = body.replace(
            &format!("\"{field}\": true"),
            &format!("\"{field}\": false"),
        );
    }
    body = body.replace(
        "\"cap_max\": 64,",
        "\"cap_max\": 64, \"max_train_batch_size\": 1, \"view_sampling\": \"uniform\",",
    );
    fs::write(&config, body).unwrap();
    let out = run(
        &[
            "train",
            "--dataset",
            dataset.to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--steps",
            "2",
            "--eval-mode",
            "interval",
            "--eval-interval",
            "8",
            "--diagnostic-eval-index",
            "0",
        ],
        Duration::from_secs(180),
    );
    let _ = fs::remove_dir_all(&dir);
    match out.status.code() {
        Some(0) => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let events: Vec<_> = stdout.lines().filter_map(json_event_name).collect();
            assert_eq!(
                events,
                [
                    "SetupAdmitted",
                    "Started",
                    "StepCommitted",
                    "StepCommitted",
                    "Evaluated",
                    "Finished"
                ],
                "stdout={stdout}"
            );
            let evaluated = stdout
                .lines()
                .find(|line| json_event_name(line) == Some("Evaluated"))
                .unwrap();
            assert_eq!(json_f64_field(evaluated, "frame_index"), Some(0.0));
            assert_eq!(json_f64_field(evaluated, "steps_committed"), Some(2.0));
            assert!(json_f64_field(evaluated, "psnr").is_some_and(f64::is_finite));
            for step in stdout
                .lines()
                .filter(|line| json_event_name(line) == Some("StepCommitted"))
            {
                assert!(
                    json_f64_field(step, "retained_optimizer_device_bytes")
                        .is_some_and(|bytes| bytes > 0.0),
                    "{step}"
                );
            }
        }
        Some(1) => {
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none()
                    && stderr.contains("SP-GPU-001"),
                "required GPU diagnostic train failed: {stderr}"
            );
        }
        other => panic!(
            "unexpected exit {other:?}: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ),
    }
}

#[test]
fn eval_interval_with_config_interval_mode_accepted() {
    let dir = temp_dir("interval-cfg");
    let config = dir.join("supported.json");
    write_supported_config(&config);
    let body = fs::read_to_string(&config).unwrap().replacen(
        '{',
        "{\n  \"eval_mode\": \"interval\",\n  \"eval_interval\": 4,",
        1,
    );
    fs::write(&config, body).unwrap();

    let out = run(
        &[
            "train",
            "--dataset",
            tiny_colmap().to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--steps",
            "1",
            "--eval-interval",
            "8",
        ],
        Duration::from_secs(120),
    );
    let _ = fs::remove_dir_all(&dir);
    assert_ne!(
        out.status.code(),
        Some(2),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
}
