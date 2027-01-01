use pensieve_application::pipeline::{
    BatchConfig, DEFAULT_MAX_FRAMES, Error, InspectionSummary, JobConfig, MAX_VIDEO_FRAMES,
    MIN_VIDEO_FRAMES, Observer, Pipeline, Solver, Stage, Status, VideoTools,
    extract_video_frames_in, extract_video_frames_with_tools, headless, is_video_path, run_queue,
    stage_photos,
};
use pensieve_core::Cancellation;
use serde_json::json;
use std::{
    ffi::OsStr,
    fs,
    path::{Path, PathBuf},
    process::Command,
    thread,
    time::{Duration, Instant},
};

fn real_ffmpeg() -> PathBuf {
    VideoTools::discover()
        .expect("ffmpeg must be installed (e.g. /opt/homebrew/bin/ffmpeg) for video_ingest tests")
        .ffmpeg
}

fn generate_color_ramp_mp4(ffmpeg: &Path, out: &Path, duration_secs: u32, fps: u32) {
    // Red channel increases linearly from 0 to 255 over `duration_secs`; blue
    // decreases from 255 to 0. Inspecting pixel RGB proves full-duration sampling.
    let filter = format!(
        "color=c=black:s=320x240:r={fps}:d={duration_secs},geq=r='clip(255*T/{duration_secs},0,255)':g='128':b='clip(255*(1-T/{duration_secs}),0,255)'"
    );
    let status = Command::new(ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
        ])
        .arg(&filter)
        .args(["-pix_fmt", "yuv420p"])
        .arg(out)
        .status()
        .expect("spawn ffmpeg for mp4 fixture");
    assert!(status.success(), "ffmpeg failed generating mp4 fixture");
}

fn generate_rotated_mov(ffmpeg: &Path, dir: &Path, out: &Path) {
    let raw = dir.join("raw_unrotated.mov");
    let status = Command::new(ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=24:duration=4",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&raw)
        .status()
        .expect("spawn ffmpeg for raw mov");
    assert!(status.success(), "ffmpeg failed generating raw mov");

    // Remux with display_rotation=90 side data, matching portrait phone MOV files.
    let status = Command::new(ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-display_rotation",
            "90",
            "-i",
        ])
        .arg(&raw)
        .args(["-c", "copy"])
        .arg(out)
        .status()
        .expect("spawn ffmpeg for rotated mov");
    assert!(status.success(), "ffmpeg failed remuxing rotated mov");
}

fn generate_short_mp4(ffmpeg: &Path, out: &Path, frame_count: u32, fps: u32) {
    let status = Command::new(ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            &format!("testsrc2=size=320x240:rate={fps}:duration=2"),
            "-frames:v",
            &frame_count.to_string(),
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(out)
        .status()
        .expect("spawn ffmpeg for short mp4");
    assert!(status.success(), "ffmpeg failed generating short mp4");
}

fn mean_red_blue(path: &Path) -> (f64, f64) {
    let (img, _) = pensieve_io::media::decode(path).expect("decode extracted png");
    let rgb = img.into_rgb8();
    let mut r_sum = 0u64;
    let mut b_sum = 0u64;
    let pixels = u64::from(rgb.width()) * u64::from(rgb.height());
    for p in rgb.pixels() {
        r_sum += u64::from(p[0]);
        b_sum += u64::from(p[2]);
    }
    (r_sum as f64 / pixels as f64, b_sum as f64 / pixels as f64)
}

#[test]
fn mp4_uniform_extraction_spans_full_duration_and_passes_stage_with_and_without_ffprobe() {
    let ffmpeg = real_ffmpeg();
    let root = tempfile::tempdir().unwrap();
    let mp4 = root.path().join("orbit_8s.mp4");
    generate_color_ramp_mp4(&ffmpeg, &mp4, 8, 30);

    let temp_parent = root.path().join("scratch");
    fs::create_dir(&temp_parent).unwrap();

    // 1. Default discovery (with ffprobe)
    let extracted =
        extract_video_frames_in(&mp4, 10, &temp_parent, &Cancellation::default()).unwrap();
    assert!(
        (MIN_VIDEO_FRAMES as usize..=10).contains(&extracted.frames().len()),
        "got {} frames",
        extracted.frames().len()
    );
    assert_eq!(extracted.frames().len(), 10);

    // First frame should be near t=0 (low red, high blue); last frame near t>=6.5s (high red, low blue).
    let (first_r, first_b) = mean_red_blue(&extracted.frames()[0]);
    let (mid_r, _) = mean_red_blue(&extracted.frames()[extracted.frames().len() / 2]);
    let (last_r, last_b) = mean_red_blue(extracted.frames().last().unwrap());
    assert!(
        first_r < 40.0 && first_b > 200.0,
        "first frame not near start: r={first_r}, b={first_b}"
    );
    assert!(
        mid_r > first_r + 60.0 && last_r > mid_r + 50.0,
        "frames not monotonically progressing across clip: first_r={first_r}, mid_r={mid_r}, last_r={last_r}"
    );
    assert!(
        last_r > 200.0 && last_b < 60.0,
        "last frame did not reach tail of 8s clip: r={last_r}, b={last_b}"
    );

    // Every frame shares identical aspect ratio and passes real solver::stage().
    let staged = root.path().join("staged_mp4");
    let hashes = stage_photos(extracted.dir(), &staged, &Cancellation::default()).unwrap();
    assert_eq!(hashes.len(), extracted.frames().len());

    // Dropping ExtractedFrames removes its temporary folder cleanly.
    drop(extracted);
    assert_eq!(fs::read_dir(&temp_parent).unwrap().count(), 0);

    // 2. Fallback without ffprobe (`ffprobe: None`) must still uniformly sample the entire 8s clip.
    let tools_no_probe = VideoTools {
        ffmpeg: ffmpeg.clone(),
        ffprobe: None,
    };
    let extracted_fallback = extract_video_frames_with_tools(
        &mp4,
        8,
        &tools_no_probe,
        Some(&temp_parent),
        &Cancellation::default(),
    )
    .unwrap();
    assert_eq!(extracted_fallback.frames().len(), 8);
    let (fb_first_r, _) = mean_red_blue(&extracted_fallback.frames()[0]);
    let (fb_last_r, _) = mean_red_blue(extracted_fallback.frames().last().unwrap());
    assert!(
        fb_first_r < 40.0 && fb_last_r > 190.0,
        "fallback without ffprobe failed to span video: first_r={fb_first_r}, last_r={fb_last_r}"
    );
    drop(extracted_fallback);
    assert_eq!(fs::read_dir(&temp_parent).unwrap().count(), 0);
}

#[test]
fn rotated_mov_autorotates_upright_with_consistent_aspect_and_passes_stage() {
    let ffmpeg = real_ffmpeg();
    let root = tempfile::tempdir().unwrap();
    let mov = root.path().join("portrait_clip.MOV");
    assert!(is_video_path(&mov));
    generate_rotated_mov(&ffmpeg, root.path(), &mov);

    let temp_parent = root.path().join("scratch");
    fs::create_dir(&temp_parent).unwrap();

    let extracted =
        extract_video_frames_in(&mov, 6, &temp_parent, &Cancellation::default()).unwrap();
    assert!((MIN_VIDEO_FRAMES as usize..=6).contains(&extracted.frames().len()));

    let mut dims = None;
    for frame in extracted.frames() {
        let (img, _) = pensieve_io::media::decode(frame).unwrap();
        let (w, h) = (img.width(), img.height());
        assert_eq!(
            (w, h),
            (180, 320),
            "expected autorotated upright 180x320 frame from 320x180 rot-90 MOV"
        );
        if let Some(prev) = dims {
            assert_eq!(prev, (w, h));
        }
        dims = Some((w, h));
    }

    let staged = root.path().join("staged_mov");
    let hashes = stage_photos(extracted.dir(), &staged, &Cancellation::default()).unwrap();
    assert_eq!(hashes.len(), extracted.frames().len());
    let (staged_img, _) = pensieve_io::media::decode(&staged.join("000.png")).unwrap();
    assert!(
        staged_img.width() < staged_img.height(),
        "staged portrait frame should remain upright: {}x{}",
        staged_img.width(),
        staged_img.height()
    );
    drop(extracted);
    assert_eq!(fs::read_dir(&temp_parent).unwrap().count(), 0);
}

#[test]
fn short_clip_avoids_duplication_and_single_frame_or_corrupt_video_cleans_up_temp_dir() {
    let ffmpeg = real_ffmpeg();
    let root = tempfile::tempdir().unwrap();
    let temp_parent = root.path().join("scratch");
    fs::create_dir(&temp_parent).unwrap();

    // Short 6-frame clip with max_frames=32 should NOT duplicate frames up to 32.
    let short_mp4 = root.path().join("short_6f.mp4");
    generate_short_mp4(&ffmpeg, &short_mp4, 6, 12);
    let extracted =
        extract_video_frames_in(&short_mp4, 32, &temp_parent, &Cancellation::default()).unwrap();
    assert_eq!(extracted.frames().len(), 6);
    let staged = root.path().join("staged_short");
    assert_eq!(
        stage_photos(extracted.dir(), &staged, &Cancellation::default())
            .unwrap()
            .len(),
        6
    );
    drop(extracted);
    assert_eq!(fs::read_dir(&temp_parent).unwrap().count(), 0);

    // Single-frame clip (< 2 frames) must fail cleanly and leave zero temp files.
    let one_frame = root.path().join("single_frame.mp4");
    generate_short_mp4(&ffmpeg, &one_frame, 1, 10);
    let err = extract_video_frames_in(&one_frame, 32, &temp_parent, &Cancellation::default())
        .err()
        .expect("single-frame video should fail");
    assert!(
        err.to_string().contains("fewer than 2 frames"),
        "unexpected error: {err}"
    );
    assert_eq!(
        fs::read_dir(&temp_parent).unwrap().count(),
        0,
        "temp dir leaked after <2 frames error"
    );

    // Corrupted video must fail cleanly and leave zero temp files.
    let corrupt = root.path().join("corrupt.mp4");
    fs::write(&corrupt, b"not a real video container payload").unwrap();
    let err = extract_video_frames_in(&corrupt, 16, &temp_parent, &Cancellation::default())
        .err()
        .expect("corrupt video should fail");
    assert!(
        !err.to_string().is_empty(),
        "corrupt video error should not be empty"
    );
    assert_eq!(
        fs::read_dir(&temp_parent).unwrap().count(),
        0,
        "temp dir leaked after corrupt video error"
    );
}

#[test]
fn cancellation_during_video_extraction_kills_process_and_cleans_temp_dir() {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let root = tempfile::tempdir().unwrap();
        let temp_parent = root.path().join("scratch");
        fs::create_dir(&temp_parent).unwrap();
        let video = root.path().join("slow.mp4");
        fs::write(&video, b"dummy").unwrap();
        let marker = root.path().join("started");

        let fake_ffmpeg = root.path().join("fake_ffmpeg.sh");
        fs::write(
            &fake_ffmpeg,
            format!(
                "#!/bin/sh\n/usr/bin/touch '{}'\n/bin/sleep 60 &\nwait\n",
                marker.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&fake_ffmpeg, fs::Permissions::from_mode(0o700)).unwrap();

        let tools = VideoTools {
            ffmpeg: fake_ffmpeg,
            ffprobe: None,
        };
        let cancel = Cancellation::default();
        let cancel_bg = cancel.clone();
        let marker_bg = marker.clone();
        let canceller = thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(5);
            while !marker_bg.exists() && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(10));
            }
            cancel_bg.cancel();
        });

        let started = Instant::now();
        let result =
            extract_video_frames_with_tools(&video, 16, &tools, Some(&temp_parent), &cancel);
        canceller.join().unwrap();
        assert!(result.is_err(), "expected cancellation error");
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "cancellation took too long: {:?}",
            started.elapsed()
        );
        assert_eq!(
            fs::read_dir(&temp_parent).unwrap().count(),
            0,
            "temp dir leaked after cancellation"
        );
    }
}

#[test]
fn video_tool_discovery_handles_missing_ffmpeg_override_and_homebrew_fallback() {
    // Missing everywhere -> actionable error mentioning ffmpeg & PENSIEVE_FFMPEG.
    let err = VideoTools::discover_with(None, None, Some(OsStr::new("")), &[]).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("ffmpeg") && msg.contains("PENSIEVE_FFMPEG"),
        "unexpected missing-ffmpeg error: {msg}"
    );

    // Invalid PENSIEVE_FFMPEG override -> clear error mentioning PENSIEVE_FFMPEG.
    let err = VideoTools::discover_with(
        Some(OsStr::new("/nonexistent/pensieve/ffmpeg")),
        None,
        Some(OsStr::new("")),
        &[],
    )
    .unwrap_err();
    assert!(err.to_string().contains("PENSIEVE_FFMPEG"));

    // Empty PATH with fallback dir containing real ffmpeg (macOS Finder launch case).
    let real = real_ffmpeg();
    let dir = real.parent().unwrap();
    let found = VideoTools::discover_with(None, None, Some(OsStr::new("")), &[dir]).unwrap();
    assert_eq!(found.ffmpeg, dir.join("ffmpeg"));
    assert!(found.ffprobe.is_some());

    // Explicit PENSIEVE_FFMPEG resolves sibling ffprobe automatically.
    let found =
        VideoTools::discover_with(Some(real.as_os_str()), None, Some(OsStr::new("")), &[]).unwrap();
    assert_eq!(found.ffmpeg, real);
    assert!(found.ffprobe.is_some());
}

#[test]
fn job_config_max_frames_validation_and_backward_compatibility() {
    // Old job.json without max_frames deserializes cleanly and keeps serialization identical.
    let legacy = json!({"photos": "photos", "output_dir": "out", "steps": 1});
    let job: JobConfig = serde_json::from_value(legacy).unwrap();
    assert_eq!(job.max_frames, None);
    assert_eq!(job.max_frames().unwrap(), DEFAULT_MAX_FRAMES);
    job.validate().unwrap();
    let serialized = serde_json::to_value(&job).unwrap();
    assert!(serialized.get("max_frames").is_none());

    // Valid bounds 2..=64 pass validation and round-trip.
    for valid in [MIN_VIDEO_FRAMES, 16, DEFAULT_MAX_FRAMES, MAX_VIDEO_FRAMES] {
        let mut cfg = job.clone();
        cfg.max_frames = Some(valid);
        assert_eq!(cfg.max_frames().unwrap(), valid);
        cfg.validate().unwrap();
        let roundtrip: JobConfig =
            serde_json::from_slice(&serde_json::to_vec(&cfg).unwrap()).unwrap();
        assert_eq!(roundtrip, cfg);
    }

    // Out-of-range values (< 2 or > 64) fail validation before starting any GPU/solver.
    let root = tempfile::tempdir().unwrap();
    for invalid in [0, 1, 65, 1000] {
        let mut cfg = job.clone();
        cfg.max_frames = Some(invalid);
        let err = cfg.validate().unwrap_err().to_string();
        assert!(err.contains("max_frames"), "unexpected error: {err}");

        let out_dir = root.path().join(format!("out_{invalid}"));
        let raw = json!({
            "photos": "clip.mp4",
            "output_dir": out_dir,
            "steps": 1,
            "max_frames": invalid
        });
        let raw_text = raw.to_string();
        let batch = BatchConfig::single(raw_text.as_bytes()).unwrap();
        let queue = run_queue(batch).unwrap();
        assert_eq!(queue.exit_code, 1);
        assert_eq!(queue.jobs[0].report.status, Status::Failed);
        assert_eq!(queue.jobs[0].report.stage, Stage::Config);
        assert!(!out_dir.exists());
    }
}

#[test]
fn pipeline_extracts_video_frames_and_completes_end_to_end_training_and_export() {
    struct SyntheticStereoSolver {
        expected_frames: usize,
    }
    impl Solver for SyntheticStereoSolver {
        fn name(&self) -> &'static str {
            "synthetic-video-stereo"
        }
        fn solve(&self, images: &Path, _: &Cancellation) -> Result<Vec<u8>, Error> {
            let mut paths: Vec<PathBuf> = fs::read_dir(images)?
                .filter_map(Result::ok)
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|ext| ext == "png"))
                .collect();
            paths.sort();
            assert_eq!(paths.len(), self.expected_frames);

            let decoded: Vec<_> = paths
                .iter()
                .map(|p| pensieve_io::media::decode(p).unwrap().0.into_rgb8())
                .collect();
            let (w, h) = (decoded[0].width() as usize, decoded[0].height() as usize);
            let disp = 4usize;
            let z = w as f64 / disp as f64;
            let views: Vec<_> = paths
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    json!({
                        "name": p.file_name().unwrap().to_str().unwrap(),
                        "size": [w, h],
                        "intrinsics": [[w as f64, 0.0, w as f64 / 2.0], [0.0, w as f64, h as f64 / 2.0], [0.0, 0.0, 1.0]],
                        "camera_to_world": [[1.0, 0.0, 0.0, i as f64], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
                    })
                })
                .collect();
            let min_x = (paths.len() * disp).max(24);
            let mut tracks = Vec::new();
            for y in (24..h.saturating_sub(24)).step_by(24) {
                for x in (min_x..w.saturating_sub(24)).step_by(24) {
                    let xyz = [
                        (x as f64 - w as f64 / 2.0) * z / w as f64,
                        (y as f64 - h as f64 / 2.0) * z / w as f64,
                        z,
                    ];
                    let track: Vec<_> = decoded
                        .iter()
                        .enumerate()
                        .map(|(i, img)| {
                            let px = x - i * disp;
                            let rgb = img.get_pixel(px as u32, y as u32).0;
                            json!({
                                "view": i,
                                "pixel": [px, y],
                                "xyz": xyz,
                                "rgb": [rgb[0], rgb[1], rgb[2]],
                            })
                        })
                        .collect();
                    tracks.push(track);
                }
            }
            Ok(serde_json::to_vec(&json!({
                "grid": [w, h],
                "views": views,
                "tracks": tracks,
            }))?)
        }
    }
    #[derive(Default)]
    struct StageRecorder {
        stages: Vec<Stage>,
        confirmations: usize,
    }
    impl Observer for StageRecorder {
        fn stage(&mut self, stage: Stage) {
            self.stages.push(stage);
        }
        fn confirm_inspection(&mut self, _: &InspectionSummary) -> bool {
            self.confirmations += 1;
            true
        }
    }
    struct RejectConfirmation;
    impl Observer for RejectConfirmation {
        fn confirm_inspection(&mut self, _: &InspectionSummary) -> bool {
            false
        }
    }

    let ffmpeg = real_ffmpeg();
    let root = tempfile::tempdir().unwrap();
    let mp4 = root.path().join("scene.mp4");
    generate_color_ramp_mp4(&ffmpeg, &mp4, 4, 24);

    let (gpu, brush) = headless().unwrap();
    let pipeline = Pipeline {
        gpu: &gpu,
        brush: &brush,
        solver: &SyntheticStereoSolver { expected_frames: 6 },
    };
    let output_dir = root.path().join("scene_pensieve");
    let config = JobConfig {
        photos: mp4,
        output_dir: output_dir.clone(),
        steps: 2,
        export_path: Some("model.ply".into()),
        sog_path: None,
        sog_version: None,
        cancel_file: None,
        max_frames: Some(6),
    };
    let mut recorder = StageRecorder::default();
    let report = pipeline.run(
        &config,
        pensieve_core::AssetId(1),
        &Cancellation::default(),
        &mut recorder,
    );
    if let Some(version) = report.version {
        gpu.release_asset(version.asset).unwrap();
    }
    assert_eq!(
        report.status,
        Status::Succeeded,
        "pipeline failed: {:?}",
        report.reason
    );
    assert_eq!(report.stage, Stage::Finished);
    assert_eq!(report.step, 2);
    assert!(report.points > 0);
    assert!(report.loss.is_some_and(f32::is_finite));
    assert!(output_dir.join("model.ply").is_file());
    assert!(output_dir.join("evaluation.json").is_file());
    assert_eq!(
        recorder.stages,
        vec![
            Stage::ExtractingFrames,
            Stage::Preparing,
            Stage::Solving,
            Stage::Inspecting,
            Stage::Training,
            Stage::Evaluating,
            Stage::Exporting,
        ]
    );
    assert_eq!(recorder.confirmations, 1);

    let rejected_output = root.path().join("rejected_pensieve");
    let rejected_config = JobConfig {
        output_dir: rejected_output.clone(),
        ..config
    };
    let mut reject = RejectConfirmation;
    let rejected = pipeline.run(
        &rejected_config,
        pensieve_core::AssetId(2),
        &Cancellation::default(),
        &mut reject,
    );
    assert_eq!(rejected.status, Status::Failed);
    assert_eq!(rejected.stage, Stage::Inspecting);
    assert!(
        rejected
            .reason
            .as_deref()
            .is_some_and(|reason| reason.contains("inspection confirmation is required"))
    );
    assert!(!rejected_output.exists());
}
