//! Single-asset transactions and one native Metal owner for all UI scenarios.
#[cfg(target_os = "macos")]
#[path = "../src/app.rs"]
#[allow(dead_code)]
mod app;

use pensieve_application::export::{Export, Failure, Format, Source, Stage};
use pensieve_brush::BrushPly;
use pensieve_engine::PackedGaussians;
use pensieve_io::{
    ply,
    ply_export::{PlyExportOptions, UpAxis},
    sog::{self, SogVersion},
};
use pensieve_scene::{AssetId, AssetPoints, Mat4, modifiers};
use std::{
    fs,
    path::Path,
    time::{Duration, Instant},
};

fn model(n: usize, k: usize) -> PackedGaussians {
    PackedGaussians::from_parts(
        n,
        k,
        [1., -2., 3., 1., 0., 0., 0., -1., -2., -3.].repeat(n),
        (0..n * k * 3).map(|i| (i % 119) as f32 / 128.).collect(),
        vec![-0.25; n],
    )
    .unwrap()
}
fn source(asset: &AssetPoints) -> Source {
    Source::capture(asset, asset.version()).unwrap()
}
fn wait(task: &Export) -> Result<(), Failure> {
    let now = Instant::now();
    let mut progress = 0;
    loop {
        let p = task.progress();
        assert!(p.percent >= progress && p.percent <= 100);
        progress = p.percent;
        if let Some(result) = p.result {
            assert!(!task.cancel());
            assert_eq!(task.progress().result.as_ref(), Some(&result));
            return result;
        }
        assert!(now.elapsed() < Duration::from_secs(60));
        std::thread::yield_now();
    }
}
fn clean(dir: &Path) {
    for entry in fs::read_dir(dir).unwrap() {
        let name = entry.unwrap().file_name();
        assert!(
            !name.to_string_lossy().starts_with(".pensieve-") || name == ".pensieve-foreign.tmp",
            "{name:?}"
        );
    }
}
fn evidence(path: &Path) {
    if let Some(out) = std::env::var_os("PENSIEVE_F2_EVIDENCE") {
        fs::copy(path, Path::new(&out).join(path.file_name().unwrap())).unwrap();
    }
}
fn ply_format(up_axis: UpAxis) -> Format {
    Format::Ply(PlyExportOptions {
        units_per_meter: 2.5,
        up_axis,
        ..Default::default()
    })
}

fn normalized(direction: [f32; 3]) -> [f32; 3] {
    let length = direction
        .into_iter()
        .map(|value| value * value)
        .sum::<f32>()
        .sqrt();
    direction.map(|value| value / length)
}

fn sh_basis(direction: [f32; 3]) -> [f32; 25] {
    let [x, y, z] = direction;
    let z2 = z * z;
    let fc1 = x * x - y * y;
    let fs1 = 2. * x * y;
    let fc2 = x * fc1 - y * fs1;
    let fs2 = x * fs1 + y * fc1;
    let fc3 = x * fc2 - y * fs2;
    let fs3 = x * fs2 + y * fc2;
    let p6 = 0.946_174_7 * z2 - 0.315_391_57;
    let p12 = z * (1.865_881_7 * z2 - 1.119_529);
    [
        0.282_094_8,
        -0.488_602_5 * y,
        0.488_602_5 * z,
        -0.488_602_5 * x,
        0.546_274_24 * fs1,
        -1.092_548_5 * z * y,
        p6,
        -1.092_548_5 * z * x,
        0.546_274_24 * fc1,
        -0.590_043_6 * fs2,
        1.445_305_7 * z * fs1,
        (-2.285_229 * z2 + 0.457_045_8) * y,
        p12,
        (-2.285_229 * z2 + 0.457_045_8) * x,
        1.445_305_7 * z * fc1,
        -0.590_043_6 * fc2,
        0.625_835_8 * fs3,
        -1.770_130_8 * z * fs2,
        (3.311_611_4 * z2 - 0.473_087_35) * fs1,
        z * (-4.683_326 * z2 + 2.007_139_6) * y,
        1.984_313_5 * z * p12 - 1.006_230_6 * p6,
        z * (-4.683_326 * z2 + 2.007_139_6) * x,
        (3.311_611_4 * z2 - 0.473_087_35) * fc1,
        -1.770_130_8 * z * fc2,
        0.625_835_8 * fc3,
    ]
}

fn sh_color(sh: &[f32], direction: [f32; 3]) -> [f32; 3] {
    let basis = sh_basis(direction);
    std::array::from_fn(|channel| {
        basis
            .into_iter()
            .enumerate()
            .map(|(coefficient, value)| value * sh[coefficient * 3 + channel])
            .sum()
    })
}

fn world_affine(linear: [f32; 9]) -> Mat4 {
    let [a, b, c, d, e, f, g, h, i] = linear;
    Mat4::from_cols_array(&[a, b, c, 0., d, e, f, 0., g, h, i, 0., 0., 0., 0., 1.])
}

#[test]
fn composed_world_shear_and_reflection_round_trip_preserves_sh_colour() {
    let root = tempfile::tempdir().unwrap();
    let asset = AssetPoints::trained(AssetId(44), model(1, 25), 39).unwrap();
    let source_sh = asset.parameters().sh().to_vec();
    for (name, linear) in [
        (
            "shear",
            [
                1.491_410_7,
                0.996_865_03,
                0.,
                -1.331_358_4,
                1.116_919_8,
                0.,
                0.,
                0.,
                0.8,
            ],
        ),
        ("reflection", [-1., 0., 0., 0., 1., 0., 0., 0., 1.]),
    ] {
        let path = root.path().join(format!("{name}.sog"));
        let world = world_affine(linear);
        let mut expected = asset.parameters().clone();
        modifiers::transform_matrix_preview(world, &mut expected).unwrap();
        let frozen = source(&asset).instance(world, [255; 3], 255);
        let composed = Source::compose(vec![frozen]).unwrap();
        wait(&Export::start(composed, Format::Sog(SogVersion::V3), path.clone()).unwrap()).unwrap();
        let decoded = sog::read(&path).unwrap().model;
        for (actual, expected) in decoded
            .transforms()
            .iter()
            .zip(expected.transforms())
            .chain(decoded.sh().iter().zip(expected.sh()))
        {
            assert!(
                (actual - expected).abs() < 1e-2,
                "{name} {actual} != {expected}"
            );
        }
        if name == "reflection" {
            for direction in [
                normalized([0.31, -0.44, 0.843]),
                normalized([-0.27, 0.59, 0.76]),
                normalized([0.88, 0.17, -0.44]),
            ] {
                let source_color =
                    sh_color(&source_sh, [-direction[0], direction[1], direction[2]]);
                let target_color = sh_color(decoded.sh(), direction);
                for (actual, expected) in target_color.into_iter().zip(source_color) {
                    assert!(
                        (actual - expected).abs() < 1e-2,
                        "{name} {actual} != {expected}"
                    );
                }
            }
        }
        clean(root.path());
    }
}

#[test]
fn binary_ply_known_frames_and_frozen_revision() {
    let root = tempfile::tempdir().unwrap();
    let mut asset = AssetPoints::trained(AssetId(42), model(2, 4), 37).unwrap();
    let version = asset.version();
    let original = asset.parameters().clone();
    let h = std::f32::consts::FRAC_1_SQRT_2;
    for (axis, xyz, q) in [
        (UpAxis::Y, [2.5, 5., -7.5], [0., 1., 0., 0.]),
        (UpAxis::NegY, [2.5, -5., 7.5], [1., 0., 0., 0.]),
        (UpAxis::Z, [2.5, 7.5, 5.], [h, -h, 0., 0.]),
    ] {
        let path = root.path().join(format!("axis-{}.ply", axis.label()));
        let job = Export::start(source(&asset), ply_format(axis), path.clone()).unwrap();
        wait(&job).unwrap();
        let bytes = fs::read(&path).unwrap();
        assert!(bytes.starts_with(b"ply\nformat binary_little_endian 1.0\n"));
        let header = String::from_utf8_lossy(&bytes);
        assert!(header.contains(&format!("Pensieve up axis: {}", axis.label())));
        assert!(header.contains("asset=42 topology=0 data=37") && header.contains("2.500000000"));
        let decoded = ply::read(&bytes, &BrushPly).unwrap();
        let p = decoded.point(0).unwrap();
        assert_eq!(decoded.len(), 2);
        assert_eq!(p.position, &xyz);
        assert_eq!(p.rotation_wxyz, &q);
        assert_eq!(*p.log_scale, [-1., -2., -3.].map(|s| s + 2.5f32.ln()));
        if axis == UpAxis::NegY {
            assert_eq!(decoded.sh(), original.sh());
        } else {
            assert!(decoded.sh().iter().all(|value| value.is_finite()));
        }
        assert_eq!(decoded.opacity_logits(), original.opacity_logits());
        assert_eq!(asset.parameters().transforms(), original.transforms());
        assert_eq!(asset.version(), version);
        println!(
            "PLY {} ×2.5 BrushPly decoded XYZ={xyz:?} WXYZ={q:?} scales={:?}",
            axis.label(),
            p.log_scale
        );
        evidence(&path);
    }
    let snapshot = source(&asset);
    let mut replacement = original.clone();
    replacement.transforms_mut()[0] = 999.;
    asset.replace_parameters(version, replacement).unwrap();
    assert!(matches!(
        Source::capture(&asset, version),
        Err(Failure::Source)
    ));
    let path = root.path().join("pinned.ply");
    wait(&Export::start(snapshot, ply_format(UpAxis::NegY), path.clone()).unwrap()).unwrap();
    assert_eq!(
        ply::read(&fs::read(path).unwrap(), &BrushPly)
            .unwrap()
            .transforms()[0],
        2.5
    );
    clean(root.path());
}

#[test]
fn binary_ply_rotates_world_sh1_to_sh4_without_changing_color() {
    let root = tempfile::tempdir().unwrap();
    let mut asset = AssetPoints::trained(AssetId(43), model(1, 25), 38).unwrap();
    let version = asset.version();
    let mut parameters = asset.parameters().clone();
    parameters.transforms_mut()[3..7].copy_from_slice(&[2., -1., 0.5, 0.25]);
    asset.replace_parameters(version, parameters).unwrap();
    let source_sh = asset.parameters().sh().to_vec();
    let source_quaternion = [2., -1., 0.5, 0.25];
    let norm = source_quaternion
        .into_iter()
        .map(|value| value * value)
        .sum::<f32>()
        .sqrt();
    let h = std::f32::consts::FRAC_1_SQRT_2;
    let source_direction = normalized([0.31, -0.44, 0.843]);
    for (axis, expected_position, expected_quaternion) in [
        (
            UpAxis::NegY,
            [2.5, -5., 7.5],
            [2. / norm, -1. / norm, 0.5 / norm, 0.25 / norm],
        ),
        (
            UpAxis::Y,
            [2.5, 5., -7.5],
            [1. / norm, 2. / norm, -0.25 / norm, 0.5 / norm],
        ),
        (
            UpAxis::Z,
            [2.5, 7.5, 5.],
            [h / norm, h * -3. / norm, h * 0.75 / norm, h * -0.25 / norm],
        ),
    ] {
        let path = root.path().join(format!("sh-{}.ply", axis.label()));
        wait(&Export::start(source(&asset), ply_format(axis), path.clone()).unwrap()).unwrap();
        let decoded = ply::read(&fs::read(&path).unwrap(), &BrushPly).unwrap();
        let point = decoded.point(0).unwrap();
        assert_eq!(point.position, &expected_position);
        for (actual, expected) in point.rotation_wxyz.iter().zip(expected_quaternion) {
            assert!(
                (actual - expected).abs() < 1e-6,
                "{axis:?} quaternion {actual} {expected}"
            );
        }
        for direction in [
            source_direction,
            normalized([-0.27, 0.59, 0.76]),
            normalized([0.88, 0.17, -0.44]),
        ] {
            let source_color = sh_color(&source_sh, direction);
            let target_direction = match axis {
                UpAxis::NegY => direction,
                UpAxis::Y => [direction[0], -direction[1], -direction[2]],
                UpAxis::Z => [direction[0], direction[2], -direction[1]],
                _ => unreachable!(),
            };
            let target_color = sh_color(decoded.sh(), target_direction);
            for (actual, expected) in target_color.into_iter().zip(source_color) {
                assert!(
                    (actual - expected).abs() < 1e-5,
                    "{axis:?} color {actual} {expected}"
                );
            }
        }
        assert!(decoded.sh().iter().all(|value| value.is_finite()));
        clean(root.path());
    }
}

#[test]
fn sog_round_trip_and_v2_rejects_sh4() {
    #[cfg(target_os = "macos")]
    use pensieve_ui::export::{Draft, Format as UiFormat, Sources, Stats};
    let root = tempfile::tempdir().unwrap();
    for (version, k) in [
        (SogVersion::V2, 16),
        (SogVersion::V3, 25),
        (SogVersion::V2, 25),
    ] {
        let path = root.path().join(format!("v{}-k{k}.sog", version.number()));
        let asset = AssetPoints::fresh(AssetId(7), model(17, k)).unwrap();
        let job = Export::start(source(&asset), Format::Sog(version), path.clone()).unwrap();
        if version == SogVersion::V2 && k == 25 {
            #[cfg(target_os = "macos")]
            assert_eq!(
                app::export::inspect(
                    &Draft {
                        path: path.display().to_string(),
                        format: UiFormat::SogV2,
                        ..Default::default()
                    },
                    Sources {
                        scene: Stats {
                            points: 17,
                            sh_count: 25
                        },
                        ..Default::default()
                    }
                )
                .errors,
                ["export.v2_sh4"]
            );
            assert_eq!(wait(&job), Err(Failure::V2Sh4));
            assert!(!path.exists());
            println!("v2 SH4 rejected at preflight and by worker");
        } else {
            wait(&job).unwrap();
            let bytes = fs::read(&path).unwrap();
            assert!(bytes.starts_with(b"PK\x03\x04"));
            assert!(
                bytes
                    .windows(12)
                    .any(|w| w == format!("\"version\": {}", version.number()).as_bytes())
            );
            let read = sog::read(&path).unwrap();
            assert_eq!(
                (
                    read.version,
                    read.count,
                    read.model.len(),
                    read.model.sh_count()
                ),
                (version, 17, 17, k)
            );
            assert!(
                read.model
                    .transforms()
                    .iter()
                    .chain(read.model.sh())
                    .chain(read.model.opacity_logits())
                    .all(|v| v.is_finite())
            );
            println!(
                "Independent SOG reader version={} points={} SH={} all finite",
                read.version.number(),
                read.count,
                k.isqrt() - 1
            );
            evidence(&path);
        }
        assert_eq!(asset.parameters().sh(), model(17, k).sh());
        clean(root.path());
    }
}

#[test]
fn cancellation_and_no_replace_during_writes() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let foreign = root.join(".pensieve-foreign.tmp");
    let path = root.join("result.ply");
    let bytes = b"\x00existing\xff\n";
    fs::write(&foreign, bytes).unwrap();
    let asset = AssetPoints::fresh(AssetId(8), model(250_000, 4)).unwrap();
    let version = asset.version();
    let old = asset.parameters().clone();
    let start = || Export::start(source(&asset), ply_format(UpAxis::Z), path.clone()).unwrap();
    for cancel in [true, false] {
        let task = start();
        let before = Instant::now();
        let p = loop {
            let progress = task.progress();
            assert!(progress.result.is_none() && before.elapsed() < Duration::from_secs(30));
            if progress.stage == Stage::Writing && progress.percent >= 2 {
                break progress;
            }
            std::thread::yield_now();
        };
        let temporary = fs::read_dir(root)
            .unwrap()
            .map(|e| e.unwrap().path())
            .find(|p| p != &foreign)
            .unwrap();
        let length = temporary.metadata().unwrap().len();
        assert!(length > 65536 && !path.exists());
        fs::write(&path, bytes).unwrap();
        if cancel {
            let sent = Instant::now();
            assert!(task.cancel());
            for _ in 0..32 {
                assert!(!task.cancel());
            }
            assert_eq!(wait(&task), Err(Failure::Cancelled));
            println!(
                "cancel after {length} bytes {}% +32 duplicates rejected, drained in {:?}",
                p.percent,
                sent.elapsed()
            );
        } else {
            assert_eq!(wait(&task), Err(Failure::Exists));
            println!("late target appeared after {length} bytes, refused no-replace commit");
        }
        assert!(!temporary.exists());
        assert_eq!(fs::read(&path).unwrap(), bytes);
        assert_eq!(wait(&start()), Err(Failure::Exists));
        assert_eq!(fs::read(&path).unwrap(), bytes);
        fs::remove_file(&path).unwrap();
        clean(root);
    }
    #[cfg(unix)]
    {
        let task = start();
        let now = Instant::now();
        while task.progress().percent < 2 {
            assert!(now.elapsed() < Duration::from_secs(30));
            std::thread::yield_now();
        }
        let staging = fs::read_dir(root)
            .unwrap()
            .map(|e| e.unwrap().path())
            .find(|p| p != &foreign)
            .unwrap();
        fs::remove_file(&staging).unwrap();
        fs::write(&staging, bytes).unwrap();
        assert!(matches!(wait(&task), Err(Failure::Io(_))));
        assert_eq!(fs::read(&staging).unwrap(), bytes);
        assert!(!path.exists());
        fs::remove_file(staging).unwrap();
        println!("replaced temporary pathname preserved, detached handle never published");
    }
    let sog_path = root.join("cancel.sog");
    let job = Export::start(
        source(&asset),
        Format::Sog(SogVersion::V3),
        sog_path.clone(),
    )
    .unwrap();
    let now = Instant::now();
    while job.progress().percent < 30 {
        assert!(job.progress().result.is_none() && now.elapsed() < Duration::from_secs(30));
        std::thread::yield_now();
    }
    let p = job.progress();
    assert_eq!(p.stage, Stage::Encoding);
    let sent = Instant::now();
    assert!(job.cancel() && !job.cancel());
    assert_eq!(wait(&job), Err(Failure::Cancelled));
    assert!(!sog_path.exists());
    println!(
        "SOG cancel during encoding {}% drained in {:?}",
        p.percent,
        sent.elapsed()
    );
    wait(&start()).unwrap();
    assert!(path.metadata().unwrap().len() > 20_000_000);
    assert_eq!(fs::read(foreign).unwrap(), bytes);
    assert_eq!(asset.version(), version);
    assert_eq!(asset.parameters().transforms(), old.transforms());
    assert_eq!(asset.parameters().sh(), old.sh());
    assert_eq!(asset.parameters().opacity_logits(), old.opacity_logits());
    clean(root);
}

#[test]
fn cancellation_publish_has_one_winner() {
    let dir = tempfile::tempdir().unwrap();
    let asset = AssetPoints::fresh(AssetId(10), model(30, 1)).unwrap();
    for i in 0..32 {
        let path = dir.path().join(format!("{i}.ply"));
        let task = Export::start(source(&asset), ply_format(UpAxis::Y), path.clone()).unwrap();
        if i % 2 == 0 {
            let deadline = Instant::now() + Duration::from_secs(10);
            while task.progress().percent < 98 {
                assert!(Instant::now() < deadline);
                std::thread::yield_now();
            }
        }
        let accepted = task.cancel();
        assert_eq!(
            wait(&task),
            if accepted {
                Err(Failure::Cancelled)
            } else {
                Ok(())
            }
        );
        assert_eq!(path.exists(), !accepted);
        clean(dir.path());
    }
}

#[cfg(target_os = "macos")]
mod metal {
    use super::*;
    use app::Desktop;
    use eframe::{
        App,
        egui::{self, Event, Id, Key, Pos2},
    };
    use pensieve_application::{
        pipeline::{Report, Status},
        viewer::{PointVersion, SceneState},
    };
    use pensieve_ui::{exit::ExitIntent, i18n, theme};

    struct Baseline {
        graph: SceneState,
        history: [usize; 3],
        revision: PointVersion,
        data: PackedGaussians,
        pins: pensieve_gpu::Holders,
    }
    impl Baseline {
        fn capture(d: &Desktop, revision: PointVersion) -> Self {
            let app = &d.native.app;
            let bridge = &app.scene_bridge;
            assert!(!app.exit_dirty());
            Self {
                graph: app.viewer.scene_state().unwrap(),
                history: [bridge.cursor(), bridge.undo_len(), bridge.redo_len()],
                revision,
                data: app
                    .viewer
                    .resolve(revision)
                    .unwrap()
                    .points()
                    .parameters()
                    .clone(),
                pins: app.viewer.gpu().asset_holders(revision.asset).unwrap(),
            }
        }
        fn check(&self, d: &Desktop) {
            let after = Self::capture(d, self.revision);
            assert_eq!(self.graph, after.graph);
            assert_eq!(self.history, after.history);
            assert_eq!(self.pins, after.pins);
            for (a, b) in [
                (self.data.transforms(), after.data.transforms()),
                (self.data.sh(), after.data.sh()),
                (self.data.opacity_logits(), after.data.opacity_logits()),
            ] {
                assert_eq!(a.as_ptr(), b.as_ptr());
                assert_eq!(a, b);
            }
            d.no_debug();
            println!(
                "frame={} unchanged source asset={} data={} points={} scene/selection/dirty=false history={:?} pins={:?}",
                d.ctx.cumulative_frame_nr(),
                self.revision.asset.0,
                self.revision.data,
                self.data.len(),
                self.history,
                self.pins
            );
        }
    }
    fn capture(d: &Desktop, name: &str) {
        if let Some(out) = std::env::var_os("PENSIEVE_F2_EVIDENCE") {
            let path = Path::new(&out).join(format!("{}-{name}.ppm", d.ctx.cumulative_frame_nr()));
            fs::write(path, d.composite_ppm()).unwrap();
        }
    }

    fn settle(d: &mut Desktop) {
        d.draw(vec![]);
        d.draw(vec![]);
    }
    fn click(d: &mut Desktop, label: &str) {
        d.click(d.label(label));
        settle(d);
    }
    fn busy(d: &Desktop) -> Option<(String, Pos2)> {
        d.labels
            .iter()
            .find(|(s, p)| p.y < 40. && (s.starts_with("Exporting ") || s.starts_with("导出中 ")))
            .cloned()
    }
    fn wait_done(d: &mut Desktop) {
        let started = Instant::now();
        while d.native.app.export_active() {
            assert!(
                started.elapsed() < Duration::from_secs(45),
                "{:?}",
                d.labels
            );
            d.draw(vec![]);
        }
        settle(d);
    }
    fn wizard(d: &mut Desktop, path: &Path, selected: bool, format: &str) {
        click(d, "Export");
        d.label("Export 3DGS model");
        if selected {
            click(d, "Selected models only");
        }
        if format == "v2" {
            click(d, "SOG v2   .sog\nLegacy engines · Up to SH3");
        } else if format != "v3" {
            click(d, "Standard binary PLY   .ply\nDCC interchange / archiving");
            click(d, format);
            let units = d.ctx.read_response(Id::new("export.units")).unwrap().rect;
            d.click(units.center());
            d.press(Key::A, true);
            d.draw(vec![Event::Text("2.5".into())]);
        }
        let edit = d.ctx.read_response(Id::new("export.path")).unwrap().rect;
        d.click(edit.center());
        d.draw(vec![Event::Text(path.display().to_string())]);
        settle(d);
        capture(d, "wizard");
        d.click(d.label("Start export"));
        assert!(d.native.app.export.is_none());
        settle(d);
    }
    fn guard(d: &mut Desktop, intent: ExitIntent, discard: bool) {
        if intent == ExitIntent::CloseWindow {
            let mut input = egui::RawInput::default();
            input
                .viewports
                .get_mut(&egui::ViewportId::ROOT)
                .unwrap()
                .events
                .push(egui::ViewportEvent::Close);
            d.native.raw_input_hook(&d.ctx, &mut input);
        } else {
            d.top_item(match intent {
                ExitIntent::NewProject => "New Project",
                ExitIntent::OpenProject => "Open Project",
                ExitIntent::Welcome => "Return to Welcome",
                _ => unreachable!(),
            });
        }
        settle(d);
        let pending = d.native.app.exit_guard.pending().unwrap();
        assert_eq!(pending.intent, intent);
        assert!(pending.active_task && !pending.dirty);
        d.label("A task is still running. Choose how to proceed.");
        capture(d, &format!("guard-{intent:?}"));
        let action = if discard {
            "Discard and leave"
        } else {
            "Cancel"
        };
        let p = d
            .labels
            .iter()
            .find(|(s, p)| s == action && p.y < 600.)
            .unwrap()
            .1;
        d.click(p);
        settle(d);
        assert!(d.native.app.exit_guard.pending().is_none());
        println!(
            "B9 frame={} {intent:?} active / clean -> {action}",
            d.ctx.cumulative_frame_nr()
        );
    }
    fn train_fixture(d: &mut Desktop) -> PointVersion {
        // Synthetic terminal trainer output. Use the same Brush-backed store,
        // finish_at and Report as pipeline.rs. No solver or training run here.
        let n = 196608;
        let mut rows = model(n, 16);
        for (i, t) in rows
            .transforms_mut()
            .as_chunks_mut::<10>()
            .0
            .iter_mut()
            .enumerate()
        {
            t[0] = (i % 512) as f32 / 512.;
            t[1] = (i / 512) as f32 / 512.;
            t[7..].fill(-10.);
        }
        let app = &mut d.native.app;
        let mut upload = app.assets.begin(AssetId(231), n, 16, n).unwrap();
        upload.write(&rows, || {}).unwrap();
        let version = upload.finish_at(37).unwrap().publish().unwrap();
        app.viewer.import(version, "Photos step 37".into()).unwrap();
        let mut report = Report::failed(String::new());
        report.status = Status::Succeeded;
        report.stage = pensieve_application::pipeline::Stage::Finished;
        report.step = 37;
        report.reason = None;
        report.version = Some(version);
        report.points = n;
        app.result = Some(report);
        settle(d);
        let name = d
            .labels
            .iter()
            .find(|(s, _)| s.ends_with("  Photos step 37"))
            .unwrap()
            .0
            .clone();
        click(d, &name);
        assert_eq!(d.native.app.export_sources().selected.points, n);
        version
    }

    #[test]
    fn single_asset_native_metal_frames() {
        i18n::validate_catalog().unwrap();
        app::top_metal_frames(|d, root| {
            let input = root.join("xyz.ply");
            let mut ply = String::from("ply\nformat binary_little_endian 1.0\nelement vertex 1\n");
            for field in
                "x y z rot_0 rot_1 rot_2 rot_3 scale_0 scale_1 scale_2 opacity f_dc_0 f_dc_1 f_dc_2"
                    .split_whitespace()
            {
                ply.push_str(&format!("property float {field}\n"));
            }
            let mut bytes = (ply + "end_header\n").into_bytes();
            for value in [
                1f32, -2., 3., 1., 0., 0., 0., -1., -2., -3., -0.25, 0.1, 0.2, 0.3,
            ] {
                bytes.extend(value.to_le_bytes());
            }
            fs::write(&input, &bytes).unwrap();
            d.drop_model(input.clone());
            settle(d);
            let imported = d.native.app.viewer.selected_asset().unwrap().version;
            d.press(Key::S, true);
            d.enter_path(&root.join("original.pensieve"), "Save Project");
            d.wait_save();
            let before = Baseline::capture(d, imported);
            for (axis, expected) in [("+Y", [2.5, 5., -7.5]), ("-Y", [2.5, -5., 7.5])] {
                let other = root.join(format!("wizard-{axis}.ply"));
                wizard(d, &other, false, axis);
                wait_done(d);
                let decoded = ply::read(&fs::read(&other).unwrap(), &BrushPly).unwrap();
                assert_eq!(*decoded.point(0).unwrap().position, expected);
                evidence(&other);
                before.check(d);
            }
            let path = root.join("wizard.ply");
            wizard(d, &path, false, "+Z");
            wait_done(d);
            let data = fs::read(&path).unwrap();
            let decoded = ply::read(&data, &BrushPly).unwrap();
            assert_eq!(*decoded.point(0).unwrap().position, [2.5, 7.5, 5.]);
            evidence(&path);
            println!(
                "DLG-12/13 three native wizard exports +Y/-Y/+Z x2.5, independent BrushPly coordinates matched"
            );
            assert!(String::from_utf8_lossy(&data).contains("Pensieve up axis: +Z"));
            assert_eq!(d.colors("Export complete")[0].1, theme::SUCCESS);
            capture(d, "toast-en");
            d.top_item("ZH");
            settle(d);
            assert_eq!(d.colors("导出完成")[0].1, theme::SUCCESS);
            capture(d, "toast-zh");
            d.top_item("EN");
            settle(d);
            d.tool("Tasks");
            settle(d);
            click(d, "Locate result");
            d.click(d.label("Copy Path"));
            assert_eq!(d.copied.as_deref(), path.to_str());
            click(d, "Clear completed exports");
            assert!(!d.has("Clear completed exports"));
            assert_eq!(fs::read(&path).unwrap(), data);
            before.check(d);
            wizard(d, &path, false, "+Z");
            wait_done(d);
            d.label("File already exists. Confirm overwrite to continue.");
            capture(d, "failure");
            d.click(d.label("Copy details"));
            let diag: serde_json::Value = serde_json::from_str(d.copied.as_ref().unwrap()).unwrap();
            assert_eq!(diag["source"], "export");
            assert_eq!(diag["reason"], "export.exists");
            assert_eq!(diag["path"], path.to_str().unwrap());
            assert_eq!(diag["version"]["asset"], imported.asset.0);
            println!("DRAW-10 copied {diag}");
            click(d, "Close");
            assert_eq!(fs::read(&path).unwrap(), data);
            before.check(d);
            let legacy = root.join("legacy.sog");
            wizard(d, &legacy, false, "v2");
            wait_done(d);
            assert_eq!(sog::read(&legacy).unwrap().version, SogVersion::V2);
            before.check(d);
            let retry = root.join("retry.sog");
            wizard(d, &retry, false, "v3");
            wait_done(d);
            assert_eq!(sog::read(&retry).unwrap().version, SogVersion::V3);
            before.check(d);
            click(d, "Clear completed exports");
            d.tool("Tasks");
            settle(d);
            let trained = train_fixture(d);
            d.save_as_shortcut();
            d.enter_path(&root.join("trained.pensieve"), "Save Project");
            d.wait_save();
            settle(d);
            let training = Baseline::capture(d, trained);
            let big = root.join("in-progress.sog");
            wizard(d, &big, true, "v3");
            let (first, pos) = busy(d).expect("TOP-12 must show progress");
            let frame = d.ctx.cumulative_frame_nr();
            d.click(pos);
            settle(d);
            let start = Instant::now();
            while busy(d).is_some_and(|(s, _)| s == first) {
                assert!(start.elapsed() < Duration::from_secs(20));
                d.draw(vec![]);
            }
            let (next, _) = busy(d).unwrap();
            assert_ne!(first, next);
            assert!(d.native.app.sampled.is_some());
            println!(
                "TOP-12 frame {frame} {first} -> frame {} {next}, viewport sampled",
                d.ctx.cumulative_frame_nr()
            );
            d.label("Encoding");
            capture(d, "progress");
            for intent in [
                ExitIntent::CloseWindow,
                ExitIntent::NewProject,
                ExitIntent::OpenProject,
                ExitIntent::Welcome,
            ] {
                guard(d, intent, false);
                assert!(d.native.app.export_active());
            }
            d.top_item("ZH");
            settle(d);
            assert!(busy(d).unwrap().0.starts_with("导出中 "));
            capture(d, "progress-zh");
            d.click(d.label("取消"));
            wait_done(d);
            d.label("已取消");
            capture(d, "cancelled");
            assert!(!big.exists());
            clean(root);
            training.check(d);
            d.top_item("EN");
            settle(d);
            click(d, "Clear completed exports");
            let manual = root.join("photos.ply");
            d.native
                .app
                .set_ply_export_path(manual.display().to_string());
            click(d, "Export PLY");
            wait_done(d);
            assert!(
                String::from_utf8_lossy(&fs::read(&manual).unwrap()[..1024])
                    .contains("asset=231 topology=0 data=37")
            );
            d.label("Export complete");
            capture(d, "photo-result");
            training.check(d);
            click(d, "Clear completed exports");
            assert!(manual.is_file());
            d.native.app.set_sog_export_path(big.display().to_string());
            click(d, "Export SOG");
            assert!(busy(d).is_some());
            guard(d, ExitIntent::Welcome, true);
            wait_done(d);
            assert!(d.native.app.viewer.project().is_none());
            assert!(!big.exists());
            clean(root);
            assert_eq!(fs::read(&path).unwrap(), data);
            d.label("Open file…");
            assert_eq!(fs::read(&input).unwrap(), bytes);
            println!(
                "F2 PASS export and photos, cancellation drained before Welcome, retained files, frames={}",
                d.ctx.cumulative_frame_nr()
            );
        });
    }
}
