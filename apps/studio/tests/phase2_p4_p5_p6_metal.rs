#![cfg(target_os = "macos")]
#![allow(dead_code)]

//! Release Metal coverage for recovery selection, Busy reader/clone behavior,
//! and the Studio media reconnect transaction boundary.

#[path = "../src/app.rs"]
mod app;

use app::{Studio, setup};
use eframe::{App, egui, egui_wgpu, wgpu};
use pensieve_editor::document::{Document, Instance, Kind, Node, Scene};
use pensieve_engine::PackedGaussians;
use pensieve_gpu::Gpu;
use pensieve_gpu::Source;
use pensieve_project::{MediaKind, Project, Workflow, save_generation::Startup};
use pensieve_scene::{AssetId, AssetPoints};
use std::{
    collections::BTreeMap,
    io::Write,
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

fn model() -> PackedGaussians {
    PackedGaussians::from_parts(
        1,
        1,
        vec![0., 0., 2., 1., 0., 0., 0., -2., -2., -2.],
        vec![0.2, -0.1, 0.4],
        vec![0.3],
    )
    .unwrap()
}

fn tree_bytes(root: &Path) -> BTreeMap<std::path::PathBuf, Vec<u8>> {
    fn visit(path: &Path, out: &mut BTreeMap<std::path::PathBuf, Vec<u8>>) {
        for entry in std::fs::read_dir(path).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            if path.is_dir() {
                visit(&path, out);
            } else {
                let bytes = std::fs::read(&path).unwrap();
                out.insert(path, bytes);
            }
        }
    }
    let mut out = BTreeMap::new();
    visit(root, &mut out);
    out
}

fn populated_project(path: &Path) {
    let parameters = model();
    let asset = AssetId(77);
    Project::create_populated(path, "p4-p5-p6-fixture", "fixture", |project| {
        let points = AssetPoints::fresh(asset, parameters.clone()).unwrap();
        project.save_gaussian_asset(&points, Default::default(), 65_536)?;
        let mut scene = Scene {
            id: 77,
            ..Default::default()
        };
        scene.nodes.push(Node::new(1, None, "Models", Kind::Group));
        scene.nodes.push(Node::new(
            2,
            Some(1),
            "fixture",
            Kind::Instance(Instance::new(points.version())),
        ));
        let document = Document::new(
            scene,
            vec![Arc::new(AssetPoints::fresh(asset, parameters).unwrap())],
        )
        .map_err(pensieve_project::ProjectError::Invalid)?;
        project.save_scene(&document, &Workflow::default())?;
        Ok(())
    })
    .unwrap();
}

fn media_project(path: &Path, old_root: &Path, image_bytes: &[u8], mask_bytes: &[u8]) {
    Project::create(path, "media-fixture", "media").unwrap();
    let dataset = path.join("datasets/photos");
    std::fs::create_dir_all(&dataset).unwrap();
    let media = old_root.join("images");
    std::fs::create_dir_all(&media).unwrap();
    std::fs::write(media.join("one.png"), image_bytes).unwrap();
    std::fs::write(old_root.join("masks-one.png"), mask_bytes).unwrap();

    let mut cameras = 1_u64.to_le_bytes().to_vec();
    cameras.extend(1_u32.to_le_bytes());
    cameras.extend(1_i32.to_le_bytes());
    cameras.extend(1_u64.to_le_bytes());
    cameras.extend(1_u64.to_le_bytes());
    cameras.extend(
        [1.0_f64, 1.0, 0.5, 0.5]
            .into_iter()
            .flat_map(f64::to_le_bytes),
    );
    let mut images = 1_u64.to_le_bytes().to_vec();
    images.extend(1_u32.to_le_bytes());
    images.extend(
        [1.0_f64, 0.0, 0.0, 0.0]
            .into_iter()
            .flat_map(f64::to_le_bytes),
    );
    images.extend([0.0_f64; 3].into_iter().flat_map(f64::to_le_bytes));
    images.extend(1_u32.to_le_bytes());
    images.extend(b"one.png\0");
    images.extend(0_u64.to_le_bytes());
    let points = 0_u64.to_le_bytes().to_vec();
    std::fs::write(dataset.join("cameras.bin"), &cameras).unwrap();
    std::fs::write(dataset.join("images.bin"), &images).unwrap();
    std::fs::write(dataset.join("points3D.bin"), &points).unwrap();
    let sha = |name: &str| -> Vec<u8> {
        Project::media_sha256(dataset.join(name))
            .unwrap()
            .into_iter()
            .collect()
    };
    let image_sha = Project::media_sha256(media.join("one.png")).unwrap();
    let mask_sha = Project::media_sha256(old_root.join("masks-one.png")).unwrap();
    let index = serde_json::json!({
        "dataset_id": "photos",
        "root": old_root.canonicalize().unwrap(),
        "source": "COLMAP",
        "source_version": "3.11",
        "scale": "Unknown",
        "sampling": {
            "image_scale": 1.0,
            "train": [1],
            "validation": [],
            "sample_to_image": [1]
        },
        "references": [{
            "image_id": 1,
            "image": { "relative": "images/one.png", "sha256": image_sha },
            "mask": { "relative": "masks-one.png", "sha256": mask_sha }
        }],
        "frame_order": [1],
        "tables": [sha("cameras.bin"), sha("images.bin"), sha("points3D.bin")]
    });
    std::fs::write(
        dataset.join("dataset.json"),
        serde_json::to_vec_pretty(&index).unwrap(),
    )
    .unwrap();
    let mut project = Project::open(path).unwrap();
    let mut scene = Scene {
        id: 1,
        ..Default::default()
    };
    scene.nodes.push(Node::new(1, None, "Models", Kind::Group));
    let document = Document::new(scene, Vec::new()).unwrap();
    project.save_scene(&document, &Workflow::default()).unwrap();
}

struct Harness {
    owner: pensieve_gpu::Handles,
    studio: Studio,
    frame: eframe::Frame,
    context: egui::Context,
}

impl Harness {
    fn new() -> Self {
        let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
        let owner = pollster::block_on(source.open()).unwrap();
        let config = egui_wgpu::WgpuConfiguration {
            wgpu_setup: setup(&owner),
            ..Default::default()
        };
        let state = pollster::block_on(egui_wgpu::RenderState::create(
            &config,
            owner.instance(),
            None,
            Default::default(),
        ))
        .unwrap();
        let mut studio = Studio::new(owner.clone(), state.renderer.clone()).unwrap();
        studio.test_prepare_harness();
        let mut frame = eframe::Frame::_new_kittest();
        frame.wgpu_render_state = Some(state);
        let context = egui::Context::default();
        pensieve_ui::apply_darkroom_theme(&context);
        Self {
            owner,
            studio,
            frame,
            context,
        }
    }

    fn draw(&mut self, events: Vec<egui::Event>) -> egui::FullOutput {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(960., 640.),
            )),
            time: Some(self.context.cumulative_frame_nr() as f64 * 0.016),
            events,
            ..Default::default()
        };
        let mut input = input;
        self.studio.raw_input_hook(&self.context, &mut input);
        let mut output = self
            .context
            .run_ui(input, |ui| self.studio.ui(ui, &mut self.frame));
        output.textures_delta.clear();
        output
    }

    fn frame(&mut self) {
        let _ = self.draw(Vec::new());
    }

    fn click(&mut self, label: &str) {
        let output = self.draw(Vec::new());
        let pos = output
            .shapes
            .iter()
            .find_map(|shape| match &shape.shape {
                egui::Shape::Text(text) if text.galley.text().contains(label) => {
                    Some(text.visual_bounding_rect().center())
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing {label} in frame output"));
        let button = |pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        let _ = self.draw(vec![egui::Event::PointerMoved(pos), button(true)]);
        let _ = self.draw(vec![egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }]);
    }

    fn key(&mut self, key: egui::Key, modifiers: egui::Modifiers) {
        let _ = self.draw(vec![egui::Event::Key {
            key,
            physical_key: Some(key),
            pressed: true,
            repeat: false,
            modifiers,
        }]);
        let _ = self.draw(vec![egui::Event::Key {
            key,
            physical_key: Some(key),
            pressed: false,
            repeat: false,
            modifiers,
        }]);
    }

    fn settle_save(&mut self) {
        let start = Instant::now();
        while self.studio.test_project_saving() {
            assert!(start.elapsed() < Duration::from_secs(30));
            self.frame();
        }
        self.frame();
    }

    fn finish(self) {
        let Harness {
            owner,
            mut studio,
            frame,
            context,
        } = self;
        studio.viewer.close_scene().unwrap();
        studio.viewer.collect_released_assets();
        drop(frame);
        drop(studio);
        drop(context);
        owner.wait(None).unwrap();
        let host = Gpu::global_cpu_ledger().unwrap().snapshot();
        let gpu = Gpu::global_ledger().unwrap().snapshot();
        assert_eq!(
            (host.active, host.reserved, gpu.active, gpu.reserved),
            (0, 0, 0, 0)
        );
    }
}

#[test]
fn phase2_p4_p5_p6_real_metal_frames() {
    let root = tempfile::tempdir().unwrap();
    let project = root.path().join("project.pensieve");
    let clone = root.path().join("busy-clone.pensieve");
    populated_project(&project);

    // Startup reports only storage that passed the project verifier. A new
    // empty v2 project is ready and has no synthetic recovery candidates.
    match Project::startup(&project).unwrap() {
        Startup::Ready {
            current,
            previous,
            interrupted,
            ..
        } => {
            assert_eq!(current.project_id, "p4-p5-p6-fixture");
            assert!(previous.is_none());
            assert!(interrupted.unwrap().is_empty());
        }
        Startup::Fallback(_) | Startup::ReadOnly(_) => panic!("verified project was not ready"),
    }

    // Keep a real writer open to force Busy. The reader path is pinned and
    // never removes the system lock, then Studio uses Save As to make a clean,
    // independently writable clone.
    let writer = Project::open(&project).unwrap();
    assert!(matches!(
        Project::open(&project),
        Err(pensieve_project::ProjectError::Busy)
    ));
    let reader = Project::open_read_only(&project).unwrap();
    assert_eq!(reader.metadata().project_id, "p4-p5-p6-fixture");
    drop(reader);

    let mut h = Harness::new();
    h.studio.test_mount_document(project.clone());
    h.frame();
    h.click("Pinned read-only generation");
    h.frame();
    assert!(h.studio.test_error_is_none());
    assert_eq!(h.studio.viewer.rows().len(), 2);
    assert!(h.studio.test_begin_project_save(Some(clone.clone())));
    h.settle_save();
    assert!(h.studio.test_project_failure().is_none());
    assert!(clone.join("project.json").is_file());
    let clone_reader = Project::open_read_only(&clone).unwrap();
    assert_eq!(
        clone_reader.metadata().format_version,
        pensieve_project::FORMAT_VERSION
    );
    assert_eq!(
        clone_reader
            .load_scene()
            .unwrap()
            .unwrap()
            .document
            .live()
            .scene()
            .nodes
            .len(),
        2
    );
    drop(clone_reader);
    assert!(!root.path().join(".lock").is_file());

    // The media transaction preflights all records. Cancellation on an
    // otherwise valid project performs no write and leaves the mounted scene.
    let before = std::fs::read(clone.join("project.json")).unwrap();
    assert_eq!(
        h.studio
            .test_reconnect_media(root.path().to_owned())
            .unwrap(),
        0
    );
    assert_eq!(before, std::fs::read(clone.join("project.json")).unwrap());
    assert_eq!(h.studio.test_missing_media().unwrap(), 0);

    // Make two real published generations. A reader opened between them pins
    // the old generation while the writer advances, and collection leaves the
    // pinned reader usable after the write-side lease is released.
    assert!(h.studio.test_begin_project_save(None));
    h.settle_save();
    let pinned_pointer: serde_json::Value =
        serde_json::from_slice(&std::fs::read(clone.join("project.json")).unwrap()).unwrap();
    let pinned_generation = pinned_pointer["current"]["generation"].as_i64().unwrap();
    let pinned_path = clone
        .with_extension("pensieve.generations")
        .join(format!("{pinned_generation}.pensieve"));
    let pinned = Project::open_read_only(&clone).unwrap();
    h.studio.viewer.add_group().unwrap();
    assert!(h.studio.test_begin_project_save(None));
    h.settle_save();
    h.studio.viewer.add_group().unwrap();
    assert!(h.studio.test_begin_project_save(None));
    h.settle_save();
    assert!(h.studio.test_project_failure().is_none());

    drop(writer);
    h.finish();
    assert!(pinned_path.is_dir());
    assert!(Project::collect_garbage(&clone).is_err());
    assert!(pinned_path.is_dir());
    assert!(pinned.load_scene().unwrap().is_some());
    drop(pinned);
    assert!(Project::collect_garbage(&clone).is_ok());
    assert!(!pinned_path.exists());

    // Corrupting only the published generation yields an explicit fallback.
    // Corrupting its retained predecessor as well yields read-only refusal.
    let pointer: serde_json::Value =
        serde_json::from_slice(&std::fs::read(clone.join("project.json")).unwrap()).unwrap();
    let current = pointer["current"]["generation"].as_i64().unwrap();
    let generations = clone.with_extension("pensieve.generations");
    let current_db = generations
        .join(format!("{current}.pensieve"))
        .join("project.db");
    std::fs::OpenOptions::new()
        .append(true)
        .open(&current_db)
        .unwrap()
        .write_all(b"corrupt-current")
        .unwrap();
    let disk_before = std::fs::read(clone.join("project.json")).unwrap();
    assert!(matches!(
        Project::startup(&clone).unwrap(),
        Startup::Fallback(_)
    ));
    assert_eq!(
        disk_before,
        std::fs::read(clone.join("project.json")).unwrap()
    );

    let predecessor = std::fs::read_dir(&generations)
        .unwrap()
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| {
                    name.ends_with(".pensieve") && name != format!("{current}.pensieve")
                })
        })
        .unwrap()
        .join("project.db");
    std::fs::OpenOptions::new()
        .append(true)
        .open(predecessor)
        .unwrap()
        .write_all(b"corrupt-previous")
        .unwrap();
    assert!(matches!(
        Project::startup(&clone).unwrap(),
        Startup::ReadOnly(_)
    ));
}

#[test]
fn phase2_p4_recovery_card_verified_candidates_and_double_damage() {
    if std::env::var_os("PENSIEVE_P4_RECOVERY_CHILD").is_none() {
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "phase2_p4_recovery_card_verified_candidates_and_double_damage",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("PENSIEVE_P4_RECOVERY_CHILD", "1")
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "isolated recovery test failed\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        return;
    }
    let root = tempfile::tempdir().unwrap();
    let project = root.path().join("recovery.pensieve");
    populated_project(&project);

    let mut h = Harness::new();
    h.studio.test_mount_document(project.clone());
    h.frame();
    assert_eq!(h.studio.test_project_external(), Some(false));
    assert!(h.studio.test_begin_project_save(None));
    h.settle_save();
    assert!(h.studio.test_project_failure().is_none());
    h.studio.test_force_autosave_due();
    h.frame();
    h.settle_save();
    assert!(h.studio.test_project_failure().is_none());

    let pointer: serde_json::Value =
        serde_json::from_slice(&std::fs::read(project.join("project.json")).unwrap()).unwrap();
    let report = pensieve_application::save_generation::Recovery::<Project>::check(&project)
        .unwrap()
        .report()
        .candidates
        .clone();
    assert!(
        report.iter().any(|candidate| {
            candidate.current
                && candidate.source == Some(pensieve_application::save_generation::Source::Auto)
        }),
        "recovery candidates: {report:?}"
    );
    let current = pointer["current"]["generation"].as_i64().unwrap();
    let before_cancel = tree_bytes(&project);
    h.studio.test_mount_document(project.clone());
    assert!(
        h.studio.test_recovery_prompt_candidates().is_some(),
        "recovery prompt was not created"
    );
    let _ = h.draw(Vec::new());
    let output = h.draw(Vec::new());
    let text = output
        .shapes
        .iter()
        .filter_map(|shape| match &shape.shape {
            egui::Shape::Text(text) => Some(text.galley.text().to_owned()),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert!(
        text.iter().any(|text| text.contains("Autosave")),
        "recovery UI text: {text:?}"
    );
    assert!(text.iter().any(|text| text.contains("Manual · stable")));
    assert!(
        text.iter()
            .any(|text| text.contains("Cancel and keep files"))
    );
    h.key(egui::Key::Escape, egui::Modifiers::NONE);
    assert_eq!(before_cancel, tree_bytes(&project));

    h.studio.test_mount_document(project.clone());
    h.click(&format!("Generation {current}"));
    h.frame();
    assert!(h.studio.test_project_failure().is_none());

    let generations = project.with_extension("pensieve.generations");
    let previous = std::fs::read_dir(&generations)
        .unwrap()
        .filter_map(Result::ok)
        .filter_map(|entry| {
            entry
                .file_name()
                .to_str()
                .and_then(|name| name.strip_suffix(".pensieve"))
                .and_then(|name| name.parse::<i64>().ok())
        })
        .filter(|generation| *generation != current)
        .max()
        .expect("retained predecessor generation");
    for generation in [current, previous] {
        std::fs::OpenOptions::new()
            .append(true)
            .open(
                generations
                    .join(format!("{generation}.pensieve"))
                    .join("project.db"),
            )
            .unwrap()
            .write_all(b"corrupt-double-damage")
            .unwrap();
    }
    let before_read_only = tree_bytes(&project);
    h.studio.test_mount_document(project.clone());
    let _ = h.draw(Vec::new());
    let output = h.draw(Vec::new());
    let text = output
        .shapes
        .iter()
        .filter_map(|shape| match &shape.shape {
            egui::Shape::Text(text) => Some(text.galley.text().to_owned()),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert!(
        text.iter()
            .any(|text| text.contains("No verified generation")),
        "read-only recovery UI text: {text:?}"
    );
    assert!(
        !text
            .iter()
            .any(|text| text.contains("Recovering a previous version"))
    );
    h.key(egui::Key::Escape, egui::Modifiers::NONE);
    assert_eq!(before_read_only, tree_bytes(&project));
    h.finish();
}

#[test]
fn phase2_p5_busy_dialog_cancel_and_clone_are_real_ui_paths() {
    if std::env::var_os("PENSIEVE_P5_BUSY_CHILD").is_none() {
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "phase2_p5_busy_dialog_cancel_and_clone_are_real_ui_paths",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("PENSIEVE_P5_BUSY_CHILD", "1")
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "isolated busy test failed\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        return;
    }
    let root = tempfile::tempdir().unwrap();
    let project = root.path().join("busy.pensieve");
    let clone = root.path().join("busy-clone.pensieve");
    populated_project(&project);
    let writer = Project::open(&project).unwrap();
    let mut h = Harness::new();
    h.studio.test_mount_document(project.clone());
    h.frame();
    let output = h.draw(Vec::new());
    assert!(output.shapes.iter().any(|shape| match &shape.shape {
        egui::Shape::Text(text) => text.galley.text().contains("Project is in use"),
        _ => false,
    }));
    assert!(output.shapes.iter().any(|shape| match &shape.shape {
        egui::Shape::Text(text) => text.galley.text().contains("Clone writable copy"),
        _ => false,
    }));
    h.key(egui::Key::Escape, egui::Modifiers::NONE);
    h.frame();
    assert!(h.studio.test_project_external().is_none());
    assert!(Project::open(&project).is_err());
    h.studio.test_mount_document(project.clone());
    h.frame();
    h.click("Clone writable copy");
    h.frame();
    assert!(clone.join("project.json").is_file());
    assert!(h.studio.test_project_failure().is_none());
    assert_eq!(h.studio.test_project_external(), Some(false));
    assert!(h.studio.test_begin_project_save(None));
    h.settle_save();
    assert!(h.studio.test_project_failure().is_none());
    drop(writer);
    h.finish();
}

#[test]
fn phase2_p6_real_media_dialog_cancel_wrong_hash_and_undo_redo() {
    if std::env::var_os("PENSIEVE_P6_MEDIA_CHILD").is_none() {
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "phase2_p6_real_media_dialog_cancel_wrong_hash_and_undo_redo",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("PENSIEVE_P6_MEDIA_CHILD", "1")
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "isolated media test failed\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        return;
    }
    let root = tempfile::tempdir().unwrap();
    let project = root.path().join("media-dialog.pensieve");
    let old = root.path().join("old-media");
    let moved = root.path().join("moved-media");
    let wrong = root.path().join("wrong-media");
    let png = [
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x04, 0x00, 0x00, 0x00, 0xb5,
        0x1c, 0x0c, 0x02, 0x00, 0x00, 0x00, 0x0b, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0x64,
        0xf8, 0x0f, 0x00, 0x01, 0x05, 0x01, 0x01, 0x27, 0x18, 0xe3, 0x66, 0x00, 0x00, 0x00, 0x00,
        0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    ];
    let mask = [
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x00, 0x00, 0x00, 0x00, 0x3a,
        0x7e, 0x9b, 0x55, 0x00, 0x00, 0x00, 0x0a, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x60,
        0x00, 0x00, 0x00, 0x02, 0x00, 0x01, 0x48, 0xaf, 0xa4, 0x71, 0x00, 0x00, 0x00, 0x00, 0x49,
        0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    ];
    media_project(&project, &old, &png, &mask);
    std::fs::create_dir_all(moved.join("renamed")).unwrap();
    std::fs::copy(old.join("images/one.png"), moved.join("renamed/frame.png")).unwrap();
    std::fs::copy(old.join("masks-one.png"), moved.join("renamed/mask.png")).unwrap();
    std::fs::create_dir_all(&wrong).unwrap();
    std::fs::write(wrong.join("wrong.png"), b"wrong hash").unwrap();
    std::fs::remove_dir_all(&old).unwrap();

    let before = tree_bytes(&project);
    let mut h = Harness::new();
    h.studio.test_mount_document(project.clone());
    let _ = h.draw(Vec::new());
    let output = h.draw(Vec::new());
    assert!(output.shapes.iter().any(|shape| match &shape.shape {
        egui::Shape::Text(text) => text.galley.text().contains("Reconnect media"),
        _ => false,
    }));

    h.studio
        .test_set_picker(pensieve_studio::dialogs::Outcome::Selected(wrong.clone()));
    h.click("Choose media root");
    let output = h.draw(Vec::new());
    assert!(output.shapes.iter().any(|shape| match &shape.shape {
        egui::Shape::Text(text) => text.galley.text().contains("Import a new dataset instead"),
        _ => false,
    }));
    assert_eq!(before, tree_bytes(&project));

    h.click("Cancel and keep mappings");
    assert_eq!(before, tree_bytes(&project));
    h.studio.test_mount_document(project.clone());
    h.frame();
    h.frame();
    h.studio
        .test_set_picker(pensieve_studio::dialogs::Outcome::Cancelled);
    h.click("Choose media root");
    assert!(
        h.draw(Vec::new())
            .shapes
            .iter()
            .any(|shape| match &shape.shape {
                egui::Shape::Text(text) => text.galley.text().contains("Reconnect media"),
                _ => false,
            })
    );
    h.click("Cancel and keep mappings");
    assert_eq!(before, tree_bytes(&project));

    h.studio.test_mount_document(project.clone());
    h.frame();
    h.frame();
    h.studio
        .test_set_picker(pensieve_studio::dialogs::Outcome::Selected(moved.clone()));
    h.click("Choose media root");
    h.frame();
    assert_eq!(h.studio.test_missing_media().unwrap(), 0);
    assert_ne!(before, tree_bytes(&project));
    assert_eq!(h.studio.test_history_counts(), (1, 0));
    assert!(h.studio.test_add_group_history());
    assert_eq!(h.studio.test_history_counts(), (2, 0));

    h.key(
        egui::Key::Z,
        egui::Modifiers {
            command: true,
            ..egui::Modifiers::NONE
        },
    );
    h.frame();
    assert_eq!(h.studio.test_missing_media().unwrap(), 0);
    assert_eq!(h.studio.test_history_counts(), (1, 1));
    h.key(
        egui::Key::Z,
        egui::Modifiers {
            command: true,
            ..egui::Modifiers::NONE
        },
    );
    h.frame();
    assert_eq!(h.studio.test_missing_media().unwrap(), 2);
    assert_eq!(h.studio.test_history_counts(), (0, 2));
    h.key(
        egui::Key::Z,
        egui::Modifiers {
            command: true,
            shift: true,
            ..egui::Modifiers::NONE
        },
    );
    h.frame();
    assert_eq!(h.studio.test_missing_media().unwrap(), 0);
    assert_eq!(h.studio.test_history_counts(), (1, 1));
    h.key(
        egui::Key::Z,
        egui::Modifiers {
            command: true,
            shift: true,
            ..egui::Modifiers::NONE
        },
    );
    h.frame();
    assert_eq!(h.studio.test_history_counts(), (2, 0));
    assert!(h.studio.test_project_failure().is_none());
    h.finish();
}

#[test]
fn phase2_p4_p5_p6_media_hash_boundary_and_noop_reconnect() {
    let root = tempfile::tempdir().unwrap();
    let project = root.path().join("empty.pensieve");
    Project::create(&project, "empty", "empty").unwrap();
    let media = root.path().join("image.bin");
    std::fs::write(&media, b"pensieve-media").unwrap();
    let hash = Project::media_sha256(&media).unwrap();
    assert_eq!(
        hash,
        [
            0x71, 0x6e, 0xb3, 0x88, 0x64, 0xf3, 0x0d, 0x2b, 0xca, 0x67, 0x43, 0x88, 0x96, 0xab,
            0xea, 0xb1, 0xa1, 0x5a, 0xb9, 0x6f, 0xae, 0xfd, 0xd3, 0xa8, 0xac, 0x2e, 0x4a, 0x45,
            0xad, 0x01, 0xd7, 0xbf,
        ]
    );
    let reopened = Project::open(&project).unwrap();
    assert!(reopened.dataset_ids().unwrap().is_empty());
    drop(reopened);
}

#[test]
fn phase2_p6_real_media_reconnect_hash_transaction() {
    let root = tempfile::tempdir().unwrap();
    let project = root.path().join("media-project.pensieve");
    let old = root.path().join("old-media");
    let moved = root.path().join("moved-media");
    let wrong = root.path().join("wrong-media");
    let png = [
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x04, 0x00, 0x00, 0x00, 0xb5,
        0x1c, 0x0c, 0x02, 0x00, 0x00, 0x00, 0x0b, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0x64,
        0xf8, 0x0f, 0x00, 0x01, 0x05, 0x01, 0x01, 0x27, 0x18, 0xe3, 0x66, 0x00, 0x00, 0x00, 0x00,
        0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    ];
    let mask = [
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x00, 0x00, 0x00, 0x00, 0x3a,
        0x7e, 0x9b, 0x55, 0x00, 0x00, 0x00, 0x0a, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x60,
        0x00, 0x00, 0x00, 0x02, 0x00, 0x01, 0x48, 0xaf, 0xa4, 0x71, 0x00, 0x00, 0x00, 0x00, 0x49,
        0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    ];
    media_project(&project, &old, &png, &mask);
    std::fs::create_dir_all(moved.join("renamed")).unwrap();
    std::fs::copy(old.join("images/one.png"), moved.join("renamed/frame.png")).unwrap();
    std::fs::copy(old.join("masks-one.png"), moved.join("renamed/mask.png")).unwrap();
    std::fs::create_dir_all(&wrong).unwrap();
    std::fs::write(wrong.join("wrong.png"), b"wrong hash").unwrap();

    let mut project_handle = Project::open(&project).unwrap();
    assert!(project_handle.missing_media().unwrap().is_empty());

    // Remove the old root after opening, then reject a wrong-hash candidate
    // with the exact dataset bytes unchanged.
    std::fs::remove_dir_all(&old).unwrap();
    assert_eq!(project_handle.missing_media().unwrap().len(), 2);
    let before = std::fs::read(project.join("datasets/photos/dataset.json")).unwrap();
    let image_id = project_handle.dataset("photos").unwrap().index().references[0].image_id;
    let mut wrong_map = std::collections::BTreeMap::new();
    wrong_map.insert((image_id, MediaKind::Image), "wrong.png".to_owned());
    wrong_map.insert((image_id, MediaKind::Mask), "wrong.png".to_owned());
    assert!(
        project_handle
            .reconnect_dataset("photos", &wrong, wrong_map)
            .is_err()
    );
    assert_eq!(
        before,
        std::fs::read(project.join("datasets/photos/dataset.json")).unwrap()
    );
    let mut moved_map = std::collections::BTreeMap::new();
    moved_map.insert((image_id, MediaKind::Image), "renamed/frame.png".to_owned());
    moved_map.insert((image_id, MediaKind::Mask), "renamed/mask.png".to_owned());
    project_handle
        .reconnect_dataset("photos", &moved, moved_map)
        .unwrap();
    assert!(project_handle.missing_media().unwrap().is_empty());
    drop(project_handle);

    let reopened = Project::open_read_only(&project).unwrap();
    let dataset = reopened.dataset("photos").unwrap();
    assert_eq!(
        dataset.index().root,
        root.path().join("moved-media").canonicalize().unwrap()
    );
    assert!(
        dataset.index().references[0]
            .image
            .relative
            .ends_with("renamed/frame.png")
    );
    assert!(
        dataset.index().references[0]
            .mask
            .as_ref()
            .is_some_and(|mask| mask.relative.ends_with("renamed/mask.png"))
    );
    assert!(reopened.missing_media().unwrap().is_empty());
}
