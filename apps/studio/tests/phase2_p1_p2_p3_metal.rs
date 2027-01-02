#![cfg(target_os = "macos")]
#![allow(dead_code)]

//! Release Metal coverage for the P-1 project shell and P-2/P-3 save bridge.
//! The harness drives `Studio` itself and keeps the registered GPU owner in
//! one process, so every failure path can assert the four allocation accounts.

#[path = "../src/app.rs"]
mod app;

use app::{Studio, setup};
use eframe::{App, egui, egui_wgpu, wgpu};
use pensieve_editor::document::{Document, Instance, Kind, Node, Scene};
use pensieve_engine::PackedGaussians;
use pensieve_gpu::Gpu;
use pensieve_gpu::Source;
use pensieve_project::{Project, Workflow};
use pensieve_scene::{AssetId, AssetPoints};
use pensieve_studio::dialogs::Outcome;
use std::{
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

fn populated_project(path: &Path) {
    let parameters = model();
    let asset = AssetId(77);
    Project::create_populated(path, "phase2-fixture", "fixture", |project| {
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

    fn frame(&mut self) {
        let mut input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(960., 640.),
            )),
            time: Some(self.context.cumulative_frame_nr() as f64 * 0.016),
            ..Default::default()
        };
        self.studio.raw_input_hook(&self.context, &mut input);
        let _ = self
            .context
            .run_ui(input, |ui| self.studio.ui(ui, &mut self.frame));
    }

    fn settle_save(&mut self) {
        let start = Instant::now();
        while self.studio.test_project_saving() {
            assert!(start.elapsed() < Duration::from_secs(30));
            self.frame();
        }
        self.frame();
    }
}

#[test]
fn phase2_p1_p2_p3_real_metal_frames() {
    let root = tempfile::tempdir().unwrap();
    let existing = root.path().join("existing.pensieve");
    let empty = root.path().join("empty.pensieve");
    let broken = root.path().join("broken.pensieve");
    let save_as = root.path().join("copy.pensieve");
    populated_project(&existing);
    Project::create(&empty, "empty", "empty").unwrap();
    Project::create(&broken, "broken", "broken").unwrap();
    std::fs::write(broken.join("project.json"), b"broken").unwrap();

    let mut h = Harness::new();

    // Exercise the real async picker boundary in the headless harness. The
    // selected filters are the same ones passed to rfd in production.
    h.studio.test_set_picker(Outcome::Cancelled);
    h.studio.begin_project_picker(true, &h.frame, &h.context);
    assert_eq!(
        h.studio
            .test_picker_extensions()
            .map(|extensions| extensions.iter().map(String::as_str).collect::<Vec<_>>()),
        Some(vec!["pensieve", "json"])
    );
    h.studio.begin_project_picker(false, &h.frame, &h.context);
    assert_eq!(
        h.studio
            .test_picker_extensions()
            .map(|extensions| extensions.iter().map(String::as_str).collect::<Vec<_>>()),
        Some(vec!["pensieve"])
    );

    // P-1 four routing cases. Empty v2 stays a valid empty shell, existing v2
    // restores the scene and asset, a corrupt project is rejected, and the
    // current scene remains mounted after that failure.
    h.studio.test_open_project(empty);
    h.frame();
    assert!(h.studio.viewer.project().is_none());
    assert_eq!(h.studio.test_project_external(), Some(false));
    h.studio.test_open_project(existing.clone());
    h.frame();
    assert_eq!(h.studio.test_project_external(), Some(false));
    assert_eq!(h.studio.viewer.rows().len(), 2);
    assert_eq!(h.studio.viewer.versions().len(), 1);
    assert!(
        h.studio
            .viewer
            .rows()
            .iter()
            .any(|row| row.name == "fixture")
    );
    let before = h.studio.viewer.scene_state();
    let before_ledger = h.studio.test_project_ledger();
    h.studio.test_open_project(broken);
    h.frame();
    assert_eq!(h.studio.viewer.scene_state(), before);
    assert_eq!(h.studio.test_project_ledger(), before_ledger);
    println!("P1 four routes empty-v2/existing-v2/corrupt/preserve-current passed");

    // P-2 single writer, cancellation and a second edit during the frozen
    // write. The serial and scene match are checked by the real poll path.
    assert!(h.studio.test_begin_project_save(Some(save_as.clone())));
    assert!(
        !h.studio
            .test_begin_project_save(Some(root.path().join("second.pensieve")))
    );
    assert_eq!(h.studio.test_project_failure(), Some("project.save_busy"));
    h.studio.viewer.add_group().unwrap();
    h.settle_save();
    assert_eq!(
        h.studio.test_project_progress().map(|p| p.0),
        Some("published")
    );
    assert_eq!(
        h.studio.test_project_status(),
        pensieve_ui::chrome::ProjectStatus::Dirty
    );
    assert!(h.studio.test_project_failure().is_none());
    assert!(Project::open_read_only(&save_as).is_ok());
    let first_copy = Project::open_read_only(&save_as).unwrap();
    assert_eq!(
        first_copy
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
    assert!(h.studio.test_begin_project_save(None));
    let before_cancel = std::fs::read(save_as.join("project.json")).unwrap();
    h.studio.test_cancel_project_save();
    h.settle_save();
    assert_eq!(
        h.studio.test_project_failure(),
        Some("project.save_cancelled")
    );
    assert_eq!(
        before_cancel,
        std::fs::read(save_as.join("project.json")).unwrap()
    );
    assert!(h.studio.exit_dirty());

    let locked = root.path().join("locked.pensieve");
    Project::create(&locked, "locked", "locked").unwrap();
    let locked_lease = Project::open(&locked).unwrap();
    let temporary_before = std::fs::read_dir(root.path())
        .unwrap()
        .filter_map(Result::ok)
        .filter(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .starts_with(".pensieve-save-as-")
        })
        .count();
    assert!(h.studio.test_begin_project_save(Some(locked.clone())));
    h.settle_save();
    assert_eq!(h.studio.test_project_failure(), Some("project.save_busy"));
    let temporary_after = std::fs::read_dir(root.path())
        .unwrap()
        .filter_map(Result::ok)
        .filter(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .starts_with(".pensieve-save-as-")
        })
        .count();
    assert_eq!(temporary_after, temporary_before);
    drop(locked_lease);

    let overwrite = root.path().join("overwrite.pensieve");
    let copied = Project::restore(&save_as, &overwrite).unwrap();
    drop(copied);
    assert!(h.studio.test_begin_project_save(Some(overwrite.clone())));
    h.settle_save();
    assert!(h.studio.test_project_failure().is_none());
    assert!(Project::open_read_only(&overwrite).is_ok());
    assert!(h.studio.test_begin_project_save(Some(overwrite.clone())));
    h.settle_save();
    assert!(h.studio.test_project_failure().is_none());
    println!("P2 single-writer/second-edit/cancel/staging passed");

    // P-3 Save As is an independent openable copy. The frame path above also
    // exercises the real publication receipt and leaves no partial scene.
    let copy = Project::open_read_only(&overwrite).unwrap();
    assert_eq!(
        copy.metadata().format_version,
        pensieve_project::FORMAT_VERSION
    );
    let copy_scene = copy.load_scene().unwrap().unwrap();
    assert_eq!(copy_scene.document.live().scene().nodes.len(), 3);
    assert_eq!(
        h.studio.test_project_status(),
        pensieve_ui::chrome::ProjectStatus::Saved
    );
    assert!(h.studio.viewer.add_group().is_ok());
    assert_eq!(
        h.studio.test_project_status(),
        pensieve_ui::chrome::ProjectStatus::Dirty
    );
    assert!(h.studio.test_begin_project_save(None));
    h.settle_save();
    assert!(h.studio.test_project_failure().is_none());
    assert_eq!(
        h.studio.test_project_status(),
        pensieve_ui::chrome::ProjectStatus::Saved
    );
    println!("P3 Save As independent round trip passed");

    let Harness {
        owner,
        mut studio,
        frame,
        context,
    } = h;
    studio.viewer.close_scene().unwrap();
    studio.viewer.collect_released_assets();
    drop(frame);
    drop(studio);
    drop(context);
    owner.wait(None).unwrap();
    let host = Gpu::global_cpu_ledger().unwrap().snapshot();
    let gpu = Gpu::global_ledger().unwrap().snapshot();
    println!(
        "host.active={} host.reserved={} gpu.active={} gpu.reserved={}",
        host.active, host.reserved, gpu.active, gpu.reserved
    );
    assert_eq!(
        (host.active, host.reserved, gpu.active, gpu.reserved),
        (0, 0, 0, 0)
    );
}
