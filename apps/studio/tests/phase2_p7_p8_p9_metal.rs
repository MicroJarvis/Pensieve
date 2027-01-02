#![cfg(target_os = "macos")]
#![allow(dead_code)]

//! P7/P8/P9 release coverage through the default dark-room Studio shell.
//! The checks below intentionally use the production Metal renderer and the
//! same mount, remount, asset catalog and history dock paths as the app.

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
use std::{path::Path, sync::Arc, time::Duration};

#[derive(Debug)]
struct DropPath(std::path::PathBuf);
impl egui::DroppedFile for DropPath {
    fn path(&self) -> &Path {
        &self.0
    }
    fn bytes(&self) -> Result<Vec<u8>, String> {
        panic!("path only")
    }
}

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

fn populated(path: &Path) {
    let model = model();
    Project::create_populated(path, "p7-p8-p9", "fixture", |project| {
        let points = AssetPoints::fresh(AssetId(77), model.clone()).unwrap();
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
            vec![Arc::new(AssetPoints::fresh(AssetId(77), model).unwrap())],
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
        studio.input = Some(Default::default());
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

    fn drop_project(&mut self, path: &Path) {
        let mut input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(960., 640.),
            )),
            time: Some(self.context.cumulative_frame_nr() as f64 * 0.016),
            dropped_files: vec![Arc::new(DropPath(path.to_owned()))],
            ..Default::default()
        };
        self.studio.raw_input_hook(&self.context, &mut input);
        let mut output = self
            .context
            .run_ui(input, |ui| self.studio.ui(ui, &mut self.frame));
        output.textures_delta.clear();
    }

    fn frame(&mut self) {
        let _ = self.draw(Vec::new());
    }

    fn text(&mut self) -> Vec<String> {
        self.draw(Vec::new())
            .shapes
            .into_iter()
            .filter_map(|shape| match shape.shape {
                egui::Shape::Text(text) => Some(text.galley.text().to_owned()),
                _ => None,
            })
            .collect()
    }

    fn key(&mut self, key: egui::Key) {
        self.draw(vec![egui::Event::Key {
            key,
            physical_key: Some(key),
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }]);
        self.draw(vec![egui::Event::Key {
            key,
            physical_key: Some(key),
            pressed: false,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }]);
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
            .unwrap_or_else(|| panic!("missing {label}"));
        self.draw(vec![egui::Event::PointerMoved(pos)]);
        self.draw(vec![egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }]);
        self.draw(vec![egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }]);
    }

    fn settle(&mut self) {
        for _ in 0..8 {
            self.frame();
        }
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
fn phase2_p7_p8_p9_real_darkroom_metal_paths() {
    let root = tempfile::tempdir().unwrap();
    let project = root.path().join("fixture.pensieve");
    let empty = root.path().join("empty.pensieve");
    populated(&project);
    Project::create(&empty, "empty", "empty").unwrap();

    let mut harness = Harness::new();
    harness.drop_project(&project);
    harness.settle();
    assert_eq!(harness.studio.viewer.rows().len(), 2);
    assert_eq!(harness.studio.viewer.asset_cards().len(), 1);
    assert!(harness.studio.test_error_is_none());
    assert!(
        harness
            .text()
            .iter()
            .all(|item| !item.contains("Task failed"))
    );

    // The production export modal keeps static PLY/SOG export available while
    // exposing an explicit, disabled exact-resume entry with its hover copy.
    harness.click("Export");
    harness.settle();
    let export_text = harness.text();
    assert!(
        export_text
            .iter()
            .any(|item| item.contains("Resume exactly from static export"))
    );
    harness.key(egui::Key::Escape);
    harness.settle();

    // A second mount must not leak the first project's scalar metadata into
    // the active project catalog.
    harness.drop_project(&empty);
    harness.settle();
    assert_eq!(harness.studio.viewer.asset_cards().len(), 0);
    assert!(harness.studio.test_error_is_none());
    assert!(
        harness
            .text()
            .iter()
            .all(|item| !item.contains("Task failed"))
    );

    // The History dock is the production dark-room run/branch surface and is
    // read-only when no project run records are present.
    harness.click("History");
    let text = harness.text();
    assert!(text.iter().any(|item| item.contains("Training runs")));
    assert!(text.iter().any(|item| item.contains("no training runs")));
    harness.key(egui::Key::Escape);
    assert!(harness.studio.test_error_is_none());

    // Switch the production shell to Chinese and assert the rendered dark
    // room text, rather than inspecting the catalog in memory only.
    harness.studio.preferences.language = pensieve_ui::i18n::Language::Zh;
    harness.click("历史");
    harness.frame();
    let zh_text = harness.text();
    assert!(zh_text.iter().any(|item| item.contains("训练运行与分支")));
    assert!(
        zh_text
            .iter()
            .any(|item| item.contains("当前工程没有训练运行"))
    );
    harness.studio.preferences.language = pensieve_ui::i18n::Language::En;
    harness.frame();

    // Remove the source asset after opening the valid scene. Remount preflight
    // rejects it before GPU instantiation and keeps the existing empty scene
    // and history intact.
    let asset_dir = project.join("assets/gaussian-77-0-0");
    std::fs::remove_dir_all(asset_dir).unwrap();
    harness.drop_project(&project);
    harness.settle();
    assert!(
        harness
            .text()
            .iter()
            .any(|item| item.contains("source model or version is missing"))
    );
    assert_eq!(
        harness.studio.test_warning(),
        Some("project.remount_source_missing")
    );
    assert!(harness.studio.test_error_is_none());
    assert!(
        harness
            .text()
            .iter()
            .all(|item| !item.contains("Task failed"))
    );

    // Both language entries are present and use the same production keys.
    for key in [
        "export.ply_exact_resume_blocked",
        "export.sog_exact_resume_blocked",
        "runs.archived_resume_blocked",
        "runs.derive_branch",
    ] {
        assert!(pensieve_ui::i18n::text(key, pensieve_ui::i18n::Language::En).is_some());
        assert!(pensieve_ui::i18n::text(key, pensieve_ui::i18n::Language::Zh).is_some());
    }
    pensieve_ui::i18n::validate_catalog().unwrap();

    harness.finish();
    std::thread::sleep(Duration::from_millis(1));
}
