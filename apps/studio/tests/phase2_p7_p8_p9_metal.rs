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
    harness.studio.test_mount_document(project.clone());
    harness.settle();
    assert!(harness.studio.test_error_is_none());
    assert_eq!(harness.studio.test_project_external(), Some(false));
    assert_eq!(harness.studio.test_released_asset_count(), 0);
    assert_eq!(harness.studio.viewer.rows().len(), 2);
    assert_eq!(harness.studio.test_viewer_asset_count(), 1);

    // A second mount releases the first GPU scene while preserving its scalar
    // asset metadata for the unmounted asset catalog.
    harness.studio.test_mount_document(empty.clone());
    harness.settle();
    assert!(harness.studio.test_error_is_none());
    assert_eq!(harness.studio.test_viewer_asset_count(), 0);
    assert!(harness.studio.test_released_asset_count() > 0);

    // The History dock is the production dark-room run/branch surface and is
    // read-only when no project run records are present.
    harness.click("History");
    let text = harness.text();
    assert!(text.iter().any(|item| item.contains("Training runs")));
    assert!(text.iter().any(|item| item.contains("no training runs")));
    assert!(!harness.studio.test_exact_resume_active());

    // Remove the source asset after opening the valid scene. Remount preflight
    // rejects it before GPU instantiation and keeps the existing empty scene
    // and history intact.
    let asset_dir = project.join("assets/gaussian-77-0-0");
    std::fs::remove_dir_all(asset_dir).unwrap();
    harness.studio.test_remount_current(project.clone());
    harness.settle();
    assert_eq!(
        harness.studio.test_warning(),
        Some("project.remount_source_missing")
    );
    assert!(harness.studio.test_error_is_none());

    // Both language entries are present and use the same production keys.
    assert_eq!(
        pensieve_ui::i18n::text(
            "export.exact_resume_blocked",
            pensieve_ui::i18n::Language::En
        ),
        Some(
            "Exact-resume projects cannot export to PLY/SOG. Save the .pensieve checkpoint to preserve optimizer state."
        )
    );
    assert!(
        pensieve_ui::i18n::text(
            "export.exact_resume_blocked",
            pensieve_ui::i18n::Language::Zh
        )
        .is_some()
    );
    pensieve_ui::i18n::validate_catalog().unwrap();

    harness.finish();
    std::thread::sleep(Duration::from_millis(1));
}
