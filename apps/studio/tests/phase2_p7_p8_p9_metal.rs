#![cfg(target_os = "macos")]
#![allow(dead_code)]

//! The P7/P8/P9 closeout target drives the production dark-room shell through
//! Metal frames. Project records, checkpoint directories and damaged blocks
//! are created on disk so every assertion observes the same paths used by the
//! application.

#[path = "../src/app.rs"]
mod app;

use app::{Studio, setup};
use eframe::{App, egui, egui_wgpu, wgpu};
use pensieve_application::{
    TrainingConfig,
    dataset::{Dataset, context::Inputs},
    export::{Export, Format as ExportFormat, Source as ExportSource},
};
use pensieve_brush::{BrushLoader, BrushViewer};
use pensieve_editor::document::{Document, Instance, Kind, Node, Scene};
use pensieve_engine::{
    PackedGaussians,
    checkpoint::{Binding, Cursor},
    retrain::Schedule,
};
use pensieve_gpu::{Gpu, Source};
use pensieve_io::{ply_export, sog::SogVersion};
use pensieve_project::{Evaluation, Metric, Project, Run, RunConfig, Workflow};
use pensieve_scene::{AssetId, AssetPoints, PointVersion, camera::ClipPlanes};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    thread,
    time::Duration,
};

#[derive(Debug)]
struct DropPath(PathBuf);
impl egui::DroppedFile for DropPath {
    fn path(&self) -> &Path {
        &self.0
    }
    fn bytes(&self) -> Result<Vec<u8>, String> {
        panic!("path only")
    }
}

fn clip() -> ClipPlanes {
    ClipPlanes::new(0.1, 10.).unwrap()
}

fn schedule() -> Schedule {
    Schedule {
        initial: TrainingConfig::default().rates,
        position_end: 1e-6,
        steps: 8,
    }
}

fn active_tree(root: &Path) -> PathBuf {
    let manifest = root.join("project.json");
    let Ok(bytes) = fs::read(manifest) else {
        return root.to_owned();
    };
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return root.to_owned();
    };
    let Some(generation) = value
        .get("current")
        .and_then(|current| current.get("generation"))
        .and_then(serde_json::Value::as_i64)
    else {
        return root.to_owned();
    };
    root.with_extension("pensieve.generations")
        .join(format!("{generation}.pensieve"))
}

fn run(id: &str, parent: Option<&str>, archived: bool) -> Run {
    let rates = TrainingConfig::default().rates;
    let config: RunConfig = serde_json::from_value(serde_json::json!({
        "run_id": id,
        "dataset_id": "images",
        "scale": "Unknown",
        "resolution": [1, 1],
        "sample_to_image": [1],
        "sample": 0,
        "max_steps": 8,
        "rates": {
            "position": rates.position,
            "rotation": rates.rotation,
            "scale": rates.scale,
            "color_dc": rates.color_dc,
            "color_rest": rates.color_rest,
            "opacity": rates.opacity
        },
        "branch": parent
            .map(|p| format!("{p}-derived"))
            .unwrap_or_else(|| format!("root-{id}")),
        "parent_run": parent,
    }))
    .unwrap();
    Run {
        config,
        metrics: if archived {
            vec![Metric {
                step: 8,
                loss: 0.2,
                psnr: 32.,
                point_count: 1,
                learning_rate: 0.001,
                timestamp_ms: 8,
            }]
        } else {
            vec![]
        },
        evaluations: if archived {
            vec![Evaluation {
                step: 8,
                loss: 0.2,
                psnr: 32.,
                ssim: 0.9,
                timestamp_ms: 9,
            }]
        } else {
            vec![]
        },
    }
}

fn create_project(path: &Path) {
    let media_root = path.parent().unwrap();
    let model = PackedGaussians::from_parts(
        1,
        1,
        vec![0., 0., 2., 1., 0., 0., 0., -2., -2., -2.],
        vec![0.2, -0.1, 0.4],
        vec![0.3],
    )
    .unwrap();
    Project::create_populated(path, "p7-p8-p9", "P7 P8 P9 fixture", |project| {
        let points = AssetPoints::fresh(AssetId(100), model.clone())
            .map_err(|_| pensieve_project::ProjectError::Invalid("invalid points"))?;
        project.save_gaussian_asset(&points, Default::default(), 65_536)?;
        let available = AssetPoints::fresh(AssetId(101), model.clone())
            .map_err(|_| pensieve_project::ProjectError::Invalid("invalid points"))?;
        project.save_gaussian_asset(&available, Default::default(), 65_536)?;
        let mut scene = Scene {
            id: 100,
            ..Default::default()
        };
        scene.nodes.push(Node::new(1, None, "Models", Kind::Group));
        scene
            .nodes
            .push(Node::new(2, Some(1), "Imports", Kind::Group));
        scene.nodes.push(Node::new(
            3,
            Some(2),
            "fixture",
            Kind::Instance(Instance::new(points.version())),
        ));
        let document = Document::new(scene, vec![Arc::new(points)])
            .map_err(pensieve_project::ProjectError::Invalid)?;
        project.save_scene(&document, &Workflow::default())?;
        Ok(())
    })
    .unwrap();
    let dataset = path.join("datasets/images");
    fs::create_dir_all(dataset.join("images")).unwrap();
    let png = [
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x04, 0x00, 0x00, 0x00, 0xb5,
        0x1c, 0x0c, 0x02, 0x00, 0x00, 0x00, 0x0b, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0x64,
        0xf8, 0x0f, 0x00, 0x01, 0x05, 0x01, 0x01, 0x27, 0x18, 0xe3, 0x66, 0x00, 0x00, 0x00, 0x00,
        0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    ];
    let media = media_root.join("media");
    fs::create_dir_all(&media).unwrap();
    fs::write(media.join("one.png"), png).unwrap();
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
    fs::write(dataset.join("cameras.bin"), cameras).unwrap();
    fs::write(dataset.join("images.bin"), images).unwrap();
    fs::write(dataset.join("points3D.bin"), 0_u64.to_le_bytes()).unwrap();
    let table_sha = |name: &str| Project::media_sha256(dataset.join(name)).unwrap().to_vec();
    let index = serde_json::json!({
        "dataset_id": "images",
        "root": media.canonicalize().unwrap(),
        "source": {"External": "pensieve-synthetic"},
        "source_version": "128",
        "scale": "Unknown",
        "sampling": {"image_scale": 1.0, "train": [1], "validation": [], "sample_to_image": [1]},
        "references": [{"image_id": 1, "image": {"relative": "one.png", "sha256": Project::media_sha256(media.join("one.png")).unwrap()}, "mask": null}],
        "frame_order": [1],
        "tables": [table_sha("cameras.bin"), table_sha("images.bin"), table_sha("points3D.bin")]
    });
    fs::write(
        dataset.join("dataset.json"),
        serde_json::to_vec(&index).unwrap(),
    )
    .unwrap();
    let mut project = Project::open(path).unwrap();
    for (id, parent, archived) in [
        ("10", None, false),
        ("20", Some("10"), false),
        ("30", None, true),
        ("40", None, false),
    ] {
        project.save_run(&run(id, parent, archived)).unwrap();
    }
}

fn create_checkpoints(path: &Path, gpu: &Gpu, brush: &BrushViewer) {
    let project = Project::open(path).unwrap();
    let dataset_record = project.dataset("images").unwrap();
    let data = Dataset::synthetic(
        &dataset_record.reconstruction().unwrap(),
        &dataset_record.index().root,
        clip(),
        &dataset_record.index().sampling.validation,
    )
    .unwrap();
    let binding = Binding {
        dataset: dataset_record.checkpoint_fingerprint(clip()).unwrap(),
        run: 10,
        asset: 100,
        lineage: None,
    };
    let asset = project
        .gaussian_asset(PointVersion {
            asset: AssetId(100),
            topology: 0,
            data: 0,
        })
        .unwrap();
    let mut trainer = brush
        .fixed_trainer(asset.points.parameters().clone(), schedule())
        .unwrap();
    let stream = data
        .prefetch(
            Cursor {
                seed: 128,
                position: 0,
            },
            3,
            Box::new(BrushLoader),
        )
        .unwrap();
    let mut gate = trainer
        .owned_step_boundary(gpu, binding, Box::new(stream), None)
        .unwrap();
    let mut frames = Vec::new();
    for _ in 0..2 {
        gate.begin_step().unwrap();
        gate.finish_step_detailed().unwrap();
        gate.flush().unwrap();
        let snapshot = gate.lock_snapshot().unwrap();
        let bytes = Inputs::Shuffled(&data).capture(&gate).unwrap();
        frames.push((snapshot, gate.contract().clone(), bytes));
    }
    drop(gate);
    drop(trainer);
    drop(data);
    drop(dataset_record);
    drop(project);
    let mut project = Project::open(path).unwrap();
    for (snapshot, contract, bytes) in frames {
        let checkpoint = project
            .prepare_checkpoint(&contract, clip(), &snapshot, bytes)
            .unwrap();
        project.publish_checkpoint(checkpoint).unwrap();
        project = Project::open(path).unwrap();
    }
    drop(project);
    let project = Project::open(path).unwrap();
    let steps = project.checkpoint_steps("10").unwrap();
    assert_eq!(steps, [1, 2]);
    drop(project);
}

fn train_payload(path: &Path, gpu: &Gpu, brush: &BrushViewer, steps: u32) -> Vec<u8> {
    let project = Project::open(path).unwrap();
    let dataset_record = project.dataset("images").unwrap();
    let data = Dataset::synthetic(
        &dataset_record.reconstruction().unwrap(),
        &dataset_record.index().root,
        clip(),
        &dataset_record.index().sampling.validation,
    )
    .unwrap();
    let binding = Binding {
        dataset: dataset_record.checkpoint_fingerprint(clip()).unwrap(),
        run: 10,
        asset: 100,
        lineage: None,
    };
    let asset = project
        .gaussian_asset(PointVersion {
            asset: AssetId(100),
            topology: 0,
            data: 0,
        })
        .unwrap();
    let mut trainer = brush
        .fixed_trainer(asset.points.parameters().clone(), schedule())
        .unwrap();
    let stream = data
        .prefetch(
            Cursor {
                seed: 128,
                position: 0,
            },
            3,
            Box::new(BrushLoader),
        )
        .unwrap();
    let mut gate = trainer
        .owned_step_boundary(gpu, binding, Box::new(stream), None)
        .unwrap();
    for _ in 0..steps {
        gate.begin_step().unwrap();
        gate.finish_step_detailed().unwrap();
        gate.flush().unwrap();
    }
    Inputs::Shuffled(&data).capture(&gate).unwrap()
}

fn assert_exact_resume_continuity(path: &Path, gpu: &Gpu, brush: &BrushViewer) {
    let continuous = train_payload(path, gpu, brush, 3);
    let project = Project::open(path).unwrap();
    let loaded = project.load_checkpoint_verified("10", 2).unwrap();
    let dataset_record = project.dataset("images").unwrap();
    let data = Dataset::synthetic(
        &dataset_record.reconstruction().unwrap(),
        &dataset_record.index().root,
        loaded.clip,
        &dataset_record.index().sampling.validation,
    )
    .unwrap();
    let asset = project
        .gaussian_asset(PointVersion {
            asset: AssetId(100),
            topology: 0,
            data: 0,
        })
        .unwrap();
    let mut trainer = brush
        .fixed_trainer(asset.points.parameters().clone(), schedule())
        .unwrap();
    let stream = data
        .prefetch(
            Cursor {
                seed: 128,
                position: 0,
            },
            3,
            Box::new(BrushLoader),
        )
        .unwrap();
    let mut gate = trainer
        .owned_step_boundary(
            gpu,
            loaded.contract.binding.clone(),
            Box::new(stream),
            loaded.contract.split_step,
        )
        .unwrap();
    Inputs::Shuffled(&data)
        .restore(&mut gate, &loaded.bytes, 3)
        .unwrap();
    gate.begin_step().unwrap();
    gate.finish_step_detailed().unwrap();
    gate.flush().unwrap();
    let resumed = Inputs::Shuffled(&data).capture(&gate).unwrap();
    assert_eq!(
        resumed, continuous,
        "exact resume diverged from continuous training"
    );
}

fn wait_for_export(export: Export) {
    for _ in 0..600 {
        if let Some(result) = export.progress().result {
            assert_eq!(result, Ok(()));
            return;
        }
        thread::sleep(Duration::from_millis(5));
    }
    panic!("export did not finish");
}

fn assert_exports_and_resume_rejection(path: &Path) {
    let project = Project::open(path).unwrap();
    let asset = project
        .gaussian_asset(PointVersion {
            asset: AssetId(100),
            topology: 0,
            data: 0,
        })
        .unwrap();
    let exports = path.parent().unwrap().join("exports");
    fs::create_dir_all(&exports).unwrap();
    let ply_path = exports.join("model.ply");
    wait_for_export(
        Export::start(
            ExportSource::capture(&asset.points, asset.points.version()).unwrap(),
            ExportFormat::Ply(ply_export::PlyExportOptions {
                up_axis: ply_export::UpAxis::NegY,
                ..Default::default()
            }),
            ply_path.clone(),
        )
        .unwrap(),
    );
    let ply = fs::read(&ply_path).unwrap();
    assert!(ply.starts_with(b"ply\n"));
    assert!(ply_export::validate_for_exact_training_resume(&ply).is_err());

    let sog_path = exports.join("model.sog");
    wait_for_export(
        Export::start(
            ExportSource::capture(&asset.points, asset.points.version()).unwrap(),
            ExportFormat::Sog(SogVersion::V3),
            sog_path.clone(),
        )
        .unwrap(),
    );
    let sog = fs::read(&sog_path).unwrap();
    assert!(!sog.is_empty());
    assert!(pensieve_io::sog::validate_for_exact_training_resume(&sog).is_err());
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
        self.click_nth(label, 0);
    }

    fn click_nth(&mut self, label: &str, occurrence: usize) {
        let output = self.draw(Vec::new());
        let pos = output
            .shapes
            .iter()
            .filter_map(|shape| match &shape.shape {
                egui::Shape::Text(text) if text.galley.text().contains(label) => {
                    Some(text.visual_bounding_rect().center())
                }
                _ => None,
            })
            .nth(occurrence)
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
        for _ in 0..12 {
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
    create_project(&project);

    let mut harness = Harness::new();
    let gpu = harness.studio.viewer.share_gpu();
    let brush = harness.studio.test_brush().clone();
    create_checkpoints(&project, &gpu, &brush);
    assert_exact_resume_continuity(&project, &gpu, &brush);
    assert_exports_and_resume_rejection(&project);
    gpu.handles().wait(None).unwrap();
    drop(brush);
    drop(gpu);
    let (_, workspace) = Project::open_workspace(&project).unwrap();
    assert!(workspace.is_some());
    let project_check = Project::open(&project).unwrap();
    let asset_check = project_check
        .gaussian_asset(PointVersion {
            asset: AssetId(100),
            topology: 0,
            data: 0,
        })
        .unwrap();
    assert!(
        asset_check
            .points
            .snapshot_at(asset_check.index.version)
            .is_ok()
    );
    drop(project_check);
    harness.drop_project(&project);
    harness.settle();
    assert_eq!(
        harness.studio.viewer.asset_cards().len(),
        1,
        "warning={:?} error={:?} text={:?}",
        harness.studio.test_warning(),
        harness.studio.test_project_failure(),
        harness.text()
    );
    assert_eq!(
        harness.studio.viewer.asset_cards()[0].state,
        pensieve_application::viewer::AssetState::InUse
    );
    let asset_text = harness.studio.test_asset_panel_texts();
    assert!(asset_text.iter().any(|text| text.contains("In use")));
    assert!(asset_text.iter().any(|text| text.contains("Instantiate")));
    harness.click("Assets");
    harness.settle();
    let assets = harness.text();
    assert!(
        assets.iter().any(|text| text.contains("Reload to GPU")),
        "assets={assets:?}"
    );
    assert!(
        assets.iter().any(|text| text.contains("Metadata only")),
        "assets={assets:?}"
    );
    assert!(
        assets.iter().any(|text| text.contains("In use")),
        "assets={assets:?}"
    );
    harness.click("Reload to GPU");
    harness.settle();
    let reloaded_assets = harness.text();
    assert!(
        reloaded_assets
            .iter()
            .any(|text| text.contains("Available")),
        "assets={reloaded_assets:?}"
    );
    harness.click_nth("Instantiate", 1);
    harness.settle();
    assert!(
        harness.studio.viewer.rows().len() >= 3,
        "rows={} text={:?} warning={:?} error={:?}",
        harness.studio.viewer.rows().len(),
        harness.text(),
        harness.studio.test_warning(),
        harness.studio.test_project_failure()
    );
    assert!(harness.studio.test_error_is_none());

    // A copied project with a tampered checkpoint is rejected while the
    // mounted source remains available for the live UI assertions.
    let tampered = root.path().join("tampered.pensieve");
    Project::restore(&project, &tampered).unwrap();
    let block = active_tree(&tampered).join("training/runs/10/checkpoints/step_2/context.bin");
    let mut bytes = fs::read(&block).unwrap();
    bytes[0] ^= 0x33;
    fs::write(block, bytes).unwrap();
    let tampered_project = Project::open(&tampered).unwrap();
    assert!(tampered_project.checkpoint_summary("10").is_err());
    drop(tampered_project);

    harness.click("History");
    harness.settle();
    let history = harness.text();
    assert!(history.iter().any(|item| item.contains("Training runs")));
    assert!(history.iter().any(|item| item.contains("Run 10")));
    assert!(history.iter().any(|item| item.contains("Run 20")));
    assert!(history.iter().any(|item| item.contains("Run 30")));
    assert!(history.iter().any(|item| item.contains("Archived")));
    assert!(
        history.iter().any(|item| item.contains("Checkpoints 1, 2")),
        "history={history:?}"
    );

    harness.click("Run 30");
    harness.settle();
    let archived = harness.text();
    assert!(archived.iter().any(|item| item.contains("Archived")));
    assert!(
        archived.iter().any(|item| item.contains("Derive")),
        "archived={archived:?}"
    );
    harness.click("Derive");
    harness.settle();
    let derive_notice = harness.studio.test_notice().map(str::to_owned);
    let derive_text = harness.text();
    assert!(
        derive_notice
            .as_deref()
            .is_some_and(|notice| notice.contains("30-branch")),
        "notice={:?} text={:?}",
        derive_notice,
        derive_text
    );
    assert!(harness.studio.test_error_is_none());

    let live_block =
        active_tree(&project).join("training/runs/10/checkpoints/step_1/parameters.bin");
    let mut bytes = fs::read(&live_block).unwrap();
    let original_step1 = bytes.clone();
    bytes[0] ^= 0x5a;
    fs::write(&live_block, bytes).unwrap();
    harness.studio.test_invalidate_training_run_cache();
    harness.settle();
    let damaged_history = harness.text();
    assert!(
        damaged_history.iter().any(|item| item.contains("Damaged")),
        "history={damaged_history:?}"
    );
    assert!(
        damaged_history
            .iter()
            .any(|item| item.contains("Damaged checkpoints: 1")),
        "history={damaged_history:?}"
    );
    fs::write(&live_block, original_step1).unwrap();

    harness.click("Run 10");
    harness.settle();
    let selected = harness.text();
    assert!(
        selected.iter().any(|item| item.contains("Lineage")),
        "selected={selected:?}"
    );
    assert!(selected.iter().any(|item| item.contains("Resume training")));
    harness.click("Resume");
    harness.settle();
    assert_eq!(
        harness.studio.test_resumed_training_step(),
        Some(2),
        "text={:?} warning={:?} error={:?}",
        harness.text(),
        harness.studio.test_warning(),
        harness.studio.test_project_failure()
    );
    assert!(harness.studio.is_synthetic_training_open_for_test());
    assert!(
        harness
            .text()
            .iter()
            .any(|item| item.contains("Loaded checkpoint 2 from Run 10"))
    );
    assert!(harness.studio.test_error_is_none());

    for key in [
        "runs.resume_failed",
        "runs.resume_loaded",
        "runs.archived_resume_blocked",
        "runs.derive_branch",
        "export.ply_exact_resume_blocked",
        "export.sog_exact_resume_blocked",
        "exit.safe_checkpoint_failed",
    ] {
        assert!(pensieve_ui::i18n::text(key, pensieve_ui::i18n::Language::En).is_some());
        assert!(pensieve_ui::i18n::text(key, pensieve_ui::i18n::Language::Zh).is_some());
    }
    pensieve_ui::i18n::validate_catalog().unwrap();

    harness.studio.preferences.language = pensieve_ui::i18n::Language::Zh;
    harness.frame();
    let zh = harness.text();
    assert!(zh.iter().any(|item| item.contains("训练运行与分支")));
    harness.studio.preferences.language = pensieve_ui::i18n::Language::En;
    harness.frame();

    // The safe-checkpoint failure remains a modal state after a second frame.
    harness
        .studio
        .exit_guard
        .request(pensieve_ui::exit::ExitIntent::CloseWindow, true, true);
    assert!(harness.studio.test_cancel_exit_tasks());
    let persisted = Project::open_read_only(&project).unwrap();
    let baseline_runs = persisted.run_ids().unwrap();
    let baseline_summary = persisted.checkpoint_summary("10").unwrap();
    assert!(baseline_summary.healthy_steps.len() >= 2);
    assert!(baseline_summary.damaged_steps.is_empty());
    drop(persisted);
    harness.studio.exit_guard.clear();

    // A real second resume exercises the injected writer failure. The modal
    // remains pending and the second click cannot discard the live workspace.
    harness.click("History");
    harness.settle();
    harness.click("Run 10");
    harness.settle();
    harness.click("Resume");
    harness.settle();
    harness.studio.test_inject_checkpoint_write_failure(true);
    harness
        .studio
        .exit_guard
        .request(pensieve_ui::exit::ExitIntent::CloseWindow, true, true);
    assert!(!harness.studio.test_cancel_exit_tasks());
    harness.frame();
    assert!(
        harness
            .text()
            .iter()
            .any(|item| item.contains("Training could not be safely checkpointed"))
    );
    assert!(!harness.studio.test_cancel_exit_tasks());
    harness.frame();
    assert!(
        harness
            .text()
            .iter()
            .any(|item| item.contains("Training could not be safely checkpointed"))
    );
    harness.studio.test_inject_checkpoint_write_failure(false);
    let persisted = Project::open_read_only(&project).unwrap();
    assert_eq!(persisted.run_ids().unwrap(), baseline_runs);
    let failed_summary = persisted.checkpoint_summary("10").unwrap();
    assert_eq!(failed_summary.healthy_steps, baseline_summary.healthy_steps);
    assert!(failed_summary.damaged_steps.is_empty());
    drop(persisted);
    assert!(harness.studio.test_project_failure().is_none());
    assert!(harness.studio.test_error_is_none());
    harness.click("Cancel");
    assert!(harness.studio.exit_guard.pending().is_none());
    assert!(
        !harness
            .text()
            .iter()
            .any(|item| item.contains("Task failed"))
    );

    harness.finish();
}
