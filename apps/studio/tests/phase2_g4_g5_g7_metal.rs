#![cfg(target_os = "macos")]

//! Release Metal regression for the Phase 2 combined editing pack.
//! History inspection and failed seeks use the same worker-backed Studio
//! session that the nine-tool replay drives.

#[path = "../../../tests/tool_mode/mod.rs"]
mod fixture;

use eframe::wgpu;
use fixture::{SCRIPT, release, seed, start};
use pensieve_editor::workspace::{Action, Script};
use pensieve_editor::{Modifier, workspace::Scope};
use pensieve_engine::PackedGaussians;
use pensieve_scene::{
    AssetId, EditMasks, SceneNodeId,
    camera::{Camera, ClipPlanes, Intrinsics, Pose},
};
use pensieve_viewport::ModelRequest;
use pensieve_viewport::{DoubleBuffer, ProjectionMode};
use serde_json::{Value, json};
use std::{thread::sleep, time::Duration};

#[test]
fn phase2_g4_g5_g7_history_and_atomic_metal() {
    let (gpu, brush) = start();
    let root = tempfile::tempdir().unwrap();
    seed(root.path(), &gpu, &brush);
    let mut config: Value = serde_json::from_slice(SCRIPT).unwrap();
    config["commands"] = json!([]);
    let mut desktop = pensieve_studio::editor::Desktop::open_sync(
        gpu.clone(),
        brush.clone(),
        root.path(),
        &serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();

    desktop.submit(Action::Pause).unwrap();
    desktop.submit(Action::Lock).unwrap();
    let before = desktop.state().clone();
    assert_eq!(before["phase"], "Locked");
    assert_eq!(before["history"]["cursor"], 0);
    assert_eq!(before["history"]["branch"]["undo"], 0);
    assert!(before["history"]["bytes"].as_u64().is_some());

    let error = desktop.submit(Action::Seek { version: 99 }).unwrap_err();
    assert!(error.contains("unknown") || error.contains("version"));
    assert_eq!(desktop.state(), &before);
    assert!(
        !desktop.failed(),
        "ordinary command errors must not mark startup failed"
    );

    desktop
        .submit(Action::Add {
            id: 1,
            value: Modifier::Hide,
            scope: Scope::All,
        })
        .unwrap();
    let edited = desktop.state().clone();
    assert_eq!(edited["history"]["cursor"], 1);
    assert_eq!(edited["history"]["branch"]["undo"], 1);
    assert_eq!(edited["history"]["records"][0]["version"], 1);
    assert!(edited["history"]["bytes"].as_u64().unwrap() > 0);

    desktop.submit(Action::Seek { version: 0 }).unwrap();
    assert_eq!(desktop.state()["history"]["current"], 0);
    assert_eq!(desktop.state()["history"]["branch"]["redo"], 1);

    desktop
        .submit(Action::Add {
            id: 2,
            value: Modifier::Hide,
            scope: Scope::All,
        })
        .unwrap();
    let branched = desktop.state().clone();
    assert_eq!(branched["history"]["current"], 2);
    assert_eq!(branched["history"]["records"].as_array().unwrap().len(), 1);
    assert_eq!(branched["history"]["records"][0]["version"], 2);
    let branch_error = desktop.submit(Action::Seek { version: 1 }).unwrap_err();
    assert!(branch_error.contains("unknown") || branch_error.contains("version"));
    assert_eq!(desktop.state(), &branched);
    desktop.submit(Action::Seek { version: 0 }).unwrap();
    assert_eq!(desktop.state()["history"]["current"], 0);

    desktop.submit(Action::Return).unwrap();
    let read_only_error = desktop
        .submit(Action::Add {
            id: 9,
            value: Modifier::Hide,
            scope: Scope::All,
        })
        .unwrap_err();
    assert!(
        read_only_error.contains("training running")
            || read_only_error.contains("read-only")
            || read_only_error.contains("locked")
    );
    drop(desktop);
    let script = Script::parse(SCRIPT).unwrap();
    assert!(
        script.commands.len() >= 9,
        "nine-tool replay must stay covered"
    );
    let report = pensieve_editor::workspace::replay(&gpu, &brush, root.path(), &script).unwrap();
    assert_eq!(report["status"], "ok");
    assert_eq!(
        report["steps"].as_array().unwrap().len(),
        script.commands.len()
    );
    assert!(report["steps"].as_array().unwrap().iter().all(|step| {
        step["state_sha256"].as_str().is_some()
            && step["parameters_sha256"].as_str().is_some()
            && step["visible"].is_array()
    }));
    let source = PackedGaussians::from_parts(
        3,
        1,
        vec![
            -0.5, 0., 2.5, 1., 0., 0., 0., -2., -2., -2., 0., 0., 2., 1., 0., 0., 0., -2., -2.,
            -2., 0.5, 0., 1.5, 1., 0., 0., 0., -2., -2., -2.,
        ],
        vec![1., 0., 0., 0., 1., 0., 0., 0., 1.],
        vec![0., 0., 0.],
    )
    .unwrap();
    let mut masks = EditMasks::new(3).unwrap();
    for row in 0..3 {
        masks
            .set(pensieve_scene::Mask::Visibility, row, true)
            .unwrap();
    }
    let mut upload = brush.assets(&gpu).begin(AssetId(901), 3, 1, 3).unwrap();
    upload.write(&source, || {}).unwrap();
    let version = upload.finish_with_masks(masks).unwrap().publish().unwrap();
    assert_eq!(version.asset, AssetId(901));
    let selected_id = gpu
        .asset_store()
        .get(AssetId(901))
        .unwrap()
        .points()
        .point_at(version, 1)
        .unwrap()
        .id;
    let script_camera = script.view.camera().unwrap();
    let mut stepped = pensieve_studio::editor::Desktop::open_sync(
        gpu.clone(),
        brush.clone(),
        root.path(),
        SCRIPT,
    )
    .unwrap();
    stepped.submit(Action::Pause).unwrap();
    stepped.submit(Action::Lock).unwrap();
    let mut stepped_frames = DoubleBuffer::default();
    for (step, action) in script.commands.iter().enumerate().skip(3).take(17) {
        stepped.submit(action.clone()).unwrap();
        let id = 10_000 + step as u64;
        let request = ModelRequest::from_camera(AssetId(901), script_camera)
            .with_instance_node(SceneNodeId(script.instance))
            .with_center_overlay(true, 0.6);
        brush
            .render_selection(&gpu, &mut stepped_frames, id, request.clone())
            .unwrap();
        gpu.handles().wait(None).unwrap();
        let frame = stepped_frames.take(Some(id)).expect("step Metal frame");
        assert_eq!(frame.id(), id);
        assert!(frame.generation() > 0);
        let diagnostic_2d = brush.export_rgb(&gpu, request).unwrap();
        assert!(
            !diagnostic_2d.is_empty(),
            "independent 2D diagnostic is blank"
        );
    }
    stepped_frames.close();
    drop(stepped);

    let invalid_root = root.path().join("missing-startup-root");
    let mut failed_start =
        pensieve_studio::editor::Desktop::start(gpu.clone(), brush.clone(), &invalid_root, SCRIPT)
            .unwrap();
    let context = eframe::egui::Context::default();
    for _ in 0..40 {
        let _ = context.run_ui(
            eframe::egui::RawInput {
                screen_rect: Some(eframe::egui::Rect::from_min_size(
                    eframe::egui::Pos2::ZERO,
                    eframe::egui::vec2(320., 240.),
                )),
                ..Default::default()
            },
            |ui| failed_start.show_nonblocking(ui),
        );
        if failed_start.failed() {
            break;
        }
        sleep(Duration::from_millis(5));
    }
    assert!(
        failed_start.failed(),
        "invalid Desktop startup did not settle"
    );
    drop(failed_start);
    let camera = Camera {
        pose: Pose::new(Default::default(), Default::default()).unwrap(),
        clip: ClipPlanes::new(0.1, 10.).unwrap(),
        intrinsics: Intrinsics::from_colmap(
            [320, 200].into(),
            "PINHOLE",
            &[200., 200., 160., 100.],
        )
        .unwrap(),
    };
    let selected_request = ModelRequest::from_camera(AssetId(901), camera)
        .with_instance_node(SceneNodeId(0))
        .with_selected_ids(SceneNodeId(0), [selected_id].into_iter().collect());
    assert!(
        !selected_request
            .clone()
            .with_center_overlay(false, 0.0)
            .draw_centers()
    );
    assert!(
        selected_request
            .clone()
            .with_center_overlay(false, 1.0)
            .draw_centers()
    );
    let render = |alpha: f32| {
        brush
            .export_rgb(
                &gpu,
                selected_request.clone().with_center_overlay(true, alpha),
            )
            .unwrap()
    };
    let hidden = render(0.0);
    let plain = brush
        .export_rgb(
            &gpu,
            ModelRequest::from_camera(AssetId(901), camera).with_instance_node(SceneNodeId(0)),
        )
        .unwrap();
    let alpha20 = render(0.2);
    let alpha60 = render(0.6);
    let selected_alpha100 = render(1.0);
    let alpha100 = brush
        .export_rgb(
            &gpu,
            ModelRequest::from_camera(AssetId(901), camera)
                .with_instance_node(SceneNodeId(0))
                .with_center_overlay(true, 1.0),
        )
        .unwrap();
    assert_eq!(hidden.len(), alpha100.len());
    assert_eq!(hidden, plain, "alpha zero must hide the center pass");
    assert!(hidden != alpha20 || hidden != alpha60 || hidden != alpha100);
    assert!(
        alpha20.iter().map(|v| u64::from(*v)).sum::<u64>()
            < alpha60.iter().map(|v| u64::from(*v)).sum::<u64>()
    );
    assert!(
        alpha60.iter().map(|v| u64::from(*v)).sum::<u64>()
            < alpha100.iter().map(|v| u64::from(*v)).sum::<u64>()
    );
    let golden = selected_alpha100
        .as_chunks::<3>()
        .0
        .iter()
        .filter(|pixel| {
            pixel[0] > pixel[1] && pixel[1] > pixel[2] && pixel[0].saturating_sub(pixel[2]) > 30
        })
        .count();
    assert!(golden > 0, "real center pass produced no warm-gold pixels");
    let colors =
        selected_alpha100
            .as_chunks::<3>()
            .0
            .iter()
            .fold([0usize; 3], |mut counts, pixel| {
                let spread = u8::max(pixel[0], u8::max(pixel[1], pixel[2]))
                    .saturating_sub(u8::min(pixel[0], u8::min(pixel[1], pixel[2])));
                if spread > 12 {
                    let channel = pixel
                        .iter()
                        .enumerate()
                        .max_by_key(|(_, value)| **value)
                        .map(|(index, _)| index)
                        .unwrap_or(0);
                    counts[channel] += 1;
                }
                counts
            });
    assert!(
        colors.iter().all(|count| *count > 0),
        "multi-point colors collapsed: {colors:?}"
    );
    let m_off = brush
        .export_rgb(
            &gpu,
            selected_request.clone().with_center_overlay(false, 1.0),
        )
        .unwrap();
    assert_ne!(
        m_off, plain,
        "selected center must remain visible with M disabled"
    );
    assert_ne!(
        m_off, selected_alpha100,
        "M=off must hide unselected center markers"
    );
    let m_off_golden = m_off
        .as_chunks::<3>()
        .0
        .iter()
        .filter(|pixel| {
            pixel[0] > pixel[1] && pixel[1] > pixel[2] && pixel[0].saturating_sub(pixel[2]) > 30
        })
        .count();
    assert!(
        m_off_golden > 0,
        "M-disabled selected point lost warm-gold marker"
    );
    println!(
        "CENTERS_METAL alpha0={} alpha20={} alpha60={} alpha100={} golden={golden} colors={colors:?}",
        hidden.iter().map(|v| u64::from(*v)).sum::<u64>(),
        alpha20.iter().map(|v| u64::from(*v)).sum::<u64>(),
        alpha60.iter().map(|v| u64::from(*v)).sum::<u64>(),
        alpha100.iter().map(|v| u64::from(*v)).sum::<u64>()
    );
    let mut frames = DoubleBuffer::default();
    let perspective = ModelRequest::from_camera(AssetId(901), camera)
        .with_instance_node(SceneNodeId(0))
        .with_selected_ids(SceneNodeId(0), [selected_id].into_iter().collect())
        .with_center_overlay(true, 0.6);
    brush
        .render_selection(&gpu, &mut frames, 1, perspective.clone())
        .unwrap();
    gpu.handles().wait(None).unwrap();
    let frame = frames.take(Some(1)).expect("3D Metal frame");
    assert_eq!(frame.id(), 1);
    assert!(frame.generation() > 0);
    drop(frame);
    let orthographic = perspective.with_projection(ProjectionMode::Orthographic);
    brush
        .render_selection(&gpu, &mut frames, 2, orthographic)
        .unwrap();
    gpu.handles().wait(None).unwrap();
    assert_eq!(
        frames.take(Some(2)).expect("orthographic Metal frame").id(),
        2
    );
    frames.close();
    gpu.release_asset(AssetId(901)).unwrap();
    release(gpu, brush);
}
