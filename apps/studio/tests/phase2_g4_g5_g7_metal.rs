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
    assert_ne!(m_off, alpha100, "M changes the unselected center pass");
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
