#![cfg(target_os = "macos")]

//! Release Metal coverage for the K7/T10 closeout. The interaction case uses
//! the default Studio darkroom, while the retrain case opens the production
//! RunStore and fixed trainer path directly.

#[path = "../src/app.rs"]
#[allow(dead_code)]
mod app;

use eframe::egui::{Event, Key, Modifiers, PointerButton, Pos2, vec2};
use pensieve_application::retrain::{Destination, RunStore};
use pensieve_brush::BrushViewer;
use pensieve_core::SceneNodeId;
use pensieve_editor::{EditCommandHistory, EditCommandTarget};
use pensieve_engine::{HostBatch, TrainingSample};
use pensieve_engine::{PackedGaussians, retrain::Schedule};
use pensieve_scene::AssetId;
use pensieve_scene::camera::{Camera, ClipPlanes, Intrinsics, Pose};
use pensieve_ui::i18n::{self, Language};
use std::path::{Path, PathBuf};

fn write_model(root: &Path) -> PathBuf {
    let path = root.join("phase2-k7-t10.ply");
    let mut bytes = format!(
        "ply\nformat binary_little_endian 1.0\nelement vertex 3\n{}end_header\n",
        [
            "x", "y", "z", "rot_0", "rot_1", "rot_2", "rot_3", "scale_0", "scale_1", "scale_2",
            "opacity", "f_dc_0", "f_dc_1", "f_dc_2",
        ]
        .into_iter()
        .map(|field| format!("property float {field}\n"))
        .collect::<String>()
    )
    .into_bytes();
    for [x, y, z, opacity] in [
        [-0.5_f32, 0., 2., -2.],
        [0., 0.25, 2.2, 0.],
        [0.5, -0.25, 2.4, 2.],
    ] {
        for value in [
            x, y, z, 1., 0., 0., 0., -2., -2., -2., opacity, 0.2, 0.1, 0.4,
        ] {
            bytes.extend(value.to_le_bytes());
        }
    }
    std::fs::write(&path, bytes).unwrap();
    path
}

fn settle(desktop: &mut app::Desktop) {
    for _ in 0..8 {
        desktop.draw(vec![]);
    }
}

fn model() -> PackedGaussians {
    PackedGaussians::from_parts(
        2,
        1,
        vec![
            -0.2, 0., 2., 1., 0., 0., 0., -2., -2., -2., 0.2, 0.1, 2., 1., 0., 0., 0., -2., -2.,
            -2.,
        ],
        vec![0.2, 0.1, 0.4, 0.2, 0.1, 0.4],
        vec![0., 0.],
    )
    .unwrap()
}

fn schedule() -> Schedule {
    let rates = pensieve_application::TrainingConfig::default().rates;
    Schedule {
        initial: rates,
        position_end: 1.0e-4,
        steps: 1,
    }
}

struct Batch(Vec<u8>);

impl HostBatch<Camera> for Batch {
    fn camera(&self) -> Camera {
        Camera {
            intrinsics: Intrinsics::from_colmap([32, 32].into(), "PINHOLE", &[29., 31., 16., 16.])
                .unwrap(),
            pose: Pose::new(Default::default(), [0., 0., 0.].into()).unwrap(),
            clip: ClipPlanes::new(0.1, 10.).unwrap(),
        }
    }

    fn rgba(&self) -> &[u8] {
        &self.0
    }

    fn masked(&self) -> bool {
        true
    }

    fn has_alpha(&self) -> bool {
        true
    }
}

const RETRAIN_TARGET: EditCommandTarget = EditCommandTarget {
    document_id: 7101,
    asset: AssetId(7102),
    instance: SceneNodeId(1),
};

#[test]
fn phase2_k7_t10_studio_default_darkroom_offscreen_metal() {
    if std::env::var_os("PENSIEVE_PHASE2_K7_T10_CHILD").is_none() {
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "phase2_k7_t10_studio_default_darkroom_offscreen_metal",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("PENSIEVE_PHASE2_K7_T10_CHILD", "1")
            .output()
            .unwrap();
        println!("{}", String::from_utf8_lossy(&result.stdout));
        eprintln!("{}", String::from_utf8_lossy(&result.stderr));
        assert!(result.status.success());
        return;
    }

    app::top_metal_frames(|desktop, root| {
        desktop.drop_model(write_model(root));
        settle(desktop);
        let node = desktop.native.app.viewer.preview().unwrap();
        desktop
            .native
            .app
            .phase2_prepare_pointer_fixture(node)
            .unwrap();
        desktop.press(Key::Escape, false);
        settle(desktop);
        if desktop.has("Edit") {
            desktop.click(desktop.label("Edit"));
            settle(desktop);
        }
        let uploads_before_camera = desktop.native.app.phase2_preview_uploads();
        let viewport_center = Pos2::new(474., 326.);
        desktop.drag(viewport_center, viewport_center + vec2(18., 0.));
        settle(desktop);
        assert_eq!(
            desktop.native.app.phase2_preview_uploads(),
            uploads_before_camera,
            "same-version camera motion reused preview GPU parameters"
        );
        let (gizmo, _) = desktop
            .native
            .app
            .phase2_pointer_handles(node)
            .expect("default darkroom gizmo and crop handles");
        let before_fence = desktop.native.app.phase2_preview_fence();
        let before_history = desktop.native.app.phase2_editor_history_cursor().unwrap();
        desktop.draw(vec![
            Event::PointerMoved(gizmo),
            Event::PointerButton {
                pos: gizmo,
                pressed: true,
                button: PointerButton::Primary,
                modifiers: Modifiers::NONE,
            },
        ]);
        let end = Pos2::new(gizmo.x + 24., gizmo.y);
        desktop.draw(vec![Event::PointerMoved(end)]);
        settle(desktop);
        let after_fence = desktop.native.app.phase2_preview_fence();
        let feedback = desktop.native.app.phase2_preview_feedback();
        assert!(after_fence.0 > before_fence.0 && after_fence.1 > before_fence.1);
        assert!(feedback.0 > 0);
        assert_eq!(feedback.1, feedback.0);
        assert!(feedback.3 <= 50.);
        assert_eq!(
            desktop.native.app.phase2_editor_history_cursor(),
            Some(before_history)
        );
        desktop.draw(vec![Event::Key {
            key: Key::Escape,
            physical_key: Some(Key::Escape),
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        }]);
        settle(desktop);
        assert!(desktop.native.app.phase2_preview_feedback().2 >= 1);
        assert_eq!(
            desktop.native.app.phase2_editor_history_cursor(),
            Some(before_history)
        );
        assert_eq!(desktop.native.app.phase2_ledgers().1, 0);
        for language in [Language::En, Language::Zh] {
            assert!(i18n::text("modifier.retrain", language).is_some());
            assert!(i18n::text("editor.branch_started", language).is_some());
            assert!(i18n::text("editor.started_run", language).is_none());
        }
        assert!(desktop.native.app.phase2_error().is_none());
    });
}

#[test]
fn phase2_t10_runstore_fixed_trainer_restore_metal() {
    if std::env::var_os("PENSIEVE_PHASE2_T10_RUNSTORE_CHILD").is_none() {
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "phase2_t10_runstore_fixed_trainer_restore_metal",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("PENSIEVE_PHASE2_T10_RUNSTORE_CHILD", "1")
            .output()
            .unwrap();
        println!("{}", String::from_utf8_lossy(&result.stdout));
        eprintln!("{}", String::from_utf8_lossy(&result.stderr));
        assert!(result.status.success());
        return;
    }

    app::top_metal_frames(|desktop, root| {
        let training = tempfile::tempdir_in(root).unwrap();
        let gpu = desktop.native.app.viewer.gpu();
        let brush: &BrushViewer = desktop.native.app.test_brush();
        let store = RunStore::open(training.path(), gpu, brush).unwrap();
        let mut source = store
            .create(
                Destination {
                    run: pensieve_core::TrainingRunId(7101),
                    asset: AssetId(7102),
                    schedule: schedule(),
                },
                model(),
            )
            .unwrap();
        let sample = TrainingSample(7);
        let batch = Batch(vec![255; 32 * 32 * 4]);
        source.step(sample, &batch).unwrap();
        source.save().unwrap();
        let source_manifest = source.record_sha256().unwrap();
        let mut edit = source.edit().unwrap();
        let (lease, frame) = edit.lock().unwrap();
        let history =
            EditCommandHistory::bind(edit.scheduler(), lease, &frame, gpu, RETRAIN_TARGET).unwrap();
        let branch = edit
            .branch(
                pensieve_core::TrainingRunId(7101),
                lease,
                &frame,
                &history,
                Destination {
                    run: pensieve_core::TrainingRunId(7103),
                    asset: AssetId(7104),
                    schedule: schedule(),
                },
                &pensieve_core::Cancellation::default(),
            )
            .unwrap();
        assert!(branch.source_locked());
        let branch_manifest = branch.record_sha256().unwrap();
        drop(branch);
        drop(history);
        drop(edit);
        drop(source);
        let restored = store
            .restore(pensieve_core::TrainingRunId(7103), 0)
            .unwrap();
        assert!(restored.source_locked());
        assert_eq!(restored.trainer().checkpoint().unwrap().completed, 0);
        assert_eq!(branch_manifest, restored.record_sha256().unwrap(),);
        assert_eq!(
            source_manifest,
            String::from_utf8(
                std::fs::read(
                    store
                        .path(pensieve_core::TrainingRunId(7101))
                        .join("run.sha256")
                )
                .unwrap(),
            )
            .unwrap(),
        );
        println!("T10 fixed topology source_locked=true step=0 source_sha256_unchanged=true");
    });
}
