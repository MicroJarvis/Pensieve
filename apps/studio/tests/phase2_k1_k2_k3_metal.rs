#![cfg(target_os = "macos")]

//! Release Metal coverage for the Phase 2 K1/K2/K3 pack.
//! The contract test uses the same production evaluator, crop overlay and
//! gizmo entry points used by Studio. The shell test boots the default darkroom
//! through the real offscreen Metal harness.

use eframe::egui::{Event, Key, Modifiers, PointerButton, Pos2};
use pensieve_editor::{
    ModifierAdjustment, ModifierNode, ModifierScope,
    document::{Document, Instance, Kind, Node, Scene},
};
use pensieve_engine::PackedGaussians;
use pensieve_gpu::Gpu;
use pensieve_scene::{AssetId, AssetPoints, DVec3, modifiers::*};
use pensieve_ui::i18n::{self, Language};
use pensieve_viewport::{
    Ray,
    crop::{CropGeometry, CropHandle},
    gizmo::{Axis, Drag, DragError, Geometry, GizmoSpace, Handle},
};
use std::{
    path::{Path, PathBuf},
    thread::sleep,
    time::Duration,
};

#[path = "../src/app.rs"]
#[allow(dead_code)]
mod app;

fn model() -> PackedGaussians {
    PackedGaussians::from_parts(
        4,
        1,
        vec![
            -0.75, -0.25, 2., 1., 0., 0., 0., -4., -4., -4., -0.25, 0.25, 2., 1., 0., 0., 0., -4.,
            -4., -4., 0.25, -0.25, 2., 1., 0., 0., 0., -4., -4., -4., 0.75, 0.25, 2., 1., 0., 0.,
            0., -4., -4., -4.,
        ],
        vec![0.25; 12],
        vec![0.; 4],
    )
    .unwrap()
}

fn write_model(root: &Path) -> PathBuf {
    let path = root.join("phase2-k1-k2-k3.ply");
    let mut bytes = format!(
        "ply\nformat binary_little_endian 1.0\nelement vertex 4\n{}end_header\n",
        [
            "x", "y", "z", "rot_0", "rot_1", "rot_2", "rot_3", "scale_0", "scale_1", "scale_2",
            "opacity", "f_dc_0", "f_dc_1", "f_dc_2",
        ]
        .into_iter()
        .map(|field| format!("property float {field}\n"))
        .collect::<String>()
    )
    .into_bytes();
    for [x, y, z] in [
        [-0.75, -0.25, 2.],
        [-0.25, 0.25, 2.],
        [0.25, -0.25, 2.],
        [0.75, 0.25, 2.],
    ] {
        let values: [f32; 14] = [x, y, z, 1., 0., 0., 0., -4., -4., -4., 0., 1., 0., 0.];
        for value in values {
            bytes.extend(value.to_le_bytes());
        }
    }
    std::fs::write(&path, bytes).unwrap();
    path
}

#[test]
fn phase2_k1_k2_k3_modifier_gizmo_crop_contract() {
    let points = AssetPoints::fresh(AssetId(250), model()).unwrap();
    let mut stack = ModifierEvaluator::new(&points);
    for id in 1..=MAX_MODIFIER_NODES as u64 {
        stack
            .add(ModifierNode::new(ModifierId(id), Modifier::Hide))
            .unwrap();
    }
    assert_eq!(
        stack.add(ModifierNode::new(ModifierId(99), Modifier::Hide)),
        Err(ModifierError::StackLimit)
    );

    let crop = CropVolume::boxed(Transform::default(), [1., 2., 3.], CropKeep::KeepInside).unwrap();
    assert_eq!(CropKeep::KeepInside.complement(), CropKeep::KeepOutside);
    let inside =
        CropVolume::boxed(Transform::default(), [1., 1., 1.], CropKeep::KeepInside).unwrap();
    let outside = CropVolume {
        keep: CropKeep::KeepOutside,
        ..inside
    };
    for point in [
        DVec3::new(0., 0., 0.),
        DVec3::new(1., 0., 0.),
        DVec3::new(1.0001, 0., 0.),
    ] {
        assert_ne!(inside.keeps(point), outside.keeps(point));
    }
    assert_eq!(CropGeometry::handles(crop).unwrap().len(), 14);
    let resized = CropGeometry::resize_box(
        crop,
        CropHandle::Face { axis: 0, side: 1 },
        DVec3::new(0.5, 0., 0.),
    )
    .unwrap();
    assert!(matches!(
        resized.shape,
        CropShape::Box {
            half_extents
        } if half_extents == [1.25, 2., 3.]
    ));
    assert_eq!(resized.transform.translation, [0.25, 0., 0.]);
    assert_eq!(
        CropGeometry::handles(resized)
            .unwrap()
            .into_iter()
            .find(|handle| handle.handle == CropHandle::Face { axis: 0, side: -1 })
            .unwrap()
            .position,
        [-1., 0., 0.]
    );
    assert_eq!(
        CropGeometry::handles(resized)
            .unwrap()
            .into_iter()
            .find(|handle| handle.handle == CropHandle::Face { axis: 0, side: 1 })
            .unwrap()
            .position,
        [1.5, 0., 0.]
    );
    assert!(
        CropGeometry::resize_box(
            resized,
            CropHandle::Face { axis: 0, side: -1 },
            DVec3::new(10., 0., 0.),
        )
        .is_err()
    );

    let transform_id = ModifierId(500);
    let mut gizmo_stack = ModifierEvaluator::new(&points);
    gizmo_stack
        .add(ModifierNode::new(
            transform_id,
            Modifier::Transform(Transform::default()),
        ))
        .unwrap();
    let ray = |at: DVec3| Ray {
        origin: DVec3::new(4., 5., 6.),
        direction: (at - DVec3::new(4., 5., 6.)).normalize(),
    };
    assert!(matches!(
        Drag::begin(
            &mut gizmo_stack,
            transform_id,
            Handle::Translate(Axis::X),
            1.,
            Ray {
                origin: DVec3::ZERO,
                direction: DVec3::X
            }
        ),
        Err(DragError::AmbiguousRay)
    ));
    let rotated_transform = Transform {
        rotation_xyzw: [
            0.,
            0.,
            std::f32::consts::FRAC_1_SQRT_2,
            std::f32::consts::FRAC_1_SQRT_2,
        ],
        ..Default::default()
    };
    assert!(matches!(
        Handle::Translate(Axis::X)
            .geometry_in_space(rotated_transform, 1., GizmoSpace::World)
            .unwrap(),
        Geometry::Segment { tip, .. } if tip.abs_diff_eq(DVec3::X, 1.0e-6)
    ));
    assert!(matches!(
        Handle::Translate(Axis::X)
            .geometry_in_space(rotated_transform, 1., GizmoSpace::Local)
            .unwrap(),
        Geometry::Segment { tip, .. } if tip.abs_diff_eq(DVec3::Y, 1.0e-6)
    ));
    let mut drag = Drag::begin(
        &mut gizmo_stack,
        transform_id,
        Handle::TranslatePlane(Axis::Z),
        1.,
        ray(DVec3::ZERO),
    )
    .unwrap()
    .with_snap(0.25)
    .unwrap()
    .with_fine_nudge(true);
    drag.update(&points, ray(DVec3::new(0.6, 0.4, 0.))).unwrap();
    drag.cancel().unwrap();
    assert_eq!(
        gizmo_stack.nodes()[0].modifier,
        Modifier::Transform(Transform::default())
    );

    let mut rotate_stack = ModifierEvaluator::new(&points);
    rotate_stack
        .add(ModifierNode::new(
            transform_id,
            Modifier::Transform(Transform::default()),
        ))
        .unwrap();
    let rotated = Drag::begin(
        &mut rotate_stack,
        transform_id,
        Handle::Rotate(Axis::Z),
        1.,
        ray(DVec3::Y),
    )
    .unwrap()
    .with_snap(std::f64::consts::FRAC_PI_2)
    .unwrap()
    .update(&points, ray(DVec3::X))
    .unwrap();
    let rotation = rotated.parameters().transforms();
    assert!((rotation[0].abs() - 0.25).abs() <= 1.0e-5);
    assert!((rotation[1].abs() - 0.75).abs() <= 1.0e-5);

    let mut scale_stack = ModifierEvaluator::new(&points);
    scale_stack
        .add(ModifierNode::new(
            transform_id,
            Modifier::Transform(Transform::default()),
        ))
        .unwrap();
    let scaled = Drag::begin(
        &mut scale_stack,
        transform_id,
        Handle::Scale(Axis::X),
        1.,
        ray(DVec3::X),
    )
    .unwrap()
    .with_snap(0.5)
    .unwrap()
    .update(&points, ray(DVec3::new(2., 0., 0.)))
    .unwrap();
    assert!((scaled.parameters().transforms()[0] + 1.5).abs() <= 1.0e-5);

    let points = std::sync::Arc::new(points);
    let version = points.version();
    let scene = Scene {
        id: 250,
        nodes: vec![Node::new(
            1,
            None,
            "Model",
            Kind::Instance(Instance::new(version)),
        )],
        selected: Some(1),
        preview: Some(1),
        ..Default::default()
    };
    let mut document = Document::new(scene, [points.clone()]).unwrap();
    let target = document.target(1).unwrap();
    document
        .modify(ModifierAdjustment::Add {
            target,
            node: ModifierNode::new(ModifierId(1), Modifier::Hide),
            merge_key: None,
        })
        .unwrap();
    document.checkout(0, 0).unwrap();
    document
        .modify(ModifierAdjustment::Add {
            target,
            node: ModifierNode {
                id: ModifierId(2),
                enabled: true,
                scope: ModifierScope::All,
                modifier: Modifier::Crop(crop),
            },
            merge_key: None,
        })
        .unwrap();
    let history = document.history().clone();
    let mut restored =
        Document::restore_checked(document.root().clone(), history, [points], |_, _| Ok(()))
            .unwrap();
    restored.checkout(0, 1).unwrap();
    assert_eq!(
        restored.live().editor(1).unwrap().modifiers.nodes()[0].id,
        ModifierId(1)
    );
    restored.checkout(1, 2).unwrap();
    assert_eq!(
        restored.live().editor(1).unwrap().modifiers.nodes()[0].id,
        ModifierId(2)
    );
}

#[test]
fn phase2_k1_k2_k3_studio_default_darkroom_offscreen_metal() {
    if std::env::var_os("PENSIEVE_PHASE2_STUDIO_METAL_CHILD").is_none() {
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "phase2_k1_k2_k3_studio_default_darkroom_offscreen_metal",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("PENSIEVE_PHASE2_STUDIO_METAL_CHILD", "1")
            .output()
            .unwrap();
        println!("{}", String::from_utf8_lossy(&result.stdout));
        eprintln!("{}", String::from_utf8_lossy(&result.stderr));
        assert!(result.status.success());
        return;
    }
    app::top_metal_frames(|desktop, root| {
        desktop.drop_model(write_model(root));
        for _ in 0..8 {
            desktop.draw(vec![]);
            assert!(!desktop.has("Task failed"));
            assert!(desktop.native.app.phase2_error().is_none());
        }
        assert!(desktop.native.app.viewer.preview().is_some());
        let node = desktop.native.app.viewer.preview().unwrap();
        desktop
            .native
            .app
            .phase2_prepare_pointer_fixture(node)
            .unwrap();
        desktop.press(Key::Escape, false);
        for _ in 0..4 {
            desktop.draw(vec![]);
        }
        desktop.click(desktop.label("Edit"));
        for _ in 0..4 {
            desktop.draw(vec![]);
        }
        desktop.draw(vec![Event::PointerMoved(Pos2::new(1250., 800.))]);
        for _ in 0..4 {
            desktop.draw(vec![Event::MouseWheel {
                unit: eframe::egui::MouseWheelUnit::Point,
                delta: eframe::egui::vec2(0., -640.),
                phase: eframe::egui::TouchPhase::Move,
                modifiers: Modifiers::NONE,
            }]);
        }
        desktop.draw(vec![]);
        desktop.draw(vec![]);
        for _ in 0..4 {
            desktop.draw(vec![]);
        }
        desktop.click(desktop.label("Noise removal"));
        for _ in 0..4 {
            desktop.draw(vec![]);
        }
        let selected = desktop
            .labels
            .iter()
            .find(|(label, _)| label == "Selected")
            .map(|(_, position)| *position)
            .expect("modifier scope selected control");
        desktop.click(selected);
        let disabled_card = desktop
            .labels
            .iter()
            .find(|(label, _)| label == "#3")
            .map(|(_, position)| *position)
            .expect("new modifier enabled control");
        desktop.click(disabled_card);
        let move_up = desktop
            .labels
            .iter()
            .find(|(label, _)| label == "Move up")
            .map(|(_, position)| *position)
            .expect("modifier move up control");
        desktop.click(move_up);
        desktop.draw(vec![Event::PointerMoved(Pos2::new(1250., 800.))]);
        for _ in 0..4 {
            desktop.draw(vec![Event::MouseWheel {
                unit: eframe::egui::MouseWheelUnit::Point,
                delta: eframe::egui::vec2(0., -640.),
                phase: eframe::egui::TouchPhase::Move,
                modifiers: Modifiers::NONE,
            }]);
        }
        desktop.click(desktop.label("Sort by stage (§6.1)"));
        desktop.draw(vec![Event::PointerMoved(Pos2::new(1250., 300.))]);
        for _ in 0..3 {
            desktop.draw(vec![Event::MouseWheel {
                unit: eframe::egui::MouseWheelUnit::Point,
                delta: eframe::egui::vec2(0., 640.),
                phase: eframe::egui::TouchPhase::Move,
                modifiers: Modifiers::NONE,
            }]);
        }
        desktop.click(desktop.label("Local space"));
        desktop.click(desktop.label("World space"));
        desktop.draw(vec![Event::PointerMoved(Pos2::new(1250., 600.))]);
        for _ in 0..2 {
            desktop.draw(vec![Event::MouseWheel {
                unit: eframe::egui::MouseWheelUnit::Point,
                delta: eframe::egui::vec2(0., -320.),
                phase: eframe::egui::TouchPhase::Move,
                modifiers: Modifiers::NONE,
            }]);
        }
        desktop.click(desktop.label("Crop wireframe"));
        desktop.click(desktop.label("Crop wireframe"));
        for _ in 0..4 {
            desktop.draw(vec![]);
        }
        let remove_new = desktop
            .labels
            .iter()
            .rev()
            .find(|(label, _)| label == "Remove")
            .map(|(_, position)| *position)
            .expect("new modifier remove control");
        desktop.click(remove_new);
        for _ in 0..4 {
            desktop.draw(vec![]);
        }
        assert!(!desktop.has("Task failed"));
        assert!(desktop.native.app.phase2_error().is_none());
        let (gizmo_point, _crop_point) = desktop
            .native
            .app
            .phase2_pointer_handles(node)
            .expect("default Studio gizmo and crop handles");
        let history = desktop.native.app.phase2_editor_history_cursor().unwrap();
        let navigation_before = desktop.native.app.phase2_navigation().unwrap();
        desktop.native.app.mark_scene_saved();
        assert!(!desktop.native.app.exit_dirty());
        let transform_before = desktop
            .native
            .app
            .phase2_modifier_value(node, ModifierId(1))
            .unwrap();
        for _ in 0..4 {
            desktop.draw(vec![]);
        }
        let sampled_transform_before = desktop
            .native
            .app
            .phase2_sampled_evaluated_snapshot(node)
            .expect("displayed evaluated baseline");
        assert!(desktop.native.app.phase2_pointer_hit(gizmo_point));
        let gizmo_end = Pos2::new(gizmo_point.x + 40., gizmo_point.y);
        desktop.draw(vec![
            Event::PointerMoved(gizmo_point),
            Event::PointerButton {
                pos: gizmo_point,
                pressed: true,
                button: PointerButton::Primary,
                modifiers: Modifiers::NONE,
            },
        ]);
        assert!(desktop.native.app.phase2_viewport_drag_active());
        assert_eq!(
            desktop.native.app.phase2_editor_history_cursor(),
            Some(history)
        );
        desktop.draw(vec![Event::PointerMoved(gizmo_end)]);
        for _ in 0..4 {
            desktop.draw(vec![]);
        }
        assert_eq!(
            desktop.native.app.phase2_editor_history_cursor(),
            Some(history)
        );
        assert_ne!(
            desktop
                .native
                .app
                .phase2_preview_modifier_value(node, ModifierId(1)),
            Some(transform_before.clone())
        );
        assert!(
            desktop.native.app.phase2_sampled_has_evaluated(),
            "sampled evaluation counts {:?}",
            desktop.native.app.phase2_sampled_evaluation_counts()
        );
        let sampled_transform_after = desktop
            .native
            .app
            .phase2_sampled_evaluated_snapshot(node)
            .expect("displayed evaluated preview");
        assert_ne!(sampled_transform_after.0, sampled_transform_before.0);
        assert_ne!(sampled_transform_after.1, sampled_transform_before.1);
        assert_eq!(
            desktop.native.app.phase2_navigation(),
            Some(navigation_before)
        );
        assert!(!desktop.native.app.exit_dirty());
        desktop.draw(vec![Event::PointerButton {
            pos: gizmo_end,
            pressed: false,
            button: PointerButton::Primary,
            modifiers: Modifiers::NONE,
        }]);
        let committed_history = desktop.native.app.phase2_editor_history_cursor().unwrap();
        assert_eq!(committed_history, history + 1);
        assert!(desktop.native.app.phase2_editor_undo().unwrap());
        assert_eq!(
            desktop
                .native
                .app
                .phase2_modifier_value(node, ModifierId(1)),
            Some(transform_before.clone())
        );
        assert!(desktop.native.app.phase2_editor_redo().unwrap());
        let transform_after = desktop
            .native
            .app
            .phase2_modifier_value(node, ModifierId(1))
            .unwrap();
        assert_ne!(transform_after, transform_before);
        desktop.native.app.mark_scene_saved();
        assert!(!desktop.native.app.exit_dirty());
        assert!(!desktop.has("Task failed"));
        assert!(desktop.native.app.phase2_error().is_none());

        let (gizmo_point, _) = desktop
            .native
            .app
            .phase2_pointer_handles(node)
            .expect("gizmo after redo");
        let cancel_end = Pos2::new(gizmo_point.x + 40., gizmo_point.y);
        let history_before_cancel = desktop.native.app.phase2_editor_history_cursor().unwrap();
        desktop.draw(vec![
            Event::PointerMoved(gizmo_point),
            Event::PointerButton {
                pos: gizmo_point,
                pressed: true,
                button: PointerButton::Primary,
                modifiers: Modifiers::NONE,
            },
        ]);
        desktop.draw(vec![Event::PointerMoved(cancel_end)]);
        desktop.draw(vec![Event::Key {
            key: Key::Escape,
            physical_key: Some(Key::Escape),
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        }]);
        assert_eq!(
            desktop.native.app.phase2_editor_history_cursor(),
            Some(history_before_cancel)
        );
        assert_eq!(
            desktop
                .native
                .app
                .phase2_modifier_value(node, ModifierId(1)),
            Some(transform_after)
        );
        assert!(!desktop.has("Task failed"));
        assert!(desktop.native.app.phase2_error().is_none());

        let crop_before = desktop
            .native
            .app
            .phase2_modifier_value(node, ModifierId(2))
            .unwrap();
        let (_, crop_point) = desktop
            .native
            .app
            .phase2_pointer_handles(node)
            .expect("crop after gizmo");
        let crop_end = Pos2::new(crop_point.x + 40., crop_point.y);
        let crop_history = desktop.native.app.phase2_editor_history_cursor().unwrap();
        desktop.draw(vec![
            Event::PointerMoved(crop_point),
            Event::PointerButton {
                pos: crop_point,
                pressed: true,
                button: PointerButton::Primary,
                modifiers: Modifiers::NONE,
            },
        ]);
        desktop.draw(vec![Event::PointerMoved(crop_end)]);
        for _ in 0..4 {
            desktop.draw(vec![]);
        }
        let crop_preview_once = desktop
            .native
            .app
            .phase2_preview_modifier_value(node, ModifierId(2));
        desktop.draw(vec![Event::PointerMoved(crop_end)]);
        for _ in 0..4 {
            desktop.draw(vec![]);
        }
        assert_eq!(
            desktop
                .native
                .app
                .phase2_preview_modifier_value(node, ModifierId(2)),
            crop_preview_once
        );
        assert!(desktop.native.app.phase2_sampled_has_evaluated());
        assert_eq!(
            desktop.native.app.phase2_navigation(),
            Some(navigation_before)
        );
        assert_eq!(
            desktop.native.app.phase2_editor_history_cursor(),
            Some(crop_history)
        );
        assert_ne!(
            desktop
                .native
                .app
                .phase2_preview_modifier_value(node, ModifierId(2)),
            Some(crop_before.clone())
        );
        assert!(!desktop.native.app.exit_dirty());
        desktop.draw(vec![Event::PointerButton {
            pos: crop_end,
            pressed: false,
            button: PointerButton::Primary,
            modifiers: Modifiers::NONE,
        }]);
        assert_eq!(
            desktop.native.app.phase2_editor_history_cursor(),
            Some(crop_history + 1)
        );
        assert!(!desktop.has("Task failed"));
        assert!(desktop.native.app.phase2_error().is_none());

        let crop_after = desktop
            .native
            .app
            .phase2_modifier_value(node, ModifierId(2))
            .unwrap();
        for _ in 0..4 {
            desktop.draw(vec![]);
        }
        let crop_request_before_wireframe = desktop.native.app.sampled_request.clone().unwrap();
        let crop_history_before_wireframe =
            desktop.native.app.phase2_editor_history_cursor().unwrap();
        desktop.native.app.mark_scene_saved();
        desktop.native.app.phase2_set_crop_wireframe(false);
        desktop.draw(vec![]);
        for _ in 0..4 {
            desktop.draw(vec![]);
        }
        let crop_request_after_wireframe = desktop.native.app.sampled_request.clone().unwrap();
        let before_evaluated = crop_request_before_wireframe
            .evaluated()
            .expect("crop evaluated before wireframe")
            .clone();
        let after_evaluated = crop_request_after_wireframe
            .evaluated()
            .expect("crop evaluated after wireframe")
            .clone();
        assert_eq!(
            before_evaluated.parameters().transforms(),
            after_evaluated.parameters().transforms()
        );
        assert_eq!(
            before_evaluated.parameters().sh(),
            after_evaluated.parameters().sh()
        );
        assert_eq!(
            before_evaluated.parameters().opacity_logits(),
            after_evaluated.parameters().opacity_logits()
        );
        for row in 0..before_evaluated.parameters().len() {
            assert_eq!(
                before_evaluated.is_visible(row),
                after_evaluated.is_visible(row)
            );
        }
        assert_ne!(
            crop_request_before_wireframe.crop_overlay(),
            crop_request_after_wireframe.crop_overlay()
        );
        assert_eq!(
            desktop.native.app.phase2_editor_history_cursor(),
            Some(crop_history_before_wireframe)
        );
        assert!(!desktop.native.app.exit_dirty());
        desktop.native.app.phase2_set_crop_wireframe(true);
        let (_, crop_point) = desktop
            .native
            .app
            .phase2_pointer_handles(node)
            .expect("crop Esc handle");
        let crop_cancel_end = Pos2::new(crop_point.x + 40., crop_point.y);
        let crop_cancel_history = desktop.native.app.phase2_editor_history_cursor().unwrap();
        desktop.draw(vec![
            Event::PointerMoved(crop_point),
            Event::PointerButton {
                pos: crop_point,
                pressed: true,
                button: PointerButton::Primary,
                modifiers: Modifiers::NONE,
            },
        ]);
        desktop.draw(vec![Event::PointerMoved(crop_cancel_end)]);
        desktop.draw(vec![Event::Key {
            key: Key::Escape,
            physical_key: Some(Key::Escape),
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        }]);
        assert_eq!(
            desktop.native.app.phase2_editor_history_cursor(),
            Some(crop_cancel_history)
        );
        assert_eq!(
            desktop
                .native
                .app
                .phase2_modifier_value(node, ModifierId(2)),
            Some(crop_after)
        );
        assert!(!desktop.has("Task failed"));
        assert!(desktop.native.app.phase2_error().is_none());

        let readonly_before = desktop
            .native
            .app
            .phase2_modifier_value(node, ModifierId(2))
            .unwrap();
        desktop.native.app.input.as_mut().unwrap().context.read_only = true;
        let (_, crop_point) = desktop
            .native
            .app
            .phase2_pointer_handles(node)
            .expect("crop read-only handle");
        desktop.draw(vec![
            Event::PointerMoved(crop_point),
            Event::PointerButton {
                pos: crop_point,
                pressed: true,
                button: PointerButton::Primary,
                modifiers: Modifiers::NONE,
            },
            Event::PointerMoved(Pos2::new(crop_point.x + 40., crop_point.y)),
            Event::PointerButton {
                pos: Pos2::new(crop_point.x + 40., crop_point.y),
                pressed: false,
                button: PointerButton::Primary,
                modifiers: Modifiers::NONE,
            },
        ]);
        assert_eq!(
            desktop.native.app.phase2_editor_history_cursor(),
            Some(crop_history + 1)
        );
        assert_ne!(
            desktop
                .native
                .app
                .phase2_modifier_value(node, ModifierId(2)),
            Some(crop_before)
        );
        assert_eq!(
            desktop
                .native
                .app
                .phase2_modifier_value(node, ModifierId(2)),
            Some(readonly_before)
        );
        assert!(!desktop.has("Task failed"));
        assert!(desktop.native.app.phase2_error().is_none());
        desktop.native.app.mark_scene_saved();
        assert!(!desktop.native.app.exit_dirty());
        desktop.language(Language::Zh);
        desktop.draw(vec![]);
        assert!(desktop.has(i18n::text("scene.transform", Language::Zh).unwrap()));
        assert!(i18n::text("edit.modifier_limit", Language::Zh).is_some());
        desktop.language(Language::En);
        desktop.draw(vec![Event::Key {
            key: Key::Escape,
            physical_key: Some(Key::Escape),
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        }]);
        sleep(Duration::from_millis(5));
        desktop.draw(vec![]);
        assert!(!desktop.native.app.exit_dirty());
        assert!(!desktop.has("Task failed"));
        assert!(desktop.native.app.phase2_error().is_none());
    });
    let host = Gpu::global_cpu_ledger().unwrap().snapshot();
    let gpu = Gpu::global_ledger().unwrap().snapshot();
    assert_eq!(
        (host.active, host.reserved, gpu.active, gpu.reserved),
        (0, 0, 0, 0),
        "Host/GPU four-ledger did not drain"
    );
}
