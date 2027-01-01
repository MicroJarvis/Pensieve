//! Release editor-to-viewport bridge regression coverage for G1, G2 and G3.
//!
//! These tests exercise the same Document publication consumed by Studio's
//! evaluated viewport. The assertions intentionally stay at the stable
//! NodeId, PointVersion, visibility and source-identity boundaries so they
//! remain valid for both native Metal and headless Release runs.

use pensieve_editor::document::{Calibration, Document, Instance, Kind, Node, Scene};
use pensieve_editor::workspace::Script;
use pensieve_editor::{ModifierAdjustment, ModifierNode};
use pensieve_engine::PackedGaussians;
use pensieve_scene::modifiers::{Modifier, ModifierId, ModifierScope};
use pensieve_scene::{AssetId, AssetPoints, SceneNodeId, StablePointId};
use std::collections::BTreeSet;
use std::sync::Arc;

fn model() -> PackedGaussians {
    PackedGaussians::from_parts(
        2,
        1,
        vec![
            0., 0., 2., 1., 0., 0., 0., -1., -1., -1., 1., 0., 2., 1., 0., 0., 0., -1., -1., -1.,
        ],
        vec![0.; 6],
        vec![0.; 2],
    )
    .unwrap()
}

fn document() -> (Document, Arc<AssetPoints>) {
    let points = Arc::new(AssetPoints::fresh(AssetId(77), model()).unwrap());
    let version = points.version();
    let scene = Scene {
        id: 77,
        nodes: vec![
            Node::new(1, None, "Models", Kind::Group),
            Node::new(2, Some(1), "Instances", Kind::Group),
            Node::new(3, Some(2), "first", Kind::Instance(Instance::new(version))),
            Node::new(4, Some(2), "second", Kind::Instance(Instance::new(version))),
            Node::new(
                5,
                Some(1),
                "camera",
                Kind::Camera(Some(Calibration {
                    size: [32, 32],
                    model: "PINHOLE".into(),
                    parameters: vec![32., 32., 16., 16.],
                    rotation_wxyz: [1., 0., 0., 0.],
                    translation: [0., 0., 0.],
                    clip: [0.1, 100.],
                })),
            ),
        ],
        selected: Some(3),
        preview: Some(3),
        camera: Some(5),
        ..Default::default()
    };
    (Document::new(scene, [points.clone()]).unwrap(), points)
}

fn hide_adjustment(
    document: &Document,
    id: u64,
    modifier: u64,
    points: BTreeSet<StablePointId>,
) -> ModifierAdjustment {
    let mut node = ModifierNode::new(ModifierId(modifier), Modifier::Hide);
    node.scope = ModifierScope::ids(points);
    ModifierAdjustment::Add {
        target: document.target(id).unwrap(),
        node,
        merge_key: None,
    }
}

#[test]
fn editor_viewport_bridge_g1_roundtrip_keeps_state_and_script_location() {
    let mut document = document().0;
    let before = document.live().scene().clone();
    let script = br#"{
  "run": 1,
  "step": 0,
  "instance": 3,
  "view": {"size":[32,32],"pinhole":[1,1,1,1],"rotation_wxyz":[1,0,0,0],"translation":[0,0,0],"clip":[0.1,10]},
  "commands": [
    {"Unknown": true}
  ]
}"#;
    let error = Script::parse(script).unwrap_err();
    assert_eq!(error.line(), 7);
    assert!(error.to_string().starts_with("script line 7 column "));

    let mut moved = before.clone();
    moved.selected = Some(4);
    moved.preview = Some(4);
    moved.camera = Some(5);
    moved.nodes[2].local.translation = [3., 0., 0.];
    document.sync_scene(moved.clone(), []).unwrap();
    assert_eq!(document.live().scene().selected, moved.selected);
    assert_eq!(document.live().scene().preview, moved.preview);
    assert_eq!(document.live().scene().camera, moved.camera);
    assert_eq!(
        document.live().node(3).unwrap().local.translation,
        [3., 0., 0.]
    );
    assert_eq!(document.live().editor(3).unwrap().selected, BTreeSet::new());
    assert!(!document.can_undo());
}

#[test]
fn editor_viewport_bridge_g2_instances_have_independent_history_and_selection() {
    let (mut document, points) = document();
    let first = StablePointId(1);
    let second = StablePointId(2);
    document.select(3, [first].into_iter().collect()).unwrap();
    document.select(4, [second].into_iter().collect()).unwrap();
    let before_source = document.source_parameter_bytes(3).unwrap();
    let source_identity = document.source_parameter_identity(3).unwrap();

    let hide_first = hide_adjustment(&document, 3, 1, [first].into_iter().collect());
    document.modify(hide_first).unwrap();
    let evaluated = document.evaluate_instances([3, 4]).unwrap();
    assert!(!evaluated[&SceneNodeId(3)].is_visible(0));
    assert!(evaluated[&SceneNodeId(4)].is_visible(0));
    assert_eq!(
        evaluated[&SceneNodeId(3)].source_identity(),
        evaluated[&SceneNodeId(4)].source_identity()
    );
    assert_eq!(document.source_parameter_bytes(3).unwrap(), before_source);
    assert_eq!(
        document.source_parameter_identity(3).unwrap(),
        source_identity
    );
    assert_eq!(
        document.live().editor(3).unwrap().selected,
        [first].into_iter().collect()
    );
    assert_eq!(
        document.live().editor(4).unwrap().selected,
        [second].into_iter().collect()
    );
    assert!(document.can_undo());

    assert!(document.undo().unwrap());
    let undone = document.evaluate_instances([3, 4]).unwrap();
    assert!(undone[&SceneNodeId(3)].is_visible(0));
    assert!(undone[&SceneNodeId(4)].is_visible(0));
    assert_eq!(
        document.live().editor(3).unwrap().selected,
        [first].into_iter().collect()
    );
    assert_eq!(
        document.live().editor(4).unwrap().selected,
        [second].into_iter().collect()
    );
    assert!(document.redo().unwrap());
    assert!(!document.evaluate(3).unwrap().is_visible(0));
    assert_eq!(
        document.points(points.version()).unwrap().version(),
        points.version()
    );
}

#[test]
fn editor_viewport_bridge_g3_modify_persists_and_rejects_old_point_version() {
    let (mut document, points) = document();
    let first = StablePointId(1);
    let source_before = document.source_parameter_bytes(3).unwrap();
    let identity_before = document.source_parameter_identity(3).unwrap();
    let target = document.target(3).unwrap();

    document
        .modify(ModifierAdjustment::Add {
            target,
            node: ModifierNode {
                id: ModifierId(1),
                enabled: true,
                scope: ModifierScope::ids([first]),
                modifier: Modifier::Translate {
                    offset: [2., 0., 0.],
                },
            },
            merge_key: None,
        })
        .unwrap();
    let frame_a = document.evaluate(3).unwrap();
    let frame_b = document.evaluate(3).unwrap();
    assert_eq!(frame_a.parameter_bytes(), frame_b.parameter_bytes());
    assert_eq!(frame_a.stack_version(), frame_b.stack_version());
    assert_ne!(
        frame_a.parameter_bytes(),
        points
            .parameters()
            .transforms()
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect::<Vec<_>>()
    );

    let hide_first_again = hide_adjustment(&document, 3, 2, [first].into_iter().collect());
    document.modify(hide_first_again).unwrap();
    let hidden = document.evaluate(3).unwrap();
    assert!(!hidden.is_visible(0));
    assert!(hidden.is_visible(1));
    assert!(hidden.visibility().unwrap().iter().any(|visible| !visible));
    assert_eq!(document.source_parameter_bytes(3).unwrap(), source_before);
    assert_eq!(
        document.source_parameter_identity(3).unwrap(),
        identity_before
    );

    let stale = pensieve_scene::PointVersion {
        data: points.version().data.saturating_add(1),
        ..points.version()
    };
    assert!(document.evaluate_at(3, stale).is_err());
    assert_eq!(
        document.live().editor(4).unwrap().modifiers.nodes().len(),
        0
    );
}

#[cfg(target_os = "macos")]
#[path = "../src/app.rs"]
#[allow(dead_code)]
mod app;

#[cfg(target_os = "macos")]
#[test]
fn editor_viewport_bridge_studio_metal_edit_history() {
    use app::top_metal_frames;
    use eframe::egui::{Event, Key, Modifiers};

    fn redo_events() -> Vec<Event> {
        [true, false]
            .map(|pressed| Event::Key {
                key: Key::Z,
                physical_key: Some(Key::Z),
                pressed,
                repeat: false,
                modifiers: Modifiers::COMMAND | Modifiers::SHIFT,
            })
            .to_vec()
    }

    top_metal_frames(|desktop, root| {
        desktop.scene_fixture(root);
        let version = desktop.native.app.viewer.selected_asset().unwrap().version;
        let sibling = desktop
            .native
            .app
            .scene_bridge
            .instantiate(&mut desktop.native.app.viewer, version)
            .unwrap();
        desktop.native.app.viewer.select(sibling).unwrap();
        desktop.draw(vec![]);
        desktop.click(desktop.label("#4  shell.ply"));
        desktop
            .native
            .app
            .input
            .as_mut()
            .unwrap()
            .set_projection(pensieve_viewport::ProjectionMode::Orthographic);
        desktop.draw(vec![]);
        for _ in 0..4 {
            desktop.draw(vec![]);
        }

        desktop.native.app.mark_scene_saved();
        assert!(!desktop.native.app.exit_dirty());
        let clean_dirty = desktop.native.app.exit_dirty();
        desktop.press(Key::Q, false);
        for _ in 0..30 {
            desktop.draw(vec![]);
        }
        desktop.draw(vec![
            Event::PointerMoved(eframe::egui::pos2(1200., 400.)),
            Event::MouseWheel {
                unit: eframe::egui::MouseWheelUnit::Point,
                delta: eframe::egui::vec2(0., -1200.),
                modifiers: Modifiers::NONE,
                phase: eframe::egui::TouchPhase::Move,
            },
        ]);
        desktop.draw(vec![]);
        desktop.click(desktop.label("Sphere"));
        for _ in 0..4 {
            desktop.draw(vec![]);
        }
        if !desktop.has("Apply sphere") {
            desktop.draw(vec![
                Event::PointerMoved(eframe::egui::pos2(1200., 400.)),
                Event::MouseWheel {
                    unit: eframe::egui::MouseWheelUnit::Point,
                    delta: eframe::egui::vec2(0., -1200.),
                    modifiers: Modifiers::NONE,
                    phase: eframe::egui::TouchPhase::Move,
                },
            ]);
            desktop.draw(vec![]);
        }
        desktop.click(desktop.label("Apply sphere"));
        for _ in 0..8 {
            desktop.draw(vec![]);
        }
        let preview = desktop.native.app.viewer.preview().unwrap();
        assert_eq!(desktop.native.app.editor_selection_count(preview), 1);
        assert!(!desktop.native.app.exit_dirty());
        desktop.press(Key::E, false);
        for _ in 0..4 {
            desktop.draw(vec![]);
        }
        assert!(desktop.has("Hide selected points"));

        desktop.click(desktop.label("Hide selected points"));
        for _ in 0..30 {
            desktop.draw(vec![]);
        }
        assert!(desktop.native.app.exit_dirty());
        let hidden = desktop.native.app.sampled_request.as_ref().unwrap();
        assert!(hidden.evaluated().is_some_and(|scene| !scene.is_visible(0)));
        assert!(
            desktop
                .native
                .app
                .viewer
                .project()
                .unwrap()
                .nodes()
                .contains_key(&sibling)
        );

        desktop.press(Key::Q, false);
        desktop.draw(vec![]);
        desktop.press(Key::Z, true);
        desktop.draw(vec![]);
        for _ in 0..4 {
            desktop.draw(vec![]);
        }
        assert_eq!(desktop.native.app.exit_dirty(), clean_dirty);
        assert!(
            desktop
                .native
                .app
                .viewer
                .project()
                .unwrap()
                .nodes()
                .contains_key(&sibling)
        );
        assert!(
            desktop
                .native
                .app
                .sampled_request
                .as_ref()
                .and_then(|request| request.evaluated())
                .is_some_and(|scene| scene.is_visible(0))
        );

        desktop.draw(redo_events());
        for _ in 0..6 {
            desktop.draw(vec![]);
        }
        assert!(desktop.native.app.exit_dirty());
        assert!(
            desktop
                .native
                .app
                .viewer
                .project()
                .unwrap()
                .nodes()
                .contains_key(&sibling)
        );
        assert!(
            desktop
                .native
                .app
                .sampled_request
                .as_ref()
                .and_then(|request| request.evaluated())
                .is_some_and(|scene| !scene.is_visible(0))
        );

        desktop.native.app.open_editor();
        assert!(desktop.native.app.editor_open());
        desktop.press(Key::Escape, false);
        desktop.draw(vec![]);
        assert!(!desktop.native.app.editor_open());
        assert_eq!(desktop.native.app.viewer.preview(), Some(sibling));
    });
}
