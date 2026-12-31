use pensieve_scene::camera::{Camera, ClipPlanes, Intrinsics, Pose};
use pensieve_viewport::{OrthographicProjection, ProjectionMode, picking::PickQuery};

fn camera() -> Camera {
    Camera {
        pose: Pose::from_colmap([1., 0., 0., 0.], [0., 0., -4.].into()).unwrap(),
        intrinsics: Intrinsics::from_colmap(
            [1600, 900].into(),
            "PINHOLE",
            &[900., 900., 800., 450.],
        )
        .unwrap(),
        clip: ClipPlanes::new(0.1, 100.).unwrap(),
    }
}

#[test]
fn orthographic_pick_query_preserves_projection_mode() {
    let camera = camera();
    let projection = OrthographicProjection::from_camera_with_fov(camera, 4., 45_f64.to_radians());
    let query = PickQuery::new_with_projection(
        camera,
        [799, 449],
        [2, 2],
        4,
        ProjectionMode::Orthographic,
        Some(projection),
    )
    .unwrap();
    assert_eq!(query.projection(), ProjectionMode::Orthographic);
    assert_eq!(query.orthographic(), Some(projection));
}

#[test]
fn orthographic_half_height_falls_back_for_invalid_fov() {
    let camera = camera();
    let projection = OrthographicProjection::from_camera_with_fov(camera, 4., f64::NAN);
    let expected =
        OrthographicProjection::half_height_for(4., OrthographicProjection::DEFAULT_FOV_Y);
    assert_eq!(projection.half_height(), expected);
}

#[cfg(target_os = "macos")]
mod metal {

    use super::Intrinsics;
    use pensieve_editor::selection::{Operation, PickingMode};
    use pensieve_engine::PackedGaussians;
    use pensieve_scene::{InstanceState, LocalTransform, NodeKind, Project, SceneId, SceneNode};
    use pensieve_ui::selection::{ClickAction, ClickRecord};
    use pensieve_viewport::{ModelRequest, Navigation, OrthographicProjection, ProjectionMode};
    use support::{A, ASSET, B, Harness, click};

    #[allow(dead_code)]
    mod support {
        use eframe::{egui, wgpu};
        include!("../../../crates/pensieve-ui/tests/support/selection.rs");
    }
    mod readback {
        use eframe::wgpu;
        include!("../../../crates/pensieve-ui/tests/support/readback.rs");
    }

    const SIZE: [u32; 2] = [384, 216];
    const FOCAL: f64 = 270.;
    const DEPTH: f64 = 4.;
    const SAMPLES: [[u32; 2]; 8] = [
        [192, 108],
        [0, 0],
        [383, 215],
        [0, 215],
        [383, 0],
        [191, 107],
        [256, 138],
        [127, 77],
    ];

    fn replay(h: &mut Harness, record: &ClickRecord, action: ClickAction, ids: &[u64]) {
        let record = ClickRecord {
            action,
            ..record.clone()
        };
        h.tool.replay(&h.gpu, &h.brush, &record).unwrap();
        h.assert_ids(h.node, ids);
        assert_eq!(h.tool.last_record(), Some(&record));
    }

    // Read the actual texture sampled by the UI before selection overlays.
    // Each replay also reads the published GPU bitmap and checks its stable IDs.
    fn frame(h: &mut Harness, request: ModelRequest, expected: &[([u32; 2], u64)], miss: [u32; 2]) {
        let projection = request.projection();
        h.request = Some(request);
        let ready = h.ready().1;
        let image = readback::rgba(&h.gpu, &ready);
        let [x, y] = expected[0].0;
        let pos = h.pos(x as f32 + 0.5, y as f32 + 0.5);
        let (_, frame) = h.draw(click(pos)).unwrap();
        let record = h.tool.last_record().unwrap().clone();
        assert_eq!(record.frame.rendered_camera(), Some(frame.unwrap().id()));
        assert_eq!(record.viewport.size, SIZE);
        assert!(matches!(record.action, ClickAction::Pick {pixel,..} if pixel==[x,y]));
        h.assert_ids(h.node, &[expected[0].1]);
        let operation = Operation::Replace;
        // VisibleOnly is front-to-back. For overlapping neighboring splats
        // the pixel oracle is the largest contributor, including at equal depth.
        let mode = PickingMode::Dominant;
        for &([x, y], id) in expected.iter().chain(&[(miss, 0)]) {
            let pixel = [x, y];
            let rgba = image[(y * SIZE[0] + x) as usize];
            let ids = if id == 0 {
                &[][..]
            } else {
                std::slice::from_ref(&id)
            };
            println!(
                "D4 {projection:?} node={} pixel={pixel:?} rgba={rgba:?} id={id}",
                h.node.0
            );
            assert_eq!(rgba[..3].iter().any(|&c| c > 0), id != 0);
            if id != 0 {
                assert_eq!(
                    rgba[..3]
                        .iter()
                        .position(|c| Some(c) == rgba[..3].iter().max()),
                    Some((id as usize - 1) % 3)
                );
            }
            let logical = h.pos(x as f32 + 0.5, y as f32 + 0.5).into();
            replay(
                h,
                &record,
                ClickAction::Pick {
                    logical,
                    pixel,
                    mode,
                    operation,
                },
                ids,
            );
            if id == 6 {
                replay(
                    h,
                    &record,
                    ClickAction::Pick {
                        logical,
                        pixel,
                        mode: PickingMode::VisibleOnly,
                        operation,
                    },
                    &[1],
                );
            }
            if id == 2 {
                // A visible neighbor belongs to this footprint, but not its center.
                assert!(image[1][3] > 0 && image[1][3] < rgba[3]);
                replay(
                    h,
                    &record,
                    ClickAction::Pick {
                        logical: h.pos(1.5, 0.5).into(),
                        pixel: [1, 0],
                        mode,
                        operation,
                    },
                    ids,
                );
            }
            let first = h.pos(x as f32, y as f32).into();
            let second = h.pos(x as f32 + 1., y as f32 + 1.).into();
            let rect = record.viewport.rectangle(first, second).unwrap();
            assert_eq!((rect.origin, rect.extent), (pixel, [1, 1]));
            replay(
                h,
                &record,
                ClickAction::Rectangle {
                    first,
                    second,
                    rect,
                    mode,
                    operation,
                },
                ids,
            );
            let path = vec![logical, h.pos(x as f32 + 0.6, y as f32 + 0.5).into()];
            let radius = 0.35;
            let stroke = record.viewport.brush(&path, radius).unwrap();
            replay(
                h,
                &record,
                ClickAction::Brush {
                    path,
                    radius,
                    stroke,
                    mode,
                    operation,
                },
                ids,
            );
        }
        replay(h, &record, ClickAction::Clear, &[]);
    }

    #[test]
    fn rotated_wide_display_click_rectangle_brush_replay() {
        // The process-wide GPU binding also belongs to Native<Studio>. Give
        // the independent point-table fixture its own registration, like shell.
        if std::env::var_os("PENSIEVE_D4_REPLAY_CHILD").is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "metal::rotated_wide_display_click_rectangle_brush_replay",
                    "--nocapture",
                ])
                .env("PENSIEVE_D4_REPLAY_CHILD", "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let mut nav = Navigation::default();
        nav.set_angles(-45_f64.to_radians(), 30_f64.to_radians());
        let mut camera = nav.camera(SIZE, None).unwrap();
        camera.intrinsics =
            Intrinsics::from_colmap(SIZE.into(), "PINHOLE", &[FOCAL, FOCAL, 192., 108.]).unwrap();
        let world = camera.pose.camera_to_world();
        let mut transforms = vec![];
        let mut expected = vec![];
        // Pairs are symmetric in world space, so the authored camera is exactly
        // four units from the bounds center. The last pair is off the focal plane.
        for (i, [x, y]) in SAMPLES.into_iter().enumerate() {
            let z = match i {
                6 => DEPTH / 1.4,
                7 => 2. * DEPTH - DEPTH / 1.4,
                _ => DEPTH,
            };
            let p = world.transform_point3(
                [
                    (f64::from(x) + 0.5 - 192.) * DEPTH / FOCAL,
                    (f64::from(y) + 0.5 - 108.) * DEPTH / FOCAL,
                    z,
                ]
                .into(),
            );
            transforms.extend(p.as_vec3().to_array());
            transforms.extend([1., 0., 0., 0., -6., -6., -6.]);
            expected.push(([x, y], i as u64 + 1));
        }
        let n = expected.len();
        // Encode the row in the dominant RGB channel to detect swapped hits.
        let colors = (0..n)
            .flat_map(|i| {
                let mut rgb = [-1.5; 3];
                rgb[i % 3] = 1.5;
                rgb
            })
            .collect();
        let model = PackedGaussians::from_parts(n, 1, transforms, colors, vec![5.; n]).unwrap();
        let mut h = Harness::new(&model);
        h.size = SIZE;
        let single = ModelRequest::from_camera(ASSET, camera);
        let ortho = single.clone().with_projection(ProjectionMode::Orthographic);
        let lens = OrthographicProjection::from_camera(camera, DEPTH);
        assert!((lens.half_height() - 1.6).abs() < 1e-12);
        assert_eq!(
            lens.ray([0.5, 0.5].into()).unwrap().direction,
            lens.ray([383.5, 215.5].into()).unwrap().direction
        );
        frame(&mut h, ortho, &expected, [260, 138]);
        // The same focus-plane pixels survive the switch. Off-plane ID 7
        // moves by perspective division, leaving the orthographic cell empty.
        frame(
            &mut h,
            single,
            &[([192, 108], 1), ([282, 150], 7)],
            [256, 138],
        );
        let mut project = Project::new(SceneId(227));
        project.add_asset(ASSET, "points").unwrap();
        for (node, offset) in [(A, 24.), (B, -24.)] {
            project
                .add_node(
                    node,
                    SceneNode {
                        name: format!("instance {}", node.0),
                        parent: None,
                        kind: NodeKind::Instance(ASSET),
                    },
                )
                .unwrap();
            let delta = world.transform_vector3([offset * DEPTH / FOCAL, 0., 0.].into());
            project
                .set_instance(
                    node,
                    InstanceState {
                        local: LocalTransform::from_trs(
                            delta.as_vec3().to_array(),
                            [0., 0., 0., 1.],
                            [1.; 3],
                        )
                        .unwrap(),
                        ..Default::default()
                    },
                )
                .unwrap();
        }
        for (node, x) in [(A, 216), (B, 168)] {
            h.node = node;
            let request = ModelRequest::from_instances(&project, Some(node), [A, B], SIZE)
                .unwrap()
                .with_camera(camera)
                .with_projection(ProjectionMode::Orthographic);
            frame(
                &mut h,
                request,
                &[([x, 108], 1), ([x + 64, 138], 7)],
                [192, 108],
            );
        }
        h.finish();
        println!("PASS D4 Metal ClickRecord replay 16:9 yaw=-45 pitch=30 four-ledger zero");
    }
}

#[cfg(target_os = "macos")]
#[path = "../src/app.rs"]
#[allow(dead_code)]
mod app;

#[test]
fn keypad_five_is_physical_and_respects_input_owners() {
    use eframe::egui::{Event, Id, ImeEvent, Key, Modifiers, RawInput, Rect};
    use pensieve_studio::input::{Action, Dispatcher, Layer, LayerKind, Text};
    use pensieve_ui::commands::Command;
    let key = |physical_key| Event::Key {
        key: Key::Num5,
        physical_key,
        pressed: true,
        repeat: false,
        modifiers: Modifiers::NONE,
    };
    for case in ["pad", "main", "unknown", "text", "modal", "ime", "empty"] {
        let mut d = Dispatcher::default();
        d.context.model = case != "empty";
        let mut input = RawInput::default();
        match case {
            "text" => d.text = Some(Text::Numeric),
            "modal" => d.open(Layer {
                id: Id::new("modal"),
                kind: LayerKind::Modal,
                rect: Rect::EVERYTHING,
                child: None,
            }),
            "ime" => input.events.push(Event::Ime(ImeEvent::Preedit {
                text: "五".into(),
                active_range_chars: None,
            })),
            _ => {}
        }
        let pad = !matches!(case, "main" | "unknown");
        input
            .events
            .push(key((case != "unknown").then_some(Key::Num5)));
        d.collect(1, &mut input, |i| (i as u64 + 1, pad));
        assert_eq!(
            d.projection() == ProjectionMode::Orthographic,
            case == "pad",
            "{case}"
        );
        let toggled = d.deliveries.iter().any(|delivery| {
            matches!(&delivery.action, Some(Action::Command(intent)) if intent.command == Command::Projection)
        });
        assert_eq!(toggled, case == "pad");
    }
}

#[cfg(target_os = "macos")]
#[test]
fn native_metal_projection_capsules_and_disabled_hover() {
    use ProjectionMode::{Orthographic, Perspective};
    use eframe::egui::{Event, Key, vec2};
    use pensieve_studio::input::Action;
    use pensieve_ui::{
        commands::{Command, Mode},
        i18n::{self, Language},
    };
    fn check(d: &mut app::Desktop, expected: ProjectionMode) {
        assert_eq!(d.native.app.input.as_ref().unwrap().projection(), expected);
        // Give the double-buffered renderer time to publish the new frame.
        for _ in 0..4 {
            d.draw(vec![]);
        }
        let studio = &d.native.app;
        assert_eq!(studio.input.as_ref().unwrap().projection(), expected);
        assert_eq!(
            studio.sampled_request.as_ref().unwrap().projection(),
            expected
        );
    }
    app::scene_multiselect_metal_frames(|d, model, _, blank| {
        d.click(d.label(model));
        d.open_menu(blank);
        d.choose("Expand all");
        for _ in 0..3 {
            d.draw(vec![]);
        }
        let project = d.native.app.viewer.project().cloned();
        let camera = d.native.app.input.as_ref().unwrap().camera();
        let before = d.native.app.input.as_ref().unwrap().context.can_undo;
        let dirty = d.native.app.exit_dirty();
        let rects = d.native.app.hud.rects();
        let viewport = d.native.app.sampled.unwrap().0;
        for (i, r) in rects.into_iter().enumerate() {
            if let Some(r) = r {
                assert!(viewport.contains_rect(r));
                assert!(!rects[..i].iter().flatten().any(|other| other.intersects(r)));
            }
        }
        let mode = rects[3].unwrap().center();
        let lens = rects[4].unwrap().center();
        let offset = vec2(28., 0.);
        for (pos, fly) in [(mode + offset, true), (mode - offset, false)] {
            d.click(pos);
            assert_eq!(d.native.app.input.as_ref().unwrap().flying(), fly);
        }
        for (pos, projection) in [
            (lens + offset, ProjectionMode::Orthographic),
            (lens - offset, ProjectionMode::Perspective),
        ] {
            d.click(pos);
            check(d, projection);
            let input = d.native.app.input.as_ref().unwrap();
            assert_eq!(input.camera(), camera);
            assert_eq!(input.context.can_undo, before);
            assert_eq!(d.native.app.exit_dirty(), dirty);
            assert_eq!(input.capture, None);
            assert_eq!(d.native.app.viewer.project().cloned(), project);
        }
        // Main-row 5 enters Animate without starting playback. The lens stays
        // editable until the actual timeline transport starts.
        d.native.record_five(0x17);
        d.press(Key::Num5, false);
        assert_eq!(
            d.native.app.input.as_ref().unwrap().context.mode,
            Mode::Animate
        );
        check(d, Perspective);
        assert!(d.has("Play"));
        d.native.record_five(0x57);
        d.press(Key::Num5, false);
        check(d, Orthographic);
        d.click(d.label("Play"));
        check(d, Perspective);
        assert!(d.has("Pause"));
        d.native.record_five(0x57);
        d.press(Key::Num5, false);
        let input = d.native.app.input.as_mut().unwrap();
        assert!(input.deliveries.iter().any(|delivery| matches!(
            delivery.action,
            Some(Action::Disabled(Command::Projection, _))
        )));
        assert!(matches!(
            input.invoke("camera.projection"),
            Some(Action::Disabled(Command::Projection, _))
        ));
        check(d, Perspective);
        for language in [Language::Zh, Language::En] {
            d.language(language);
            let ortho = d.native.app.hud.rects()[4].unwrap().center() + offset;
            let hint = i18n::text("hud.ortho_disabled", language).unwrap();
            d.draw(vec![Event::PointerMoved(ortho - offset * 2.)]);
            for _ in 0..5 {
                d.draw(vec![]);
            }
            assert!(!d.has(hint));
            d.draw(vec![Event::PointerMoved(ortho)]);
            for _ in 0..8 {
                d.draw(vec![]);
            }
            assert!(d.has(hint), "missing disabled tooltip {hint}");
            d.click(ortho);
            assert_eq!(
                d.native.app.input.as_ref().unwrap().projection(),
                ProjectionMode::Perspective
            );
        }
        d.press(Key::Space, false);
        check(d, Orthographic);
        assert!(d.has("Play"));
        let lens = d.native.app.hud.rects()[4].unwrap().center();
        d.click(lens - offset);
        check(d, Perspective);
        d.click(lens + offset);
        check(d, Orthographic);
        let command = d
            .native
            .app
            .input
            .as_mut()
            .unwrap()
            .invoke("camera.projection");
        assert!(
            matches!(command, Some(Action::Command(intent)) if intent.command == Command::Projection)
        );
        check(d, Perspective);
        d.native.record_five(0x57);
        d.press(Key::Num5, false);
        check(d, Orthographic);
        d.press(Key::Space, false);
        check(d, Perspective);
        assert!(d.has("Pause"));
        // Leaving Animate is the shell's stop path.
        d.press(Key::Num1, false);
        assert_eq!(
            d.native.app.input.as_ref().unwrap().context.mode,
            Mode::Inspect
        );
        check(d, Orthographic);
        d.native.record_five(0x57);
        d.press(Key::Num5, false);
        check(d, Perspective);
        let lens = d.native.app.hud.rects()[4].unwrap().center();
        d.click(lens + offset);
        check(d, Orthographic);
        d.click(lens - offset);
        check(d, Perspective);
        assert_eq!(
            d.native.app.input.as_ref().unwrap().context.can_undo,
            before
        );
        assert_eq!(d.native.app.exit_dirty(), dirty);
        assert_eq!(d.native.app.viewer.project().cloned(), project);
        println!(
            "PASS D4 playback idle/keypad -> play/button -> pause/Space -> resume/Space -> stop/Inspect"
        );
        println!("PASS Native Metal Orbit/Fly Persp/Ortho bilingual disabled hover");
    });
}

#[test]
fn localized_ortho_badge_is_separate_and_hidden_on_empty() {
    use eframe::egui::{self, Pos2, Rect, vec2};
    use pensieve_ui::{hud::Hud, i18n::Language};
    let ctx = egui::Context::default();
    let mut hud = Hud::default();
    for (language, label) in [(Language::Zh, "正交"), (Language::En, "Ortho")] {
        for (present, mode, count) in [
            (true, ProjectionMode::Orthographic, 2),
            (true, ProjectionMode::Perspective, 1),
            (false, ProjectionMode::Orthographic, 0),
        ] {
            let viewport = Rect::from_min_size(Pos2::ZERO, vec2(640., 360.));
            let mut output = ctx.run_ui(Default::default(), |ui| {
                hud.show_with_projection(
                    ui.painter(),
                    viewport,
                    Default::default(),
                    present,
                    present,
                    None,
                    true,
                    false,
                    language,
                    false,
                    mode,
                    false,
                );
            });
            output.textures_delta.clear();
            let labels: Vec<_> = output
                .shapes
                .iter()
                .filter_map(|s| match &s.shape {
                    egui::Shape::Text(t) if t.galley.text() == label => {
                        Some(t.visual_bounding_rect().center())
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(labels.len(), count);
            assert_eq!(labels.iter().any(|p| p.x < 80. && p.y > 320.), count == 2);
            if !present {
                assert!(hud.rects().into_iter().all(|r| r.is_none()));
            }
        }
    }
}
